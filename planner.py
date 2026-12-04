"""Acquisition planner: turns sample + goal into recommended imaging conditions that a microscopist
would actually dial in.

1. Detector:   composition -> BSE (Z contrast);  topography -> SE (ETD or in-lens).
2. Beam energy scan over 0.5-30 kV. Probe size from the Barth-Kruit FW50 model, calibrated to the
   Thermo Fisher Apreo 2 datasheet (optics.py).
3. Contrast:   composition -> C_bulk = |eta_i - eta_j| / max (weakest phase pair);
               topography  -> C = sec-law SE yield increase of the minimum slope (Lec 15).
   Feature contrast C = C_bulk * g * P, where
     g = fraction of the bulk BSE contrast that a D x D cylindrical feature retains, from an explicit
         Monte Carlo of the beam landing on the feature embedded in the matrix (CASINO-type geometry,
         Drouin et al. 2007; Joy 1995), capped at 1;                                        Eq. (12)
     P = fraction of the FW50 probe that lands inside the feature = 1 - 2^-(D/d_p)^2.
4. Dose: currents and dwell times are restricted to the values offered on a real instrument
   (Thermo Fisher current ladder 6.3 pA ... 13 nA; dwell 0.1-30 us). Like an operator, it starts at a standard
   1 us scan and takes the lowest current that gives a CLEAN image: pixel SNR >= 20 and per-pixel CNR >= 5 (every
   phase 5 noise sigma from the matrix in one pixel); only when the probe (<= feature/2) or the current cap stops it
   does it slow the scan to 3, 10, then 30 us, and then recommends frame integration. Fall-backs: C*sqrt(N) = 10
   (N = electrons over the feature's area, Rose 1948), then the Rose criterion C*sqrt(N) = 5.
5. Acceptable plans: C*sqrt(n) >= 5 (Rose), probe <= feature/2, frame time within budget. Among them,
   composition prefers the kV closest to 15 kV that keeps >= 85 % of the best feature contrast; topography the
   kV closest to 5 kV (2 kV for near-surface detail). If no plan works at the requested feature size, the
   planner reports the smallest feature that CAN be imaged and plans for that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np

from .materials import get_material
from .montecarlo import bulk, simulate, Layer
from .analytical import kanaya_okayama_range_um, se_yield, eta_compound
from .optics import SOURCES, optimal_probe, max_current_for_probe
from .detection import (DETECTORS, weber_contrast, required_detected_counts, E_CHARGE, IMAGING,
                        ETD, T1, T2, T3, BSE_CH, LVD, bse_energy_response, bse_dqe)
from .analytical import se_tilt_factor

CANDIDATE_KV = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)   # Apreo 2: 200 V - 30 kV
CNR_TARGET = 10.0        # C*sqrt(n) for a clean image: 2x the Rose threshold
CNR_MIN_OK = 5.0         # Rose criterion: below this the feature is not reliably visible
# A CLEAN image, judged pixel by pixel (what the eye sees in a micrograph): noise <= 5 % of the matrix signal
# (pixel SNR >= 20, i.e. >= 400 effective detected electrons per pixel) and every phase standing out from the matrix by
# >= 8 noise standard deviations in a single pixel (5 = per-pixel Rose limit, still visibly grainy on screen). C*sqrt(N) >= 10 over the feature area
# only means "detectable": with ~13 pixels per feature that is a per-pixel CNR of ~3, which looks grainy.
PIXEL_SNR_CLEAN = 20.0
PIXEL_CNR_CLEAN = 8.0      # 5 is the per-pixel Rose limit; 8 is needed for a phase map that looks clean on screen
MAX_FRAMES = 16          # frame integration allowed when a single frame cannot be clean (charging, dose, probe limits)
# SE *material* contrast below this is not trusted for a recommendation: measured SE yields of one element
# scatter by ~25 % between laboratories (Lin & Joy 2005) and a contamination layer evens them out, so a
# predicted 1-2 % SE difference (e.g. Ni vs Fe) is inside the model's uncertainty.
SE_MATERIAL_C_MIN = 0.05
MAX_TOTAL_S = 300.0      # total acquisition time allowed for an integrated image
# Probe currents offered by a Thermo Fisher FEG-SEM (values seen in Apreo 2 application notes: 6.3 pA, 13 pA,
# 25 pA, 50 pA ... 1.6 nA, 6.4 nA; range 1 pA - 50 nA)
I_LADDER = (6.3e-12, 13e-12, 25e-12, 50e-12, 0.1e-9, 0.2e-9, 0.4e-9, 0.8e-9, 1.6e-9, 3.2e-9, 6.4e-9, 13e-9)
DWELL_LADDER = (0.1e-6, 0.3e-6, 1e-6, 3e-6, 10e-6, 30e-6)   # s per pixel (instrument range 25 ns - 25 ms)
I_MAX_SE = 1.6e-9        # SE imaging: more current only enlarges the probe
I_MAX_BSE = 6.4e-9       # BSE imaging; 13 nA only for very low Z contrast
I_MIN = I_LADDER[0]
DWELL_STD = 1e-6
PROBE_FRAC = 0.5         # probe (FW50) <= feature/2: the feature still holds most of the beam
# kV an operator would choose among settings that all work. FEG: low kV for surface detail (sub-nm probes at low kV).
# Thermionic (W, LaB6): the probe and current degrade strongly at low kV, and the experimental study of
# Bielicka et al., Measurement 253, 117513 (2025) on an FEI Inspect S60 found 10-12.5 kV the best overall balance
# for SE imaging of metals (validation/literature_benchmark.py reproduces the trend).
PREFERRED_KV = {"composition": 15.0, "topography": 5.0, "surface": 2.0}
PREFERRED_KV_THERMIONIC = {"composition": 15.0, "topography": 10.0, "surface": 10.0}


# ---- persistent cache: the Monte Carlo runs below use fixed seeds, so their results are deterministic and can
# be stored on disk (semtwin/data/mc_cache.json). The repository ships with it pre-filled for the test cases, so the
# app is fast on first use; new materials are simulated once and added.
import json as _json
import os as _os

_CACHE_PATH = _os.path.join(_os.path.dirname(__file__), "data", "mc_cache.json")
try:
    with open(_CACHE_PATH) as _f:
        _DISK = _json.load(_f)
except (OSError, ValueError):
    _DISK = {}


_WRITE_DISK = True      # False in the parallel prefetch workers (only the parent writes the cache file)


def _save_disk():
    if not _WRITE_DISK:
        return
    try:
        tmp = _CACHE_PATH + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(_DISK, f)
        _os.replace(tmp, _CACHE_PATH)            # atomic: an interrupted write cannot corrupt the cache
    except OSError:
        pass


def _disk_cached(fn):
    def wrapper(*args):
        key = fn.__name__ + "|" + "|".join(repr(a) for a in args)
        if key not in _DISK:
            _DISK[key] = fn(*args)
            _save_disk()
        return _DISK[key]
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return lru_cache(maxsize=4096)(wrapper)


@lru_cache(maxsize=512)
def mc_summary(material_name: str, E0_keV: float, n: int = 800, seed: int = 7):
    """Cached small Monte Carlo run for spatial quantities (spread/depth), with eta for reference."""
    return dict(_mc_summary_disk(material_name, float(E0_keV), n, seed))


@_disk_cached
def _mc_summary_disk(material_name, E0_keV, n, seed):
    r = bulk(get_material(material_name), E0_keV, n_electrons=n, seed=seed, n_traj=0)
    return dict(eta_mc=float(r.eta), eta_mc_std=float(r.eta_std), r50=float(r.bse_radius_nm(50)),
                depth50=float(r.bse_depth_nm(50)), depth95=float(r.depth_percentile_nm(95)))


@lru_cache(maxsize=512)
def eta_for(material_name: str, E0_keV: float):
    return _eta_for_disk(material_name, float(E0_keV))


@_disk_cached
def _eta_for_disk(material_name: str, E0_keV: float):
    """BSE coefficient for contrast estimates: Hunger-Kuchler mixing rule (validated, Fig. 2) above 4 keV,
    where that fit is valid. Below 4 keV (where the fit would be an extrapolation) a 20 000-electron MC run
    (sigma ~ 0.003), rescaled by eta_HK(4 keV)/eta_MC(4 keV) so the curve is continuous and the MC's
    known ~8 % screened-Rutherford bias is removed."""
    from .experimental import eta_material
    mat = get_material(material_name)
    e, _src = eta_material(mat, E0_keV)          # measured data (if supplied) or the H-K fit (>= 4 keV)
    if e is not None:
        return e
    mc = bulk(mat, E0_keV, n_electrons=20000, seed=17, n_traj=0).eta
    mc4 = bulk(mat, 4.0, n_electrons=20000, seed=17, n_traj=0).eta
    e4, _ = eta_material(mat, 4.0)
    return mc * (e4 if e4 is not None else eta_compound(mat, 4.0)) / max(mc4, 1e-6)


def choose_detector(goal, E0_keV, available, surface=False, insulating=False):
    """Pick the imaging detector a microscopist would use (Lec 16 + vendor practice)."""
    ok = [d for d in available if d in DETECTORS and DETECTORS[d].signal in ("SE", "BSE")
          and E0_keV >= DETECTORS[d].min_kV]
    if not ok:
        return next(d for d in available if d in IMAGING) if any(d in IMAGING for d in available) else ETD
    if goal == "composition":
        bse = [d for d in ok if DETECTORS[d].signal == "BSE"]
        if bse:
            return max(bse, key=lambda d: DETECTORS[d].collection_eff)
    if insulating and LVD in ok:
        return LVD
    if surface and E0_keV <= 2.0 and T3 in ok:
        prefs = [T3, T2, ETD]
    elif E0_keV <= 5.0:
        prefs = [T2, ETD, T3]
    else:
        prefs = [ETD, T2]
    return next((d for d in prefs if d in ok), ok[0])


def bse_fraction_within(radii_sorted, radius_nm):
    """Fraction f of BSEs exiting within radius_nm of the beam axis (from the MC exit distribution)."""
    if len(radii_sorted) == 0:
        return 1.0
    return float(np.searchsorted(radii_sorted, radius_nm) / len(radii_sorted))


@dataclass
class Plan:
    goal: str
    detector: str
    E0_keV: float
    Ip_A: float
    probe_nm: float
    alpha_mrad: float
    pixel_nm: float
    fov_nm: float
    n_pixels: int
    dwell_s: float
    frame_time_s: float
    contrast: float
    n_det_per_pixel: float
    cnr: float
    bulk_contrast: float
    feature_fraction: float
    d_eff_nm: float
    signal_spread_nm: float
    depth95_nm: dict
    eta: dict
    delta: dict
    warnings: list = field(default_factory=list)
    scan_table: list = field(default_factory=list)
    probe_fraction: float = 1.0          # P: share of the probe inside the feature
    pixel_snr: float = float("nan")      # matrix signal / noise in one pixel (one frame)
    pixel_cnr: float = float("nan")      # feature contrast / noise in one pixel (one frame)
    frames: int = 1                      # recommended frame integration
    clean: bool = False                  # pixel SNR and per-pixel CNR reach the clean-image targets (with frames)
    requested_feature_nm: float | None = None
    planned_feature_nm: float | None = None


def _phase_pair_contrast(vals: dict):
    names = list(vals)
    if len(names) < 2:
        return 0.0, (names[0], names[0])
    best = (np.inf, None)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = weber_contrast(vals[names[i]], vals[names[j]])
            if c < best[0]:
                best = (c, (names[i], names[j]))
    return best


_SURROGATES = ("C", "Al", "Si", "Ti", "Fe", "Ni", "Cu", "Zn", "Mo", "Ag", "Sn", "W", "Pt", "Au")


_G_GRID_NM = (3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0)


@_disk_cached
def _surrogate_pair(matrix: str, feature: str, E0_keV: float, n: int, seed: int):
    """(matrix eta, feature material name, feature eta). Phase pairs whose bulk eta differ by < 0.06 would be
    noise-dominated in the MC difference, so the geometric retention is then measured with a surrogate element
    about 12 Z away (same sign): g is treated as a property of matrix, energy and feature size."""
    M, F = get_material(matrix), get_material(feature)
    em = bulk(M, E0_keV, n_electrons=n, seed=seed, n_traj=0).eta
    ef = bulk(F, E0_keV, n_electrons=n, seed=seed, n_traj=0).eta
    if abs(ef - em) >= 0.06:
        return [em, feature, ef]
    sign = 1.0 if F.mean_Z >= M.mean_Z else -1.0
    cands = [e for e in _SURROGATES if (get_material(e).mean_Z - M.mean_Z) * sign > 4] or (["Au"] if sign > 0 else ["C"])
    name = min(cands, key=lambda e: abs(get_material(e).mean_Z - (M.mean_Z + 12 * sign)))
    return [em, name, bulk(get_material(name), E0_keV, n_electrons=n, seed=seed, n_traj=0).eta]


@_disk_cached
def _g_point(matrix: str, feature: str, E0_keV: float, D_nm: float, n: int = 2500, seed: int = 11):
    em, fname, ef = _surrogate_pair(matrix, feature, E0_keV, n, seed)
    if abs(ef - em) < 0.03:
        return 1.0
    eon = simulate([Layer(get_material(matrix), np.inf)], E0_keV, n_electrons=n, seed=seed, n_traj=0,
                   inclusion=(get_material(fname), D_nm / 2, D_nm)).eta
    return float(np.clip((eon - em) / (ef - em), 0.0, 1.0))


def feature_retention(matrix: str, feature: str, E0_keV: float, D_nm: float):
    """g: fraction of the bulk BSE contrast kept by a D x D cylindrical feature of `feature` set flush into
    `matrix`, beam centred on it. Explicit Monte Carlo of the embedded feature (CASINO-type shape geometry):
    g = (eta_on - eta_matrix) / (eta_feature_bulk - eta_matrix), capped to [0, 1]. Computed on a fixed grid of
    feature sizes (cached; only the two sizes bracketing D are simulated), interpolated in log D; below 3 nm g
    scales linearly with D (thin-feature limit)."""
    R_nm = kanaya_okayama_range_um(get_material(matrix), E0_keV) * 1e3
    if D_nm >= 0.25 * R_nm:            # feature larger than the BSE information volume: full contrast
        return 1.0
    xs = [d for d in _G_GRID_NM if d < 0.25 * R_nm] + [0.25 * R_nm]
    g_at = lambda i: 1.0 if i == len(xs) - 1 else _g_point(matrix, feature, float(E0_keV), xs[i])
    if D_nm <= xs[0]:
        return float(g_at(0) * D_nm / xs[0])
    i = int(np.searchsorted(xs, D_nm))            # xs[i-1] < D <= xs[i]: only the two bracketing sizes are run
    g_lo, g_hi = g_at(i - 1), g_at(i)
    g_hi = max(g_hi, g_lo)                         # retention cannot fall as the feature grows
    return float(np.interp(np.log(D_nm), [np.log(xs[i - 1]), np.log(xs[i])], [g_lo, g_hi]))


@_disk_cached
def thickness_response(particle: str, substrate: str, E0_keV: float, n: int = 2000, seed: int = 3):
    """Thin-particle backscattering (Lec 17, Niedrig): Monte Carlo eta of a `particle` layer of thickness t on
    `substrate`, normalised to f(t) = (eta(t) - eta_sub) / (eta_bulk - eta_sub). Returns [t_nm list, f list].
    Used by the image simulator: thin particle edges and small particles are partly transparent to the beam."""
    from .analytical import kanaya_okayama_range_um
    P, S = get_material(particle), get_material(substrate)
    R = kanaya_okayama_range_um(P, E0_keV) * 1e3
    es = bulk(S, E0_keV, n_electrons=n, seed=seed, n_traj=0).eta
    ep = bulk(P, E0_keV, n_electrons=n, seed=seed, n_traj=0).eta
    ts = [0.0] + [f * R for f in (0.02, 0.05, 0.1, 0.2, 0.35, 0.6)]
    fs = [0.0]
    for t in ts[1:]:
        e = simulate([Layer(P, t), Layer(S, np.inf)], E0_keV, n_electrons=n, seed=seed, n_traj=0).eta
        fs.append(float(np.clip((e - es) / (ep - es), 0, 1)) if abs(ep - es) > 0.02 else 1.0)
    fs = list(np.maximum.accumulate(fs))
    return [list(map(float, ts)) + [1e9], fs + [1.0]]


def probe_fraction_inside(D_nm, d50_nm):
    """Share of a Gaussian probe with FW50 diameter d50 that falls inside a feature of diameter D."""
    return float(1.0 - 2.0 ** (-(D_nm / max(d50_nm, 1e-9)) ** 2))


R50_TO_SIGMA = 1.0 / np.sqrt(2 * np.log(2))   # r50 of a 2-D Gaussian = sigma * sqrt(2 ln 2) (as in imaging.py)
SE1_ESCAPE_NM = 1.0       # SE1 escape spread (Lec 15): the local part of the SE signal


def edge_width_20_80(parts):
    """20-80 % width (nm) of an edge whose profile is a weighted sum of Gaussian-blurred steps.
    parts: [(weight, sigma_nm), ...] (weights >= 0). One Gaussian of sigma gives 1.683 sigma."""
    from scipy.special import ndtr
    parts = [(float(w), max(float(s), 1e-6)) for w, s in parts if w > 0]
    if not parts:
        return float("nan")
    W = sum(w for w, _ in parts)
    smax = max(s for _, s in parts)
    x = np.linspace(-6 * smax, 6 * smax, 24001)
    esf = sum(w * ndtr(x / s) for w, s in parts) / W
    return float(np.interp(0.8, esf, x) - np.interp(0.2, esf, x))


def bse_contrast_r50_nm(phases, E0_keV, D_nm):
    """Width (r50) of the Gaussian BSE blur that gives a D-sized disc the same contrast retention g as the
    embedded-feature Monte Carlo: g = 1 - exp(-(D/2)^2 / 2 sigma^2). Used to render images consistent with the plan."""
    names = list(dict.fromkeys(phases))
    if len(names) < 2:
        return None
    _, pair = _phase_pair_contrast({p: eta_for(p, float(E0_keV)) for p in names})
    m, f = _pair_roles(names, pair)
    E = float(E0_keV)
    g = feature_retention(m, f, E, float(D_nm))
    if 0.05 < g < 0.9:                       # well determined at the requested size
        sigma = (D_nm / 2) / np.sqrt(-2 * np.log(1 - g))
        return float(sigma * np.sqrt(2 * np.log(2)))
    # otherwise find the size D50 at which the Monte Carlo retention is 50 % (g = 1 - exp(-(D/2)^2 / 2 sigma^2)
    # -> sigma = (D50/2) / sqrt(2 ln 2), r50 = D50/2): the blur then follows from the physics, not from the feature
    # size that was asked for
    R_nm = kanaya_okayama_range_um(get_material(m), E) * 1e3
    grid = [d for d in _G_GRID_NM if d < 0.25 * R_nm] + [0.25 * R_nm]
    prev = None
    for d in grid:
        gd = feature_retention(m, f, E, d)
        if gd >= 0.5:
            if prev is None:
                return float(d / 2)                      # already >= 50 % at the smallest size: r50 <= d/2
            dl, gl = prev
            d50 = float(np.exp(np.interp(0.5, [gl, gd], [np.log(dl), np.log(d)])))
            return float(d50 / 2)
        prev = (d, gd)
    g = min(max(g, 1e-3), 0.999)                 # no crossing found: fall back to the requested size
    sigma = (D_nm / 2) / np.sqrt(-2 * np.log(1 - g))
    return float(sigma * np.sqrt(2 * np.log(2)))


def _pair_roles(phases, pair):
    """(matrix, feature) for the weakest-contrast pair: the first phase is the matrix when it is in the pair."""
    a, b = pair
    if phases and phases[0] == b:
        return b, a
    return a, b


def evaluate(phases, feature_nm, goal, E0_keV, source="Schottky FEG", detector=None,
             Ip_A=None, dwell_s=None, n_side=1024, min_slope_deg=20.0, insulating=False,
             max_frame_s=60.0, detectors=None, surface=False, I_max=None, upper_bound=False, bse_profile=None,
             auto_frames=None):
    """Evaluate one set of imaging conditions (user-chosen, or chosen here from the instrument's
    current and dwell ladders when Ip_A / dwell_s are None).
    I_max: extra current ceiling (e.g. 0.1 nA for insulating / beam-sensitive samples)."""
    src = SOURCES[source]
    if auto_frames is None:              # recommend frame integration for planner-chosen settings only
        auto_frames = Ip_A is None or dwell_s is None
    avail = list(detectors) if detectors else list(IMAGING)
    if detector is None:
        detector = choose_detector(goal, E0_keV, avail, surface, insulating)
    det = DETECTORS[detector]
    D = float(feature_nm)
    eta, delta, r50, d95 = {}, {}, {}, {}
    for p in phases:
        mc = mc_summary(p, float(E0_keV))
        e = eta_for(p, float(E0_keV))
        eta[p], r50[p], d95[p] = e, mc["r50"], mc["depth95"]
        delta[p] = float(se_yield(get_material(p), E0_keV, eta=e))
    g = 1.0
    se_parts = None
    g_in_C = False        # True when g is already inside C_bulk (SE material contrast) and must not be applied twice
    if det.signal == "BSE":
        C_bulk, pair = _phase_pair_contrast(eta)
        if len(set(phases)) > 1:
            m, f = _pair_roles(phases, pair)
            # upper_bound: skip the feature MC (g <= 1) – used to discard hopeless energies cheaply
            g = 1.0 if upper_bound else feature_retention(m, f, float(E0_keV), D)
        yld = min(eta.values())
        spread = max(r50.values())
    else:
        C_bulk = float(se_tilt_factor(min_slope_deg)) - 1.0      # Lec 15 tilt law vs. a flat surface
        if goal == "composition" and len(set(phases)) > 1:
            C_bulk, pair = _phase_pair_contrast(delta)
            # SE = SE1 (local, ~1 nm) + SE2 (= beta*eta*SE1, generated by BSEs over the whole interaction volume;
            # Lec 16). For a small feature the SE2 part carries only the BSE-retained fraction g of its contrast.
            m, f = _pair_roles(phases, pair)
            d1 = {p: float(se_yield(get_material(p), E0_keV, eta=0.0)) for p in (m, f)}
            g_se = 1.0 if upper_bound else feature_retention(m, f, float(E0_keV), D)
            top = max(delta[m], delta[f])
            # SE1 and SE2 differences add with their signs: a lighter phase emits more SE1 while a heavier one
            # backscatters more (more SE2), so the two partly cancel (e.g. Al vs Cu)
            se_parts = (d1[f] - d1[m], g_se * ((delta[f] - d1[f]) - (delta[m] - d1[m])))     # signed SE1, SE2
            C_bulk = abs((d1[f] - d1[m]) + g_se * ((delta[f] - d1[f]) - (delta[m] - d1[m]))) / top
            g_in_C = True
            g = g_se          # reported as the retained share; already applied to the SE2 part of C_bulk above
        yld = min(delta.values())
        # topography: SE1 escape-limited (~1 nm). Material contrast in SE comes mostly through SE2 (generated by the
        # BSEs over the interaction volume, Lec 16), so it is as spread out as the BSE signal.
        spread = max(r50.values()) if (goal == "composition" and len(set(phases)) > 1) else 1.0
    pixel = D / 4.0                       # >= 4 pixels across the smallest feature
    # Rose (1948): detectability counts the quanta collected over the FEATURE's area, not one pixel
    px_per_feature = np.pi / 4 * (D / pixel) ** 2          # = 4 pi ~ 12.6 pixels
    fov = pixel * n_side
    npix = n_side ** 2
    eps = yld * det.collection_eff
    warnings = []

    cap = I_MAX_SE if det.signal == "SE" else (13e-9 if C_bulk < 0.03 else I_MAX_BSE)
    if I_max is not None:
        cap = min(cap, I_max)
    probe_lim = D * PROBE_FRAC

    def quality(I, t):
        dp, alpha, _ = optimal_probe(I, E0_keV, src)
        P = probe_fraction_inside(D, dp)
        C = C_bulk * (1.0 if g_in_C else g) * P
        n_got = I * t / E_CHARGE * eps                       # detected electrons per pixel
        if det.signal == "BSE":                              # diode energy response (measured, 774 images)
            n_got *= bse_energy_response(E0_keV, I, bse_profile)
        return C * np.sqrt(n_got * px_per_feature), dp, alpha, C, P, n_got

    def pix_stats(I, t, frames=1):
        """(pixel SNR, per-pixel CNR) of the image: effective counts include the detector chain DQE."""
        n_eff = I * t * frames / E_CHARGE * eps * (bse_dqe(det, E0_keV, I, bse_profile) if det.signal == "BSE"
                                                   else det.dqe)
        if det.scan_tau_dwell > 0.02:
            # the detector's single-pole scan filter averages neighbouring samples along the line: white-noise
            # variance falls by (1 - a) / (1 + a), a = exp(-1 / tau)  (it also smears edges along the scan)
            a_ = np.exp(-1.0 / det.scan_tau_dwell)
            n_eff *= (1 + a_) / (1 - a_)
        C = C_bulk * (1.0 if g_in_C else g) * probe_fraction_inside(D, optimal_probe(I, E0_keV, src)[0])
        return float(np.sqrt(max(n_eff, 0.0))), float(C * np.sqrt(max(n_eff, 0.0)))

    contrast_matters = goal == "composition" and len(set(phases)) > 1 or goal != "composition"

    def is_clean(I, t, frames=1):
        snr, pc = pix_stats(I, t, frames)
        return snr >= PIXEL_SNR_CLEAN and (pc >= PIXEL_CNR_CLEAN or not contrast_matters)

    if Ip_A is None or dwell_s is None:
        Is = [I for I in I_LADDER if I <= cap * 1.001] or [I_LADDER[0]]
        if Ip_A is not None:
            Is = [Ip_A]
        ts = [t for t in DWELL_LADDER if t * npix <= max_frame_s] or [DWELL_LADDER[0]]
        if dwell_s is not None:
            ts = [dwell_s]
        choice = None
        # operator logic: standard scan speed first (1 us, then 3, 10, 30 us); at each dwell the LOWEST current on
        # the ladder that gives a clean image, as long as the probe stays below half the feature
        order = [t for t in (1e-6, 3e-6, 10e-6, 30e-6) if t in ts] or ts
        # 1st choice: a CLEAN single frame (pixel SNR >= 20, per-pixel CNR >= 5): standard scan speeds first, at each
        # the lowest current that gets there. Then: detectable (C*sqrt(N) >= 10, then >= 5), as before.
        tests = (lambda I, t: is_clean(I, t),
                 lambda I, t: quality(I, t)[0] >= CNR_TARGET,
                 lambda I, t: quality(I, t)[0] >= CNR_MIN_OK)
        for test in tests:
            for t in order:
                for I in Is:
                    if optimal_probe(I, E0_keV, src)[0] > probe_lim and I != Is[0]:
                        break
                    if test(I, t):
                        choice = (I, t)
                        break
                if choice:
                    break
            if choice:
                break
        if choice is None:                                 # cannot reach Rose: give the best within limits
            ok_I = [I for I in Is if optimal_probe(I, E0_keV, src)[0] <= probe_lim] or [Is[0]]
            choice = max(((I, t) for I in ok_I for t in ts), key=lambda it: quality(*it)[0])
        Ip_A, dwell_s = choice
    cnr, dp, alpha, C, P, n_got = quality(Ip_A, dwell_s)
    # EDGE RESOLUTION: 20-80 % width of a phase (or topographic) edge in the image, from the same blur the images
    # are rendered with: probe (Gaussian, d50 ~ FWHM) combined with the signal's own spread. BSE material contrast:
    # the blur that reproduces the Monte Carlo feature retention (bse_contrast_r50_nm), not the median exit radius
    # of all BSEs, which describes the faint halo rather than the edge. SE: SE1 is local (~1 nm escape); for material
    # contrast the SE2 part carries the BSE blur, weighted by its share of the contrast.
    sig_p = dp * R50_TO_SIGMA
    if goal == "composition" and len(set(phases)) > 1:
        r50c = bse_contrast_r50_nm(phases, E0_keV, D) if not upper_bound else None
        sig_c = (r50c if r50c else spread) * R50_TO_SIGMA
        if det.signal == "BSE":
            parts = [(1.0, np.hypot(sig_p, sig_c))]
        else:
            a1, a2 = se_parts if se_parts else (1.0, 0.0)
            s1, s2 = np.hypot(sig_p, SE1_ESCAPE_NM), np.hypot(sig_p, sig_c)
            if a1 * a2 >= 0:                     # same sign: one edge, sharp core + SE2 shoulder
                parts = [(abs(a1), s1), (abs(a2), s2)]
            else:                                # opposite signs: a sharp SE1 step on a faint reversed halo;
                parts = [(1.0, s1)] if abs(a1) >= 0.3 * abs(a2) else [(1.0, s2)]   # the eye sees the sharp step
    else:
        parts = [(1.0, np.hypot(sig_p, SE1_ESCAPE_NM if det.signal == "SE" else spread * R50_TO_SIGMA))]
    d_eff = edge_width_20_80(parts)
    frame = dwell_s * npix
    psnr, pcnr = pix_stats(Ip_A, dwell_s)
    frames = 1
    if not is_clean(Ip_A, dwell_s) and auto_frames:
        # a single frame cannot be clean within the current, probe and frame-time limits: integrate frames
        # (drift-corrected), as operators do for charging or beam-sensitive samples and weak contrast
        need = max((PIXEL_SNR_CLEAN / max(psnr, 1e-9)) ** 2,
                   (PIXEL_CNR_CLEAN / max(pcnr, 1e-9)) ** 2 if contrast_matters else 1.0)
        frames = int(min(np.ceil(need), MAX_FRAMES, max(MAX_TOTAL_S // max(frame, 1e-9), 1)))
        frames = max(frames, 1)
    clean = is_clean(Ip_A, dwell_s, frames)
    if E0_keV < det.min_kV:
        warnings.append(f"{detector} is inefficient below ~{det.min_kV:g} kV.")
    if det.signal == "BSE" and E0_keV >= det.min_kV:
        resp = bse_energy_response(E0_keV, Ip_A, bse_profile)
        if resp < 0.5:
            warnings.append(f"At {E0_keV:g} kV this BSE diode delivers only {resp:.0%} of ideal counting statistics "
                            "(dead layer + amplifier noise, measured on 774 images); a higher kV gives a cleaner "
                            "Z-contrast image.")
    if det.signal == "BSE" and g < 0.5 and len(set(phases)) > 1:
        warnings.append(f"A {D:.3g} nm feature keeps only {g:.0%} of the bulk BSE contrast at {E0_keV:g} kV "
                        f"(interaction volume larger than the feature; explicit MC).")
    if dp > probe_lim * 1.01:
        warnings.append(f"Probe ({dp:.1f} nm) is larger than half the feature: only {P:.0%} of the beam "
                        "lands on it, so it looks faint and blurred.")
    if cnr < CNR_MIN_OK:
        warnings.append(f"Rose criterion not met (C·√n = {cnr:.1f} < 5): the feature will not be reliably "
                        "visible. Use a longer dwell, frame/line integration, or a technique with more contrast.")
    elif cnr < CNR_TARGET:
        warnings.append(f"Visible but grainy (C·√n = {cnr:.1f}); line or frame integration will clean it up.")
    if frames > 1:
        warnings.append(f"Integrate {frames} frames (drift-corrected): one frame at these limits gives pixel SNR "
                        f"{psnr:.0f} and per-pixel CNR {pcnr:.1f}; {frames} frames give "
                        f"{pix_stats(Ip_A, dwell_s, frames)[0]:.0f} and {pix_stats(Ip_A, dwell_s, frames)[1]:.1f} "
                        f"({frames * frame:.0f} s in total).")
    if not clean and cnr >= CNR_MIN_OK:
        warnings.append("Even with frame integration the image stays grainy: the phases differ too little in this "
                        "signal for a clean image within the dose and time limits.")
    if frame > max_frame_s:
        warnings.append(f"Frame time {frame:.0f} s exceeds {max_frame_s:.0f} s; drift/contamination risk. "
                        "Use frame integration or a smaller frame.")
    if insulating and E0_keV > 2 and not det.low_vacuum:
        warnings.append("Insulating sample: expect charging above the E2 crossover (~1-2 kV). "
                        "Coat (C/Au-Pd), use low-vacuum mode, or image at ~1 kV.")
    if insulating and det.low_vacuum:
        warnings.append("Low-vacuum mode: gas ions neutralise charge, but the beam skirt adds background "
                        "and reduces contrast (see Vacuum system page).")
    if C_bulk < 0.02 and det.signal == "BSE":
        warnings.append("BSE contrast < 2 %: phases have very similar mean Z; consider EDS/EBSD.")
    return Plan(goal=goal, detector=detector, E0_keV=float(E0_keV), Ip_A=float(Ip_A), probe_nm=dp,
                alpha_mrad=alpha * 1e3, pixel_nm=pixel, fov_nm=fov, n_pixels=npix, dwell_s=float(dwell_s),
                frame_time_s=float(frame), contrast=float(C), n_det_per_pixel=float(n_got), cnr=float(cnr),
                bulk_contrast=float(C_bulk), feature_fraction=float(g),
                d_eff_nm=d_eff, signal_spread_nm=float(spread), depth95_nm=d95, eta=eta, delta=delta,
                warnings=warnings, probe_fraction=P, pixel_snr=psnr, pixel_cnr=pcnr, frames=int(frames),
                clean=bool(clean))


def _acceptable(p, D, max_frame_s):
    return p.cnr >= CNR_MIN_OK and p.frame_time_s <= max_frame_s * 1.001 and p.probe_nm <= D * PROBE_FRAC * 1.01


def _prefetch_worker(args):
    """Run one beam energy's Monte Carlo jobs in a separate process; return the new cache entries."""
    global _WRITE_DISK
    _WRITE_DISK = False
    before = set(_DISK)
    _scan(*args)
    return {k: v for k, v in _DISK.items() if k not in before}


def prefetch(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, candidates, avail, surface,
             I_max, signal=None, bse_profile=None, max_workers=None):
    """New materials need Monte Carlo runs at every candidate energy (~1-2 s each). Run the energies in parallel
    processes, merge the results into the disk cache once, and let the normal scan read them. Falls back to the
    serial path silently if processes are unavailable."""
    import time as _time
    t0 = _time.time()
    probe = candidates[len(candidates) // 2]                 # a mid energy: every detector type is usable there
    _scan(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, (probe,), avail, surface,
          I_max, signal, bse_profile)
    if _time.time() - t0 < 0.2 or len(candidates) < 3:      # already cached (or trivial): nothing to gain
        return 0
    jobs = [(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, (E,), avail, surface, I_max,
             signal, bse_profile) for E in candidates if E != probe]
    try:
        from concurrent.futures import ProcessPoolExecutor
        n = max_workers or min(len(jobs), max((_os.cpu_count() or 2) - 1, 1))
        if n < 2:
            return 0
        with ProcessPoolExecutor(max_workers=n) as ex:
            new = {}
            for part in ex.map(_prefetch_worker, jobs):
                new.update(part)
    except Exception as exc:                                # e.g. no process support: serial path is used
        if _os.environ.get("SEMTWIN_DEBUG"):
            print("prefetch fell back to serial:", repr(exc))
        return 0
    _DISK.update(new)
    _save_disk()
    for f in (eta_for, mc_summary, _eta_for_disk, _mc_summary_disk, _surrogate_pair, _g_point):
        f.cache_clear()
    return len(new)


def _scan(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, candidates, avail, surface,
          I_max, signal=None, bse_profile=None):
    out = []
    for E0 in candidates:
        dets = [d for d in avail if d in DETECTORS and (signal is None or DETECTORS[d].signal == signal)
                and DETECTORS[d].signal in ("SE", "BSE") and E0 >= DETECTORS[d].min_kV]
        if not dets:
            continue
        kw = dict(source=source, insulating=insulating, n_side=ns, min_slope_deg=min_slope_deg,
                  max_frame_s=max_frame_s, detectors=dets, surface=surface, I_max=I_max, bse_profile=bse_profile)
        ub = evaluate(phases, D, goal, E0, upper_bound=True, **kw)
        if DETECTORS[ub.detector].signal == "BSE" and not _acceptable(ub, D, max_frame_s):
            ub.feature_fraction = float("nan")     # fails even with full contrast: feature MC not needed
            out.append(ub)
        else:
            out.append(evaluate(phases, D, goal, E0, **kw))
    return out


def _prefer_clean(ok):
    """Among acceptable plans keep those that give a clean image in one frame, else those that need the fewest
    integrated frames to get there, else all."""
    if not ok:
        return ok
    single = [p for p in ok if p.clean and p.frames == 1]
    if single:
        return single
    integ = [p for p in ok if p.clean]
    if integ:
        fmin = min(p.frames for p in integ)
        return [p for p in integ if p.frames <= max(fmin, 2) * 1.5]
    return ok


def _pref(source):
    return PREFERRED_KV_THERMIONIC if source in ("Tungsten hairpin", "LaB6") else PREFERRED_KV


def _pick(ok, goal, surface, source="Schottky FEG"):
    """Choose among acceptable plans the way an operator would."""
    if goal == "composition":
        # below 4 kV eta comes from the Monte Carlo alone and neighbouring-Z differences are not reliable
        # (Joy database: Z contrast weakens at low E0), so the reference contrast uses >= 4 kV when possible
        ref = [p for p in ok if p.E0_keV >= 4.0] or ok
        cmax = max(p.contrast for p in ref)
        good = [p for p in ok if p.contrast >= 0.85 * cmax]
        pref = _pref(source)["composition"]
    else:
        good = ok
        pref = _pref(source)["surface" if surface else "topography"]
    return min(good, key=lambda p: (abs(np.log(p.E0_keV / pref)), p.Ip_A, p.frame_time_s))


TOPSIS_CRITERIA = ("per-pixel CNR (visibility)", "effective resolution", "dose per pixel", "frame time")
TOPSIS_WEIGHTS = (0.4, 0.3, 0.15, 0.15)


def topsis_scores(plans, weights=TOPSIS_WEIGHTS):
    """TOPSIS closeness of each plan (Rahul V. M. et al. 2023, Eqs. 3-8): maximise visibility (per-pixel CNR,
    capped at 2 x PIXEL_CNR_CLEAN: beyond that the image is already clean); minimise effective resolution, dose per
    pixel (I x dwell x frames: damage, charging, contamination) and acquisition time."""
    from .histogram_cnn import topsis
    if not plans:
        return []
    # visibility saturates: above 2x the target (C·√N = 20) the feature is already clean, so more dose buys nothing
    # likewise, resolution finer than the pixel (= feature / 4) is not visible in the image
    # visibility = per-pixel CNR (what the eye sees), saturating at 2x the clean target; total dose and time include
    # frame integration
    def vis(p):
        v = p.pixel_cnr if np.isfinite(p.pixel_cnr) else p.cnr / np.sqrt(np.pi * 4)
        return min(max(v * np.sqrt(max(p.frames, 1)), 1e-9), 2 * PIXEL_CNR_CLEAN)
    M = [[vis(p), max(p.d_eff_nm, p.pixel_nm, 1e-9), max(p.Ip_A * p.dwell_s * max(p.frames, 1), 1e-30),
          max(p.frame_time_s * max(p.frames, 1), 1e-9)] for p in plans]
    return list(map(float, topsis(M, weights, [True, False, False, False])))


def recommend(phases, feature_nm, goal="composition", source="Schottky FEG", insulating=False,
              n_side=1024, min_slope_deg=20.0, max_frame_s=60.0, candidates=CANDIDATE_KV, detectors=None,
              surface=False, I_max=None, selection="operator", topsis_weights=TOPSIS_WEIGHTS, bse_profile=None):
    """Scan beam energies and return (best Plan, list of all evaluated Plans).
    Order of fall-backs when nothing works: SE detectors for tiny composition features -> smaller frame ->
    larger feature (reports the smallest feature this instrument can image).
    selection: "operator" (kV preference rules, default) or "topsis" (highest TOPSIS closeness among the plans that
    pass every check; Rahul V. M. et al. 2023)."""
    avail = list(detectors) if detectors else list(IMAGING)
    has_bse = any(d in DETECTORS and DETECTORS[d].signal == "BSE" for d in avail)
    sig = "BSE" if (goal == "composition" and has_bse) else None
    D = float(feature_nm)
    notes = []
    best = None
    plans = []
    while best is None:
        for ns in (n_side, n_side // 2, n_side // 4):
            prefetch(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, tuple(candidates),
                     avail, surface, I_max, sig, bse_profile)
            plans = _scan(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s, candidates,
                          avail, surface, I_max, signal=sig, bse_profile=bse_profile)
            ok = [p for p in plans if _acceptable(p, D, max_frame_s)]
            ok = _prefer_clean(ok)
            if not ok and sig == "BSE":
                se_plans = _scan(phases, D, goal, source, insulating, ns, min_slope_deg, max_frame_s,
                                 candidates, avail, surface, I_max, signal="SE", bse_profile=bse_profile)
                se_ok = _prefer_clean([p for p in se_plans if _acceptable(p, D, max_frame_s)
                                       and p.bulk_contrast >= SE_MATERIAL_C_MIN])
                if se_ok and len(set(phases)) > 1:
                    ok, plans = se_ok, plans + se_plans
                    notes.append("No BSE setting can show features this small (interaction volume larger than "
                                 "the feature), so an SE detector is recommended: material contrast then comes "
                                 "from the Z-dependent SE yield. Confirm phase identity with EDS.")
            if ok:
                if selection == "topsis":
                    sc = topsis_scores(ok, topsis_weights)
                    best = ok[int(np.argmax(sc))]
                else:
                    best = _pick(ok, goal, surface, source)
                if ns != n_side:
                    notes.append(f"Frame reduced to {ns}×{ns} px so the frame time stays within "
                                 f"{max_frame_s:g} s (field of view {best.fov_nm / 1000:.2g} µm).")
                break
        if best is None:
            if D > 50 * feature_nm or D > 1e5:
                best = max(plans, key=lambda p: p.cnr)
                notes.append("No setting on this instrument reaches the Rose criterion for this sample; "
                             "showing the best available option.")
                break
            D *= 1.5
    if D > feature_nm * 1.001:
        notes.insert(0, f"A {feature_nm:g} nm feature cannot be imaged with this contrast on this SEM: the smallest "
                        f"feature that reaches the Rose criterion is ≈ {D:.2g} nm, so the plan below is for {D:.2g} nm. "
                        "Smaller features need TEM/STEM, or EDS/EBSD for chemistry.")
    best.warnings = notes + best.warnings
    if goal == "composition" and not has_bse:
        best.warnings.insert(0, "No BSE detector available: compositional contrast relies on weak SE material "
                                "contrast – consider EDS mapping.")
    best.requested_feature_nm, best.planned_feature_nm = float(feature_nm), D
    tops = topsis_scores(plans, topsis_weights)
    best.scan_table = [dict(E0_keV=p.E0_keV, detector=p.detector.split(" (")[0], probe_nm=round(p.probe_nm, 2),
                            bulk_contrast=p.bulk_contrast, retained_g=p.feature_fraction,
                            probe_inside_P=p.probe_fraction, contrast=p.contrast, Ip_nA=p.Ip_A * 1e9,
                            dwell_us=p.dwell_s * 1e6, frame_s=p.frame_time_s, cnr=p.cnr,
                            pixel_snr=p.pixel_snr, pixel_cnr=p.pixel_cnr, frames=p.frames, clean=p.clean,
                            topsis=tops[i], ok=_acceptable(p, D, max_frame_s)) for i, p in enumerate(plans)]
    return best, plans
