"""EDS acquisition planner (MASC 534 Lec 19-21).

For each element of interest:
  * beam energy: overvoltage U = E0 / E_c >= U_min (default 2) on every line                         (21)
  * generated X-rays per electron: MC K-shell ionisations x fluorescence yield omega (Sec. 1.1, Eq. S4)
  * detected rate per nA:   R_el = (I / e) * N_x,el * (Omega / 4 pi),   Omega = A / d^2   [sr]        (22)
  * probe current: like an operator, the LOWEST setting on the instrument's current ladder that gives a 1 % spot
    analysis of the weakest line within ~30 s and a 256^2 map (>= 25 counts/pixel) within ~10 min, without the
    dead time of a paralysable detector exceeding 30 %:  dead fraction = 1 - exp(-ICR * tau)
    (SDD tau ~ 2 us, Si(Li) ~ 20 us; Lec 21). Pushing the detector to its dead-time limit maximises throughput but
    needs tens of nA on a sample that emits plenty of X-rays, which costs probe size, damage and contamination.   (23)
  * live time for relative precision p on a peak with N counts (Poisson, Lec 18):  N = 1 / p^2      (24)
  * spatial resolution: X-ray generation range (Anderson-Hasler, Eq. 7) for the softest line.
Peak counts only (no background subtraction). Lines above 1 keV use generated intensities (absorption small at these
energies); soft lines (< 1 keV) are scaled by the detector-window + absorption efficiency measured at 5 kV on the NIST
low-voltage archive (SOFT_LINE_EFFICIENCY). Validated there (validation/nist_5kev_eds.py): MC k-ratios Al2O3/Al and
SiO2/Si within 2-4 %, total/peak count ratio 1.5-1.9 (CONTINUUM_FACTOR 2), SDD process times 0.5-10 us (2 us used).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np

from .materials import get_material, ELEMENTS
from .montecarlo import bulk
from .analytical import anderson_hasler_xray_range_um
from .components import line_energy_keV
from .detection import EDS_PROCESS_TIME, SDD, E_CHARGE
from .optics import SOURCES, max_current_for_probe

CANDIDATE_KV = (3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)
CONTINUUM_FACTOR = 2.0       # total input count rate ~ 2 x sum of characteristic peaks (continuum + other lines)
# instrument current ladder (Thermo Fisher FEG: the imaging ladder continued to EDS / EBSD currents)
EDS_I_LADDER = (0.1e-9, 0.2e-9, 0.4e-9, 0.8e-9, 1.6e-9, 3.2e-9, 6.4e-9, 13e-9, 26e-9, 51e-9, 100e-9)
SOFT_LINE_KEV = 1.0          # below this, matrix absorption and the detector window remove part of the X-rays
SOFT_LINE_FACTOR = 0.1       # old fixed detected/generated factor, kept for reference (replaced by SOFT_LINE_EFFICIENCY)
# Detected / generated for soft lines RELATIVE to the 1.2-1.8 keV K lines (Mg, Al, Si), measured at E0 = 5 kV on
# three SDDs with thin polymer / Si3N4 windows (NIST low-voltage archive, Newbury & Ritchie; validation/nist_5kev_eds.py):
# B K 0.10-0.14, C K 0.33-0.72 (median 0.51), O K in MgO / Al2O3 / SiO2 0.45-0.69 (median 0.53). Interpolated in ln E.
SOFT_LINE_EFFICIENCY = ((0.183, 0.12), (0.277, 0.51), (0.525, 0.53), (1.0, 1.0))
SOFT_LINE_EFF_KV = 5.0       # the measurements' beam energy; above it the X-rays are made deeper and absorbed more
# The same efficiency at 20 kV, measured on the TESCAN PulseTor SDD of the NIST PGM-ore data set (pure C, MgO standards
# and the map's oxide phases; validation/nist_pgm_map.py). On that detector C K fell from 0.33 (5 kV) to 0.15 and O K
# from 0.69 to 0.22: x0.44 and x0.32. Applied to the 5 kV table; B K scaled like C K. Interpolated in ln E0 between
# 5 and 20 kV; held at the 20 kV values above (then flagged as an upper bound).
SOFT_LINE_EFFICIENCY_20KV = ((0.183, 0.05), (0.277, 0.22), (0.525, 0.17), (1.0, 1.0))
SOFT_LINE_EFF_KV_HIGH = 20.0
# Accuracy of standards-based quantification at 5 kV (DTSA-II, NIST archive, 179 element results in 82 materials):
# normalized mass fraction relative error |RDEV|, median and 95th percentile, by line energy band.
NIST_5KV_ACCURACY = {"all": (1.3, 4.4), "soft_lt_0.4keV": (3.5, 7.5), "0.4_to_1keV": (1.2, 4.4), "ge_1keV": (1.1, 3.4)}
SYSTEMATIC_REL = 0.015       # add in quadrature to the counting sigma: gives 94 % coverage at 2 sigma on that archive
# Low-voltage EDS (E0 = 5 kV): L and M lines of transition and heavy elements. Net peak rate of the PURE element
# relative to pure Si K on the same detector, median over the NIST archive's SDDs (validation/data/
# nist_5kev_standards.csv). Columns: line, line energy keV, ionisation edge keV (L3 / M5), relative rate.
LOW_KV = 5.0
LOW_KV_LINES = {
    "Ti": ("Lα", 0.452, 0.454, 0.096), "Cr": ("Lα", 0.573, 0.574, 0.249), "Mn": ("Lα", 0.637, 0.639, 0.236),
    "Fe": ("Lα", 0.705, 0.707, 0.512), "Ni": ("Lα", 0.851, 0.853, 0.938), "Cu": ("Lα", 0.930, 0.933, 1.221),
    "Zn": ("Lα", 1.012, 1.022, 1.312), "Ge": ("Lα", 1.188, 1.217, 1.289), "As": ("Lα", 1.282, 1.324, 1.169),
    "Se": ("Lα", 1.379, 1.434, 1.104), "Zr": ("Lα", 2.042, 2.222, 0.428), "Mo": ("Lα", 2.293, 2.520, 0.292),
    "Ag": ("Lα", 2.984, 3.351, 0.092), "Cd": ("Lα", 3.133, 3.538, 0.068), "Sn": ("Lα", 3.444, 3.929, 0.045),
    "Te": ("Lα", 3.769, 4.341, 0.021), "W": ("Mα", 1.775, 1.809, 0.602), "Au": ("Mα", 2.123, 2.206, 0.430),
    "Bi": ("Mα", 2.423, 2.580, 0.248)}
# L/M lines of heavy elements whose K line cannot be excited (K edge x U_min > 30 kV), measured on pure standards at
# 20 kV (NIST PGM-ore data set, TESCAN PulseTor SDD): rate relative to pure Si K at the same beam energy.
HEAVY_LINES = {20.0: {"Pt": (("Mα", 2.048, 2.122, 0.320), ("Lα", 9.442, 11.564, 0.051))}}
# Continuum (Kramers): detected background per electron per keV into 4 pi = K_CONTINUUM * Zbar * (E0 - E) / E.
# Fitted on the NIST PGM-ore map (5 phases, Zbar 6-19, 2-12 keV, 20 kV): 1.5e-6, phase-to-phase spread ~x1.5.
K_CONTINUUM = 1.5e-6
MDL_SPOT_S = 100.0           # live time used for the quoted spot detection limit
# Pulse-processor settings: process time tau (paralysable) measured from the archive's dead fractions.
PROCESS_TIMES_S = {"Fast (≈0.5 µs, highest throughput)": 0.5e-6, "Medium (≈2 µs, default)": 2e-6,
                   "High resolution (≈6 µs)": 6e-6}
SPOT_TIME_TARGET_S = 30.0    # live time for a 1 % spot analysis of the weakest line
MAP_TIME_TARGET_S = 600.0    # real time for a 256^2 map with >= map_counts counts/pixel of the weakest line


def edge_keV(sym):
    nm, El = line_energy_keV(ELEMENTS[sym][0])
    if nm == "Kα" and ELEMENTS[sym][3]:
        return nm, El, ELEMENTS[sym][3]
    return nm, El, El * (1.13 if nm == "Kα" else 1.16)


def soft_line_efficiency(E_line_keV, E0_keV=SOFT_LINE_EFF_KV):
    """Measured detected/generated efficiency of a soft line relative to 1.2-1.8 keV K lines, at beam energy E0
    (SOFT_LINE_EFFICIENCY at 5 kV, SOFT_LINE_EFFICIENCY_20KV at 20 kV, ln-E0 interpolation between)."""
    def tab(t):
        E, f = np.array(t).T
        return float(np.interp(np.log(max(E_line_keV, E[0])), np.log(E), f))
    lo, hi = tab(SOFT_LINE_EFFICIENCY), tab(SOFT_LINE_EFFICIENCY_20KV)
    w = np.clip(np.log(E0_keV / SOFT_LINE_EFF_KV) / np.log(SOFT_LINE_EFF_KV_HIGH / SOFT_LINE_EFF_KV), 0.0, 1.0)
    return float(np.exp((1 - w) * np.log(lo) + w * np.log(hi)))


def continuum_cps(material, E_line_keV, E0_keV, I_A, omega_sr, live_frac=1.0):
    """Detected continuum counts/s in a 1.2-FWHM window at E_line (Kramers, K_CONTINUUM fitted on the NIST PGM map)."""
    mat = get_material(material)
    zbar = sum(w * ELEMENTS[s_][0] for s_, w in mat.composition.items())
    El = max(E_line_keV, 0.2)
    dE = max(np.sqrt(0.133 ** 2 + 2.45e-3 * (El - 5.899)), 0.06) * 1.2
    return K_CONTINUUM * zbar * max(E0_keV - El, 0.0) / El * dE * I_A / E_CHARGE * omega_sr / (4 * np.pi) * live_frac


def detection_limit_wt_pct(pure_cps, bg_cps, t_s):
    """Minimum detectable mass fraction (%), 3.29 sqrt(B) criterion, for a line whose pure-element rate is pure_cps."""
    return 100 * 3.29 * np.sqrt(max(bg_cps * t_s, 1.0)) / (pure_cps * t_s)


def expected_accuracy(lines):
    """Expected relative error of the normalized mass fraction for each line (NIST 5 kV archive): median, 95 %."""
    out = {}
    for l in lines:
        El = l["E_line_keV"]
        key = "soft_lt_0.4keV" if El < 0.4 else "0.4_to_1keV" if El < 1.0 else "ge_1keV"
        out[l["element"]] = NIST_5KV_ACCURACY[key]
    return out


@lru_cache(maxsize=256)
def xray_yield(material, E0_keV, n=3000):
    """Generated K-line photons per incident electron for each element of a bulk material (MC tally)."""
    mat = get_material(material)
    r = bulk(mat, E0_keV, n_electrons=n, seed=23, n_traj=0, xray_elements=tuple(mat.symbols))
    return {ln.split()[0]: float(v) for ln, v in zip(r.xray_lines, r.xray_total)} if r.xray_lines else {}


@dataclass
class EDSPlan:
    detector: str
    E0_keV: float
    Ip_A: float
    icr_cps: float
    ocr_cps: float
    dead_fraction: float
    solid_angle_sr: float
    lines: list                # dicts per element
    xray_range_nm: float
    pixel_nm: float
    map_pixels: int
    map_dwell_s: float
    map_time_s: float
    warnings: list = field(default_factory=list)


def plan_eds(materials, elements, feature_nm, source="Schottky FEG", detector=SDD, area_mm2=30.0,
             distance_mm=40.0, U_min=2.0, target_dead=0.30, precision=0.01, map_side=256, map_counts=25,
             I_max=None, low_kv=False, tau_s=None, si_rate_cps_per_nA=None):
    """I_max: current ceiling (e.g. 0.1 nA for charging or beam-sensitive samples).
    low_kv: analyse at 5 kV, using L/M lines of transition and heavy elements (measured NIST yields, LOW_KV_LINES).
    tau_s: pulse-processor process time (default: the detector's, SDD 2 us).
    si_rate_cps_per_nA: net Si K rate measured on pure Si at 5 kV on YOUR detector; sets the effective solid angle."""
    warnings = []
    els = [e for e in elements if ELEMENTS[e][0] >= 4]
    info = {e: edge_keV(e) for e in els}
    lowl = set()
    if low_kv:
        E0 = LOW_KV
        for e in els:
            if e in LOW_KV_LINES and info[e][2] * 1.25 > E0:      # K line not usefully excited: use the L/M line
                nm, El, Ec, _ = LOW_KV_LINES[e]
                info[e] = (nm, El, Ec)
                lowl.add(e)
        weak = [e for e in els if e not in lowl and info[e][2] * 1.25 > E0]
        if weak:
            warnings.append(f"{', '.join(weak)}: no K line excited at {E0:g} kV and no measured L/M yield in the "
                            "NIST table; measure a standard or use the overvoltage mode.")
    heavy = set()
    if not low_kv:
        for e in els:
            if info[e][0] != "Kα" or info[e][2] * U_min > CANDIDATE_KV[-1]:     # MC tallies K lines only
                opts = [ln for kv, tab in HEAVY_LINES.items() if e in tab for ln in tab[e]
                        if ln[2] * U_min <= CANDIDATE_KV[-1]]
                if not opts and e in LOW_KV_LINES:
                    opts = [LOW_KV_LINES[e]]
                if opts:
                    nm, El, Ec, _ = max(opts, key=lambda t: t[3])
                    info[e] = (nm, El, Ec)
                    heavy.add(e)
    if low_kv:
        pass
    else:
        need = max((U_min * v[2] for v in info.values()), default=5.0)
        E0 = next((k for k in CANDIDATE_KV if k >= need), CANDIDATE_KV[-1])
        if need > CANDIDATE_KV[-1]:
            warnings.append(f"Overvoltage {U_min} needs {need:.1f} kV; using {E0:g} kV.")
    omega_sr = area_mm2 / distance_mm ** 2
    if si_rate_cps_per_nA:
        omega_sr = si_rate_cps_per_nA / (xray_yield("Si", LOW_KV)["Si"] * 1e-9 / E_CHARGE / (4 * np.pi))
    geom = omega_sr / (4 * np.pi)
    # generated photons per electron, element by element, averaged over the phases that contain it
    per_e = {}
    for e in els:
        vals = [xray_yield(m, E0).get(e) for m in materials if e in get_material(m).symbols]
        vals = [v for v in vals if v is not None]
        per_e[e] = float(np.mean(vals)) if vals else None
    rate_per_nA = {e: (v * 1e-9 / E_CHARGE * geom if v is not None else None) for e, v in per_e.items()}
    if lowl:
        # measured pure-element rate relative to pure Si K, scaled by the mass fraction (k ~ C; matrix effects ignored)
        si_ref = xray_yield("Si", LOW_KV)["Si"] * 1e-9 / E_CHARGE * geom
        for e in lowl:
            fr = [get_material(m).composition[e] for m in materials if e in get_material(m).symbols]
            rate_per_nA[e] = LOW_KV_LINES[e][3] * si_ref * (float(np.mean(fr)) if fr else 1.0)
    if heavy:
        si_ref_E0 = xray_yield("Si", E0)["Si"] * 1e-9 / E_CHARGE * geom
        for e in heavy:
            rel = next((ln[3] for tab in HEAVY_LINES.values() if e in tab for ln in tab[e] if ln[0] == info[e][0]),
                       LOW_KV_LINES.get(e, (0, 0, 0, None))[3])
            fr = [get_material(m).composition[e] for m in materials if e in get_material(m).symbols]
            rate_per_nA[e] = rel * si_ref_E0 * (float(np.mean(fr)) if fr else 1.0)
        warnings.append(f"{', '.join(sorted(heavy))}: K line out of reach; measured on "
                        + ", ".join(f"{e} {info[e][0]}" for e in sorted(heavy)) + " with the yield of a pure standard "
                        "relative to Si K (NIST data, measured at "
                        + ", ".join(sorted({f'{kv:g}' for kv, tab in HEAVY_LINES.items() for e in heavy if e in tab}
                                           | ({'5'} if any(e not in t for e in heavy for t in HEAVY_LINES.values())
                                              else set()))) + " kV) × mass fraction.")
    soft = {e for e in els if info[e][1] < SOFT_LINE_KEV and e not in lowl and e not in heavy}
    # soft lines lose X-rays to absorption in the sample (Lec 20) and to the detector window: their detected rate is
    # the generated rate x the efficiency measured at 5 kV (SOFT_LINE_EFFICIENCY). Above 5 kV they are generated deeper
    # and absorbed more, so the rate is then an upper bound. The current is set by the harder lines when there are any.
    for e in soft:
        if rate_per_nA.get(e):
            rate_per_nA[e] *= soft_line_efficiency(info[e][1], E0)
    hard_rates = [rate_per_nA[e] for e in els if e not in soft and rate_per_nA.get(e)]
    soft_rates = [rate_per_nA[e] for e in soft if rate_per_nA.get(e)]
    tau = tau_s or EDS_PROCESS_TIME.get(detector, 2e-6)
    icr_target = -np.log(1 - target_dead) / tau
    peak_sum = sum(v for v in rate_per_nA.values() if v)
    I_probe_max = max_current_for_probe(max(feature_nm, 10.0), E0, SOURCES[source])
    if peak_sum <= 0:
        warnings.append("No K lines modelled for these elements (L/M lines are not tallied by the MC): rates "
                        "below cannot be computed; kV and spatial resolution still apply.")
        I_A = 1e-9
    else:
        weakest = min(hard_rates) if hard_rates else min(soft_rates)      # cps per nA
        ladder = [I for I in EDS_I_LADDER if (I_probe_max <= 0 or I <= I_probe_max)
                  and (I_max is None or I <= I_max * 1.001)] or [EDS_I_LADDER[0]]
        I_A, fast = None, False
        for I in ladder:
            icr_I = CONTINUUM_FACTOR * peak_sum * I / 1e-9
            if 1 - np.exp(-icr_I * tau) > target_dead + 1e-9:
                break
            live_I = np.exp(-icr_I * tau)
            r_w = weakest * I / 1e-9 * live_I
            I_A = I
            if (1 / precision ** 2) / r_w <= SPOT_TIME_TARGET_S and \
                    map_counts / r_w * map_side ** 2 / live_I <= MAP_TIME_TARGET_S:
                fast = True
                break
        if I_A is None:
            I_A = ladder[0]
        if not fast:
            warnings.append("The X-ray rate is low: even at the highest usable current (dead time <= "
                            f"{target_dead:.0%}, probe below the feature size) the map takes longer than "
                            f"{MAP_TIME_TARGET_S / 60:.0f} min. Bin pixels or map a smaller area.")
    icr = CONTINUUM_FACTOR * peak_sum * I_A / 1e-9
    ocr = icr * np.exp(-icr * tau)
    live_frac = np.exp(-icr * tau)
    lines = []
    # spatial resolution: softest line (lowest edge) has the largest generation range
    Rx = []
    for e in els:
        nm, El, Ec = info[e]
        U = E0 / Ec
        r = rate_per_nA.get(e)
        rate = r * I_A / 1e-9 * live_frac if r else None
        t_spot = (1 / precision ** 2) / rate if rate else None
        mats_with = [m for m in materials if e in get_material(m).symbols] or materials
        rx = max(anderson_hasler_xray_range_um(get_material(m), E0, Ec) for m in mats_with) * 1e3
        Rx.append(rx)
        lines.append(dict(element=e, line=nm, E_line_keV=El, E_edge_keV=Ec, U=U, rate_cps=rate,
                          live_time_s=t_spot, xray_range_nm=rx, modelled=r is not None, soft=e in soft,
                          upper_bound=e in soft and E0 > SOFT_LINE_EFF_KV_HIGH + 1.0,
                          measured_low_kv=e in lowl, measured_lm=e in heavy))
        if U < 1.5:
            warnings.append(f"{e} {nm}: overvoltage only {U:.2f} – weak excitation.")
    if lowl:
        warnings.append(f"Low-voltage analysis at {E0:g} kV: {', '.join(sorted(lowl))} measured on their L/M lines, "
                        "rates from pure-element standards on three SDDs (NIST archive) × mass fraction. Standards-based "
                        "quantification of these lines at 5 kV gave a median ±1.2 % error there; L lines of Ti–Zn sit "
                        "among the C, N, O K lines, so check overlaps (e.g. Ti L / N K, Cr L / O K).")
        tiny = [e for e in lowl if LOW_KV_LINES[e][3] < 0.1]
        if tiny:
            warnings.append(f"{', '.join(sorted(tiny))}: weak at 5 kV (< 10 % of Si K per unit mass; overvoltage of "
                            "the L/M edge is low): expect long live times.")
    xr = max(Rx) if Rx else 0.0
    if xr > feature_nm:
        alt = ""
        if not low_kv and E0 > LOW_KV:
            try:
                lk = plan_eds(materials, elements, feature_nm, source, detector, area_mm2, distance_mm, U_min,
                              target_dead, precision, map_side, map_counts, I_max, True, tau_s, si_rate_cps_per_nA)
                if all(l["rate_cps"] for l in lk.lines) and lk.xray_range_nm < 0.7 * xr:
                    alt = (f" The low-voltage mode (5 kV, L/M lines) shrinks it to {lk.xray_range_nm:.0f} nm at "
                           f"{lk.Ip_A * 1e9:.3g} nA.")
            except Exception:
                pass
        warnings.append(f"X-ray range ({xr:.0f} nm) exceeds the smallest feature ({feature_nm:g} nm): the spectrum "
                        "will include signal from the surroundings. Lower kV (using L/M lines for heavy elements) "
                        "or analyse a thin lamella." + alt)
    pixel = max(xr / 2.0, feature_nm / 2.5)
    if soft:
        acc = expected_accuracy([l for l in lines if l["soft"]])
        warnings.append(f"{', '.join(sorted(soft))}: soft line(s) below {SOFT_LINE_KEV:g} keV. Their rate includes the "
                        "detector-window and sample-absorption losses measured on NIST SDDs: at 5 kV B K ≈ 12 %, C K and O K "
                        "≈ 50 % of a 1–2 keV line; at 20 kV C K ≈ 22 %, O K ≈ 17 % (X-rays made deeper, absorbed more); "
                        f"here at {E0:g} kV: " + ", ".join(f"{e} {soft_line_efficiency(info[e][1], E0):.0%}"
                                                          for e in sorted(soft)) + ". "
                        + ("At this beam energy the X-rays come from deeper and are absorbed more, so the rate is an "
                           "upper bound and the live time a lower bound. " if E0 > SOFT_LINE_EFF_KV_HIGH + 1.0 else "")
                        + "Expected relative error of the quantified fraction (median, NIST 5 kV archive): "
                        + ", ".join(f"{e} ±{acc[e][0]:.1f} %" for e in sorted(acc))
                        + ". Current and map time are set by the harder lines"
                        + ("." if hard_rates else ", here by the soft lines."))
    rates = [l["rate_cps"] for l in lines if l["rate_cps"] and not l["soft"]] or \
            [l["rate_cps"] for l in lines if l["rate_cps"]]
    dwell = (map_counts / min(rates)) if rates else 1e-3
    # detection limits (3.29 sqrt(B) criterion): spot of MDL_SPOT_S and one map pixel at the planned dwell
    for l in lines:
        e = l["element"]
        mats_with = [m for m in materials if e in get_material(m).symbols]
        if not l["rate_cps"] or not mats_with:
            l["mdl_spot_wt_pct"] = l["mdl_map_pixel_wt_pct"] = None
            continue
        frac = float(np.mean([get_material(m).composition[e] for m in mats_with]))
        bg_cps = continuum_cps(mats_with[0], l["E_line_keV"], E0, I_A, omega_sr, live_frac)
        pure_cps = l["rate_cps"] / frac
        l["mdl_spot_wt_pct"] = detection_limit_wt_pct(pure_cps, bg_cps, MDL_SPOT_S)
        l["mdl_map_pixel_wt_pct"] = detection_limit_wt_pct(pure_cps, bg_cps, dwell)
    map_time = dwell * map_side ** 2 / live_frac if rates else np.nan
    if map_time > 3600:
        warnings.append(f"A {map_side}² map with ≥ {map_counts} counts/pixel for the weakest line takes "
                        f"{map_time / 3600:.1f} h – bin pixels, reduce the map or accept fewer counts.")
    return EDSPlan(detector, E0, I_A, icr, ocr, 1 - live_frac, omega_sr, lines, xr, pixel, map_side ** 2, dwell,
                   map_time, warnings)
