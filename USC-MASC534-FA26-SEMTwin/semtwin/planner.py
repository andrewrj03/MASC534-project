"""Acquisition planner: turns sample + goal into quantitative recommended imaging conditions.

Decision logic (every number is traceable to an equation in the README):

1. Detector:   composition -> solid-state BSE (Z contrast);  topography -> SE (ETD or in-lens).
2. Beam energy scan over candidate E0. For each E0 the Monte Carlo engine gives eta and the
   BSE lateral spread r50 for every phase; the optics model gives the probe size.
   Effective resolution:  d_eff = sqrt(d_p^2 + (2 r50_signal)^2)                      Eq. (11)
   (r50_signal = BSE exit radius for BSE imaging, ~1 nm SE1 escape for SE imaging).
3. Contrast:   composition -> C = |eta_i - eta_j| / max   (weakest phase pair);
               topography  -> C = sec(theta_min) - 1 relative to a flat surface.
4. Rose:       n_det = 25 / C^2; dwell / frame time from Eq. (10) at the largest current whose
               probe still satisfies d_p <= feature/3.
   Composition: feature contrast C_feat = C_bulk * f, where f is the fraction of BSEs that
   exit within the feature radius (from the MC exit-radius distribution)               Eq. (12)
5. Acceptable plans: Rose met within the frame-time budget, d_p <= feature/3, f >= 0.5.
   Composition: choose the highest C_feat (trade-off of Z contrast vs. interaction-volume
   dilution). Topography: choose the lowest kV (most surface-sensitive). If no plan is
   acceptable, show the best one with explicit limitation warnings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np

from .materials import get_material
from .montecarlo import bulk
from .analytical import kanaya_okayama_range_um, se_yield, eta_compound
from .optics import SOURCES, optimal_probe, max_current_for_probe
from .detection import (DETECTORS, weber_contrast, required_detected_counts, E_CHARGE)

CANDIDATE_KV = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0)


@lru_cache(maxsize=512)
def mc_summary(material_name: str, E0_keV: float, n: int = 800, seed: int = 7):
    """Cached small Monte Carlo run for spatial quantities (spread/depth), with eta for reference."""
    r = bulk(get_material(material_name), E0_keV, n_electrons=n, seed=seed, n_traj=0)
    radii = np.sort(np.hypot(r.bse_exit_xy_nm[:, 0], r.bse_exit_xy_nm[:, 1]))
    return dict(eta_mc=r.eta, eta_mc_std=r.eta_std, r50=r.bse_radius_nm(50), depth50=r.bse_depth_nm(50),
                depth95=r.depth_percentile_nm(95), radii=radii)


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


def evaluate(phases, feature_nm, goal, E0_keV, source="Schottky FEG", detector=None,
             Ip_A=None, dwell_s=None, n_side=1024, min_slope_deg=20.0, insulating=False,
             max_frame_s=60.0):
    """Evaluate one set of imaging conditions (user-chosen or candidate)."""
    src = SOURCES[source]
    if detector is None:
        detector = "Solid-state BSE (annular)" if goal == "composition" else (
            "In-lens / through-lens SE" if E0_keV <= 5 else "ETD (Everhart-Thornley, SE)")
    det = DETECTORS[detector]
    eta, delta, r50, d95, f = {}, {}, {}, {}, {}
    for p in phases:
        mc = mc_summary(p, float(E0_keV))
        # contrast uses the smooth mixing-rule eta (validated against the MC in validation/);
        # MC statistics (+/-0.015 at n=800) would otherwise swamp small Z differences
        e = eta_compound(get_material(p), max(E0_keV, 4.0))
        eta[p], r50[p], d95[p] = e, mc["r50"], mc["depth95"]
        f[p] = bse_fraction_within(mc["radii"], feature_nm / 2)
        delta[p] = float(se_yield(get_material(p), E0_keV, eta=e))
    frac = 1.0
    if det.signal == "BSE":
        C_bulk, pair = _phase_pair_contrast(eta)
        # Contrast dilution: only the fraction f of BSEs that exit through the feature carry
        # its signal; the rest exit through the surrounding matrix (Eq. 12)
        frac = min(f.values())
        C = C_bulk * frac
        yld = min(eta.values())
        spread = max(r50.values())
    else:
        C = 1.0 / np.cos(np.radians(min_slope_deg)) - 1.0
        if goal == "composition" and len(phases) > 1:
            C, pair = _phase_pair_contrast(delta)
        C_bulk = C
        yld = min(delta.values())
        spread = 1.0  # SE1 escape-limited (~1 nm); SE2 halo ignored for resolution
    pixel = feature_nm / 2.5          # Nyquist-type sampling: >= 2.5 px across smallest feature
    fov = pixel * n_side
    npix = n_side ** 2
    n_det = required_detected_counts(C) if C > 0 else np.inf
    eps = yld * det.collection_eff
    warnings = []
    if Ip_A is None:
        Ip_A = max_current_for_probe(feature_nm / 3.0, E0_keV, src)
        if Ip_A <= 0:
            Ip_A = 1e-12
            warnings.append("Source cannot form a probe smaller than feature/3 at this kV.")
        Ip_A = min(Ip_A, 20e-9)
    dp, alpha, parts = optimal_probe(Ip_A, E0_keV, src)
    if dwell_s is None:
        dwell_s = n_det / max(eps, 1e-9) * E_CHARGE / Ip_A
        dwell_s = float(np.clip(dwell_s, 50e-9, 1e-2))
    n_got = Ip_A * dwell_s / E_CHARGE * eps
    cnr = C * np.sqrt(n_got)
    d_eff = float(np.sqrt(dp ** 2 + (2 * spread) ** 2))
    frame = dwell_s * npix
    if E0_keV < det.min_kV:
        warnings.append(f"{detector} is inefficient below ~{det.min_kV:g} kV.")
    if det.signal == "BSE" and frac < 0.5:
        warnings.append(f"Only {frac:.0%} of BSEs exit through a {feature_nm:g} nm feature at {E0_keV:g} kV: "
                        f"contrast is diluted from {C_bulk:.3f} to {C:.3f} by the interaction volume.")
    if dp > feature_nm / 3:
        warnings.append(f"Probe ({dp:.1f} nm) is larger than feature/3.")
    if cnr < 5:
        warnings.append(f"Rose criterion not met (C*sqrt(n) = {cnr:.1f} < 5).")
    if frame > max_frame_s:
        warnings.append(f"Frame time {frame:.0f} s exceeds {max_frame_s:.0f} s; drift/contamination risk. "
                        "Use frame integration or a smaller frame.")
    if insulating and E0_keV > 2:
        warnings.append("Insulating sample: expect charging above the E2 crossover (~1-2 kV). "
                        "Coat (C/Au-Pd), use low-vacuum mode, or image at ~1 kV.")
    if C < 0.02 and det.signal == "BSE":
        warnings.append("BSE contrast < 2 %: phases have very similar mean Z; consider EDS/EBSD.")
    return Plan(goal=goal, detector=detector, E0_keV=float(E0_keV), Ip_A=float(Ip_A), probe_nm=dp,
                alpha_mrad=alpha * 1e3, pixel_nm=pixel, fov_nm=fov, n_pixels=npix, dwell_s=float(dwell_s),
                frame_time_s=float(frame), contrast=float(C), n_det_per_pixel=float(n_got), cnr=float(cnr),
                bulk_contrast=float(C_bulk), feature_fraction=float(frac),
                d_eff_nm=d_eff, signal_spread_nm=float(spread), depth95_nm=d95, eta=eta, delta=delta,
                warnings=warnings)


def recommend(phases, feature_nm, goal="composition", source="Schottky FEG", insulating=False,
              n_side=1024, min_slope_deg=20.0, max_frame_s=60.0, candidates=CANDIDATE_KV):
    """Scan beam energies and return (best Plan, list of all evaluated Plans)."""
    plans = []
    for E0 in candidates:
        if goal == "composition" and E0 < DETECTORS["Solid-state BSE (annular)"].min_kV:
            continue
        if goal == "topography" and E0 > 15:
            continue
        plans.append(evaluate(phases, feature_nm, goal, E0, source=source, insulating=insulating,
                              n_side=n_side, min_slope_deg=min_slope_deg, max_frame_s=max_frame_s))
    ok = [p for p in plans if p.cnr >= 5 and p.frame_time_s <= max_frame_s
          and p.probe_nm <= feature_nm / 3 * 1.01 and p.feature_fraction >= 0.5]
    if insulating:
        ok_low = [p for p in ok if p.E0_keV <= 2]
        ok = ok_low or ok
    if ok:
        # among acceptable plans prefer the highest contrast (BSE) / lowest kV (topography),
        # then the shortest frame time
        if goal == "composition":
            # highest feature contrast (balances Z contrast vs. interaction-volume dilution)
            best = max(ok, key=lambda p: (round(p.contrast, 3), -p.frame_time_s))
        else:
            best = min(ok, key=lambda p: (p.E0_keV, p.frame_time_s))
    else:
        best = max(plans, key=lambda p: (p.contrast if goal == "composition" else -p.d_eff_nm,
                                         -p.frame_time_s))
        best.warnings.insert(0, "No candidate satisfies all criteria; showing the best-resolution option.")
    best.scan_table = [dict(E0_keV=p.E0_keV, d_eff_nm=p.d_eff_nm, probe_nm=p.probe_nm,
                            spread_nm=p.signal_spread_nm, bulk_contrast=p.bulk_contrast,
                            feature_fraction=p.feature_fraction, contrast=p.contrast, Ip_nA=p.Ip_A * 1e9,
                            dwell_us=p.dwell_s * 1e6, frame_s=p.frame_time_s, cnr=p.cnr,
                            ok=p in ok) for p in plans]
    return best, plans
