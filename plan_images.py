"""Simulated micrographs for an imaging plan (used by the app's imaging-plan tab and by the image gallery check).

One function, `plan_image`, turns an ExperimentSetup + a Plan into the image the planner's settings would give:
phantom (test pattern or particles), image formation (imaging.render), and the display stretch.
"""
from __future__ import annotations

import numpy as np

from .materials import get_material
from .analytical import se_yield, kanaya_okayama_range_um
from .detection import DETECTORS, bse_dqe
from .planner import mc_summary, eta_for, bse_contrast_r50_nm, thickness_response
from .imaging import (default_phantom, particle_phantom, microstructure_phantom, render, display_image,
                      feature_detectability, measure_image_quality, IMAGE_CALIBRATION, INSULATING,
                      PHANTOM_CALIBRATION, DISPLAY_LEVELS_BY_SIGNAL)

NPIX = 256


FOV_FEATURES = 14.0          # test-pattern field of view, in units of the feature size
FOV_PARTICLES = 25.0         # particle field of view, in units of the particle size
NPIX_MIN, NPIX_MAX = 32, 512


def planned_field_nm(plan, npix=NPIX):
    """Field of a npix x npix crop of the planned frame, sampled at the PLAN's pixel size: each simulated pixel then
    receives the planned dose over the planned area. (Drawing a smaller field with finer pixels at the same dwell
    would put (pixel ratio)^2 more electrons on every feature and flatter weak settings.)"""
    return float(npix * plan.pixel_nm)


def phantom_for(setup, feature_nm, signal, npix=NPIX, fov_nm=None):
    """Test sample for this setup. Particles: faceted particles on the substrate (appearance calibrated on real
    images). Otherwise: a polished multiphase microstructure with inclusions graded 0.5x-4x the feature size,
    plus a bump and a scratch for topography."""
    phases = setup.imaged_materials()
    if setup.sample_type == "Particles on substrate":
        substrate = setup.substrate or "C"
        parts = [p for p in dict.fromkeys(setup.phases) if p != substrate] or [setup.phases[0]]
        p_size = float(setup.particle_nm)
        return particle_phantom(fov_nm or FOV_PARTICLES * p_size, npix, parts, substrate, p_size, 0.6, 0.25, seed=2,
                                **PHANTOM_CALIBRATION[signal]), True
    distinct = len(set(phases)) > 1
    return microstructure_phantom(feature_nm, phases if distinct else phases * 2, npix=npix, fov_nm=fov_nm), False


def plan_image(setup, plan, feature_nm, score_goal="composition", bse_profile=None, insulating=False,
               frames=None, seed=0, npix=None):
    """Simulate the image for `plan`. Returns dict(display, counts, phantom, particles, vis, quality)."""
    det = DETECTORS[plan.detector]
    frames = int(getattr(plan, "frames", 1) or 1) if frames is None else int(frames)
    fov = None
    if npix is None:                     # default: a 256 x 256 crop of the planned frame, at the planned pixel size
        npix = NPIX
        fov = planned_field_nm(plan, npix)
    ph, particles = phantom_for(setup, feature_nm, det.signal, npix, fov)
    E0 = float(plan.E0_keV)
    etas = [eta_for(p, E0) for p in ph.phase_names]
    d1 = [se_yield(get_material(p), E0, eta=0.0) for p in ph.phase_names]
    Zs = [get_material(p).mean_Z for p in ph.phase_names]
    r50 = max(mc_summary(p, E0)["r50"] for p in ph.phase_names)
    kw = dict(E0_keV=E0, Ip_A=plan.Ip_A, dwell_s=plan.dwell_s, detector_signal=det.signal,
              collection_eff=det.collection_eff, probe_nm=plan.probe_nm, bse_r50_nm=r50,
              dqe=bse_dqe(det, E0, plan.Ip_A, bse_profile), noise_floor_frac=det.noise_floor_frac,
              scan_tau_dwell=det.scan_tau_dwell, acquisition_blur_px=det.acquisition_blur_px, frames=frames,
              seed=seed)
    if particles:
        cal = dict(IMAGE_CALIBRATION[det.signal])
        ins = [n for n in ph.phase_names[1:] if n in INSULATING or insulating]
        if not (det.signal == "SE" and ins):
            cal.update(charging=0.0, insulator_se_boost=1.0)
        # detector collection shading was measured over 256-px tiles of the calibration images (SE 562 nm px,
        # BSE 193 nm px); over a smaller field the collection efficiency is uniform
        cal_field = 256 * (562.0 if det.signal == "SE" else 193.0)
        cal["collection_shading"] = cal.get("collection_shading", 0.0) * min(1.0, ph.fov_nm / cal_field)
        R = max(kanaya_okayama_range_um(get_material(n), E0) for n in ph.phase_names[1:]) * 1e3
        # BSE material contrast is set by where the beam lands (the particle), not by how far BSEs leave the
        # substrate: use the Monte Carlo feature-retention blur, as for embedded features (the SE2 halo keeps r50)
        kw.update(cal, range_nm=0.5 * R, insulating_phases=tuple(ins),
                  bse_contrast_r50_nm=bse_contrast_r50_nm(ph.phase_names, E0, float(setup.particle_nm)),
                  thickness_response={k: thickness_response(n, ph.phase_names[0], E0)
                                      for k, n in enumerate(ph.phase_names) if k > 0})
    else:
        R = max(kanaya_okayama_range_um(get_material(n), E0) for n in ph.phase_names) * 1e3
        kw.update(bse_contrast_r50_nm=bse_contrast_r50_nm(ph.phase_names, E0, feature_nm),
                  etd_directionality=0.3 if det.name.startswith("ETD") else 0.0,
                  edge_gain=0.5 if det.signal == "SE" else 0.0, range_nm=0.5 * R,
                  # annular / in-lens BSE detectors above the sample: weak tilt response (calibrated, Sec. 3.5)
                  bse_tilt_weight=IMAGE_CALIBRATION["BSE"]["bse_tilt_weight"])
    out = render(ph, etas, Zs, d1, **kw)
    if particles:
        disp = display_image(out["counts"], ph, DISPLAY_LEVELS_BY_SIGNAL[det.signal])
    else:
        disp = display_image(out["counts"], mask=getattr(ph, "display_mask", None))
    q = measure_image_quality(out, ph)
    if not particles and score_goal == "composition":
        from .imaging import measure_edge_width
        q["edge_20_80_nm"] = measure_edge_width(out["expected"], ph)
    if particles:
        from .real_images import measure_image
        mi = measure_image(out["counts"], ph.pixel_nm)
        vis = [dict(name="particles", size_nm=float(setup.particle_nm), dprime=mi["cnr_per_pixel"],
                    detected=mi["cnr_per_pixel"] >= 5, edge_nm=mi["edge_sigma_nm"])]
    else:
        vis = feature_detectability(
            ph, lambda p: render(p, etas, Zs, d1, **dict(kw, noise=False))["expected"] * kw["dqe"], score_goal)
    return dict(display=disp, counts=out["counts"], phantom=ph, particles=particles, vis=vis, quality=q)
