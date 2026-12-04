"""Imaging-plan images: the planner aims for a clean image, and the simulated micrographs are displayed correctly."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from semtwin import sample_setup as ss  # noqa: E402
from semtwin.detection import DEFAULT_BSE_PROFILE, T2  # noqa: E402
from semtwin.planner import recommend, evaluate, PIXEL_SNR_CLEAN  # noqa: E402
from semtwin.plan_images import plan_image  # noqa: E402
from semtwin.imaging import microstructure_phantom, display_image  # noqa: E402


def _setup(**k):
    s = ss.ExperimentSetup()
    for a, b in k.items():
        setattr(s, a, b)
    return s


CASES = [dict(phases=["Al", "Al2Cu (θ phase)"], feature_nm=500),
         dict(phases=["Fe", "Fe3C (cementite)"], feature_nm=300),
         dict(phases=["Si"], goal="Surface topography / morphology", feature_nm=200)]


@pytest.mark.parametrize("kw", CASES)
def test_recommendation_gives_clean_image(kw):
    s = _setup(**kw)
    ph = s.imaged_materials()
    best, _ = recommend(ph, s.feature_nm, s.planner_goal, s.source, False, s.n_side, 20, s.max_frame_s,
                        detectors=s.imaging_detectors, bse_profile=DEFAULT_BSE_PROFILE)
    assert best.clean and best.pixel_snr >= PIXEL_SNR_CLEAN
    r = plan_image(s, best, s.feature_nm, "composition" if len(set(ph)) > 1 else "topography", DEFAULT_BSE_PROFILE)
    assert r["quality"]["pixel_snr"] >= 0.8 * PIXEL_SNR_CLEAN          # the simulated image agrees
    assert r["display"].min() >= 0 and r["display"].max() <= 1


def test_se_material_contrast_signs_partly_cancel():
    """Al emits more SE1, Cu more SE2 (it backscatters more): the SE contrast is far below the BSE contrast."""
    se = evaluate(["Al", "Cu"], 500, "composition", 15.0, detector=T2, Ip_A=1.6e-9, dwell_s=3e-6)
    from semtwin.detection import T1
    bse = evaluate(["Al", "Cu"], 500, "composition", 15.0, detector=T1, Ip_A=1.6e-9, dwell_s=3e-6)
    assert se.bulk_contrast < 0.5 * bse.bulk_contrast


def test_microstructure_has_graded_test_features_and_is_not_inverted():
    ph = microstructure_phantom(200, ["Al", "Cu"], npix=128)
    names = [n for n, m, k in ph.features]
    assert sum(n.startswith("inclusion") for n in names) == 4 and "bump" in names and "scratch" in names
    # features DARKER than the matrix must stay darker on screen (no inverted contrast)
    counts = np.where(ph.phase > 0, 80.0, 100.0) + np.random.default_rng(0).normal(0, 1, ph.phase.shape)
    d = display_image(counts, mask=ph.display_mask)
    assert np.median(d[ph.phase > 0]) < np.median(d[ph.phase == 0])
    d2 = display_image(counts, ph)          # operator map must not invert either
    assert np.median(d2[ph.phase > 0]) < np.median(d2[ph.phase == 0])


def test_particles_do_not_include_the_substrate_as_a_particle_phase():
    s = _setup(sample_type="Particles on substrate", phases=["Au"], substrate="C", particle_nm=50, feature_nm=50,
               goal="Particle size & shape")
    p = evaluate(s.imaged_materials(), 50, "topography", 5.0, detector=T2, Ip_A=1.6e-9, dwell_s=3e-6)
    r = plan_image(s, p, 50, "topography", DEFAULT_BSE_PROFILE)
    assert r["phantom"].phase_names == ["C", "Au"]


def test_edge_sharpness_matches_the_simulated_image():
    """Planner edge width (20-80 %) agrees with the edge measured on the noise-free simulated image, and BSE edges
    get sharper at low kV (smaller interaction volume)."""
    from semtwin.detection import T1
    s = _setup(phases=["TiC", "Si"], feature_nm=100)
    widths = []
    for kv in (5.0, 20.0):
        p = evaluate(["TiC", "Si"], 100, "composition", kv, detector=T1, Ip_A=1.6e-9, dwell_s=3e-6)
        r = plan_image(s, p, 100, "composition", DEFAULT_BSE_PROFILE)
        meas = r["quality"]["edge_20_80_nm"]
        assert abs(p.d_eff_nm - meas) < 0.3 * meas + 2 * r["phantom"].pixel_nm
        widths.append(p.d_eff_nm)
    assert widths[0] < widths[1] and widths[0] < 50          # was 801 nm with the old halo-based definition


def test_eds_soft_lines_are_upper_bounds_and_do_not_set_the_current():
    from semtwin.eds_plan import plan_eds
    p = plan_eds(["TiC", "Si"], ["Ti", "C"], 100)
    c = next(l for l in p.lines if l["element"] == "C")
    ti = next(l for l in p.lines if l["element"] == "Ti")
    assert c["soft"] and not ti["soft"]
    assert any("soft line" in w for w in p.warnings)
    assert abs(p.map_time_s - 25 / ti["rate_cps"] * 256 ** 2 / (1 - p.dead_fraction)) < 1.0   # set by Ti, not C


def test_particle_texture_stays_bounded_when_field_is_small():
    """Substrate texture longer than the field must not blow up (Au particles at 12.5 nm pixels)."""
    from semtwin.imaging import particle_phantom, PHANTOM_CALIBRATION
    ph = particle_phantom(3200, 256, ["Au"], "C", 50, 0.6, 0.25, seed=2, **PHANTOM_CALIBRATION["SE"])
    assert ph.texture.max() < 5 and ph.texture.min() > 0.1


def test_au_particles_on_carbon_are_brighter_than_the_film_in_bse_and_se():
    """Au (high eta, higher measured SE yield than C) must image brighter than the carbon film; the substrate
    SE mottling must not shift the substrate level."""
    from semtwin.detection import T1
    s = _setup(sample_type="Particles on substrate", phases=["Au"], substrate="C", particle_nm=50, feature_nm=50,
               goal="Particle size & shape")
    for det, kv in ((T1, 7.0), (T2, 5.0)):
        p = evaluate(s.imaged_materials(), 50, "composition", kv, detector=det, Ip_A=1.6e-9, dwell_s=3e-6)
        r = plan_image(s, p, 50, "composition", DEFAULT_BSE_PROFILE)
        ph, c = r["phantom"], r["counts"]
        assert c[ph.phase == 1].mean() > 1.15 * c[ph.phase == 0].mean()
        if det is T2:                        # two-sided SE mottling (the BSE one is one-sided by calibration)
            assert abs(ph.texture[ph.phase == 0].mean() - 1) < 0.05
