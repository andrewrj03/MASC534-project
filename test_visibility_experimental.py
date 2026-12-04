"""Image-visibility metric and measured-data lookup."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin.imaging import default_phantom, render, feature_visibility  # noqa: E402
from semtwin import experimental as ex  # noqa: E402


def _img(dose):
    ph = default_phantom(200, ["Al", "Cu"], npix=128)
    out = render(ph, [0.15, 0.30], [13, 29], [0.1, 0.1], E0_keV=10, Ip_A=dose, dwell_s=1e-6,
                 detector_signal="BSE", collection_eff=0.4, probe_nm=5, bse_r50_nm=20, seed=1)
    return ph, out["counts"]


def test_visibility_increases_with_dose():
    ph, lo = _img(2e-12)
    _, hi = _img(2e-9)
    v_lo = sum(v["visible"] for v in feature_visibility(ph, lo))
    v_hi = sum(v["visible"] for v in feature_visibility(ph, hi))
    assert v_hi >= v_lo and v_hi == 4


def test_measured_data_overrides_fit(tmp_path, monkeypatch):
    p = tmp_path / "eta.csv"
    p.write_text("Z,element,E0_keV,eta,source\n29,Cu,10,0.300,test\n29,Cu,30,0.320,test\n")
    monkeypatch.setattr(ex, "CSV_PATH", str(p))
    ex.measured_table.cache_clear()
    e, src = ex.eta_element(29, 20)
    assert src == "measured" and 0.30 < e < 0.32
    e2, src2 = ex.eta_element(13, 20)          # no Al data -> Hunger-Kuchler fit
    assert src2.startswith("Hunger")
    assert ex.eta_element(13, 2)[0] is None   # below 4 keV and unmeasured -> caller uses MC


def test_detectability_zero_for_identical_phases_and_no_false_positive():
    from semtwin.imaging import feature_detectability
    ph = default_phantom(200, ["Al", "Al"], npix=128)
    assert not (ph.phase != 0).any()                    # single material -> no inclusions drawn
    ph2 = default_phantom(200, ["Al", "Cu"], npix=128)

    def expected(q, etas=(0.15, 0.15)):                 # equal eta: inclusions carry no contrast
        return render(q, list(etas), [13, 29], [0.1, 0.1], E0_keV=10, Ip_A=1e-9, dwell_s=1e-6,
                      detector_signal="BSE", collection_eff=0.4, probe_nm=5, bse_r50_nm=20, noise=False)["expected"]
    res = feature_detectability(ph2, expected, "composition")
    assert all(not r["detected"] for r in res)
    res2 = feature_detectability(ph2, lambda q: expected(q, (0.15, 0.30)), "composition")
    assert all(r["detected"] for r in res2)


def test_planner_fallbacks_are_practical():
    from semtwin.planner import recommend, I_LADDER
    for args in ((["Au", "Si"], 30, "composition"), (["Au"], 20, "topography")):
        b, _ = recommend(*args)
        assert b.frame_time_s <= 60 and 0.5 <= b.E0_keV <= 30
        assert any(abs(b.Ip_A - I) < 1e-15 for I in I_LADDER)
        assert b.probe_nm <= b.planned_feature_nm * 0.5 * 1.01


def test_unresolvable_feature_reports_smallest_possible():
    from semtwin.planner import recommend
    b, _ = recommend(["Ni", "Fe"], 2, "composition")
    assert b.planned_feature_nm > 2 and "cannot be imaged" in b.warnings[0]


def test_inclusion_geometry_limits():
    """Embedded-feature MC must reproduce both bulk limits exactly."""
    import numpy as np
    from semtwin.montecarlo import simulate, Layer, bulk
    from semtwin.materials import get_material
    Cu, Al = get_material("Cu"), get_material("Al")
    big = simulate([Layer(Al, np.inf)], 15, n_electrons=1500, seed=1, n_traj=0, inclusion=(Cu, 1e5, 1e5)).eta
    same = simulate([Layer(Al, np.inf)], 15, n_electrons=1500, seed=1, n_traj=0, inclusion=(Al, 150, 300)).eta
    assert abs(big - bulk(Cu, 15, n_electrons=1500, seed=1, n_traj=0).eta) < 1e-9
    assert abs(same - bulk(Al, 15, n_electrons=1500, seed=1, n_traj=0).eta) < 0.02
