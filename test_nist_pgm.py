"""EDS planner against the NIST platinum-group-mineral ore map (derived files in validation/data)."""
import json
import os

from semtwin.eds_plan import plan_eds, soft_line_efficiency

D = os.path.join(os.path.dirname(__file__), "..", "validation", "data")


def _s():
    with open(os.path.join(D, "nist_pgm_map.json")) as f:
        return json.load(f)


def test_k_lines_at_20kv_match_mc_with_one_solid_angle():
    lo, hi = _s()["standards_20kV"]["spread"]
    assert 0.9 < lo and hi < 1.25


def test_soft_line_efficiency_falls_with_beam_energy_as_measured():
    s = _s()
    assert soft_line_efficiency(0.277, 20) < 0.5 * soft_line_efficiency(0.277, 5)
    # same-detector drop 5 -> 20 kV reproduced within 20 %
    for line, E in (("C K (pure C)", 0.277), ("O K (MgO)", 0.525)):
        meas = s["efficiency_20kV_relative"][line] / s["efficiency_5kV_same_detector"][line]
        model = soft_line_efficiency(E, 20) / soft_line_efficiency(E, 5)
        assert abs(model / meas - 1) < 0.2


def test_minerals_identified_from_the_map():
    ph = _s()["phases"]
    opx = next(v for k, v in ph.items() if k.startswith("orthopyroxene"))["atoms_per_4O"]
    assert 0.8 < (opx["Mg"] + opx["Fe"] + opx["Ca"]) / opx["Si"] < 1.2         # pyroxene, not olivine (2.0)
    chr_ = next(v for k, v in ph.items() if k.startswith("chromite"))["atoms_per_4O"]
    assert chr_["Cr"] / (chr_["Cr"] + chr_["Al"]) > 0.7
    pl = next(v for k, v in ph.items() if k.startswith("plagioclase"))["atoms_per_4O"]
    assert pl["Ca"] / (pl["Ca"] + pl["Na"]) > 0.7                                # calcic plagioclase


def test_phase_intensities_and_detection_limits_predicted():
    s = _s()
    lo, hi = s["phase_intensities"]["hard_ratio_range"]
    assert 0.65 < lo and hi < 1.4
    for ph in s["planner_detection_limit_check"].values():
        for v in ph.values():
            assert 0.8 < v["mdl_pred"] / v["mdl_meas"] < 1.5
    assert len(s["pt_grains"]) >= 1


def test_pixels_are_poisson_where_homogeneous():
    nb = _s()["noise_and_binning"]
    assert nb["chromite Cr K"][0]["local_var_over_mean"] < 1.3
    assert nb["epoxy C K"][0]["local_var_over_mean"] < 1.3


def test_planner_uses_measured_pt_m_line():
    from semtwin.materials import register_material
    register_material("PtS (cooperite)", {"Pt": 0.8589, "S": 0.1411}, 10.2)
    p = plan_eds(["PtS (cooperite)", "Cr2O3"], ["Pt", "S", "Cr", "O"], 2000.0)
    pt = next(l for l in p.lines if l["element"] == "Pt")
    assert pt["line"] == "Mα" and pt["measured_lm"] and pt["rate_cps"] > 0
    assert all(l["mdl_spot_wt_pct"] is not None for l in p.lines)
