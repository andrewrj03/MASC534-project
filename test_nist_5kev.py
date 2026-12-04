"""EDS planner against the NIST 5 kV archive (derived tables in validation/data)."""
import json
import os

import pandas as pd

from semtwin.eds_plan import soft_line_efficiency, expected_accuracy, plan_eds, SYSTEMATIC_REL

D = os.path.join(os.path.dirname(__file__), "..", "validation", "data")


def _s():
    with open(os.path.join(D, "nist_5kev_eds.json")) as f:
        return json.load(f)


def test_hard_k_lines_match_monte_carlo_with_one_solid_angle_per_detector():
    s = _s()
    h = s["hard_K_lines_measured_over_predicted"]
    assert h["n"] >= 15 and 0.85 < h["min"] and h["max"] < 1.2
    for k in s["k_ratios"]:                      # compound / element k-ratios within 5 %
        assert abs(k["measured"] / k["monte_carlo"] - 1) < 0.05


def test_soft_line_efficiency_follows_measurement():
    s = _s()["soft_line_efficiency_measured"]
    for el, v in s.items():
        e = soft_line_efficiency(v["E_keV"])
        assert v["min"] <= e <= v["max"]
    assert soft_line_efficiency(1.25) == 1.0


def test_continuum_factor_and_process_time_in_measured_range():
    s = _s()
    assert s["total_over_peak_sum"]["min"] <= 2.0 <= s["total_over_peak_sum"]["max"]
    taus = [v["median"] for v in s["process_time_us"].values()]
    assert min(taus) <= 2.0 <= max(taus)


def test_systematic_floor_gives_95_percent_coverage():
    cov = {round(c["floor_pct"], 1): c["within_2sigma"] for c in _s()["uncertainty_coverage"]["by_floor"]}
    assert cov[0.0] < 0.8 and cov[round(SYSTEMATIC_REL * 100, 1)] >= 0.93


def test_plan_reports_soft_lines_and_expected_accuracy():
    p = plan_eds(["SiO2"], ["Si", "O"], 500.0)
    o = next(l for l in p.lines if l["element"] == "O")
    assert o["soft"] and not o["upper_bound"]            # 5 kV: the measured efficiency applies
    acc = expected_accuracy(p.lines)
    assert acc["O"][0] >= acc["Si"][0]
    a = pd.read_csv(os.path.join(D, "nist_5kev_accuracy.csv"))
    assert len(a) == 179


def test_low_kv_mode_uses_measured_l_lines_and_shrinks_range():
    from semtwin.eds_plan import LOW_KV_LINES
    hi = plan_eds(["Fe3O4"], ["Fe", "O"], 200.0)
    lo = plan_eds(["Fe3O4"], ["Fe", "O"], 200.0, low_kv=True)
    fe = next(l for l in lo.lines if l["element"] == "Fe")
    assert lo.E0_keV == 5.0 and fe["line"] == "Lα" and fe["measured_low_kv"]
    assert lo.xray_range_nm < 0.3 * hi.xray_range_nm
    assert any("low-voltage mode" in w for w in hi.warnings)
    # table matches the derived NIST standards (pure element / pure Si, median over SDDs)
    s = pd.read_csv(os.path.join(D, "nist_5kev_standards.csv"))
    pure = s[s.material == s.el]
    si = pure[pure.el == "Si"].groupby("platform").cps_per_nA.median()
    pure = pure[pure.platform.isin(si.index)].assign(rel=lambda d: d.cps_per_nA / d.platform.map(si))
    rel = pure.groupby(["el", "platform"]).rel.median().groupby("el").median()
    for el, v in LOW_KV_LINES.items():
        assert abs(rel[el] - v[3]) < 0.01 * max(1, v[3] * 10)


def test_process_time_and_si_calibration():
    from semtwin.eds_plan import PROCESS_TIMES_S
    a = plan_eds(["Cu"], ["Cu"], 500.0)
    b = plan_eds(["Cu"], ["Cu"], 500.0, si_rate_cps_per_nA=1562)
    assert abs(b.solid_angle_sr - 0.0114) < 0.001 and b.solid_angle_sr < a.solid_angle_sr
    f = plan_eds(["Cu"], ["Cu"], 500.0, tau_s=PROCESS_TIMES_S["Fast (≈0.5 µs, highest throughput)"])
    assert f.dead_fraction <= a.dead_fraction
