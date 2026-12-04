"""Detector database, detector choice and EDS planning."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin.detection import DETECTORS, ETD, T1, T2, T3, BSE_CH, LVD, SDD, SILI, IMAGING, EDS  # noqa: E402
from semtwin.planner import choose_detector, recommend  # noqa: E402
from semtwin.eds_plan import plan_eds  # noqa: E402


def test_trinity_detectors_present_with_right_signals():
    assert DETECTORS[T1].signal == "BSE" and DETECTORS[T1].location == "in-lens"
    assert DETECTORS[T2].signal == "SE" and DETECTORS[T2].location == "in-lens"
    assert DETECTORS[T3].signal == "SE" and DETECTORS[T3].location == "in-column"
    assert set(EDS) == {SDD, SILI}


def test_t3_efficiency_from_se_spectrum():
    # T3 sees only SEs below ~2 eV: ~23 % of the Chung-Everhart spectrum for phi = 4.5 eV
    assert DETECTORS[T3].collection_eff == pytest.approx(0.8 * 0.226, abs=0.01)


def test_choose_detector_rules():
    all_img = list(IMAGING)
    assert choose_detector("composition", 2.0, all_img) == T1             # chamber diode is dead at 2 kV
    assert choose_detector("composition", 10.0, [ETD, BSE_CH]) == BSE_CH
    assert choose_detector("topography", 2.0, all_img) == T2
    assert choose_detector("topography", 1.0, all_img, surface=True) == T3
    assert choose_detector("topography", 15.0, all_img) == ETD
    assert choose_detector("topography", 10.0, all_img, insulating=True) == LVD


def test_composition_uses_in_lens_bse_with_instrument_settings():
    from semtwin.planner import I_LADDER, DWELL_LADDER
    best, _ = recommend(["Al", "Cu"], 50, "composition")
    assert best.detector == T1 and 0.5 <= best.E0_keV <= 30
    assert any(abs(best.Ip_A - I) < 1e-15 for I in I_LADDER) and best.dwell_s in DWELL_LADDER


def test_current_cap_for_insulators():
    best, _ = recommend(["SiO2 (amorphous)"], 200, "topography", insulating=True, I_max=0.1e-9)
    assert best.Ip_A <= 0.1e-9 * 1.0001


def test_eds_plan_overvoltage_and_rates():
    p = plan_eds(["NiAl"], ["Ni", "Al"], 1000)
    assert p.E0_keV >= 2 * 8.333
    assert p.dead_fraction <= 0.30 + 1e-9                    # never beyond the dead-time limit
    assert all(l["rate_cps"] > 0 for l in p.lines)
    assert p.map_time_s <= 600 * 1.01 or p.warnings            # 256^2 map in <= 10 min, or a warning says why not


def test_eds_current_is_the_lowest_sufficient_ladder_setting():
    """TiC on Si (the case reported from the app): an operator uses a few nA, not the dead-time maximum."""
    from semtwin.eds_plan import EDS_I_LADDER
    p = plan_eds(["TiC", "Si"], ["Ti", "C"], 100)
    assert p.Ip_A <= 3.2e-9 and any(abs(p.Ip_A - I) < 1e-15 for I in EDS_I_LADDER)
    assert all(l["live_time_s"] <= 30 for l in p.lines)
    gentle = plan_eds(["TiC", "Si"], ["Ti", "C"], 100, I_max=0.1e-9)
    assert gentle.Ip_A <= 0.1e-9 * 1.001


def test_sdd_faster_than_sili():
    # at their 30 % dead-time limits the SDD passes 5-10x more counts than a Si(Li) (Newbury, NIST)
    a = plan_eds(["NiAl"], ["Ni", "Al"], 1000, detector=SDD, map_side=4096)    # huge map: run at the limit
    b = plan_eds(["NiAl"], ["Ni", "Al"], 1000, detector=SILI, map_side=4096)
    assert a.ocr_cps > 5 * b.ocr_cps
