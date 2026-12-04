"""Tests for the experiment-setup physics checks (semtwin/sample_setup.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin import sample_setup as ss  # noqa: E402


def test_e2_crossover_in_plausible_range_for_oxides():
    e2 = ss.e2_crossover_keV("SiO2 (amorphous)")
    assert 1.0 < e2 < 5.0        # measured SiO2 E2 ~ 2-4 keV


def test_total_yield_exceeds_one_at_low_energy():
    E, d, n, s = ss.total_yield_curve("Al2O3", [0.5, 20.0])
    assert s[0] > 1 > s[1]


def test_sheet_resistance_scales_inverse_thickness_thick_limit():
    r1 = ss.sheet_resistance_ohm("Gold (sputtered)", 1000)
    r2 = ss.sheet_resistance_ohm("Gold (sputtered)", 2000)
    assert r1 / r2 == pytest.approx(2.0, rel=0.02)


def test_castaing_heating_formula():
    assert ss.beam_heating_K(20, 1000, 1.0, 1.0) == pytest.approx(96.0)   # 20 kV, 1 uA, 1 W/cmK, 1 um


def test_dose_units():
    e_nm2, uC = ss.dose_per_frame(1.0, 1.0, 10.0)           # 1 nA, 1 us, 10 nm pixel
    n = 1e-9 * 1e-6 / 1.602176634e-19
    assert e_nm2 == pytest.approx(n / 100)
    assert uC == pytest.approx(n * 1.602176634e-19 / (1e-6) ** 2 * 1e6)


def test_magnetic_deflection_scaling():
    a = ss.magnetic_deflection_um(1, 2, 10)
    assert ss.magnetic_deflection_um(2, 2, 10) == pytest.approx(2 * a)
    assert ss.magnetic_deflection_um(1, 4, 10) == pytest.approx(4 * a)


def test_heavy_coating_reduces_z_contrast():
    res = ss.coating_effect(["Al", "Cu"], "Gold (sputtered)", 10, 10, n=1500)
    bare = ss.contrast(res[0]["eta_bare"], res[1]["eta_bare"])
    coated = ss.contrast(res[0]["eta_coated"], res[1]["eta_coated"])
    assert coated < 0.8 * bare
    assert 0 < res[0]["energy_in_coating"] < 0.2


def test_eds_min_kV_ni():
    rows = {r["element"]: r for r in ss.eds_min_kV(["Ni", "Al"])}
    assert rows["Ni"]["E0_min_keV"] == pytest.approx(2 * 8.333)


def test_setup_flags():
    s = ss.ExperimentSetup(electrical="Insulating", coating="None")
    assert s.effectively_insulating
    s = ss.ExperimentSetup(electrical="Insulating", coating="Gold (sputtered)", coating_nm=12)
    assert not s.effectively_insulating
    s = ss.ExperimentSetup(electrical="Insulating", coating="Gold (sputtered)", coating_nm=5)
    assert s.effectively_insulating          # Au below its ~10 nm continuity threshold (Lec 15)
    s = ss.ExperimentSetup(electrical="Insulating", coating="Au/Pd 80:20 (sputtered)", coating_nm=5)
    assert not s.effectively_insulating      # Au/Pd uniform at 3-5 nm
