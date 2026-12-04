"""Hand-checkable values for the SEM-column component models (semtwin/components.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin import components as cp  # noqa: E402


def test_tungsten_emission_textbook():
    # W hairpin at 2700 K: ~1.75 A/cm^2 (Goldstein et al. 2018)
    assert cp.richardson_J(2700, 4.5, 0.5) / 1e4 == pytest.approx(1.75, rel=0.05)


def test_langmuir_brightness_order():
    B = cp.langmuir_brightness(cp.richardson_J(2700, 4.5, 0.5), 20000, 2700)
    assert 1e8 < B < 2e9


def test_relativistic_20kV():
    g, b, lam, Vs = cp.relativistic(20000)
    assert b == pytest.approx(0.2719, abs=1e-3)
    assert lam == pytest.approx(0.008588, rel=1e-3)


def test_glaser_weak_limit_agrees():
    L = cp.glaser_lens(200, 5e-3, 20000)          # very weak lens
    assert L["f_weak_m"] == pytest.approx(L["f_exact_m"], rel=0.02)


def test_glaser_B0_from_ampere():
    # integral of B dz must equal mu0 NI
    L = cp.glaser_lens(1000, 4e-3, 10000)
    assert np.pi * 4e-3 * L["B0_T"] == pytest.approx(cp.MU0 * 1000, rel=1e-9)


def test_moseley_lines():
    assert cp.line_energy_keV(29)[1] == pytest.approx(8.048, rel=0.01)
    assert cp.line_energy_keV(13)[1] == pytest.approx(1.487, rel=0.02)
    assert cp.line_energy_keV(79)[1] == pytest.approx(9.713, rel=0.01)


def test_eds_resolution_mn():
    assert cp.eds_fwhm_eV(5.899) == pytest.approx(129, abs=2)


def test_chung_everhart_cdf():
    E = np.linspace(0, 2000, 200001)
    pdf = cp.se_energy_spectrum(E, 4.5)
    i = np.searchsorted(E, 50)
    assert np.trapezoid(pdf[:i + 1], E[:i + 1]) == pytest.approx(cp.se_fraction_below(50, 4.5), abs=2e-3)


def test_cosine_fraction_full_hemisphere():
    assert cp.cosine_fraction(0, np.pi / 2) == pytest.approx(1.0)


def test_fib_si_milling_rate():
    # Si, Y = 2.2 -> ~0.27 um^3/nC (commonly quoted Ga+ milling rate for Si)
    n_si = 6.022e23 * 2.33 / 28.086 * 1e6
    t = cp.fib_mill_time_s(1e-18, 1e-9, 2.2, n_si)    # 1 um^3 at 1 nA
    rate = 1.0 / (t * 1.0)                              # um^3 per nC
    assert rate == pytest.approx(0.27, rel=0.05)


def test_bragg_cu_111():
    hkl, d, th = cp.bragg_angles(0.36149, 20000, "fcc")[0]
    assert hkl == (1, 1, 1)
    assert d == pytest.approx(0.36149 / np.sqrt(3))


def test_diamond_forbids_200():
    hkls = [r[0] for r in cp.bragg_angles(0.5431, 20000, "diamond")]
    assert (2, 0, 0) not in hkls and (1, 1, 1) in hkls and (2, 2, 0) in hkls


def test_gas_scattering_scales_with_pressure():
    a = cp.electron_gas_scattering(100, 2e-3, 20)["m"]
    b = cp.electron_gas_scattering(200, 2e-3, 20)["m"]
    assert b == pytest.approx(2 * a)
