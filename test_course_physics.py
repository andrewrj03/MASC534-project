"""Results derived in the MASC 534 lectures, checked against the implementation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin.analytical import (thomas_fermi_alpha, eta_thin_film_single_scattering, se_tilt_factor, se_yield,
                                eta_compound)
from semtwin.materials import get_material
from semtwin.montecarlo import simulate, Layer
from semtwin.sample_setup import knockon_max_eV, knockon_threshold_keV, COATINGS, e2_crossover_keV
from semtwin.components import monolayer_time_s, etd_chain


@pytest.mark.parametrize("Z", [6, 29, 79])
def test_thomas_fermi_gives_joy_screening(Z):
    # Lec 10: mu = Z^(1/3)/a0  ->  alpha = (mu/2k)^2 ~ 3.4e-3 Z^(2/3)/E
    assert thomas_fermi_alpha(Z, 10.0) == pytest.approx(3.4e-3 * Z ** 0.67 / 10.0, rel=0.02)


def test_single_scattering_thin_film_limit():
    # Lec 17 / Niedrig: eta = pi n t Z^2 a0^2 (Ry/E0)^2 holds for very thin films
    au = get_material("Au")
    r = simulate([Layer(au, 2.0)], 20, n_electrons=30000, seed=11, n_traj=0)
    th = eta_thin_film_single_scattering(au, 2.0, 20)
    assert abs(r.eta - th) < 3 * r.eta_std + 0.15 * th


def test_single_scattering_breaks_down_for_thicker_films():
    au = get_material("Au")
    r = simulate([Layer(au, 50.0)], 20, n_electrons=5000, seed=12, n_traj=0)
    assert r.eta > 2 * eta_thin_film_single_scattering(au, 50.0, 20)      # multiple scattering


def test_se_tilt_course_law():
    # Lec 15: delta(theta)/delta(0) = exp[(t/lambda)(1 - cos theta)]
    assert se_tilt_factor(0) == pytest.approx(1.0)
    assert se_tilt_factor(60, 1.0) == pytest.approx(np.exp(0.5))
    assert se_tilt_factor(89, 1.0) < 3.0 < se_tilt_factor(89, model="secant")


def test_se_yield_has_maximum_and_vanishes_at_low_energy():
    # Lec 14: delta -> 0 as E0 -> 0, maximum delta_m at E_m, decreasing at high E0
    al = get_material("Al")
    E = np.geomspace(0.02, 30, 200)
    d = np.array([float(se_yield(al, e)) for e in E])
    i = d.argmax()
    assert 0.1 < E[i] < 1.5 and d[0] < 0.5 * d[i] and d[-1] < 0.3 * d[i]
    assert 0.8 < d[i] < 2.5            # metals delta_m ~ 1-2 (total SE1 + SE2, as measured)


def test_e2_for_oxides():
    assert 1.0 < e2_crossover_keV("SiO2 (amorphous)") < 5.0


def test_knockon_kinematics():
    # Lec 8 non-relativistic limit 4 m/M * E0 for small E0
    E0 = 1.0  # keV
    nonrel = 4 * 9.1093837e-31 / (12.011 * 1.66053907e-27) * E0 * 1e3
    assert knockon_max_eV(E0, 12.011) == pytest.approx(nonrel, rel=0.01)
    assert knockon_max_eV(30, 12.011) < 25 < knockon_max_eV(30, 1.008)      # SEM: only H can be displaced
    assert knockon_max_eV(knockon_threshold_keV(12.011), 12.011) == pytest.approx(25.0, rel=1e-6)


def test_monolayer_time_rule():
    assert monolayer_time_s(133.322e-6) == pytest.approx(2.5, rel=1e-3)     # 1e-6 Torr


def test_gold_coating_continuity_course():
    assert COATINGS["Gold (sputtered)"][3] >= 10.0     # Lec 15: pure Au needs >= 10 nm


def test_etd_chain_course_numbers():
    ch = etd_chain(10000)            # 10 kV scintillator, 3.6 eV per pair, 2 % radiative
    assert ch["n_eh"] == pytest.approx(10000 / 3.6)
    assert 30 <= ch["photons"] <= 100
    assert ch["gain"] == pytest.approx(4 ** 10)


def test_se_yields_follow_lin_joy_measurements():
    """Calibrated SE yields: Au above C (Lin & Joy 2005 / Joy database), delta_m ~1-1.5 at E_m 0.3-0.6 keV,
    and oxides (not calibrated) keep their higher insulator yields."""
    from semtwin.analytical import lin_joy_delta
    au, c = get_material("Au"), get_material("C")
    for E in (2.0, 5.0, 15.0):
        assert se_yield(au, E) > 1.2 * se_yield(c, E)
        assert lin_joy_delta("Au", E) > lin_joy_delta("C", E)
    for n in ("Au", "C", "Cu", "Si"):
        E = np.geomspace(0.1, 30, 120)
        d = np.array([se_yield(get_material(n), e) for e in E])
        assert 0.8 < d.max() < 1.6 and 0.25 < E[d.argmax()] < 0.7
    assert se_yield(get_material("SiO2 (amorphous)"), 5.0) > se_yield(au, 5.0)
