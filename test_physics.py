"""Unit tests: run with  pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from semtwin.materials import get_material, nial, from_atomic_formula
from semtwin.analytical import (kanaya_okayama_range_um, eta_reuter, eta_hunger_kuchler, eta_compound,
                                stopping_power_keV_per_cm, electron_wavelength_nm)
from semtwin.montecarlo import simulate, bulk, Layer
from semtwin.optics import SOURCES, optimal_probe
from semtwin.detection import threshold_current_A, min_dwell_time_s, required_detected_counts
from semtwin.imaging import default_phantom, render


# ---------------------------------------------------------------- analytical (hand-checkable)
def test_kanaya_okayama_hand_calc():
    # Cu, 20 keV: 0.0276*63.546*20^1.67 / (29^0.89 * 8.96) um
    expected = 0.0276 * 63.546 * 20 ** 1.67 / (29 ** 0.89 * 8.96)
    assert kanaya_okayama_range_um(get_material("Cu"), 20) == pytest.approx(expected)
    assert 1.3 < expected < 1.6   # ~1.45 um, textbook value


def test_reuter_values():
    assert eta_reuter(29) == pytest.approx(0.302, abs=0.002)
    assert eta_reuter(79) == pytest.approx(0.487, abs=0.003)


def test_wavelength_20kV():
    assert electron_wavelength_nm(20) == pytest.approx(0.00859, rel=2e-3)


def test_mass_fraction_conversion():
    m = from_atomic_formula("NiAl", {"Ni": 1, "Al": 1}, 5.91)
    assert m.composition["Ni"] == pytest.approx(58.693 / (58.693 + 26.982), rel=1e-6)


def test_stopping_power_magnitude():
    # Cu at 20 keV: Joy-Luo ~ 6-8 eV/nm
    S = stopping_power_keV_per_cm(get_material("Cu"), 20) * 1e3 / 1e7
    assert 5 < S < 9


def test_rose_threshold_reproduces_goldstein():
    # I_th = 4e-12 / (eps C^2 t_f) for 1e6 pixels
    eps, C, tf = 0.25, 0.1, 100.0
    assert threshold_current_A(C, eps, tf) == pytest.approx(4e-12 / (eps * C ** 2 * tf), rel=2e-3)
    assert required_detected_counts(0.1) == pytest.approx(2500)
    assert min_dwell_time_s(0.1, 0.25, 1e-9) == pytest.approx(2500 / 0.25 * 1.602e-19 / 1e-9, rel=1e-3)


def test_probe_size_matches_vendor_datasheet():
    """Barth-Kruit FW50 model vs Thermo Fisher Apreo 2 datasheet (DS0508): 1.9 nm at 15 kV / 6.4 nA and
    1.2 nm at 1 kV (low current)."""
    S = SOURCES["Schottky FEG"]
    assert abs(optimal_probe(6.4e-9, 15, S)[0] - 1.9) / 1.9 < 0.05
    assert abs(optimal_probe(25e-12, 1, S)[0] - 1.2) / 1.2 < 0.05
    dW, _, _ = optimal_probe(1e-9, 20, SOURCES["Tungsten hairpin"])
    assert dW > 5 * optimal_probe(1e-9, 20, S)[0]   # brighter source -> smaller probe at equal current


# ---------------------------------------------------------------- Monte Carlo vs literature
@pytest.mark.parametrize("sym,tol", [("C", 0.03), ("Al", 0.03), ("Cu", 0.05), ("Au", 0.08)])
def test_mc_eta_vs_hunger_kuchler(sym, tol):
    m = get_material(sym)
    r = bulk(m, 20, n_electrons=3000, seed=0, n_traj=0)
    assert abs(r.eta - eta_hunger_kuchler(m.Z[0], 20)) < tol


def test_mc_depth_below_KO_range():
    m = get_material("Si")
    r = bulk(m, 15, n_electrons=1500, seed=1, n_traj=0)
    R = kanaya_okayama_range_um(m, 15) * 1e3
    assert 0.6 * R < r.max_depth_nm.max() < 1.15 * R


def test_energy_conservation_bse():
    r = bulk(get_material("Cu"), 10, n_electrons=1000, seed=2, n_traj=0)
    assert np.all(r.bse_energies_keV <= 10.0 + 1e-9)
    assert np.all(r.bse_energies_keV > 0)


def test_thin_film_limits():
    """eta(film on substrate) -> substrate as t->0 and -> film bulk as t >> range."""
    Au, Si = get_material("Au"), get_material("Si")
    thin = simulate([Layer(Au, 1.0), Layer(Si)], 20, n_electrons=2000, seed=3, n_traj=0).eta
    thick = simulate([Layer(Au, 3000.0), Layer(Si)], 20, n_electrons=2000, seed=3, n_traj=0).eta
    eSi = bulk(Si, 20, n_electrons=2000, seed=3, n_traj=0).eta
    eAu = bulk(Au, 20, n_electrons=2000, seed=3, n_traj=0).eta
    assert abs(thin - eSi) < 0.04
    assert abs(thick - eAu) < 0.04


def test_transmission_free_standing():
    Al = get_material("Al")
    r = simulate([Layer(Al, 50.0)], 20, n_electrons=1000, seed=4, n_traj=0)
    assert r.transmission > 0.9
    r = simulate([Layer(Al, 6000.0)], 20, n_electrons=1000, seed=4, n_traj=0)
    assert r.transmission < 0.01


def test_xray_tally_zero_below_edge():
    r = bulk(get_material("Cu"), 8.0, n_electrons=300, seed=5, n_traj=0, xray_elements=("Cu",))
    assert r.xray_lines == []   # Cu K edge 8.979 keV > E0


def test_tilt_increases_eta():
    m = get_material("Cu")
    e0 = bulk(m, 20, n_electrons=2000, seed=6, n_traj=0).eta
    e60 = bulk(m, 20, n_electrons=2000, seed=6, n_traj=0, tilt_deg=60).eta
    assert e60 > e0 + 0.05


def test_render_counts_scale_with_dose():
    ph = default_phantom(100, ["Al", "Cu"], npix=64)
    kw = dict(E0_keV=10, detector_signal="BSE", collection_eff=0.4, probe_nm=5, bse_r50_nm=50, noise=False)
    a = render(ph, [0.15, 0.3], [13, 29], [0.1, 0.1], Ip_A=1e-9, dwell_s=1e-6, **kw)
    b = render(ph, [0.15, 0.3], [13, 29], [0.1, 0.1], Ip_A=2e-9, dwell_s=1e-6, **kw)
    assert np.allclose(b["expected"], 2 * a["expected"])


def test_nial_density_endpoints():
    assert nial(0).density == pytest.approx(2.70)
    assert nial(1).density == pytest.approx(8.908)
    assert nial(0.5).density == pytest.approx(5.91)
