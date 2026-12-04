"""Materials library, formula parser and custom-material registry."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semtwin import materials as m  # noqa: E402
from semtwin.montecarlo import bulk  # noqa: E402


def test_parse_nested_formula():
    assert m.parse_formula("Ca10(PO4)6(OH)2") == {"Ca": 10, "P": 6, "O": 26, "H": 2}
    assert m.parse_formula("Al2(SO4)3") == {"Al": 2, "S": 3, "O": 12}
    assert m.parse_formula("Ni0.6Al0.4") == {"Ni": 0.6, "Al": 0.4}


@pytest.mark.parametrize("bad", ["Xx2", "Fe(C", "Fe)C", "", "2Fe"])
def test_parse_rejects_bad(bad):
    with pytest.raises(ValueError):
        m.parse_formula(bad)


def test_fe3c_mass_fraction():
    w = m.atomic_to_mass({"Fe": 3, "C": 1})
    assert w["C"] == pytest.approx(12.011 / (3 * 55.845 + 12.011), rel=1e-6)


def test_round_trip_atomic_mass():
    a = {"W": 0.5, "C": 0.5}
    back = m.mass_to_atomic(m.atomic_to_mass(a))
    assert back["W"] == pytest.approx(0.5)


def test_density_estimate_alloy_and_gas():
    assert m.estimate_density({"Cu": 0.63, "Zn": 0.37}) == pytest.approx(8.3, rel=0.05)   # brass ~8.4-8.5
    assert m.estimate_density({"Al": 0.53, "O": 0.47}) is None


def test_builtin_carbides_present_and_simulate():
    for name in ["SiC", "WC", "TiC", "B4C", "Fe3C (cementite)", "Cr3C2"]:
        assert name in m.material_names()
    r = bulk(m.get_material("WC"), 20, n_electrons=800, seed=1, n_traj=0)
    assert 0.35 < r.eta < 0.6          # mean Z ~ 69 by mass


def test_register_custom_material():
    w = m.atomic_to_mass(m.parse_formula("W2C"))
    m.register_material("test-W2C", w, 17.2)
    assert "test-W2C" in m.material_names()
    assert m.get_material("test-W2C").density == 17.2
    with pytest.raises(ValueError):
        m.register_material("WC", w, 15.0)        # clashes with built-in
    m.CUSTOM.pop("test-W2C")


def test_new_elements_have_moseley_lines():
    from semtwin.components import line_energy_keV
    assert line_energy_keV(27)[1] == pytest.approx(6.930, rel=0.01)   # Co K-alpha
    assert line_energy_keV(73)[1] == pytest.approx(8.146, rel=0.01)   # Ta L-alpha
