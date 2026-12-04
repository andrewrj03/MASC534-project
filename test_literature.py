"""Real-world benchmark: Bielicka et al., Measurement 253, 117513 (2025), FEI Inspect S60 (tungsten)."""
from semtwin.literature import bielicka2025, literature_for
from semtwin.optics import SOURCES, optimal_probe


def test_table1_loaded():
    t = bielicka2025()
    assert set(t) == {"Al", "Brass (Cu-37Zn)", "Cu", "Ag", "Sn"}
    assert t["Ag"]["table1_kV"] == "15" and literature_for(["Ni"]) == []


def test_tungsten_column_matches_inspect_datasheet():
    S = SOURCES["Tungsten hairpin"]
    assert abs(optimal_probe(5e-12, 30, S)[0] - 3.0) < 0.15
    assert abs(optimal_probe(5e-12, 3, S)[0] - 8.0) < 0.4


def test_spot_size_matters_only_at_high_magnification():
    """Paper: spot 6-7 blurs at x15000 but makes no visible difference at x1000."""
    S = SOURCES["Tungsten hairpin"]
    px = {m: 127e6 / m / 1024 for m in (1000, 15000)}
    for I in (1e-9, 3e-9):                    # spot 6-7 (assumed currents)
        d = optimal_probe(I, 15, S)[0]
        assert d > 2 * px[15000] and d < 0.5 * px[1000]
    assert optimal_probe(0.03e-9, 15, S)[0] < 2 * px[15000]   # spot 3 stays sharp at x15000


def test_thermionic_topography_prefers_moderate_kv():
    from semtwin.planner import recommend
    b, _ = recommend(["Cu"], 200, "topography", source="Tungsten hairpin")
    assert 7 <= b.E0_keV <= 15
