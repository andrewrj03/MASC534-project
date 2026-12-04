"""Focus/astigmatism pair inversion (semtwin/focus.py) and its DeepFocus calibration."""
import json
import os

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from semtwin import focus as F

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.fixture(scope="module")
def cal():
    c = F.load_calibration()
    assert c is not None
    return c


@pytest.fixture(scope="module")
def texture():
    rng = np.random.default_rng(1)
    img = gaussian_filter(rng.normal(size=(512, 512)), 2) + 0.5 * gaussian_filter(rng.normal(size=(512, 512)), 8)
    return 128 + img / img.std() * 40


def test_calibration_is_physical(cal):
    assert 5 < cal["alpha_mrad"] < 20                     # high-current low-kV Merlin probe
    S = cal["G_singular_nm"]
    assert 0.8 < S[1] / S[0] <= 1.0                        # stigmator ~ scaled rotation (octupole)
    assert 5e3 < cal["kappa_nm"] < 3e4
    lo = cal["lolo"]
    assert lo["phys"]["z_med_um"] < 4 and lo["phys"]["stig_med"] < 1
    assert lo["hyb"]["z_med_um"] <= lo["phys"]["z_med_um"] + 0.2
    assert len(cal["ridge"]["W"]) == len(cal["ridge"]["mu"]) + 1


def test_blur_difference_is_zero_for_identical_images(texture):
    p = F.directional_psd(texture)
    d, e, nb = F.pair_dsigma2(p, p)
    assert np.nanmax(np.abs(d)) < 1e-6


@pytest.mark.parametrize("z,ds", [(6000, (1.0, -1.5)), (-8000, (0.5, 0.8)), (2000, (-2.0, 0.0)), (-12000, (0.0, 0.0))])
def test_round_trip_on_synthetic_pair(cal, texture, z, ds):
    a, b = F.synthetic_pair(texture, z, ds, 10000, cal, noise=8)
    r = F.invert_pair(F.directional_psd(a), F.directional_psd(b), 10000, cal, use_ml=False)
    assert r["ok"] and r["quality"] >= 10
    assert abs(r["z_um"] - z / 1e3) < 0.25 * abs(z / 1e3) + 1.0
    assert np.hypot(r["ds"][0] - ds[0], r["ds"][1] - ds[1]) < 0.4
    assert r["dwd_um"] == pytest.approx(-r["z_um"])


def test_defocus_sign_follows_image_order(cal, texture):
    a, b = F.synthetic_pair(texture, 7000, (0, 0), 10000, cal)
    r1 = F.invert_pair(F.directional_psd(a), F.directional_psd(b), 10000, cal, use_ml=False)
    r2 = F.invert_pair(F.directional_psd(b), F.directional_psd(a), 10000, cal, use_ml=False)
    assert r1["z_um"] > 0 > r2["z_um"]


def test_lolo_summary_beats_doing_nothing():
    s = json.load(open(os.path.join(ROOT, "validation", "data", "deepfocus_lolo.json")))
    b = s["baseline"]
    for m in ("phys", "hyb"):
        p5 = s[m]["sym_by_p"]["5000"]
        assert p5["z_med_um"] < 0.3 * b["z_med_um"]
        assert p5["stig_med"] < 0.3 * b["stig_med"]


def test_external_validation_recorded():
    """Sec. 3.8: the frozen model's result on the DeepFocus validation set is stored and beats no correction."""
    import json, os
    p = os.path.join(os.path.dirname(__file__), "..", "validation", "data", "deepfocus_external_validation.json")
    v = json.load(open(p))
    assert v["n_pairs"] == 230 and v["n_locations"] == 23
    assert v["phys"]["ok_rate"] == 1.0
    assert v["phys"]["defocus_um_median"] < 0.2 * v["baseline"]["defocus_um_median"]
    assert 0.9 < v["phys"]["defocus_slope"] < 1.1
    assert v["phys"]["stig_units_median"] < v["baseline"]["stig_units_median"]
    from semtwin import focus as F
    assert F.load_calibration()["external"]["n_pairs"] == 230


def test_physics_is_default_and_expected_error(cal, texture):
    """Validation (Sec. 3.8): physics-only is the default; the app states an error that grows with |z| and astigmatism."""
    a, b = F.synthetic_pair(texture, 4000, (0.0, 0.0), 10000, cal, noise=8, seed=1)
    r = F.invert_pair(F.directional_psd(a), F.directional_psd(b), 10000, cal)
    assert r["method"] == "physics"
    near, far, astig = F.expected_error(cal, 2, 0.1), F.expected_error(cal, 18, 0.1), F.expected_error(cal, 2, 5)
    assert near[0] < 1 and far[0] > 2 and astig[0] > 2 and astig[1] > near[1]
    assert 0.1 < cal["accuracy"]["stig_resolution_units"] < 0.4


class _St:
    """Minimal stand-in for streamlit that records what the focus page shows."""

    def __init__(self, sx, sy, z=6.0):
        self.v = {"fa_z": z, "fa_sx": sx, "fa_sy": sy}
        self.shown = []

    def __getattr__(self, name):
        def f(*a, **k):
            self.shown.append((name, a[0] if a else None))
            if name == "columns":
                n = a[0] if isinstance(a[0], int) else len(a[0])
                return [self] * n
            if name == "radio":
                return "Try a simulated pair"
            if name in ("slider", "select_slider"):
                return self.v.get(k.get("key"), a[3] if name == "slider" else a[2])
            return _Ctx()
        return f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _render(monkeypatch, **kw):
    import importlib, sys
    import matplotlib
    matplotlib.use("Agg")
    fake = _St(**kw)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import app_focus
    importlib.reload(app_focus)
    app_focus.render()
    return fake.shown


def test_focus_page_small_astigmatism_says_leave_stigmators(monkeypatch):
    shown = _render(monkeypatch, sx=0.0, sy=0.0)
    assert ("metric", "Change stigmator X by") in shown
    assert any(n == "success" and "leave the stigmators" in t for n, t in shown if isinstance(t, str))
    assert any(n == "metric" and str(t).startswith("Validation set") for n, t in shown)


def test_focus_page_strong_astigmatism_warns(monkeypatch):
    shown = _render(monkeypatch, sx=4.5, sy=-3.0)
    assert any(n == "warning" and "Expected error" in t for n, t in shown if isinstance(t, str))


def test_blind_test_set_recorded():
    """Sec. 3.9: frozen model on the DeepFocus test folder (one complete location, strong aberrations)."""
    p = os.path.join(os.path.dirname(__file__), "..", "validation", "data", "deepfocus_test_set.json")
    s = json.load(open(p))
    assert s["n_pairs"] == 30 and s["locations_with_pairs"] == ["neural_tissue/4"]
    b = s["by_step"]
    for k in b:
        assert b[k]["test"]["phys"]["ok_rate"] == 1.0
        assert b[k]["test"]["phys"]["defocus_um_median"] < 0.5 * b[k]["baseline"]["defocus_um_median"]
        assert b[k]["test"]["phys"]["stig_units_median"] < 0.35 * b[k]["baseline"]["stig_units_median"]
    assert b["+-10 um"]["test"]["phys"]["defocus_um_median"] < b["+-5 um"]["test"]["phys"]["defocus_um_median"]
    sc = s["defocus_scale_by_location"]
    assert sc["training_and_validation_min"] - 0.05 <= sc["test"]["neural_tissue/4"] <= sc["training_and_validation_max"] + 0.05


def test_focus_page_far_defocus_suggests_larger_step(monkeypatch):
    shown = _render(monkeypatch, sx=0.0, sy=0.0, z=18.0)
    assert any(n == "info" and "±10 µm" in t for n, t in shown if isinstance(t, str))
