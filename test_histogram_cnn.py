"""Methods from Rahul V. M. et al., Results in Engineering 18, 101141 (2023): histogram features, 1-D CNN, TOPSIS,
PSO - and the planner's TOPSIS option."""
import numpy as np

from semtwin.histogram_cnn import (histogram_feature, preprocess, tiles, standardise, CNN1D, train_test_split,
                                   topsis, pso, js_distance, N_BINS)


def test_histogram_bins_multiples_of_five():
    t = np.array([[0, 2, 3, 7], [253, 255, 128, 130]], np.uint8)
    h = histogram_feature(t)
    assert h.size == N_BINS == 52 and abs(h.sum() - 1) < 1e-12
    assert h[0] == 2 / 8 and h[1] == 2 / 8          # 0, 2 -> bin 0; 3, 7 -> bin 1 (rounded to nearest 5)


def test_preprocess_tiles_and_standardise():
    img = np.random.default_rng(0).integers(0, 255, (300, 300)).astype(np.uint8)
    t = tiles(preprocess(img), 128)
    assert len(t) == 4 and t[0].shape == (128, 128)
    X = standardise(np.array([histogram_feature(x) for x in t]))
    assert np.allclose(X.mean(axis=1), 0) and np.allclose(X.std(axis=1), 1, atol=1e-6)


def test_cnn_learns_separable_histograms():
    rng = np.random.default_rng(1)
    X0 = rng.normal(0, 1, (150, 52))
    X1 = rng.normal(0, 1, (150, 52))
    X1[:, 30:36] += 2.0
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(150, int), np.ones(150, int)]
    tr, te = train_test_split(X, y)
    m = CNN1D(n_classes=2)
    m.fit(X[tr], y[tr], X[te], y[te])
    assert np.mean(m.predict(X[te]) == y[te]) > 0.9


def test_topsis_prefers_high_mrr_low_ra():
    M = np.array([[2.148, 1.530], [0.722, 1.950], [5.656, 2.344]])     # (MRR, Ra) rows from the paper
    P = topsis(M, [0.5, 0.5], [True, False])
    assert P[1] == P.min() and np.all((P >= 0) & (P <= 1))


def test_pso_finds_optimum_of_paper_regression():
    """Eq. 11 of the paper within its bounds: the maximum is at the corner (125, 55, 30, 2), P = 0.883 - higher
    than the two optima the paper reports (P = 0.731 and 0.821)."""
    def P(x):
        TON, TOFF, SV, WF = x
        return (-16.85 + 0.371 * TON - 0.3478 * TOFF + 0.0918 * SV + 0.252 * WF - 0.002004 * TON ** 2
                - 0.000965 * SV ** 2 + 0.003189 * TON * TOFF - 0.00449 * TON * WF - 0.001122 * TOFF * SV
                + 0.007661 * SV * WF)
    x, f = pso(lambda x: -P(x), [110, 40, 30, 2], [125, 55, 45, 8], seed=1)
    assert -f > 0.88 and P([124.239, 54.532, 36.216, 2.157]) < -f


def test_js_distance_bounds():
    p = np.array([1, 0, 0.0])
    assert js_distance(p, p) == 0 and abs(js_distance(p, np.array([0, 0, 1.0])) - 1) < 1e-9


def test_planner_topsis_selection_passes_checks():
    from semtwin.planner import recommend
    b, _ = recommend(["Al", "Cu"], 500, "composition", selection="topsis")
    assert b.cnr >= 5 and all("topsis" in r for r in b.scan_table)


def test_bse_energy_response_measured():
    """Diode response fitted on 774 annotated images: monotonic in kV, ~0 below the dead layer, ideal profile = 1."""
    from semtwin.detection import bse_energy_response, BSE_RESPONSE_PROFILES, bse_dqe, DETECTORS, BSE_CH, ETD
    for prof in BSE_RESPONSE_PROFILES:
        h = [bse_energy_response(E, profile=prof) for E in (3, 5, 10, 20, 30)]
        assert all(0 <= x <= 1 for x in h) and h == sorted(h)
    assert bse_energy_response(5, profile="Ideal (no dead layer, no amplifier noise)") == 1.0
    avg = "Average of the four instruments"
    assert bse_energy_response(20, profile=avg) > 4 * bse_energy_response(5, profile=avg)
    # lower current -> amplifier noise matters more
    assert bse_energy_response(10, 0.1e-9, avg) < bse_energy_response(10, 1.6e-9, avg)
    assert abs(bse_dqe(DETECTORS[BSE_CH], 10.0) - DETECTORS[BSE_CH].dqe) < 1e-12      # 10 kV calibration kept
    assert bse_dqe(DETECTORS[ETD], 5.0) == DETECTORS[ETD].dqe


def test_kv_dataset_reproduces_measured_bse_trend():
    import json, os
    out = json.load(open(os.path.join(os.path.dirname(__file__), "..", "validation", "data",
                                      "kv_dataset_calibration.json")))
    assert out["n_images"] == 774
    for k, v in out["bse_split_half"].items():           # held-out etchant within 15 %
        for p, m in zip(v["pred"], v["meas"]):
            assert abs(p / m - 1) < 0.15, k
    se = out["se_inlens_vs_model"]["SE"]
    assert all(abs(p / m - 1) < 0.15 for p, m in zip(se["model"], se["meas"]))


def test_planner_picks_measured_best_kv_for_bse_phase_contrast():
    """774-image dataset: for carbide/matrix BSE contrast 20 kV beats 10 and 5 kV on every instrument (72-100 % of
    fields). Given those three energies, the planner must pick 20 kV for each instrument's measured BSE response."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
    import kv_dataset_calibration as K
    from semtwin.planner import recommend
    from semtwin.detection import BSE_CH
    K._materials()
    for prof in K.INSTRUMENT_PROFILE.values():
        b, _ = recommend([K.MATRIX, K.CARBIDE], 2000, "composition", detectors=[BSE_CH],
                         candidates=(5.0, 10.0, 20.0), bse_profile=prof)
        assert b.E0_keV == 20.0, prof
