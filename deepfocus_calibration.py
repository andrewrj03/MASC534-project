"""Calibrate the focus/astigmatism physics on the DeepFocus dataset and test it on unseen locations.

Physics (semtwin/focus.py): for two images of one area taken at focus z +- delta/2 with astigmatism vector a,
    d_sigma^2(theta) * px^2 = k delta [2 (z + z0) + a_x cos 2theta + a_y sin 2theta],   k = alpha^2 / 4
    a = G (s - s_best) + b                                                              (stigmator -> astigmatism)
Global parameters: alpha (convergence semi-angle), z0 (offset between the expert's 'best focus' and the
model's sharpest probe), the 2x2 stigmator matrix G (nm of astigmatic focus difference per stigmator unit; a
scaled rotation for an ideal octupole) and its offset b.  All enter linearly, so they are fitted by weighted
least squares.

Evaluation: leave-one-location-out (LOLO).  Parameters are refitted without the held-out location; its pairs
are then inverted to (z, ds_x, ds_y) and compared with the CSV ground truth.  Three predictors:
  physics : closed-form inversion with the calibrated parameters
  hybrid  : physics estimate + ridge-regression correction trained on the other locations (numpy only;
            the coefficients ship in the calibration file and are used by the app)
  ml      : gradient boosting on the raw blur features only, no physics (needs scikit-learn; skipped if absent)
Outputs: semtwin/data/deepfocus_calibration.json, validation/data/deepfocus_lolo.json, docs/figures/fig14.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from semtwin.focus import assistant_features, fit_ridge, apply_ridge  # noqa: E402
HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
PX = 10.0                                   # nm per pixel (Schubert et al. 2024, Fig. 1)
DKEYS = [f"d{k}" for k in range(12)]


def fit_physics(d):
    """Weighted LS fit of k, z0, G, b on the pair table d (any kinds). Returns a calibration dict."""
    w = 1.0 / np.maximum(d.e0.values, 0.05)
    A = np.vstack([2 * d.delta * d.z / PX ** 2, 2 * d.delta / PX ** 2]).T
    coef, *_ = np.linalg.lstsq(A * w[:, None], d.c0.values * w, rcond=None)
    k, kz0 = coef
    B = np.vstack([d.delta * d.dsx, d.delta * d.dsy, d.delta]).T / PX ** 2
    g1, *_ = np.linalg.lstsq(B * w[:, None], d.c1.values * w, rcond=None)
    g2, *_ = np.linalg.lstsq(B * w[:, None], d.c2.values * w, rcond=None)
    G = np.array([[g1[0], g1[1]], [g2[0], g2[1]]]) / k
    b = np.array([g1[2], g2[2]]) / k
    U, S, Vt = np.linalg.svd(G)
    R = U @ Vt                                               # nearest rotation
    two_theta0 = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return {"pixel_nm": PX, "alpha_mrad": float(np.sqrt(4 * k) * 1e3), "k": float(k),
            "z_offset_nm": float(kz0 / k), "G_nm_per_unit": G.tolist(), "b_nm": b.tolist(),
            "kappa_nm": float(np.sqrt(abs(np.linalg.det(G)))), "theta0_deg": float(two_theta0 / 2),
            "G_singular_nm": S.tolist()}


def invert(d, cal):
    """Closed-form inversion of every pair in d -> arrays z_hat, dsx_hat, dsy_hat."""
    k = cal["k"]
    z = d.c0.values * PX ** 2 / (2 * k * d.delta.values) - cal["z_offset_nm"]
    a = np.vstack([d.c1.values, d.c2.values]) * PX ** 2 / (k * d.delta.values)
    a = a - np.array(cal["b_nm"])[:, None]
    ds = np.linalg.solve(np.array(cal["G_nm_per_unit"]), a)
    return z, ds[0], ds[1]


def ridge_X(d, z, sx, sy):
    return np.array([assistant_features(r[DKEYS].values.astype(float), r.delta, r.delta / 2, (zz, a, b), PX)
                     for (_, r), zz, a, b in zip(d.iterrows(), z, sx, sy)])


def fit_correction(d, cal, lam=100.0):
    z, sx, sy = invert(d, cal)
    X = ridge_X(d, z, sx, sy)
    Y = np.c_[d.z.values - z, d.dsx.values - sx, d.dsy.values - sy]
    return fit_ridge(X, Y, lam)


def lolo(d, seed=0):
    try:
        from sklearn.ensemble import GradientBoostingRegressor
    except ImportError:                                   # ML-only comparison is optional
        GradientBoostingRegressor = None
    out = []
    for s in sorted(d.series.unique()):
        tr, te = d[d.series != s], d[d.series == s]
        cal = fit_physics(tr)
        model = fit_correction(tr, cal)
        zte, sxte, syte = invert(te, cal)
        res = te[["series", "base", "kind", "p", "delta", "z", "dsx", "dsy"]].copy()
        res["z_phys"], res["sx_phys"], res["sy_phys"] = zte, sxte, syte
        corr = np.array([apply_ridge(model, x) for x in ridge_X(te, zte, sxte, syte)])
        res["z_hyb"], res["sx_hyb"], res["sy_hyb"] = zte + corr[:, 0], sxte + corr[:, 1], syte + corr[:, 2]
        if GradientBoostingRegressor is not None:
            raw = lambda dd: np.c_[np.log(dd.p.values), dd.nok.values,
                                   dd[DKEYS].fillna(0).values * PX ** 2 / dd.delta.values[:, None]]
            for tgt, col, scale in (("z", "z", 1e3), ("sx", "dsx", 1.0), ("sy", "dsy", 1.0)):
                gm = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                               subsample=0.8, random_state=seed)
                gm.fit(raw(tr), tr[col].values / scale)
                res[f"{tgt}_ml"] = gm.predict(raw(te)) * scale
        out.append(res)
    return pd.concat(out)


def summarise(r):
    """Median and 90th-percentile absolute errors by method and by perturbation size."""
    s = {}
    for m in [m for m in ("phys", "hyb", "ml") if f"z_{m}" in r]:
        e_z = np.abs(r[f"z_{m}"] - r.z) / 1e3
        e_s = np.hypot(r[f"sx_{m}"] - r.dsx, r[f"sy_{m}"] - r.dsy)
        s[m] = {"z_med_um": float(np.median(e_z)), "z_p90_um": float(np.percentile(e_z, 90)),
                "stig_med": float(np.median(e_s)), "stig_p90": float(np.percentile(e_s, 90))}
        s[m]["by_p"] = {}
        for p, g in r.groupby("p"):
            ez = np.abs(g[f"z_{m}"] - g.z) / 1e3
            es = np.hypot(g[f"sx_{m}"] - g.dsx, g[f"sy_{m}"] - g.dsy)
            s[m]["by_p"][int(p)] = {"n": int(len(g)), "z_med_um": float(np.median(ez)),
                                    "stig_med": float(np.median(es))}
        s[m]["sym_by_p"] = {}
        for p, g in r[r.kind == "sym"].groupby("p"):
            ez = np.abs(g[f"z_{m}"] - g.z) / 1e3
            es = np.hypot(g[f"sx_{m}"] - g.dsx, g[f"sy_{m}"] - g.dsy)
            s[m]["sym_by_p"][int(p)] = {"n": int(len(g)), "z_med_um": float(np.median(ez)),
                                        "z_p90_um": float(np.percentile(ez, 90)),
                                        "stig_med": float(np.median(es)), "stig_p90": float(np.percentile(es, 90)),
                                        "z_within_1um": float(np.mean(ez < 1)),
                                        "stig_within_0p5": float(np.mean(es < 0.5))}
    # do-nothing baseline: predict zero correction
    s["baseline"] = {"z_med_um": float(np.median(np.abs(r.z)) / 1e3),
                     "stig_med": float(np.median(np.hypot(r.dsx, r.dsy)))}
    return s


def figure(d, cal, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = cal["k"]
    sym = d[d.kind == "sym"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6))
    # (a) round blur change vs defocus
    y = sym.c0 * PX ** 2 / (2 * sym.delta) / 1e3       # = k (z + z0) in nm^2/um ... plot as k(z+z0)
    for p, mk in ((2000, "o"), (5000, "s"), (10000, "^")):
        g = sym[sym.p == p]
        ax[0, 0].scatter(g.z / 1e3, g.c0 * PX ** 2 / (2 * g.delta * k) / 1e3, s=9, marker=mk, alpha=.55,
                         label=f"pair ±{p/1e3:g} µm")
    zz = np.linspace(-21, 21, 10)
    ax[0, 0].plot(zz, zz + cal["z_offset_nm"] / 1e3, "k-", lw=1.5,
                  label=f"model, α = {cal['alpha_mrad']:.1f} mrad")
    ax[0, 0].set_xlabel("true defocus z (µm)")
    ax[0, 0].set_ylabel("defocus read from blur change (µm)")
    ax[0, 0].set_title("(a) Round blur change tracks defocus", fontsize=10)
    ax[0, 0].legend(fontsize=7.5, loc="upper left")
    # (b) astigmatism vector
    G = np.array(cal["G_nm_per_unit"])
    a_meas = np.vstack([sym.c1, sym.c2]) * PX ** 2 / (k * sym.delta.values) - np.array(cal["b_nm"])[:, None]
    a_pred = G @ np.vstack([sym.dsx, sym.dsy])
    ax[0, 1].scatter(a_pred[0] / 1e3, a_meas[0] / 1e3, s=8, alpha=.5, label="x component")
    ax[0, 1].scatter(a_pred[1] / 1e3, a_meas[1] / 1e3, s=8, alpha=.5, label="y component")
    lim = np.percentile(np.abs(a_pred), 99) / 1e3 * 1.1
    ax[0, 1].plot([-lim, lim], [-lim, lim], "k-", lw=1)
    ax[0, 1].set_xlabel("predicted astigmatism from stigmator offset (µm)")
    ax[0, 1].set_ylabel("measured from directional blur (µm)")
    ax[0, 1].set_title(f"(b) Stigmator: {cal['kappa_nm']/1e3:.1f} µm per unit, axes at "
                       f"{cal['theta0_deg']:.0f}°", fontsize=10)
    ax[0, 1].legend(fontsize=7.5)
    # (c) held-out prediction for the ±5 um pair (DeepFocus' own input)
    g = r[(r.kind == "sym") & (r.p == 5000)]
    ax[1, 0].scatter(g.z / 1e3, g.z_phys / 1e3, s=12, alpha=.6, label="physics only")
    ax[1, 0].scatter(g.z / 1e3, g.z_hyb / 1e3, s=12, alpha=.6, marker="s", label="physics + ridge correction")
    ax[1, 0].plot([-21, 21], [-21, 21], "k-", lw=1)
    ax[1, 0].set_xlabel("true defocus (µm)")
    ax[1, 0].set_ylabel("predicted defocus (µm)")
    ax[1, 0].set_title("(c) Unseen locations, one ±5 µm pair", fontsize=10)
    ax[1, 0].legend(fontsize=7.5)
    # (d) median error by perturbation step, sym pairs
    sy = r[r.kind == "sym"]
    ps = sorted(sy.p.unique())
    x = np.arange(len(ps))
    for i, (m, lab) in enumerate((("phys", "physics"), ("hyb", "physics + ridge"), ("ml", "ML only (no physics)"))):
        if f"z_{m}" not in sy:
            continue
        med = [np.median(np.abs(sy[sy.p == p][f"z_{m}"] - sy[sy.p == p].z)) / 1e3 for p in ps]
        ax[1, 1].bar(x + (i - 1) * 0.27, med, 0.27, label=lab)
    ax[1, 1].axhline(np.median(np.abs(sy.z)) / 1e3, color="grey", ls="--", lw=1, label="no correction")
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels([f"±{p/1e3:g}" for p in ps])
    ax[1, 1].set_xlabel("perturbation step of the image pair (µm)")
    ax[1, 1].set_ylabel("median |defocus error| (µm)")
    ax[1, 1].set_title("(d) Error vs step size, unseen locations", fontsize=10)
    ax[1, 1].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 0.93))
    fig.suptitle("Fig. 14  Focus and stigmator physics calibrated on DeepFocus (Zeiss Merlin, 1.5 kV, In-lens SE)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    d = pd.read_csv(os.path.join(HERE, "data", "deepfocus_pairs.csv")).dropna(subset=["c0"])
    cal = fit_physics(d)
    cal.update({"source": "Schubert, Saxena & Kornfeld, Nat. Commun. 15, 948 (2024); DeepFocus training data",
                "instrument": "Zeiss Merlin, 1.5 kV, 1.5 nA, In-lens SE, WD 4.5 mm, 10 nm pixels",
                "n_pairs": int(len(d)), "n_locations": int(d.series.nunique())})
    cal["ridge"] = fit_correction(d, cal)
    r = lolo(d)
    summ = summarise(r)
    cal["lolo"] = {m: {kk: v for kk, v in summ[m].items() if kk not in ("by_p", "sym_by_p")}
                   for m in summ if m != "baseline"}
    cal["lolo_pm5"] = {m: summ[m]["sym_by_p"][5000] for m in summ if m != "baseline"}
    cal["lolo_pm5"]["baseline"] = summ["baseline"]
    os.makedirs(os.path.join(ROOT, "semtwin", "data"), exist_ok=True)
    with open(os.path.join(ROOT, "semtwin", "data", "deepfocus_calibration.json"), "w") as fh:
        json.dump(cal, fh, indent=1)
    with open(os.path.join(HERE, "data", "deepfocus_lolo.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    r.to_csv(os.path.join(HERE, "data", "deepfocus_lolo_predictions.csv"), index=False)
    os.makedirs(os.path.join(ROOT, "docs", "figures"), exist_ok=True)
    figure(d, cal, r, os.path.join(ROOT, "docs", "figures", "fig14_deepfocus_calibration.png"))
    print(json.dumps({kk: v for kk, v in cal.items() if kk not in ("lolo", "ridge")}, indent=1))
    print(json.dumps(summ, indent=1))
