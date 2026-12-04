"""How much error does the BSE energy-response model make, and how does it depend on the number of training images?

Data: the 774 annotated steel images (validation/kv_dataset_calibration.py). A "field" = one field of view imaged
with the same detector and dwell at 5, 10 and 20 kV; its measured carbide/matrix CNR ratios r10 = CNR(10)/CNR(5)
and r20 = CNR(20)/CNR(5) are what the model must predict. BSE, short dwell (the fields used for the calibration):
81 fields on four SEMs.

1. Learning curve: for each instrument, train the two-parameter response (E_th, K) on n randomly chosen fields and
   measure the error on that instrument's remaining fields; 300 random splits per n. Error = the factor by which a
   prediction is off, exp|ln(predicted/measured)| (symmetric: 2x too high and 2x too low both count as 2), median
   over held-out fields and over r10 and r20, averaged over instruments. Floor: the error of the best possible
   single number per instrument (the held-out fields' own median) - the field-to-field scatter no one-number model
   can explain.
2. Leave-one-field-out predictions vs measurement for every field, before (ideal diode, no training) and after.
3. Error per instrument (leave-one-out), with the SE and InLens detectors - whose model has no trained parameters -
   for comparison.

python validation/kv_learning_curve.py  ->  docs/figures/fig13_kv_model_error.png, validation/data/kv_learning_curve.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import kv_dataset_calibration as K                       # noqa: E402
from semtwin.detection import BSE_CH, ETD, T2, BSE_MEAN_ENERGY_FRACTION as F   # noqa: E402

OUT_FIG = os.path.join(HERE, "..", "docs", "figures", "fig13_kv_model_error.png")
OUT_JSON = os.path.join(HERE, "data", "kv_learning_curve.json")
SHORT = {"Helios G4 PFIB CXe": "Helios G4", "Helios NanoLab": "Helios NanoLab", "VEGA3 XMH": "VEGA3",
         "Zeiss Gemini": "Zeiss Gemini"}
COL = {"Helios G4 PFIB CXe": "#257de0", "Helios NanoLab": "#f47230", "VEGA3 XMH": "#00b894",
       "Zeiss Gemini": "#6a4ce2"}


def grid(base):
    """Model ratios r10, r20 on the (E_th, K) grid used by the calibration."""
    A = np.linspace(0, 3.4, 69)[:, None]
    Kk = np.logspace(-2, 3, 101)[None, :]

    def h(E):
        e = np.clip(F * E - A, 0, None)
        return e * e / (e * e + Kk)
    h5 = h(5)
    ok = h5 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        p10 = np.where(ok, base[0] * np.sqrt(h(10) / h5), np.nan)
        p20 = np.where(ok, base[1] * np.sqrt(h(20) / h5), np.nan)
    return np.log(p10), np.log(p20)


def fit(l10, l20, G):
    """Same criterion as the calibration: match the median log-ratios."""
    err = (G[0] - np.median(l10)) ** 2 + (G[1] - np.median(l20)) ** 2
    i = np.nanargmin(err)
    return G[0].flat[i], G[1].flat[i]                     # predicted log r10, log r20


def pct(pred_log, meas_log):
    """Symmetric error: the factor by which the prediction is off (1.0 = exact; 2.0 = 2x too high OR too low)."""
    return np.exp(np.abs(pred_log - meas_log))


def main():
    Rt = K.kv_ratios(K.pair_table())
    base = K.model_ratio(BSE_CH, "Ideal (no dead layer, no amplifier noise)")
    G = grid(base)
    low = Rt[(Rt.det == "BSE") & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
    rng = np.random.default_rng(0)
    out = {"n_fields": {SHORT[s]: int(len(x)) for s, x in low.groupby("SEM")}}

    # 1. learning curve (per-instrument models) + pooled single model
    ns = list(range(1, 14))
    curve = {"n": ns, "test_med": [], "test_q1": [], "test_q3": [], "train_med": [], "pooled_test_med": []}
    for n in ns:
        te_all, tr_all, po_all = [], [], []
        for _ in range(300):
            te_i, tr_i, tr_pool, test_sets = [], [], [], []
            for sem, x in low.groupby("SEM"):
                l10, l20 = np.log(x.r10.values), np.log(x.r20.values)
                idx = rng.permutation(len(x))
                tr, te = idx[:n], idx[n:]
                p10, p20 = fit(l10[tr], l20[tr], G)
                te_i.append(np.median(np.r_[pct(p10, l10[te]), pct(p20, l20[te])]))
                tr_i.append(np.median(np.r_[pct(p10, l10[tr]), pct(p20, l20[tr])]))
                tr_pool.append((l10[tr], l20[tr]))
                test_sets.append((l10[te], l20[te]))
            q10, q20 = fit(np.concatenate([a for a, _ in tr_pool]), np.concatenate([b for _, b in tr_pool]), G)
            po_all.append(np.mean([np.median(np.r_[pct(q10, a), pct(q20, b)]) for a, b in test_sets]))
            te_all.append(np.mean(te_i))
            tr_all.append(np.mean(tr_i))
        curve["test_med"].append(float(np.median(te_all)))
        curve["test_q1"].append(float(np.percentile(te_all, 25)))
        curve["test_q3"].append(float(np.percentile(te_all, 75)))
        curve["train_med"].append(float(np.median(tr_all)))
        curve["pooled_test_med"].append(float(np.median(po_all)))
    untrained = np.mean([np.median(np.r_[pct(np.log(base[0]), np.log(x.r10.values)),
                                         pct(np.log(base[1]), np.log(x.r20.values))])
                         for _, x in low.groupby("SEM")])
    curve["untrained"] = float(untrained)
    floor = np.mean([np.median(np.r_[pct(np.median(np.log(x.r10.values)), np.log(x.r10.values)),
                                     pct(np.median(np.log(x.r20.values)), np.log(x.r20.values))])
                     for _, x in low.groupby("SEM")])
    curve["floor"] = float(floor)
    out["learning_curve"] = curve

    # 2./3. leave-one-field-out
    loo = []
    for sem, x in low.groupby("SEM"):
        l10, l20 = np.log(x.r10.values), np.log(x.r20.values)
        for j in range(len(x)):
            m = np.arange(len(x)) != j
            p10, p20 = fit(l10[m], l20[m], G)
            loo.append(dict(SEM=sem, meas10=float(np.exp(l10[j])), meas20=float(np.exp(l20[j])),
                            pred10=float(np.exp(p10)), pred20=float(np.exp(p20)),
                            err=float(np.median([pct(p10, l10[j]), pct(p20, l20[j])]))))
    out["loo"] = loo
    se = {}
    for name, det in (("SE", ETD), ("InLens", T2)):
        x = Rt[(Rt.det == name) & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
        m10, m20 = K.model_ratio(det)
        se[name] = [float(np.median([pct(np.log(m10), np.log(a)), pct(np.log(m20), np.log(b))]))
                    for a, b in zip(x.r10, x.r20)]
    out["se_errors"] = se
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    figure(out, base)
    c = curve
    print("factor off: untrained %.2f; trained n=1 %.2f, n=5 %.2f, n=13 %.2f (train %.2f); pooled n=13 %.2f; floor %.2f"
          % (untrained, c["test_med"][0], c["test_med"][4], c["test_med"][-1], c["train_med"][-1],
             c["pooled_test_med"][-1], c["floor"]))
    for sem in SHORT:
        e = [r["err"] for r in loo if r["SEM"] == sem]
        print(SHORT[sem], "LOO median factor %.2f" % np.median(e))
    print("SE %.2f  InLens %.2f" % (np.median(se["SE"]), np.median(se["InLens"])))


def figure(out, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    c = out["learning_curve"]
    # (a) learning curve
    ax = axs[0]
    ax.fill_between(c["n"], c["test_q1"], c["test_q3"], color="#257de0", alpha=0.15, lw=0)
    ax.plot(c["n"], c["test_med"], "-o", color="#257de0", lw=2, ms=5, label="held-out fields, model per instrument")
    ax.plot(c["n"], c["train_med"], "--", color="#257de0", lw=1.5, label="training fields (same model)")
    ax.plot(c["n"], c["pooled_test_med"], "-s", color="#f47230", lw=2, ms=5,
            label="held-out fields, one model for all 4 SEMs")
    ax.axhline(c["untrained"], color="#666666", ls=":", lw=1.5)
    ax.text(1, c["untrained"] * 1.04, f"before training (ideal diode): off by {c['untrained']:.1f}×",
            fontsize=8, color="#666666")
    ax.axhline(c["floor"], color="#191919", ls="-.", lw=1)
    ax.text(c["n"][-1], c["floor"] * 0.95, f"floor: field-to-field scatter {c['floor']:.1f}×", ha="right", va="top",
            fontsize=8, color="#191919")
    ax.set_yscale("log")
    ax.set_ylim(1, 10)
    ax.set_yticks([1, 1.5, 2, 3, 5, 7, 10])
    ax.set_yticklabels(["1×", "1.5×", "2×", "3×", "5×", "7×", "10×"])
    ax.minorticks_off()
    ax.set_xlabel("training fields per instrument")
    ax.set_ylabel("median factor the prediction is off")
    ax.set_title("(a) Error vs amount of training data (BSE)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.6))
    ax.grid(alpha=0.25)
    # (b) leave-one-out parity
    ax = axs[1]
    lo, hi = 0.3, 300
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=1)
    for sem in SHORT:
        rr = [r for r in out["loo"] if r["SEM"] == sem]
        ax.scatter([r["meas20"] for r in rr], [r["pred20"] for r in rr], s=36, color=COL[sem],
                   edgecolor="white", linewidth=1, label=SHORT[sem], zorder=3)
    ax.axhline(base[1], color="#666666", ls=":", lw=1.5)
    ax.text(lo * 1.1, base[1] * 1.12, "untrained prediction (1.08×)", fontsize=8, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("measured CNR(20 kV) / CNR(5 kV), one field")
    ax.set_ylabel("predicted (trained on the other fields)")
    ax.set_title("(b) Each field, leave-one-out (BSE, 20 vs 5 kV)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, which="both")
    # (c) error per instrument + untrained SE models
    ax = axs[2]
    groups = [(SHORT[s], [r["err"] for r in out["loo"] if r["SEM"] == s], COL[s]) for s in SHORT]
    groups += [("SE (no training)", out["se_errors"]["SE"], "#999999"),
               ("InLens (no training)", out["se_errors"]["InLens"], "#999999")]
    rng = np.random.default_rng(1)
    for i, (lab, e, col) in enumerate(groups):
        e = np.asarray(e)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(e)), e, s=14, color=col, alpha=0.55, linewidth=0)
        ax.plot([i - 0.3, i + 0.3], [np.median(e)] * 2, color="#191919", lw=2)
        ax.text(i + 0.33, np.median(e), f"{np.median(e):.1f}×", va="center", fontsize=8, color="#191919")
    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("factor the prediction is off, per field")
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    ax.minorticks_off()
    ax.set_title("(c) Error per field, leave-one-out (bar = median)", fontsize=10)
    ax.grid(alpha=0.25, axis="y", which="both")
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=140)
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
