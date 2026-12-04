"""External validation of the frozen focus/stigmator model (Sec. 3.8, Fig. 15).

The calibration in semtwin/data/deepfocus_calibration.json was fitted on the 17 DeepFocus
*training* locations (Sec. 3.7). Here it is applied, unchanged, to the 23 locations of the
DeepFocus ``train_valid`` set: nothing is refitted, nothing is tuned.

Usage
-----
    python validation/deepfocus_external_validation.py /path/to/deepfocus_dataset/train_valid/defocus_series \
        [--cache /tmp/df_feat_val] [--steps 5000]

Each location folder holds ``series_<n>_summary.csv`` and the PNGs. For every reference image
(``*_base.png``) the pair ``*_pert-<p>.png`` / ``*_pert<p>.png`` is inverted with Eq. 16.

Writes validation/data/deepfocus_external_validation.json,
validation/data/deepfocus_external_predictions.csv and docs/figures/fig15_deepfocus_external_validation.png.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from semtwin import focus as F  # noqa: E402

BINS = [0, 5, 10, 15, 21]


def load_psd(png, cache):
    if cache:
        p = os.path.join(cache, os.path.basename(png)[:-4] + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            return {k: z[k] for k in z.files}
    if not os.path.exists(png):
        return None
    r = F.psd_of_file(png)
    if cache:
        os.makedirs(cache, exist_ok=True)
        np.savez(os.path.join(cache, os.path.basename(png)[:-4] + ".npz"), **r)
    return r


def predict(root, steps, cache=None):
    cal = F.load_calibration()
    rows = []
    for s in sorted(int(d) for d in os.listdir(root) if d.isdigit()):
        df = pd.read_csv(os.path.join(root, str(s), f"series_{s}_summary.csv"), index_col=0)
        for _, b in df[df.fname.str.endswith("_base.png")].iterrows():
            stem = b.fname[:-9]
            for p in steps:
                lo = load_psd(os.path.join(root, str(s), f"{stem}_pert-{p}.png"), cache)
                hi = load_psd(os.path.join(root, str(s), f"{stem}_pert{p}.png"), cache)
                if lo is None or hi is None:
                    continue
                row = dict(series=s, base=b.fname, p=p, z=(b.wd - b.target_wd) * 1e9,
                           dsx=b.astigmx - b.target_astigx, dsy=b.astigmy - b.target_astigy)
                for tag, ml in (("phys", False), ("hyb", True)):
                    r = F.invert_pair(lo, hi, 2 * p, cal, use_ml=ml)
                    ds = r.get("ds") or [np.nan, np.nan]
                    row.update({f"ok_{tag}": bool(r["ok"]), f"z_{tag}": r.get("z_um", np.nan) * 1e3,
                                f"sx_{tag}": ds[0], f"sy_{tag}": ds[1]})
                rows.append(row)
    return pd.DataFrame(rows)


def errors(d, tag):
    ez = np.abs(d[f"z_{tag}"] - d.z) / 1e3
    es = np.hypot(d[f"sx_{tag}"] - d.dsx, d[f"sy_{tag}"] - d.dsy)
    return ez, es


def summarise(d):
    out = {"n_pairs": int(len(d)), "n_locations": int(d.series.nunique()),
           "true_defocus_um": [round(d.z.min() / 1e3, 1), round(d.z.max() / 1e3, 1)],
           "true_stig_offset_units_max": round(float(np.hypot(d.dsx, d.dsy).max()), 2),
           "baseline": {"defocus_um_median": round(float(np.median(np.abs(d.z)) / 1e3), 2),
                        "stig_units_median": round(float(np.median(np.hypot(d.dsx, d.dsy))), 2)}}
    az = np.abs(d.z) / 1e3
    for tag in ("phys", "hyb"):
        ez, es = errors(d, tag)
        sl = np.polyfit(d.z, d[f"z_{tag}"], 1)[0]
        out[tag] = {"ok_rate": round(float(d[f"ok_{tag}"].mean()), 3),
                    "defocus_um_median": round(float(np.nanmedian(ez)), 2),
                    "defocus_um_p90": round(float(np.nanpercentile(ez, 90)), 2),
                    "defocus_bias_um": round(float(np.nanmedian((d[f"z_{tag}"] - d.z) / 1e3)), 2),
                    "defocus_slope": round(float(sl), 3),
                    "within_2um": round(float(np.mean(ez < 2)), 3),
                    "within_5um": round(float(np.mean(ez < 5)), 3),
                    "sign_wrong_|z|>3um": round(float(np.mean((np.sign(d[f"z_{tag}"]) != np.sign(d.z))[az > 3])), 3),
                    "stig_units_median": round(float(np.nanmedian(es)), 2),
                    "stig_units_p90": round(float(np.nanpercentile(es, 90)), 2),
                    "stig_improved_frac": round(float(np.mean(es < np.hypot(d.dsx, d.dsy))), 3),
                    "by_abs_defocus": {f"{a}-{b} um": {"n": int(((az > a) & (az <= b)).sum()),
                                                       "defocus_um": round(float(np.median(ez[(az > a) & (az <= b)])), 2),
                                                       "stig_units": round(float(np.median(es[(az > a) & (az <= b)])), 2)}
                                       for a, b in zip(BINS[:-1], BINS[1:])},
                    "by_location_defocus_um": {int(k): round(float(v), 2) for k, v in ez.groupby(d.series).median().items()}}
    return out


def train_lolo():
    p = os.path.join(HERE, "data", "deepfocus_lolo_predictions.csv")
    if not os.path.exists(p):
        return None
    r = pd.read_csv(p)
    return r[(r.kind == "sym") & (r.p == 5000)]


def accuracy_table(d):
    """Lookup table used by the app to state the expected error of a reading (focus.expected_error)."""
    tr = train_lolo()
    ez_v = np.abs(d.z_phys - d.z) / 1e3
    es_v = np.hypot(d.sx_phys - d.dsx, d.sy_phys - d.dsy)
    az = np.abs(d.z) / 1e3
    sb = [0, 2, 4, 7]
    ez_t = np.abs(tr.z_phys - tr.z) / 1e3
    es_t = np.hypot(tr.sx_phys - tr.dsx, tr.sy_phys - tr.dsy)
    so = np.hypot(tr.dsx, tr.dsy)
    return {"z_bins_um": BINS,
            "z_err_um": [round(float(np.median(ez_v[(az > a) & (az <= b)])), 2) for a, b in zip(BINS[:-1], BINS[1:])],
            "stig_bins_units": sb,
            "z_err_um_by_stig": [round(float(np.median(ez_t[(so > a) & (so <= b)])), 2) for a, b in zip(sb[:-1], sb[1:])],
            "stig_err_by_stig": [round(float(np.median(np.r_[es_t[(so > a) & (so <= b)], es_v] if a == 0
                                                       else es_t[(so > a) & (so <= b)])), 2)
                                 for a, b in zip(sb[:-1], sb[1:])],
            "stig_resolution_units": round(float(np.median(es_v)), 2),
            "source": "defocus by |z|: validation set (Sec. 3.8); by astigmatism: held-out training locations (Sec. 3.7)"}


def update_calibration(s, acc):
    p = os.path.join(ROOT, "semtwin", "data", "deepfocus_calibration.json")
    with open(p) as f:
        c = json.load(f)
    c["external"] = {"n_pairs": s["n_pairs"], "n_locations": s["n_locations"],
                     "phys": {"z_med_um": s["phys"]["defocus_um_median"], "z_p90_um": s["phys"]["defocus_um_p90"],
                              "stig_med": s["phys"]["stig_units_median"]},
                     "baseline": {"z_med_um": s["baseline"]["defocus_um_median"],
                                  "stig_med": s["baseline"]["stig_units_median"]}}
    c["accuracy"] = acc
    with open(p, "w") as f:
        json.dump(c, f, indent=1)


def figure(d, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = train_lolo()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6))
    # (a) defocus
    a = ax[0, 0]
    a.scatter(d.z / 1e3, d.z_phys / 1e3, s=12, alpha=.6, label="physics only")
    a.scatter(d.z / 1e3, d.z_hyb / 1e3, s=12, alpha=.6, marker="s", label="physics + ridge")
    a.plot([-21, 21], [-21, 21], "k-", lw=1)
    a.set_xlabel("true defocus (µm)")
    a.set_ylabel("predicted defocus (µm)")
    a.set_title(f"(a) Defocus, {s['n_locations']} new locations (n = {s['n_pairs']})", fontsize=10)
    a.legend(fontsize=7.5, loc="upper left")
    a.text(0.97, 0.04, f"median error {s['phys']['defocus_um_median']:.2f} µm\nslope {s['phys']['defocus_slope']:.2f}",
           transform=a.transAxes, ha="right", va="bottom", fontsize=8)
    # (b) stigmator
    a = ax[0, 1]
    a.scatter(d.dsx, d.sx_phys, s=10, alpha=.55, label="x stigmator")
    a.scatter(d.dsy, d.sy_phys, s=10, alpha=.55, label="y stigmator")
    a.plot([-1.2, 1.2], [-1.2, 1.2], "k-", lw=1)
    a.set_xlim(-1.2, 1.2)
    a.set_ylim(-1.5, 1.5)
    a.set_xlabel("true stigmator offset (units)")
    a.set_ylabel("predicted offset, physics only (units)")
    a.set_title("(b) Stigmator offsets are small here (≤ 0.5 units)", fontsize=10)
    a.legend(fontsize=7.5, loc="upper left")
    # (c) error vs |defocus|: validation vs training LOLO
    a = ax[1, 0]
    lab = [f"{lo}–{hi}" for lo, hi in zip(BINS[:-1], BINS[1:])]
    x = np.arange(len(lab))
    v = [s["phys"]["by_abs_defocus"][f"{lo}-{hi} um"]["defocus_um"] for lo, hi in zip(BINS[:-1], BINS[1:])]
    a.bar(x - 0.2, v, 0.4, label="new locations (this test)")
    if tr is not None:
        az = np.abs(tr.z) / 1e3
        t = [np.median(np.abs(tr.z_phys - tr.z)[(az > lo) & (az <= hi)]) / 1e3 for lo, hi in zip(BINS[:-1], BINS[1:])]
        a.bar(x + 0.2, t, 0.4, label="training locations, left out (Sec. 3.7)")
    a.set_xticks(x)
    a.set_xticklabels(lab)
    a.set_xlabel("|true defocus| (µm)")
    a.set_ylabel("median |defocus error| (µm)")
    a.set_title("(c) Error grows with defocus in both sets", fontsize=10)
    a.legend(fontsize=7.5, loc="upper left")
    # (d) per location
    a = ax[1, 1]
    loc = s["phys"]["by_location_defocus_um"]
    ks = sorted(loc)
    a.bar(np.arange(len(ks)), [loc[k] for k in ks], 0.7)
    a.axhline(s["phys"]["defocus_um_median"], color="k", lw=1, label=f"all pairs, {s['phys']['defocus_um_median']:.2f} µm")
    a.axhline(s["baseline"]["defocus_um_median"], color="grey", ls="--", lw=1,
              label=f"no correction, {s['baseline']['defocus_um_median']:.1f} µm")
    a.set_xticks(np.arange(len(ks)))
    a.set_xticklabels(ks, fontsize=7)
    a.set_xlabel("validation location")
    a.set_ylabel("median |defocus error| (µm)")
    a.set_title("(d) Every location stays well below the uncorrected error", fontsize=10)
    a.set_ylim(0, s["baseline"]["defocus_um_median"] * 1.35)
    a.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("Fig. 15  Frozen model on the DeepFocus validation set (no refitting), one ±5 µm pair per state",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--steps", default="5000")
    a = ap.parse_args()
    d = predict(a.root, [int(p) for p in a.steps.split(",")], a.cache)
    d5 = d[d.p == 5000]
    s = summarise(d5)
    s["note"] = ("Calibration frozen from the 17 DeepFocus training locations; applied unchanged to the "
                 "23 train_valid locations. Training stigmator offsets were 0.5-6.8 units, validation <= 0.5 units.")
    d.to_csv(os.path.join(HERE, "data", "deepfocus_external_predictions.csv"), index=False)
    with open(os.path.join(HERE, "data", "deepfocus_external_validation.json"), "w") as f:
        json.dump(s, f, indent=1)
    update_calibration(s, accuracy_table(d5))
    figure(d5, s, os.path.join(ROOT, "docs", "figures", "fig15_deepfocus_external_validation.png"))
    print(json.dumps({k: s[k] for k in ("n_pairs", "baseline")}, indent=1))
    for t in ("phys", "hyb"):
        print(t, {k: v for k, v in s[t].items() if not k.startswith("by_")})


if __name__ == "__main__":
    main()
