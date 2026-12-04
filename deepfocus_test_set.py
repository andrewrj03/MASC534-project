"""Blind test of the frozen focus/stigmator model on the DeepFocus *test* folder (Sec. 3.9, Fig. 16).

The test folder has no summary CSV, so the ground truth is read from the file names
(``series_<n>_def<nm>_astx<milli-units>_asty<milli-units>_pert<nm>.png``). This convention was checked
against the training CSVs: ``def`` = wd - wd_best in nm, ``astx/asty`` = stigmator offset x 1000.
Images are 2048 x 1536 at 10 nm, the same format as the 17 training locations, so no rescaling is needed.
Only states with both ``_pert-<p>`` and ``_pert<p>`` present are used. Nothing is refitted.

Usage
-----
    python validation/deepfocus_test_set.py "/path/to/deepfocus_dataset (1)/test" [--cache DIR]

Writes validation/data/deepfocus_test_set.json, validation/data/deepfocus_test_predictions.csv and
docs/figures/fig16_deepfocus_test_set.png.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from semtwin import focus as F  # noqa: E402
from deepfocus_external_validation import load_psd  # noqa: E402

PAT = re.compile(r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_pert(-?\d+)\.png$")
STEPS = (500, 1000, 2000, 5000, 10000)


def find_pairs(root):
    """Return [(specimen, series, z_nm, dsx, dsy, p, file_minus, file_plus)] for complete symmetric pairs."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "*_pert-*.png"))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        s, z, ax, ay, p = map(int, m.groups())
        hi = f.replace(f"_pert-{-p if p < 0 else p}.png", f"_pert{abs(p)}.png")
        if os.path.exists(hi):
            spec = os.path.basename(os.path.dirname(os.path.dirname(f)))
            out.append((spec, s, z, ax / 1e3, ay / 1e3, abs(p), f, hi))
    return out


def inventory(root):
    """Count images and complete pairs per specimen/location (the download can be partial)."""
    inv = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if os.path.isdir(d):
            inv[f"{os.path.basename(os.path.dirname(d))}/{os.path.basename(d)}"] = {"images_read": len(glob.glob(d + "/*.png"))}
    return inv


def predict(root, cache=None):
    cal = F.load_calibration()
    rows = []
    for spec, s, z, dsx, dsy, p, lo_f, hi_f in find_pairs(root):
        lo, hi = load_psd(lo_f, cache), load_psd(hi_f, cache)
        row = dict(specimen=spec, series=s, p=p, z=float(z), dsx=dsx, dsy=dsy)
        for tag, ml in (("phys", False), ("hyb", True)):
            r = F.invert_pair(lo, hi, 2 * p, cal, use_ml=ml)
            ds = r.get("ds") or [np.nan, np.nan]
            row.update({f"ok_{tag}": bool(r["ok"]), f"z_{tag}": r.get("z_um", np.nan) * 1e3,
                        f"sx_{tag}": ds[0], f"sy_{tag}": ds[1]})
        rows.append(row)
    return pd.DataFrame(rows)


def stats(g, tag):
    ez = np.abs(g[f"z_{tag}"] - g.z) / 1e3
    es = np.hypot(g[f"sx_{tag}"] - g.dsx, g[f"sy_{tag}"] - g.dsy)
    ok = g[f"ok_{tag}"].astype(bool) if f"ok_{tag}" in g else g[f"z_{tag}"].notna()
    return {"n": int(len(g)), "ok_rate": round(float(ok.mean()), 3),
            "defocus_um_median": round(float(np.nanmedian(ez)), 2),
            "defocus_um_max": round(float(np.nanmax(ez)), 2),
            "stig_units_median": round(float(np.nanmedian(es)), 2),
            "defocus_slope": round(float(np.polyfit(g.z[ok], g[f"z_{tag}"][ok], 1)[0]), 3)}


def training_reference():
    t = pd.read_csv(os.path.join(HERE, "data", "deepfocus_lolo_predictions.csv"))
    return t[t.kind == "sym"]


def summarise(d, root):
    tr = training_reference()
    s = {"inventory": inventory(root), "n_pairs": int(len(d)),
         "locations_with_pairs": sorted({f"{a}/{b}" for a, b in zip(d.specimen, d.series)}),
         "note": ("Frozen model (no refitting). Ground truth from file names. Only complete symmetric pairs are "
                  "used; locations with scattered single images cannot be inverted.")}
    by = {}
    for p, g in d.groupby("p"):
        t = tr[tr.p == p].dropna(subset=["z_phys"])
        by[f"+-{p / 1e3:g} um"] = {"test": {tag: stats(g, tag) for tag in ("phys", "hyb")},
                                   "training_held_out": {tag: stats(t, tag) for tag in ("phys", "hyb")} if len(t) else None,
                                   "baseline": {"defocus_um_median": round(float(np.median(np.abs(g.z)) / 1e3), 2),
                                                "stig_units_median": round(float(np.median(np.hypot(g.dsx, g.dsy))), 2)}}
    s["by_step"] = by
    # location-to-location spread of the defocus scale (the dominant error far from focus)
    f = lambda g: float(np.polyfit(g.z, g.z_phys, 1)[0])  # noqa: E731
    t5 = tr[tr.p == 5000]
    v = pd.read_csv(os.path.join(HERE, "data", "deepfocus_external_predictions.csv"))
    v5 = v[v.p == 5000]
    sl = np.r_[t5.groupby("series").apply(f).values, v5.groupby("series").apply(f).values]
    s["defocus_scale_by_location"] = {"training_and_validation_min": round(float(sl.min()), 2),
                                      "training_and_validation_max": round(float(sl.max()), 2),
                                      "training_and_validation_sd": round(float(sl.std()), 2),
                                      "test": {f"{a}/{b}": round(f(g), 2) for (a, b), g in d[d.p == 5000].groupby(["specimen", "series"])}}
    g5, t5b = d[d.p == 5000], t5[np.abs(t5.z) > 15000]
    s["far_from_focus_+-5um"] = {"test_|z|>15um_n": int((np.abs(g5.z) > 15000).sum()),
                                 "test_phys_um": round(float(np.median(np.abs(g5.z_phys - g5.z)[np.abs(g5.z) > 15000]) / 1e3), 2),
                                 "training_phys_um": round(float(np.median(np.abs(t5b.z_phys - t5b.z)) / 1e3), 2)}
    return s


def figure(d, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    a = ax[0]
    for p, mk in ((2000, "^"), (5000, "o"), (10000, "s")):
        g = d[d.p == p]
        a.scatter(g.z / 1e3, g.z_phys / 1e3, marker=mk, s=30, alpha=.8, label=f"±{p / 1e3:g} µm pair")
    a.plot([-21, 21], [-21, 21], "k-", lw=1)
    a.set_xlabel("true defocus (µm)")
    a.set_ylabel("predicted defocus, physics only (µm)")
    a.set_title("(a) Test location: reads ~19 % high far from focus", fontsize=10)
    a.legend(fontsize=8, loc="upper left")
    a = ax[1]
    keys = [k for k in s["by_step"] if s["by_step"][k]["training_held_out"]]
    x = np.arange(len(keys))
    w = 0.2
    for i, (src, tag, lab) in enumerate((("training_held_out", "phys", "training, physics"),
                                        ("test", "phys", "test, physics"),
                                        ("training_held_out", "hyb", "training, physics + ridge"),
                                        ("test", "hyb", "test, physics + ridge"))):
        a.bar(x + (i - 1.5) * w, [s["by_step"][k][src][tag]["defocus_um_median"] for k in keys], w, label=lab)
    a.set_xticks(x)
    a.set_xticklabels([k.replace("+-", "±").replace(" um", " µm") for k in keys])
    a.set_xlabel("focus step of the pair")
    a.set_ylabel("median |defocus error| (µm)")
    a.set_title("(b) A ±10 µm pair matches training", fontsize=10)
    a.legend(fontsize=7.5)
    a = ax[2]
    sc = s["defocus_scale_by_location"]
    t = training_reference()
    t5 = t[t.p == 5000]
    v = pd.read_csv(os.path.join(HERE, "data", "deepfocus_external_predictions.csv"))
    f = lambda g: np.polyfit(g.z, g.z_phys, 1)[0]  # noqa: E731
    a.hist([t5.groupby("series").apply(f), v[v.p == 5000].groupby("series").apply(f)], bins=np.arange(0.55, 1.3, 0.05),
           stacked=True, label=["training locations (17)", "validation locations (23)"])
    for k, val in sc["test"].items():
        a.axvline(val, color="k", lw=2, label=f"test location ({k})")
    a.axvline(1, color="grey", ls=":", lw=1)
    a.set_xlabel("defocus scale of a location (fitted slope, ±5 µm pair)")
    a.set_ylabel("locations")
    a.set_title("(c) The test location is at the high end of the spread", fontsize=10)
    a.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Fig. 16  Frozen model on the DeepFocus test folder (no refitting)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    d = predict(a.root, a.cache)
    s = summarise(d, a.root)
    d.to_csv(os.path.join(HERE, "data", "deepfocus_test_predictions.csv"), index=False)
    with open(os.path.join(HERE, "data", "deepfocus_test_set.json"), "w") as f:
        json.dump(s, f, indent=1)
    figure(d, s, os.path.join(ROOT, "docs", "figures", "fig16_deepfocus_test_set.png"))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
