"""Build the pair table for the DeepFocus focus/astigmatism calibration.

For every base position (known defocus z and stigmator offset ds relative to the expert's best setting) the
dataset holds images at working distance wd + p for p in {+-0.5, +-1, +-2, +-5, +-10} um.  Each pair of images of
the same area gives the blur change d_sigma^2(theta) (semtwin.focus.pair_dsigma2) and its three harmonic
coefficients c0, c1, c2 (px^2).

Pairs used
  sym : (wd+p, wd-p)       delta = 2p, midpoint = base z
  up  : (wd+p, base)       delta = p,  midpoint = z + p/2
  down: (base, wd-p)       delta = p,  midpoint = z - p/2

Usage:  python validation/deepfocus_pairs.py  <features_dir> <csv_root>  -> validation/data/deepfocus_pairs.csv
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from semtwin.focus import harmonic_fit, pair_dsigma2, N_THETA  # noqa: E402

HERE = os.path.dirname(__file__)


def load(feat_dir, fname):
    p = os.path.join(feat_dir, fname[:-4] + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def build(feat_dir, csv_root):
    rows = []
    for csv in sorted(glob.glob(os.path.join(csv_root, "*", "*_summary.csv"))):
        s = int(re.search(r"series_(\d+)_", csv).group(1))
        df = pd.read_csv(csv, index_col=0)
        tgt = df.iloc[0]
        bases = df[df.fname.str.endswith("_base.png")]
        for _, b in bases.iterrows():
            stem = b.fname[:-len("_base.png")]
            z = (b.wd - b.target_wd) * 1e9
            dsx, dsy = b.astigmx - b.target_astigx, b.astigmy - b.target_astigy
            Fb = load(feat_dir, b.fname)
            for p in (500, 1000, 2000, 5000, 10000):
                Fp = load(feat_dir, f"{stem}_pert{p}.png")
                Fm = load(feat_dir, f"{stem}_pert-{p}.png")
                cand = []
                if Fp is not None and Fm is not None:
                    cand.append(("sym", Fp, Fm, 2 * p, z))
                if Fp is not None and Fb is not None:
                    cand.append(("up", Fp, Fb, p, z + p / 2))
                if Fb is not None and Fm is not None:
                    cand.append(("down", Fb, Fm, p, z - p / 2))
                for kind, A, B, delta, zmid in cand:
                    d, e, nb = pair_dsigma2(A, B)
                    c, cov = harmonic_fit(d, e)
                    r = dict(series=s, base=stem, kind=kind, p=p, delta=delta, z=zmid, dsx=dsx, dsy=dsy,
                             nok=int(np.isfinite(d).sum()))
                    if c is not None:
                        r.update(c0=c[0], c1=c[1], c2=c[2], e0=np.sqrt(cov[0, 0]), e1=np.sqrt(cov[1, 1]),
                                 e2=np.sqrt(cov[2, 2]))
                    for k in range(N_THETA):
                        r[f"d{k}"] = d[k]
                    rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    feat = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/df_feat"
    root = sys.argv[2] if len(sys.argv) > 2 else "/mnt/user-data/uploads/deepfocus_dataset/train_valid/defocus_series_v2"
    out = build(feat, root)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    out.to_csv(os.path.join(HERE, "data", "deepfocus_pairs.csv"), index=False)
    print(len(out), "pairs from", out.series.nunique(), "locations;", out.c0.notna().sum(), "with a harmonic fit")
