"""Are SEM-Twin's simulated images statistically like real ones? A test built on the SEM-image histogram method of
Rahul V. M. et al., Results in Engineering 18, 101141 (2023) (median + mode filter, non-overlapping tiles, 52-bin
pixel-intensity histograms, standardisation, 1-D CNN).

For every real Thermo Fisher/FEI TIFF given on the command line, the same acquisition is simulated
(semtwin.real_images.simulate_like) and both images are cut into 128 x 128 tiles. Three checks:

  1. Jensen-Shannon distance between the mean tile histograms of real and simulated images (0 = identical);
  2. "Turing test": a 1-D CNN is trained to tell real tiles from simulated ones (balanced, 75/25 split). Test
     accuracy near 50 % means the simulated tiles cannot be told apart from real ones by their histograms;
  3. condition transfer: a 1-D CNN trained ONLY on real tiles to recognise the acquisition (CBS 193 nm px,
     CBS 270 nm px, ETD 562 nm px) is asked to classify the simulated tiles. High accuracy means the simulation
     reproduces the histogram signature of each acquisition.

Real images are converted to 8 bits as saved by the microscope (16-bit / 256); simulated images through the
operator's contrast/brightness as saved (semtwin.imaging.display_image with DISPLAY_LEVELS_BY_SIGNAL).

Usage: python validation/histogram_realism.py path/to/*.tif   (writes docs/figures/fig11_histogram_realism.png and
validation/data/histogram_realism.json)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT]
from semtwin.real_images import read_fei_tiff, measure_image, simulate_like, guess_material, DETECTOR_MAP  # noqa
from semtwin.imaging import (display_image, display_map, apply_display_map,                   # noqa: E402
                             DISPLAY_LEVELS_BY_SIGNAL)
from semtwin.detection import DETECTORS                                                        # noqa: E402
from semtwin.histogram_cnn import (preprocess, tiles, histogram_feature, standardise, CNN1D,    # noqa: E402
                                   train_test_split, js_distance)

TILE = 128


def real_u8(a, params):
    """The image as saved: 8-bit files unchanged, 16-bit files divided by 256."""
    return (np.clip(a, 0, 255) if params["bits"] == 8 else np.clip(a / 256.0, 0, 255)).astype(np.uint8)


def condition(params):
    return f"{params['detector']} {params['pixel_nm']:.0f} nm px"


def tile_hists(u8):
    return np.array([histogram_feature(t) for t in tiles(preprocess(u8), TILE)])


def settings_key(params):
    """Images taken with identical detector and beam settings share one operator display map."""
    return (params["detector"], params["contrast"], params["brightness"], params["E0_keV"], params["Ip_A"],
            params["dwell_s"], params["integrate"])


def simulated_u8(params, meas, mat, seeds=(1, 2, 3), shared_maps=None):
    """Simulated images as the microscope would save them. Images with identical settings share the operator's
    display map, calibrated on the group's reference image (averaged over its seeds)."""
    signal = DETECTORS[DETECTOR_MAP[params["detector"]]].signal if params["detector"] in DETECTOR_MAP else "SE"
    sims = [simulate_like(params, meas, mat, npix=768, seed=s) for s in seeds]
    maps = [display_map(sim, ph, DISPLAY_LEVELS_BY_SIGNAL[signal]) for sim, ph in sims]
    if shared_maps is None:          # default: the operator's map anchored on each image (robust)
        return [(apply_display_map(sim, m) * 255).round().astype(np.uint8) for (sim, _), m in zip(sims, maps)]
    own = (float(np.mean([m[0] for m in maps])), float(np.mean([m[1] for m in maps])))
    dmap = shared_maps.setdefault(settings_key(params), own)
    return [(apply_display_map(sim, dmap) * 255).round().astype(np.uint8) for sim, _ in sims]


def run(paths, seeds=(1, 2, 3), verbose=True, share_display=False):
    real_H, sim_H, rows = {}, {}, []
    shared = {}
    # the reference image of each settings group (the one with the most common pixel size) sets the display map
    paths = sorted(paths, key=lambda q: abs(read_fei_tiff(q)[1]["pixel_nm"] - 193))
    for p in paths:
        a, par = read_fei_tiff(p)
        m = measure_image(a, par["pixel_nm"])
        c = condition(par)
        hr = tile_hists(real_u8(a, par))
        hs = np.vstack([tile_hists(u) for u in simulated_u8(par, m, guess_material(p), seeds,
                                                             shared if share_display else None)])
        real_H.setdefault(c, []).append(hr)
        sim_H.setdefault(c, []).append(hs)
        rows.append(dict(file=os.path.basename(p), condition=c, n_real_tiles=len(hr), n_sim_tiles=len(hs),
                         js_distance=js_distance(hr.mean(0), hs.mean(0))))
        if verbose:
            print(f"{os.path.basename(p)[:40]:40s} {c:18s} JS distance real vs sim = {rows[-1]['js_distance']:.3f}")
    conds = sorted(real_H)
    R = {c: np.vstack(real_H[c]) for c in conds}
    S = {c: np.vstack(sim_H[c]) for c in conds}
    # 2. real-vs-simulated discriminator (balanced)
    rng = np.random.default_rng(0)
    Xr, Xs = np.vstack(list(R.values())), np.vstack(list(S.values()))
    n = min(len(Xr), len(Xs))
    Xr, Xs = Xr[rng.choice(len(Xr), n, replace=False)], Xs[rng.choice(len(Xs), n, replace=False)]
    X = standardise(np.vstack([Xr, Xs]))
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    tr, te = train_test_split(X, y, seed=1)
    disc = CNN1D(n_classes=2, seed=2)
    disc.fit(X[tr], y[tr], X[te], y[te])
    disc_acc = float(np.mean(disc.predict(X[te]) == y[te]))
    per_cond_disc = {}
    for c in conds:
        k = min(len(R[c]), len(S[c]))
        Xc = standardise(np.vstack([R[c][:k], S[c][:k]]))
        yc = np.r_[np.zeros(k, int), np.ones(k, int)]
        per_cond_disc[c] = float(np.mean(disc.predict(Xc) == yc))
    # 3. condition classifier trained on real tiles only, applied to simulated tiles
    Xc_r = standardise(np.vstack([R[c] for c in conds]))
    yc_r = np.concatenate([np.full(len(R[c]), i) for i, c in enumerate(conds)])
    tr, te = train_test_split(Xc_r, yc_r, seed=3)
    cls = CNN1D(n_classes=len(conds), seed=4)
    cls.fit(Xc_r[tr], yc_r[tr], Xc_r[te], yc_r[te])
    real_test_acc = float(np.mean(cls.predict(Xc_r[te]) == yc_r[te]))
    transfer = {c: float(np.mean(cls.predict(standardise(S[c])) == i)) for i, c in enumerate(conds)}
    res = dict(per_image=rows, discriminator_test_accuracy=disc_acc, discriminator_by_condition=per_cond_disc,
               condition_classifier_real_test_accuracy=real_test_acc, condition_transfer_to_simulated=transfer,
               mean_hist_real={c: R[c].mean(0).tolist() for c in conds},
               mean_hist_sim={c: S[c].mean(0).tolist() for c in conds})
    if verbose:
        print(f"\nReal-vs-simulated CNN discriminator: test accuracy {disc_acc:.1%} (50 % = indistinguishable)")
        for c in conds:
            print(f"   {c:18s} tiles correctly labelled real/sim: {per_cond_disc[c]:.1%}")
        print(f"Condition classifier trained on real tiles: real test accuracy {real_test_acc:.1%}")
        for c in conds:
            print(f"   simulated {c:18s} classified as the right condition: {transfer[c]:.1%}")
    return res


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(res["mean_hist_real"])
    fig, axs = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.3))
    x = np.arange(52) * 5
    for ax, c in zip(np.atleast_1d(axs), conds):
        ax.plot(x, res["mean_hist_real"][c], "k-", lw=2, label="real (Helios)")
        ax.plot(x, res["mean_hist_sim"][c], "r--", lw=2, label="SEM-Twin")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("pixel intensity (8-bit, bins of 5)")
        ax.set_ylabel("fraction of pixels")
        ax.legend(fontsize=7)
    fig.suptitle(f"Tile histograms after median + mode filtering; real-vs-sim CNN accuracy "
                 f"{res['discriminator_test_accuracy']:.0%} (50 % = indistinguishable)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    r = run(sys.argv[1:])
    with open(os.path.join(ROOT, "validation", "data", "histogram_realism.json"), "w") as f:
        json.dump(r, f, indent=1)
    figure(r, os.path.join(ROOT, "docs", "figures", "fig11_histogram_realism.png"))
