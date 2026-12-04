"""Closed-loop check of the image simulator against real SEM images (Thermo Fisher Helios G4 PFIB UXe, USC CNI).

For each real TIFF: read the acquisition parameters from the file (kV, current, dwell, frame integration, pixel size,
detector), measure the image (semtwin.real_images.measure_image), build a particle phantom with the measured size
distribution and coverage at the same pixel size, simulate the image with the same parameters, measure the simulated
image in exactly the same way, and compare. The particle statistics are taken from the real image (a fit); everything
else - contrast, noise, edge blur, detector filtering, display levels - is predicted.

Usage: python validation/real_image_comparison.py path/to/*.tif   (writes docs/figures/fig10_real_vs_simulated.png
and validation/data/real_image_calibration.json)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT]
from semtwin.real_images import (read_fei_tiff, measure_image, simulate_like, guess_material, KEYS,  # noqa: E402
                                 DETECTOR_MAP)
from semtwin.imaging import DISPLAY_LEVELS_BY_SIGNAL                                  # noqa: E402
from semtwin.imaging import particle_phantom, render, display_image, IMAGE_CALIBRATION, INSULATING                  # noqa: E402
from semtwin.planner import eta_for, mc_summary, thickness_response                                     # noqa: E402
from semtwin.analytical import se_yield, kanaya_okayama_range_um                    # noqa: E402
from semtwin.materials import get_material                                          # noqa: E402
from semtwin.optics import SOURCES, optimal_probe                                    # noqa: E402
from semtwin.detection import DETECTORS, ETD, BSE_CH                                 # noqa: E402

def main(paths):
    rows = []
    figs = []
    for p in paths:
        a, par = read_fei_tiff(p)
        m = measure_image(a, par["pixel_nm"])
        mat = guess_material(p)
        sim, ph = simulate_like(par, m, mat)
        ms = measure_image(sim, par["pixel_nm"])
        sig = DETECTORS[DETECTOR_MAP.get(par["detector"], ETD)].signal
        disp = display_image(sim, ph, DISPLAY_LEVELS_BY_SIGNAL[sig])
        ms["display_background"] = float(disp[ph.phase == 0].mean())
        ms["display_particle"] = float(disp[ph.phase > 0].mean())
        name = os.path.basename(p)
        print(f"\n{name}: {par['detector']} {par['E0_keV']:g} kV {par['Ip_A'] * 1e9:.2g} nA, dwell "
              f"{par['dwell_s'] * 1e6:g} us x {par['integrate']} frames, pixel {par['pixel_nm']:.0f} nm, {mat} on C")
        print(f"  {'metric':26s} {'real':>8s} {'simulated':>10s}")
        r = dict(file=name, material=mat, **{k: v for k, v in par.items()})
        for k, lab, fmt in KEYS:
            print(f"  {lab:26s} {fmt.format(m[k]):>8s} {fmt.format(ms[k]):>10s}")
            r["real_" + k], r["sim_" + k] = float(m[k]), float(ms[k])
        rows.append(r)
        figs.append((name, par, a, sim, ph))
    out = os.path.join(ROOT, "validation", "data", "real_image_calibration.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1, default=float)
    print("\nwrote", out)
    _figure(figs)


def _figure(figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = []
    for det in ("ETD", "CBS"):
        pick += [f for f in figs if f[1]["detector"] == det][:1]
    fig, axs = plt.subplots(len(pick), 2, figsize=(9, 4.4 * len(pick)))
    axs = np.atleast_2d(axs)
    for row, (name, par, real, sim, ph) in zip(axs, pick):
        n = sim.shape[0]
        y0, x0 = (real.shape[0] - n) // 2, (real.shape[1] - n) // 2
        row[0].imshow(display_image(real[y0:y0 + n, x0:x0 + n]), cmap="gray", vmin=0, vmax=1)
        sig = DETECTORS[DETECTOR_MAP.get(par["detector"], ETD)].signal
        row[1].imshow(display_image(sim, ph, DISPLAY_LEVELS_BY_SIGNAL[sig]), cmap="gray", vmin=0, vmax=1)
        t = f"{par['detector']} {par['E0_keV']:g} kV, {par['Ip_A'] * 1e9:.2g} nA, {par['pixel_nm']:.0f} nm px"
        row[0].set_title("Real (Helios G4 PFIB): " + t, fontsize=8)
        row[1].set_title("SEM-Twin, same parameters", fontsize=8)
        for ax in row:
            ax.axis("off")
            L = 50e3 if par["pixel_nm"] > 300 else 20e3
            ax.plot([20, 20 + L / par["pixel_nm"]], [n - 30, n - 30], "y-", lw=3)
            ax.text(20, n - 45, f"{L / 1e3:.0f} µm", color="y", fontsize=8)
    fig.tight_layout()
    out = os.path.join(ROOT, "docs", "figures", "fig10_real_vs_simulated.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
