"""Benchmark against real-world SEM optimisation data: Bielicka et al., Measurement 253, 117513 (2025),
"Optimization of measurement conditions in SEM microscopy - a case study".

Their experiment: FEI Inspect S60 (tungsten filament), SE imaging of Al, brass, Cu, Ag and Sn surfaces at 5, 10, 12.5
and 15 kV, spot sizes 3-7, magnifications x1000, x5000, x15000; the best conditions were judged by eye
(validation/data/bielicka2025_optimal_conditions.csv).

SEM-Twin re-creates the experiment:
  * tungsten column calibrated to the Inspect S50/S60 datasheet (3.0 nm at 30 kV, 8.0 nm at 3 kV);
  * ETD secondary-electron imaging; eta and SE yield of each metal; SE2 halo from the Monte Carlo BSE spread;
  * x15000 field: HFW = 127 mm / M (Thermo Fisher/FEI display convention) -> 8.3 nm pixels at 1024 px;
  * FEI spot numbers are not currents. The paper gives no currents, so spot 3-5 is represented by 0.03-0.3 nA and
    spot 6-7 by 1-3 nA at 15 kV (assumption: ~x3 current per spot step, typical tungsten imaging range); every
    conclusion is checked over that whole range.
  * At a FIXED spot number the probe current of a thermionic gun scales with the accelerating voltage
    (brightness B ~ V; measured I ~ V at fixed spot by the TU Graz SEM laboratory, Hadley), so I(E0) = I15 * E0/15.
Image quality = texture SNR: standard deviation of the surface-detail signal (after probe blur and SE2 background)
divided by the shot noise, on a random rough surface with 25 nm correlation length and 10 nm rms height.

Run:  python validation/literature_benchmark.py      (writes docs/figures/fig9_literature_benchmark.png)
"""
import csv
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT]
from semtwin.imaging import Phantom, render                          # noqa: E402
from semtwin.planner import eta_for, mc_summary                     # noqa: E402
from semtwin.analytical import se_yield                             # noqa: E402
from semtwin.materials import get_material                          # noqa: E402
from semtwin.optics import SOURCES, optimal_probe                   # noqa: E402
from semtwin.detection import DETECTORS, ETD                        # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "bielicka2025_optimal_conditions.csv")
KV = (5.0, 10.0, 12.5, 15.0)
SPOT_CURRENTS = {"spot 3-5": (0.03e-9, 0.1e-9, 0.3e-9), "spot 6-7": (1e-9, 3e-9)}
DWELL = 10e-6
MAG_PIXEL_NM = {m: 127e6 / m / 1024 for m in (1000, 5000, 15000)}   # nm per pixel at 1024 px
MATERIALS = {"Aluminum": "Al", "Brass": "Brass (Cu-37Zn)", "Copper": "Cu", "Silver": "Ag", "Tin": "Sn"}


def rough_surface(npix=192, px_nm=8.3, corr_nm=25.0, rms_nm=10.0, seed=3):
    rng = np.random.default_rng(seed)
    h = gaussian_filter(rng.standard_normal((npix, npix)), corr_nm / px_nm)
    return h / h.std() * rms_nm


def texture_snr(material, E0, Ip, px_nm=8.3):
    src = SOURCES["Tungsten hairpin"]
    det = DETECTORS[ETD]
    npix = 192
    ph = Phantom(np.zeros((npix, npix), int), rough_surface(npix, px_nm), px_nm * npix, [material], "rough")
    dp = optimal_probe(Ip, E0, src)[0]
    eta = [eta_for(material, E0)]
    d1 = [se_yield(get_material(material), E0, eta=0.0)]
    Z = [get_material(material).mean_Z]
    r50 = mc_summary(material, E0)["r50"]
    out = render(ph, eta, Z, d1, E0_keV=E0, Ip_A=Ip, dwell_s=DWELL, detector_signal="SE",
                 collection_eff=det.collection_eff, probe_nm=dp, bse_r50_nm=r50, etd_directionality=0.3,
                 noise=False)
    E = out["expected"]
    detail = E - gaussian_filter(E, 20)            # remove the slowly varying background
    c = slice(20, -20)
    return float(detail[c, c].std() / np.sqrt(E[c, c].mean())), dp


def read_paper():
    with open(DATA) as f:
        return list(csv.DictReader(f))


def main(make_figure=True):
    paper = {r["sample"]: r for r in read_paper()}
    results = {}
    print(f"{'sample':10s} {'paper (Table 1)':18s} {'SEM-Twin best kV, spot 3-5 range':34s} texture SNR at 5/10/12.5/15 kV (spot giving 0.1 nA at 15 kV)")
    for name, mat in MATERIALS.items():
        best = []
        for I in SPOT_CURRENTS["spot 3-5"]:
            q = [texture_snr(mat, E, I * E / 15.0)[0] for E in KV]      # fixed spot: current ~ E0
            best.append(KV[int(np.argmax(q))])
        q01 = [texture_snr(mat, E, 0.1e-9 * E / 15.0)[0] for E in KV]
        results[name] = dict(best_kv=best, q=q01)
        p = paper[name]
        print(f"{name:10s} {p['table1_kV'] + ' kV':18s} {', '.join(f'{b:g}' for b in best):34s} "
              + " / ".join(f"{v:.2f}" for v in q01))
    # spot-size effect vs magnification: probe diameter vs pixel size (Inspect S60, 15 kV)
    print("\nProbe diameter vs pixel size at 15 kV (blur is visible once the probe exceeds ~2 pixels):")
    for lab, Is in SPOT_CURRENTS.items():
        for I in Is:
            dp = optimal_probe(I, 15.0, SOURCES["Tungsten hairpin"])[0]
            print(f"  {lab}  {I * 1e9:4.2g} nA -> probe {dp:5.1f} nm | "
                  + "  ".join(f"x{m}: {dp / MAG_PIXEL_NM[m]:4.2f} px" for m in (1000, 5000, 15000)))
    if make_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for name in MATERIALS:
            line, = ax[0].plot(KV, results[name]["q"], "o-", label=name)
            lo, hi = float(paper[name]["best_kV_low"]), float(paper[name]["best_kV_high"])
            sel = [i for i, E in enumerate(KV) if lo <= E <= hi]
            ax[0].plot([KV[i] for i in sel], [results[name]["q"][i] for i in sel], "*", ms=16,
                       color=line.get_color(), markeredgecolor="k")
        ax[0].set_xlabel("Accelerating voltage (kV)")
        ax[0].set_ylabel("Texture SNR (x15000, fixed spot)")
        ax[0].set_title("(a) Simulated image quality; stars = paper's best kV (Table 1)", fontsize=9)
        ax[0].legend(fontsize=7)
        Is = np.logspace(-11.5, -8.3, 60)
        for E in KV:
            ax[1].loglog(Is * 1e9, [optimal_probe(i, E, SOURCES["Tungsten hairpin"])[0] for i in Is], label=f"{E:g} kV")
        for m, ls in ((1000, ":"), (5000, "-."), (15000, "--")):
            ax[1].axhline(2 * MAG_PIXEL_NM[m], color="k", ls=ls, lw=1)
            ax[1].text(0.004, 2 * MAG_PIXEL_NM[m] * 1.1, f"2 px at x{m}", fontsize=7)
        ax[1].axvspan(0.03, 0.3, color="g", alpha=0.12)
        ax[1].axvspan(1, 3, color="r", alpha=0.12)
        ax[1].set_xlabel("Probe current (nA)  [green: spot 3-5, red: spot 6-7, assumed]")
        ax[1].set_ylabel("Probe diameter FW50 (nm)")
        ax[1].set_title("(b) Inspect S60 tungsten probe vs pixel size", fontsize=9)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        out = os.path.join(ROOT, "docs", "figures", "fig9_literature_benchmark.png")
        fig.savefig(out, dpi=150)
        print("wrote", out)
    return results


if __name__ == "__main__":
    main()
