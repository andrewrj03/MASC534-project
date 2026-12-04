"""Unknown-sample challenge (reproduces Fig. 7 and Table 4 of the README).

A hypothetical two-phase Ni-Al film (phase A = Ni0.50Al0.50 ~ NiAl, phase B = Ni0.75Al0.25 ~ Ni3Al)
of thickness 120 nm on Si is 'measured' by independent high-statistics Monte Carlo with realistic
calibration noise. The simulator then recovers t, x_A, x_B from (i) BSE alone and (ii) BSE + EDS.

    python examples/unknown_sample_demo.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from semtwin import thinfilm  # noqa: E402

TRUTH = dict(t=120.0, xA=0.50, xB=0.75)


def zoom_box(t, x, L, level=0.011, min_t=40.0, min_x=0.08):
    """Axis limits enclosing the 3-sigma region with padding (full range if it is broad)."""
    ti, xi = np.nonzero(L >= level)
    tlo, thi, xlo, xhi = t[ti].min(), t[ti].max(), x[xi].min(), x[xi].max()
    tc, xc = (tlo + thi) / 2, (xlo + xhi) / 2
    ht = max((thi - tlo) * 1.5, min_t) / 2
    hx = max((xhi - xlo) * 1.5, min_x) / 2
    if 2 * ht > 300:
        return 0, 450, 0, 1
    return max(tc - ht, 0), tc + ht, max(xc - hx, 0), min(xc + hx, 1)


def main(n=20000):
    fm = thinfilm.ForwardModel.load()
    meas = thinfilm.measure_synthetic(TRUTH["t"], [TRUTH["xA"], TRUTH["xB"]], fm.kv, n=n, std=fm.std)
    np.savez(os.path.join(ROOT, "examples", "unknown_sample_measurement.npz"), kv=meas.kv, eta=meas.eta,
             eta_sigma=meas.eta_sigma, kratio=meas.kratio, k_sigma=meas.k_sigma)
    cases = {
        "BSE, 20 kV only": thinfilm.posterior(fm, meas, use_eds=False, kv_use=[20.0], nt=601, nx=201),
        "BSE, 3–25 kV": thinfilm.posterior(fm, meas, use_eds=False, nt=601, nx=201),
        "BSE + EDS, 3–25 kV": thinfilm.posterior(fm, meas, use_eds=True, nt=601, nx=201),
    }
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    kv = meas.kv
    axes[0].errorbar(kv, meas.eta[0], meas.eta_sigma[0], fmt="o", label="phase A (meas.)")
    axes[0].errorbar(kv, meas.eta[1], meas.eta_sigma[1], fmt="s", label="phase B (meas.)")
    axes[0].set_xlabel("E0 (keV)")
    axes[0].set_ylabel("η")
    axes[0].set_title("(a) 'Measured' BSE yield")
    for i, (lab, post) in enumerate(cases.items()):
        t = thinfilm.credible_interval(post["t"], post["p_t"])
        xa = thinfilm.credible_interval(post["x"], post["p_x"][0])
        xb = thinfilm.credible_interval(post["x"], post["p_x"][1])
        rows.append((lab, t, xa, xb))
        L = np.exp(post["logL"][0] - post["logL"][0].max())
        ax = axes[1 + i]
        ax.contourf(post["x"], post["t"], L, levels=[0.011, 0.135, 0.61, 1.0],
                    colors=["#c6dbef", "#6baed6", "#08519c"])
        ax.plot(TRUTH["xA"], TRUTH["t"], "r*", ms=11, label="truth")
        ax.set_xlabel("Ni fraction, phase A")
        ax.set_ylabel("t (nm)")
        ax.set_title(f"({'bcd'[i]}) {lab}")
        tlo, thi, xlo, xhi = zoom_box(post["t"], post["x"], L)
        ax.set_ylim(tlo, thi)
        ax.set_xlim(xlo, xhi)
        if thi - tlo < 300:
            ax.set_title(f"({'bcd'[i]}) {lab}  [zoomed]")
    tm = rows[-1][1][0]
    pe, _ = fm.predict(np.array([tm, tm]), np.array([rows[-1][2][0], rows[-1][3][0]]))
    axes[0].plot(fm.kv, pe[0], "C0-", lw=1, label="fit A")
    axes[0].plot(fm.kv, pe[1], "C1-", lw=1, label="fit B")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.suptitle("Fig. 7  Unknown-sample challenge: 1σ/2σ/3σ likelihood regions for phase A")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "figures", "fig7_unknown_sample.png"))

    lines = ["## Table 4. Unknown-sample inversion (truth: t = 120 nm, x_A = 0.50, x_B = 0.75)\n",
             "| Data used | t (nm) [68 % CI] | x_Ni,A [68 % CI] | x_Ni,B [68 % CI] |", "|---|---|---|---|"]
    for lab, t, xa, xb in rows:
        lines.append(f"| {lab} | {t[0]:.0f} [{t[1]:.0f}, {t[2]:.0f}] | {xa[0]:.2f} [{xa[1]:.2f}, {xa[2]:.2f}] "
                     f"| {xb[0]:.2f} [{xb[1]:.2f}, {xb[2]:.2f}] |")
    txt = "\n".join(lines)
    with open(os.path.join(ROOT, "docs", "unknown_sample_results.md"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
