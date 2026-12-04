"""Reproduce every validation figure/table in the README.

    python validation/run_validation.py            # ~3-5 min on a laptop
    python validation/run_validation.py --quick    # fewer electrons, for a smoke test

Outputs: docs/figures/*.png and docs/validation_results.md
If validation/data/experimental_eta.csv contains measured points (e.g. transcribed from
D. C. Joy's "Database of electron-solid interactions"), they are overlaid automatically.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from semtwin.materials import get_material, ELEMENTS
from semtwin.montecarlo import bulk, simulate, Layer
from semtwin.analytical import (eta_reuter, eta_hunger_kuchler, kanaya_okayama_range_um,
                                eta_thin_film_single_scattering, thomas_fermi_alpha)
from semtwin.optics import SOURCES, optimal_probe
from semtwin import uncertainty

FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def load_experimental():
    p = os.path.join(ROOT, "validation", "data", "experimental_eta.csv")
    rows = []
    if os.path.exists(p):
        with open(p) as f:
            for r in csv.DictReader(line for line in f if not line.startswith("#")):
                try:
                    rows.append((int(r["Z"]), float(r["E0_keV"]), float(r["eta"]), r.get("source", "")))
                except (KeyError, ValueError):
                    pass
    return rows


def fig_eta_vs_Z(n, lines):
    els = ["C", "Al", "Si", "Ti", "Fe", "Ni", "Cu", "Ge", "Mo", "Ag", "W", "Pt", "Au"]
    Zs = np.array([ELEMENTS[e][0] for e in els])
    kvs = [10, 20, 30]
    exp = load_experimental()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    table = []
    for ax, kv in zip(axes, kvs):
        mc, err = [], []
        for e in els:
            r = bulk(get_material(e), kv, n_electrons=n, seed=1, n_traj=0)
            mc.append(r.eta)
            err.append(r.eta_std)
        mc, err = np.array(mc), np.array(err)
        hk = eta_hunger_kuchler(Zs, kv)
        Zc = np.linspace(4, 83, 200)
        ax.plot(Zc, eta_reuter(Zc), "k--", lw=1, label="Reuter (1972) fit")
        ax.plot(Zc, eta_hunger_kuchler(Zc, kv), "C1-", lw=1, label="Hunger & Küchler (1979)")
        ax.errorbar(Zs, mc, yerr=err, fmt="o", ms=3.5, color="C0", label=f"This MC (N={n})")
        ex = [(z, e) for z, k, e, _ in exp if abs(k - kv) < 0.5]
        if ex:
            ax.plot(*zip(*ex), "s", mfc="none", color="C3", label="Experiment (CSV)")
        ax.set_title(f"E0 = {kv} keV")
        ax.set_xlabel("Atomic number Z")
        for e, z, m, s, h in zip(els, Zs, mc, err, hk):
            table.append((kv, e, z, m, s, h, eta_reuter(z), (m - h) / h * 100))
    axes[0].set_ylabel("Backscatter coefficient η")
    axes[0].legend(fontsize=7)
    fig.suptitle("Fig. 2  BSE coefficient: Monte Carlo vs. experiment-based fits")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_eta_vs_Z.png"))
    plt.close(fig)

    dev = np.array([t[-1] for t in table])
    lines.append("## Table 1. BSE coefficient η — Monte Carlo vs. Hunger–Küchler (H–K) and Reuter fits\n")
    lines.append("| E0 (keV) | Element | Z | η (MC) ± σ_stat | η (H–K) | η (Reuter) | MC − H–K (%) |")
    lines.append("|---|---|---|---|---|---|---|")
    for kv, e, z, m, s, h, rt, d in table:
        lines.append(f"| {kv} | {e} | {z} | {m:.3f} ± {s:.3f} | {h:.3f} | {rt:.3f} | {d:+.1f} |")
    lowZ = np.array([abs(t[-1]) for t in table if t[2] <= 30])
    hiZ = np.array([abs(t[-1]) for t in table if t[2] > 30])
    lines.append(f"\nMean |deviation| from H–K: all {np.mean(np.abs(dev)):.1f} %, "
                 f"Z ≤ 30: {lowZ.mean():.1f} %, Z > 30: {hiZ.mean():.1f} %.  "
                 f"Signed mean deviation: {dev.mean():+.1f} %.\n")
    return table


def fig_range(n, lines):
    mats = ["Al", "Cu", "Au"]
    kvs = np.array([5, 10, 15, 20, 25, 30])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    lines.append("## Table 2. Electron penetration: Monte Carlo vs. Kanaya–Okayama range R_KO\n")
    lines.append("| Material | E0 (keV) | R_KO (nm) | MC max depth (nm) | MC 95th pct depth (nm) | max/R_KO |")
    lines.append("|---|---|---|---|---|---|")
    for i, m in enumerate(mats):
        mat = get_material(m)
        dmax, d95 = [], []
        for kv in kvs:
            r = bulk(mat, kv, n_electrons=n, seed=2, n_traj=0)
            dmax.append(r.max_depth_nm.max())
            d95.append(r.depth_percentile_nm(95))
        ko = kanaya_okayama_range_um(mat, kvs) * 1e3
        ax.loglog(kvs, ko, "-", color=f"C{i}", label=f"{m}  R_KO")
        ax.loglog(kvs, dmax, "o", color=f"C{i}", ms=4, label=f"{m}  MC max depth")
        ax.loglog(kvs, d95, "^", color=f"C{i}", ms=3, mfc="none", label=f"{m}  MC 95 %")
        for kv, a, b, c in zip(kvs, ko, dmax, d95):
            lines.append(f"| {m} | {kv} | {a:.0f} | {b:.0f} | {c:.0f} | {b / a:.2f} |")
    ax.set_xlabel("Beam energy E0 (keV)")
    ax.set_ylabel("Depth (nm)")
    ax.set_title("Fig. 3  Penetration depth vs. E0")
    ax.legend(fontsize=6, ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_range_vs_KO.png"))
    plt.close(fig)
    lines.append("")


def fig_interaction_volume():
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for col, (m, kv) in enumerate([("Si", 5), ("Si", 20), ("Au", 20)]):
        r = bulk(get_material(m), kv, n_electrons=1500, seed=3, n_traj=60)
        ax = axes[0, col]
        for tr in r.trajectories:
            ax.plot(tr[:, 0], tr[:, 2], lw=0.4)
        R = kanaya_okayama_range_um(get_material(m), kv) * 1e3
        ax.axhline(R, color="k", ls="--", lw=0.8)
        ax.set_ylim(1.15 * R, -0.05 * R)
        ax.set_xlim(-0.8 * R, 0.8 * R)
        ax.set_aspect("equal")
        ax.set_title(f"{m}, {kv} keV: trajectories (dashed = R_KO)")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("depth z (nm)")
        ax = axes[1, col]
        H = r.dep_hist.T
        ext = [r.dep_x_edges_nm[0], r.dep_x_edges_nm[-1], r.dep_z_edges_nm[-1], r.dep_z_edges_nm[0]]
        ax.imshow(np.log10(H + H.max() * 1e-4), extent=ext, cmap="inferno", aspect="equal")
        ax.set_ylim(1.15 * R, 0)
        ax.set_xlim(-0.8 * R, 0.8 * R)
        ax.set_title("log10 energy deposition")
        ax.set_xlabel("x (nm)")
    fig.suptitle("Fig. 1  Interaction volume from the Monte Carlo engine")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_interaction_volume.png"))
    plt.close(fig)


def fig_thin_film(n, lines):
    """BSE from Au films on Si and transmission through free-standing Al films."""
    E0 = 20
    ts = np.array([0, 10, 25, 50, 100, 200, 300, 500, 800])
    eta = []
    for t in ts:
        layers = [Layer(get_material("Si"))] if t == 0 else [Layer(get_material("Au"), t), Layer(get_material("Si"))]
        eta.append(simulate(layers, E0, n_electrons=n, seed=4, n_traj=0).eta)
    RAu = kanaya_okayama_range_um(get_material("Au"), E0) * 1e3
    tAl = np.array([100, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500])
    T = [simulate([Layer(get_material("Al"), t)], E0, n_electrons=n, seed=5, n_traj=0).transmission for t in tAl]
    RAl = kanaya_okayama_range_um(get_material("Al"), E0) * 1e3
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    axes[0].plot(ts, eta, "o-", ms=4)
    axes[0].axhline(eta_hunger_kuchler(79, E0), color="C1", ls="--", lw=1, label="bulk Au (H–K)")
    axes[0].axhline(eta_hunger_kuchler(14, E0), color="C2", ls="--", lw=1, label="bulk Si (H–K)")
    axes[0].axvline(RAu, color="k", ls=":", lw=1, label="R_KO(Au)")
    axes[0].set_xlabel("Au film thickness (nm)")
    axes[0].set_ylabel("η")
    axes[0].set_title("(a) Au film on Si, 20 keV")
    axes[0].legend(fontsize=7)
    axes[1].plot(tAl, T, "o-", ms=4)
    axes[1].axvline(RAl, color="k", ls=":", lw=1, label="R_KO(Al)")
    axes[1].set_xlabel("Free-standing Al film thickness (nm)")
    axes[1].set_ylabel("Transmission fraction")
    axes[1].set_title("(b) Transmission through Al, 20 keV")
    axes[1].legend(fontsize=7)
    # (c) single-scattering limit, MASC 534 Lec 17: eta = pi n t Z^2 a0^2 (Ry/E0)^2
    tss = np.array([1, 2, 5, 10, 20, 50, 100])
    rows_ss = []
    for i, m in enumerate(["Au", "C"]):
        mat = get_material(m)
        mc, er = [], []
        for t in tss:
            r = simulate([Layer(mat, float(t))], E0, n_electrons=max(n * 5, 4000), seed=6, n_traj=0)
            mc.append(r.eta)
            er.append(r.eta_std)
        th = eta_thin_film_single_scattering(mat, tss, E0)
        axes[2].errorbar(tss, np.maximum(mc, 1e-6), yerr=er, fmt="o", ms=4, color=f"C{i}", label=f"{m} MC")
        axes[2].plot(tss, th, "-", color=f"C{i}", lw=1, label=f"{m} single scattering")
        rows_ss += [(m, t, a, b, c) for t, a, b, c in zip(tss, mc, er, th)]
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-5, 1)
    axes[2].set_xlabel("Free-standing film thickness (nm)")
    axes[2].set_ylabel("η")
    axes[2].set_title("(c) Single-scattering limit (Lec 17)")
    axes[2].legend(fontsize=7)
    fig.suptitle("Fig. 4  Thin-film behaviour")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_thin_film.png"))
    plt.close(fig)
    sat = ts[np.argmax(np.array(eta) >= 0.9 * eta[-1])]
    t0 = tAl[np.argmax(np.array(T) < 0.01)] if np.any(np.array(T) < 0.01) else np.nan
    lines.append("## Thin-film checks (20 keV)\n")
    lines.append(f"* Au on Si: η reaches 90 % of its thick-film value at t ≈ {sat:.0f} nm "
                 f"= {sat / RAu:.2f} R_KO(Au) (R_KO = {RAu:.0f} nm).")
    lines.append(f"* Free-standing Al: transmission falls below 1 % at t ≈ {t0:.0f} nm "
                 f"= {t0 / RAl:.2f} R_KO(Al) (R_KO = {RAl:.0f} nm).\n")
    lines.append("### Table 2b. Free-standing films vs the single-scattering formula η = πntZ²a₀²(Ry/E₀)² (Lec 17), 20 keV\n")
    lines.append("| Film | t (nm) | η MC ± σ | η single scattering | MC / formula |")
    lines.append("|---|---|---|---|---|")
    for m, t, a, b, c in rows_ss:
        lines.append(f"| {m} | {t} | {a:.5f} ± {b:.5f} | {c:.5f} | {a / c:.2f} |")
    lines.append("")
    lines.append("### Screening parameter: Thomas–Fermi (Lec 10) vs Joy's α = 3.4e-3 Z^0.67/E\n")
    lines.append("| Z | E0 (keV) | α (Thomas–Fermi) | α (Joy) | ratio |")
    lines.append("|---|---|---|---|---|")
    for Z in (6, 29, 79):
        for E in (5, 20):
            a1, a2 = thomas_fermi_alpha(Z, E), 3.4e-3 * Z ** 0.67 / E
            lines.append(f"| {Z} | {E} | {a1:.3e} | {a2:.3e} | {a1 / a2:.3f} |")
    lines.append("")


def fig_probe(lines):
    I = np.logspace(-12, -7, 60)
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for i, (name, src) in enumerate(SOURCES.items()):
        for ls, kv in [("-", 20), ("--", 2)]:
            d = [optimal_probe(ii, kv, src)[0] for ii in I]
            ax.loglog(I * 1e9, d, ls, color=f"C{i}", label=f"{name}, {kv} kV")
    ax.set_xlabel("Probe current (nA)")
    ax.set_ylabel("Optimised probe diameter (nm)")
    ax.set_title("Fig. 5  Probe size vs. current (Eq. 8)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_probe_size.png"))
    plt.close(fig)
    d, a, parts = optimal_probe(1e-9, 20, SOURCES["Schottky FEG"])
    dW, aW, _ = optimal_probe(1e-9, 20, SOURCES["Tungsten hairpin"])
    lines.append("## Probe size (Eq. 8), 1 nA at 20 kV\n")
    lines.append(f"* Schottky FEG: d_p = {d:.1f} nm at α = {a * 1e3:.1f} mrad "
                 f"(Gaussian {parts['gauss']:.1f}, spherical {parts['spherical']:.1f}, "
                 f"chromatic {parts['chromatic']:.1f}, diffraction {parts['diffraction']:.1f} nm)")
    lines.append(f"* Tungsten hairpin: d_p = {dW:.1f} nm at α = {aW * 1e3:.1f} mrad\n")


def fig_uncertainty(n, lines):
    cases = [("Cu, 20 keV", [Layer(get_material("Cu"))], 20), ("Au, 5 keV", [Layer(get_material("Au"))], 5),
             ("C, 10 keV", [Layer(get_material("C"))], 10)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    lines.append("## Table 3. Uncertainty budget for η (absolute units)\n")
    lines.append("| Case | η | statistical | J ±10 % | ρ ±5 % | screening ±20 % | model form | total | dominant |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for ax, (lab, layers, kv) in zip(axes, cases):
        b = uncertainty.budget(layers, kv, n=n)["eta"]
        comps = b["components"]
        ax.barh(list(comps), list(comps.values()), color="C0")
        ax.set_title(f"{lab}: η = {b['value']:.3f} ± {b['total']:.3f}")
        ax.set_xlabel("σ(η), absolute")
        ax.tick_params(axis="y", labelsize=7)
        v = list(comps.values())
        lines.append(f"| {lab} | {b['value']:.3f} | " + " | ".join(f"{x:.4f}" for x in v)
                     + f" | {b['total']:.4f} | {b['dominant']} |")
    fig.suptitle("Fig. 6  Uncertainty budget (Eq. 14)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_uncertainty.png"))
    plt.close(fig)
    lines.append("\nNote: the elastic cross-section (screened Rutherford vs. Mott) is not varied; its effect "
                 "is bounded empirically by Table 1 (systematic over-prediction for Z > 30).\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n = 800 if a.quick else 4000
    lines = ["# Validation results (auto-generated by validation/run_validation.py)\n",
             f"Electrons per simulation: {n}\n"]
    fig_interaction_volume()
    fig_eta_vs_Z(n, lines)
    fig_range(n, lines)
    fig_thin_film(n, lines)
    fig_probe(lines)
    fig_uncertainty(n, lines)
    with open(os.path.join(ROOT, "docs", "validation_results.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
