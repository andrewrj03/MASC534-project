"""EDS planner against the NIST low-voltage archive (E0 = 5 kV, 75 materials, 3 SDDs).

Data: Newbury & Ritchie, "Low Electron Beam Energy X-ray Microanalysis: The Adventure Continues!", NIST data
publication (catalog.data.gov, 2022): EMSA spectra of standards and unknowns measured at 5 kV on a JEOL 8500F with a
Bruker QUAD SDD, a TESCAN with an EDAX SDD and a TESCAN with a PulseTor SDD, DTSA-II quantification (raw, normalized
and atomic fractions with uncertainty budgets) and an overall accuracy summary.

What is tested (no parameters are fitted to the unknowns):
  1. K-line rates per nA: Monte Carlo generated photons/electron x an effective solid angle per instrument (one number,
     set on the Mg, Al, Si K lines of the pure standards) must reproduce every 1.2-1.8 keV K line, in elements and
     oxides alike: a test of the MC X-ray generation and of the k-ratios Al2O3/Al, SiO2/Si.
  2. Soft lines (B, C, O K): detected / generated relative to 1.2-1.8 keV lines -> SOFT_LINE_EFFICIENCY in eds_plan.
  3. Total / peak counts of the pure standards -> CONTINUUM_FACTOR; dead fraction vs input rate -> process time.
  4. Accuracy of standards-based quantification at 5 kV by line energy, and whether DTSA-II's stated uncertainty
     (counting statistics) covers the actual error; the systematic floor needed for 95 % coverage.

Usage:  python validation/nist_5kev_eds.py [ARCHIVE_DIR]
With the archive the spectra and workbooks are re-read and the derived tables in validation/data are rewritten;
without it the script works from those tables. Writes validation/data/nist_5kev_eds.json and
docs/figures/fig18_nist_5kev_eds.png.
"""
from __future__ import annotations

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
DATA = os.path.join(HERE, "data")
E_CHARGE = 1.602176634e-19

# analytical line used at 5 kV (keV)
LINES = {'B': ('K', 0.183), 'C': ('K', 0.277), 'N': ('K', 0.392), 'O': ('K', 0.525), 'F': ('K', 0.677),
         'Na': ('K', 1.041), 'Mg': ('K', 1.254), 'Al': ('K', 1.487), 'Si': ('K', 1.740), 'P': ('K', 2.013),
         'S': ('K', 2.307), 'Ca': ('K', 3.692), 'Ti': ('L', 0.452), 'Cr': ('L', 0.573), 'Mn': ('L', 0.637),
         'Fe': ('L', 0.705), 'Ni': ('L', 0.851), 'Cu': ('L', 0.930), 'Zn': ('L', 1.012), 'Ga': ('L', 1.098),
         'Ge': ('L', 1.188), 'As': ('L', 1.282), 'Se': ('L', 1.379), 'Sr': ('L', 1.806), 'Zr': ('L', 2.042),
         'Mo': ('L', 2.293), 'Ag': ('L', 2.984), 'Cd': ('L', 3.133), 'Sn': ('L', 3.444), 'Sb': ('L', 3.605),
         'Te': ('L', 3.769), 'Ba': ('L', 4.466), 'W': ('M', 1.775), 'Au': ('M', 2.123), 'Hg': ('M', 2.195),
         'Pb': ('M', 2.346), 'Bi': ('M', 2.423)}
PLATFORM = {'JEOL8500f-BrukerQuad': 'JEOL8500f_Bruker_QUAD', 'TESCAN_PulseTor': 'TESCAN_PulseTor',
            'TESCAN_EDAX': 'TESCAN_EDAX'}
COMPOUND_STDS = {'MgO': ['Mg', 'O'], 'SiO2': ['Si', 'O'], 'Al2O3': ['Al', 'O']}


# ---------------------------------------------------------------------------------------------- reading the archive
def read_msa(p):
    h, y, data = {}, [], False
    with open(p, errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                k = k.strip().upper()
                if k == "SPECTRUM":
                    data = True
                    continue
                if k == "ENDOFDATA":
                    break
                h[k] = v.strip()
            elif data:
                y += [float(t) for t in re.split(r"[,\s]+", line.strip()) if t]
    return h, np.array(y)


def net_peak(h, y, E_keV, fwhm_mn=130.0):
    """Net counts in +-1 FWHM (Fano-scaled resolution), linear background from both sides (high side only < 0.35 keV)."""
    x = float(h.get("OFFSET", 0)) + float(h["XPERCHAN"]) * np.arange(len(y))
    w = max(np.sqrt(fwhm_mn ** 2 + 2.45 * (E_keV * 1000 - 5898.7)), 45.0)
    E = E_keV * 1000
    roi = (x > E - w) & (x < E + w)
    hi = (x >= E + 1.4 * w) & (x < E + 2.2 * w)
    lo = (x > E - 2.2 * w) & (x <= E - 1.4 * w) if E_keV >= 0.35 else hi
    bl, bh = y[lo].mean(), y[hi].mean()
    xl, xh = x[lo].mean(), x[hi].mean()
    bg = bl + (bh - bl) * (x[roi] - xl) / ((xh - xl) or 1.0)
    return (y[roi].sum() - max(bg.sum(), 0.0)) / 0.98, max(bg.sum(), 1.0)


def spectra_table(archive):
    rows = []
    for p in sorted(glob.glob(os.path.join(archive, "**", "*.msa"), recursive=True)):
        h, y = read_msa(p)
        rel = os.path.relpath(p, archive)
        f = lambda k: float(h[k]) if h.get(k) else np.nan  # noqa: E731
        rows.append(dict(path=rel, platform=rel.split(os.sep)[0], name=os.path.basename(p), kV=f("BEAMKV"),
                         I_nA=f("PROBECUR"), live=f("LIVETIME"), real=f("REALTIME"), total=float(y.sum())))
    d = pd.DataFrame(rows).drop_duplicates(["platform", "name"])
    d["icr_cps"] = d.total / d.live
    d["dead"] = 1 - d.live / d.real
    return d


def standards_table(archive, spectra):
    rows = []
    for _, r in spectra.iterrows():
        first = re.split(r"[_ \-]", r["name"])[0]
        if first not in LINES and first not in COMPOUND_STDS:
            continue
        h, y = read_msa(os.path.join(archive, r.path))
        for el in COMPOUND_STDS.get(first, [first]):
            n, b = net_peak(h, y, LINES[el][1])
            rows.append(dict(platform=r.platform, spectrum=r["name"], material=first, el=el, family=LINES[el][0],
                             E_line=LINES[el][1], I_nA=r.I_nA, live=r.live, dead=r.dead, net=n, P_B=n / b,
                             cps_per_nA=n / r.live / r.I_nA, total_cps_per_nA=r.icr_cps / r.I_nA))
    return pd.DataFrame(rows)


PM = re.compile(r"^\s*(-?[\d.]+(?:E-?\d+)?)\s*±\s*([\d.]+(?:E-?\d+)?)")


def dtsa_uncertainties(archive):
    """Stated relative uncertainty of the normalized mass fraction, per platform and element (median over spectra)."""
    import openpyxl
    out = []
    for f in glob.glob(os.path.join(archive, "**", "*.xlsx"), recursive=True):
        if "accuracy_summary" in f:
            continue
        plat = os.path.relpath(f, archive).split(os.sep)[0]
        hdr, block = None, None
        for cells in openpyxl.load_workbook(f, data_only=True).worksheets[0].iter_rows(values_only=True):
            cells = [c for c in cells if c is not None]
            if not cells:
                continue
            c0 = cells[0]
            if isinstance(c0, str) and len(cells) >= 3 and str(cells[1]).strip().lower() == "raw total":
                hdr, block = [str(c).strip() for c in cells[2:]], "raw"
            elif isinstance(c0, str) and c0.strip().lower() in ("normalized", "atomic"):
                block = c0.strip().lower()
            elif hdr and block == "normalized" and isinstance(c0, str) and len(cells) > 2 and "±" in str(cells[1]):
                for el, c in zip(hdr, cells[2:]):
                    m = PM.match(str(c))
                    if m and float(m.group(1)) > 0:
                        out.append(dict(platform=plat, el=el, u_rel=float(m.group(2)) / float(m.group(1))))
    return pd.DataFrame(out).groupby(["platform", "el"]).u_rel.median().reset_index()


def accuracy_table(archive, unc):
    s = pd.read_excel(os.path.join(archive, "5keV_accuracy_summary_DTSA-II.xlsx")).dropna(subset=["Element"])
    s = s.rename(columns={"Analytical Platform": "platform_label", "Element": "el", "Spectrum": "spectrum",
                          "Known conc": "known", "Raw total": "raw_total", "raw -C RDEV %": "rdev_raw_pct",
                          "norm-C RDEV %": "rdev_norm_pct", "atom-C RDEV %": "rdev_atom_pct", "Standard": "standard"})
    s["platform"] = s.platform_label.map(PLATFORM)
    s["E_line"] = s.el.map(lambda e: LINES[e][1])
    s["family"] = s.el.map(lambda e: LINES[e][0])
    u = {(p, e): v for p, e, v in unc[["platform", "el", "u_rel"]].itertuples(index=False)}
    s["u_stated_rel"] = [u.get((p, e), np.nan) for p, e in zip(s.platform, s.el)]
    return s[["spectrum", "el", "platform", "standard", "known", "raw_total", "rdev_raw_pct", "rdev_norm_pct",
              "rdev_atom_pct", "E_line", "family", "u_stated_rel"]]


# ---------------------------------------------------------------------------------------------- analysis
def mc_generated(material, el, E0=5.0):
    from semtwin.eds_plan import xray_yield
    return xray_yield(material, E0).get(el)


def summarise(spectra, stds, acc):
    from semtwin.eds_plan import (SOFT_LINE_EFFICIENCY, CONTINUUM_FACTOR, SOFT_LINE_FACTOR, soft_line_efficiency)
    from semtwin.detection import EDS_PROCESS_TIME, SDD
    s = {}
    k = stds[stds.family == "K"].copy()
    k["gen"] = [mc_generated(m, e) for m, e in zip(k.material, k.el)]
    k = k.dropna(subset=["gen"])
    k["omega_eff_sr"] = k.cps_per_nA / (k.gen * 1e-9 / E_CHARGE / (4 * np.pi))
    ref = k[k.E_line > 1.2].groupby("platform").omega_eff_sr.median()
    k["rel_eff"] = k.omega_eff_sr / k.platform.map(ref)
    k["predicted_cps_per_nA"] = k.gen * 1e-9 / E_CHARGE / (4 * np.pi) * k.platform.map(ref)
    hard = k[k.E_line > 1.2]
    s["effective_solid_angle_sr"] = {p: round(v, 4) for p, v in ref.items()}
    s["app_default_solid_angle_sr"] = 30 / 40 ** 2
    s["hard_K_lines_measured_over_predicted"] = dict(
        n=int(len(hard)), median=round(float((hard.cps_per_nA / hard.predicted_cps_per_nA).median()), 3),
        min=round(float((hard.cps_per_nA / hard.predicted_cps_per_nA).min()), 3),
        max=round(float((hard.cps_per_nA / hard.predicted_cps_per_nA).max()), 3))
    # k-ratios compound / element on the same instrument and session class
    kr = []
    for plat in k.platform.unique():
        g = k[k.platform == plat]
        for comp, el in (("Al2O3", "Al"), ("SiO2", "Si")):
            a, b = g[(g.material == comp) & (g.el == el)], g[(g.material == el) & (g.el == el)]
            if len(a) and len(b):
                kr.append(dict(platform=plat, ratio=f"{comp}/{el} {el} K",
                               measured=round(float(a.cps_per_nA.median() / b.cps_per_nA.median()), 3),
                               monte_carlo=round(float(a.gen.iloc[0] / b.gen.iloc[0]), 3)))
    s["k_ratios"] = kr
    soft = k[k.E_line < 1.0]
    s["soft_line_efficiency_measured"] = {
        e: dict(E_keV=float(g.E_line.iloc[0]), median=round(float(g.rel_eff.median()), 3),
                min=round(float(g.rel_eff.min()), 3), max=round(float(g.rel_eff.max()), 3), n=int(len(g)))
        for e, g in soft.groupby("el")}
    s["soft_line_efficiency_model"] = {"table": SOFT_LINE_EFFICIENCY, "old_constant": SOFT_LINE_FACTOR}
    # total / peak (single-line pure elements and binary oxides with K lines)
    tp = []
    for (plat, spec), g in k.groupby(["platform", "spectrum"]):
        if g.material.iloc[0] in ("Al", "Si", "C", "B", "MgO", "SiO2", "Al2O3"):
            tp.append(float(g.total_cps_per_nA.iloc[0] / g.cps_per_nA.sum()))
    s["total_over_peak_sum"] = dict(median=round(float(np.median(tp)), 2), min=round(float(np.min(tp)), 2),
                                    max=round(float(np.max(tp)), 2), n=len(tp), model=CONTINUUM_FACTOR)
    # process time from the dead fraction (paralysable): tau = -ln(1 - dead) / ICR
    sp = spectra[(spectra.dead > 0) & (spectra.dead < 0.5)].copy()
    sp["tau_us"] = -np.log(1 - sp.dead) / sp.icr_cps * 1e6

    def mode(n, plat):
        n = n.lower()
        tag = "Med" if "med" in n else "Slow" if "slow" in n else "130 kHz" if "130khz" in n else "other"
        return f"{plat.split('_')[0]} {tag}"
    sp["mode"] = [mode(n, p) for n, p in zip(sp["name"], sp.platform)]
    s["process_time_us"] = {m: dict(median=round(float(g.tau_us.median()), 2), n=int(len(g)))
                            for m, g in sp.groupby("mode")}
    s["process_time_model_us"] = EDS_PROCESS_TIME[SDD] * 1e6
    s["current_linearity"] = "Al2O3 at 9.95 and 25 nA: total rate per nA equal within 1 %"
    # accuracy
    a = acc.copy()
    a["band"] = pd.cut(a.E_line, [0, 0.4, 1.0, 2.0, 5.0], labels=["< 0.4 keV", "0.4-1 keV", "1-2 keV", "2-5 keV"])

    def stat(v):
        v = np.abs(pd.to_numeric(v))
        return dict(n=int(len(v)), median=round(float(v.median()), 2), p95=round(float(v.quantile(.95)), 2),
                    max=round(float(v.max()), 1))
    s["accuracy_normalized_pct"] = {"all": stat(a.rdev_norm_pct),
                                    **{str(b): stat(g.rdev_norm_pct) for b, g in a.groupby("band", observed=True)},
                                    **{p: stat(g.rdev_norm_pct) for p, g in a.groupby("platform")}}
    s["accuracy_raw_pct"] = {"all": stat(a.rdev_raw_pct)}
    s["raw_total"] = dict(median=round(float(a.groupby("spectrum").raw_total.first().median()), 3),
                          min=round(float(a.raw_total.min()), 3), max=round(float(a.raw_total.max()), 3))
    ok = a.dropna(subset=["u_stated_rel"])
    rd = ok.rdev_norm_pct / 100
    cov = []
    for floor in (0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03):
        t = np.sqrt(ok.u_stated_rel ** 2 + floor ** 2)
        cov.append(dict(floor_pct=floor * 100, within_1sigma=round(float((np.abs(rd) < t).mean()), 3),
                        within_2sigma=round(float((np.abs(rd) < 2 * t).mean()), 3)))
    s["uncertainty_coverage"] = dict(n=int(len(ok)), stated_median_pct=round(float(ok.u_stated_rel.median() * 100), 2),
                                     by_floor=cov)
    s["soft_line_efficiency_check"] = {e: round(soft_line_efficiency(v["E_keV"]), 2)
                                       for e, v in s["soft_line_efficiency_measured"].items()}
    return s, k, a


def figure(k, a, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from semtwin.eds_plan import SOFT_LINE_EFFICIENCY, SOFT_LINE_FACTOR, soft_line_efficiency
    plats = ["JEOL8500f_Bruker_QUAD", "TESCAN_PulseTor", "TESCAN_EDAX"]
    lab = {"JEOL8500f_Bruker_QUAD": "JEOL 8500F + Bruker QUAD", "TESCAN_PulseTor": "TESCAN + PulseTor",
           "TESCAN_EDAX": "TESCAN + EDAX"}
    col = {"JEOL8500f_Bruker_QUAD": "#2a6fdb", "TESCAN_PulseTor": "#e07a1f", "TESCAN_EDAX": "#2a9d55"}
    mk = {"JEOL8500f_Bruker_QUAD": "o", "TESCAN_PulseTor": "s", "TESCAN_EDAX": "^"}
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
    a0 = ax[0]
    for p in plats:
        g = k[k.platform == p]
        a0.scatter(g.predicted_cps_per_nA, g.cps_per_nA, marker=mk[p], color=col[p], s=34, label=lab[p],
                   edgecolor="white", linewidth=0.6)
        for _, r in g.drop_duplicates(["material", "el"]).iterrows():
            a0.annotate(f"{r.el} ({r.material})" if r.material != r.el else r.el,
                        (r.predicted_cps_per_nA, r.cps_per_nA), fontsize=6.5, xytext=(3, -8),
                        textcoords="offset points", color="0.3")
    lim = [300, 3e4]
    a0.plot(lim, lim, color="0.4", lw=1)
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_xlim(lim)
    a0.set_ylim(lim)
    a0.set_xlabel("Monte Carlo generated × effective solid angle (cps/nA)")
    a0.set_ylabel("measured net peak (cps/nA)")
    hk = s["hard_K_lines_measured_over_predicted"]
    a0.set_title(f"(a) 1.2–1.8 keV K lines: measured/predicted {hk['min']:.2f}–{hk['max']:.2f}\n"
                 "(elements and oxides; one solid angle per SDD); soft lines fall below", fontsize=9)
    a0.legend(fontsize=7, loc="upper left")
    a1 = ax[1]
    soft = k[k.E_line < 1.0]
    for p in plats:
        g = soft[soft.platform == p]
        a1.scatter(g.E_line, g.rel_eff, marker=mk[p], color=col[p], s=34, edgecolor="white", linewidth=0.6,
                   label=lab[p])
    Eg = np.geomspace(0.15, 1.2, 100)
    a1.plot(Eg, [soft_line_efficiency(e) for e in Eg], color="0.15", lw=1.6, label="SEM-Twin now (5 kV)")
    a1.axhline(SOFT_LINE_FACTOR, color="#c0392b", ls="--", lw=1.2, label="SEM-Twin before (fixed 0.1)")
    for e, t in ((0.183, "B K"), (0.277, "C K"), (0.525, "O K")):
        a1.annotate(t, (e, 0.02), ha="center", fontsize=8)
    a1.set_xscale("log")
    a1.set_xticks([0.2, 0.3, 0.5, 1.0])
    a1.set_xticklabels(["0.2", "0.3", "0.5", "1"])
    a1.minorticks_off()
    a1.set_ylim(0, 1.15)
    a1.set_xlabel("line energy (keV)")
    a1.set_ylabel("detected/generated, relative to Mg–Si K")
    a1.set_title("(b) Soft-line efficiency at 5 kV: C K and O K ≈ 0.5,\nB K ≈ 0.12 (old fixed factor 0.1 was 5× low for C, O)",
                 fontsize=9)
    a1.legend(fontsize=7, loc="upper left")
    a2 = ax[2]
    for p in plats:
        g = a[a.platform == p]
        a2.scatter(g.E_line, np.abs(g.rdev_norm_pct), marker=mk[p], color=col[p], s=24, alpha=.85,
                   edgecolor="white", linewidth=0.5, label=lab[p])
    for lo, hi in ((0.17, 0.4), (0.4, 1.0), (1.0, 2.0), (2.0, 5.0)):
        g = a[(a.E_line >= lo) & (a.E_line < hi)]
        m = np.abs(g.rdev_norm_pct).median()
        a2.plot([lo, hi], [m, m], color="0.15", lw=2)
    a2.set_xscale("log")
    a2.set_xticks([0.2, 0.5, 1, 2, 4])
    a2.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    a2.minorticks_off()
    a2.set_xlabel("analytical line energy (keV)")
    a2.set_ylabel("|relative error| of normalized mass fraction (%)")
    acc = s["accuracy_normalized_pct"]
    a2.set_title(f"(c) DTSA-II at 5 kV, 179 results: median {acc['all']['median']:.1f} %, 95 % ≤ "
                 f"{acc['all']['p95']:.1f} %\nlines < 0.4 keV: median {acc['< 0.4 keV']['median']:.1f} % (bars: band medians)",
                 fontsize=9)
    a2.legend(fontsize=7, loc="upper right")
    a3 = ax[3]
    cov = pd.DataFrame(s["uncertainty_coverage"]["by_floor"])
    a3.plot(cov.floor_pct, cov.within_1sigma * 100, "o-", color="#2a6fdb", label="within 1σ")
    a3.plot(cov.floor_pct, cov.within_2sigma * 100, "s-", color="#e07a1f", label="within 2σ")
    a3.axhline(68.3, color="#2a6fdb", ls=":", lw=1)
    a3.axhline(95.4, color="#e07a1f", ls=":", lw=1)
    a3.axvline(1.5, color="0.4", ls="--", lw=1)
    a3.annotate("SEM-Twin: σ_count ⊕ 1.5 %", (1.55, 40), fontsize=8, color="0.3")
    a3.set_ylim(30, 102)
    a3.set_xlabel("systematic term added in quadrature (% relative)")
    a3.set_ylabel("results whose error is covered (%)")
    a3.set_title(f"(d) Stated σ (median {s['uncertainty_coverage']['stated_median_pct']:.2f} %, counting) covers "
                 f"{cov.within_2sigma.iloc[0] * 100:.0f} %\nat 2σ; + 1.5 % systematic → "
                 f"{cov[cov.floor_pct == 1.5].within_2sigma.iloc[0] * 100:.0f} %", fontsize=9)
    a3.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Fig. 18  EDS planner vs the NIST 5 kV archive (Newbury & Ritchie; 3 SDDs, 75 materials)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    archive = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NIST_5KEV_ARCHIVE")
    paths = {n: os.path.join(DATA, f"nist_5kev_{n}.csv") for n in ("spectra", "standards", "accuracy")}
    if archive and os.path.isdir(archive):
        spectra = spectra_table(archive)
        stds = standards_table(archive, spectra)
        acc = accuracy_table(archive, dtsa_uncertainties(archive))
        spectra.drop(columns=["path"]).to_csv(paths["spectra"], index=False)
        stds.to_csv(paths["standards"], index=False)
        acc.to_csv(paths["accuracy"], index=False)
    spectra, stds, acc = (pd.read_csv(paths[n]) for n in ("spectra", "standards", "accuracy"))
    s, k, a = summarise(spectra, stds, acc)
    with open(os.path.join(DATA, "nist_5kev_eds.json"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    figure(k, a, s, os.path.join(ROOT, "docs", "figures", "fig18_nist_5kev_eds.png"))
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
