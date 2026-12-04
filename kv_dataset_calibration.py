"""Beam-energy dependence of phase contrast, measured on 774 annotated SEM images of a high-Cr cast steel
(AsCast, Q980_0h_WC, Q980_9h_AC; Nital/Vilella; 4 SEMs; SE, BSE and InLens at 5, 10 and 20 kV, two dwell times),
and calibration of the planner's BSE-detector energy response.

Measurement (per image, `measure` - needs the images and masks; the results are stored in
validation/data/kv_dataset_phase_stats.json so the rest runs without them):
  each pixel class of the colour mask -> mean grey level, std, and the pixel noise from horizontally adjacent pixels
  of the same class (sigma = std(diff)/sqrt 2). Phase-pair CNR = |mu_a - mu_b| / sigma: independent of the operator's
  brightness/contrast setting.
Analysis:
  * for every field of view (instrument, sample, etching, view, magnification) imaged with the same detector and dwell
    at all three kV: which kV gives the highest CNR, and CNR(10 kV)/CNR(5 kV), CNR(20 kV)/CNR(5 kV);
  * BSE: fit the diode response (dead layer E_th, amplifier noise K) per instrument; split-half check (fit on Nital
    fields, predict Vilella fields and vice versa);
  * SE / InLens: compare with the planner's existing SE model (no new parameters).

python validation/kv_dataset_calibration.py [--measure IMAGE_MAPPING.csv MASK_DIR]
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from semtwin import materials as M                                          # noqa: E402
from semtwin.detection import (BSE_MEAN_ENERGY_FRACTION, BSE_RESPONSE_PROFILES, BSE_CH, ETD, T2,  # noqa: E402
                               bse_energy_response)
from semtwin.planner import evaluate, recommend                              # noqa: E402

DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "..", "docs", "figures", "fig12_kv_dataset.png")
PALETTE = {(0, 0, 255): "Austenite_AsCast", (0, 255, 255): "FreshMartensite_AsCast",
           (255, 0, 255): "EutecticCarbides_all", (135, 100, 65): "TemperedMartensite_Q980_inclSecCarb",
           (0, 255, 0): "SecondaryCarbides_Q980", (255, 255, 0): "TemperedMartensite_Q980_pure",
           (247, 148, 29): "RetainedAustenite_Q980_0h"}
INSTRUMENT_PROFILE = {"Helios G4 PFIB CXe": "Thermo Fisher Helios G4 PFIB (CBS)",
                      "Helios NanoLab": "Thermo Fisher Helios NanoLab (BSE)",
                      "VEGA3 XMH": "TESCAN VEGA3 (BSE)", "Zeiss Gemini": "Zeiss Gemini (BSD)"}
MATRIX, CARBIDE = "Fe-15Cr steel matrix", "M7C3 carbide (Cr4Fe3C3)"


def measure(mapping_csv, mask_dir, out=os.path.join(DATA, "kv_dataset_phase_stats.json")):
    """Per-image phase statistics from SEM image + colour mask (run once; ~3 min for 774 images on 2 cores)."""
    from multiprocessing import Pool
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    imgs = {int(i): p for i, p in pd.read_csv(mapping_csv).values}
    code_of = {r * 65536 + g * 256 + b: n for (r, g, b), n in PALETTE.items()}

    def one(i):
        m = np.asarray(Image.open(os.path.join(mask_dir, f"{i}_Mask.png")).convert("RGB"), dtype=np.int32)
        code = m[..., 0] * 65536 + m[..., 1] * 256 + m[..., 2]
        s = np.asarray(Image.open(imgs[i]).convert("L"), dtype=np.float64)
        if code.shape != s.shape:
            return dict(id=i, size_mismatch=True)
        st = {}
        for c, name in code_of.items():
            sel = code == c
            if sel.sum() < 500:
                continue
            pair = sel[:, 1:] & sel[:, :-1]
            d = (s[:, 1:] - s[:, :-1])[pair]
            v = s[sel]
            st[name] = dict(frac=float(sel.mean()), mean=float(v.mean()), std=float(v.std()),
                            noise=float(d.std() / np.sqrt(2)) if d.size > 100 else None)
        return dict(id=i, phases=st, offpal_frac=float(1 - np.isin(code, list(code_of)).mean()),
                    sat_lo=float((s <= 1).mean()), sat_hi=float((s >= 254).mean()))

    ids = sorted(i for i in imgs if os.path.exists(os.path.join(mask_dir, f"{i}_Mask.png")))
    with Pool(os.cpu_count()) as p:
        res = p.map(one, ids, chunksize=4)
    json.dump(res, open(out, "w"))
    return res


def pair_table():
    R = json.load(open(os.path.join(DATA, "kv_dataset_phase_stats.json")))
    meta = pd.read_csv(os.path.join(DATA, "kv_dataset_metadata.csv")).set_index("File Name")
    rows = []
    for r in R:
        ph, m = r["phases"], meta.loc[r["id"]]
        for a, b in itertools.combinations(sorted(ph), 2):
            nz = [ph[x]["noise"] for x in (a, b) if ph[x]["noise"]]
            if not nz:
                continue
            noise = float(np.mean(nz))
            cls = ("secondary carbide / matrix" if "SecondaryCarbides" in a + b else
                   "eutectic carbide / matrix" if "EutecticCarbides" in a + b else "matrix / matrix")
            rows.append(dict(id=r["id"], pair=f"{a}|{b}", cls=cls,
                             cnr=abs(ph[a]["mean"] - ph[b]["mean"]) / max(noise, 1e-3),
                             SEM=m.SEM, det=m.Detector, kV=m.Voltage / 1000, mag=m.Magnification, sample=m.Sample,
                             etch=m.Etching, kind=m.Kind, dwell=m["Dwell Time cat"], I=m["Beam Current"]))
    return pd.DataFrame(rows)


def kv_ratios(df):
    key = ["SEM", "sample", "etch", "kind", "mag", "det", "dwell", "pair", "cls"]
    out = []
    for k, x in df.groupby(key):
        if x.kV.nunique() < 3:
            continue
        c = x.groupby("kV").cnr.median()
        out.append(dict(zip(key, k), best_kV=float(c.idxmax()), r10=c[10] / c[5], r20=c[20] / c[5]))
    return pd.DataFrame(out)


def _materials():
    M.register_material(MATRIX, {"Fe": 0.84, "Cr": 0.15, "C": 0.01}, 7.7)
    M.register_material(CARBIDE, M.atomic_to_mass({"Cr": 4, "Fe": 3, "C": 3}), 6.9)


def model_ratio(det, profile=None, I=1.6e-9, dwell=0.5e-6):
    """Planner CNR at 10 and 20 kV relative to 5 kV for the matrix / M7C3 pair (2 um features)."""
    _materials()
    c = {kv: evaluate([MATRIX, CARBIDE], 2000, "composition", kv, detector=det, Ip_A=I, dwell_s=dwell,
                      bse_profile=profile).cnr for kv in (5, 10, 20)}
    return c[10] / c[5], c[20] / c[5]


def fit_bse(ratios, base):
    """Least squares (log) for E_th, K from median CNR ratios r10, r20 (base = contrast-only model ratio)."""
    f = BSE_MEAN_ENERGY_FRACTION

    def h(E, a, k):
        e = f * E - a
        return e * e / (e * e + k) if e > 0 else 0.0

    m10, m20 = np.log(ratios.r10).median(), np.log(ratios.r20).median()
    best = None
    for a in np.linspace(0, 3.4, 69):
        for k in np.logspace(-2, 3, 101):
            if h(5, a, k) <= 0:
                continue
            p10 = base[0] * np.sqrt(h(10, a, k) / h(5, a, k))
            p20 = base[1] * np.sqrt(h(20, a, k) / h(5, a, k))
            err = (np.log(p10) - m10) ** 2 + (np.log(p20) - m20) ** 2
            if best is None or err < best[0]:
                best = (err, a, k, p10, p20)
    return dict(E_th_keV=best[1], K_keV2=best[2], model=(best[3], best[4]), meas=(np.exp(m10), np.exp(m20)))


def main():
    df = pair_table()
    Rt = kv_ratios(df)
    out = {"n_images": int(df.id.nunique()), "n_matched_groups": int(len(Rt))}
    # 1. empirical best kV
    best = Rt.groupby(["det", "cls"]).best_kV.value_counts(normalize=True).unstack().fillna(0).round(2)
    out["best_kV_share"] = {f"{d} | {c}": row.to_dict() for (d, c), row in best.iterrows()}
    print("Share of matched fields where each kV gives the highest phase CNR:\n", best)
    # 2. BSE response: contrast-only base ratio from the planner with an ideal detector
    base = model_ratio(BSE_CH, "Ideal (no dead layer, no amplifier noise)")
    low = Rt[(Rt.det == "BSE") & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
    fits = {sem: fit_bse(x, base) for sem, x in low.groupby("SEM")}
    fits["ALL"] = fit_bse(low, base)
    for sem, f in fits.items():
        name = INSTRUMENT_PROFILE.get(sem, "Average of the four instruments")
        p = BSE_RESPONSE_PROFILES[name]
        f["stored"] = dict(E_th_keV=p["E_th_keV"], K_keV2=p["K_keV2"])
        print(f"{sem:20s} meas r10={f['meas'][0]:.2f} r20={f['meas'][1]:.2f}  fit E_th={f['E_th_keV']:.2f} keV "
              f"K={f['K_keV2']:.3g}  stored {p}")
    out["bse_fits"] = {k: {kk: (list(map(float, vv)) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                       for k, v in fits.items()}
    # 3. split-half: fit on one etchant, predict the other (independent fields)
    split = {}
    for tr, te in (("Nital", "Vilella"), ("Vilella", "Nital")):
        f = fit_bse(low[low.etch == tr], base)
        t = low[low.etch == te]
        split[f"fit {tr} -> predict {te}"] = dict(pred=list(map(float, f["model"])),
                                                   meas=[float(t.r10.median()), float(t.r20.median())])
    out["bse_split_half"] = split
    print("split-half:", split)
    # secondary carbides (not used in the fit)
    sec = Rt[(Rt.det == "BSE") & (Rt.cls == "secondary carbide / matrix") & (Rt.dwell == "low")]
    pr = model_ratio(BSE_CH, "Average of the four instruments")
    out["bse_secondary_carbides"] = dict(meas=[float(sec.r10.median()), float(sec.r20.median())], pred=list(pr))
    # 4. SE and InLens vs the existing model
    se = {}
    for det_name, det in (("SE", ETD), ("InLens", T2)):
        x = Rt[(Rt.det == det_name) & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
        se[det_name] = dict(meas=[float(x.r10.median()), float(x.r20.median())], model=list(model_ratio(det)))
    out["se_inlens_vs_model"] = se
    print("SE/InLens:", se)
    # 5. what the planner now recommends for this steel (2 um carbides, BSE + SE available)
    _materials()
    rec = {}
    for prof in ("Ideal (no dead layer, no amplifier noise)", "Thermo Fisher Helios G4 PFIB (CBS)",
                 "Average of the four instruments"):
        for selrule in ("operator", "topsis"):
            b, _ = recommend([MATRIX, CARBIDE], 500, "composition", detectors=[BSE_CH, ETD], selection=selrule,
                             bse_profile=prof)
            rec[f"{prof} | {selrule}"] = dict(kV=b.E0_keV, detector=b.detector.split(" (")[0].split(" –")[0],
                                              I_nA=b.Ip_A * 1e9, dwell_us=b.dwell_s * 1e6, cnr=b.cnr)
    out["recommendation_500nm"] = rec
    for k, v in rec.items():
        print(k, v)
    json.dump(out, open(os.path.join(DATA, "kv_dataset_calibration.json"), "w"), indent=1, default=float)
    figure(Rt, fits, base)


def figure(Rt, fits, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    kv = np.array([5, 10, 20])
    Es = np.linspace(4.5, 30, 120)
    # (a) BSE per instrument
    ax = axs[0]
    cols = dict(zip(INSTRUMENT_PROFILE, ["C0", "C1", "C2", "C3"]))
    low = Rt[(Rt.det == "BSE") & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
    for sem, x in low.groupby("SEM"):
        med = [1, x.r10.median(), x.r20.median()]
        q = [[1, np.percentile(x.r10, 25), np.percentile(x.r20, 25)], [1, np.percentile(x.r10, 75),
                                                                       np.percentile(x.r20, 75)]]
        ax.errorbar(kv, med, yerr=[np.clip(np.subtract(med, q[0]), 0, None), np.clip(np.subtract(q[1], med), 0, None)],
                    fmt="o", color=cols[sem],
                    capsize=3, label=sem)
        prof = INSTRUMENT_PROFILE[sem]
        h5 = bse_energy_response(5, profile=prof)
        b = np.interp(Es, kv, [1, base[0], base[1]])
        ax.plot(Es, b * np.sqrt([bse_energy_response(E, profile=prof) / h5 for E in Es]), "-", color=cols[sem])
    ax.plot(kv, [1, base[0], base[1]], "k--", label="old model (ideal diode)")
    ax.set_yscale("log")
    ax.set_xlabel("E0 (kV)")
    ax.set_ylabel("CNR(E0) / CNR(5 kV)")
    ax.set_title("(a) BSE, carbide/matrix: data (IQR) and fit", fontsize=10)
    ax.legend(fontsize=7)
    # (b) SE and InLens vs unchanged model
    ax = axs[1]
    for det_name, det, c in (("SE", ETD, "C4"), ("InLens", T2, "C5")):
        x = Rt[(Rt.det == det_name) & (Rt.cls == "eutectic carbide / matrix") & (Rt.dwell == "low")]
        med = [1, x.r10.median(), x.r20.median()]
        q1 = [1, np.percentile(x.r10, 25), np.percentile(x.r20, 25)]
        q3 = [1, np.percentile(x.r10, 75), np.percentile(x.r20, 75)]
        ax.errorbar(kv, med, yerr=[np.clip(np.subtract(med, q1), 0, None), np.clip(np.subtract(q3, med), 0, None)],
                    fmt="o", color=c, capsize=3,
                    label=f"{det_name} data")
        r = model_ratio(det)
        ax.plot(kv, [1, *r], "--", color=c, label=f"{det_name} model (no refit)")
    ax.set_xlabel("E0 (kV)")
    ax.set_ylabel("CNR(E0) / CNR(5 kV)")
    ax.set_title("(b) SE detectors: model already right", fontsize=10)
    ax.legend(fontsize=7)
    # (c) best kV share
    ax = axs[2]
    tab = Rt[Rt.cls == "eutectic carbide / matrix"].groupby("det").best_kV.value_counts(normalize=True).unstack()
    tab = tab.reindex(["BSE", "SE", "InLens"]).fillna(0)
    bottom = np.zeros(len(tab))
    for kvv, c in zip(tab.columns, ["#9ecae1", "#4292c6", "#08519c"]):
        ax.bar(tab.index, tab[kvv], bottom=bottom, color=c, label=f"{kvv:g} kV")
        bottom += tab[kvv].values
    ax.set_ylabel("share of matched fields")
    ax.set_title("(c) kV with the highest carbide/matrix CNR", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130)
    print("wrote", FIG)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        measure(sys.argv[2], sys.argv[3])
    main()
