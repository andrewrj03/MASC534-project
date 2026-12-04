"""EDS planner against a real hyperspectral map: NIST platinum-group-mineral ore in epoxy (20 kV, 1 nA, 512^2).

Data: NIST, "SEM/EDS hyperspectral data set from platinum group mineral ore embedded in epoxy" (catalog.data.gov,
2021): a 512 x 512 x 2048-channel spectrum image (10 eV/ch, 20 kV, 1.0 nA, 4 SDDs, 1.3 h; stated live time per pixel
4 x 1.3 x 3600 / 512^2 = 71 ms summed over the detectors), two reference images and 14 standards (Al, C, CaF2, Cr, Fe,
FeS2, KBr, Mg, MgO, NaCl, Ni, Pt, Si, Ti) measured at 20 kV, ~1 nA on the TESCAN PulseTor SDD (the same detector,
by its hash, as one of the three SDDs of the NIST 5 kV archive, validation/nist_5kev_eds.py).

Steps (no parameter is fitted to the map except one overall intensity scale in step 3):
  1. Element maps (net ROI counts, side-band background) for 35 candidate lines; PCA + k-means (7 classes) on the
     variance-stabilised maps of C, O, Na, Mg, Al, Si, Cl, K, Ca, Ti, Cr, Fe; mean spectrum of each class interior.
  2. Unknown-sample identification: first-order quantification of each class against the standards
     (C = k x C_std, normalised; no ZAF) and cation ratios -> mineral.
  3. Planner physics: (a) standards at 20 kV vs Monte Carlo generation x one effective solid angle (Mg..Ni K);
     (b) soft-line efficiency at 20 kV (C K, O K) vs 5 kV on the same detector; (c) MC-predicted net counts per pixel
     in each mineral (composition from step 2) vs the map, one overall scale.
  4. Counting statistics and binning: neighbour-difference variance / mean in phase interiors (Poisson = 1) and
     relative precision vs bin size; texture floor.
  5. Rare phases: Poisson search for S, Ni, Pt (M and L) pixels; Pt detection limit per pixel.
  6. Edge sharpness of chromite in the Cr map vs pixel sampling.

Usage:  python validation/nist_pgm_map.py [PGM_DIR]
With PGM_DIR (holding map[15].raw/.rpl and Standards/) everything is recomputed and the derived files in
validation/data/nist_pgm_* are rewritten; without it the script works from those files.
Writes validation/data/nist_pgm_map.json and docs/figures/fig19_nist_pgm_map.png.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from nist_5kev_eds import read_msa, net_peak  # noqa: E402

DATA = os.path.join(HERE, "data")
N, CH, EV = 512, 2048, 0.010
T_PIX = 4 * 1.3 * 3600 / N ** 2 / 4      # s per pixel per detector (counts are the 4-detector sum): 17.9 ms
E_CHARGE = 1.602176634e-19
LINES = {'C': 0.277, 'O': 0.525, 'Na': 1.041, 'Mg': 1.254, 'Al': 1.487, 'Si': 1.740, 'P': 2.013, 'S': 2.307,
         'Cl': 2.622, 'K': 3.313, 'Ca': 3.691, 'Ti': 4.510, 'Cr': 5.414, 'Mn': 5.898, 'Fe': 6.403, 'Ni': 7.477,
         'Cu': 8.046, 'Zn': 8.638, 'As': 10.543, 'Pt_L': 9.442, 'Pt_M': 2.048, 'Pd': 2.838, 'Rh': 2.696, 'Ru': 2.558,
         'Ir_L': 9.175, 'Os_L': 8.911, 'Te': 3.769, 'Sb': 3.604, 'Bi': 2.423, 'Pb': 2.345, 'Ag': 2.984, 'Au_L': 9.713,
         'Co': 6.930, 'Sn': 3.444}
CLUSTER_ELS = ['C', 'O', 'Na', 'Mg', 'Al', 'Si', 'Cl', 'K', 'Ca', 'Ti', 'Cr', 'Fe']
# element: (line keV, standard, mass fraction of the element in the standard)
STD = {'O': (0.525, 'MgO', 0.3970), 'Na': (1.041, 'NaCl', 0.3934), 'Mg': (1.254, 'Mg', 1.0), 'Al': (1.487, 'Al', 1.0),
       'Si': (1.740, 'Si', 1.0), 'S': (2.307, 'FeS2', 0.5345), 'Cl': (2.622, 'NaCl', 0.6066),
       'K': (3.313, 'KBr', 0.3286), 'Ca': (3.691, 'CaF2', 0.5133), 'Ti': (4.510, 'Ti', 1.0), 'Cr': (5.414, 'Cr', 1.0),
       'Fe': (6.403, 'Fe', 1.0), 'Ni': (7.477, 'Ni', 1.0), 'C': (0.277, 'C', 1.0), 'Pt_M': (2.048, 'Pt', 1.0),
       'Pt_L': (9.442, 'Pt', 1.0)}
EXTRA = {'MgO': (('Mg', 1.254, 0.6030),), 'FeS2': (('Fe', 6.403, 0.4655),)}
AW = {'C': 12.011, 'O': 15.999, 'Na': 22.99, 'Mg': 24.305, 'Al': 26.982, 'Si': 28.086, 'Cl': 35.45, 'K': 39.098,
      'Ca': 40.078, 'Ti': 47.867, 'Cr': 51.996, 'Fe': 55.845}
MAP_HDR = {'XPERCHAN': '10', 'OFFSET': '0'}


def fwhm_keV(E):
    return np.sqrt(0.133 ** 2 + 2.45e-3 * (E - 5.899))


# ---------------------------------------------------------------------------------------------- from the raw data
def cube(d):
    return np.memmap(os.path.join(d, "map[15].raw"), dtype=">u2", mode="r", shape=(N, N, CH))


def roi_maps(d):
    rois = {}
    for k, e in LINES.items():
        w = max(fwhm_keV(e), 0.06) / 2 * 1.2
        rois[k] = (e - w, e + w, e - 2.2 * w, e - 1.4 * w, e + 1.4 * w, e + 2.2 * w)
    c = cube(d)
    out = {k: np.zeros((N, N, 3), np.float32) for k in rois}
    for i in range(0, N, 32):
        b = np.asarray(c[i:i + 32]).astype(np.float32)
        for k, r in rois.items():
            ch = [int(round(v / EV)) for v in r]
            out[k][i:i + 32, :, 0] = b[:, :, ch[0]:ch[1]].sum(2)
            out[k][i:i + 32, :, 1] = b[:, :, ch[2]:ch[3]].sum(2) + b[:, :, ch[4]:ch[5]].sum(2)
    maps = {}
    for k, r in rois.items():
        n = round((r[1] - r[0]) / EV)
        nb = round((r[3] - r[2]) / EV)
        gross, side = out[k][..., 0], out[k][..., 1]
        bg = side / (2 * nb) * n
        maps[k], maps[k + '_gross'], maps[k + '_bg'] = gross - bg, gross, bg
    return maps


def segment(maps, k=7):
    from scipy.ndimage import uniform_filter
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    X = np.stack([uniform_filter(maps[e], 3) for e in CLUSTER_ELS], -1).reshape(-1, len(CLUSTER_ELS))
    Z = PCA(6).fit_transform(np.sqrt(np.clip(X, 0, None)))
    km = KMeans(k, n_init=4, random_state=0).fit(Z[::7])
    return km.predict(Z).reshape(N, N)


def class_spectra(d, lab, k=7):
    from scipy.ndimage import binary_erosion
    c = cube(d)
    core = [binary_erosion(lab == j, iterations=2) for j in range(k)]
    spec, npx = np.zeros((k, CH)), np.zeros(k)
    for i in range(0, N, 32):
        b = np.asarray(c[i:i + 32]).astype(np.float64)
        for j in range(k):
            m = core[j][i:i + 32]
            spec[j] += b[m].sum(0)
            npx[j] += m.sum()
    return spec / np.maximum(npx, 1)[:, None], npx


def standards_table(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "Standards", "*.msa"))):
        h, y = read_msa(f)
        std = os.path.basename(f).split()[0]
        for el, (e, s, cf) in STD.items():
            if s != std:
                continue
            n, _ = net_peak(h, y, e)
            rows.append(dict(standard=std, el=el, E_line=e, C_std=cf, I_nA=float(h["PROBECUR"]),
                             live=float(h["LIVETIME"]), real=float(h["REALTIME"]),
                             cps_per_nA=n / float(h["LIVETIME"]) / float(h["PROBECUR"]),
                             total_cps_per_nA=y.sum() / float(h["LIVETIME"]) / float(h["PROBECUR"])))
        for el, e, cf in EXTRA.get(std, ()):
            n, _ = net_peak(h, y, e)
            rows.append(dict(standard=std, el=el, E_line=e, C_std=cf, I_nA=float(h["PROBECUR"]),
                             live=float(h["LIVETIME"]), real=float(h["REALTIME"]),
                             cps_per_nA=n / float(h["LIVETIME"]) / float(h["PROBECUR"]),
                             total_cps_per_nA=y.sum() / float(h["LIVETIME"]) / float(h["PROBECUR"])))
    return pd.DataFrame(rows)


def rebuild(d):
    from scipy.ndimage import binary_erosion, binary_dilation, gaussian_filter, uniform_filter, label
    from scipy.stats import poisson
    maps = roi_maps(d)
    lab = segment(maps)
    spec, npx = class_spectra(d, lab)
    # name the classes by their dominant signal
    names = {}
    for j in range(spec.shape[0]):
        net = {el: net_peak(MAP_HDR, spec[j], LINES[el])[0] for el in ('C', 'O', 'Mg', 'Al', 'Si', 'Ca', 'Ti', 'Cr', 'Fe', 'Cl')}
        if npx[j] < 1000:
            names[j] = "mixed / boundary" if net['Ti'] < 5 else "Fe-Ti oxide (mixed)"
        elif net['Cr'] > 100:
            names[j] = "chromite"
        elif net['Ca'] > 100 and net['Al'] > 200:
            names[j] = "plagioclase"
        elif net['Mg'] > 150 and net['Si'] > 200:
            names[j] = "orthopyroxene"
        elif net['O'] < 0.05 * net['C']:
            names[j] = "carbon (no O, Cl)"
        else:
            names[j] = "epoxy (C, O, Cl)"
    pd.DataFrame(spec.T, columns=[names[j] + f" #{j}" for j in range(spec.shape[0])]).astype("float32").to_csv(
        os.path.join(DATA, "nist_pgm_class_spectra.csv.gz"), index=False, float_format="%.4g")
    meta = dict(names={int(j): v for j, v in names.items()}, core_pixels={int(j): int(v) for j, v in enumerate(npx)},
                area_fraction={int(j): float((lab == j).mean()) for j in range(spec.shape[0])})
    # 2x2-binned maps for the figure
    b2 = lambda a: a.reshape(N // 2, 2, N // 2, 2).sum((1, 3))  # noqa: E731
    np.savez_compressed(os.path.join(DATA, "nist_pgm_maps_bin2.npz"),
                        **{el: np.clip(b2(maps[el]), 0, 65535).astype(np.uint16) for el in ('C', 'Si', 'Mg', 'Ca', 'Cr', 'Al')},
                        labels=lab[::2, ::2].astype(np.uint8))
    # noise and binning (neighbour differences, phase interiors)
    cls = {v.split(' (')[0]: j for j, v in names.items()}
    noise = {}
    for nm, el in (('epoxy', 'C'), ('chromite', 'Cr'), ('orthopyroxene', 'Si'), ('plagioclase', 'Ca')):
        core = binary_erosion(lab == cls[nm], iterations=3)
        g, out = maps[el + '_gross'], []
        for b in (1, 2, 4):
            n = N // b
            G = g.reshape(n, b, n, b).sum((1, 3))
            C = core.reshape(n, b, n, b).all((1, 3))
            ok = C[:, :-1] & C[:, 1:]
            dif = (G[:, 1:] - G[:, :-1])[ok]
            mu = 0.5 * (G[:, 1:] + G[:, :-1])[ok]
            if len(dif) < 30:
                continue
            out.append(dict(bin=b, pairs=int(len(dif)), mean=float(mu.mean()),
                            local_var_over_mean=float(dif.var() / 2 / mu.mean()),
                            rel_sd=float(np.sqrt(dif.var() / 2) / mu.mean()), poisson=float(1 / np.sqrt(mu.mean()))))
        noise[f"{nm} {el} K"] = out
    # rare phases
    rare = {}
    for el in ('S', 'Ni', 'Pt_M', 'Pt_L', 'Cu', 'Pd', 'Ru', 'Rh', 'Os_L', 'Ir_L', 'As'):
        g, bg = maps[el + '_gross'], uniform_filter(maps[el + '_bg'], 9)
        sig = poisson.sf(g - 1, bg) < 1e-6
        rare[el] = dict(pixels=int(sig.sum()), clusters=int(label(sig)[1]), expected_false=round(N * N * 1e-6, 2))
    sig_pt = (poisson.sf(maps['Pt_L_gross'] - 1, uniform_filter(maps['Pt_L_bg'], 9)) < 1e-7)
    ys, xs = np.nonzero(sig_pt & (maps['Pt_M'] > 20))
    grains = [dict(pixel=[int(y), int(x)], **{k: float(maps[k][y, x]) for k in ('Pt_M', 'Pt_L', 'S', 'Ni', 'Fe', 'Cr')})
              for y, x in zip(ys, xs)]
    bgs = {nm: dict(Pt_M=float(np.median(maps['Pt_M_bg'][lab == cls[nm]])),
                    Pt_L=float(np.median(maps['Pt_L_bg'][lab == cls[nm]])))
           for nm in ('chromite', 'orthopyroxene', 'plagioclase', 'epoxy')}
    # chromite edge width (Cr map) vs pixel sampling
    lvl = float(np.median(maps['Cr'][binary_erosion(lab == cls['chromite'], iterations=3)]))
    f = maps['Cr'] / lvl
    M = gaussian_filter(f, 1.0) > 0.5
    valid = ~binary_dilation(np.isin(lab, [cls['orthopyroxene'], cls['plagioclase']]), iterations=3)
    A, B = M & valid, ~M & valid
    P = ((A[:, 1:] & B[:, :-1]) | (A[:, :-1] & B[:, 1:])).sum() + ((A[1:, :] & B[:-1, :]) | (A[:-1, :] & B[1:, :])).sum()
    band = binary_dilation(M, iterations=2) & ~binary_erosion(M, iterations=2) & valid
    inter = ((f > 0.2) & (f < 0.8) & band).sum()
    meta.update(noise=noise, rare=rare, pt_grains=grains, pt_background=bgs,
                edge=dict(width_px=float(inter / P), perimeter=int(P), Cr_level=lvl),
                total_counts=float(sum(np.asarray(cube(d)[i:i + 64]).sum(dtype=np.float64) for i in range(0, N, 64))))
    with open(os.path.join(DATA, "nist_pgm_derived.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    standards_table(d).to_csv(os.path.join(DATA, "nist_pgm_standards.csv"), index=False)


# ---------------------------------------------------------------------------------------------- analysis
def edge_width_sampling(sig_px, level=250.0, bg=5.0, seed=0):
    """Mean width (px) of the 20-80 % zone of a straight step sampled by square pixels with Poisson noise."""
    from scipy.ndimage import gaussian_filter
    rng, up, n, ws = np.random.default_rng(seed), 8, 400, []
    for th in np.linspace(0, np.pi / 2, 7)[1:-1]:
        yy, xx = np.mgrid[0:n * up, 0:n * up] / up
        step = (((xx - n / 2) * np.cos(th) + (yy - n / 2) * np.sin(th)) > 0).astype(float)
        if sig_px > 0:
            step = gaussian_filter(step, sig_px * up)
        px = step.reshape(n, up, n, up).mean((1, 3))
        cnt = rng.poisson(px * level + bg) / level
        ws.append(((cnt > 0.2) & (cnt < 0.8)).sum() / (n * (abs(np.cos(th)) + abs(np.sin(th)))))
    return float(np.mean(ws))


def summarise():
    from semtwin.eds_plan import xray_yield, soft_line_efficiency
    from semtwin.materials import from_atomic_formula, register_material
    meta = json.load(open(os.path.join(DATA, "nist_pgm_derived.json")))
    spec_df = pd.read_csv(os.path.join(DATA, "nist_pgm_class_spectra.csv.gz"))
    stds = pd.read_csv(os.path.join(DATA, "nist_pgm_standards.csv"))
    s = {"data": "NIST PGM ore in epoxy, 512x512x2048, 20 kV, 1.0 nA, 4 SDDs, 71 ms/pixel (summed)",
         "total_counts": meta["total_counts"], "mean_counts_per_pixel": meta["total_counts"] / N ** 2}
    # ---- standards at 20 kV vs MC
    rate = {(r.standard, r.el): r.cps_per_nA for r in stds.itertuples()}
    f = 1e-9 / E_CHARGE / (4 * np.pi)
    om = []
    for el in ('Mg', 'Al', 'Si', 'Ti', 'Cr', 'Fe', 'Ni'):
        om.append(dict(el=el, E_line=LINES[el], cps_per_nA=rate[(el, el)],
                       omega_eff_sr=rate[(el, el)] / (xray_yield(el, 20.0)[el] * f)))
    om = pd.DataFrame(om)
    OM = float(om.omega_eff_sr.median())
    s["standards_20kV"] = dict(omega_eff_sr=round(OM, 4), spread=[round(float(om.omega_eff_sr.min() / OM), 3),
                                                                   round(float(om.omega_eff_sr.max() / OM), 3)],
                               per_line={r.el: round(r.omega_eff_sr, 4) for r in om.itertuples()},
                               same_detector_5kV_omega_eff_sr=0.0429,
                               dead_fraction_range=[round(float((1 - stds.live / stds.real).min()), 2),
                                                    round(float((1 - stds.live / stds.real).max()), 2)])
    soft = {'C K (pure C)': rate[('C', 'C')] / (xray_yield('C', 20.0)['C'] * f) / OM,
            'O K (MgO)': rate[('MgO', 'O')] / (xray_yield('MgO', 20.0)['O'] * f) / OM,
            'Mg K (MgO)': rate[('MgO', 'Mg')] / (xray_yield('MgO', 20.0)['Mg'] * f) / OM,
            'Na K (NaCl)': rate[('NaCl', 'Na')] / (xray_yield('NaCl', 20.0)['Na'] * f) / OM}
    s["efficiency_20kV_relative"] = {k: round(float(v), 3) for k, v in soft.items()}
    s["efficiency_5kV_same_detector"] = {"C K (pure C)": 0.333, "O K (MgO)": 0.687}
    s["model_soft_line_efficiency"] = {"C K": dict(kV5=round(soft_line_efficiency(0.277, 5), 2),
                                                   kV20=round(soft_line_efficiency(0.277, 20), 2)),
                                       "O K": dict(kV5=round(soft_line_efficiency(0.525, 5), 2),
                                                   kV20=round(soft_line_efficiency(0.525, 20), 2))}
    # ---- unknown-sample identification (first-order k-ratios, normalised)
    std_rate = {el: rate[(v[1], el)] for el, v in STD.items() if (v[1], el) in rate}
    phases = {}
    for col in spec_df.columns:
        sp = spec_df[col].values
        k = {el: net_peak(MAP_HDR, sp, LINES[el])[0] / T_PIX / std_rate[el] for el in CLUSTER_ELS if el in std_rate}
        c = {el: max(v, 0) * STD[el][2] for el, v in k.items()}
        tot = sum(c.values())
        mass = {el: v / tot for el, v in c.items()}
        at = {el: mass[el] / AW[el] for el in mass}
        ta = sum(at.values())
        at = {el: v / ta for el, v in at.items()}
        phases[col] = dict(k_sum=round(tot, 2), mass_pct={el: round(100 * v, 1) for el, v in mass.items() if v > 0.004},
                           atoms_per_4O={el: round(4 * at[el] / at['O'], 2) for el in at
                                         if el not in ('O', 'C') and at['O'] > 0.02 and at[el] / at['O'] > 0.005})
    s["phases"] = phases
    s["class_area_fraction"] = {meta["names"][j]: round(v, 3) for j, v in meta["area_fraction"].items()}
    # ---- MC-predicted counts per pixel in the minerals (composition from the identification)
    minerals = {'orthopyroxene': ('Orthopyroxene (En74)', {'Mg': 0.70, 'Fe': 0.24, 'Ca': 0.06, 'Si': 1, 'O': 3}, 3.4),
                'plagioclase': ('Plagioclase (An83)', {'Ca': 0.83, 'Na': 0.17, 'Al': 1.83, 'Si': 2.17, 'O': 8}, 2.73),
                'chromite': ('Chromite (Cr# 0.79)', {'Fe': 0.82, 'Mg': 0.18, 'Cr': 1.58, 'Al': 0.42, 'O': 4}, 4.8)}
    rows = []
    for key, (name, atoms, rho) in minerals.items():
        m = from_atomic_formula(name, atoms, rho)
        register_material(name, m.composition, rho)
        col = next(c for c in spec_df.columns if c.startswith(key))
        for el, v in xray_yield(name, 20.0).items():
            if el in LINES:
                rows.append(dict(phase=key, el=el, E_line=LINES[el],
                                 measured=float(net_peak(MAP_HDR, spec_df[col].values, LINES[el])[0]),
                                 predicted=float(v * f * OM * T_PIX)))
    ph = pd.DataFrame(rows)
    hard = ph[ph.E_line > 1.0]
    scale = float(np.exp(np.median(np.log(hard.measured / hard.predicted))))
    ph["ratio_scaled"] = ph.measured / ph.predicted / scale
    s["phase_intensities"] = dict(scale_measured_over_predicted=round(scale, 2),
                                  hard_ratio_range=[round(float(ph[ph.E_line > 1].ratio_scaled.min()), 2),
                                                    round(float(ph[ph.E_line > 1].ratio_scaled.max()), 2)],
                                  O_K_ratio_range=[round(float(ph[ph.el == 'O'].ratio_scaled.min()), 2),
                                                   round(float(ph[ph.el == 'O'].ratio_scaled.max()), 2)],
                                  rows=ph.round(3).to_dict("records"))
    # ---- statistics, rare phases, detection limit, edges
    s["noise_and_binning"] = meta["noise"]
    s["rare_phase_search"] = meta["rare"]
    s["pt_grains"] = meta["pt_grains"]
    pure_M = rate[('Pt', 'Pt_M')] * T_PIX * scale
    pure_L = rate[('Pt', 'Pt_L')] * T_PIX * scale
    s["pt_detection_limit_wt_pct_per_pixel"] = {
        nm: dict(Pt_M=round(3.29 * np.sqrt(b['Pt_M']) / pure_M * 100, 2),
                 Pt_L=round(3.29 * np.sqrt(b['Pt_L']) / pure_L * 100, 2))
        for nm, b in meta["pt_background"].items()}
    s["pure_Pt_counts_per_pixel"] = dict(M=round(pure_M, 1), L=round(pure_L, 1))
    # the planner's own estimate (Kramers continuum + measured Pt yield relative to MC Si K), same conditions
    from semtwin.eds_plan import continuum_cps, detection_limit_wt_pct, HEAVY_LINES
    t_eff = T_PIX * scale
    pred = {}
    for nm in ('chromite', 'orthopyroxene', 'plagioclase'):
        mat = minerals[nm][0]
        pred[nm] = {}
        for ln, E, _, rel in HEAVY_LINES[20.0]['Pt']:
            key = 'Pt_M' if ln.startswith('M') else 'Pt_L'
            pure = rel * xray_yield('Si', 20.0)['Si'] * f * OM
            bg = continuum_cps(mat, E, 20.0, 1e-9, OM)
            pred[nm][key] = dict(bg_counts_pred=round(bg * t_eff, 1), bg_counts_meas=round(meta["pt_background"][nm][key], 1),
                                 mdl_pred=round(detection_limit_wt_pct(pure, bg, t_eff), 2),
                                 mdl_meas=s["pt_detection_limit_wt_pct_per_pixel"][nm][key])
    s["planner_detection_limit_check"] = pred
    sims = {sg: edge_width_sampling(sg, meta["edge"]["Cr_level"]) for sg in (0.0, 0.2, 0.4, 0.6)}
    s["edge"] = dict(measured_width_px=round(meta["edge"]["width_px"], 2),
                     simulated_width_px_vs_blur_sigma_px={f"{k:.1f}": round(v, 2) for k, v in sims.items()})
    return s, om, ph, meta


def figure(s, om, ph, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from semtwin.eds_plan import xray_yield
    z = np.load(os.path.join(DATA, "nist_pgm_maps_bin2.npz"))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.8))
    a = ax[0]
    norm = lambda m: np.clip(m / np.percentile(m, 99.5), 0, 1)  # noqa: E731
    rgb = np.stack([norm(z['Cr'].astype(float)), norm(z['Si'].astype(float) + z['Mg']),
                    norm(z['Ca'].astype(float))], -1)
    rgb = np.clip(rgb + 0.35 * norm(z['C'].astype(float))[..., None] * (rgb.sum(-1, keepdims=True) < 0.3), 0, 1)
    a.imshow(rgb)
    for g in s["pt_grains"]:
        y, x = g["pixel"]
        a.add_patch(plt.Circle((x / 2, y / 2), 9, fill=False, color="yellow", lw=1.5))
        a.annotate("Pt–S grain", (x / 2 + 11, y / 2), color="yellow", fontsize=8)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title("(a) Cr K red (chromite), Si+Mg K green (orthopyroxene),\nCa K blue (plagioclase), C K grey (epoxy/carbon)",
                fontsize=9)
    a = ax[1]
    f = 1e-9 / E_CHARGE / (4 * np.pi) * s["standards_20kV"]["omega_eff_sr"]
    a.scatter([xray_yield(e, 20.0)[e] * f for e in om.el], om.cps_per_nA, color="#2a6fdb", s=36,
              label="pure Mg, Al, Si, Ti, Cr, Fe, Ni (K)", zorder=3)
    for r in om.itertuples():
        a.annotate(r.el, (xray_yield(r.el, 20.0)[r.el] * f, r.cps_per_nA), fontsize=7, xytext=(3, -9),
                   textcoords="offset points")
    stds = pd.read_csv(os.path.join(DATA, "nist_pgm_standards.csv"))
    rate = {(r.standard, r.el): r.cps_per_nA for r in stds.itertuples()}
    for lab_, mat, el in (("C K", "C", "C"), ("O K in MgO", "MgO", "O"), ("Mg K in MgO", "MgO", "Mg"),
                          ("Na K in NaCl", "NaCl", "Na")):
        x = xray_yield(mat, 20.0)[el] * f
        a.scatter([x], [rate[(mat, el)]], color="#e07a1f", marker="s", s=36, zorder=3)
        a.annotate(lab_, (x, rate[(mat, el)]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = [3e3, 2e5]
    a.plot(lim, lim, color="0.4", lw=1)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("Monte Carlo generated × one solid angle (cps/nA)")
    a.set_ylabel("measured on the standard (cps/nA)")
    sp = s["standards_20kV"]["spread"]
    e20 = s["efficiency_20kV_relative"]
    a.set_title(f"(b) Standards at 20 kV: K lines Mg–Ni within {sp[0]:.2f}–{sp[1]:.2f};\nabsorbed at 20 kV: C K "
                f"{e20['C K (pure C)']:.2f}, O K {e20['O K (MgO)']:.2f}, Mg K in MgO {e20['Mg K (MgO)']:.2f}",
                fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    a = ax[2]
    col = {"orthopyroxene": "#2a9d55", "plagioclase": "#2a6fdb", "chromite": "#c0392b"}
    sc = s["phase_intensities"]["scale_measured_over_predicted"]
    for p_, g in ph.groupby("phase"):
        a.scatter(g.predicted * sc, g.measured, color=col[p_], s=36, label=p_, zorder=3)
        for r in g.itertuples():
            a.annotate(r.el, (r.predicted * sc, r.measured), fontsize=7, xytext=(3, -9), textcoords="offset points")
    lim = [10, 1500]
    a.plot(lim, lim, color="0.4", lw=1)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel(f"MC-predicted net counts per pixel × {sc:.2f}")
    a.set_ylabel("net counts per pixel in the map")
    hr = s["phase_intensities"]["hard_ratio_range"]
    a.set_title(f"(c) Minerals in the map: lines > 1 keV within {hr[0]:.2f}–{hr[1]:.2f};\nO K at 0.2–0.4 "
                f"(absorption); one overall scale {sc:.2f}", fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    a = ax[3]
    cl = ["#2a6fdb", "#c0392b", "#2a9d55", "#e07a1f"]
    for (nm, rows), c_ in zip(s["noise_and_binning"].items(), cl):
        r = pd.DataFrame(rows)
        a.plot(r["mean"], r.rel_sd * 100, "o-", color=c_, label=nm)
        a.plot(r["mean"], r.poisson * 100, ":", color=c_, lw=1)
    a.set_xscale("log")
    a.set_yscale("log")
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    a.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    a.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1000", "3000"]))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20]))
    a.yaxis.set_major_formatter(FixedFormatter(["2", "5", "10", "20"]))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("counts per (binned) pixel in the line ROI (bins 1×1, 2×2, 4×4)")
    a.set_ylabel("pixel-to-pixel relative s.d. (%)")
    a.set_title("(d) Single pixels follow Poisson (dotted) in epoxy and chromite;\nsilicate texture sets a floor "
                "that binning cannot remove", fontsize=9)
    a.legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig. 19  EDS planner vs a real map: NIST platinum-group-mineral ore, 20 kV, 1 nA, 512² × 71 ms",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NIST_PGM_DIR")
    if d and os.path.exists(os.path.join(d, "map[15].raw")):
        rebuild(d)
    s, om, ph, meta = summarise()
    with open(os.path.join(DATA, "nist_pgm_map.json"), "w") as fh:
        json.dump(s, fh, indent=1, default=float)
    figure(s, om, ph, meta, os.path.join(ROOT, "docs", "figures", "fig19_nist_pgm_map.png"))
    print(json.dumps({k: v for k, v in s.items() if k not in ("phase_intensities", "noise_and_binning")}, indent=1,
                     default=float))
    print(json.dumps({k: v for k, v in s["phase_intensities"].items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
