"""Measured backscatter coefficients: loader and lookup.

Drop measured data into  validation/data/experimental_eta.csv  (columns Z, element, E0_keV, eta, source) -
e.g. transcribed from D. C. Joy, "A Database of Electron-Solid Interactions" (2004), or the open database of
Akbari, Shvydka & Parsai, Med. Phys. 50, 5920 (2023) (ASCII files; any file with columns Z/E/eta works:
see load_akbari_ascii).

eta_element(Z, E0) then returns, in order of preference:
  1. a measured value (log-linear interpolation in E0 between measurements for that element; no
     extrapolation beyond 15 % outside the measured range),
  2. the Hunger-Kuchler fit (itself a fit to measured data, 4-40 keV),
  3. None (caller falls back to the bias-corrected Monte Carlo, below 4 keV).
For compounds the mass-fraction mixing rule (Castaing) combines per-element values.
"""
from __future__ import annotations

import csv
import os
from functools import lru_cache
import numpy as np

from .analytical import eta_hunger_kuchler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "validation", "data", "experimental_eta.csv")


def measured_table():
    """{Z: sorted list of (E0_keV, eta, source)} from the CSV at CSV_PATH (cached per path)."""
    return _measured_table(CSV_PATH)


def _cache_clear():
    _measured_table.cache_clear()


measured_table.cache_clear = _cache_clear


@lru_cache(maxsize=4)
def _measured_table(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        rows = csv.DictReader(line for line in f if line.strip() and not line.startswith("#"))
        for r in rows:
            try:
                Z, E, eta = int(r["Z"]), float(r["E0_keV"]), float(r["eta"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 < eta < 1 and E > 0:
                out.setdefault(Z, []).append((E, eta, r.get("source", "")))
    for Z in out:
        out[Z].sort()
    return out


def load_akbari_ascii(path, Z, append_to=CSV_PATH, source="Akbari et al. 2023 database"):
    """Append a two-column ASCII file (energy in keV, eta; '#' comments) for element Z to the CSV."""
    from .materials import ELEMENTS
    sym = next(s for s, v in ELEMENTS.items() if v[0] == Z)
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except (IndexError, ValueError):
                continue
    with open(append_to, "a") as f:
        for E, eta in rows:
            f.write(f"{Z},{sym},{E},{eta},{source}\n")
    measured_table.cache_clear()
    return len(rows)


def measured_eta(Z, E0_keV):
    pts = measured_table().get(int(Z))
    if not pts:
        return None
    E = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    if E0_keV < E.min() / 1.15 or E0_keV > E.max() * 1.15:
        return None
    if len(E) == 1:
        return float(v[0])
    # average duplicates at the same energy (different authors), then interpolate in log E
    uE = np.unique(E)
    uv = np.array([v[E == e].mean() for e in uE])
    return float(np.interp(np.log(E0_keV), np.log(uE), uv))


def eta_element(Z, E0_keV):
    """Best available eta for a pure element: measured > Hunger-Kuchler (>= 4 keV) > None."""
    m = measured_eta(Z, E0_keV)
    if m is not None:
        return m, "measured"
    if E0_keV >= 4.0:
        return float(eta_hunger_kuchler(Z, E0_keV)), "Hunger–Küchler fit to measurements"
    return None, None


def eta_material(mat, E0_keV):
    """Mixing rule over elements; returns (eta, source) or (None, None) if any element lacks data."""
    tot, srcs = 0.0, set()
    for Z, w in zip(mat.Z, mat.w):
        e, s = eta_element(int(Z), E0_keV)
        if e is None:
            return None, None
        tot += w * e
        srcs.add(s)
    return tot, " + ".join(sorted(srcs))
