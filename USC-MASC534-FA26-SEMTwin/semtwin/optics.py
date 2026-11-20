"""Electron-probe formation: probe diameter vs. current, convergence angle and beam energy.

Quadrature-sum model (Goldstein et al., *Scanning Electron Microscopy and X-ray
Microanalysis*, 4th ed., Springer 2018, Ch. 2):

    d_p^2 = d_G^2 + d_s^2 + d_c^2 + d_d^2                                  Eq. (8)
    d_G = (2/pi) sqrt(I_p / B) / alpha          (demagnified source; B = brightness)
    d_s = 0.5 C_s alpha^3                       (spherical aberration, disc of least confusion)
    d_c = C_c alpha (dE / E0)                   (chromatic aberration)
    d_d = 1.22 lambda / alpha                   (diffraction)

Brightness scales linearly with accelerating voltage: B(E0) = B_ref * E0 / E_ref.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .analytical import electron_wavelength_nm


@dataclass
class Source:
    name: str
    brightness_ref: float   # A / (m^2 sr) at E_ref
    E_ref_keV: float
    energy_spread_eV: float
    Cs_mm: float = 2.0
    Cc_mm: float = 2.0


# Representative values (order of magnitude) from Goldstein et al. (2018), Table 2.1.
SOURCES = {
    "Tungsten hairpin": Source("Tungsten hairpin", 1e9, 25.0, 1.5),
    "LaB6": Source("LaB6", 1e10, 25.0, 1.0),
    "Schottky FEG": Source("Schottky FEG", 1e12, 25.0, 0.7),
    "Cold FEG": Source("Cold FEG", 1e13, 25.0, 0.3),
}


def probe_diameter_nm(Ip_A, E0_keV, alpha_rad, src: Source):
    B = src.brightness_ref * E0_keV / src.E_ref_keV
    a = np.asarray(alpha_rad, float)
    dG = (2 / np.pi) * np.sqrt(Ip_A / B) / a * 1e9
    ds = 0.5 * src.Cs_mm * 1e-3 * a ** 3 * 1e9
    dc = src.Cc_mm * 1e-3 * a * (src.energy_spread_eV / (E0_keV * 1e3)) * 1e9
    dd = 1.22 * electron_wavelength_nm(E0_keV) / a
    return np.sqrt(dG ** 2 + ds ** 2 + dc ** 2 + dd ** 2), dict(gauss=dG, spherical=ds, chromatic=dc,
                                                                 diffraction=dd)


def optimal_probe(Ip_A, E0_keV, src: Source):
    """Minimise d_p over the convergence semi-angle alpha (numerical scan)."""
    alphas = np.logspace(-4, -1.3, 600)
    d, parts = probe_diameter_nm(Ip_A, E0_keV, alphas, src)
    i = int(np.argmin(d))
    return float(d[i]), float(alphas[i]), {k: float(v[i]) for k, v in parts.items()}


def max_current_for_probe(d_target_nm, E0_keV, src: Source):
    """Largest probe current that still fits in a probe of diameter d_target (bisection)."""
    lo, hi = 1e-14, 1e-5
    if optimal_probe(lo, E0_keV, src)[0] > d_target_nm:
        return 0.0
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if optimal_probe(mid, E0_keV, src)[0] <= d_target_nm:
            lo = mid
        else:
            hi = mid
    return lo
