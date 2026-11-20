"""Physics-based synthetic SE and BSE image formation.

Image model (per pixel p, phase k(p), local surface tilt theta(p)):

  BSE:  I_BSE(p) = eta_k(E0, theta)                         (Arnal tilt law, Eq. 4)
        blurred by G(sigma_probe) * G(sigma_BSE)            (sigma_BSE from MC BSE exit radius)
  SE:   I_SE(p)  = delta1_k sec(theta) [1 + f_ETD(n)]                       (SE1, probe-limited)
                   + beta delta1_k <eta>_BSE-blurred                        (SE2, BSE-limited)
        f_ETD = a (n . d_det) models the Everhart-Thornley "lighting" from the side;
        the in-lens detector has a = 0 (no directional shadowing).
  Noise: detected counts N(p) ~ Poisson( I_p tau / e * signal(p) * collection_eff )

sigma (Gaussian) is obtained from a radius containing 50% of the signal: r50 = 1.1774 sigma.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

from .detection import E_CHARGE

R50_TO_SIGMA = 1.0 / np.sqrt(2 * np.log(2))   # r50 of a 2-D Gaussian = sigma * sqrt(2 ln 2)


@dataclass
class Phantom:
    phase: np.ndarray        # int phase index per pixel
    height_nm: np.ndarray    # surface height map
    fov_nm: float
    phase_names: list
    description: str = ""

    @property
    def pixel_nm(self):
        return self.fov_nm / self.phase.shape[0]


def default_phantom(feature_nm: float, phase_names, npix=256, seed=0) -> Phantom:
    """Matrix (phase 0) with inclusions of the other phases at 0.5x, 1x, 2x and 4x the stated
    feature size, plus purely topographic features (a hemispherical bump and a scratch)
    made of the matrix phase, so composition and topography contrast can be compared."""
    rng = np.random.default_rng(seed)
    fov = 14.0 * feature_nm
    px = fov / npix
    yy, xx = (np.mgrid[0:npix, 0:npix] + 0.5) * px
    phase = np.zeros((npix, npix), int)
    h = np.zeros((npix, npix))
    nph = len(phase_names)
    # compositional inclusions on the left/top part
    sizes = [0.5, 1, 2, 4]
    centers = [(0.12, 0.12), (0.30, 0.14), (0.60, 0.18), (0.30, 0.48)]
    for i, (s, (cx, cy)) in enumerate(zip(sizes, centers)):
        k = 1 + (i % max(nph - 1, 1)) if nph > 1 else 0
        r = 0.5 * s * feature_nm
        m = (xx - cx * fov) ** 2 + (yy - cy * fov) ** 2 < r ** 2
        phase[m] = k
    # topographic bump (matrix material) and a V-shaped scratch
    cx, cy, r = 0.75 * fov, 0.70 * fov, 1.5 * feature_nm
    rr2 = (xx - cx) ** 2 + (yy - cy) ** 2
    h += np.where(rr2 < r ** 2, np.sqrt(np.maximum(r ** 2 - rr2, 0)), 0)
    sx = 0.55 * fov
    w = 0.6 * feature_nm
    h -= np.clip(w - np.abs(xx - sx - 0.25 * (yy - 0.5 * fov)), 0, None) * 0.8 * (yy > 0.45 * fov)
    return Phantom(phase, h, fov, list(phase_names),
                   "Inclusions of 0.5x/1x/2x/4x feature size; bump + scratch = topography only")


def surface_tilt_deg(h_nm, pixel_nm, specimen_tilt_deg=0.0):
    gy, gx = np.gradient(h_nm, pixel_nm)
    # specimen tilt about the y axis adds a uniform x-slope
    gx = gx + np.tan(np.radians(specimen_tilt_deg))
    cos_t = 1.0 / np.sqrt(1 + gx ** 2 + gy ** 2)
    nx, ny = -gx * cos_t, -gy * cos_t
    return np.degrees(np.arccos(cos_t)), nx, ny


def render(phantom: Phantom, eta_by_phase, Z_by_phase, delta1_by_phase, *, E0_keV, Ip_A, dwell_s,
           detector_signal, collection_eff, probe_nm, bse_r50_nm, specimen_tilt_deg=0.0,
           se_beta=2.0, etd_directionality=0.0, seed=0, noise=True):
    """Return dict with 'signal' (noise-free expected yield map), 'counts' (Poisson image),
    'mean_counts_by_phase'."""
    rng = np.random.default_rng(seed)
    px = phantom.pixel_nm
    theta, nx, ny = surface_tilt_deg(phantom.height_nm, px, specimen_tilt_deg)
    eta = np.zeros_like(theta)
    d1 = np.zeros_like(theta)
    d1_flat = np.zeros_like(theta)
    for k in range(len(phantom.phase_names)):
        m = phantom.phase == k
        p = 9.0 / np.sqrt(Z_by_phase[k])
        ratio = (1.0 / (1.0 + np.cos(np.radians(theta[m]))) ** p) / (0.5 ** p)
        eta[m] = np.clip(eta_by_phase[k] * ratio, 0, 0.95)
        d1_flat[m] = delta1_by_phase[k]
        d1[m] = delta1_by_phase[k] / np.cos(np.radians(np.minimum(theta[m], 85)))
    sp = max(probe_nm * R50_TO_SIGMA / px, 1e-3)              # probe as Gaussian (d50 ~ FWHM)
    sb = max(bse_r50_nm * R50_TO_SIGMA / px, 1e-3)
    eta_blur = gaussian_filter(gaussian_filter(eta, sb), sp)
    if detector_signal == "BSE":
        signal = eta_blur
    else:
        lighting = 1 + etd_directionality * nx                  # detector placed at +x
        se1 = gaussian_filter(d1 * lighting, sp)
        se2 = se_beta * gaussian_filter(gaussian_filter(d1_flat * eta, sb), sp)
        signal = se1 + se2
    lam = Ip_A * dwell_s / E_CHARGE * signal * collection_eff
    counts = rng.poisson(lam).astype(float) if noise else lam
    mean_by_phase = [float(lam[phantom.phase == k].mean()) if (phantom.phase == k).any() else np.nan
                     for k in range(len(phantom.phase_names))]
    return dict(signal=signal, expected=lam, counts=counts, mean_counts_by_phase=mean_by_phase,
                theta=theta)
