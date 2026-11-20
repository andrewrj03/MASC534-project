"""Thin-film digital twin: forward model and Bayesian inversion for an unknown film.

Problem: a Ni_x Al_(1-x) film of unknown thickness t on a Si substrate, possibly containing
two phases (different x) of the same thickness. Observable data:

  * BSE coefficient eta(E0) at several beam energies (calibrated BSE detector).
    As E0 rises, electrons reach the substrate and eta moves from eta_film toward eta_Si.
  * Optional EDS k-ratios  k_el(E0) = I_el(sample) / I_el(pure bulk standard)
    for Ni K, Al K and Si K (generated intensity; absorption neglected - see README).

Forward model: Monte Carlo grid over (t, x, E0), interpolated bilinearly in (t, x).
Inverse: chi^2 on a fine (t, x) grid, posterior  p ∝ exp(-chi^2 / 2) with flat priors,
reported as posterior mean and 68 % credible interval (Eq. 13).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import PchipInterpolator

from .materials import nial, get_material
from .montecarlo import simulate, Layer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
GRID_FILE = os.path.join(DATA_DIR, "nial_on_si_grid.npz")
XRAY_ELEMENTS = ("Ni", "Al", "Si")

DEFAULT_T = np.array([0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 450, 600], float)
DEFAULT_X = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
DEFAULT_KV = np.array([3, 5, 7, 10, 15, 20, 25], float)


def stack(x_ni, t_nm, substrate="Si"):
    sub = Layer(get_material(substrate), np.inf)
    if t_nm <= 0:
        return [sub]
    return [Layer(nial(x_ni), t_nm), sub]


def _run(args):
    x, t, kv, n, seed = args
    r = simulate(stack(x, t), kv, n_electrons=n, seed=seed, n_traj=0, xray_elements=XRAY_ELEMENTS)
    xr = np.zeros(len(XRAY_ELEMENTS))
    for i, el in enumerate(XRAY_ELEMENTS):
        if f"{el} K" in r.xray_lines:
            xr[i] = r.xray_total[r.xray_lines.index(f"{el} K")]
    return r.eta, r.eta_std, xr


def standards(kvs, n=4000, seed=11):
    """Generated K-line intensity per electron for pure bulk Ni, Al, Si standards."""
    out = np.zeros((len(kvs), len(XRAY_ELEMENTS)))
    for j, kv in enumerate(kvs):
        for i, el in enumerate(XRAY_ELEMENTS):
            r = simulate([Layer(get_material(el), np.inf)], kv, n_electrons=n, seed=seed, n_traj=0,
                         xray_elements=(el,))
            out[j, i] = r.xray_total[0] if r.xray_total is not None and len(r.xray_total) else 0.0
    return out


def compute_grid(t=DEFAULT_T, x=DEFAULT_X, kv=DEFAULT_KV, n=3000, workers=None, path=GRID_FILE,
                 progress=None):
    jobs = [(xx, tt, kk, n, 1000 + i) for i, (tt, xx, kk) in
            enumerate((a, b, c) for a in t for b in x for c in kv)]
    workers = workers or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_run, jobs, chunksize=4))
    eta = np.array([r[0] for r in res]).reshape(len(t), len(x), len(kv))
    eta_std = np.array([r[1] for r in res]).reshape(len(t), len(x), len(kv))
    xr = np.array([r[2] for r in res]).reshape(len(t), len(x), len(kv), len(XRAY_ELEMENTS))
    std = standards(kv)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, t=t, x=x, kv=kv, eta=eta, eta_std=eta_std, xray=xr, std=std, n=n)
    return path


@dataclass
class ForwardModel:
    t: np.ndarray
    x: np.ndarray
    kv: np.ndarray
    eta: np.ndarray
    eta_std: np.ndarray
    xray: np.ndarray
    std: np.ndarray
    method: str = "pchip"   # monotone cubic in (t, x); 'linear' biases t between grid nodes

    @classmethod
    def load(cls, path=GRID_FILE):
        d = np.load(path)
        return cls(d["t"], d["x"], d["kv"], d["eta"], d["eta_std"], d["xray"], d["std"])

    def kratio_grid(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num(self.xray / self.std[None, None, :, :])

    def on_grid(self, tg, xg, kv_idx=None):
        """Separable monotone-cubic (PCHIP) interpolation of the MC grid onto a rectilinear (tg, xg)
        grid. Returns eta (nt, nx, nkv) and k-ratios (nt, nx, nkv, nel)."""
        kv_idx = list(range(len(self.kv))) if kv_idx is None else list(kv_idx)
        arr = np.concatenate([self.eta[:, :, kv_idx, None], self.kratio_grid()[:, :, kv_idx, :]], axis=-1)
        if self.method == "linear":
            a1 = np.stack([np.interp(tg, self.t, col) for col in
                           arr.reshape(len(self.t), -1).T], -1).reshape((len(tg),) + arr.shape[1:])
            a2 = np.stack([np.interp(xg, self.x, col) for col in
                           np.moveaxis(a1, 1, 0).reshape(len(self.x), -1).T], -1)
            a2 = np.moveaxis(a2.reshape((len(xg), len(tg)) + arr.shape[2:]), 0, 1)
        else:
            a1 = PchipInterpolator(self.t, arr, axis=0)(np.asarray(tg, float))
            a2 = PchipInterpolator(self.x, a1, axis=1)(np.asarray(xg, float))
        return a2[..., 0], a2[..., 1:]

    def predict(self, t_nm, x_ni, kv_idx=None):
        """Interpolated eta (npts, nkv) and k-ratios (npts, nkv, nel) at arbitrary points."""
        t_nm, x_ni = np.ravel(t_nm), np.ravel(x_ni)
        e, k = zip(*[self.on_grid([t], [x], kv_idx) for t, x in zip(t_nm, x_ni)])
        return np.array([ee[0, 0] for ee in e]), np.array([kk[0, 0] for kk in k])


@dataclass
class Measurement:
    kv: np.ndarray
    eta: np.ndarray          # (nphase, nkv)
    eta_sigma: np.ndarray
    kratio: np.ndarray       # (nphase, nkv, nel)
    k_sigma: np.ndarray


def measure_synthetic(t_nm, x_list, kv, n=20000, eta_cal_rel=0.02, k_rel=0.03, seed=2026, std=None):
    """Generate 'experimental' data for a hidden truth by direct (non-interpolated) MC,
    then add calibration noise (relative eta_cal_rel for BSE, k_rel for k-ratios)."""
    rng = np.random.default_rng(seed)
    std = standards(kv) if std is None else std
    E, K = [], []
    for ip, x in enumerate(x_list):
        e_row, k_row = [], []
        for j, k in enumerate(kv):
            e, es, xr = _run((x, t_nm, k, n, seed + 17 * ip + j))
            e_row.append(e)
            with np.errstate(divide="ignore", invalid="ignore"):
                k_row.append(np.nan_to_num(xr / std[j]))
        E.append(e_row)
        K.append(k_row)
    E, K = np.array(E), np.array(K)
    sE = np.sqrt((eta_cal_rel * E) ** 2 + E * (1 - E) / n)
    sK = np.maximum(k_rel * K, 1e-3)
    E_obs = E + rng.normal(0, 1, E.shape) * sE
    K_obs = np.clip(K + rng.normal(0, 1, K.shape) * sK, 0, None)
    return Measurement(np.asarray(kv, float), E_obs, sE, K_obs, sK)


def posterior(fm: ForwardModel, meas: Measurement, use_eds=True, nt=241, nx=101, t_max=None,
              kv_use=None, model_sigma=None):
    """Return dict with t grid, x grid, per-phase log-likelihood maps and marginals.

    Total sigma combines measurement sigma and the forward-model error. The forward-model error was
    measured by comparing interpolated predictions with direct MC at off-grid points
    (eta: ~0.007 absolute; k-ratios: ~3 % relative with a 0.003 absolute floor).
    """
    t_max = t_max or fm.t.max()
    tg = np.linspace(0, t_max, nt)
    xg = np.linspace(0, 1, nx)
    kv_idx = [int(np.argmin(abs(fm.kv - k))) for k in meas.kv]
    use = np.ones(len(kv_idx), bool) if kv_use is None else np.isin(meas.kv, kv_use)
    eta_p, k_p = fm.on_grid(tg, xg, kv_idx)            # (nt, nx, nkv), (nt, nx, nkv, nel)
    eta_p = eta_p.reshape(nt * nx, -1)
    k_p = k_p.reshape(nt * nx, len(kv_idx), -1)
    sig_model = (max(np.mean(fm.eta_std), 0.007) if model_sigma is None else model_sigma)
    logL = []
    for ip in range(meas.eta.shape[0]):
        s2 = meas.eta_sigma[ip] ** 2 + sig_model ** 2
        chi = ((eta_p - meas.eta[ip]) ** 2 / s2)[:, use].sum(-1)
        if use_eds:
            # forward-model (grid interpolation + MC) error measured off-grid: ~3 % rel, 0.003 abs floor
            sk2 = meas.k_sigma[ip] ** 2 + (0.03 * k_p) ** 2 + 0.003 ** 2
            chi = chi + ((k_p - meas.kratio[ip]) ** 2 / sk2)[:, use, :].sum((-1, -2))
        logL.append(-0.5 * chi.reshape(nt, nx))
    logL = np.array(logL)
    # joint posterior with shared thickness: p(t, x1, x2) = L1(t, x1) L2(t, x2)
    m = logL.max(axis=(1, 2), keepdims=True)
    L = np.exp(logL - m)
    pt = np.prod(L.sum(axis=2), axis=0)
    pt /= pt.sum()
    px = []
    for ip in range(L.shape[0]):
        others = np.prod([L[j].sum(axis=1) for j in range(L.shape[0]) if j != ip], axis=0) \
            if L.shape[0] > 1 else np.ones(nt)
        pxi = (L[ip] * others[:, None]).sum(axis=0)
        px.append(pxi / pxi.sum())
    return dict(t=tg, x=xg, logL=logL, p_t=pt, p_x=np.array(px))


def credible_interval(grid, p, q=0.68):
    p = np.asarray(p, float) / np.sum(p)
    c = np.cumsum(p) - 0.5 * p          # CDF evaluated at bin centres (avoids half-bin bias)
    lo = np.interp((1 - q) / 2, c, grid)
    hi = np.interp(1 - (1 - q) / 2, c, grid)
    mean = float(np.sum(grid * p))
    return mean, float(lo), float(hi)
