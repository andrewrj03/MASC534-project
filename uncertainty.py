"""Uncertainty budget for Monte Carlo predictions.

Three classes of uncertainty are separated (Eq. 14):

1. Statistical  - finite number of simulated electrons: sigma_stat = sqrt(eta(1-eta)/N).
2. Input        - uncertain material parameters: mean ionization energy J (+/-10 %),
                  density (+/-5 %, e.g. porous/thin-film vs. bulk), screening parameter (+/-20 %).
                  Estimated by one-at-a-time finite differences (local sensitivity).
3. Model form   - choice of physical model: Joy-Luo vs. Bethe stopping power,
                  Berger-Seltzer vs. Bloch J. Estimated as the spread between model variants.
                  (Elastic cross-section choice - screened Rutherford vs. Mott - is the largest
                  known model-form term for high Z but is NOT implemented; it is bounded instead
                  by comparison with experiment-based fits in validation/.)

Combined (independent terms): sigma_tot^2 = sigma_stat^2 + sum_i sigma_input,i^2 + sigma_model^2
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .montecarlo import simulate, PhysicsModel


def _metrics(r):
    return dict(eta=r.eta, depth95_nm=r.depth_percentile_nm(95), bse_r50_nm=r.bse_radius_nm(50))


def budget(layers, E0_keV, n=4000, seed=123, J_rel=0.10, rho_rel=0.05, screen_rel=0.20):
    """Return dict metric -> dict of uncertainty components (absolute, same units as metric)."""
    base_model = PhysicsModel()
    common = dict(n_electrons=n, n_traj=0)
    base = simulate(layers, E0_keV, model=base_model, seed=seed, **common)
    m0 = _metrics(base)

    variants_input = {
        "J (+/-%d%%)" % (J_rel * 100): ("J_scale", J_rel),
        "density (+/-%d%%)" % (rho_rel * 100): ("density_scale", rho_rel),
        "screening alpha (+/-%d%%)" % (screen_rel * 100): ("screening_scale", screen_rel),
    }
    inp = {}
    for label, (attr, rel) in variants_input.items():
        up = simulate(layers, E0_keV, model=replace(base_model, **{attr: 1 + rel}), seed=seed, **common)
        dn = simulate(layers, E0_keV, model=replace(base_model, **{attr: 1 - rel}), seed=seed, **common)
        mu, md = _metrics(up), _metrics(dn)
        inp[label] = {k: abs(mu[k] - md[k]) / 2 for k in m0}

    model_variants = {
        "Bethe stopping": replace(base_model, stopping="bethe"),
        "Bloch J": replace(base_model, J_model="bloch"),
    }
    mv = {name: _metrics(simulate(layers, E0_keV, model=m, seed=seed, **common))
          for name, m in model_variants.items()}
    out = {}
    for k in m0:
        stat = base.eta_std if k == "eta" else _bootstrap_stat(base, k)
        model_spread = max(abs(mv[nm][k] - m0[k]) for nm in mv)
        comps = {"statistical (N=%d)" % n: stat}
        comps.update({lab: inp[lab][k] for lab in inp})
        comps["model form (stopping power, J)"] = model_spread
        total = float(np.sqrt(sum(v ** 2 for v in comps.values())))
        dominant = max(comps, key=comps.get)
        out[k] = dict(value=m0[k], components=comps, total=total, dominant=dominant,
                      variants={nm: mv[nm][k] for nm in mv})
    return out


def _bootstrap_stat(r, key, nboot=200, seed=0):
    rng = np.random.default_rng(seed)
    if key == "depth95_nm":
        a = r.max_depth_nm
        f = lambda s: np.percentile(s, 95)
    else:
        if len(r.bse_exit_xy_nm) < 5:
            return 0.0
        a = np.hypot(r.bse_exit_xy_nm[:, 0], r.bse_exit_xy_nm[:, 1])
        f = lambda s: np.percentile(s, 50)
    vals = [f(rng.choice(a, a.size)) for _ in range(nboot)]
    return float(np.std(vals))
