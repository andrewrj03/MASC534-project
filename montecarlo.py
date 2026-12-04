"""Single-scattering Monte Carlo simulation of electron trajectories in layered samples.

Physics (after D. C. Joy, *Monte Carlo Modeling for Electron Microscopy and
Microanalysis*, Oxford Univ. Press, 1995):

* Elastic scattering: screened Rutherford cross section with relativistic correction
      sigma = 5.21e-21 (Z/E)^2 * 4 pi / (alpha (1+alpha)) * ((E+511)/(E+1024))^2   [cm^2]
      alpha = 3.4e-3 Z^0.67 / E                                                    (screening)
  Polar angle sampled from  cos(phi) = 1 - 2 alpha R / (1 + alpha - R).
* Step length: s = -lambda ln R, lambda = 1 / sum_i N_i sigma_i  (Poisson free path).
* Energy loss: continuous slowing down, Joy-Luo modified Bethe law (analytical.stopping_power).
* Geometry: laterally infinite slabs stacked along +z (beam enters at z = 0). The final layer
  may be semi-infinite (thickness = inf) or finite (free-standing stack -> transmission).
* Optional K-shell ionization tally (EDS extension): Bethe-type cross section
      Q = 6.51e-20 * n_s b_s ln(U) / (U Ec^2)   [cm^2], n_s = 2, b_s = 0.35, U = E/Ec.

All electrons are transported simultaneously with NumPy vector operations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
CAPDIV = 5.0   # steps near an inclusion are limited to radius/CAPDIV

from .materials import Material, ELEMENTS, mean_ionization_energy_keV

N_A = 6.02214076e23


@dataclass
class Layer:
    material: Material
    thickness_nm: float = np.inf


@dataclass
class PhysicsModel:
    """Switchable model choices (used for model-form uncertainty analysis)."""
    stopping: str = "joy_luo"          # 'joy_luo' | 'bethe'
    J_model: str = "berger_seltzer"    # 'berger_seltzer' | 'bloch'
    screening_scale: float = 1.0       # multiplies alpha (sensitivity to screening)
    J_scale: float = 1.0               # multiplies J (input-uncertainty perturbation)
    density_scale: float = 1.0         # multiplies all densities


@dataclass
class MCResult:
    E0_keV: float
    n_electrons: int
    n_backscattered: int
    n_transmitted: int
    bse_energies_keV: np.ndarray
    bse_exit_xy_nm: np.ndarray            # (n_bse, 2)
    bse_max_depth_nm: np.ndarray          # deepest point reached by each BSE
    max_depth_nm: np.ndarray              # deepest point reached by every electron
    trajectories: list                    # list of (k,3) arrays, nm
    dep_hist: np.ndarray                  # energy deposition (x, z) histogram, keV per electron
    dep_x_edges_nm: np.ndarray
    dep_z_edges_nm: np.ndarray
    xray_lines: list = field(default_factory=list)       # e.g. ['Ni K', 'Al K']
    xray_phi_z: np.ndarray | None = None                 # (n_lines, nz) generated intensity vs depth
    xray_z_edges_nm: np.ndarray | None = None
    xray_total: np.ndarray | None = None                 # ionizations per incident electron
    layer_energy_keV: np.ndarray | None = None           # energy deposited per layer, keV per electron
    # optional: elastic-scattering events of the electrons that were backscattered (track_events=True)
    bse_event_xyz_nm: np.ndarray | None = None           # (n_events, 3) positions
    bse_event_w: np.ndarray | None = None                # momentum-transfer weight 1 - cos(theta)

    @property
    def eta(self):
        return self.n_backscattered / self.n_electrons

    @property
    def eta_std(self):
        """Binomial standard error of eta (Monte Carlo statistical uncertainty)."""
        p = self.eta
        return np.sqrt(max(p * (1 - p), 1e-12) / self.n_electrons)

    @property
    def transmission(self):
        return self.n_transmitted / self.n_electrons

    def depth_percentile_nm(self, q=95):
        return float(np.percentile(self.max_depth_nm, q))

    def bse_radius_nm(self, q=50):
        """Radius (about beam axis) containing fraction q% of BSE exit points."""
        if len(self.bse_exit_xy_nm) == 0:
            return 0.0
        r = np.hypot(self.bse_exit_xy_nm[:, 0], self.bse_exit_xy_nm[:, 1])
        return float(np.percentile(r, q))

    def bse_depth_nm(self, q=50):
        """Information depth: q% of BSEs never went deeper than this."""
        if len(self.bse_max_depth_nm) == 0:
            return 0.0
        return float(np.percentile(self.bse_max_depth_nm, q))


class _LayerData:
    """Pre-computed per-layer constants for fast transport."""

    def __init__(self, layer: Layer, model: PhysicsModel):
        m = layer.material
        self.Z = m.Z
        self.A = m.A
        self.w = m.w
        self.rho = m.density * model.density_scale
        self.N = N_A * self.rho * self.w / self.A                  # atoms/cm^3
        self.J = mean_ionization_energy_keV(self.Z, model.J_model) * model.J_scale
        self.k = 0.731 + 0.0688 * np.log10(self.Z)
        self.zw = self.w * self.Z / self.A
        self.symbols = m.symbols


def _sigma_elastic(Z, E, screening_scale=1.0):
    """Screened-Rutherford total cross section (cm^2) and screening parameter alpha.
    Z: (nel,), E: (n,) -> arrays (n, nel)."""
    E = E[:, None]
    alpha = screening_scale * 3.4e-3 * Z[None, :] ** 0.67 / E
    sig = (5.21e-21 * (Z[None, :] ** 2) / E ** 2 * 4 * np.pi / (alpha * (1 + alpha))
           * ((E + 511.0) / (E + 1024.0)) ** 2)
    return sig, alpha


def _stopping(ld: _LayerData, E, model: PhysicsModel):
    """|dE/ds| keV/cm for electrons of energy E (n,) in layer ld."""
    Ec = E[:, None]
    if model.stopping == "joy_luo":
        arg = 1.166 * (Ec + ld.k[None, :] * ld.J[None, :]) / ld.J[None, :]
    else:  # bethe
        arg = np.maximum(1.166 * Ec / ld.J[None, :], 1.0 + 1e-3)
    return 78500.0 * ld.rho / E * np.sum(ld.zw[None, :] * np.log(arg), axis=1)


def _q_K(E, Ec):
    """Bethe K-shell ionization cross section (cm^2); zero below edge."""
    U = E / Ec
    q = np.where(U > 1.0, 6.51e-20 * 2 * 0.35 * np.log(np.maximum(U, 1.0)) / (U * Ec ** 2), 0.0)
    return q


def _fluorescence_yield_K(Z):
    """Approximate K fluorescence yield, omega = Z^4 / (Z^4 + 1e6)  (Burhop-type fit)."""
    return Z ** 4 / (Z ** 4 + 1.0e6)


def simulate(layers, E0_keV, n_electrons=2000, tilt_deg=0.0, model: PhysicsModel | None = None,
             E_min_keV=None, n_traj=40, seed=None, xray_elements=(), dep_extent_nm=None,
             nbins=80, max_steps=200000, inclusion=None, track_events=False):
    """Run the Monte Carlo simulation.

    Parameters
    ----------
    layers : list[Layer]   stack from the surface downward.
    E0_keV : beam energy.
    tilt_deg : specimen tilt (beam direction rotated in the x-z plane).
    xray_elements : element symbols whose K-shell ionizations are tallied (EDS extension).
    inclusion : optional (Material, radius_nm, height_nm) – a cylindrical feature of another material
        set into the top layer, centred on the beam axis, flush with the surface (as in CASINO-type
        shape geometries). Steps near it are limited to radius/5 so crossings are resolved.
    track_events : record the position and 1 - cos(theta) of every elastic event of backscattered
        electrons (used for the feature-contrast estimate in the planner).
    """
    model = model or PhysicsModel()
    rng = np.random.default_rng(seed)
    if E_min_keV is None:
        E_min_keV = min(0.5, 0.1 * E0_keV)

    lds = [_LayerData(L, model) for L in layers]
    n_base = len(lds)
    if inclusion is not None:
        inc_mat, inc_R_nm, inc_H_nm = inclusion
        lds.append(_LayerData(Layer(inc_mat, inc_H_nm), model))
        inc_R, inc_H = inc_R_nm * 1e-7, inc_H_nm * 1e-7
    ev_i, ev_p, ev_w = [], [], []
    thick_cm = np.array([L.thickness_nm for L in layers], float) * 1e-7
    bounds = np.concatenate([[0.0], np.cumsum(thick_cm)])  # z of interfaces (cm)
    z_bottom = bounds[-1]

    n = int(n_electrons)
    E = np.full(n, float(E0_keV))
    t = np.radians(tilt_deg)
    pos = np.zeros((n, 3))
    d = np.tile([np.sin(t), 0.0, np.cos(t)], (n, 1))
    maxz = np.zeros(n)
    alive = np.ones(n, bool)
    status = np.zeros(n, np.int8)  # 0 absorbed, 1 BSE, 2 transmitted
    E_exit = np.zeros(n)
    exit_xy = np.zeros((n, 2))

    # Energy-deposition histogram extent (scaled to the Kanaya-Okayama range of the top layer)
    if dep_extent_nm is None:
        from .analytical import kanaya_okayama_range_um
        R = min(kanaya_okayama_range_um(L.material, E0_keV) for L in layers) * 1e3
        R_top = kanaya_okayama_range_um(layers[0].material, E0_keV) * 1e3
        dep_extent_nm = 1.2 * max(R_top, R)
    x_edges = np.linspace(-dep_extent_nm, dep_extent_nm, nbins + 1)
    z_edges = np.linspace(0, 1.5 * dep_extent_nm, nbins + 1)
    dep = np.zeros((nbins, nbins))
    layer_dep = np.zeros(len(layers) + 1)

    # X-ray tally setup: (layer index, element index in layer, Ec, omega, line idx)
    lines, xr = [], []
    for sym in xray_elements:
        Ec = ELEMENTS[sym][3]
        if Ec is None or Ec >= E0_keV:
            continue
        li = len(lines)
        lines.append(f"{sym} K")
        for j, ld in enumerate(lds):
            if sym in ld.symbols:
                k = ld.symbols.index(sym)
                xr.append((j, k, Ec, _fluorescence_yield_K(ELEMENTS[sym][0]), li))
    xz_edges = np.linspace(0, 1.2 * dep_extent_nm, 121)
    phi = np.zeros((len(lines), 120))

    n_traj = min(n_traj, n)
    traj = [[pos[i].copy()] for i in range(n_traj)]

    step = 0
    while alive.any() and step < max_steps:
        step += 1
        idx = np.nonzero(alive)[0]
        z = pos[idx, 2]
        lay_b = np.clip(np.searchsorted(bounds, z, side="right") - 1, 0, n_base - 1)
        lay = lay_b.copy()
        if inclusion is not None:
            rr = np.hypot(pos[idx, 0], pos[idx, 1])
            lay = np.where((rr < inc_R) & (z < inc_H), n_base, lay_b)
        Ei = E[idx]
        s = np.empty(idx.size)
        lam = np.empty(idx.size)
        S = np.empty(idx.size)
        choose_alpha = np.empty(idx.size)
        R1 = rng.random(idx.size)
        R2 = rng.random(idx.size)
        for j in np.unique(lay):
            m = lay == j
            ld = lds[j]
            sig, alpha = _sigma_elastic(ld.Z, Ei[m], model.screening_scale)
            Ns = sig * ld.N[None, :]
            tot = Ns.sum(axis=1)
            lam[m] = 1.0 / tot
            S[m] = _stopping(ld, Ei[m], model)
            # choose scattering element
            cdf = np.cumsum(Ns, axis=1) / tot[:, None]
            k = (R2[m][:, None] > cdf).sum(axis=1)
            k = np.minimum(k, len(ld.Z) - 1)
            choose_alpha[m] = alpha[np.arange(alpha.shape[0]), k]
        s = -lam * np.log(rng.random(idx.size))
        # distance to the layer boundary along the current direction
        dz = d[idx, 2]
        top = bounds[lay_b]
        bot = bounds[lay_b + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = np.where(dz > 0, (bot - z) / dz, np.where(dz < 0, (top - z) / dz, np.inf))
        crossed = dist < s
        capped = np.zeros(idx.size, bool)
        if inclusion is not None:      # resolve the inclusion boundary with short (non-scattering) steps
            near = (rr < 2 * inc_R) & (z < inc_H + inc_R)
            capped = near & (s > inc_R / CAPDIV) & ~crossed
            s = np.where(capped, inc_R / CAPDIV, s)
        s_eff = np.where(crossed, dist + 1e-12, s)
        dE = np.minimum(S * s_eff, Ei)
        mid = pos[idx] + 0.5 * s_eff[:, None] * d[idx]

        # tallies: energy deposition (projected on x-z plane, in nm)
        hx = mid[:, 0] * 1e7
        hz = mid[:, 2] * 1e7
        H, _, _ = np.histogram2d(hx, hz, bins=[x_edges, z_edges], weights=dE)
        dep += H
        np.add.at(layer_dep, lay, dE)
        # X-ray ionizations along the step
        for (j, k, Ec, om, li) in xr:
            m = lay == j
            if not m.any():
                continue
            ld = lds[j]
            Emid = Ei[m] - 0.5 * dE[m]
            nion = ld.N[k] * _q_K(Emid, Ec) * s_eff[m] * om
            h, _ = np.histogram(hz[m], bins=xz_edges, weights=nion)
            phi[li] += h

        pos[idx] += s_eff[:, None] * d[idx]
        E[idx] = Ei - dE
        maxz[idx] = np.maximum(maxz[idx], pos[idx, 2])

        # boundary events
        out_top = pos[idx, 2] <= 0
        out_bot = np.isfinite(z_bottom) & (pos[idx, 2] >= z_bottom)
        low = E[idx] <= E_min_keV
        # elastic scattering for electrons that did not just cross a boundary
        sc = ~crossed & ~capped & ~out_top & ~out_bot & ~low
        if sc.any():
            a = choose_alpha[sc]
            R = R1[sc]
            cphi = 1.0 - 2.0 * a * R / (1.0 + a - R)
            cphi = np.clip(cphi, -1.0, 1.0)
            sphi = np.sqrt(1 - cphi ** 2)
            psi = 2 * np.pi * rng.random(sc.sum())
            ii = idx[sc]
            u, v, w = d[ii, 0], d[ii, 1], d[ii, 2]
            sq = np.sqrt(np.maximum(1 - w ** 2, 1e-12))
            cps, sps = np.cos(psi), np.sin(psi)
            nu = sphi * (u * w * cps - v * sps) / sq + u * cphi
            nv = sphi * (v * w * cps + u * sps) / sq + v * cphi
            nw = -sphi * cps * sq + w * cphi
            polar = np.abs(w) > 0.99999
            nu = np.where(polar, sphi * cps, nu)
            nv = np.where(polar, sphi * sps, nv)
            nw = np.where(polar, np.sign(w) * cphi, nw)
            nrm = np.sqrt(nu ** 2 + nv ** 2 + nw ** 2)
            d[ii] = np.stack([nu, nv, nw], axis=1) / nrm[:, None]
            if track_events:
                ev_i.append(ii.copy())
                ev_p.append(pos[ii].copy())
                ev_w.append(1.0 - cphi)

        for i_t in range(n_traj):
            if alive[i_t]:
                traj[i_t].append(pos[i_t].copy())

        bse = idx[out_top]
        status[bse] = 1
        E_exit[bse] = E[bse]
        exit_xy[bse] = pos[bse, :2]
        tr = idx[out_bot & ~out_top]
        status[tr] = 2
        alive[idx[out_top | out_bot | low]] = False

    bse_mask = status == 1
    ev_xyz = ev_wt = None
    if track_events and ev_i:
        ei = np.concatenate(ev_i)
        keep = status[ei] == 1
        ev_xyz = np.concatenate(ev_p)[keep] * 1e7
        ev_wt = np.concatenate(ev_w)[keep]
    return MCResult(
        E0_keV=float(E0_keV), n_electrons=n,
        n_backscattered=int(bse_mask.sum()), n_transmitted=int((status == 2).sum()),
        bse_energies_keV=E_exit[bse_mask], bse_exit_xy_nm=exit_xy[bse_mask] * 1e7,
        bse_max_depth_nm=maxz[bse_mask] * 1e7, max_depth_nm=maxz * 1e7,
        trajectories=[np.array(tr_) * 1e7 for tr_ in traj], dep_hist=dep / n,
        dep_x_edges_nm=x_edges, dep_z_edges_nm=z_edges,
        xray_lines=lines, xray_phi_z=phi / n if lines else None,
        xray_z_edges_nm=xz_edges if lines else None,
        xray_total=phi.sum(axis=1) / n if lines else None,
        layer_energy_keV=layer_dep[:n_base] / n,
        bse_event_xyz_nm=ev_xyz, bse_event_w=ev_wt,
    )


def bulk(material: Material, E0_keV, **kw):
    """Convenience wrapper for a semi-infinite single-material target."""
    return simulate([Layer(material, np.inf)], E0_keV, **kw)
