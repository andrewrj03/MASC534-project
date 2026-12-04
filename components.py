"""Physics models for each component of the SEM / FIB-SEM column (used by the 'SEM column' tab).

Every function is a closed-form model from the cited literature; numbers marked "typical" are
representative instrument parameters the user can change in the app.

References (see README): Reimer, *Scanning Electron Microscopy*, 2nd ed. (Springer 1998);
Goldstein et al. (2018); Hawkes & Kasper, *Principles of Electron Optics* (1989);
Utke, Hoffmann & Melngailis, J. Vac. Sci. Technol. B 26, 1197 (2008); Danilatos, Adv. Electron.
Electron Phys. 71, 109 (1988); Chung & Everhart, J. Appl. Phys. 45, 707 (1974).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- constants (SI, CODATA)
E = 1.602176634e-19        # C
ME = 9.1093837e-31         # kg
C0 = 2.99792458e8          # m/s
KB = 1.380649e-23          # J/K
KB_EV = 8.617333e-5        # eV/K
H = 6.62607015e-34         # J s
MU0 = 1.25663706e-6        # T m/A
EPS0 = 8.8541878e-12       # F/m
MEC2_EV = 510998.95        # eV
A0_RICHARDSON = 1.20173e6  # A m^-2 K^-2


# ============================================================== 1. electron gun
def richardson_J(T_K, W_eV, lambda_R=0.5):
    """Thermionic emission current density (A/m^2), Richardson-Dushman:
    J = lambda_R A0 T^2 exp(-W / kT)."""
    T = np.asarray(T_K, float)
    return lambda_R * A0_RICHARDSON * T ** 2 * np.exp(-W_eV / (KB_EV * T))


def schottky_lowering_eV(F_V_per_m):
    """Barrier lowering by an applied field (Schottky effect): dW = sqrt(e F / (4 pi eps0)) [eV]."""
    return np.sqrt(E * np.asarray(F_V_per_m, float) / (4 * np.pi * EPS0))


def fowler_nordheim_J(F_V_per_m, W_eV):
    """Cold field emission current density (A/m^2), elementary Fowler-Nordheim form:
    J = (a F^2 / W) exp(-b W^1.5 / F), a = 1.541e-6 A eV V^-2, b = 6.831e9 eV^-1.5 V/m."""
    F = np.asarray(F_V_per_m, float)
    return 1.541434e-6 * F ** 2 / W_eV * np.exp(-6.830890e9 * W_eV ** 1.5 / F)


def langmuir_brightness(J_A_m2, V_acc, T_K):
    """Maximum (Langmuir) axial brightness B = J (1 + eV/kT)/pi  [A m^-2 sr^-1]."""
    return J_A_m2 * (1 + V_acc / (KB_EV * T_K)) / np.pi


def thermal_energy_spread_eV(T_K):
    """FWHM of the Maxwell-Boltzmann total-energy distribution of emitted electrons ~ 2.45 kT."""
    return 2.45 * KB_EV * np.asarray(T_K, float)


GUNS = {  # typical values: Goldstein et al. (2018) Table 2.1; Reimer (1998) Ch. 2. B20 = brightness at 20 kV, taken from
    # the same reduced brightness as optics.SOURCES (used by the planner) so every page uses one number per source:
    # B20 = B_r x 20 kV with B_r = 4e4 (W), 4e5 (LaB6), 1e8 (Schottky; measured max 2e8, van Veen et al. 2001),
    # 1e9 (cold FEG) A m^-2 sr^-1 V^-1.
    "Tungsten hairpin (thermionic)": dict(T=2700, W=4.5, lam=0.5, src_um=50.0, dE=1.5, B20=8e8, life="~100 h", vac="1e-3 Pa"),
    "LaB6 (thermionic)": dict(T=1800, W=2.4, lam=0.24, src_um=10.0, dE=1.0, B20=8e9, life="~1000 h", vac="1e-5 Pa"),
    "Schottky FEG (ZrO/W)": dict(T=1800, W=2.8, lam=0.5, src_um=0.02, dE=0.7, B20=2e12, life=">5000 h", vac="1e-7 Pa"),
    "Cold FEG (W 310)": dict(T=300, W=4.5, lam=None, src_um=0.005, dE=0.3, B20=2e13, life=">5000 h", vac="1e-8 Pa"),
}


# ============================================================== 2. anode / acceleration
def relativistic(V_acc):
    """Return gamma, v/c, wavelength (nm), relativistically corrected potential V* (V)."""
    V = np.asarray(V_acc, float)
    gamma = 1 + V / MEC2_EV
    beta = np.sqrt(1 - 1 / gamma ** 2)
    Vstar = V * (1 + V / (2 * MEC2_EV))
    lam = H / np.sqrt(2 * ME * E * Vstar) * 1e9
    return gamma, beta, lam, Vstar


def nonrel_beta(V_acc):
    return np.sqrt(2 * E * np.asarray(V_acc, float) / ME) / C0


# ============================================================== 3-4, 8. magnetic lenses
def glaser_lens(NI_At, a_m, V_acc):
    """Magnetic lens with Glaser's bell-shaped field B(z) = B0 / (1 + (z/a)^2).

    Ampere's law fixes B0 = mu0 NI / (pi a). Lens strength k^2 = e B0^2 a^2 / (8 m V*).
    Exact (Glaser) projective focal length  f = a / sin(pi / omega),  omega = sqrt(1 + k^2).
    Weak-lens (thin-lens) limit           1/f = e/(8 m V*) Int B^2 dz = e mu0^2 (NI)^2 / (16 pi m a V*).
    Larmor image rotation                  theta = sqrt(e / (8 m V*)) Int B dz = sqrt(e/(8 m V*)) mu0 NI.
    """
    _, _, _, Vs = relativistic(V_acc)
    B0 = MU0 * NI_At / (np.pi * a_m)
    k2 = E * B0 ** 2 * a_m ** 2 / (8 * ME * Vs)
    omega = np.sqrt(1 + k2)
    f_exact = a_m / np.sin(np.pi / omega) if omega > 1 else np.inf
    f_weak = 1.0 / (E * MU0 ** 2 * NI_At ** 2 / (16 * np.pi * ME * a_m * Vs))
    rot = np.sqrt(E / (8 * ME * Vs)) * MU0 * NI_At
    return dict(B0_T=B0, k2=k2, f_exact_m=f_exact, f_weak_m=f_weak, rotation_deg=np.degrees(rot))


def thin_lens_image(u, f):
    """Object distance u, focal length f -> image distance v and magnification M = v/u (real image)."""
    if u <= f:
        return np.inf, np.inf
    v = 1 / (1 / f - 1 / u)
    return v, v / u


def condenser_system(d_src_m, f1, f2, z_src=0.0, z1=0.10, z2=0.20, z_obj=0.30, f_obj=0.008, WD=0.008):
    """Three-lens column (C1, C2, objective) traced with thin-lens imaging.
    Returns crossover positions and the final demagnified source size at the specimen."""
    v1, M1 = thin_lens_image(z1 - z_src, f1)
    c1 = z1 + v1
    v2, M2 = thin_lens_image(z2 - c1, f2) if c1 < z2 else (np.inf, np.inf)
    c2 = z2 + v2
    u3 = z_obj - c2
    # objective images the C2 crossover onto the specimen plane at WD below the objective
    M3 = WD / u3 if u3 > 0 else np.inf
    Mtot = M1 * M2 * M3
    return dict(c1=c1, c2=c2, M1=M1, M2=M2, M3=M3, M=Mtot, d_probe_m=d_src_m * Mtot,
                z=(z_src, z1, z2, z_obj, z_obj + WD))


def probe_current_A(B_A_m2sr, d_m, alpha_rad):
    """Brightness conservation: I = B (pi d / 2)^2 (pi alpha^2) = (pi^2/4) B d^2 alpha^2."""
    return (np.pi ** 2 / 4) * B_A_m2sr * d_m ** 2 * alpha_rad ** 2


# ============================================================== 5. aperture
def aperture_alpha(r_ap_m, distance_m):
    return r_ap_m / distance_m


def depth_of_field_m(blur_m, alpha_rad):
    """Range of focus over which the beam stays within a blur disc of diameter blur: D = blur / alpha."""
    return blur_m / alpha_rad


# ============================================================== 6. stigmator
def astigmatic_probe(d0_nm, A_lens_nm, phi_lens_deg, sx_nm, sy_nm, alpha_rad, defocus_nm=0.0):
    """Geometric-optics model of two-fold (axial) astigmatism (Reimer 1998 Sec. 2.3; Williams & Carter 2009
    Sec. 6.6; notation A1 of Hawkes & Kasper 1989).

    The lens astigmatism is the 2-vector A = dF (cos 2phi, sin 2phi) (period 180 deg); the stigmator adds an
    opposing quadrupole S = (s_x, s_y). The residual dF_res = |A - S| splits the focus into two perpendicular line
    foci separated by dF_res along the axis. Rays with semi-angle alpha in the two principal planes focus at
    z = -dF_res/2 and z = +dF_res/2 about the circle of least confusion (z = 0), so at defocus z the spot is an ellipse
    with diameters  d_u = 2 alpha |z + dF_res/2|  and  d_v = 2 alpha |z - dF_res/2|.
    At z = 0 it is round with diameter alpha * dF_res (the circle of least confusion); at a line focus its length
    is 2 alpha dF_res, i.e. radius r = alpha dF (Williams & Carter). Each axis is added in quadrature to the
    stigmated probe d0. Returns (d_major_nm, d_minor_nm, axis_angle_deg, dF_res_nm)."""
    ax = A_lens_nm * np.cos(2 * np.radians(phi_lens_deg)) - sx_nm
    ay = A_lens_nm * np.sin(2 * np.radians(phi_lens_deg)) - sy_nm
    dF = float(np.hypot(ax, ay))
    ang = 0.5 * np.degrees(np.arctan2(ay, ax))
    du = 2 * alpha_rad * abs(defocus_nm + dF / 2)
    dv = 2 * alpha_rad * abs(defocus_nm - dF / 2)
    d_u, d_v = np.hypot(d0_nm, du), np.hypot(d0_nm, dv)
    if d_v > d_u:                       # report the long axis first; it lies 90 deg from the u axis
        return float(d_v), float(d_u), float(ang + 90.0), dF
    return float(d_u), float(d_v), float(ang), dF


def anisotropic_blur(img, sig_major_px, sig_minor_px, angle_deg):
    """Blur an image with an elliptical Gaussian (FFT convolution)."""
    ny, nx = img.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    t = np.radians(angle_deg)
    ku = kx * np.cos(t) + ky * np.sin(t)
    kv = -kx * np.sin(t) + ky * np.cos(t)
    G = np.exp(-2 * np.pi ** 2 * ((sig_major_px * ku) ** 2 + (sig_minor_px * kv) ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * G))


def test_specimen(n=192, seed=3):
    """'Gold-on-carbon' style resolution test pattern: random bright particles of mixed size."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    img = np.zeros((n, n))
    for _ in range(140):
        cx, cy, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(1.0, 5.0)
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2] = 1.0
    return img


# ============================================================== 7. scan coils
def scan_deflection(fov_m, WD_m, V_acc, pivot_above_m=0.02):
    """Half-angle theta to cover a field of view FOV at the specimen when the beam pivots a distance
    L = WD + pivot_above above it: tan(theta) = FOV / (2 L).
    Deflection by a uniform field B over length l:  sin(theta) = e B l / p  (p relativistic momentum)."""
    L = WD_m + pivot_above_m
    theta = np.arctan(fov_m / (2 * L))
    gamma, beta, _, _ = relativistic(V_acc)
    p = gamma * ME * beta * C0
    Bl = np.sin(theta) * p / E
    return theta, Bl


def magnification(fov_m, display_m=0.127):
    """SEM magnification M = (display width) / (scanned width); 127 mm is the legacy Polaroid convention."""
    return display_m / fov_m


# ============================================================== 9. ETD / SE detection
def se_energy_spectrum(E_eV, phi_eV):
    """Chung-Everhart SE energy distribution dN/dE ∝ E / (E + phi)^4, peak at E = phi/3. Normalised."""
    E_ = np.asarray(E_eV, float)
    s = E_ / (E_ + phi_eV) ** 4
    return s / np.trapezoid(s, E_)


def se_fraction_below(Emax_eV, phi_eV):
    """Closed-form CDF of the Chung-Everhart distribution: F(E) = E^2 (E + 3 phi) / (E + phi)^3."""
    E_ = np.asarray(Emax_eV, float)
    return E_ ** 2 * (E_ + 3 * phi_eV) / (E_ + phi_eV) ** 3


def etd_chain(V_scint_V, pair_eV=3.6, radiative_frac=0.02, light_guide_T=0.5, QE=0.2, dynode_delta=4.0,
              n_dynodes=10):
    """Everhart-Thornley signal chain per collected SE, following MASC 534 Lec 16:
      1. +200-300 V collector grid guides the SE in; the +10 kV scintillator accelerates it to e V_sc.
      2. In the scintillator it makes  n_eh = e V_sc / E_pair  electron-hole pairs (10 keV / 3.6 eV ~ 3000).
      3. Only 1-3 % recombine radiatively ->  photons = n_eh * f_rad  (~30-100 photons).
      4. Light guide (T) + photocathode (QE) -> photoelectrons n_pe; PMT dynodes give G = delta^N (~10^6).
    Poisson cascade noise: DQE = (1 - e^-n_pe) / (1 + (1/n_pe) * delta/(delta-1))."""
    n_eh = V_scint_V / pair_eV
    photons = n_eh * radiative_frac
    n_pe = photons * light_guide_T * QE
    G = dynode_delta ** n_dynodes
    dqe = 1 / (1 + (1 / max(n_pe, 1e-9)) * dynode_delta / (dynode_delta - 1))
    p_zero = np.exp(-n_pe)
    return dict(n_eh=n_eh, photons=photons, n_pe=n_pe, gain=G, charge_per_SE=n_pe * G,
                DQE=dqe * (1 - p_zero), p_lost=p_zero)


# ============================================================== 11. BSE detector
def cosine_fraction(theta1, theta2):
    """Fraction of a Lambertian (cos theta) emitter between polar angles theta1 < theta2:
    sin^2(theta2) - sin^2(theta1)."""
    return np.sin(theta2) ** 2 - np.sin(theta1) ** 2


def bse_diode_signal(E_bse_keV, E_dead_keV=1.0, w_eh_eV=3.6):
    """Electron-hole pairs per BSE in a Si diode: (E - E_dead) / 3.6 eV  (zero below the dead-layer loss)."""
    E_ = np.asarray(E_bse_keV, float)
    return np.where(E_ > E_dead_keV, (E_ - E_dead_keV) * 1e3 / w_eh_eV, 0.0)


# ============================================================== 13. EDS
def line_energy_keV(Z):
    """Principal emission line used for display:
    Z <= 35: K-alpha by Moseley's law  E = 10.2 eV (Z-1)^2;  Z > 35: L-alpha  E ≈ 1.89 eV (Z-7.4)^2
    (empirical Moseley-type fit, ±2 % for Mo-Au)."""
    Z = int(Z)
    if Z <= 35:
        return "Kα", 10.2e-3 * (Z - 1) ** 2
    return "Lα", 1.89e-3 * (Z - 7.4) ** 2


def eds_fwhm_eV(E_keV, noise_eV=50.0, fano=0.115, w_eV=3.76):
    """SDD energy resolution: FWHM = sqrt(noise^2 + 2.355^2 F w E). With noise = 50 eV gives
    ~129 eV at Mn K-alpha (5.899 keV), the standard specification."""
    return np.sqrt(noise_eV ** 2 + 2.355 ** 2 * fano * w_eV * np.asarray(E_keV, float) * 1e3)


def _omega(Z, nm):
    return Z ** 4 / (Z ** 4 + 1e6) if nm == "Kα" else 0.3


def eds_spectrum(composition_Z_w, E0_keV, live_s=60.0, rate_cps=20000, seed=0, nbins=1000, Emax=None,
                 pb_ref=100.0):
    """Synthetic EDS spectrum.
    Continuum (Kramers):  N(E) ∝ Zbar (E0 - E) / E.
    Line area:            A ∝ w omega (U - 1)^1.67  (Green-Cosslett overvoltage law), U = E0 / E_edge.
    Line shape:           Gaussian, FWHM from eds_fwhm_eV (Fano statistics + electronic noise).
    Calibration:          pure Cu K-alpha at 20 kV has peak/background = pb_ref (typical ~100).
    Window/absorption:    empirical roll-off 1 - exp(-(E/0.6 keV)^3) applied to everything.
    Counts:               Poisson, total = rate x live time."""
    rng = np.random.default_rng(seed)
    Emax = Emax or E0_keV
    Eg = np.linspace(0.1, Emax, nbins)
    Zbar = sum(Z * w for Z, w in composition_Z_w)

    def cont(Ek, Zb, E0):
        return np.clip(Zb * (E0 - Ek) / Ek, 0, None)

    # calibration constant from the Cu reference
    _, ECu = line_energy_keV(29)
    sCu = eds_fwhm_eV(ECu) / 2355
    UCu = 20.0 / (ECu * 1.13)
    k = pb_ref * cont(ECu, 29, 20.0) * np.sqrt(2 * np.pi) * sCu / (_omega(29, "Kα") * (UCu - 1) ** 1.67)

    spec = cont(Eg, Zbar, E0_keV)
    lines = []
    for Z, w in composition_Z_w:
        nm, El = line_energy_keV(Z)
        Ec = El * (1.13 if nm == "Kα" else 1.16)   # edge ~13-16 % above the line (approximation)
        U = E0_keV / Ec
        if U <= 1.0 or El > Emax:
            continue
        area = k * w * _omega(Z, nm) * (U - 1) ** 1.67
        sig = eds_fwhm_eV(El) / 2355
        spec = spec + area / (np.sqrt(2 * np.pi) * sig) * np.exp(-0.5 * ((Eg - El) / sig) ** 2)
        lines.append((Z, nm, El, U))
    spec = spec * (1 - np.exp(-(Eg / 0.6) ** 3))
    spec = spec / spec.sum() * rate_cps * live_s
    return Eg, rng.poisson(spec).astype(float), lines


# ============================================================== 14. EBSD
def bragg_angles(a_nm, V_acc, structure="fcc", hkl_max=4):
    """Bragg angles 2 d sin(theta) = lambda for allowed reflections (kinematic structure-factor rules)."""
    _, _, lam, _ = relativistic(V_acc)
    out = []
    seen = set()
    for h in range(hkl_max + 1):
        for k in range(h + 1):
            for l in range(k + 1):
                if h == k == l == 0:
                    continue
                s = h * h + k * k + l * l
                if s in seen:
                    continue
                if structure == "fcc" and not (h % 2 == k % 2 == l % 2):
                    continue
                if structure == "bcc" and (h + k + l) % 2:
                    continue
                if structure == "diamond":
                    if not (h % 2 == k % 2 == l % 2):
                        continue
                    if h % 2 == 0 and (h + k + l) % 4:
                        continue
                seen.add(s)
                d = a_nm / np.sqrt(s)
                th = np.arcsin(lam / (2 * d))
                out.append(((h, k, l), d, th))
    return sorted(out, key=lambda t: -t[1])


LATTICES = {"Al (fcc)": (0.40495, "fcc"), "Cu (fcc)": (0.36149, "fcc"), "Ni (fcc)": (0.35240, "fcc"),
            "Fe-α (bcc)": (0.28665, "bcc"), "W (bcc)": (0.31652, "bcc"), "Si (diamond)": (0.54310, "diamond")}


# ============================================================== 15. vacuum / gas scattering
def gas_mean_free_path_m(p_Pa, T_K=293.0, d_m=3.7e-10):
    """Kinetic mean free path of gas molecules: lambda = kT / (sqrt(2) pi d^2 p)  (N2: d = 0.37 nm)."""
    return KB * T_K / (np.sqrt(2) * np.pi * d_m ** 2 * np.asarray(p_Pa, float))


def monolayer_time_s(p_Pa):
    """Time to form one monolayer if every molecule sticks (MASC 534 Lec 6): monolayers per second
    ~ p[Torr] / 2.5e-6, i.e. ~2.5 s at 1e-6 Torr (the '1 monolayer per second' rule of thumb), from the
    impingement flux phi = p / sqrt(2 pi m k T)."""
    return 2.5e-6 / (np.asarray(p_Pa, float) / 133.322)


def electron_gas_scattering(p_Pa, L_m, E0_keV, Z_gas=7, atoms_per_molecule=2, T_K=293.0):
    """Mean number of electron scattering events across a gas path L:
    m = sigma_T p L / (k T), sigma_T = n_atoms x screened-Rutherford cross section (same as the MC engine).
    Unscattered fraction exp(-m). Skirt radius (Danilatos 1988): R_s = (364 Z / E)(p/T)^0.5 L^1.5  [SI, E in eV]."""
    alpha = 3.4e-3 * Z_gas ** 0.67 / E0_keV
    sig_cm2 = 5.21e-21 * Z_gas ** 2 / E0_keV ** 2 * 4 * np.pi / (alpha * (1 + alpha)) * \
        ((E0_keV + 511) / (E0_keV + 1024)) ** 2
    sigma = atoms_per_molecule * sig_cm2 * 1e-4
    m = sigma * np.asarray(p_Pa, float) * L_m / (KB * T_K)
    Rs = 364 * Z_gas / (E0_keV * 1e3) * np.sqrt(np.asarray(p_Pa, float) / T_K) * L_m ** 1.5
    return dict(sigma_m2=sigma, m=m, unscattered=np.exp(-m), skirt_m=Rs)


# ============================================================== 16. FIB
def fib_mill_time_s(volume_m3, I_A, sputter_yield, atom_density_m3, redeposition=0.0):
    """t = N_atoms / (Y (1 - f_redep) I/e)."""
    return volume_m3 * atom_density_m3 / (sputter_yield * (1 - redeposition) * I_A / E)


def ion_vs_electron(V_acc, m_ion_amu=69.723):
    m_ion = m_ion_amu * 1.66053907e-27
    v_ion = np.sqrt(2 * E * V_acc / m_ion)
    lam_ion = H / np.sqrt(2 * m_ion * E * V_acc) * 1e9
    _, beta, lam_e, _ = relativistic(V_acc)
    return dict(v_ion=v_ion, v_e=beta * C0, lam_ion_nm=lam_ion, lam_e_nm=lam_e)


# ============================================================== 17. gas injection (FEBID)
def hertz_knudsen_flux(p_Pa, M_g_mol, T_K=300.0):
    """Molecular impingement flux J = p / sqrt(2 pi m k T)  [molecules m^-2 s^-1]."""
    m = M_g_mol * 1e-3 / 6.02214076e23
    return np.asarray(p_Pa, float) / np.sqrt(2 * np.pi * m * KB * T_K)


def febid_rate(J_gas, J_e, sigma_m2=2e-20, s=1.0, n0_m2=2e18, tau_s=1e-3, V_m3=5e-29):
    """Steady-state precursor coverage (Utke et al. 2008):
    n = s J n0 / (s J + n0/tau + sigma f n0),  growth rate R = V sigma f n  [m/s].
    Regime: electron-limited if sigma f << s J / n0, precursor-limited if sigma f >> s J / n0."""
    n = s * J_gas * n0_m2 / (s * J_gas + n0_m2 / tau_s + sigma_m2 * J_e * n0_m2)
    R = V_m3 * sigma_m2 * J_e * n
    ratio = sigma_m2 * J_e / (s * J_gas / n0_m2 + 1 / tau_s)
    return dict(coverage=n / n0_m2, rate_m_s=R, depletion=ratio)


# ============================================================== 18. manipulator
def thermal_drift_m(alpha_per_K, L_m, dT_K):
    """Thermal expansion of a mechanical path: dL = alpha L dT."""
    return alpha_per_K * L_m * dT_K
