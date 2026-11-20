"""SEM-Twin: interactive physics-based SEM digital twin.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from semtwin.materials import get_material, material_names, nial
from semtwin.montecarlo import simulate, Layer, PhysicsModel
from semtwin.analytical import (kanaya_okayama_range_um, eta_compound, se_yield, eta_hunger_kuchler,
                                anderson_hasler_xray_range_um)
from semtwin.optics import SOURCES, optimal_probe
from semtwin.detection import DETECTORS, E_CHARGE
from semtwin.planner import recommend, evaluate, mc_summary
from semtwin.imaging import default_phantom, render
from semtwin import uncertainty, thinfilm

st.set_page_config(page_title="SEM-Twin | USC MASC 534", layout="wide")
st.title("SEM-Twin: a validated Monte Carlo digital twin for SEM imaging")
st.caption("USC MASC 534 – Materials Characterization, Fall 2026 · Physics-based prediction of "
           "interaction volume, SE/BSE contrast, SNR and thin-film signals")

MATS = material_names()

tabs = st.tabs(["① SEM column (learn)", "② Interaction volume (MC)", "③ Imaging plan + simulated images",
                "④ Thin-film unknown (BSE + EDS)", "⑤ Validation & uncertainty"])


# ----------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def run_mc(layer_spec, E0, n, tilt, seed, stopping, J_model, xray):
    layers = [Layer(get_material(m) if not m.startswith("NiAl:") else nial(float(m[5:])), t)
              for m, t in layer_spec]
    r = simulate(layers, E0, n_electrons=n, tilt_deg=tilt, seed=seed,
                 model=PhysicsModel(stopping=stopping, J_model=J_model), xray_elements=xray, n_traj=60)
    return r


def column_figure(selected):
    fig, ax = plt.subplots(figsize=(3.6, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 18)
    ax.axis("off")
    comps = {
        "Electron gun": (3.5, 15.6, 3, 1.6),
        "Condenser lens": (2.8, 12.8, 4.4, 1.0),
        "Aperture": (3.2, 11.6, 3.6, 0.35),
        "Scan coils": (3.2, 9.6, 3.6, 1.2),
        "Objective lens": (2.6, 7.4, 4.8, 1.3),
        "BSE detector": (3.0, 6.3, 4.0, 0.45),
        "Specimen": (2.5, 3.6, 5.0, 0.8),
        "SE detector (ETD)": (7.6, 4.6, 1.8, 1.4),
        "EDS detector": (0.2, 4.6, 1.8, 1.4),
    }
    ax.add_patch(Polygon([[5, 15.6], [4.7, 4.4], [5.3, 4.4]], color="#f4b400", alpha=0.6))
    for name, (x, y, w, h) in comps.items():
        on = name == selected
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc="#1f77b4" if on else "#d9d9d9", ec="k", lw=1.5 if on else 0.6))
        ax.text(x + w / 2, y + h / 2, name.replace(" (", "\n("), ha="center", va="center", fontsize=6.5,
                color="w" if on else "k")
    ax.add_patch(Rectangle((2.5, 2.8), 5, 0.8, fc="#bbbbbb"))
    return fig


COMPONENT_INFO = {
    "Electron gun": ("Emits electrons and accelerates them to E0. Source brightness B and energy spread ΔE "
                     "set the best achievable probe size for a given current.",
                     r"d_G=\frac{2}{\pi}\frac{1}{\alpha}\sqrt{\frac{I_p}{B}},\quad B\propto E_0",
                     "Tab ③ → probe size; Fig. 5"),
    "Condenser lens": ("Demagnifies the source; stronger excitation → smaller probe but less current.",
                       r"I_p = B\,\pi^2\alpha^2 d_G^2/4", "Tab ③ (probe current)"),
    "Aperture": ("Selects the convergence semi-angle α, trading aberrations (∝α³, ∝α) against "
                 "diffraction (∝1/α).",
                 r"d_p^2=d_G^2+(0.5C_s\alpha^3)^2+(C_c\alpha\Delta E/E_0)^2+(1.22\lambda/\alpha)^2",
                 "Eq. 8, Tab ③"),
    "Scan coils": ("Raster the probe; dwell time τ per pixel sets the number of electrons per pixel and "
                   "therefore the Poisson noise.",
                   r"n_{det}=\frac{I_p\tau}{e}\,\varepsilon,\qquad C>\frac{5}{\sqrt{n_{det}}}",
                   "Eqs. 9–10, Tab ③"),
    "Objective lens": ("Final focusing lens; its Cs and Cc dominate probe size at low kV.",
                       r"d_s=0.5C_s\alpha^3,\; d_c=C_c\alpha\frac{\Delta E}{E_0}", "Eq. 8"),
    "BSE detector": ("Annular solid-state diode above the sample; BSE yield η rises with mean Z → "
                     "compositional (Z) contrast. Inefficient below ~4 kV.",
                     r"\eta=\sum_i w_i\eta_i,\quad C=\frac{|\eta_2-\eta_1|}{\eta_{max}}",
                     "Eqs. 2–3, Tab ②/③"),
    "Specimen": ("Electrons scatter elastically (screened Rutherford) and lose energy continuously "
                 "(Joy–Luo Bethe law) inside the interaction volume.",
                 r"\lambda=\frac{1}{\sum_i N_i\sigma_i},\quad \frac{dE}{ds}=-78500\frac{\rho}{E}\sum_i\frac{w_iZ_i}{A_i}\ln\frac{1.166(E+kJ_i)}{J_i}",
                 "Tab ② (MC engine), Eqs. 1, 5"),
    "SE detector (ETD)": ("Collects low-energy (<50 eV) secondary electrons from a ~1–10 nm escape depth; "
                          "yield ∝ sec θ gives topographic contrast.",
                          r"\delta=\delta_{SE1}\sec\theta\,(1+\beta\eta)", "Eq. 6, Tab ③"),
    "EDS detector": ("Measures characteristic X-rays; generation depth set by the overvoltage "
                     "U = E/E_c. Used in Tab ④ to break the thickness/composition ambiguity.",
                     r"Q_K\propto\frac{\ln U}{U E_c^2},\quad k=\frac{I_{sample}}{I_{standard}}",
                     "Tab ④, Eq. 13"),
}

# ----------------------------------------------------------------------------- tab 1
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    with c2:
        sel = st.radio("Click a component", list(COMPONENT_INFO), horizontal=True)
        txt, eq, where = COMPONENT_INFO[sel]
        st.subheader(sel)
        st.write(txt)
        st.latex(eq)
        st.info(f"Quantitative model: {where}")
    with c1:
        st.pyplot(column_figure(sel), use_container_width=True)

# ----------------------------------------------------------------------------- tab 2
with tabs[1]:
    st.subheader("Monte Carlo interaction volume")
    c1, c2, c3 = st.columns(3)
    with c1:
        film_on = st.checkbox("Add a thin film on top", value=False)
        sub = st.selectbox("Substrate / bulk material", MATS, index=MATS.index("Si"))
        film = st.selectbox("Film material", MATS, index=MATS.index("Au"), disabled=not film_on)
        t_film = st.number_input("Film thickness (nm)", 1.0, 5000.0, 100.0, disabled=not film_on)
    with c2:
        E0 = st.slider("Beam energy E0 (keV)", 1.0, 30.0, 15.0, 0.5)
        tilt = st.slider("Specimen tilt (°)", 0, 70, 0)
        n = st.select_slider("Electrons simulated", [500, 1000, 2000, 4000, 8000], 2000)
    with c3:
        stopping = st.selectbox("Stopping power", ["joy_luo", "bethe"])
        J_model = st.selectbox("Mean ionization energy J", ["berger_seltzer", "bloch"])
        seed = st.number_input("Random seed", 0, 10 ** 6, 1)
    spec = ((film, float(t_film)), (sub, float("inf"))) if film_on else ((sub, float("inf")),)
    els = tuple(sorted({e for m, _ in spec for e in get_material(m).symbols}))
    with st.spinner("Tracking electrons…"):
        r = run_mc(spec, E0, n, tilt, int(seed), stopping, J_model, els)
    R = kanaya_okayama_range_um(get_material(sub), E0) * 1e3
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("η (BSE coefficient)", f"{r.eta:.3f} ± {r.eta_std:.3f}")
    m2.metric("95 % penetration depth", f"{r.depth_percentile_nm(95):.0f} nm")
    m3.metric("Kanaya–Okayama R (substrate)", f"{R:.0f} nm")
    m4.metric("BSE exit radius r50", f"{r.bse_radius_nm(50):.0f} nm")
    m5.metric("BSE info depth (50 %)", f"{r.bse_depth_nm(50):.0f} nm")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    lim = max(r.depth_percentile_nm(99), 1)
    for tr in r.trajectories:
        ax[0].plot(tr[:, 0], tr[:, 2], lw=0.4)
    if film_on:
        ax[0].axhline(t_film, color="k", lw=0.8, ls="--")
    ax[0].set_ylim(lim * 1.1, -0.05 * lim)
    ax[0].set_xlim(-lim * 0.75, lim * 0.75)
    ax[0].set_aspect("equal")
    ax[0].set_title("Trajectories (x–z)")
    ax[0].set_xlabel("x (nm)")
    ax[0].set_ylabel("depth (nm)")
    H = r.dep_hist.T
    ext = [r.dep_x_edges_nm[0], r.dep_x_edges_nm[-1], r.dep_z_edges_nm[-1], r.dep_z_edges_nm[0]]
    ax[1].imshow(np.log10(H + H.max() * 1e-4 + 1e-30), extent=ext, cmap="inferno", aspect="equal")
    ax[1].set_ylim(lim * 1.1, 0)
    ax[1].set_xlim(-lim * 0.75, lim * 0.75)
    ax[1].set_title("log10 energy deposited (keV/e⁻/bin)")
    if len(r.bse_energies_keV):
        ax[2].hist(r.bse_energies_keV / E0, bins=40, color="C0")
    ax[2].set_xlabel("BSE energy / E0")
    ax[2].set_ylabel("counts")
    ax[2].set_title("BSE energy spectrum")
    fig.tight_layout()
    st.pyplot(fig)
    if r.xray_lines:
        st.markdown("**X-ray generation depth distributions φ(z)** (generated, no absorption)")
        fig, ax = plt.subplots(figsize=(6, 2.8))
        zc = 0.5 * (r.xray_z_edges_nm[1:] + r.xray_z_edges_nm[:-1])
        for i, ln in enumerate(r.xray_lines):
            ax.plot(zc, r.xray_phi_z[i], label=ln)
        ax.set_xlabel("depth (nm)")
        ax.set_ylabel("ionizations / e⁻ / bin")
        ax.legend()
        st.pyplot(fig)
    with st.expander("Assumptions & limitations of this model"):
        st.markdown("""
* Screened-Rutherford elastic scattering: over-predicts η by ~5–12 % for Z > 30 (see tab ⑤); Mott cross
  sections would be needed for better high-Z / low-kV accuracy.
* Continuous slowing down (no discrete plasmon/ionization events, no SE cascade): unreliable below ~1–2 keV.
* Laterally infinite flat layers; amorphous (no channelling / crystallographic contrast).
* X-ray tally: generated K-shell ionizations only – no absorption, fluorescence or detector efficiency.
""")

# ----------------------------------------------------------------------------- tab 3
with tabs[2]:
    st.subheader("Acquisition planner → recommended conditions → simulated SE/BSE images")
    c1, c2, c3 = st.columns(3)
    with c1:
        phases = st.multiselect("Phases present (first = matrix)", MATS, default=["Al", "Cu"])
        feature = st.number_input("Smallest feature of interest (nm)", 2.0, 20000.0, 500.0)
        goal = st.radio("Research objective", ["composition", "topography"], horizontal=True)
    with c2:
        source = st.selectbox("Electron source", list(SOURCES), index=2)
        insulating = st.checkbox("Sample is electrically insulating")
        n_side = st.select_slider("Image size (pixels per side)", [256, 512, 1024, 2048], 1024)
        max_frame = st.number_input("Max acceptable frame time (s)", 1.0, 600.0, 60.0)
    with c3:
        min_slope = st.slider("Smallest surface slope to detect (°) – topography", 5, 60, 20)
    if not phases:
        st.warning("Select at least one phase.")
        phases = ["Si"]
    with st.spinner("Scanning beam energies with the MC engine…"):
        best, plans = recommend(phases, feature, goal, source, insulating, n_side, min_slope, max_frame)
    st.markdown("### Recommended starting conditions")
    a, b, c, d, e = st.columns(5)
    a.metric("Detector", best.detector.split(" (")[0])
    b.metric("Beam energy", f"{best.E0_keV:g} kV")
    c.metric("Probe current", f"{best.Ip_A * 1e9:.3g} nA")
    d.metric("Dwell / frame", f"{best.dwell_s * 1e6:.2g} µs / {best.frame_time_s:.1f} s")
    e.metric("Probe diameter", f"{best.probe_nm:.1f} nm")
    a, b, c, d, e = st.columns(5)
    a.metric("Feature contrast C", f"{best.contrast:.3f}")
    b.metric("Detected e⁻/pixel", f"{best.n_det_per_pixel:.0f}")
    c.metric("C·√n (Rose ≥ 5)", f"{best.cnr:.1f}")
    d.metric("Pixel size", f"{best.pixel_nm:.1f} nm")
    e.metric("95 % depth (matrix)", f"{best.depth95_nm[phases[0]]:.0f} nm")
    for w in best.warnings:
        st.warning(w)
    with st.expander("Why this recommendation? (all candidate beam energies)"):
        st.dataframe(pd.DataFrame(best.scan_table).round(4), use_container_width=True)
        st.markdown("Composition: C_feat = C_bulk × f, f = fraction of BSEs exiting within the feature "
                    "(from MC). Topography: lowest kV meeting probe ≤ feature/3 and Rose criterion.")

    st.markdown("### Compare with your own conditions")
    u1, u2, u3, u4 = st.columns(4)
    with u1:
        uE = st.slider("Your E0 (kV)", 1.0, 30.0, 20.0, 0.5)
    with u2:
        uDet = st.selectbox("Your detector", list(DETECTORS))
    with u3:
        uI = st.number_input("Your probe current (nA)", 0.001, 50.0, 1.0)
    with u4:
        uDw = st.number_input("Your dwell time (µs)", 0.05, 1000.0, 1.0)
    user = evaluate(phases, feature, goal, uE, source, uDet, uI * 1e-9, uDw * 1e-6, n_side,
                    min_slope, insulating, max_frame)
    comp = pd.DataFrame({
        "Recommended": [best.detector, best.E0_keV, best.Ip_A * 1e9, best.probe_nm, best.dwell_s * 1e6,
                        best.frame_time_s, best.contrast, best.cnr],
        "Yours": [user.detector, user.E0_keV, user.Ip_A * 1e9, user.probe_nm, user.dwell_s * 1e6,
                  user.frame_time_s, user.contrast, user.cnr]},
        index=["Detector", "E0 (kV)", "I_p (nA)", "Probe (nm)", "Dwell (µs)", "Frame (s)",
               "Feature contrast", "C·√n"])
    st.table(comp.astype(str))
    for w in user.warnings:
        st.caption("⚠ " + w)

    st.markdown("### Simulated images (256 × 256 crop; Poisson noise)")
    ph = default_phantom(feature, phases if len(phases) > 1 else phases * 2)
    Zs = [get_material(p).mean_Z for p in ph.phase_names]

    def show(plan, title):
        etas = [eta_compound(get_material(p), max(plan.E0_keV, 4)) for p in ph.phase_names]
        d1 = [se_yield(get_material(p), plan.E0_keV, eta=0.0) for p in ph.phase_names]
        r50 = max(mc_summary(p, float(plan.E0_keV))["r50"] for p in ph.phase_names)
        det = DETECTORS[plan.detector]
        out = render(ph, etas, Zs, d1, E0_keV=plan.E0_keV, Ip_A=plan.Ip_A, dwell_s=plan.dwell_s,
                     detector_signal=det.signal, collection_eff=det.collection_eff,
                     probe_nm=plan.probe_nm, bse_r50_nm=r50,
                     etd_directionality=0.3 if det.name.startswith("ETD") else 0.0)
        figi, axi = plt.subplots(figsize=(3.4, 3.4))
        axi.imshow(out["counts"], cmap="gray")
        axi.set_title(f"{title}\n{det.signal}, {plan.E0_keV:g} kV, {plan.Ip_A * 1e9:.2g} nA, "
                      f"{plan.dwell_s * 1e6:.2g} µs", fontsize=7)
        axi.axis("off")
        L = 0.2 * ph.fov_nm
        axi.plot([10, 10 + L / ph.pixel_nm], [245, 245], "y-", lw=2)
        axi.text(10, 238, f"{L:.0f} nm", color="y", fontsize=6)
        return figi

    other = evaluate(phases, feature, goal, best.E0_keV, source,
                     "ETD (Everhart-Thornley, SE)" if DETECTORS[best.detector].signal == "BSE"
                     else "Solid-state BSE (annular)", best.Ip_A, best.dwell_s, n_side, min_slope,
                     insulating, max_frame)
    i1, i2, i3 = st.columns(3)
    i1.pyplot(show(best, "Recommended"))
    i2.pyplot(show(other, "Same beam, other signal"))
    i3.pyplot(show(user, "Your conditions"))
    st.caption(ph.description + ". Phases: " + ", ".join(ph.phase_names) +
               ". Blur = probe ⊗ MC BSE exit distribution; SE uses sec θ + SE2 (β = 2).")

# ----------------------------------------------------------------------------- tab 4
with tabs[3]:
    st.subheader("Unknown-sample challenge: two-phase Ni–Al film of unknown thickness on Si")
    if not os.path.exists(thinfilm.GRID_FILE):
        st.error("Forward-model grid missing. Run: python -m semtwin.build_grid")
        fm = None
    else:
        fm = thinfilm.ForwardModel.load()
with tabs[3]:
  if fm is not None:
    st.markdown("Pick a **hidden truth** (or let a teammate pick it), generate 'measured' data with "
                "independent high-statistics MC + calibration noise, then invert using only the data.")
    c1, c2, c3 = st.columns(3)
    with c1:
        t_true = st.slider("Hidden film thickness (nm)", 0, 450, 120, 5)
        x1 = st.slider("Hidden phase A: Ni atomic fraction", 0.0, 1.0, 0.50, 0.05)
        x2 = st.slider("Hidden phase B: Ni atomic fraction", 0.0, 1.0, 0.75, 0.05)
    with c2:
        kvs = st.multiselect("Beam energies measured (kV)", list(fm.kv), default=list(fm.kv))
        eta_cal = st.slider("BSE calibration uncertainty (%)", 0.5, 10.0, 2.0) / 100
        k_rel = st.slider("EDS k-ratio uncertainty (%)", 1.0, 20.0, 3.0) / 100
    with c3:
        n_meas = st.select_slider("Electrons per 'measurement'", [2000, 5000, 10000, 20000], 5000)
        use_eds = st.checkbox("Include EDS k-ratios (Ni K, Al K, Si K)", value=True)
        go = st.button("Generate measurement & invert", type="primary")
    if go and kvs:
        with st.spinner("Simulating the 'experiment' and computing the posterior…"):
            meas = thinfilm.measure_synthetic(t_true, [x1, x2], np.array(sorted(kvs)), n=n_meas,
                                              eta_cal_rel=eta_cal, k_rel=k_rel,
                                              std=fm.std[[list(fm.kv).index(k) for k in sorted(kvs)]])
            post_b = thinfilm.posterior(fm, meas, use_eds=False)
            post = thinfilm.posterior(fm, meas, use_eds=True) if use_eds else post_b
        tm, tl, th = thinfilm.credible_interval(post["t"], post["p_t"])
        res = [("thickness t (nm)", t_true, tm, tl, th)]
        for i, (nm, xt) in enumerate([("x_Ni phase A", x1), ("x_Ni phase B", x2)]):
            m_, l_, h_ = thinfilm.credible_interval(post["x"], post["p_x"][i])
            res.append((nm, xt, m_, l_, h_))
        st.table(pd.DataFrame(res, columns=["parameter", "truth", "posterior mean", "68 % low",
                                            "68 % high"]).round(3))
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
        for i, lab in enumerate(["A", "B"]):
            ax[0].errorbar(meas.kv, meas.eta[i], meas.eta_sigma[i], fmt="o", label=f"phase {lab} measured")
            pe, _ = fm.predict(np.array([tm]), np.array([res[1 + i][2]]),
                               [list(fm.kv).index(k) for k in meas.kv])
            ax[0].plot(meas.kv, pe[0], "-", label=f"phase {lab} best fit")
        ax[0].set_xlabel("E0 (keV)")
        ax[0].set_ylabel("η")
        ax[0].legend(fontsize=7)
        ax[0].set_title("BSE yield vs. beam energy")
        for j, (pp, lab) in enumerate([(post_b, "BSE only"), (post, "BSE + EDS")]):
            Lm = np.exp(pp["logL"][0] - pp["logL"][0].max())
            ax[1 + j].contourf(pp["x"], pp["t"], Lm, levels=[0.01, 0.135, 0.61, 1.0],
                               colors=["#c6dbef", "#6baed6", "#08519c"])
            ax[1 + j].plot(x1, t_true, "r*", ms=12)
            ax[1 + j].set_xlabel("Ni atomic fraction (phase A)")
            ax[1 + j].set_ylabel("thickness (nm)")
            ax[1 + j].set_title(f"Likelihood, phase A — {lab}")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Contours: 1σ / 2σ / 3σ likelihood regions. The diagonal valley in 'BSE only' is the "
                   "thickness–composition degeneracy (a thin Ni-rich film ≈ a thicker Al-rich film); EDS "
                   "k-ratios constrain composition directly and collapse it.")

# ----------------------------------------------------------------------------- tab 5
with tabs[4]:
    st.subheader("Validation against literature and uncertainty budget")
    fdir = os.path.join(ROOT, "docs", "figures")
    for f in ["fig2_eta_vs_Z.png", "fig3_range_vs_KO.png", "fig4_thin_film.png", "fig6_uncertainty.png",
              "fig7_unknown_sample.png", "fig8_simulated_images.png"]:
        p = os.path.join(fdir, f)
        if os.path.exists(p):
            st.image(p)
    st.markdown("#### Run an uncertainty budget for your own case")
    c1, c2, c3 = st.columns(3)
    um = c1.selectbox("Material", MATS, index=MATS.index("Cu"), key="um")
    uE0 = c2.slider("E0 (keV)", 2.0, 30.0, 20.0, key="uE")
    un = c3.select_slider("Electrons", [1000, 2000, 4000], 2000, key="un")
    if st.button("Compute uncertainty budget"):
        with st.spinner("Running model variants…"):
            b = uncertainty.budget([Layer(get_material(um))], uE0, n=un)
        for k, v in b.items():
            st.markdown(f"**{k}** = {v['value']:.4g} ± {v['total']:.2g}  (dominant: {v['dominant']})")
            st.bar_chart(pd.Series(v["components"]))
