"""Tab ②: experiment setup – the researcher describes sample, goal and instrument; SEM-Twin checks it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from theme import FW  # noqa: E402

from semtwin import sample_setup as ss
from semtwin.materials import (material_names, get_material, ELEMENTS, CUSTOM, parse_formula, atomic_to_mass,
                               mass_to_atomic, estimate_density, register_material)
from semtwin.montecarlo import simulate, Layer
from semtwin.analytical import kanaya_okayama_range_um, anderson_hasler_xray_range_um
from semtwin.optics import SOURCES, optimal_probe
from semtwin.detection import DETECTORS



# beam settings offered by a real FEG-SEM (Thermo Fisher Apreo 2 datasheet DS0508: 200 V - 30 kV, 1 pA - 50 nA)
KV_STEPS = [0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0]
I_STEPS_NA = [0.0063, 0.013, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 13.0, 26.0, 51.0]
DWELL_STEPS_US = [0.1, 0.2, 0.3, 0.5, 1.0, 3.0, 5.0, 10.0, 20.0, 30.0, 100.0]


def _fmt_I(x):
    return f"{x * 1000:g} pA" if x < 0.1 else f"{x:g} nA"


def mats():
    return material_names()


def restore_custom():
    """Re-register user-defined materials stored in this browser session (call before any tab renders)."""
    for name, (w, rho) in st.session_state.get("custom_mats", {}).items():
        if name not in CUSTOM:
            register_material(name, w, rho)


def _clear_caches():
    from semtwin.planner import mc_summary
    mc_summary.cache_clear()
    st.cache_data.clear()


def custom_builder():
    with st.expander("➕ Add your own material (carbide, oxide, alloy, any compound)", expanded=False):
        st.caption("Define it by chemical formula (e.g. Fe3C, W2C, Ca10(PO4)6(OH)2, Ni0.6Al0.4) or by picking "
                   "elements with atomic or weight percentages. It then appears in every material list.")
        c1, c2 = st.columns([3, 2])
        with c1:
            mode = st.radio("Define by", ["Chemical formula", "Pick elements"], horizontal=True, key="cm_mode")
            w = None
            if mode == "Chemical formula":
                f = st.text_input("Formula", "Fe3C", key="cm_formula")
                try:
                    w = atomic_to_mass(parse_formula(f))
                    dflt_name = f
                except ValueError as e:
                    st.error(str(e))
                    dflt_name = ""
            else:
                els = st.multiselect("Elements (2 or more)", sorted(ELEMENTS, key=lambda e: ELEMENTS[e][0]),
                                     default=["Fe", "C"], key="cm_els")
                basis = st.radio("Fractions are", ["atomic %", "weight %"], horizontal=True, key="cm_basis")
                cols = st.columns(max(len(els), 1))
                vals = {}
                for col, e in zip(cols, els):
                    vals[e] = col.number_input(e, 0.0, 100.0, round(100.0 / len(els), 2), key=f"cm_v_{e}")
                if len(els) >= 1 and sum(vals.values()) > 0:
                    w = atomic_to_mass(vals) if basis == "atomic %" else {e: v / sum(vals.values())
                                                                          for e, v in vals.items() if v > 0}
                dflt_name = "-".join(els)
            name = st.text_input("Name for this material", dflt_name, key="cm_name")
        with c2:
            if w:
                a = mass_to_atomic(w)
                st.dataframe(pd.DataFrame({"at. %": {e: 100 * a[e] for e in w}, "wt. %": {e: 100 * w[e] for e in w}})
                             .round(2), **FW)
                est = estimate_density(w)
                st.caption(f"Rule-of-mixtures density estimate: {est:.2f} g/cm³ (often 5–15 % low for compounds; "
                           "use a handbook value if you have one)." if est else
                           "Contains a gaseous element (O, N, H, F, Cl): enter the density manually.")
                rho = st.number_input("Density (g/cm³)", 0.05, 25.0, float(round(est, 2)) if est else 3.0,
                                      key="cm_rho")
                Zbar = sum(w[e] * ELEMENTS[e][0] for e in w)
                st.metric("Mean atomic number Z̄", f"{Zbar:.1f}")
        if st.button("Add material", type="primary", key="cm_add", disabled=not w):
            try:
                register_material(name.strip(), w, rho)
                st.session_state.setdefault("custom_mats", {})[name.strip()] = (dict(w), float(rho))
                _clear_caches()
                st.success(f"Added “{name.strip()}”. It is now available in all material lists.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        cm = st.session_state.get("custom_mats", {})
        if cm:
            st.markdown("**Your materials**")
            for nm, (ww, rr) in list(cm.items()):
                c1, c2 = st.columns([5, 1])
                c1.write(f"{nm}: " + ", ".join(f"{e} {100 * v:.1f} wt%" for e, v in ww.items()) + f" · ρ = {rr:g} g/cm³")
                if c2.button("Remove", key=f"cm_del_{nm}"):
                    cm.pop(nm)
                    CUSTOM.pop(nm, None)
                    _clear_caches()
                    st.rerun()


@st.cache_data(show_spinner=False)
def _coating_effect(mats, coat, t, E0):
    return ss.coating_effect(list(mats), coat, t, E0, n=1500)


@st.cache_data(show_spinner=False)
def _stack_mc(stack, E0, n=600):
    layers = [Layer(get_material(m), t) for m, t in stack]
    return simulate(layers, E0, n_electrons=n, seed=9, n_traj=50)


def _inputs() -> ss.ExperimentSetup:
    s = ss.ExperimentSetup()
    MATS = mats()
    with st.container(border=True):
        st.markdown("#### 1 · Sample")
        custom_builder()
        MATS = mats()
        c1, c2, c3 = st.columns(3)
        with c1:
            s.sample_name = st.text_input("Sample name / ID", "Al–Cu alloy, polished", key="su_name")
            s.sample_type = st.selectbox("Sample type", ["Bulk", "Thin film on substrate", "Particles on substrate",
                                                         "Cross-section"], key="su_type")
        with c2:
            if s.sample_type == "Thin film on substrate":
                s.film = st.selectbox("Film material", MATS, index=MATS.index("NiAl"), key="su_film")
                s.film_nm = st.number_input("Film thickness (nm)", 1.0, 20000.0, 100.0, key="su_ft")
                s.phases = [s.film]
            else:
                lab = "Particle material(s)" if s.sample_type == "Particles on substrate" else \
                    "Materials / phases present (first = matrix)"
                s.phases = st.multiselect(lab, MATS, default=["Al", "Cu"], key="su_ph") or ["Si"]
                if s.sample_type == "Particles on substrate":
                    s.particle_nm = st.number_input("Typical particle size (nm)", 5.0, 100000.0, 500.0, key="su_psz")
            sub_opts = (["None (thick sample)"] if s.sample_type in ("Bulk", "Cross-section") else []) + MATS
            dflt = 0 if s.sample_type in ("Bulk", "Cross-section") else MATS.index("Si")
            sub = st.selectbox("Substrate", sub_opts, index=dflt, key="su_sub",
                               help="Material underneath the sample. For bulk samples it only matters if the sample "
                                    "is thinner than the electron range.")
            s.substrate = None if sub.startswith("None") else sub
            if s.sample_type in ("Bulk", "Cross-section") and s.substrate:
                s.sample_um = st.number_input("Sample thickness (µm)", 0.01, 10000.0, 1.0, key="su_sth")
            s.mount = st.selectbox("Mounting / grounding", list(ss.MOUNTS), key="su_mount")
        with c3:
            s.feature_nm = st.number_input("Smallest feature to resolve (nm)", 1.0, 100000.0, 500.0, key="su_feat")
            s.beam_sensitivity = st.selectbox("Beam sensitivity", ["Robust (metal, ceramic)",
                                                                   "Moderate (semiconductor, oxide)",
                                                                   "Beam-sensitive (polymer, organic)",
                                                                   "Hydrated / biological"], key="su_bs")
            s.vacuum = st.selectbox("Vacuum compatibility", ["Dry, vacuum-stable", "Outgassing / porous",
                                                             "Wet (needs low-vac/ESEM)"], key="su_vac")

    import theme
    coat = st.session_state.get("su_coat", "None")
    coat_mat = ss.COATINGS[coat][0] if coat in ss.COATINGS and ss.COATINGS[coat] else None
    theme.material_buddies(st, s.imaged_materials(), coat_mat, coat.split(" (")[0].lower() + " coating"
                           if coat_mat else None)
    with st.container(border=True):
        st.markdown("#### 2 · Physical properties")
        c1, c2, c3 = st.columns(3)
        with c1:
            s.electrical = st.radio("Electrical behaviour", ["Conductive", "Semiconductor", "Insulating"],
                                    horizontal=True, key="su_el")
        with c2:
            s.magnetic = st.radio("Magnetic behaviour", ["Non-magnetic", "Weakly magnetic", "Ferromagnetic"],
                                  horizontal=True, key="su_mag")
        with c3:
            s.coating = st.selectbox("Conductive coating", list(ss.COATINGS), key="su_coat")
            if s.coating != "None":
                dflt = 15.0 if s.coating.startswith("Carbon") else 5.0
                s.coating_nm = st.number_input("Coating thickness (nm)", 0.5, 100.0, dflt, key="su_ct")

    with st.container(border=True):
        st.markdown("#### 3 · Research goal")
        s.goal = st.radio("What do you want to learn?", list(ss.GOALS), index=2, horizontal=True, key="su_goal")
        if s.goal == "Elemental analysis (EDS)":
            s.eds_elements = st.multiselect("Elements of interest", s.elements(), default=s.elements(), key="su_eds")

    with st.container(border=True):
        st.markdown("#### 4 · Instrument & beam conditions")
        c1, c2, c3 = st.columns(3)
        with c1:
            s.source = st.selectbox("Electron source", list(SOURCES), index=2, key="su_src")
            s.detectors = st.multiselect("Detectors on your SEM", list(DETECTORS), default=list(ss.DEFAULT_DETECTORS),
                                         key="su_det", help="T1/T2/T3 are Thermo Fisher 'Trinity' names; see the table "
                                         "below for equivalents on other instruments.") or [ss.ETD]
            if s.eds_detector and s.goal == "Elemental analysis (EDS)":
                s.eds_area_mm2 = st.number_input("EDS active area (mm²)", 5.0, 200.0, 30.0, key="su_edsA")
                s.eds_dist_mm = st.number_input("Sample–EDS distance (mm)", 10.0, 80.0, 40.0, key="su_edsd")
        with c2:
            s.manual = st.radio("Beam conditions", ["Let SEM-Twin recommend", "I will set them"],
                                key="su_mode") == "I will set them"
            s.n_side = st.select_slider("Image size (pixels/side)", [256, 512, 1024, 2048, 4096], 1024, key="su_px")
            s.max_frame_s = st.number_input("Max frame time (s)", 0.5, 600.0, 60.0, key="su_ft_max")
        with c3:
            # values a real FEG-SEM offers (Thermo Fisher Apreo 2: 200 V - 30 kV, 1 pA - 50 nA, 25 ns - 25 ms dwell)
            s.E0_keV = st.select_slider("Accelerating voltage (kV)", KV_STEPS, 15.0, key="su_E", disabled=not s.manual)
            s.Ip_nA = st.select_slider("Probe current (nA)", I_STEPS_NA, 0.8, key="su_I", disabled=not s.manual,
                                       format_func=_fmt_I)
            s.WD_mm = st.slider("Working distance (mm)", 2.0, 30.0, 4.0, 0.5, key="su_WD", disabled=not s.manual)
            s.dwell_us = st.select_slider("Dwell time (µs)", DWELL_STEPS_US, 1.0, key="su_dw", disabled=not s.manual)
    with st.expander("What does each detector do? (T1, T2, T3, ETD, BSE, LVD, SDD …)"):
        st.dataframe(pd.DataFrame([dict(Detector=d.name, Signal=d.signal, Where=d.location,
                                        **{"Best for": d.best_for, "Also called": d.vendor_names, "How it works": d.note})
                                   for d in DETECTORS.values()]), **FW, hide_index=True)
        st.caption("Note: EDS uses an SDD (silicon drift detector). 'SSD' usually means the solid-state BSE diode. "
                   "BSE gives Z-contrast (which phase is heavier); only EDS identifies the elements.")
    return s


def _assess(s: ss.ExperimentSetup):
    st.markdown("---")
    st.markdown(f"### Assessment of “{s.sample_name}”")
    mats = s.imaged_materials()
    E0 = s.E0_keV if s.manual else 10.0
    issues = []

    # ---------------- charging
    with st.expander("⚡ Charging (total electron yield and E2 crossover)", expanded=s.electrical == "Insulating"):
        st.latex(r"\sigma(E_0)=\delta(E_0)+\eta(E_0),\qquad I_{charge}=I_p\,(1-\sigma)")
        fig, ax = plt.subplots(figsize=(6, 3))
        rows = []
        for m in mats:
            E, d, n, sig = ss.total_yield_curve(m)
            ax.semilogx(E, sig, label=m)
            e2 = ss.e2_crossover_keV(m)
            rows.append((m, f"{e2:.2f}" if e2 else "–"))
        ax.axhline(1, color="k", lw=0.8)
        ax.axvline(E0, color="r", ls=":", label=f"E0 = {E0:g} kV")
        ax.set_xlabel("E0 (keV)")
        ax.set_ylabel("δ + η")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        c1, c2 = st.columns([3, 2])
        c1.pyplot(fig)
        c2.table(pd.DataFrame(rows, columns=["material", "E2 (keV, est.)"]))
        if not s.grounded and s.electrical != "Insulating" and not s.coating_conductive:
            st.warning(f"The sample is mounted on a non-conductive mount ({s.mount}): even a conductor is then "
                       "electrically floating and charges. Add a conductive bridge (Cu tape, Ag paint) from the "
                       "sample surface to the stub, or coat the sample and the mount together.")
            issues.append("floating")
        elif s.effectively_insulating:
            e2s = [ss.e2_crossover_keV(m) for m in mats if ss.e2_crossover_keV(m)]
            e2 = min(e2s) if e2s else 1.0
            _, _, _, sig = ss.total_yield_curve(mats[0], [E0])
            msg = (f"Insulating and uncoated: at E0 = {E0:g} kV, σ = {sig[0]:.2f}, so the sample charges "
                   f"{'negatively' if sig[0] < 1 else 'positively (mildly, self-limiting)'}; net charging current "
                   f"= {abs(1 - sig[0]) * s.Ip_nA:.3g} nA at {s.Ip_nA:g} nA. Options: image near E2 ≈ {e2:.1f} kV, "
                   "apply a conductive coating, or use low-vacuum mode.")
            st.warning(msg)
            issues.append("charging")
        elif s.electrical == "Insulating":
            st.success(f"Coated with {s.coating_nm:g} nm {s.coating}: continuous film – charge is conducted away "
                       f"(sheet resistance ≈ {ss.sheet_resistance_ohm(s.coating, s.coating_nm):.3g} Ω/□).")
        else:
            st.info("Conductive/semiconducting and grounded: no net charging expected.")
        st.caption("E2 estimated from the semi-empirical SE model (Eq. 6) + η; the course quotes the stable point at "
                   "~1–2 keV (Lec 14) and measured values for SiO₂ are ~2–4 keV, varying with surface condition. "
                   "Treat it as a starting point.")
        st.caption("Telling charging from contamination (Lec 16): after scanning a small box at high magnification, "
                   "zoom out. A **bright** patch is charging (trapped negative charge lowers the landing energy and "
                   "raises δ); a **dark** patch is carbon contamination (hydrocarbons cracked to graphitic carbon, "
                   "which has a lower δ).")

    # ---------------- coating
    if s.coating != "None":
        with st.expander("🎨 Coating: effect on signal, contrast and conductivity", expanded=True):
            name, rho, lmfp, tcont, note = ss.COATINGS[s.coating]
            Rs = ss.sheet_resistance_ohm(s.coating, s.coating_nm)
            res = _coating_effect(tuple(mats), s.coating, s.coating_nm, E0)
            tbl = pd.DataFrame([(r["material"], r["eta_bare"], r["eta_coated"], r["energy_in_coating"] * 100)
                                for r in res], columns=["material", "η bare", "η coated", "% beam energy in coating"])
            c1, c2 = st.columns([3, 2])
            c1.table(tbl.round(3))
            with c2:
                st.metric("Sheet resistance (Fuchs–Sondheimer)", f"{Rs:.3g} Ω/□")
                st.metric("Continuity threshold", f"~{tcont:g} nm",
                          "continuous" if s.coating_nm >= tcont else "may be discontinuous")
                if len(res) > 1:
                    cb = ss.contrast(res[0]["eta_bare"], res[1]["eta_bare"])
                    cc = ss.contrast(res[0]["eta_coated"], res[1]["eta_coated"])
                    st.metric(f"BSE contrast {res[0]['material']}/{res[1]['material']}", f"{cc:.3f}",
                              f"{(cc / cb - 1) * 100:+.0f} % vs uncoated")
            st.caption(note)
            if s.coating_nm > s.feature_nm / 5:
                st.warning(f"Coating ({s.coating_nm:g} nm) is > 1/5 of the smallest feature ({s.feature_nm:g} nm): "
                           "it will round edges and hide fine surface detail.")
            if s.goal == "Elemental analysis (EDS)" and not s.coating.startswith("Carbon"):
                st.warning("Metal coatings add their own X-ray lines and absorb soft X-rays; use carbon for EDS.")
            if s.goal in ("Compositional (phase) contrast", "Thin-film / buried-layer thickness") and \
                    not s.coating.startswith("Carbon"):
                st.warning("A heavy-metal coating backscatters strongly and dilutes Z-contrast (see table).")

    # ---------------- magnetic
    if s.magnetic != "Non-magnetic":
        with st.expander("🧲 Magnetic sample", expanded=True):
            st.latex(r"\Delta x\approx\frac{eBL^2}{2p}")
            c1, c2 = st.columns(2)
            B = c1.slider("Estimated stray field above sample (mT)", 0.01, 50.0,
                          5.0 if s.magnetic == "Ferromagnetic" else 0.2, key="su_B")
            L = c1.slider("Path length in that field (mm)", 0.1, 20.0, 2.0, key="su_L")
            dx = ss.magnetic_deflection_um(B, L, E0)
            c2.metric("Beam displacement at specimen", f"{dx:.3g} µm")
            st.warning("Avoid immersion/in-lens (field-in-specimen) modes: the lens field magnetises the sample and "
                       "the sample distorts the lens field (astigmatism, image shift). Use the field-free mode, a longer "
                       "WD, fix the sample firmly, and demagnetise if possible. Re-stigmate after every move.")
            issues.append("magnetic")

    # ---------------- beam damage / heating
    with st.expander("🔥 Beam heating & dose", expanded=s.beam_sensitivity.startswith(("Beam", "Hydr"))):
        k = ss.thermal_k(mats[0])
        R_um = kanaya_okayama_range_um(get_material(mats[0]), E0)
        dp, _, _ = optimal_probe(s.Ip_nA * 1e-9, E0, SOURCES[s.source])
        d_um = max(dp * 1e-3, R_um)
        dT = ss.beam_heating_K(E0, s.Ip_nA, k, d_um)
        pix = s.feature_nm / 2.5
        e_nm2, uC = ss.dose_per_frame(s.Ip_nA, s.dwell_us, pix)
        c = st.columns(4)
        c[0].metric("Thermal conductivity κ", f"{k:g} W/cm·K")
        c[1].metric("Heating (Castaing, d = range)", f"{dT:.3g} K")
        c[2].metric("Dose per frame", f"{e_nm2:.3g} e⁻/nm²")
        c[3].metric("Dose per frame (charge)", f"{uC:.3g} µC/cm²")
        st.latex(r"\Delta T=\frac{4.8\,E_0[\text{kV}]\;I[\mu\text{A}]}{\kappa[\text{W cm}^{-1}\text{K}^{-1}]\;d[\mu\text{m}]}"
                 r"\qquad D=\frac{I\,\tau}{e\,a_{pix}^{2}}")
        st.caption("ΔT: temperature rise (Castaing); E₀: beam energy; I: probe current; κ: thermal conductivity of the "
                   "sample; d: diameter of the heated region (here the larger of probe size and electron range). "
                   "D: electron dose per frame; τ: dwell time per pixel; e: electron charge; a_pix: pixel size.")
        if s.beam_sensitivity.startswith(("Beam", "Hydr")):
            st.warning("Beam-sensitive sample: use low kV (≤ 2 kV), low current, fast scans with frame averaging, "
                       "and image a fresh area for each high-magnification image. Compare the dose with the "
                       "critical dose of your material from the literature.")
            issues.append("damage")
        from semtwin.materials import ELEMENTS as _EL
        els = s.elements()
        light = min(els, key=lambda e: _EL[e][1])
        Emax = ss.knockon_max_eV(E0, _EL[light][1])
        c = st.columns(3)
        c[0].metric(f"Max energy to a {light} nucleus (knock-on)", f"{Emax:.2f} eV")
        c[1].metric("Displacement energy (typ.)", "≈ 25 eV")
        c[2].metric(f"Knock-on threshold for {light}", f"{ss.knockon_threshold_keV(_EL[light][1]):.0f} kV")
        st.caption("Two-body elastic kinematics (Lec 8): E_max = 2E₀(E₀ + 2mc²)/(Mc²). "
                   + ("Below the displacement energy, so SEM beams cannot knock atoms out – damage here comes from "
                      "radiolysis (bond breaking by inelastic scattering) and heating." if Emax < 25 else
                      f"Above the displacement energy: {light} atoms can be knocked out (hydrogen loss in organics)."))
        sub = s.substrate
        if sub and s.sample_type in ("Thin film on substrate", "Particles on substrate"):
            ks = ss.thermal_k(sub)
            st.caption(f"Heat is conducted away through the {sub} substrate (κ = {ks:g} W/cm·K)"
                       + (" – a poor conductor: expect higher local heating." if ks < 0.1 else "."))
        if s.vacuum != "Dry, vacuum-stable":
            st.warning("Not vacuum-stable: use low-vacuum / ESEM mode (see the Vacuum system page in tab ①).")

    # ---------------- EDS
    if s.goal == "Elemental analysis (EDS)":
        with st.expander("📈 EDS: required beam energy", expanded=True):
            rows = ss.eds_min_kV(s.eds_elements or s.elements())
            st.table(pd.DataFrame(rows).round(3))
            need = max([r["E0_min_keV"] for r in rows], default=0)
            Ec_min = min([r["E_edge_keV"] for r in rows], default=1.0)
            Rx = anderson_hasler_xray_range_um(get_material(mats[0]), need, Ec_min) * 1e3
            st.info(f"For overvoltage U ≥ 2 on every line: E0 ≥ {need:.1f} kV. The X-ray generation range "
                    f"(Anderson–Hasler, softest line) is then ≈ {Rx:.0f} nm in {mats[0]} – features smaller than this "
                    "cannot be analysed without signal from their surroundings.")
            if Rx > s.feature_nm:
                st.warning(f"X-ray range ({Rx:.0f} nm) > smallest feature ({s.feature_nm:g} nm) at the K-line "
                           "overvoltage. Try the low-voltage EDS mode (5 kV, L/M lines) in the planner: its X-ray "
                           "range is 5–10× smaller.")

    # ---------------- beam's-eye view of the actual sample
    with st.expander("🔬 Your sample as the beam sees it (Monte Carlo)", expanded=False):
        stack = s.stack()
        r = _stack_mc(tuple(stack), E0)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        lim = max(r.depth_percentile_nm(99), 1)
        for tr in r.trajectories:
            ax.plot(tr[:, 0], tr[:, 2], lw=0.4)
        z = 0
        for m, t in stack[:-1]:
            z += t
            if not np.isfinite(z) or z > 1.05 * lim:   # interface deeper than the electrons reach: off the plot
                ax.text(-0.78 * lim, lim * 1.0, f"bottom of {m} at {z:.3g} nm (below the view)", fontsize=7,
                        va="bottom", clip_on=True)
                break
            ax.axhline(z, color="k", ls="--", lw=0.8)
            ax.text(-0.78 * lim, z, f"bottom of {m}", fontsize=7, va="bottom", clip_on=True)
        ax.set_ylim(lim * 1.05, -0.05 * lim)
        ax.set_xlim(-0.8 * lim, 0.8 * lim)
        ax.set_aspect("equal")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("depth (nm)")
        ax.set_title(" / ".join(f"{m} {t:g} nm" if np.isfinite(t) else m for m, t in stack) + f" at {E0:g} kV",
                     fontsize=8)
        c1, c2 = st.columns([3, 2])
        c1.pyplot(fig)
        c2.metric("η of the stack", f"{r.eta:.3f}")
        c2.metric("95 % penetration depth", f"{r.depth_percentile_nm(95):.0f} nm")
        c2.metric("BSE information depth (50 %)", f"{r.bse_depth_nm(50):.0f} nm")
        if r.layer_energy_keV is not None:
            for (m, t), e in zip(stack, r.layer_energy_keV):
                c2.caption(f"{m}: {e / E0 * 100:.1f} % of beam energy deposited")
    return issues


def render() -> ss.ExperimentSetup:
    import theme
    theme.section(st, 2, "Experiment setup",
                  "Describe your sample, goal and microscope once – tab ③ builds the plan from it, and the checks "
                  "below flag charging, coating, magnetic and damage issues.", "setup")
    s = _inputs()
    issues = _assess(s)
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Planner goal", s.planner_goal)
    c2.metric("Charging expected", "yes" if s.effectively_insulating else "no")
    c3.metric("Beam conditions", "manual" if s.manual else "recommended")
    c4.metric("Flags", ", ".join(issues) if issues else "none")
    st.session_state["setup"] = s
    return s
