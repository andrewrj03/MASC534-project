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
import streamlit as st


def _install_safe_pyplot():
    """Show Matplotlib figures as PNG images.

    st.pyplot no longer accepts savefig options (dpi, bbox_inches) in recent Streamlit and warns on every call, so
    the figure is saved here and displayed with st.image. bbox_inches='tight' is kept, except when an artist far
    outside the axes (a label at a non-finite or huge coordinate) would make a figure of hundreds of megapixels
    (PIL DecompressionBombError): then the figure's own size is used and the figure is reported on stderr."""
    import io
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from theme import full_width

    def _png(f, dpi=150):
        bbox = "tight"
        if getattr(f, "_semtwin_fixed_layout", False):     # figure laid out to fill its canvas exactly
            buf = io.BytesIO()
            f.savefig(buf, format="png", dpi=dpi)
            buf.seek(0)
            return buf
        try:
            f.canvas.draw()
            bb = f.get_tightbbox(f.canvas.get_renderer())
            w, h = f.get_size_inches()
            if not (np.isfinite(bb.width) and np.isfinite(bb.height)) or bb.width > 3 * w or bb.height > 3 * h:
                bbox = None
                print(f"SEM-Twin: oversized figure {bb.width:.0f}x{bb.height:.0f} in, axes "
                      f"{[ax.get_title()[:50] for ax in f.axes]}", file=sys.stderr)
        except Exception:
            bbox = None
        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=dpi, bbox_inches=bbox)
        buf.seek(0)
        return buf

    def _make(image_fn):
        def pyplot(fig=None, clear_figure=None, **kw):
            f = fig if fig is not None else plt.gcf()
            buf = _png(f, kw.get("dpi", 150))
            if clear_figure or (clear_figure is None and fig is None):
                plt.close(f)
            return full_width(image_fn, buf)
        return pyplot

    try:
        from streamlit.delta_generator import DeltaGenerator
    except Exception:                                   # headless test stand-in
        return
    if getattr(DeltaGenerator.pyplot, "_semtwin_safe", False):
        return

    def dg_pyplot(self, fig=None, clear_figure=None, **kw):
        return _make(self.image)(fig, clear_figure, **kw)
    dg_pyplot._semtwin_safe = True
    DeltaGenerator.pyplot = dg_pyplot
    st.pyplot = _make(st.image)


_install_safe_pyplot()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semtwin.materials import get_material, material_names, nial
from semtwin.montecarlo import simulate, Layer, PhysicsModel
from semtwin.analytical import (kanaya_okayama_range_um, eta_compound, se_yield, eta_hunger_kuchler,
                                anderson_hasler_xray_range_um)
from semtwin.optics import SOURCES, optimal_probe
from semtwin.detection import (DETECTORS, E_CHARGE, IMAGING, bse_dqe, BSE_RESPONSE_PROFILES,
                               DEFAULT_BSE_PROFILE)
from semtwin.planner import (recommend, evaluate, _acceptable, topsis_scores, CNR_TARGET, mc_summary, CANDIDATE_KV, eta_for, bse_contrast_r50_nm,
                             thickness_response)
from semtwin.literature import literature_for, bielicka2025, CITATION as LIT_CITATION
from semtwin.plan_images import plan_image
from semtwin.imaging import (default_phantom, render, feature_detectability, particle_phantom, display_image,
                             IMAGE_CALIBRATION, INSULATING, PHANTOM_CALIBRATION, DISPLAY_LEVELS_BY_SIGNAL)
from semtwin.histogram_cnn import preprocess as hist_preprocess, tiles as hist_tiles, histogram_feature, js_distance
from semtwin.real_images import read_fei_tiff, measure_image, simulate_like, guess_material, KEYS
from semtwin.analytical import kanaya_okayama_range_um
from semtwin import uncertainty, thinfilm

st.set_page_config(page_title="SEM-Twin | USC MASC 534", page_icon="🔬", layout="wide")
import theme  # noqa: E402
from theme import FW, full_width  # noqa: E402
theme.apply_matplotlib()
theme.inject_css(st)
theme.hero(st)
PAGE = theme.nav_buttons(st)
theme.scroll_to_top_if_requested(st)
from app_setup import restore_custom  # noqa: E402
restore_custom()

MATS = material_names()



# ----------------------------------------------------------------------------- helpers

# ----------------------------------------------------------------------------- tab 1
with st.container(key="page_0"):
    theme.section(st, 1, "Inside the SEM column", "Click a numbered part of the microscope to explore its physics.",
                  "column")
    from app_column import render as render_column
    render_column()
    theme.next_step(st, 1, "Next: describe your sample", "next_0")

# ----------------------------------------------------------------------------- tab 2
with st.container(key="page_1"):
    from app_setup import render as render_setup
    SETUP = render_setup()
    theme.next_step(st, 2, "Next: get my imaging plan", "next_1")

# ----------------------------------------------------------------------------- tab 3
with st.container(key="page_2"):
    theme.section(st, 3, "Imaging plan & simulated images",
                  "Recommended detector and beam conditions for your sample, compared with your own.", "image")
    phases = SETUP.imaged_materials()
    feature, goal, source = SETUP.feature_nm, SETUP.planner_goal, SETUP.source
    insulating, n_side, max_frame = SETUP.effectively_insulating, SETUP.n_side, SETUP.max_frame_s
    st.info(f"Using the setup from tab ②: **{SETUP.sample_name}** · {', '.join(phases)} · smallest feature "
            f"{feature:g} nm · goal: {SETUP.goal} · {source}"
            + (f" · coated with {SETUP.coating_nm:g} nm {SETUP.coating}" if SETUP.coating != "None" else "")
            + (" · charging expected" if insulating else "") + ". Edit it in tab ②.")
    min_slope = st.slider("Smallest surface slope to detect (°) – topography", 5, 60, 20) \
        if goal == "topography" else 20
    dets = SETUP.imaging_detectors or [IMAGING[0]]
    if SETUP.magnetic == "Ferromagnetic":
        imm = [d for d in dets if DETECTORS[d].immersion]
        if imm and len(dets) > len(imm):
            dets = [d for d in dets if d not in imm]
            st.caption("Ferromagnetic sample: immersion-mode in-lens detectors (" + ", ".join(d.split(" (")[0] for d in imm)
                       + ") are excluded – unless your SEM has an electrostatic (non-magnetic) final lens.")
    cands = CANDIDATE_KV
    if SETUP.goal == "Thin-film / buried-layer thickness":
        st.caption("For quantitative film thickness/composition, use the BSE-vs-kV + EDS inversion in tab ④.")

    # ------------------------------------------------------------- EDS plan (composition = elements)
    if SETUP.goal == "Elemental analysis (EDS)":
        st.markdown("### EDS plan")
        if not SETUP.eds_detector:
            st.warning("No EDS detector selected in tab ②. Add an SDD to plan elemental analysis.")
        else:
            from semtwin.eds_plan import plan_eds, PROCESS_TIMES_S
            o1, o2, o3 = st.columns(3)
            _mode = o1.radio("Beam energy", ["Overvoltage ≥ 2 on K lines", "Low voltage, 5 kV (L/M lines)"],
                             key="eds_mode", help="Low voltage: transition and heavy elements are measured on their L or "
                             "M lines, with yields measured on pure standards (NIST 5 kV archive, 3 SDDs). The X-ray "
                             "range shrinks 5–10×, so much smaller features can be analysed; the price is weaker lines "
                             "(Ti L, Ag–Te L) and overlaps with C, N, O K.")
            _proc = o2.selectbox("Pulse processor", list(PROCESS_TIMES_S), index=1, key="eds_proc",
                                 help="Process time τ sets the dead time: measured 0.5 µs (fast) to ~6 µs (high "
                                      "resolution) on the NIST archive's SDDs. Shorter τ: more counts per second, "
                                      "broader peaks.")
            _si = o3.number_input("Calibrate: Si K on pure Si at 5 kV (cps/nA, 0 = use geometry)", 0.0, 1e5, 0.0, 100.0,
                                  key="eds_si_cal", help="Absolute rates differ ~4× between instruments (NIST archive: "
                                  "1,560 cps/nA on a JEOL + Bruker QUAD, ~5,500 on two TESCAN SDDs). One measurement on a "
                                  "pure Si standard fixes the effective solid angle.")
            with st.spinner("Simulating X-ray generation…"):
                _gentle = insulating or SETUP.beam_sensitivity.startswith(("Beam", "Hydr"))
                ep = plan_eds(phases, SETUP.eds_elements or SETUP.elements(), feature, source, SETUP.eds_detector,
                              SETUP.eds_area_mm2, SETUP.eds_dist_mm, I_max=0.1e-9 if _gentle else None,
                              low_kv=_mode.startswith("Low"), tau_s=PROCESS_TIMES_S[_proc] if "SDD" in
                              SETUP.eds_detector else None, si_rate_cps_per_nA=_si or None)
            a, b, c, d, e = st.columns(5)
            a.metric("Detector", "SDD" if "SDD" in ep.detector else "Si(Li)")
            b.metric("Beam energy" + (" (low voltage)" if _mode.startswith("Low") else " (U ≥ 2)"), f"{ep.E0_keV:g} kV")
            c.metric("Probe current", f"{ep.Ip_A * 1e9:.3g} nA")
            d.metric("Input / output rate", f"{ep.icr_cps / 1e3:.0f} / {ep.ocr_cps / 1e3:.0f} kcps")
            e.metric("Dead time", f"{ep.dead_fraction * 100:.0f} %")
            a, b, c, d, e = st.columns(5)
            a.metric("Solid angle" + (" (calibrated)" if _si else ""), f"{ep.solid_angle_sr * 1e3:.1f} msr")
            b.metric("X-ray range (softest line)", f"{ep.xray_range_nm:.0f} nm")
            c.metric("Useful map pixel", f"{ep.pixel_nm:.0f} nm")
            d.metric("Map dwell (≥ 25 counts)", f"{ep.map_dwell_s * 1e3:.2g} ms")
            e.metric("256² map time", f"{ep.map_time_s / 60:.1f} min" if np.isfinite(ep.map_time_s) else "–")
            from semtwin.eds_plan import expected_accuracy
            _acc = expected_accuracy(ep.lines)
            st.dataframe(pd.DataFrame([dict(Element=l["element"], Line=l["line"], **{
                "Line (keV)": round(l["E_line_keV"], 3), "Edge (keV)": round(l["E_edge_keV"], 3),
                "Overvoltage U": round(l["U"], 2),
                "Peak rate (cps)": (("≤ " if l.get("upper_bound") else "") + f"{round(l['rate_cps'])}")
                if l["rate_cps"] else "not modelled",
                "Live time for 1 % (s)": (("≥ " if l.get("upper_bound") else "") + f"{l['live_time_s']:.2g}")
                if l["live_time_s"] else "–",
                "Expected error, median / 95 % (rel.)": "±{:.1f} % / ±{:.1f} %".format(*_acc[l["element"]]),
                "Detection limit: 100 s spot / map pixel (wt %)": (
                    f"{l['mdl_spot_wt_pct']:.2g} / {l['mdl_map_pixel_wt_pct']:.2g}"
                    if l.get("mdl_spot_wt_pct") is not None else "–"),
                "Rate source": "NIST 5 kV standards" if l.get("measured_low_kv") else
                ("NIST pure standard (L/M line)" if l.get("measured_lm") else
                 ("MC × measured window/absorption" if l.get("soft") else "Monte Carlo")),
                "X-ray range (nm)": round(l["xray_range_nm"])}) for l in ep.lines]),
                **FW, hide_index=True)
            for w in ep.warnings:
                st.warning(w)
            st.caption(f"Why {ep.Ip_A * 1e9:.3g} nA: X-rays are rare (~10⁻⁴ photons per electron into the detector, against "
                       "~0.2 backscattered electrons), so EDS needs more current than imaging. The planner takes the "
                       "lowest current on the instrument ladder that gives a 1 % spot analysis of the weakest line "
                       "within 30 s and a 256² map within 10 min, keeping dead time ≤ 30 %"
                       + (" and ≤ 0.1 nA for this charging / beam-sensitive sample" if _gentle else "") + ". More "
                       "current only shortens acquisition, at the cost of probe size, damage and contamination.")
            st.caption("Rates from Monte Carlo K-shell ionisations × fluorescence yield × detector solid angle; "
                       "soft lines (< 1 keV) × the window + absorption efficiency measured at 5 kV; dead time from a "
                       "paralysable model (SDD τ ≈ 2 µs, Si(Li) ≈ 20 µs). Checked against the NIST 5 kV archive "
                       "(3 SDDs, 75 materials): 1.2–1.8 keV K lines within ±16 % in elements and oxides. Absolute rates "
                       "vary ~4× between instruments – measure one standard to calibrate. Expected error: standards-"
                       "based quantification (DTSA-II) at 5 kV on the same archive. At the planned live time (1 % counting) "
                       "the 95 % interval is ±2·√(1 %² + 1.5 %²) ≈ ±3.6 % relative: the 1.5 % is the systematic part "
                       "DTSA-II's counting σ leaves out. Normalize totals: raw totals there ran 0.80–1.19 "
                       "(beam-current drift). Detection limits: 3.29·√background with a Kramers continuum fitted on the NIST platinum-ore map (planner within +15–30 % of the measured Pt limits there). Maps: single pixels follow Poisson statistics, but in real minerals texture sets a 5–18 % floor that binning beyond 2×2 does not remove. Below: a BSE imaging plan to find and frame the features before acquiring "
                       "spectra.")
        cands = tuple(k for k in CANDIDATE_KV if k >= 3.0)
    _profs = list(BSE_RESPONSE_PROFILES)
    bse_prof = st.selectbox("BSE detector energy response (measured on 774 steel images, 4 SEMs)", _profs,
                            index=_profs.index(DEFAULT_BSE_PROFILE), key="bse_prof",
                            help="Solid-state BSE diodes lose signal at low kV (entrance dead layer + amplifier "
                                 "noise). Fitted to the carbide/matrix CNR measured at 5, 10 and 20 kV on each "
                                 "instrument; pick the one closest to yours.")
    sel = st.radio("How to choose among the settings that pass every check",
                   ["Operator rules (kV preference)", "TOPSIS ranking (visibility, resolution, dose, time)"],
                   horizontal=True, key="sel_rule",
                   help="TOPSIS: multi-criteria ranking used by Rahul V. M. et al., Results in Engineering 18, "
                        "101141 (2023). Weights: C·√N 0.4, resolution 0.3, dose 0.15, frame time 0.15.")
    with st.spinner("Scanning beam energies with the MC engine…"):
        gentle = insulating or SETUP.beam_sensitivity.startswith(("Beam", "Hydr"))
        best, plans = recommend(phases, feature, goal, source, insulating, n_side, min_slope, max_frame,
                                candidates=cands, detectors=dets, surface=SETUP.surface_goal,
                                I_max=0.1e-9 if gentle else None,
                                selection="topsis" if sel.startswith("TOPSIS") else "operator",
                                bse_profile=bse_prof)
    if best.planned_feature_nm and best.planned_feature_nm > feature * 1.001:
        feature = best.planned_feature_nm          # compare and simulate at the size that can actually be imaged
    if gentle:
        st.caption("Charging-prone or beam-sensitive sample: probe current capped at 100 pA; the planner lengthens "
                   "the dwell (or use frame averaging) instead.")
    rec_box = st.container()

    st.markdown("### Compare with your own conditions")
    if SETUP.manual:
        st.caption("Your conditions come from tab ② (manual mode).")
        uE, uI, uDw = SETUP.E0_keV, SETUP.Ip_nA, SETUP.dwell_us
        uDet = st.selectbox("Your detector", dets)
    else:
        u1, u2, u3, u4 = st.columns(4)
        with u1:
            uE = st.select_slider("Your E0 (kV)", [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0], 15.0)
        with u2:
            uDet = st.selectbox("Your detector", dets)
        with u3:
            uI = st.select_slider("Your probe current (nA)", [0.0063, 0.013, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6,
                                                              3.2, 6.4, 13.0], 0.8)
        with u4:
            uDw = st.select_slider("Your dwell time (µs)", [0.1, 0.3, 1.0, 3.0, 10.0, 30.0], 1.0)
    def _render_plan(shown, user_is_best, u_score, r_score):
        if user_is_best:
            st.markdown("### Your settings are already the best choice")
            st.success("None of the settings the planner tried beats yours: they pass every check (Rose criterion, "
                       "probe size, frame time) and rank highest on visibility, resolution, dose and frame time "
                       f"(TOPSIS closeness {u_score:.2f} vs {r_score:.2f} for the planner's choice). Keep them. The "
                       f"planner's own pick, for reference: {best.detector.split(' (')[0].split(' – ')[0]}, "
                       f"{best.E0_keV:g} kV, {best.Ip_A * 1e9:.3g} nA, {best.dwell_s * 1e6:.2g} µs (C·√n {best.cnr:.1f}).")
        else:
            st.markdown("### Recommended imaging conditions")
        a, b, c, d, e = st.columns(5)
        a.metric("Detector", shown.detector.split(" (")[0].split(" – ")[0])
        b.metric("Beam energy", f"{shown.E0_keV:g} kV")
        c.metric("Probe current", f"{shown.Ip_A * 1e9:.3g} nA")
        d.metric("Dwell / frame", f"{shown.dwell_s * 1e6:.2g} µs / {shown.frame_time_s:.1f} s")
        e.metric("Probe diameter", f"{shown.probe_nm:.1f} nm")
        a, b, c, d, e = st.columns(5)
        a.metric("Feature contrast C", f"{shown.contrast:.3f}")
        b.metric("Detected e⁻/pixel", f"{shown.n_det_per_pixel:.0f}")
        c.metric("Pixel SNR · per-pixel CNR", f"{shown.pixel_snr:.0f} · {shown.pixel_cnr:.1f}",
                 ("clean" if shown.clean else "grainy") + (f", {shown.frames} frames" if shown.frames > 1 else ""),
                 delta_color="off", help="Clean image: pixel SNR ≥ 20 and every phase ≥ 8 noise σ from the matrix "
                                         f"in one pixel. Feature detectability C·√N = {shown.cnr:.1f} (Rose ≥ 5).")
        d.metric("Pixel size", f"{shown.pixel_nm:.1f} nm")
        e.metric("95 % depth (matrix)", f"{shown.depth95_nm[phases[0]]:.0f} nm")
        for w in shown.warnings:
            st.warning(w)
        lit = literature_for(phases)
        if lit:
            with st.expander("Literature check: measured optimum for this metal", expanded=True):
                st.caption(LIT_CITATION)
                st.dataframe(pd.DataFrame([{"Metal": r["sample"], "Best kV (Table 1)": r["table1_kV"],
                                            "Best kV (paper's text)": r["text_section_kV"], "Best spot": r["best_spot"],
                                            "Observation": r["notes"]} for r in lit]),
                             **FW, hide_index=True)
                st.markdown(f"SEM-Twin recommends **{shown.E0_keV:g} kV** for your instrument ({source}). The study used a "
                            "tungsten-filament SEM and SE imaging; on a FEG the probe stays small at low kV, so lower "
                            "voltages become usable. Validation tab ⑤ compares the model with every metal in the study.")
        with st.expander("Why this recommendation? (all candidate beam energies)"):
            full_width(st.dataframe, pd.DataFrame(best.scan_table).round(4))
            st.markdown("Feature contrast **C = C_bulk × g × P**. *g* = share of the bulk BSE contrast that a feature of "
                        "this size keeps, from a Monte Carlo of the beam landing on the feature embedded in the matrix "
                        "(NaN = energy ruled out without it); *P* = share of the probe inside the feature. Currents and "
                        "dwell times are restricted to real instrument settings; the planner starts at a 1 µs scan and "
                        "takes the lowest current that gives a clean image (pixel SNR ≥ 20, each phase ≥ 8 noise σ "
                        "from the matrix in one pixel), slowing the scan or integrating frames only when needed. Composition prefers "
                        "≈15 kV, topography ≈5 kV, among the settings that work.")


    user = evaluate(phases, feature, goal, uE, source, uDet, uI * 1e-9, uDw * 1e-6, n_side,
                    min_slope, insulating, max_frame, bse_profile=bse_prof)
    # Is the user's setting at least as good as the planner's? It must pass the same checks, and rank at least as
    # high as the recommendation by TOPSIS among all settings that pass (visibility, resolution, dose, frame time).
    pool = [p for p in plans if _acceptable(p, feature, max_frame)]
    pool = [p for p in pool if p is not best] + [best, user]
    _sc = topsis_scores(pool)
    u_score, r_score = _sc[-1], _sc[-2]
    user_ok = _acceptable(user, feature, max_frame)
    same = (user.detector == best.detector and abs(user.E0_keV - best.E0_keV) < 1e-6
            and abs(user.Ip_A - best.Ip_A) < 1e-15 and abs(user.dwell_s - best.dwell_s) < 1e-12)
    # no worse-looking image than the plan's: as clean, and phases at least as distinct pixel by pixel
    from semtwin.planner import PIXEL_CNR_CLEAN
    user_is_best = (user_ok and not same and u_score >= r_score and user.cnr >= min(CNR_TARGET, best.cnr)
                    and (user.clean or not best.clean)
                    and (not np.isfinite(best.pixel_cnr) or user.pixel_cnr >= min(PIXEL_CNR_CLEAN, best.pixel_cnr)))
    if os.environ.get("SEMTWIN_DEBUG"):
        for nm, p_, sc_ in (("best", best, r_score), ("user", user, u_score)):
            print("DBG", nm, p_.detector[:10], p_.E0_keV, p_.Ip_A * 1e9, p_.dwell_s * 1e6, round(p_.cnr, 1),
                  round(p_.d_eff_nm, 1), round(sc_, 3), user_ok, len(pool), file=sys.stderr)
    with rec_box:
        _render_plan(user if user_is_best else best, user_is_best, u_score, r_score)
    def _col(p):
        return [p.detector.split(" (")[0], f"{p.E0_keV:g}", f"{p.Ip_A * 1e9:.3g}", f"{p.probe_nm:.1f}",
                f"{p.dwell_s * 1e6:g}" + (f" × {p.frames} frames" if p.frames > 1 else ""), f"{p.frame_time_s:.1f}",
                f"{p.contrast:.3f}", f"{p.cnr:.1f}", f"{p.pixel_snr:.0f}", f"{p.pixel_cnr:.1f}",
                "clean" if p.clean else ("visible, grainy" if p.cnr >= 5 else "below Rose limit")]
    comp = pd.DataFrame({"Recommended": _col(best), "Yours": _col(user)},
                        index=["Detector", "E0 (kV)", "I_p (nA)", "Probe (nm)", "Dwell (µs)", "Frame (s)",
                               "Feature contrast", "C·√N (Rose ≥ 5)", "Pixel SNR", "Per-pixel CNR", "Image"])
    st.table(comp)
    for w in user.warnings:
        st.caption("⚠ " + w)

    st.markdown("### Simulated images (256 × 256 crop of the planned frame, at the planned pixel size; noise and "
                "detector response calibrated on real images)")
    st.caption(f"Each image pixel is one planned pixel ({best.pixel_nm:.3g} nm, ≥ 4 across the smallest feature) with "
               "the planned dose, so what you see here is what the planned frame records. Simulating a finer pixel at "
               "the same dwell would put (pixel ratio)² more electrons on every feature and make weak settings look "
               "better than they are.")
    distinct = len(set(phases)) > 1
    particles = SETUP.sample_type == "Particles on substrate"
    score_goal = "composition" if (goal == "composition" and distinct) else "topography"
    if goal == "composition" and not distinct:
        st.warning("Only one material is selected, so there is no compositional contrast to image. The test "
                   "sample therefore shows topography only; add a second phase in tab ② to see Z-contrast.")

    def show(plan, title):
        r = plan_image(SETUP, plan, feature, score_goal, bse_prof, insulating)
        ph_ = r["phantom"]
        # fixed layout: every panel has the same size whatever the length of its title
        figi = plt.figure(figsize=(3.4, 3.95))
        figi._semtwin_fixed_layout = True
        axi = figi.add_axes([0.0, 0.0, 1.0, 3.4 / 3.95])
        axi.imshow(r["display"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        det_ = DETECTORS[plan.detector]
        fr = f" × {plan.frames} frames" if getattr(plan, "frames", 1) > 1 else ""
        figi.text(0.5, 0.985, title, ha="center", va="top", fontsize=8, weight="bold")
        figi.text(0.5, 0.935, f"{det_.name.split(' (')[0].split(' – ')[0]}, {plan.E0_keV:g} kV, "
                  f"{plan.Ip_A * 1e9:.2g} nA, {plan.dwell_s * 1e6:.2g} µs{fr}", ha="center", va="top", fontsize=7)
        axi.axis("off")
        n = r["display"].shape[0]
        L = 0.2 * ph_.fov_nm
        axi.plot([0.04 * n, 0.04 * n + L / ph_.pixel_nm], [0.955 * n] * 2, "y-", lw=2)
        axi.text(0.04 * n, 0.93 * n, f"{L:.0f} nm" if L < 1e4 else f"{L / 1e3:.0f} µm", color="y", fontsize=6)
        return figi, r["vis"], r["quality"], ph_

    other = evaluate(phases, feature, goal, best.E0_keV, source,
                     (next((d for d in dets if DETECTORS[d].signal == "SE"), best.detector)
                      if DETECTORS[best.detector].signal == "BSE"
                      else next((d for d in dets if DETECTORS[d].signal == "BSE"), best.detector)),
                     best.Ip_A, best.dwell_s, n_side, min_slope,
                     insulating, max_frame, bse_profile=bse_prof)
    i1, i2, i3 = st.columns(3)
    scores = []
    for col, (pl, ttl) in zip((i1, i2, i3), ((best, "Planner's choice" if user_is_best else "Recommended"), (other, "Same beam, other signal"),
                                              (user, "Your conditions" + (" (best)" if user_is_best else "")))):
        fig_, vis, q_, ph = show(pl, ttl)
        col.pyplot(fig_)
        nvis = sum(v["detected"] for v in vis)
        if particles:
            col.metric("Particle/substrate CNR per pixel", f"{vis[0]['dprime']:.0f}",
                       f"edge blur σ {vis[0]['edge_nm']:.0f} nm", delta_color="off")
        else:
            what = "Inclusions" if score_goal == "composition" else "Topographic features"
            col.metric(f"{what} detected (d′ ≥ 5)", f"{nvis} / {len(vis)}",
                       "weakest d′ = " + (f"{min(v['dprime'] for v in vis):.0f}" if vis else "–"), delta_color="off")
        _pxl = ph.pixel_nm
        col.metric("Edge sharpness (20–80 %)", f"{pl.d_eff_nm:.0f} nm" if pl.d_eff_nm >= 1 else f"{pl.d_eff_nm:.1f} nm",
                   (f"pixel-limited ({_pxl:.0f} nm pixel)" if 2 * _pxl > pl.d_eff_nm else f"probe {pl.probe_nm:.1f} nm"),
                   delta_color="off",
                   help="Width over which a phase edge (or, for topography, a surface step) rises from 20 % to 80 % "
                        "in the image: probe combined with the signal's own spread (BSE: the Monte Carlo blur of "
                        "material contrast; SE: ~1 nm SE1 escape, plus the SE2 halo when it carries the contrast).")
        scores.append((ttl, nvis, len(vis), pl.d_eff_nm, pl.probe_nm))
    st.caption("Image model calibrated on real Helios G4 PFIB images (ETD and CBS; see tab ⑤): detector scan filter, "
               "counting efficiency and noise floor, residual blur, the operator's contrast/brightness, and – for "
               "particles – thin-edge transparency, SE edge effect, ETD shadowing and charging streaks. " +
               ph.description + ". Phases: " + ", ".join(ph.phase_names) +
               ". Blur = probe ⊗ MC BSE exit distribution; SE uses the Lec 15 tilt law + SE2 (β = 2). "
               "Detection uses the ideal-observer form of the Rose criterion (Lec 18): each feature's signal "
               "difference, summed over the pixels it affects, against Poisson noise – d′ = √Σ(ΔS²/S) ≥ 5. "
               "It is zero when a 'feature' has no contrast and is not fooled by neighbouring features. "
               "Edge sharpness = 20–80 % width of an edge, from the probe and the signal's own spread; a smoother image is not "
               "necessarily a sharper one.")
    r_, o_, u_ = scores
    if user_is_best and (particles or u_[1] >= r_[1]):
        st.info("The simulated images agree: your conditions are the ones to use for this sample.")
    elif user_is_best:
        st.info("Note: in the simulated images your conditions detect fewer features than the planner's choice, "
                "although they score higher on the planner's criteria. Check the images before deciding.")
    elif u_[1] > r_[1] or (u_[1] == r_[1] and u_[3] < 0.8 * r_[3]):
        st.info("In the simulated image your conditions detect more features (or resolve them more sharply), but "
                "they fail one of the planner's checks or cost more dose/time than the gain is worth "
                + ("(" + "; ".join(user.warnings[:2]) + ")" if user.warnings else "") + ". If you can accept that, "
                "your settings are a valid choice.")

# ----------------------------------------------------------------------------- tab 4
    theme.next_step(st, 3, "Next: solve an unknown film", "next_2")

with st.container(key="page_3a"):
    theme.section(st, 4, "Unknown-sample challenge",
                  "A two-phase Ni–Al film of unknown thickness on Si: recover it from BSE and EDS data.", "film")
    if not os.path.exists(thinfilm.GRID_FILE):
        st.error("Forward-model grid missing. Run: python -m semtwin.build_grid")
        fm = None
    else:
        fm = thinfilm.ForwardModel.load()
with st.container(key="page_3b"):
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
    theme.next_step(st, 4, "Next: check the physics", "next_3")

with st.container(key="page_4"):
    theme.section(st, 5, "Validation & uncertainty",
                  "How well the simulator reproduces published data, and how reliable each prediction is.", "chart")
    fdir = os.path.join(ROOT, "docs", "figures")
    for f in ["fig2_eta_vs_Z.png", "fig3_range_vs_KO.png", "fig4_thin_film.png", "fig6_uncertainty.png",
              "fig7_unknown_sample.png", "fig8_simulated_images.png", "fig9_literature_benchmark.png",
              "fig10_real_vs_simulated.png", "fig11_histogram_realism.png"]:
        p = os.path.join(fdir, f)
        if os.path.exists(p):
            st.image(p)
    st.markdown("#### Compare with your own SEM image")
    st.caption("Upload a Thermo Fisher / FEI TIFF (the acquisition settings are read from the file). SEM-Twin measures "
               "it, simulates the same image with the same kV, current, dwell, frames, pixel size and detector, and "
               "compares. Particle sizes and coverage are fitted from your image; contrast, noise, blur, detector "
               "filtering and display levels are predicted.")
    up = st.file_uploader("Real SEM image (.tif)", type=["tif", "tiff"], key="real_tif")
    if up is not None:
        try:
            real, rp = read_fei_tiff(up)
        except Exception as exc:                      # not an FEI/Thermo file
            st.error(f"Could not read the instrument metadata: {exc}")
            real = None
        if real is not None:
            st.dataframe(pd.DataFrame([{"Instrument": rp["system"], "Detector": f"{rp['detector']} ({rp['signal']})",
                                        "kV": rp["E0_keV"], "Current (nA)": (rp["Ip_A"] or 0) * 1e9,
                                        "Dwell (µs)": (rp["dwell_s"] or 0) * 1e6, "Frames": rp["integrate"],
                                        "Pixel (nm)": round(rp["pixel_nm"], 1), "HFW (µm)": round(rp["hfw_um"], 1),
                                        "WD (mm)": round(rp["wd_mm"], 2)}]), hide_index=True, **FW)
            c1, c2 = st.columns(2)
            pm_default = guess_material(up.name)
            pmat = c1.selectbox("Particle material", MATS, index=MATS.index(pm_default) if pm_default in MATS else 0,
                                key="real_pm")
            smat = c2.selectbox("Substrate", MATS, index=MATS.index("C"), key="real_sub")
            if st.button("Simulate this image", type="primary", key="real_go"):
                with st.spinner("Measuring your image and simulating the same acquisition…"):
                    mr = measure_image(real, rp["pixel_nm"])
                    sim, sph = simulate_like(rp, mr, pmat, smat, npix=512)
                    ms = measure_image(sim, rp["pixel_nm"])
                    sig_up = "BSE" if rp["detector"] in ("CBS", "DBS", "BSED", "vCD") else "SE"
                    dsim = display_image(sim, sph, DISPLAY_LEVELS_BY_SIGNAL[sig_up])
                    ms["display_background"] = float(dsim[sph.phase == 0].mean())
                    ms["display_particle"] = float(dsim[sph.phase > 0].mean())
                n = sim.shape[0]
                y0, x0 = (real.shape[0] - n) // 2, (real.shape[1] - n) // 2
                c1, c2 = st.columns(2)
                c1.image(display_image(real[y0:y0 + n, x0:x0 + n]), caption="Your image (centre crop)", clamp=True)
                c2.image(dsim, caption="SEM-Twin, same acquisition", clamp=True)
                st.dataframe(pd.DataFrame([{"Metric": lab, "Your image": fmt.format(mr[k]), "SEM-Twin": fmt.format(ms[k])}
                                           for k, lab, fmt in KEYS]), hide_index=True, **FW)
                # pixel-intensity histograms after median + mode filtering (Rahul V. M. et al. 2023)
                real8 = (np.clip(real, 0, 255) if rp["bits"] == 8 else np.clip(real / 256.0, 0, 255)).astype(np.uint8)
                hr = np.mean([histogram_feature(t) for t in hist_tiles(hist_preprocess(real8), 128)], axis=0)
                hs = np.mean([histogram_feature(t) for t in hist_tiles(hist_preprocess(
                    (dsim * 255).round().astype(np.uint8)), 128)], axis=0)
                fh, axh = plt.subplots(figsize=(6, 2.6))
                axh.plot(np.arange(52) * 5, hr, "k-", lw=2, label="your image")
                axh.plot(np.arange(52) * 5, hs, "r--", lw=2, label="SEM-Twin")
                axh.set_xlabel("pixel intensity (8-bit, bins of 5)")
                axh.set_ylabel("fraction")
                axh.legend(fontsize=8)
                st.pyplot(fh)
                st.caption(f"Tile histograms after median + mode filtering (method of Rahul V. M. et al., Results "
                           f"in Engineering 18, 101141, 2023). Jensen–Shannon distance {js_distance(hr, hs):.2f} "
                           "(0 = identical; the calibration images give 0.14–0.23).")
    st.markdown("#### Benchmark against real-world optimisation data")
    st.caption(LIT_CITATION)
    lit_all = list(bielicka2025().values())
    if lit_all:
        st.dataframe(pd.DataFrame([{"Metal": r["sample"], "Paper: best kV (Table 1)": r["table1_kV"],
                                    "Paper: best kV (text)": r["text_section_kV"], "Paper: best spot": r["best_spot"],
                                    "SEM-Twin (same instrument, fixed spot)": "15 kV; 10–15 kV within 5 %"}
                                   for r in lit_all]), **FW, hide_index=True)
        st.markdown("Agreement: spot 6–7 blur only at ×15000 (probe > 2 px) and never at ×1000; Ag, Cu and Sn "
                    "favour 10–15 kV on a tungsten SEM. Disagreement: Al and brass (5 kV in Table 1). Brass and Cu "
                    "have almost the same Z, density, η and SE yield, so beam–sample physics predicts the same optimum; "
                    "the different result points to surface state (oxide, polishing), which the model does not include.")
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
