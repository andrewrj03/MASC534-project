"""Focus & stigmator assistant (calibrated on the DeepFocus dataset) – shown on the Stigmator page."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from theme import FW  # noqa: E402
from PIL import Image

from semtwin import focus as F

FIG14 = os.path.join(os.path.dirname(__file__), "..", "docs", "figures", "fig14_deepfocus_calibration.png")
FIG15 = os.path.join(os.path.dirname(__file__), "..", "docs", "figures", "fig15_deepfocus_external_validation.png")


def _load_gray(file, max_side=2048):
    im = Image.open(file).convert("L")
    if max(im.size) > max_side:                       # central crop keeps the pixel size unchanged
        w, h = im.size
        s = max_side
        im = im.crop(((w - min(w, s)) // 2, (h - min(h, s)) // 2, (w + min(w, s)) // 2, (h + min(h, s)) // 2))
    return np.asarray(im, dtype=float)


def _polar(res, cal, ax):
    th = F.THETA_MID
    d = np.array(res["dsigma2_px2"], float)
    c = np.array(res["c_px2"])
    tt = np.linspace(0, np.pi, 181)
    fit = c[0] + c[1] * np.cos(2 * tt) + c[2] * np.sin(2 * tt)
    ax.plot(np.degrees(th), d, "o", label="measured")
    ax.plot(np.degrees(tt), fit, "-", label="c₀ + c₁cos2θ + c₂sin2θ")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("direction θ (°)")
    ax.set_ylabel("σ²(+) − σ²(−)  (px²)")
    ax.legend(fontsize=7)


def _test_set_numbers():
    """Blind-test medians (README Sec. 3.9), used to back the step-size and ridge advice."""
    import json
    p = os.path.join(os.path.dirname(__file__), "..", "validation", "data", "deepfocus_test_set.json")
    try:
        b = json.load(open(p))["by_step"]
        return dict(p5=b["+-5 um"]["test"]["phys"]["defocus_um_median"],
                    p10=b["+-10 um"]["test"]["phys"]["defocus_um_median"],
                    p5_ridge=b["+-5 um"]["test"]["hyb"]["defocus_um_median"])
    except Exception:
        return None


def _advice(res, step_um, ridge_on, offer_ridge):
    """Extra advice learned on the blind test location (Sec. 3.9)."""
    t = _test_set_numbers()
    if t is None or not res.get("ok"):
        return
    S = float(np.hypot(*res["ds"]))
    if abs(res["z_um"]) > 12 and step_um is not None and step_um < 20:
        st.info(f"Far from focus a larger step reads more accurately: on the blind test location the median defocus "
                f"error was {t['p5']:.1f} µm with a ±5 µm pair and {t['p10']:.1f} µm with a ±10 µm pair. Take the "
                "next pair with δ = 20 µm (±10 µm).")
    if offer_ridge and not ridge_on and S >= 1.0:
        st.info(f"This sample looks strongly astigmatic ({S:.1f} units). The ridge correction was trained on strongly "
                f"astigmatic states and helped there: on the blind test location it cut the ±5 µm defocus error from "
                f"{t['p5']:.1f} to {t['p5_ridge']:.1f} µm (it adds nothing when astigmatism is weak). Tick "
                "'Add the ridge correction' above to compare.")


def _report(res, cal):
    if not res.get("ok"):
        st.error("Could not measure the pair: " + res.get("reason", "unknown reason"))
        return
    S = float(np.hypot(*res["ds"]))
    acc = cal.get("accuracy", {})
    floor = acc.get("stig_resolution_units", 0.22)
    small_stig = S < 1.5 * floor
    a, b, c, d = st.columns(4)
    a.metric("Defocus of the pair midpoint", f"{res['z_um']:+.1f} µm")
    b.metric("Change working distance by", f"{res['dwd_um']:+.1f} µm")
    if small_stig:
        c.metric("Change stigmator X by", "leave", help=f"Reading {res['dstig'][0]:+.2f}: below what one pair resolves")
        d.metric("Change stigmator Y by", "leave", help=f"Reading {res['dstig'][1]:+.2f}: below what one pair resolves")
    else:
        c.metric("Change stigmator X by", f"{res['dstig'][0]:+.2f}")
        d.metric("Change stigmator Y by", f"{res['dstig'][1]:+.2f}")
    exp = F.expected_error(cal, res["z_um"], S)
    msg = f"Directions usable: {res['quality']} of 12 · method: {res['method']}."
    if exp:
        msg += (f" Expected error for a reading like this (±5 µm pair, median on unseen locations): "
                f"~{exp[0]:.1f} µm defocus, ~{exp[1]:.2f} stigmator units.")
    if res["quality"] < 6:
        st.warning("Fewer than 6 usable directions – the images are too blurred or noisy for a reliable reading. "
                   "Correct roughly by eye first, or use a larger focus step.")
        return
    if S > 4:
        st.warning(msg + " Astigmatism above ~4 units is outside the accurate range: apply this correction, "
                   "take a new pair and repeat – a second step is usually accurate.")
    elif abs(res["z_um"]) > 15:
        st.warning(msg + " Beyond ~15 µm of defocus the blur change saturates and the reading is off by ~3 µm: "
                   "apply the correction and take a second pair.")
    elif small_stig:
        st.success(msg + f" The stigmator reading ({S:.2f} units) is below the ~{floor:.2f}-unit resolution of one "
                   "image pair, so leave the stigmators as they are. Fix the working distance, then take a new pair "
                   "to confirm; trim the last tenths of a unit by eye if needed.")
    else:
        st.caption(msg + " Apply the correction, then take a new pair to confirm (DeepFocus needs ~3 rounds).")


def render():
    cal = F.load_calibration()
    st.markdown("### Calibrated on a real microscope (DeepFocus data)")
    if cal is None:
        st.info("Calibration file missing – run `python validation/deepfocus_calibration.py`.")
        return
    lo = cal.get("lolo_pm5", cal["lolo"])
    st.markdown(f"""
The geometric model above was fitted to **{cal['n_pairs']} image pairs from {cal['n_locations']} locations** of the
DeepFocus training set (Schubert, Saxena & Kornfeld, *Nat. Commun.* 15, 948 (2024); Zeiss Merlin, 1.5 kV, 1.5 nA,
In-lens SE, 10 nm pixels). Two images of the **same area** taken at slightly different focus are divided in Fourier
space, so the specimen cancels and only the change of blur in each direction θ remains:""")
    st.latex(r"\sigma_+^2(\theta)-\sigma_-^2(\theta)=\tfrac{\alpha^2}{4}\,\delta\,\big[\,2z+a_x\cos2\theta+"
             r"a_y\sin2\theta\,\big],\qquad \vec a = G\,(\vec s-\vec s_{best})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Convergence semi-angle α", f"{cal['alpha_mrad']:.1f} mrad")
    c2.metric("Astigmatism per stigmator unit", f"{cal['kappa_nm'] / 1e3:.1f} µm")
    c3.metric("Stigmator axes vs scan", f"{cal['theta0_deg']:.0f}°")
    ph, base = lo["phys"], lo.get("baseline", {})
    ex = cal.get("external")
    d1, d2 = st.columns(2)
    d1.metric("Training locations, left out (17)", f"{ph['z_med_um']:.1f} µm · {ph['stig_med']:.2f} u",
              help=f"Median error of one ±5 µm pair, each location predicted by a model fitted without it. "
                   f"Stigmator offsets 0.5–6.8 units. Uncorrected: {base.get('z_med_um', float('nan')):.1f} µm and "
                   f"{base.get('stig_med', float('nan')):.1f} units.")
    if ex:
        d2.metric(f"Validation set, frozen model ({ex['n_locations']})",
                  f"{ex['phys']['z_med_um']:.2f} µm · {ex['phys']['stig_med']:.2f} u",
                  help=f"Median error on {ex['n_pairs']} pairs from new locations, no refitting. Stigmators within "
                       f"±0.5 units. Uncorrected: {ex['baseline']['z_med_um']:.1f} µm and "
                       f"{ex['baseline']['stig_med']:.2f} units.")
    st.caption("Both are errors on locations the model never saw (physics model, one ±5 µm pair). The validation "
               "error is lower because its astigmatism is weak; for weak astigmatism the two sets agree "
               "(~0.6–0.9 µm, ~0.2 units). Defocus is read reliably; stigmator offsets below ~0.2 units cannot be "
               "resolved from one pair. README Sec. 3.7–3.8.")
    st.caption("δ = focus step between the two images, z = defocus of their midpoint, s = stigmator setting, "
               "G = stigmator matrix (scale × rotation). Held-out = leave-one-location-out: each location is "
               "predicted by a model that never saw it.")
    if os.path.exists(FIG14):
        with st.expander("Fig. 14 – calibration and held-out test"):
            st.image(FIG14, **FW)
    if os.path.exists(FIG15):
        with st.expander("Fig. 15 – external validation on 23 new locations"):
            st.image(FIG15, **FW)

    st.markdown("#### Focus assistant")
    st.markdown("Take two images of the same area at working distance **WD − δ/2** and **WD + δ/2** "
                "(e.g. ±5 µm, as DeepFocus does) with the same magnification, then upload them below.")
    mode = st.radio("Input", ["Try a simulated pair", "Upload my two images"], horizontal=True, key="fa_mode")
    if mode == "Upload my two images":
        u1, u2 = st.columns(2)
        f1 = u1.file_uploader("Image at WD − δ/2", type=["png", "tif", "tiff", "jpg"], key="fa_m")
        f2 = u2.file_uploader("Image at WD + δ/2", type=["png", "tif", "tiff", "jpg"], key="fa_p")
        a, b = st.columns(2)
        step = a.number_input("Focus step δ between the images (µm)", 0.5, 40.0, 10.0, 0.5, key="fa_d")
        px = b.number_input("Pixel size (nm)", 1.0, 100.0, float(cal["pixel_nm"]), 0.5, key="fa_px")
        ridge = st.checkbox("Add the ridge correction (experimental)", False, key="fa_ridge",
                            help="Learned on the strongly astigmatic training states. It helps when astigmatism is "
                                 "strong (blind test location, Sec. 3.9) but adds nothing when it is weak (validation "
                                 "set, Sec. 3.8), so the physics model is the default.")
        st.caption("The calibration (α, stigmator scale and axes) belongs to the DeepFocus Merlin at 1.5 kV; on "
                   "another microscope the defocus reading is approximate and the stigmator units will differ.")
        if f1 and f2:
            i1, i2 = _load_gray(f1), _load_gray(f2)
            if i1.shape != i2.shape:
                st.error(f"The two images differ in size ({i1.shape} vs {i2.shape}); use the same frame size.")
                return
            res = F.invert_pair(F.directional_psd(i1), F.directional_psd(i2), step * 1e3, cal, pixel_nm=px,
                                 use_ml=ridge)
            _report(res, cal)
            _advice(res, step, ridge, offer_ridge=True)
            if res.get("ok"):
                fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
                ax[0].imshow(i1, cmap="gray")
                ax[1].imshow(i2, cmap="gray")
                for x, t in zip(ax[:2], ("WD − δ/2", "WD + δ/2")):
                    x.set_title(t, fontsize=9)
                    x.axis("off")
                _polar(res, cal, ax[2])
                fig.tight_layout()
                st.pyplot(fig)
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        z = st.slider("True defocus z (µm)", -20.0, 20.0, 6.0, 0.5, key="fa_z")
        sx = st.slider("True stigmator offset X", -5.0, 5.0, 1.5, 0.1, key="fa_sx")
        sy = st.slider("True stigmator offset Y", -5.0, 5.0, -1.0, 0.1, key="fa_sy")
        step = st.select_slider("Focus step δ (µm)", [2, 4, 10, 20], 10, key="fa_step")
        noise = st.slider("Detector noise (grey levels)", 4, 40, 12, key="fa_n")
    rng = np.random.default_rng(3)
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(rng.normal(size=(512, 512)), 2) + 0.6 * gaussian_filter(rng.normal(size=(512, 512)), 7)
    img = 128 + img / img.std() * 40
    im_m, im_p = F.synthetic_pair(img, z * 1e3, (sx, sy), step * 1e3, cal, noise=noise, seed=4)
    # the ridge correction is trained on real-image artefacts, so a simulated pair uses the physics alone
    res = F.invert_pair(F.directional_psd(im_m), F.directional_psd(im_p), step * 1e3, cal, use_ml=False)
    with c2:
        fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
        for x, im, t in zip(ax[:2], (im_m, im_p), ("WD − δ/2", "WD + δ/2")):
            x.imshow(im, cmap="gray", vmin=0, vmax=255)
            x.set_title(t, fontsize=9)
            x.axis("off")
        if res.get("ok"):
            _polar(res, cal, ax[2])
        fig.tight_layout()
        st.pyplot(fig)
    _report(res, cal)
    _advice(res, step, False, offer_ridge=False)
    if res.get("ok"):
        st.caption(f"Truth: z = {z:+.1f} µm, offset = ({sx:+.1f}, {sy:+.1f}) → ideal correction "
                   f"WD {-z:+.1f} µm, stigmator ({-sx:+.2f}, {-sy:+.2f}). With little astigmatism the reading is within "
                   "a few %; with strong astigmatism it reads low (the very elliptical blur is averaged over 15° "
                   "direction bins), so apply the correction and take a second pair – as on a real microscope.")
