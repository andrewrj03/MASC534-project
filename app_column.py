"""'SEM column' tab: clickable SEM column schematic; every component has a detailed explanation,
its governing equations and a live physics simulation (models in semtwin/components.py)."""
from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

from theme import FW  # noqa: E402

from semtwin import components as cp
from semtwin.materials import get_material, material_names
from semtwin.montecarlo import simulate, Layer
from semtwin.analytical import kanaya_okayama_range_um
from semtwin.optics import SOURCES, probe_diameter_nm, optimal_probe

import json

ASSET = os.path.join(os.path.dirname(__file__), "assets", "sem_column.png")
with open(os.path.join(os.path.dirname(__file__), "assets", "sem_column_hotspots.json")) as _f:
    HOTSPOTS = {k: tuple(v) for k, v in json.load(_f)["hotspots"].items()}   # pixel (x, y) on the drawing
NAMES = list(HOTSPOTS)


# Where every plotted curve comes from (numbers in [ ] = README §6 references; links there).
GRAPH_SOURCES = {
    "gun": "Curves: Richardson–Dushman law J = λ_R A₀ T² exp(−W/kT) (Dushman 1923 [46]) with Schottky barrier "
           "lowering ΔW = √(e³F/4πε₀) (Reimer 1998 ch. 2 [19]); cold FEG: elementary Fowler–Nordheim form "
           "(Fowler & Nordheim 1928 [47]). Work function, λ_R and temperature per source: Goldstein et al. 2018 "
           "Table 2.1 [8] and Reimer ch. 2 [19]. Langmuir brightness limit: Langmuir 1937 [49].",
    "anode": "Exact relativistic kinematics and de Broglie wavelength with CODATA constants (Reimer 1998 ch. 2 [19]; "
             "Williams & Carter 2009 ch. 1 [31]); dashed curve = classical v = √(2eV/m₀).",
    "lens_f": "Exact focal length of Glaser's bell-shaped field (Glaser 1941 [48]); weak-lens (thin-lens integral) "
              "approximation: Hawkes & Kasper 1989 [20]. Pole-piece width and NI range are illustrative.",
    "ray": "Paraxial thin-lens imaging with the Glaser focal lengths above; lens positions (C1 at 100 mm, C2 at 200 mm, "
           "objective at 300 mm) and the source sizes (Goldstein Table 2.1 [8]) set the scale – an illustration, "
           "not a specific instrument.",
    "aperture": "α = r_ap / D; depth of field = blur / α (Goldstein et al. 2018 ch. 5 [8]); probe current from "
                "brightness conservation I = (π²/4) B d² α² (Reimer ch. 2 [19]) with the source brightness "
                "calibrated to the Apreo 2 datasheet [34].",
    "stigmator": "Images are simulated, not measured: a synthetic test specimen blurred by the geometric-optics "
                 "astigmatic spot (line foci, circle of least confusion: Williams & Carter 2009 Sec. 6.6 [31]; "
                 "Reimer [19]). The calibrated section below uses measured images: DeepFocus training data (Schubert, Saxena & "
                 "Kornfeld, Nat. Commun. 15, 948 (2024) [50]), fitted in validation/deepfocus_calibration.py.",
    "raster": "Schematic drawing (no data).",
    "objective": "FW50 probe diameter: source, diffraction, Cs and Cc terms added by the Barth & Kruit 1996 rule "
                 "[32] as given by Hagen & Kruit 2009 [33]; FEG brightness, Cs and Cc calibrated to the Apreo 2 "
                 "datasheet [34]; W and LaB₆ use generic 2 mm pinhole-lens values.",
    "inlens_radial": "SE1: Gaussian of the probe FWHM. SE2: BSE exit radii from this project's Monte Carlo (Joy 1995 "
                     "[1]) with SE2/SE1 = βη, β = 2 (Seiler 1983 [11]). The 5× in-lens SE2 suppression is an "
                     "assumption for illustration, not a measured value.",
    "inlens_split": "Chung & Everhart 1974 SE energy distribution [23] and its closed-form cumulative fraction; "
                    "T1/T2/T3 roles: Thermo Fisher Trinity white paper [29]. The T3 cut-off energy is a user setting.",
    "etd": "Chung & Everhart 1974 SE energy distribution, peak at φ/3 [23].",
    "bse": "Histogram from this project's Monte Carlo (screened Rutherford + Joy–Luo stopping: Joy 1995 [1], "
           "Joy & Luo 1989 [5]); the dead-layer threshold is a user setting (diode physics: Radzimski 1987 [43]).",
    "sample": "All three panels from this project's Monte Carlo: screened-Rutherford elastic scattering with "
              "Thomas–Fermi screening (Joy 1995 [1]), Joy–Luo stopping power [5] (or Bethe), mean ionisation "
              "energy Berger–Seltzer or Bloch. Kanaya–Okayama range [2] for the metric. Validated against measured "
              "η in README §3.1.",
    "xray": "K-shell ionisations tallied along the Monte Carlo trajectories with a Bethe-type ionisation cross "
            "section (Goldstein et al. 2018 [8]); generated X-rays only – no absorption or fluorescence.",
    "vacuum": "Unscattered fraction exp(−m), m = σ_T p L / kT (Beer–Lambert; MASC 534 Lec 7 [28]) with σ_T from the "
              "same screened-Rutherford cross section as the Monte Carlo (Joy 1995 [1]); skirt radius metric: "
              "Danilatos 1988 [22].",
}


def _graph_src(key):
    st.caption(f"**Graph source.** {GRAPH_SOURCES[key]}")


def _fig(w=5.2, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.grid(alpha=0.3)
    return fig, ax


def _font(px):
    """Bold TrueType font that exists everywhere: matplotlib ships DejaVu Sans with every install."""
    import matplotlib
    for path in (os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf"),
                 "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


@st.cache_data(show_spinner=False)
def _annotated(selected: str):
    im = Image.open(ASSET).convert("RGB")
    d = ImageDraw.Draw(im)
    k = im.width / 900.0                      # drawing units -> pixels (image is rendered at 2x)
    font = _font(int(25 * k))
    for i, (name, (x, y)) in enumerate(HOTSPOTS.items(), 1):
        on = name == selected
        r = (26 if on else 23) * k
        d.ellipse([x - r + 3 * k, y - r + 4 * k, x + r + 3 * k, y + r + 4 * k], fill=(20, 33, 61))   # shadow
        d.ellipse([x - r, y - r, x + r, y + r], fill=(26, 167, 236) if on else (224, 17, 95),
                  outline="white", width=int(4 * k))
        d.text((x, y), str(i), fill="white", font=font, anchor="mm")
    return im


def _picker():
    if "comp" not in st.session_state:
        st.session_state["comp"] = "Electron gun"
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates
    except ImportError:
        streamlit_image_coordinates = None
    img = _annotated(st.session_state["comp"])
    if streamlit_image_coordinates is not None:
        st.caption("Click a numbered marker on the microscope (or use the list below).")
        val = streamlit_image_coordinates(img, width=600, key="sem_click")
        if val:
            sx = img.width / val["width"]
            x, y = val["x"] * sx, val["y"] * sx
            name, (hx, hy) = min(HOTSPOTS.items(), key=lambda kv: (kv[1][0] - x) ** 2 + (kv[1][1] - y) ** 2)
            if (hx - x) ** 2 + (hy - y) ** 2 < (34 * img.width / 900) ** 2 and name != st.session_state["comp"]:
                st.session_state["comp"] = name
                st.rerun()
    else:
        st.image(img, **FW)
        st.caption("Install `streamlit-image-coordinates` to click directly on the picture.")
    st.caption("Original schematic drawn for this project (app/assets/make_sem_schematic.py); not to scale.")
    choice = st.selectbox("Component", NAMES, index=NAMES.index(st.session_state["comp"]),
                          format_func=lambda n: f"{NAMES.index(n) + 1}. {n}")
    if choice != st.session_state["comp"]:
        st.session_state["comp"] = choice
    return st.session_state["comp"]


# ======================================================================== component pages
def gun():
    st.markdown("""
**What it does.** The gun is the electron source. A cathode emits electrons, a negatively biased
**Wehnelt** cap (thermionic guns) or an **extractor** electrode (field-emission guns) shapes the emission,
and the accelerating field forms a first **crossover** – the effective source that the rest of the column
demagnifies onto the specimen. The two figures of merit are **brightness** *B* (current per area per
solid angle, conserved along the column) and **energy spread** Δ*E* (which sets chromatic blur).

**Physics.** *Thermionic* sources (W, LaB₆) are heated until electrons in the Fermi–Dirac tail exceed the
work function *W* (Richardson–Dushman). A *Schottky* source applies a strong field to lower the barrier
by √(e³F/4πε₀) and is heated moderately. A *cold field emitter* uses a sharp tip (r ≈ 100 nm) so that
F ≈ 5 V/nm makes the barrier thin enough for quantum tunnelling (Fowler–Nordheim).""")
    st.latex(r"J_{th}=\lambda_R A_0T^2e^{-W/k_BT}\qquad \Delta W=\sqrt{\tfrac{e^3F}{4\pi\varepsilon_0}}"
             r"\qquad J_{FN}=\frac{aF^2}{W}e^{-bW^{3/2}/F}")
    st.latex(r"\beta_{max}=\frac{J}{\pi}\Big(1+\frac{eV}{k_BT}\Big)\ \ \text{(Langmuir)}\qquad"
             r"\Delta E_{thermal}\approx2.45\,k_BT")
    c1, c2 = st.columns(2)
    with c1:
        kind = st.selectbox("Source", list(cp.GUNS), index=2, key="g_kind")   # Schottky FEG, as on every other page
        g = cp.GUNS[kind]
        V = st.slider("Accelerating voltage (kV)", 1.0, 30.0, 20.0, key="g_V") * 1e3
        if g["lam"] is not None:
            T = st.slider("Cathode temperature (K)", 1200, 3000, int(g["T"]), 10, key="g_T")
            W = st.slider("Work function W (eV)", 2.0, 5.0, float(g["W"]), 0.05, key="g_W")
            F = st.slider("Surface field F (V/nm) – Schottky lowering", 0.0, 2.0,
                          1.0 if "Schottky" in kind else 0.0, 0.05, key="g_F") * 1e9
            Weff = W - cp.schottky_lowering_eV(F)
            J = cp.richardson_J(T, Weff, g["lam"])
        else:
            T = 300
            W = st.slider("Work function W (eV)", 3.5, 5.0, 4.5, 0.05, key="g_Wc")
            F = st.slider("Tip field F (V/nm)", 2.0, 8.0, 5.0, 0.1, key="g_Fc") * 1e9
            Weff = W
            J = cp.fowler_nordheim_J(F, W)
    with c2:
        Bmax = cp.langmuir_brightness(J, V, T) if g["lam"] is not None else np.nan
        st.metric("Emission current density J", f"{J / 1e4:.3g} A/cm²")
        st.metric("Effective barrier W − ΔW", f"{Weff:.2f} eV")
        if g["lam"] is not None:
            st.metric("Langmuir brightness limit", f"{Bmax:.2e} A m⁻² sr⁻¹")
            st.metric("Thermal energy spread (2.45 kT)", f"{cp.thermal_energy_spread_eV(T):.2f} eV")
        st.metric("Typical measured brightness at 20 kV", f"{g['B20']:.0e} A m⁻² sr⁻¹")
        st.caption(f"Typical: source size {g['src_um']} µm, ΔE ≈ {g['dE']} eV (Boersch effect broadens the thermal "
                   f"value), lifetime {g['life']}, gun vacuum {g['vac']}.")
    fig, ax = _fig()
    if g["lam"] is not None:
        Ts = np.linspace(1200, 3000, 200)
        for nm, gg in cp.GUNS.items():
            if gg["lam"]:
                # the selected source uses the sliders' W and F; the others their typical W, and the Schottky
                # source its typical extraction field (1 V/nm) so its curve includes the barrier lowering
                Wc = W if nm == kind else gg["W"]
                Fc = F if nm == kind else (1e9 if "Schottky" in nm else 0.0)
                lab = nm + (f" (F = {Fc / 1e9:g} V/nm)" if Fc > 0 else "")
                ax.semilogy(Ts, cp.richardson_J(Ts, Wc - cp.schottky_lowering_eV(Fc), gg["lam"]) / 1e4, label=lab)
        ax.axvline(T, color="k", ls=":")
        ax.plot([T], [J / 1e4], "ko", ms=5, label="current setting")
        ax.set_xlabel("Temperature (K)")
        ax.set_title("Richardson–Dushman emission")
    else:
        Fs = np.linspace(2e9, 8e9, 200)
        ax.semilogy(Fs / 1e9, cp.fowler_nordheim_J(Fs, W) / 1e4)
        ax.axvline(F / 1e9, color="k", ls=":")
        ax.plot([F / 1e9], [J / 1e4], "ko", ms=5, label="current setting")
        ax.set_xlabel("Field (V/nm)")
        ax.set_title("Fowler–Nordheim tunnelling")
    ax.set_ylabel("J (A/cm²)")
    ax.legend(fontsize=7)
    st.pyplot(fig)
    _graph_src("gun")
    st.info("Why it matters: probe current at a given probe size scales with B (I ∝ B d² α²), so a FEG "
            "delivers ~1000× more current into a 2 nm probe than tungsten – see objective lens and Fig. 5.")


def anode():
    st.markdown("""
**What it does.** The anode sits at ground; the cathode at −*V*. Electrons gain kinetic energy *eV* and pass
through a hole in the anode. Above ~10 kV their speed is a large fraction of *c*, so relativistic mechanics
is required for wavelength, lens focusing (which depends on the relativistically corrected potential *V\\**)
and scan deflection.""")
    st.latex(r"\gamma=1+\frac{eV}{m_0c^2},\quad \frac{v}{c}=\sqrt{1-\gamma^{-2}},\quad "
             r"V^*=V\Big(1+\frac{eV}{2m_0c^2}\Big),\quad \lambda=\frac{h}{\sqrt{2m_0eV^*}}")
    V = st.slider("Accelerating voltage (kV)", 0.2, 30.0, 20.0, key="a_V") * 1e3
    g, b, lam, Vs = cp.relativistic(V)
    c = st.columns(4)
    c[0].metric("v / c", f"{b:.4f}")
    c[1].metric("γ", f"{g:.4f}")
    c[2].metric("λ (pm)", f"{lam * 1e3:.3f}")
    c[3].metric("Non-relativistic v/c error", f"{(cp.nonrel_beta(V) / b - 1) * 100:+.2f} %")
    Vg = np.linspace(200, 30000, 300)
    _, bb, ll, _ = cp.relativistic(Vg)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(Vg / 1e3, bb, label="relativistic")
    ax[0].plot(Vg / 1e3, cp.nonrel_beta(Vg), "--", label="classical")
    ax[0].set_xlabel("kV")
    ax[0].set_ylabel("v/c")
    ax[0].legend()
    ax[1].plot(Vg / 1e3, ll * 1e3)
    ax[1].set_xlabel("kV")
    ax[1].set_ylabel("λ (pm)")
    for a in ax:
        a.grid(alpha=0.3)
        a.axvline(V / 1e3, color="k", ls=":")
    st.pyplot(fig)
    _graph_src("anode")
    st.info("Diffraction is not what limits SEM resolution: λ ≈ 8.6 pm at 20 kV, but the probe is ~nm "
            "because aperture angles are tiny (α ~ 10 mrad) and aberrations dominate.")


def _lens_page(which):
    if which == "c1":
        st.markdown("""
**What it does.** Condenser lens 1 is the first **magnetic lens** below the gun. It forms a demagnified image
(crossover) of the source. Stronger excitation → shorter focal length → stronger demagnification → smaller
probe but *less current*, because more of the beam is intercepted by the aperture. On most SEMs this is the
**"spot size"** knob.""")
    else:
        st.markdown("""
**What it does.** Condenser lens 2 further demagnifies the crossover and, together with C1, sets the
probe current / probe size trade-off and the beam angle entering the objective. Some columns use C2 to vary the
beam current at fixed convergence angle.""")
    st.markdown("""
**Physics.** A magnetic lens is a coil in an iron shroud whose gap concentrates an axially symmetric field.
An off-axis electron experiences a Lorentz force (*v* × *B*) that both rotates it about the axis (Larmor
rotation – the image rotates with focus) and pushes it towards the axis, i.e. focusing. Modelled with
Glaser's bell-shaped field, the focal length follows exactly from the coil excitation *NI* and pole-piece
half-width *a*. In the weak-lens limit 1/*f* ∝ (*NI*)²/*V\\** – doubling the kV needs √2 more ampere-turns.""")
    st.latex(r"B(z)=\frac{B_0}{1+(z/a)^2},\ B_0=\frac{\mu_0NI}{\pi a};\quad k^2=\frac{eB_0^2a^2}{8m_0V^*};"
             r"\quad f=\frac{a}{\sin(\pi/\sqrt{1+k^2})}")
    st.latex(r"\frac1f\Big|_{weak}=\frac{e}{8m_0V^*}\int B^2dz=\frac{e\mu_0^2(NI)^2}{16\pi m_0aV^*}\qquad"
             r"\theta_{rot}=\sqrt{\frac{e}{8m_0V^*}}\,\mu_0NI")
    c1, c2 = st.columns(2)
    with c1:
        V = st.slider("Accelerating voltage (kV)", 1.0, 30.0, 20.0, key=f"{which}_V") * 1e3
        NI = st.slider("Lens excitation NI (ampere-turns)", 300, 3000, 1200 if which == "c1" else 900, 10,
                       key=f"{which}_NI")
        a = st.slider("Pole-piece half-width a (mm)", 1.0, 10.0, 5.0, 0.5, key=f"{which}_a") * 1e-3
        L = cp.glaser_lens(NI, a, V)
        other_NI = st.slider("Other condenser excitation (A-t)", 300, 3000, 900 if which == "c1" else 1200, 10,
                             key=f"{which}_NI2")
        L2 = cp.glaser_lens(other_NI, 5e-3, V)
        f1, f2 = (L["f_exact_m"], L2["f_exact_m"]) if which == "c1" else (L2["f_exact_m"], L["f_exact_m"])
        src = st.selectbox("Source", list(cp.GUNS), index=2, key=f"{which}_src")
        g = cp.GUNS[src]
    with c2:
        st.metric("Peak field B₀", f"{L['B0_T'] * 1e3:.0f} mT")
        st.metric("Focal length (exact Glaser)", f"{L['f_exact_m'] * 1e3:.2f} mm")
        st.metric("Focal length (weak-lens approx.)", f"{L['f_weak_m'] * 1e3:.2f} mm",
                  f"{(L['f_weak_m'] / L['f_exact_m'] - 1) * 100:+.0f} % vs exact")
        st.metric("Image rotation", f"{L['rotation_deg']:.0f}°")
        sysd = cp.condenser_system(g["src_um"] * 1e-6, f1, f2)
        st.metric("Total demagnification (C1·C2·obj)", f"{1 / sysd['M']:.0f}×" if np.isfinite(sysd["M"]) and sysd["M"] > 0 else "no real crossover")
        if np.isfinite(sysd["d_probe_m"]):
            st.metric("Geometric (demagnified source) probe", f"{sysd['d_probe_m'] * 1e9:.3g} nm")
            alpha = 10e-3
            I = cp.probe_current_A(g["B20"] * V / 2e4, sysd["d_probe_m"], alpha)
            st.metric("Probe current at α = 10 mrad (brightness conservation)", f"{I * 1e9:.3g} nA")
    _ray_diagram(sysd, f1, f2, g["src_um"] * 1e-6)
    st.caption("Thin-lens ray trace (not to scale laterally) of C1 → C2 → objective with the exact Glaser focal "
               "lengths. Rays from the centre and edge of the source show how each lens shrinks the crossover. "
               "If a lens is too weak (f > object distance) no real crossover forms.")
    fig, ax = _fig(5.5, 3)
    NIs = np.linspace(200, 3000, 200)
    ax.plot(NIs, [cp.glaser_lens(n, a, V)["f_exact_m"] * 1e3 for n in NIs], label="exact Glaser")
    ax.plot(NIs, [cp.glaser_lens(n, a, V)["f_weak_m"] * 1e3 for n in NIs], "--", label="weak-lens")
    ax.set_yscale("log")
    ax.set_xlabel("NI (A-turns)")
    ax.set_ylabel("f (mm)")
    ax.axvline(NI, color="k", ls=":")
    ax.legend()
    ax.set_title("Weak-lens formula fails as the lens gets strong (k² ≳ 0.3)")
    st.pyplot(fig)
    _graph_src("lens_f")


def _ray_diagram(sysd, f1, f2, d_src):
    """Paraxial thin-lens ray trace (z in mm; lateral scale exaggerated: source half-height = 1 unit)."""
    z_src, z1, z2, z_obj, z_spec = (np.array(sysd["z"]) * 1e3)
    c2 = sysd["c2"] * 1e3
    u3 = z_obj - c2
    f3 = 1 / (1 / u3 + 1 / (z_spec - z_obj)) if 0 < u3 < np.inf else np.inf
    lenses = [(z1, f1 * 1e3, "C1"), (z2, f2 * 1e3, "C2"), (z_obj, f3, "Objective")]
    fig, ax = plt.subplots(figsize=(4.4, 5.2))
    rays = []
    for x0, col in [(0.0, "C0"), (1.0, "C3")]:
        for s0 in (-0.03, 0.0, 0.03):
            x, sl, z = x0, s0, z_src
            xs, zs = [x], [z]
            for zl, fl, _ in lenses:
                x += sl * (zl - z)
                z = zl
                xs.append(x)
                zs.append(z)
                if np.isfinite(fl):
                    sl -= x / fl
            x += sl * (z_spec - z)
            xs.append(x)
            zs.append(z_spec)
            rays.append((xs, zs, col))
    X = max(max(abs(v) for v in r[0]) for r in rays) * 1.15
    for xs, zs, col in rays:
        ax.plot(xs, zs, color=col, lw=0.8)
    for zl, fl, nm in lenses:
        ax.add_patch(Ellipse((0, zl), 2 * X * 0.9, 6, fc="#f0c040", ec="k", alpha=0.5, zorder=0))
        ax.text(X * 1.02, zl, f"{nm}\nf = {fl:.1f} mm" if np.isfinite(fl) else nm, va="center", fontsize=7)
    for zc, nm in [(sysd["c1"] * 1e3, "crossover 1"), (c2, "crossover 2")]:
        if np.isfinite(zc) and zc < z_spec:
            ax.axhline(zc, color="grey", ls=":", lw=0.7)
            ax.text(-X, zc, nm, fontsize=6, va="bottom")
    ax.axhline(z_spec, color="k", lw=1.5)
    ax.text(-X, z_spec + 2, "specimen", fontsize=7, va="top")
    ax.text(-X, z_src, "source", fontsize=7, va="bottom")
    ax.set_ylim(z_spec + 14, z_src - 12)
    ax.set_xlim(-X, X * 1.6)
    ax.set_ylabel("z (mm)")
    ax.set_xticks([])
    ax.set_title("Ray diagram (blue: axial point, red: source edge)", fontsize=8)
    st.pyplot(fig)
    _graph_src("ray")


def condenser1():
    _lens_page("c1")


def condenser2():
    _lens_page("c2")


def aperture():
    st.markdown("""
**What it does.** A thin metal disc with a precise hole (typically 10–100 µm) selects the beam
**convergence semi-angle** α. It removes off-axis electrons that would suffer large aberrations, and so
controls the trade-off between probe current, resolution and **depth of field**. Small apertures give
large depth of field (great for rough samples) but little current.""")
    st.latex(r"\alpha=\frac{r_{ap}}{D_{ap\to spec}},\qquad I_p=\frac{\pi^2}{4}B\,d^2\alpha^2,\qquad "
             r"D_{field}=\frac{\delta_{blur}}{\alpha}")
    c1, c2 = st.columns(2)
    with c1:
        d_ap = st.slider("Aperture diameter (µm)", 5, 150, 30, key="ap_d")
        dist = st.slider("Aperture-to-specimen distance (mm)", 5.0, 40.0, 15.0, key="ap_D")
        pix = st.slider("Acceptable blur = pixel size (nm)", 1.0, 200.0, 10.0, key="ap_pix")
        src = st.selectbox("Source", list(SOURCES), index=2, key="ap_src")
        V = st.slider("kV", 1.0, 30.0, 15.0, key="ap_V")
    alpha = cp.aperture_alpha(d_ap * 1e-6 / 2, dist * 1e-3)
    S = SOURCES[src]
    B = S.brightness_ref * V / S.E_ref_keV
    dg = 5e-9
    with c2:
        st.metric("Convergence semi-angle α", f"{alpha * 1e3:.2f} mrad")
        st.metric("Depth of field", f"{cp.depth_of_field_m(pix * 1e-9, alpha) * 1e6:.1f} µm")
        st.metric("Current into a 5 nm Gaussian probe", f"{cp.probe_current_A(B, dg, alpha) * 1e9:.3g} nA")
        dp, parts = probe_diameter_nm(1e-10, V, alpha, S)
        st.metric("Probe diameter at 100 pA (Eq. 8)", f"{float(dp):.2f} nm")
    das = np.linspace(5, 150, 150)
    al = das * 1e-6 / 2 / (dist * 1e-3)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].loglog(das, cp.depth_of_field_m(pix * 1e-9, al) * 1e6)
    ax[0].set_xlabel("aperture Ø (µm)")
    ax[0].set_ylabel("depth of field (µm)")
    ax[1].loglog(das, cp.probe_current_A(B, dg, al) * 1e9)
    ax[1].set_xlabel("aperture Ø (µm)")
    ax[1].set_ylabel("I into 5 nm probe (nA)")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.axvline(d_ap, color="k", ls=":")
    st.pyplot(fig)
    _graph_src("aperture")


def stigmator():
    st.markdown("""
**What it does.** Imperfect pole-piece machining, magnetic inhomogeneity, dirty apertures and charging make the
objective focus more strongly in one direction than in the perpendicular one (**two-fold axial astigmatism**).
Instead of one focus the beam then has two perpendicular **line foci** separated along the axis by the astigmatic
difference Δ*F*; half-way between them the spot is round but enlarged (the **circle of least confusion**). The
stigmator is an octupole of small coils that adds an adjustable quadrupole field (*X* and *Y* components) of
opposite sign. **Symptom:** above and below focus, features smear in two perpendicular directions; when the
stigmators are set correctly, defocus only blurs evenly.""")
    st.latex(r"\vec A_{res}=\Delta F\,(\cos2\phi,\ \sin2\phi)-(s_x,s_y),\qquad "
             r"d_{u,v}=2\alpha\,\Big|z\pm\tfrac{|\vec A_{res}|}{2}\Big|,\qquad d_{least\ confusion}=\alpha\,|\vec A_{res}|")
    c1, c2 = st.columns([1, 2])
    with c1:
        A = st.slider("Lens astigmatism ΔF (nm)", 0, 3000, 1500, 50, key="st_A")
        phi = st.slider("Astigmatism direction φ (°)", 0, 180, 30, key="st_phi")
        sx = st.slider("Stigmator X", -3000, 3000, 0, 50, key="st_x")
        sy = st.slider("Stigmator Y", -3000, 3000, 0, 50, key="st_y")
        z = st.slider("Focus offset z (nm, 0 = best focus)", -3000, 3000, 0, 50, key="st_z")
        alpha = st.slider("α (mrad)", 1.0, 20.0, 8.0, key="st_al") * 1e-3
        d0 = 2.0
        dmaj, dmin, ang, Ares = cp.astigmatic_probe(d0, A, phi, sx, sy, alpha, z)
        st.metric("Residual astigmatism ΔF", f"{Ares:.0f} nm")
        st.metric("Spot diameter long / short", f"{dmaj:.1f} / {dmin:.1f} nm")
        st.caption(f"Perfect correction: X = {A * np.cos(2 * np.radians(phi)):.0f}, "
                   f"Y = {A * np.sin(2 * np.radians(phi)):.0f}. Move the focus slider either side of 0: "
                   "the smear rotates by 90° – the classic sign of astigmatism.")
    with c2:
        img = cp.test_specimen()
        px_nm = 1.5
        to_sigma = 1 / 2.355                       # diameter (FWHM) -> Gaussian sigma
        ideal = cp.anisotropic_blur(img, d0 * to_sigma / px_nm, d0 * to_sigma / px_nm, 0)
        cur = cp.anisotropic_blur(img, dmaj * to_sigma / px_nm, dmin * to_sigma / px_nm, ang)
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
        ax[0].imshow(ideal, cmap="gray")
        ax[0].set_title("Stigmated, in focus", fontsize=9)
        ax[1].imshow(cur, cmap="gray")
        ax[1].set_title(f"Current setting (ΔF = {Ares:.0f} nm, z = {z} nm)", fontsize=9)
        for a in ax:
            a.axis("off")
        st.pyplot(fig)
        _graph_src("stigmator")
        st.caption("Simulated 'gold-on-carbon' test specimen (1.5 nm pixels) blurred by the elliptical spot "
                   "(each axis treated as a Gaussian of that FWHM).")
    from app_focus import render as render_focus
    render_focus()


def scan_coils():
    st.markdown("""
**What it does.** Two sets of deflection coils (double deflection) tilt the beam so that it pivots about a
point near the objective and rasters across the sample line by line. The signal recorded at each pixel builds
the image; **magnification is purely geometric** – the ratio of displayed width to scanned width. Pixel size
and dwell time are set here, so the scan determines sampling (Nyquist) and dose per pixel.""")
    st.latex(r"\tan\theta=\frac{FOV}{2L},\qquad \sin\theta=\frac{e\,(Bl)}{p},\ p=\gamma m_0v,\qquad "
             r"M=\frac{w_{display}}{FOV},\quad \text{pixel}=\frac{FOV}{N}")
    c1, c2 = st.columns(2)
    with c1:
        fov = st.select_slider("Field of view (µm)", [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], 2, key="sc_f")
        WD = st.slider("Working distance (mm)", 2.0, 30.0, 10.0, key="sc_wd")
        V = st.slider("kV", 1.0, 30.0, 15.0, key="sc_V") * 1e3
        N = st.select_slider("Pixels per line", [256, 512, 1024, 2048, 4096], 1024, key="sc_N")
        dwell = st.select_slider("Dwell (µs)", [0.05, 0.1, 0.3, 1, 3, 10, 30], 1, key="sc_dw")
        probe = st.slider("Probe diameter (nm)", 0.5, 50.0, 5.0, key="sc_p")
    th, Bl = cp.scan_deflection(fov * 1e-6, WD * 1e-3, V)
    px = fov * 1e3 / N
    with c2:
        st.metric("Magnification (127 mm display)", f"{cp.magnification(fov * 1e-6):,.0f}×")
        st.metric("Deflection half-angle", f"{np.degrees(th) * 1e3:.2f} mdeg")
        st.metric("Required ∫B dl", f"{Bl * 1e6:.3f} µT·m")
        st.metric("Pixel size", f"{px:.2f} nm")
        st.metric("Frame time", f"{N * N * dwell * 1e-6:.2f} s")
        if px > probe / 2:
            st.warning(f"Under-sampled: pixel ({px:.1f} nm) > probe/2 ({probe / 2:.1f} nm) – detail between "
                       "pixels is lost and aliasing can occur. 'Empty' magnification is the opposite case.")
        else:
            st.success("Pixel ≤ probe/2: sampling satisfies Nyquist for the probe size.")
    fig, ax = plt.subplots(figsize=(4, 3))
    n = 8
    for i in range(n):
        ax.plot([0, 1], [i, i], color="C0", lw=1.5)
        if i < n - 1:
            ax.plot([1, 0], [i, i + 1], color="C3", lw=0.6, ls="--")
    ax.invert_yaxis()
    ax.set_title("Raster: lines (blue) + flyback (red)", fontsize=9)
    ax.axis("off")
    st.pyplot(fig)
    _graph_src("raster")


def objective():
    st.markdown("""
**What it does.** The final, strongest lens focuses the demagnified crossover onto the specimen. Its
**spherical aberration** (*C*s: outer rays focus too strongly) and **chromatic aberration** (*C*c: slower
electrons focus more strongly) together with diffraction and the finite source size set the smallest
achievable probe. Shorter working distance → smaller *C*s, *C*c → better resolution. Immersion
("in-lens") and snorkel designs place the sample in the lens field to shrink *C*s further.""")
    st.latex(r"d_I=\tfrac{1}{\alpha}\sqrt{\tfrac{4I_p}{\pi^2B_rV}},\ d_A=\tfrac{0.54\lambda}{\alpha},\ "
             r"d_S=0.18C_s\alpha^3,\ d_C=0.34C_c\tfrac{\Delta E}{eV}\alpha")
    st.latex(r"d_p=\sqrt{\Big[d_I^{1.3}+\big(d_A^4+d_S^4\big)^{1.3/4}\Big]^{2/1.3}+d_C^2}\quad"
             r"\text{(FW50, Barth \& Kruit 1996)}")
    c1, c2 = st.columns(2)
    with c1:
        src = st.selectbox("Source", list(SOURCES), index=2, key="ob_src")
        V = st.select_slider("kV", [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0], 5.0, key="ob_V")
        Ip = st.select_slider("Probe current", [6.3e-12, 25e-12, 1e-10, 4e-10, 1.6e-9, 6.4e-9, 13e-9],
                              1e-10, format_func=lambda x: f"{x * 1e12:g} pA" if x < 1e-10 else f"{x * 1e9:g} nA",
                              key="ob_I")
        S_def = SOURCES[src]
        Cs = st.slider("Cs (mm)", 0.05, 10.0, float(S_def.Cs_mm), key=f"ob_cs_{src}")
        Cc = st.slider("Cc (mm)", 0.05, 10.0, float(S_def.Cc_mm), key=f"ob_cc_{src}")
        st.caption("Defaults: effective values calibrated to the Apreo 2 datasheet for FEG sources; generic "
                   "pinhole-lens values (2 mm) for W and LaB6.")
    S0 = SOURCES[src]
    S = type(S0)(S0.name, S0.brightness_ref, S0.E_ref_keV, S0.energy_spread_eV, Cs, Cc)
    al = np.logspace(-3.5, -1.2, 300)
    d, parts = probe_diameter_nm(Ip, V, al, S)
    dopt, aopt, popt = optimal_probe(Ip, V, S)
    with c2:
        st.metric("Optimum probe diameter", f"{dopt:.2f} nm")
        st.metric("Optimum α", f"{aopt * 1e3:.2f} mrad")
        st.metric("Dominant term at optimum", max(popt, key=popt.get))
    fig, ax = _fig(6, 3.4)
    for k, v in parts.items():
        ax.loglog(al * 1e3, v, "--", lw=1, label=k)
    ax.loglog(al * 1e3, d, "k-", lw=2, label="total d_p")
    ax.axvline(aopt * 1e3, color="r", ls=":")
    ax.set_xlabel("α (mrad)")
    ax.set_ylabel("diameter (nm)")
    ax.set_ylim(0.1, 1e3)
    ax.legend(fontsize=7)
    st.pyplot(fig)
    _graph_src("objective")
    st.info("Try 1 kV vs 20 kV: chromatic aberration (∝ ΔE/E₀) dominates at low kV, which is why low-voltage "
            "SEMs use cold FEGs (small ΔE), monochromators or beam deceleration.")


@st.cache_data(show_spinner=False)
def _mc_quick(material, E0, n, tilt=0.0):
    return simulate([Layer(get_material(material))], E0, n_electrons=n, seed=5, n_traj=40, tilt_deg=tilt)


def inlens():
    st.markdown("""
**What they do.** Modern FEG-SEMs put detectors *inside* the column, where the objective-lens field (and, on
some columns, an electrostatic tube) pulls signal electrons up the bore. On Thermo Fisher's "Trinity" system:

* **T1 – lower in-lens BSE detector.** Sits low in the column and catches the high-energy BSEs → compositional
  (Z) contrast even at 1–2 kV and a few pA. Segmented: A+B = composition, A−B = topography.
* **T2 – in-lens SE detector.** SEs are too slow to reach T1; the field focuses them through T1's hole onto T2 →
  SE1-rich, highest-resolution topography at low kV.
* **T3 – in-column detector.** Only the very slowest SEs (below ~2 eV) travel past T2 → the most
  surface-specific signal (ultrathin layers, contamination, surface potential).

Other makers use different names (Zeiss InLens / EsB, JEOL UED). All of them filter **by energy and emission
angle**, which is the physics simulated below. The chamber ETD instead collects SE1 + SE2 + SE3.

**SE1 vs SE2.** SE2 are generated by backscattered electrons as they leave the surface, i.e. over the whole
BSE exit area (radius ~ interaction volume), so they carry low-resolution information. Their share is βη.""")
    st.latex(r"\delta=\delta_{SE1}(1+\beta\eta),\qquad \frac{SE2}{SE1}=\beta\eta\ (\beta\approx2\text{–}3)")
    c1, c2 = st.columns(2)
    with c1:
        mat = st.selectbox("Material", material_names(), index=material_names().index("Au"), key="il_m")
        E0 = st.slider("kV", 1.0, 30.0, 5.0, key="il_E")
        probe = st.slider("Probe diameter (nm)", 0.5, 20.0, 2.0, key="il_p")
    r = _mc_quick(mat, E0, 1500)
    radii = np.hypot(r.bse_exit_xy_nm[:, 0], r.bse_exit_xy_nm[:, 1])
    beta = 2.0
    se2 = beta * r.eta
    with c2:
        st.metric("η (MC)", f"{r.eta:.3f}")
        st.metric("SE2 / SE1", f"{se2:.2f}")
        st.metric("SE2 source radius r50", f"{np.median(radii):.0f} nm" if len(radii) else "–")
        st.metric("SE1 source radius ~ probe/2", f"{probe / 2:.1f} nm")
    rr = np.logspace(-1, np.log10(max(radii.max() if len(radii) else 10, 10)), 300)
    sig = probe / 2.355
    cdf1 = 1 - np.exp(-rr ** 2 / (2 * sig ** 2))
    cdf2 = np.searchsorted(np.sort(radii), rr) / max(len(radii), 1)
    etd = (cdf1 + se2 * cdf2) / (1 + se2)
    inl = (cdf1 + 0.2 * se2 * cdf2) / (1 + 0.2 * se2)
    fig, ax = _fig(6, 3.2)
    ax.semilogx(rr, cdf1, label="SE1 (probe-limited)")
    ax.semilogx(rr, cdf2, label="SE2 (BSE exit area, MC)")
    ax.semilogx(rr, etd, "k-", lw=2, label="ETD signal (SE1+SE2)")
    ax.semilogx(rr, inl, "r-", lw=2, label="In-lens signal (SE2 suppressed 5×, assumed)")
    ax.set_xlabel("radius from beam (nm)")
    ax.set_ylabel("fraction of SE signal within r")
    ax.legend(fontsize=7)
    st.pyplot(fig)
    _graph_src("inlens_radial")
    st.caption("The in-lens SE2 suppression factor is an illustrative assumption; it depends on lens field and WD.")
    phi = st.slider("Work function φ (eV)", 2.0, 6.0, 4.5, key="il_phi")
    cut = st.slider("T3 energy cut-off (eV)", 0.5, 5.0, 2.0, 0.1, key="il_cut")
    Eg = np.linspace(0.01, 30, 600)
    spec = cp.se_energy_spectrum(Eg, phi)
    f3 = float(cp.se_fraction_below(cut, phi))
    fig, ax = _fig(6, 2.8)
    ax.fill_between(Eg, spec, where=Eg <= cut, color="#6c4ce0", alpha=0.6, label=f"→ T3 (< {cut:g} eV): {f3 * 100:.0f} %")
    ax.fill_between(Eg, spec, where=Eg > cut, color="#1aa7ec", alpha=0.5, label=f"→ T2: {(1 - f3) * 100:.0f} %")
    ax.set_xlabel("SE energy (eV)")
    ax.set_ylabel("dN/dE")
    ax.set_title("How the SE energy spectrum is split between T2 and T3 (Chung–Everhart)")
    ax.legend()
    st.pyplot(fig)
    _graph_src("inlens_split")
    st.caption("BSEs (energies up to E₀) are far too fast to be steered into the T2/T3 path; they hit T1. "
               "The T3 share sets its collection efficiency in the planner.")


def etd():
    st.markdown("""
**What it does.** The Everhart–Thornley detector (1960) is the workhorse SE detector (Lec 16). A **collector
grid** biased at +200–300 V attracts the low-energy SEs (a few eV) from a large solid angle – even from faces
pointing away, which is why SE images look lit from the detector side and why raising the bias "washes out"
shadows. A **scintillator** at +10 kV accelerates each SE so it creates thousands of electron–hole pairs; the
1–3 % that recombine radiatively emit light that travels down a **light guide** to a **photomultiplier**, whose
dynodes multiply the photoelectrons ~10⁶×. With the grid at −50 V, SEs are repelled and only BSEs that hit the
scintillator directly are recorded.""")
    st.latex(r"\frac{dN}{dE}\propto\frac{E}{(E+\phi)^4}\ (\text{Chung–Everhart}),\quad E_{peak}=\frac{\phi}{3};\qquad "
             r"n_{eh}=\frac{eV_{sc}}{E_{pair}},\ \ n_{ph}=f_{rad}\,n_{eh},\ \ n_{pe}=n_{ph}TQ,\ \ G=\delta^N")
    st.latex(r"DQE\approx\frac{1-e^{-n_{pe}}}{1+\frac{1}{n_{pe}}\frac{\delta}{\delta-1}}")
    c1, c2 = st.columns(2)
    with c1:
        phi = st.slider("Work function φ (eV)", 2.0, 6.0, 4.5, key="e_phi")
        Vsc = st.slider("Scintillator bias (kV)", 2.0, 12.0, 10.0, key="e_V") * 1e3
        pair = st.slider("Energy per e–h pair in scintillator (eV)", 2.0, 10.0, 3.6, key="e_pair")
        frad = st.slider("Radiative recombination fraction (%)", 0.5, 5.0, 2.0, key="e_frad") / 100
        T = st.slider("Light-guide transmission (%)", 5, 90, 50, key="e_T") / 100
        QE = st.slider("Photocathode QE (%)", 5, 40, 20, key="e_QE") / 100
        dl = st.slider("Dynode gain δ", 2.0, 6.0, 4.0, key="e_d")
        Nd = st.slider("Dynodes N", 6, 14, 10, key="e_N")
    ch = cp.etd_chain(Vsc, pair, frad, T, QE, dl, Nd)
    with c2:
        st.metric("e–h pairs per SE", f"{ch['n_eh']:.0f}")
        st.metric("Photons per SE", f"{ch['photons']:.0f}")
        st.metric("Photoelectrons per SE", f"{ch['n_pe']:.1f}")
        st.metric("PMT gain δᴺ", f"{ch['gain']:.2e}")
        st.metric("DQE", f"{ch['DQE']:.2f}")
        st.metric("SEs emitted below 50 eV", f"{cp.se_fraction_below(50, phi) * 100:.1f} %")
    Eg = np.linspace(0.01, 50, 500)
    fig, ax = _fig(6, 3)
    ax.plot(Eg, cp.se_energy_spectrum(Eg, phi))
    ax.axvline(phi / 3, color="r", ls=":", label=f"peak φ/3 = {phi / 3:.2f} eV")
    ax.set_xlabel("SE energy (eV)")
    ax.set_ylabel("dN/dE (normalised)")
    ax.legend()
    st.pyplot(fig)
    _graph_src("etd")
    st.info("DQE < 1 means the detector adds noise: the Rose-criterion dwell time (tab ③) must be divided by DQE. "
            "A weak scintillator or poor light guide (few photoelectrons per SE) is the usual culprit.")


def bse_detector():
    st.markdown("""
**What it does.** The annular solid-state BSE detector is a large-area silicon p–n diode mounted on the
underside of the pole piece. Each BSE (energies up to *E*₀) creates (*E* − *E*_dead)/3.6 eV electron–hole pairs –
an internal gain of ~10³–10⁴. Because the BSE yield η rises with atomic number, the signal gives
**compositional (Z) contrast**; splitting the annulus into segments and subtracting gives topographic contrast.
Below ~3–5 kV BSEs lose most of their energy in the diode's dead layer, so the detector stops working.""")
    st.latex(r"n_{eh}=\frac{E_{BSE}-E_{dead}}{3.6\ \text{eV}},\qquad f_{geom}=\sin^2\theta_2-\sin^2\theta_1,"
             r"\ \theta_i=\arctan\frac{r_i}{h}\ \ (\cos\theta\text{ emission})")
    c1, c2 = st.columns(2)
    with c1:
        mat = st.selectbox("Material", material_names(), index=material_names().index("Cu"), key="b_m")
        E0 = st.slider("kV", 2.0, 30.0, 15.0, key="b_E")
        h = st.slider("Detector height above sample (mm)", 2.0, 15.0, 6.0, key="b_h")
        ri = st.slider("Inner radius (mm)", 0.5, 5.0, 1.5, key="b_ri")
        ro = st.slider("Outer radius (mm)", 3.0, 20.0, 10.0, key="b_ro")
        Ed = st.slider("Dead-layer energy loss (keV)", 0.0, 3.0, 1.0, key="b_Ed")
    r = _mc_quick(mat, E0, 2000)
    fg = cp.cosine_fraction(np.arctan(ri / h), np.arctan(ro / h))
    neh = cp.bse_diode_signal(r.bse_energies_keV, Ed)
    gain = r.eta * fg * (neh.mean() if len(neh) else 0)
    with c2:
        st.metric("η (MC)", f"{r.eta:.3f} ± {r.eta_std:.3f}")
        st.metric("Geometric collection f", f"{fg * 100:.1f} %")
        st.metric("Mean e–h pairs per detected BSE", f"{neh[neh > 0].mean() if (neh > 0).any() else 0:.0f}")
        st.metric("Diode current / beam current", f"{gain:.0f}×")
        st.metric("BSEs lost in dead layer", f"{(neh == 0).mean() * 100:.0f} %")
    fig, ax = _fig(6, 3)
    if len(r.bse_energies_keV):
        ax.hist(r.bse_energies_keV, bins=40, color="C0", alpha=0.8)
    ax.axvline(Ed, color="r", ls="--", label="dead-layer threshold")
    ax.set_xlabel("BSE energy (keV)")
    ax.set_ylabel("counts (MC)")
    ax.legend()
    ax.set_title(f"BSE energy spectrum, {mat} at {E0:g} kV")
    st.pyplot(fig)
    _graph_src("bse")


@st.cache_data(show_spinner=False)
def _mc_stack(stack, E0, n, tilt, seed, stopping, J_model, xray):
    from semtwin.montecarlo import PhysicsModel
    layers = [Layer(get_material(m), t) for m, t in stack]
    return simulate(layers, E0, n_electrons=n, tilt_deg=tilt, seed=seed,
                    model=PhysicsModel(stopping=stopping, J_model=J_model), xray_elements=xray, n_traj=60)


def sample():
    st.markdown("""
**What it does.** The specimen sits on a eucentric 5-axis stage (x, y, z, tilt, rotation). Inside it, the
beam spreads into the **interaction volume** – the region where every signal is born: SEs from the top
~1–10 nm, BSEs from up to ~30 % of the electron range, X-rays from most of the range. Low-Z, low-density
targets give a deep **pear**; high-Z targets a shallow **apple** (Lec 13). Tilt raises the BSE yield
(Arnal law) and SE yield (Lec 15), which is why EBSD samples are tilted to 70°.""")
    st.latex(r"R_{KO}=\frac{0.0276\,A\,E_0^{1.67}}{Z^{0.89}\rho}\ \mu\text{m},\qquad"
             r"\lambda=\frac{1}{\sum_iN_i\sigma_i},\ \ s=-\lambda\ln R,\qquad \eta(\theta)=(1+\cos\theta)^{-9/\sqrt Z}")
    mats = material_names()
    setup = st.session_state.get("setup")
    use_setup = setup is not None and st.toggle("Use my sample from tab ② (coating / film / substrate)",
                                                value=True, key="iv_use")
    c1, c2, c3 = st.columns(3)
    if use_setup:
        stack = tuple(setup.stack())
        with c1:
            st.markdown("**Stack (from tab ②)**  \n" + "  \n".join(
                f"{m} – {t:g} nm" if np.isfinite(t) else f"{m} – substrate / bulk" for m, t in stack))
    else:
        with c1:
            film_on = st.checkbox("Thin film on top", value=False, key="iv_film_on")
            sub = st.selectbox("Bulk / substrate", mats, index=mats.index("Si"), key="iv_sub")
            film = st.selectbox("Film", mats, index=mats.index("Au"), key="iv_film", disabled=not film_on)
            t_film = st.number_input("Film thickness (nm)", 1.0, 5000.0, 100.0, key="iv_ft", disabled=not film_on)
        stack = ((film, float(t_film)), (sub, float("inf"))) if film_on else ((sub, float("inf")),)
    with c2:
        E0 = st.slider("Beam energy E0 (keV)", 1.0, 30.0, 15.0, 0.5, key="iv_E")
        tilt = st.slider("Stage tilt (°)", 0, 70, 0, key="iv_t")
        n = st.select_slider("Electrons simulated", [500, 1000, 2000, 4000, 8000], 2000, key="iv_n")
    with c3:
        stopping = st.selectbox("Stopping power", ["joy_luo", "bethe"], key="iv_sp",
                                format_func=lambda x: {"joy_luo": "Joy–Luo (default)", "bethe": "Bethe (classical)"}[x])
        J_model = st.selectbox("Mean ionisation energy J", ["berger_seltzer", "bloch"], key="iv_J",
                               format_func=lambda x: {"berger_seltzer": "Berger–Seltzer", "bloch": "Bloch (11.5 Z eV)"}[x])
        seed = st.number_input("Random seed", 0, 10 ** 6, 1, key="iv_seed")
    els = tuple(sorted({e for m, _ in stack for e in get_material(m).symbols}))
    with st.spinner("Tracking electrons…"):
        r = _mc_stack(stack, E0, n, float(tilt), int(seed), stopping, J_model, els)
    bulk_mat = stack[-1][0]
    R = kanaya_okayama_range_um(get_material(bulk_mat), E0) * 1e3
    m = st.columns(5)
    m[0].metric("η (BSE coefficient)", f"{r.eta:.3f} ± {r.eta_std:.3f}")
    m[1].metric("95 % penetration depth", f"{r.depth_percentile_nm(95):.0f} nm")
    m[2].metric(f"Kanaya–Okayama R ({bulk_mat})", f"{R:.0f} nm")
    m[3].metric("BSE exit radius r50", f"{r.bse_radius_nm(50):.0f} nm")
    m[4].metric("BSE info depth (50 %)", f"{r.bse_depth_nm(50):.0f} nm")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    lim = max(r.depth_percentile_nm(99), 1)
    for tr in r.trajectories:
        ax[0].plot(tr[:, 0], tr[:, 2], lw=0.4)
    z = 0.0
    for mm, t in stack[:-1]:
        z += t
        ax[0].axhline(z, color="k", lw=0.8, ls="--")
    ax[0].set_ylim(lim * 1.1, -0.05 * lim)
    ax[0].set_xlim(-lim * 0.75, lim * 0.75)
    ax[0].set_aspect("equal")
    ax[0].set_title("Trajectories (x–z)")
    ax[0].set_xlabel("x (nm)")
    ax[0].set_ylabel("depth (nm)")
    H = r.dep_hist.T
    ext = [r.dep_x_edges_nm[0], r.dep_x_edges_nm[-1], r.dep_z_edges_nm[-1], r.dep_z_edges_nm[0]]
    ax[1].imshow(np.log10(H + H.max() * 1e-4 + 1e-30), extent=ext, cmap="magma", aspect="equal")
    ax[1].set_ylim(lim * 1.1, 0)
    ax[1].set_xlim(-lim * 0.75, lim * 0.75)
    ax[1].set_title("log₁₀ energy deposited")
    ax[1].grid(False)
    if len(r.bse_energies_keV):
        ax[2].hist(r.bse_energies_keV / E0, bins=40)
    ax[2].set_xlabel("BSE energy / E0")
    ax[2].set_ylabel("counts")
    ax[2].set_title("BSE energy spectrum")
    fig.tight_layout()
    st.pyplot(fig)
    _graph_src("sample")
    if r.layer_energy_keV is not None and len(stack) > 1:
        st.caption(" · ".join(f"{mm}: {e / E0 * 100:.1f} % of beam energy deposited"
                              for (mm, _), e in zip(stack, r.layer_energy_keV)))
    if r.xray_lines:
        st.markdown("**X-ray generation depth distributions φ(z)** (generated, no absorption)")
        fig, ax = _fig(6.5, 2.8)
        zc = 0.5 * (r.xray_z_edges_nm[1:] + r.xray_z_edges_nm[:-1])
        for i, ln in enumerate(r.xray_lines):
            ax.plot(zc, r.xray_phi_z[i], label=ln)
        ax.set_xlabel("depth (nm)")
        ax.set_ylabel("ionisations / e⁻ / bin")
        ax.legend()
        st.pyplot(fig)
        _graph_src("xray")
    with st.expander("Assumptions & limitations"):
        st.markdown("""
* Screened-Rutherford elastic scattering with Thomas–Fermi screening (Lec 10): over-predicts η by ~5–12 % for
  Z > 30 (tab ⑤); Mott cross sections would improve high-Z / low-kV accuracy.
* Continuous slowing down (no discrete plasmon/ionisation events, no SE cascade): unreliable below ~1–2 keV.
* Laterally infinite flat layers; amorphous (no channelling / crystallographic contrast).
* X-ray tally: generated K-shell ionisations only – no absorption, fluorescence or detector efficiency.
""")


def vacuum():
    st.markdown("""
**What it does.** Electrons must travel ~0.5 m without hitting gas molecules, the emitter must not be eroded by
ion bombardment, and contamination must be minimised. Typical pressures: chamber 10⁻⁴–10⁻³ Pa (turbo pump),
Schottky gun ~10⁻⁷ Pa, cold FEG ~10⁻⁸ Pa (ion-getter pumps). Variable-pressure / environmental SEM deliberately
admits 10–2000 Pa of gas to neutralise charging on insulators or image wet samples; the beam then scatters into a
**skirt** over the gas path length (GPL).""")
    st.latex(r"\tau_{ML}\approx\frac{2.5\times10^{-6}\ \text{Torr s}}{p}\ \ (\text{Lec 6}),\qquad "
             r"\lambda_{gas}=\frac{k_BT}{\sqrt2\pi d^2p},\quad m=\frac{\sigma_Tp\,L}{k_BT},\quad "
             r"f_{unscattered}=e^{-m},\quad R_{skirt}=\frac{364Z}{E}\Big(\frac pT\Big)^{1/2}L^{3/2}")
    c1, c2 = st.columns(2)
    with c1:
        p = st.select_slider("Chamber pressure (Pa)", [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 50, 100, 300, 1000],
                             100, key="v_p")
        L = st.slider("Gas path length (mm)", 0.5, 10.0, 2.0, key="v_L") * 1e-3
        E0 = st.slider("kV", 1.0, 30.0, 20.0, key="v_E")
    g = cp.electron_gas_scattering(p, L, E0)
    with c2:
        st.metric("Gas mean free path (N₂)", f"{cp.gas_mean_free_path_m(p) * 1e3:.3g} mm")
        st.metric("Monolayer formation time (sticking = 1)", f"{cp.monolayer_time_s(p):.3g} s")
        st.metric("Scattering events per electron m", f"{g['m']:.3g}")
        st.metric("Unscattered beam", f"{g['unscattered'] * 100:.1f} %")
        st.metric("Skirt radius", f"{g['skirt_m'] * 1e6:.2f} µm")
        reg = "oligo-scattering (good imaging)" if g["m"] < 0.05 else (
            "partial scattering" if g["m"] < 3 else "complete scattering – no useful probe")
        st.metric("Regime", reg)
    ps = np.logspace(-1, 3.3, 200)
    fig, ax = _fig(6, 3)
    for L_ in (0.5e-3, 2e-3, 5e-3, 10e-3):
        ax.semilogx(ps, cp.electron_gas_scattering(ps, L_, E0)["unscattered"] * 100, label=f"GPL {L_ * 1e3:g} mm")
    ax.axvline(p, color="k", ls=":")
    ax.set_xlabel("pressure (Pa)")
    ax.set_ylabel("unscattered beam (%)")
    ax.legend(fontsize=7)
    st.pyplot(fig)
    _graph_src("vacuum")
    st.caption("σ_T from the same screened-Rutherford cross section as the Monte Carlo engine (2 N atoms per N₂). "
               "Skirt formula: Danilatos (1988).")


PAGES = {
    "Electron gun": gun, "Anode (accelerator)": anode, "Condenser lens 1": condenser1,
    "Condenser lens 2": condenser2, "Beam-limiting aperture": aperture, "Stigmator": stigmator,
    "Scan coils": scan_coils, "Objective lens": objective, "In-lens detectors (T1/T2/T3)": inlens,
    "ETD (Everhart–Thornley)": etd, "BSE detector": bse_detector, "Sample & stage": sample,
    "Vacuum system": vacuum,
}


SUMMARY = {
    "Electron gun": "Source of electrons: emission physics, brightness and energy spread.",
    "Anode (accelerator)": "Accelerates electrons to E₀ – relativistic speed and wavelength.",
    "Condenser lens 1": "First magnetic lens: demagnifies the source, sets the 'spot size'.",
    "Condenser lens 2": "Second magnetic lens: trades probe current against probe size.",
    "Beam-limiting aperture": "Selects the convergence angle: current, aberrations, depth of field.",
    "Stigmator": "Octupole that cancels astigmatism – watch the test image sharpen.",
    "Scan coils": "Raster the probe: magnification, pixel size and sampling.",
    "Objective lens": "Final lens: aberration-limited probe size.",
    "In-lens detectors (T1/T2/T3)": "T1 (in-lens BSE), T2 (in-lens SE) and T3 (in-column, slowest SEs): what each one sees.",
    "ETD (Everhart–Thornley)": "Collector grid + scintillator + photomultiplier signal chain.",
    "BSE detector": "Solid-state diode: Z-contrast from backscattered electrons.",
    "Sample & stage": "Full Monte Carlo of the interaction volume in your sample.",
    "Vacuum system": "Gas scattering, beam skirt, low-vacuum imaging and contamination.",
}


# Where each panel's equations come from (full references in README §5; numbers in [ ] match it).
EQ_SOURCES = {
    "Electron gun": "Richardson–Dushman emission, Schottky barrier lowering, Fowler–Nordheim field emission and the "
                    "Langmuir brightness limit: Reimer (1998) ch. 2 [19]; Goldstein et al. (2018) ch. 2 [8]. "
                    "Brightness and energy spread: Goldstein Table 2.1; Schottky practical brightness ~10⁸ "
                    "A m⁻² sr⁻¹ V⁻¹ (Bronsgeest et al. 2008) [35].",
    "Anode (accelerator)": "Relativistic electron velocity, momentum and de Broglie wavelength: Reimer (1998) ch. 2 "
                           "[19]; Hawkes & Kasper (1989) [20].",
    "Condenser lens 1": "Glaser bell-shaped lens field and weak-lens focal length: Hawkes & Kasper (1989) [20]; "
                        "Reimer (1998) ch. 2 [19]. Lens positions in the ray diagram are illustrative.",
    "Condenser lens 2": "Glaser bell-shaped lens field and weak-lens focal length: Hawkes & Kasper (1989) [20]; "
                        "Reimer (1998) ch. 2 [19]. Lens positions in the ray diagram are illustrative.",
    "Beam-limiting aperture": "Convergence angle, brightness-limited probe current and depth of field: "
                              "Goldstein et al. (2018) ch. 2 and 5 [8]; probe size by Barth & Kruit (1996) [32] "
                              "calibrated to the Apreo 2 datasheet [34].",
    "Stigmator": "Two-fold axial astigmatism, line foci and circle of least confusion (geometric optics): Reimer "
                 "(1998) ch. 2 [19]; Williams & Carter, Transmission Electron Microscopy, 2nd ed. (2009) Sec. 6.6 "
                 "[31] (blur radius r = βΔf at a line focus); astigmatism-vector notation A1: Hawkes & Kasper "
                 "(1989) [20]. Under/over-focus streak behaviour and correction procedure: Univ. of Melbourne "
                 "MCFP SEM course [40]; Lyman, Microscopy Today (2019) [41].",
    "Scan coils": "Magnetic deflection and magnification = display size / field of view: Goldstein et al. (2018) "
                  "ch. 2 and 4 [8]; Reimer (1998) [19].",
    "Objective lens": "FW50 probe size from source, diffraction, spherical- and chromatic-aberration terms combined "
                      "by the Barth & Kruit (1996) rule [32], as restated by Hagen & Kruit (2009) [33]. Effective "
                      "Cs = 0.18 mm, Cc = 0.10 mm and the Schottky brightness are calibrated so the model reproduces "
                      "the Thermo Fisher Apreo 2 datasheet (1.9 nm at 15 kV / 6.4 nA; 1.2 nm at 1 kV) [34].",
    "In-lens detectors (T1/T2/T3)": "SE1/SE2 yields, δ = δ_SE1(1 + βη): MASC 534 Lec 14–16 [28]; Seiler (1983) [11]. "
                                    "Detector roles: Thermo Fisher Trinity white paper [29].",
    "ETD (Everhart–Thornley)": "Detector principle: Everhart & Thornley (1960) [13]. SE energy spectrum: "
                               "Chung & Everhart (1974) [23]. Signal chain: MASC 534 Lec 16 [28]. Light-yield, "
                               "photocathode and dynode-gain values are the ranges given in Lec 16.",
    "BSE detector": "Electron–hole pairs at 3.6 eV per pair in Si and BSE yield vs Z and tilt: MASC 534 Lec 17 [28]; "
                    "Goldstein et al. (2018) [8]; Niedrig (1982) [25]; Arnal et al. (1969) [10].",
    "Sample & stage": "Kanaya–Okayama range [2]; Joy–Luo stopping power [5]; screened-Rutherford Monte Carlo after "
                      "Joy (1995) [1] with Thomas–Fermi screening (MASC 534 Lec 9–10 and 12–13 [28]); "
                      "η: Reuter [3] and Hunger–Küchler [4]; SE tilt law: Lec 15.",
    "Vacuum system": "Gas mean free path and monolayer time (kinetic theory): MASC 534 Lec 6 [28]. Beam loss in gas: "
                     "Beer–Lambert, Lec 7. Gas skirt radius: Danilatos (1988) [22].",
}


def _header(sel):
    i = NAMES.index(sel)
    st.markdown(f"""
<div class="tw-comp-head">
  <div class="tw-comp-num">{i + 1:02d}<span>/{len(NAMES)}</span></div>
  <div><div class="tw-comp-title">{sel if sel != "Sample & stage" else "Sample, stage & interaction volume"}</div>
  <div class="tw-comp-sub">{SUMMARY.get(sel, "")}</div></div>
</div>""", unsafe_allow_html=True)


def _nav(sel):
    i = NAMES.index(sel)
    c1, c2 = st.columns(2)
    if c1.button(f"← {NAMES[i - 1]}", key="cmp_prev", **FW):
        st.session_state["comp"] = NAMES[i - 1]
        st.rerun()
    if c2.button(f"{NAMES[(i + 1) % len(NAMES)]} →", key="cmp_next", **FW):
        st.session_state["comp"] = NAMES[(i + 1) % len(NAMES)]
        st.rerun()


def render():
    left, right = st.columns([6, 7], gap="large")
    with left:
        with st.container(border=True):
            sel = _picker()
    with right:
        _header(sel)
        PAGES[sel]()
        st.markdown(f'<div class="tw-comp-src"><b>Sources.</b> {EQ_SOURCES.get(sel, "See README references.")}</div>',
                    unsafe_allow_html=True)
        st.write("")
        _nav(sel)
