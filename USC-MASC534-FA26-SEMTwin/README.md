# SEM-Twin: A Validated Monte Carlo Digital Twin for SE/BSE Imaging and Thin-Film Analysis in the Scanning Electron Microscope

**USC MASC 534 – Materials Characterization, Fall 2026 · Term Project**

| Team member | GitHub username | Contributions |
|---|---|---|
| Andrew _[surname]_ | `@[username]` | _[e.g. Monte Carlo engine, validation]_ |
| _[name]_ | `@[username]` | _[e.g. planner, imaging model, video]_ |
| _[name]_ | `@[username]` | _[e.g. thin-film inversion, documentation]_ |

**Walkthrough video:** _[link]_ · **Instructor:** Dr. Yu-Tsun Shao (`ys755`)

---

## Abstract

Choosing scanning electron microscope (SEM) conditions is usually done by trial and error, yet the
outcome — which phases are distinguishable, how small a feature can be resolved, how long a frame
must be — is governed by well-understood electron–solid physics. SEM-Twin is an open-source
digital twin that predicts SEM observables from first principles. Its core is a vectorized
single-scattering Monte Carlo (MC) model of electron transport (screened-Rutherford elastic
scattering, Joy–Luo continuous energy loss) in multilayer samples. On top of it, the tool
(i) computes interaction volumes, backscattered-electron (BSE) coefficients, information depths and
X-ray generation depth profiles; (ii) produces a quantitative acquisition plan — detector, beam
energy, probe current, dwell time — from the Rose visibility criterion, a probe-optics model and the
MC exit-point distribution, and renders noise-realistic simulated SE and BSE images; and
(iii) solves an *unknown-sample* inverse problem: recovering thickness and composition of a two-phase
Ni–Al film on Si from BSE-versus-beam-energy data with and without EDS. Against experiment-based
fits the MC reproduces η(Z) to 7.8 % (Z ≤ 30) and 11.9 % (Z > 30) mean absolute deviation, with a
systematic over-prediction that we attribute to the screened-Rutherford cross section. A full
uncertainty budget separates statistical, input-parameter and model-form errors. In the
unknown-sample test, BSE at a single beam energy cannot separate thickness from composition
(t = 180 [87, 309] nm for a true 120 nm), a 3–25 kV series recovers t = 119 [110, 127] nm, and adding
EDS k-ratios gives t = 121 [120, 122] nm and both phase compositions within ±0.01.

---

## 1. Introduction: Physical Background

### 1.1 Electron transport (Monte Carlo engine — `semtwin/montecarlo.py`)

A primary electron of energy *E* (keV) travels a random distance between elastic events, is
deflected, and loses energy continuously along the path [1].

**Elastic cross section** (screened Rutherford, relativistically corrected) for element *Z*:

$$\sigma_E = 5.21\times10^{-21}\,\frac{Z^2}{E^2}\,\frac{4\pi}{\alpha(1+\alpha)}\left(\frac{E+511}{E+1024}\right)^2\ \text{cm}^2,\qquad \alpha = 3.4\times10^{-3}\,\frac{Z^{0.67}}{E} \tag{S1}$$

**Mean free path and step length** in a material with atom densities $N_i = N_A\rho w_i/A_i$:

$$\lambda = \Big(\sum_i N_i\sigma_i\Big)^{-1},\qquad s = -\lambda\ln R,\quad R\in(0,1] \tag{S2}$$

**Scattering angle** (the element struck is chosen with probability $N_i\sigma_i/\sum N_j\sigma_j$):

$$\cos\phi = 1 - \frac{2\alpha R}{1+\alpha-R},\qquad \psi = 2\pi R' \tag{S3}$$

**Energy loss** (Joy–Luo modified Bethe law [5]; used for each step, $\Delta E = s\,|dE/ds|$):

$$\left|\frac{dE}{ds}\right| = 78500\,\frac{\rho}{E}\sum_i \frac{w_i Z_i}{A_i}\ln\!\left[\frac{1.166\,(E + k_iJ_i)}{J_i}\right]\ \text{keV/cm},\quad k_i = 0.731+0.0688\log_{10}Z_i \tag{5}$$

with mean ionization energy $J = (9.76Z + 58.5Z^{-0.19})$ eV [7]. The classical Bethe form [6]
($k = 0$) is kept as a switchable alternative for model-form uncertainty; it fails when $E \lesssim J$.

**Geometry:** laterally infinite layers stacked in *z*; at an interface the step is truncated
(valid because the free path is memoryless). Electrons leaving through *z* = 0 are BSEs; those leaving
a finite bottom surface are transmitted; tracking stops below $E_{min} = \min(0.5, 0.1E_0)$ keV.

**X-ray generation (EDS extension):** K-shell ionizations per unit path [17]

$$Q_K = 6.51\times10^{-20}\,\frac{n_s b_s \ln U}{U E_c^2}\ \text{cm}^2,\quad n_s=2,\ b_s=0.35,\ U = E/E_c \tag{S4}$$

are tallied versus depth (φ(z)) and multiplied by the fluorescence yield $\omega_K\approx Z^4/(Z^4+10^6)$.
The k-ratio $k = I_\text{sample}/I_\text{pure standard}$ is formed from generated intensities.

| Symbol | Meaning | Units |
|---|---|---|
| $E, E_0$ | electron energy, beam energy | keV |
| $Z_i, A_i, w_i$ | atomic number, atomic weight, mass fraction | –, g/mol, – |
| $\rho$ | density | g/cm³ |
| $J_i$ | mean ionization energy | keV |
| $E_c$ | K-shell edge energy | keV |
| $\eta$ | BSE coefficient (BSEs per incident electron) | – |
| $\delta$ | SE yield | – |

### 1.2 Closed-form models (`semtwin/analytical.py`) — used for validation and fast estimates

**Kanaya–Okayama range** [2]: $R_{KO} = 0.0276\,A\,E_0^{1.67}/(Z^{0.89}\rho)$ µm  (1)

**BSE coefficient**, Reuter fit to Heinrich's data [3]: $\eta = -0.0254 + 0.016Z - 1.86\times10^{-4}Z^2 + 8.3\times10^{-7}Z^3$  (2)

**Energy-dependent BSE coefficient**, Hunger–Küchler [4]:
$\eta = E_0^{m}C$, $m = 0.1382 - 0.9211/\sqrt{Z}$, $C = 0.1904 - 0.2236\ln Z + 0.1292\ln^2Z - 0.01491\ln^3Z$  (3).
Compounds: $\eta = \sum_i w_i\eta_i$ (Castaing's rule).

**Tilt dependence** [10]: $\eta(\theta) = (1+\cos\theta)^{-p}$, $p = 9/\sqrt{Z}$  (4) — basis of BSE topographic contrast.

**SE yield** (semi-empirical, after Seiler [11]):
$\delta = \tfrac12\,|dE/ds|\,\lambda_{esc}\,\varepsilon^{-1}\sec\theta\,(1+\beta\eta)$  (6),
with escape length $\lambda_{esc}= \lambda_\rho/\rho$ ($\lambda_\rho$ = 9 nm·g cm⁻³), $\varepsilon$ = 30 eV, β = 2.
Because $|dE/ds|\propto\rho$, $\delta_{SE1}$ is nearly *Z*-independent; material SE contrast comes from the
SE2 term $\beta\eta$, and topographic contrast from $\sec\theta$.

**X-ray range** (Anderson–Hasler [12]): $R_x = 0.064\,(E_0^{1.68}-E_c^{1.68})/\rho$ µm  (7)

### 1.3 Probe formation (`semtwin/optics.py`)

$$d_p^2 = \underbrace{\left(\tfrac{2}{\pi}\tfrac{1}{\alpha}\sqrt{I_p/B}\right)^2}_{\text{source}} + \underbrace{(0.5C_s\alpha^3)^2}_{\text{spherical}} + \underbrace{(C_c\alpha\,\Delta E/E_0)^2}_{\text{chromatic}} + \underbrace{(1.22\lambda/\alpha)^2}_{\text{diffraction}} \tag{8}$$

minimized over the convergence semi-angle α. Brightness $B\propto E_0$; source values (W, LaB₆,
Schottky, cold FEG) from Goldstein et al. [8]; $C_s = C_c = 2$ mm (editable).

### 1.4 Signal statistics (`semtwin/detection.py`)

**Rose criterion** [9]: a feature of contrast $C = |S_2-S_1|/S_{max}$ is visible when
$C\sqrt{n_{det}} \ge 5$, i.e. $n_{det} \ge 25/C^2$  (9).
With signal yield × collection efficiency ε, the required probe current for $N_{pix}$ pixels in frame
time $t_f$ is $I_{th} = (25/\varepsilon C^2)\,e\,N_{pix}/t_f$  (10), which reproduces the textbook
$I_{th} = 4\times10^{-12}/(\varepsilon C^2 t_f)$ A for $10^6$ pixels [8] (unit-tested).

### 1.5 Planner and image formation (`semtwin/planner.py`, `semtwin/imaging.py`)

* Effective resolution $d_{eff} = \sqrt{d_p^2 + (2r_{50})^2}$, with $r_{50}$ the median BSE exit radius from MC  (11).
* **Contrast dilution by the interaction volume:** for a feature of diameter *D*, only the fraction
  $f = P(r_{exit} < D/2)$ of BSEs (read from the MC exit-radius distribution) exits through the
  feature, so $C_{feat} = C_{bulk}\,f$  (12). This couples Z-contrast (which rises with *E*₀) to
  spatial resolution (which degrades with *E*₀) and yields an optimum beam energy.
* Images: phase/height phantom → η(θ) or δ(θ) per pixel → blurred by probe ⊗ BSE spread →
  Poisson counts with mean $I_p\tau\,\varepsilon\,S/e$.

### 1.6 Thin-film inverse problem (`semtwin/thinfilm.py`)

For a Ni$_x$Al$_{1-x}$ film of thickness *t* on Si, the forward model $\eta(t,x,E_0)$ and
$k_{el}(t,x,E_0)$ is a 13 × 5 × 7 MC grid (3000 electrons per node) interpolated with monotone
cubic (PCHIP) splines. Given measurements for two phases sharing *t*:

$$p(t,x_A,x_B\,|\,\text{data}) \propto \exp\!\Big[-\tfrac12\sum_{\text{phases}}\sum_{E_0}\Big(\tfrac{(\eta^{obs}-\eta^{mod})^2}{\sigma_\eta^2} + \sum_{el}\tfrac{(k^{obs}-k^{mod})^2}{\sigma_k^2}\Big)\Big] \tag{13}$$

with flat priors; $\sigma^2$ = measurement² + forward-model² (forward-model error measured off-grid:
0.007 in η, 3 % + 0.003 in *k*). We report posterior means and 68 % credible intervals.

### 1.7 Uncertainty budget (`semtwin/uncertainty.py`)

$$\sigma_{tot}^2 = \underbrace{\eta(1-\eta)/N}_{\text{statistical}} + \sum_{p\in\{J,\rho,\alpha\}}\sigma_p^2 + \sigma_{model}^2 \tag{14}$$

Input terms from ±10 % *J*, ±5 % ρ, ±20 % screening α (central differences, common random numbers);
model-form term = largest change on swapping Joy–Luo→Bethe stopping or Berger–Seltzer→Bloch *J*.

### 1.8 Assumptions

Amorphous, laterally homogeneous, flat layers (no channelling/EBSD contrast); continuous slowing
down; no SE cascade transport (SE yield is semi-empirical); conducting samples (charging only flagged);
generated (not emitted) X-rays; Ni–Al density piecewise-linear between Al, NiAl, Ni₃Al and Ni.

---

## 2. Methods: Product Description and Instructions

### 2.1 Installation

```bash
git clone https://github.com/<org>/USC-MASC534-FA26-SEMTwin.git
cd USC-MASC534-FA26-SEMTwin
python -m pip install -r requirements.txt      # Python ≥ 3.10
streamlit run app/streamlit_app.py             # opens http://localhost:8501
```

Reproduce all results:

```bash
pytest -q                                   # 19 physics/unit tests (~10 s)
python validation/run_validation.py         # Figs. 1–6 + docs/validation_results.md (~5 min)
python examples/unknown_sample_demo.py      # Fig. 7 + Table III (~30 s)
python examples/simulated_images_demo.py    # Fig. 8 (~15 s)
python -m semtwin.build_grid                # optional: rebuild thin-film MC grid (~2–5 min)
```

### 2.2 App tabs

| Tab | Inputs | Outputs |
|---|---|---|
| ① SEM column | click a component (gun, lenses, aperture, scan coils, detectors, specimen) | function, governing equation, link to the quantitative model |
| ② Interaction volume | bulk or film/substrate, *E*₀, tilt, N electrons, stopping-power & *J* model | trajectories, energy-deposition map, η ± σ, 95 % depth vs. *R*_KO, BSE exit radius & information depth, BSE spectrum, φ(z) |
| ③ Imaging plan | phases, smallest feature, goal (composition/topography), source, insulating?, frame budget; your own conditions | recommended detector/kV/current/dwell with every candidate kV shown, warnings, side-by-side recommended vs. yours, simulated SE & BSE images |
| ④ Thin-film unknown | hidden truth (t, x_A, x_B), kV list, BSE & EDS uncertainties | posterior estimates with 68 % intervals, likelihood maps (BSE only vs. BSE + EDS) |
| ⑤ Validation | material, *E*₀ | validation figures, on-demand uncertainty budget |

### 2.3 Example: Al matrix with Cu-rich precipitates, 500 nm features, Schottky FEG

The planner (tab ③) scans 5–30 kV. At 20 kV bulk Z-contrast is high ($C_{bulk}$ = 0.50) but only a few
percent of BSEs exit through a 500 nm precipitate, so $C_{feat}$ collapses; at 5 kV, $f \approx 1$ and the
planner recommends the BSE detector at 5 kV, 20 nA, 0.05 µs dwell (Rose criterion satisfied with
C√n ≈ 9). At 20 kV only 3.3 % of BSEs exit through the precipitate (C_feat = 0.016). All candidate rows are displayed so the user sees *why*.

---

## 3. Results: Quantitative Analysis and Validation

![Fig 1](docs/figures/fig1_interaction_volume.png)
**FIG. 1.** MC trajectories (top) and log energy-deposition maps (bottom) for Si at 5 and 20 keV and Au
at 20 keV. Dashed: Kanaya–Okayama range. The pear-shaped (low Z) vs. hemispherical (high Z)
interaction volume emerges from Eqs. (S1)–(S3) without being imposed.

![Fig 2](docs/figures/fig2_eta_vs_Z.png)
**FIG. 2.** BSE coefficient vs. Z at 10, 20, 30 keV: MC (N = 4000, ±1σ statistical) vs. the
experiment-based fits of Reuter [3] and Hunger–Küchler [4]. Measured points placed in
`validation/data/experimental_eta.csv` are overlaid automatically.

**TABLE I.** Selected η values (full table: `docs/validation_results.md`).

| E₀ (keV) | Element | η (MC) ± σ | η (H–K) | Deviation |
|---|---|---|---|---|
| 20 | C | 0.058 ± 0.004 | 0.058 | 0.0 % |
| 20 | Al | 0.163 ± 0.006 | 0.152 | +7.8 % |
| 20 | Cu | 0.327 ± 0.007 | 0.302 | +8.2 % |
| 20 | Ag | 0.426 ± 0.008 | 0.398 | +7.1 % |
| 20 | Au | 0.547 ± 0.008 | 0.484 | +13.0 % |
| 10 | Au | 0.561 ± 0.008 | 0.472 | +18.9 % |

Mean |deviation| over 39 points: 9.7 % (Z ≤ 30: 7.8 %; Z > 30: 11.9 %); signed mean +9.2 %.
The deviation is systematic (positive), increases with Z and decreasing E₀ — the known signature
of the screened-Rutherford cross section relative to Mott cross sections [1].

![Fig 3](docs/figures/fig3_range_vs_KO.png)
**FIG. 3.** Penetration depth vs. E₀. The deepest MC electron reaches 0.83–0.94 R_KO in Al,
0.75–0.86 R_KO in Cu and 0.62–0.77 R_KO in Au: R_KO behaves as an upper bound, increasingly
conservative for high Z.

![Fig 4](docs/figures/fig4_thin_film.png)
**FIG. 4.** (a) η of Au films on Si at 20 keV saturates at t ≈ 200 nm ≈ 0.23 R_KO(Au) — the BSE
*information depth* is a small fraction of the range. (b) Transmission through free-standing Al falls
below 1 % at t ≈ 3.5 µm ≈ 0.84 R_KO, consistent with Fig. 3.

![Fig 5](docs/figures/fig5_probe_size.png)
**FIG. 5.** Optimized probe diameter vs. current (Eq. 8). At 1 nA, 20 kV: Schottky FEG 2.7 nm
(α = 10.8 mrad), tungsten 32.7 nm. The 1000× brightness ratio would give ~32× via the source term
($d_G\propto B^{-1/2}$); aberrations reduce the realised ratio to ~12×.

![Fig 6](docs/figures/fig6_uncertainty.png)
**FIG. 6 / TABLE II.** Uncertainty budget for η (absolute).

| Case | η | stat. | J ±10 % | ρ ±5 % | α ±20 % | model form | total | dominant |
|---|---|---|---|---|---|---|---|---|
| Cu, 20 keV | 0.321 | 0.007 | 0.011 | 0.000 | 0.005 | 0.009 | 0.016 | J |
| Au, 5 keV | 0.577 | 0.008 | 0.015 | 0.000 | 0.010 | 0.158 | 0.159 | model form |
| C, 10 keV | 0.067 | 0.004 | 0.000 | 0.000 | 0.001 | 0.012 | 0.013 | model form |

Physical insights: (i) bulk η is *exactly* density-independent — all lengths scale as 1/ρ, so the
backscattered fraction cannot change; density matters only for thin films and absolute depths.
(ii) For Au at 5 keV the Bethe law breaks down (E₀ is only ~6 J), so model choice dominates.
(iii) At 20 keV in Cu, the uncertain mean ionization energy dominates.

![Fig 8](docs/figures/fig8_simulated_images.png)
**FIG. 8.** Simulated 256 × 256 images of Al with Cu inclusions (0.25, 0.5, 1, 2 µm) plus a purely
topographic bump and scratch, at the planner's recommendation and three alternatives. (a) 5 kV BSE:
all inclusions resolved, C√n = 9.2. (b) 20 kV BSE at the same dose: Z-contrast is higher in bulk but the
~1 µm BSE exit spread dilutes it to C_feat = 0.016 (Eq. 12) and the inclusions vanish. (c) ETD-SE:
topography (sec θ edge brightening, detector-side shading) dominates; SE material contrast is weak.
(d) 10× lower dose: C√n = 2.9 < 5, the smallest inclusion falls below the Rose limit.

![Fig 7](docs/figures/fig7_unknown_sample.png)
**FIG. 7.** Unknown-sample challenge. (a) "Measured" η(E₀) for both phases (independent MC with
20 000 electrons + 2 % calibration noise) and best fit. (b–d) 1σ/2σ/3σ likelihood regions for phase A.

**TABLE III.** Inversion of the two-phase Ni–Al film (truth: t = 120 nm, x_A = 0.50, x_B = 0.75).

| Data used | t (nm) [68 % CI] | x_Ni,A | x_Ni,B |
|---|---|---|---|
| BSE, 20 kV only | 180 [87, 309] | 0.34 [0.14, 0.57] | 0.52 [0.27, 0.81] |
| BSE, 3–25 kV | 119 [110, 127] | 0.51 [0.48, 0.54] | 0.80 [0.72, 0.88] |
| BSE + EDS, 3–25 kV | 121 [120, 122] | 0.50 [0.49, 0.51] | 0.75 [0.74, 0.75] |

A single-energy BSE image is fundamentally degenerate — a thin Ni-rich film and a thicker Al-rich
film give the same η (diagonal valley, Fig. 7b). Varying E₀ moves the interaction volume through the
film/substrate interface and breaks the degeneracy; EDS k-ratios add direct compositional
information and reduce the thickness uncertainty about eightfold.

---

## 4. Discussion: Limitations and Future Improvements

**Model limitations.** (1) Screened-Rutherford elastic scattering over-predicts η by ~7–19 % for
Z > 30, worst at low E₀; tabulated Mott (ELSEPA) cross sections are the standard remedy.
(2) Continuous slowing down neglects discrete losses and straggling; results below ~2 keV are
qualitative. (3) SE yield is semi-empirical (Eq. 6) with fitted λ, ε, β; absolute δ is order-of-magnitude
only — SE *contrast mechanisms* (sec θ, SE2) are captured, absolute SE signal is not. (4) X-rays are
*generated* intensities: no absorption, secondary fluorescence or detector efficiency, so k-ratios are
not directly comparable to raw measured spectra without a ZAF/φ(ρz) correction (especially Al Kα in Ni-rich
films). (5) Charging, contamination, beam damage and crystallographic (channelling) contrast are not modelled.
(6) The inversion is validated against synthetic data generated by the same physics — it tests
identifiability and uncertainty propagation, not the physics itself; a real measured film is the next step.

**Implementation limitations.** Pure NumPy (~1 s per 2000 electrons in Au at 20 kV); thin-film grid
fixed to Ni–Al/Si (rebuild for other systems with `semtwin.build_grid`); detector collection
efficiencies are representative assumptions.

**Future work.** Mott cross sections; SE cascade transport; φ(ρz) absorption correction for
quantitative EDS; validation of the inversion on a sputtered film of known thickness (profilometry/XRR);
EBSD orientation contrast.

**Competing techniques.**

| Technique | Gives that SEM-BSE cannot | Cannot give |
|---|---|---|
| EDS/WDS | element identity, quantitative composition (~0.1–1 wt %; WDS better resolution) | nm-scale lateral resolution in bulk (X-ray range ~µm) |
| EBSD | crystal orientation, phase by structure | composition of phases with same structure |
| XRR / ellipsometry | film thickness to <1 nm, large area | lateral mapping |
| TEM/STEM-EDS | atomic-resolution imaging and chemistry | non-destructive, large-area, fast |
| AFM | true 3-D topography | composition |

---

## 5. Use of AI Tools

Claude (Anthropic) was used to draft code, documentation and validation scripts. The team verified
every implemented equation against the primary references below, checked units and hand-calculated
values (unit tests in `tests/`), and compared outputs against literature fits. _[Team: describe your
own verification here — e.g. who checked which equations against which source.]_

---

## 6. References

_Team: confirm every citation against the original source before submission (entries marked † in
particular)._

1. D. C. Joy, *Monte Carlo Modeling for Electron Microscopy and Microanalysis* (Oxford University Press, New York, 1995).
2. K. Kanaya and S. Okayama, J. Phys. D: Appl. Phys. **5**, 43 (1972).
3. W. Reuter, in *Proc. 6th Int. Conf. on X-Ray Optics and Microanalysis*, edited by G. Shinoda, K. Kohra, and T. Ichinokawa (University of Tokyo Press, Tokyo, 1972), p. 121. †
4. H.-J. Hunger and L. Küchler, Phys. Status Solidi A **56**, K45 (1979).
5. D. C. Joy and S. Luo, Scanning **11**, 176 (1989).
6. H. Bethe, Ann. Phys. (Leipzig) **397**, 325 (1930).
7. M. J. Berger and S. M. Seltzer, in *Studies in Penetration of Charged Particles in Matter*, NAS-NRC Publ. 1133 (National Academy of Sciences, Washington, DC, 1964), p. 205. †
8. J. I. Goldstein, D. E. Newbury, J. R. Michael, N. W. M. Ritchie, J. H. J. Scott, and D. C. Joy, *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed. (Springer, New York, 2018).
9. A. Rose, Adv. Electron. Electron Phys. **1**, 131 (1948).
10. F. Arnal, P. Verdier, and P.-D. Vincensini, C. R. Acad. Sci. Paris **268**, 1526 (1969). †
11. H. Seiler, J. Appl. Phys. **54**, R1 (1983).
12. C. A. Anderson and M. F. Hasler, in *Proc. 4th Int. Conf. on X-Ray Optics and Microanalysis*, edited by R. Castaing, P. Deschamps, and J. Philibert (Hermann, Paris, 1966), p. 310. †
13. T. E. Everhart and R. F. M. Thornley, J. Sci. Instrum. **37**, 246 (1960).
14. D. Drouin, A. R. Couture, D. Joly, X. Tastet, V. Aimez, and R. Gauvin, Scanning **29**, 92 (2007). (CASINO, for cross-checks)
15. D. C. Joy, *A Database of Electron–Solid Interactions*, rev. 04-02 (University of Tennessee, 2004).
16. F. Akbari, D. Shvydka, and E. I. Parsai, Med. Phys. **50**, 5920 (2023). (open database of measured backscatter coefficients) †
17. C. J. Powell, Rev. Mod. Phys. **48**, 33 (1976).
18. J. A. Bearden and A. F. Burr, Rev. Mod. Phys. **39**, 125 (1967).

---

## Repository layout

```
semtwin/            physics package
  montecarlo.py     MC engine (Eqs. S1–S4, 5)
  analytical.py     closed-form models (Eqs. 1–7)
  optics.py         probe formation (Eq. 8)
  detection.py      Rose criterion, SNR, dwell time (Eqs. 9–10)
  planner.py        acquisition planner (Eqs. 11–12)
  imaging.py        synthetic SE/BSE images
  thinfilm.py       thin-film forward model + Bayesian inversion (Eq. 13)
  uncertainty.py    uncertainty budget (Eq. 14)
  data/             precomputed Ni–Al/Si MC grid
app/streamlit_app.py
validation/         run_validation.py, data/experimental_eta.csv (add measured values here)
examples/           unknown_sample_demo.py, measurement data
tests/              pytest suite
docs/               figures, auto-generated result tables
```
