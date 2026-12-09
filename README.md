# SEM Twin: A Validated Monte Carlo Digital Twin for Scattering Electron (SE)/Back Scattering Electron (BSE) Imaging and Thin-Film Analysis in the Scanning Electron Microscope

MASC 534: Materials Characterization

Authors: 

## Abstract

Selecting appropriate operating conditions for scanning electron microscopy (SEM) can be challenging for new users, who typically develop this expertise through extensive hands-on experience. The fundamental electron–solid interactions that control image formation are well known, but their impact on practical imaging choices is not always obvious. To help bridge this gap, we present SEM-Twin, an open-source digital twin implemented as an interactive Streamlit application. An interactive SEM schematic lets users explore microscope components and their functions. Additionally, SEM-Twin combines physics-based predictions with experimental validation to help users understand how operating conditions affect SEM imaging and analysis. Based on the user’s sample and research goal, such as revealing surface topography, resolving compositional contrast between phases, or performing elemental analysis, SEM-Twin also recommends a starting set of operating conditions, including the detector, beam energy, probe current, and dwell time. SEM-Twin uses a single-scattering Monte Carlo (MC) model to track electrons as they travel through a material, calculating interaction volumes, backscattered-electron (BSE) coefficients, information depths, and X-ray generation. Calibrated probe and detector models then translate these calculations into secondary-electron (SE) and BSE images with realistic noise, along with predicted energy-dispersive X-ray spectroscopy (EDS) count rates. The MC results agree with empirical fits to measured BSE coefficients, with mean absolute deviations of 7.8% for Z ≤ 30 and 11.9% for Z > 30. The BSE detector model, calibrated using 774 annotated images from four SEMs, accounts for the drop in phase contrast-to-noise ratio at low voltage: at 5 kV, this ratio is lower by factors of 3.5 and 7.2 compared with 10 and 20 kV, respectively. The EDS model reproduces compound-to-element k-ratios from a NIST 5 kV archive within 2%–4%. An uncertainty analysis further identifies the mean ionization energy and the stopping-power law as the dominant sources of prediction uncertainty. Taken together, these results demonstrate that SEM-Twin is a practical tool for studying SEM operating conditions, interpreting image contrast, and linking electron–solid interaction physics to experimental observations. SEM-Twin presents these relationships in an interactive interface that will be useful both for microscopy education and informed experimental decision-making.


## Introduction

### A. Physical Background

In a scanning electron microscope a focused beam of electrons enters the sample, scatters elastically off screened nuclei and loses energy to the electrons solid. Images result

## Methods

### A. Product Description 

**TABLE II.** Inputs and outputs of the four tabs.

| Tab | Inputs | Outputs |
|---|---|---|
| ① SEM column | one of 13 components | equations and live model of each; interaction-volume simulator; focus reading from two images |
| ② Experiment setup | sample, film stack, feature size, conductivity, coating, goal, source, detectors | charging, coating, and magnetic checks; EDS minimum kV |
| ③ Imaging plan | setup from ②; user's own settings | detector, kV, current, dwell, frames, EDS live time and detection limits; simulated images |
| ④ Validation | material, beam energy | validation figures, uncertainty budget |

### B. Instructions

```bash
git clone https://github.com/<org>/USC-MASC534-FA26-SEMTwin.git
cd USC-MASC534-FA26-SEMTwin
python -m venv .venv                        # use python3 on macOS/Linux if python is not found
source .venv/bin/activate                   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt   # Python ≥ 3.10; no GPU or compiled code needed
streamlit run app/streamlit_app.py          # opens the app at http://localhost:8501
pytest -q                                   # optional: runs the 142 unit and physics tests
```

## Results

- explain the physics


## Discussion

- limitation, immersion mode
- future 

## References

