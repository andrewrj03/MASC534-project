"""Signal statistics: contrast, Rose visibility criterion, SNR, dwell and frame time.

Rose criterion (Rose 1948; Goldstein et al. 2018, Ch. 4): a feature of contrast C is
visible when the signal difference exceeds 5x the noise,

    C > 5 / sqrt(n_det)            ->   n_det >= 25 / C^2                    Eq. (9)

with n_det the detected signal electrons per pixel (Poisson). For a detector with
combined yield-collection efficiency eps (= signal yield x collection efficiency),
the incident electrons per pixel and probe current needed to reach n_det are

    n_beam = n_det / eps,     I_th = n_beam e N_pix / t_frame               Eq. (10)

which for N_pix = 1e6 recovers I_th = 4e-12 / (eps C^2 t_f)  [A].
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

E_CHARGE = 1.602176634e-19


@dataclass
class Detector:
    name: str
    signal: str                 # 'BSE' or 'SE'
    collection_eff: float       # fraction of emitted signal electrons that are detected
    min_kV: float = 0.0         # practical lower limit for useful efficiency
    note: str = ""


# Representative collection efficiencies (assumptions - adjust to your instrument).
DETECTORS = {
    "ETD (Everhart-Thornley, SE)": Detector("ETD (Everhart-Thornley, SE)", "SE", 0.5, 0.5,
                                            "Positive Faraday cage bias; good topographic contrast"),
    "In-lens / through-lens SE": Detector("In-lens / through-lens SE", "SE", 0.7, 0.3,
                                          "SE1-rich, highest surface resolution at low kV"),
    "Solid-state BSE (annular)": Detector("Solid-state BSE (annular)", "BSE", 0.4, 4.0,
                                          "Diode threshold: inefficient below ~3-5 keV"),
}


def weber_contrast(S1, S2):
    """C = |S2 - S1| / max(S1, S2)  (Goldstein's definition)."""
    S1, S2 = float(S1), float(S2)
    return abs(S2 - S1) / max(S1, S2, 1e-30)


def required_detected_counts(C, k_rose=5.0):
    return (k_rose / max(C, 1e-9)) ** 2


def threshold_current_A(C, eps, t_frame_s, n_pixels=1e6, k_rose=5.0):
    n_det = required_detected_counts(C, k_rose)
    return n_det / eps * E_CHARGE * n_pixels / t_frame_s


def min_dwell_time_s(C, eps, Ip_A, k_rose=5.0):
    n_det = required_detected_counts(C, k_rose)
    return n_det / eps * E_CHARGE / Ip_A


def detected_counts(Ip_A, dwell_s, signal_yield, collection_eff):
    return Ip_A * dwell_s / E_CHARGE * signal_yield * collection_eff


def contrast_snr(S1_counts, S2_counts):
    """Per-pixel contrast-to-noise ratio, |S1 - S2| / sqrt(max(S1, S2)) = C sqrt(n).
    Rose criterion: feature is visible when this exceeds ~5."""
    return abs(S1_counts - S2_counts) / np.sqrt(max(S1_counts, S2_counts, 1e-30))
