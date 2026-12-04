"""Real-image tools: FEI/Thermo TIFF metadata, unbiased measurements, particle phantom, calibrated rendering."""
import io

import numpy as np
from PIL import Image, TiffImagePlugin

from semtwin.real_images import read_fei_tiff, measure_image, scan_filter_tau, noise_sigma
from semtwin.imaging import particle_phantom, _scan_filter, display_image, DISPLAY_LEVELS
from semtwin.detection import DETECTORS, ETD, BSE_CH

META = """[System]
SystemType=Helios G4 PFIB UXe
[EBeam]
HV=10000
BeamCurrent=1.6e-009
HFW=0.000592
WD=0.0100087
[Scan]
Dwelltime=5e-006
PixelWidth=1.92708e-007
Integrate=5
[EScan]
LineIntegration=1
[Image]
ResolutionY=200
[Detectors]
Name=CBS
Mode=SE
[CBS]
Signal=BSE
Contrast=60
Brightness=47
"""


def _fake_tiff():
    a = np.random.default_rng(0).integers(1000, 60000, (240, 300)).astype(np.uint16)
    im = Image.fromarray(a)
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[34682] = META
    info.tagtype[34682] = 2
    buf = io.BytesIO()
    im.save(buf, format="TIFF", tiffinfo=info)
    buf.seek(0)
    return buf


def test_read_fei_metadata_and_drop_databar():
    a, p = read_fei_tiff(_fake_tiff())
    assert a.shape == (200, 300)                       # data bar rows removed
    assert p["detector"] == "CBS" and p["signal"] == "BSE" and p["E0_keV"] == 10
    assert abs(p["pixel_nm"] - 192.708) < 0.01 and p["integrate"] == 5
    assert abs(p["electrons_per_pixel"] - 1.6e-9 * 5e-6 * 5 / 1.602e-19) < 1


def test_scan_filter_estimator_unbiased():
    rng = np.random.default_rng(1)
    for tau in (0.5, 1.6):
        est = scan_filter_tau(_scan_filter(rng.standard_normal((900, 900)), tau))
        assert abs(est - tau) / tau < 0.1


def test_noise_estimator_ignores_smooth_texture():
    rng = np.random.default_rng(2)
    smooth = np.cumsum(rng.standard_normal((300, 300)), axis=1) * 3      # strong low-frequency structure
    img = smooth + rng.normal(0, 5.0, smooth.shape)
    assert abs(noise_sigma(img, np.ones_like(img, bool)) - 5.0) < 1.0


def test_particle_phantom_and_measurement_recover_coverage():
    ph = particle_phantom(200e3, 400, ["GdPO4"], "C", 3000, 0.6, 0.3, seed=0)
    assert 0.27 < (ph.phase > 0).mean() < 0.36
    img = np.where(ph.phase > 0, 5000.0, 1000.0) + np.random.default_rng(3).normal(0, 50, ph.phase.shape)
    m = measure_image(img, ph.pixel_nm)
    assert abs(m["coverage"] - (ph.phase > 0).mean()) < 0.05


def test_display_levels_match_operator_convention():
    ph = particle_phantom(100e3, 200, ["LaPO4"], "C", 3000, 0.5, 0.25, seed=1)
    counts = np.where(ph.phase > 0, 900.0, 300.0)
    d = display_image(counts, ph)
    assert abs(d[ph.phase == 0].mean() - DISPLAY_LEVELS[0]) < 1e-6
    assert abs(d[ph.phase > 0].mean() - DISPLAY_LEVELS[1]) < 1e-6


def test_detector_calibration_values_present():
    assert DETECTORS[ETD].scan_tau_dwell > 1.0               # measured ETD scan filter (Helios)
    assert 0.1 < DETECTORS[BSE_CH].dqe < 0.5 and DETECTORS[BSE_CH].noise_floor_frac > 0
