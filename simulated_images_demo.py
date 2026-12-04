"""Simulated SE/BSE images for Al with Cu precipitates (Fig. 8).

    python examples/simulated_images_demo.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from semtwin.materials import get_material  # noqa: E402
from semtwin.analytical import eta_compound, se_yield  # noqa: E402
from semtwin.planner import recommend, evaluate, mc_summary, eta_for, bse_contrast_r50_nm  # noqa: E402
from semtwin.imaging import feature_visibility  # noqa: E402
from semtwin.detection import DETECTORS, ETD  # noqa: E402
from semtwin.imaging import default_phantom, render  # noqa: E402

PHASES, FEATURE = ["Al", "Cu"], 500.0


def image(plan, ph):
    det = DETECTORS[plan.detector]
    etas = [eta_for(p, float(plan.E0_keV)) for p in ph.phase_names]
    d1 = [se_yield(get_material(p), plan.E0_keV, eta=0.0) for p in ph.phase_names]
    Zs = [get_material(p).mean_Z for p in ph.phase_names]
    r50 = max(mc_summary(p, float(plan.E0_keV))["r50"] for p in ph.phase_names)
    return render(ph, etas, Zs, d1, E0_keV=plan.E0_keV, Ip_A=plan.Ip_A, dwell_s=plan.dwell_s,
                  detector_signal=det.signal, collection_eff=det.collection_eff, probe_nm=plan.probe_nm,
                  bse_r50_nm=r50, bse_contrast_r50_nm=bse_contrast_r50_nm(ph.phase_names, plan.E0_keV, FEATURE),
                  etd_directionality=0.3 if det.name.startswith("ETD") else 0.0)["counts"]


def main():
    best, _ = recommend(PHASES, FEATURE, "composition")
    ph = default_phantom(FEATURE, PHASES)
    plans = [
        ("(a) Recommended: BSE, %g kV" % best.E0_keV, best),
        ("(b) BSE, 20 kV (same dwell)", evaluate(PHASES, FEATURE, "composition", 20, Ip_A=best.Ip_A,
                                                dwell_s=best.dwell_s)),
        ("(c) ETD-SE, %g kV" % best.E0_keV, evaluate(PHASES, FEATURE, "composition", best.E0_keV,
                                                     detector=ETD,
                                                     Ip_A=best.Ip_A, dwell_s=best.dwell_s)),
        ("(d) BSE, %g kV, 10x lower current" % best.E0_keV,
         evaluate(PHASES, FEATURE, "composition", best.E0_keV, Ip_A=best.Ip_A / 10, dwell_s=best.dwell_s)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, (title, p) in zip(axes, plans):
        im = image(p, ph)
        vis = feature_visibility(ph, im)
        nv = sum(v["visible"] for v in vis)
        ax.imshow(im, cmap="gray")
        ax.set_title(f"{title}\nC√n = {p.cnr:.1f} · inclusions visible {nv}/{len(vis)}", fontsize=8)
        ax.axis("off")
        L = 0.2 * ph.fov_nm
        ax.plot([10, 10 + L / ph.pixel_nm], [245, 245], "y-", lw=2)
        ax.text(10, 236, f"{L / 1000:.1f} µm", color="y", fontsize=7)
    fig.suptitle("Fig. 8  Simulated images, Al matrix with Cu inclusions (0.25–2 µm) plus a bump and a scratch "
                 "(topography only)", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(ROOT, "docs", "figures", "fig8_simulated_images.png"))


if __name__ == "__main__":
    main()
