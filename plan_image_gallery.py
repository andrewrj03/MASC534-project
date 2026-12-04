"""Gallery check: the planner's recommended image for 12 sample setups, rendered with the same code as the app
(semtwin/plan_images.py). Writes docs/figures/fig17_plan_image_gallery.png and validation/data/plan_image_gallery.json.
Run: python validation/plan_image_gallery.py"""
import sys, json, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from semtwin import sample_setup as ss
from semtwin.detection import DETECTORS, DEFAULT_BSE_PROFILE
from semtwin.planner import recommend
from semtwin.plan_images import plan_image

def S(**k):
    s = ss.ExperimentSetup()
    for a, b in k.items(): setattr(s, a, b)
    return s

CASES = [
 ("Al + Al2Cu alloy", S(phases=["Al", "Al2Cu (θ phase)"], feature_nm=500)),
 ("Al–Cu, 100 nm phases", S(phases=["Al", "Cu"], feature_nm=100)),
 ("Steel Fe / Fe3C", S(phases=["Fe", "Fe3C (cementite)"], feature_nm=300)),
 ("Ni / Ni3Al superalloy", S(phases=["Ni", "Ni3Al"], feature_nm=200)),
 ("Si surface topography", S(phases=["Si"], goal="Surface topography / morphology", feature_nm=200)),
 ("Au particles on C", S(sample_type="Particles on substrate", phases=["Au"], substrate="C", particle_nm=50, feature_nm=50,
                         goal="Particle size & shape")),
 ("LaPO4 powder on C (insulating)", S(sample_type="Particles on substrate", phases=["LaPO4"], substrate="C", particle_nm=2000,
                         feature_nm=500, electrical="Insulating", goal="Particle size & shape")),
 ("NiAl film on Si", S(sample_type="Thin film on substrate", film="NiAl", film_nm=100, substrate="Si", feature_nm=300)),
 ("Polymer PMMA (beam sensitive)", S(phases=["PMMA"], goal="Surface topography / morphology", feature_nm=200,
                         beam_sensitivity="Beam-sensitive (polymer, biological)")),
 ("Cu/W composite", S(phases=["Cu", "W"], feature_nm=1000)),
 ("Al + Al2Cu, ETD 5 kV (SE)", S(phases=["Al", "Al2Cu (θ phase)"], feature_nm=500)),
 ("Steel, in-lens SE 5 kV", S(phases=["Fe", "Fe3C (cementite)"], feature_nm=300)),
]
FORCE = {"Al + Al2Cu, ETD 5 kV (SE)": ("ETD – Everhart–Thornley (chamber SE)", 5.0),
         "Steel, in-lens SE 5 kV": ("In-lens SE (T2 / TLD-type)", 5.0)}
if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "gallery"
    fig, axs = plt.subplots(3, 4, figsize=(16, 14.5))
    rows = []
    for ax, (name, s) in zip(axs.ravel(), CASES):
        t0 = time.time()
        phases = s.imaged_materials()
        try:
            from semtwin.materials import get_material
            [get_material(p) for p in phases]
        except Exception as e:
            ax.set_title(f"{name}\nmissing material {e}", fontsize=8); ax.axis('off'); continue
        gentle = s.effectively_insulating or s.beam_sensitivity.startswith(("Beam", "Hydr"))
        best, plans = recommend(phases, s.feature_nm, s.planner_goal, s.source, s.effectively_insulating, s.n_side, 20,
                                s.max_frame_s, detectors=s.imaging_detectors, surface=s.surface_goal,
                                I_max=0.1e-9 if gentle else None, bse_profile=DEFAULT_BSE_PROFILE)
        if name in FORCE:
            from semtwin.planner import evaluate
            dname, kv = FORCE[name]
            best = evaluate(phases, s.feature_nm, s.planner_goal, kv, s.source, dname, n_side=s.n_side,
                            max_frame_s=s.max_frame_s, bse_profile=DEFAULT_BSE_PROFILE)
        feat = max(s.feature_nm, best.planned_feature_nm or 0)
        r = plan_image(s, best, feat, "composition" if s.planner_goal == "composition" and len(set(phases)) > 1 else "topography",
                       DEFAULT_BSE_PROFILE, s.effectively_insulating)
        ax.imshow(r["display"], cmap='gray', vmin=0, vmax=1, interpolation='nearest'); ax.axis('off')
        det = best.detector.split(' (')[0].split(' – ')[0]
        q = r["quality"]
        ax.set_title(f"{name}\n{det}, {best.E0_keV:g} kV, {best.Ip_A*1e9:.2g} nA, {best.dwell_s*1e6:.2g} µs, probe {best.probe_nm:.1f} nm\n"
                     f"×{best.frames} frames, pixel SNR {q["pixel_snr"]:.0f}, pixel CNR {q['pixel_cnr']:.1f}, C·√N {best.cnr:.0f}", fontsize=8)
        rows.append(dict(case=name, det=det, kV=best.E0_keV, nA=best.Ip_A*1e9, frames=best.frames, clean=best.clean, us=best.dwell_s*1e6, probe=best.probe_nm,
                         cnr=best.cnr, n_px=best.n_det_per_pixel, **q, t=round(time.time()-t0, 1)))
        print(rows[-1], flush=True)
    fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures', 'fig17_plan_image_gallery.png'), dpi=80)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'plan_image_gallery.json'), 'w'), indent=1, default=float)
