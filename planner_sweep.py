"""Robustness check of the planner: 16 sample types, 20 nm - 2 um features. Prints the recommended conditions and
checks that they fall inside what is used on real FEG-SEMs (0.5-30 kV; 6.3 pA - 13 nA; dwell 0.1-30 us) and
that no typical manual setting shows the features better. Usage: python examples/planner_sweep.py [start] [stop]"""
import os
import sys
import time

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..")]
from semtwin.planner import recommend, evaluate                     # noqa: E402
from semtwin.detection import ETD, T1, T2, BSE_CH                   # noqa: E402

CASES = [(["Si"], 50, "topography"), (["Au"], 20, "topography"), (["TiC"], 700, "topography"),
         (["Fe"], 200, "topography"), (["Al", "Cu"], 500, "composition"), (["Al", "Cu"], 50, "composition"),
         (["NiAl", "Ni3Al"], 300, "composition"), (["Si", "SiO2"], 100, "composition"),
         (["TiC", "Ti"], 200, "composition"), (["WC", "Co"], 500, "composition"),
         (["Fe", "Cr"], 1000, "composition"), (["Au", "Si"], 30, "composition"),
         (["Al2O3", "ZrO2"], 400, "composition"), (["C", "Si"], 200, "composition"),
         (["Cu", "Zn"], 300, "composition"), (["Ni", "Cr", "Fe"], 100, "composition")]
MANUAL = [("ETD 20 kV 1 nA", ETD, 20, 1e-9), ("ETD 5 kV 0.1 nA", ETD, 5, 1e-10), ("BSE 15 kV 1.6 nA", BSE_CH, 15, 1.6e-9),
          ("T1 15 kV 0.8 nA", T1, 15, 0.8e-9), ("T2 2 kV 0.1 nA", T2, 2, 1e-10)]

a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CASES))
problems = []
for ph, f, g in CASES[a:b]:
    t = time.time()
    best, _ = recommend(ph, f, g)
    realistic = 0.5 <= best.E0_keV <= 30 and 6e-12 <= best.Ip_A <= 13.1e-9 and 0.1e-6 <= best.dwell_s <= 30e-6
    print(f"{'/'.join(ph):12s} {f:5d} nm {g[:4]}: {best.detector.split(' (')[0][:22]:22s} {best.E0_keV:4g} kV "
          f"{best.Ip_A * 1e9:6.3g} nA {best.dwell_s * 1e6:4g} us  probe {best.probe_nm:5.1f} nm  C·√n {best.cnr:5.1f}"
          f"  planned {best.planned_feature_nm:.0f} nm  realistic={realistic}  ({time.time() - t:.0f} s)", flush=True)
    if not realistic:
        problems.append((ph, f, "outside instrument range"))
    for name, det, E, I in MANUAL:
        u = evaluate(ph, best.planned_feature_nm, g, E, detector=det, Ip_A=I, dwell_s=best.dwell_s)
        if u.cnr > best.cnr * 1.05 and u.probe_nm <= best.probe_nm * 1.05:
            problems.append((ph, f, f"{name} gives higher C·√n ({u.cnr:.1f} vs {best.cnr:.1f}) at equal dwell"))
print("\nProblems:", problems if problems else "none")
