"""Validation of the feature-contrast model used by the planner (README Sec. 3, Table 3).

The beam lands on a D x D cylindrical feature set flush into a matrix (CASINO-type shape geometry); the retained
fraction of the bulk BSE contrast is g = (eta_on - eta_matrix) / (eta_feature_bulk - eta_matrix).
Checks: (i) both bulk limits are reproduced exactly; (ii) g for high-contrast pairs vs. the old exit-radius rule
f = P(r_exit < D/2), which the planner used before and which under-estimated small-feature contrast."""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..")]
from semtwin.montecarlo import simulate, Layer, bulk          # noqa: E402
from semtwin.materials import get_material                    # noqa: E402

N = 6000


def main():
    Cu, Al = get_material("Cu"), get_material("Al")
    print("Limits (15 kV):")
    print("  huge Cu inclusion in Al = bulk Cu:",
          simulate([Layer(Al, np.inf)], 15, n_electrons=N, seed=1, n_traj=0, inclusion=(Cu, 1e5, 1e5)).eta,
          bulk(Cu, 15, n_electrons=N, seed=1, n_traj=0).eta)
    print("  Al inclusion in Al = bulk Al:",
          simulate([Layer(Al, np.inf)], 15, n_electrons=N, seed=1, n_traj=0, inclusion=(Al, 150, 300)).eta,
          bulk(Al, 15, n_electrons=N, seed=1, n_traj=0).eta)
    print("\nRetained contrast g (explicit MC) vs. old exit-radius fraction f:")
    print("pair      E0   D(nm)   g_MC (±1σ)   f_old")
    for fe, ma in [("Au", "C"), ("Cu", "Al")]:
        F, M = get_material(fe), get_material(ma)
        for E0 in (5, 15):
            rm = bulk(M, E0, n_electrons=N, seed=1, n_traj=0)
            rf = bulk(F, E0, n_electrons=N, seed=1, n_traj=0)
            for D in (20, 50, 100, 300):
                ron = simulate([Layer(M, np.inf)], E0, n_electrons=N, seed=1, n_traj=0, inclusion=(F, D / 2, D))
                g = (ron.eta - rm.eta) / (rf.eta - rm.eta)
                sg = np.sqrt(2 * 0.3 * 0.7 / N) / abs(rf.eta - rm.eta)
                f = np.mean(np.hypot(*rm.bse_exit_xy_nm.T) < D / 2)
                print(f"{fe}-in-{ma:3s} {E0:3d} {D:6d}   {g:5.2f} ± {sg:.2f}   {f:5.2f}")


if __name__ == "__main__":
    main()
