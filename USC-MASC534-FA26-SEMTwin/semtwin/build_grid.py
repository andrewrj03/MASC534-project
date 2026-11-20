"""Rebuild the thin-film forward-model grid:  python -m semtwin.build_grid [--n 3000]"""
import argparse
import time

from .thinfilm import compute_grid

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="electrons per grid point")
    a = ap.parse_args()
    t = time.time()
    print("wrote", compute_grid(n=a.n), f"in {time.time() - t:.0f} s")
