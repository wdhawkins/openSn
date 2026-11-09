#!/usr/bin/env python3
"""Level-schedule comparison of the slab model (the note's level-schedule table).

For each schedule (list of coarse scattering orders after the fine sweep), prints the spectral
radius and the sweeps needed to reduce a random all-moment error by a factor of 1e10 at
lambda = 15.7 1/cm, the slowest mode of the 0.2 cm slab (worst of three random starts), with the
energy-coupled P0 diffusion correction applied after the last level. Sweeps = iterations times
(1 + number of levels).

Usage: schedules.py LIBRARY L [etc]
  etc  truncate a higher-order library to P_L with the extended transport correction
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bxslib import read_csda  # noqa: E402
from fourier import Model, rho  # noqa: E402

SCHEDULES = {
    15: [[7, 3, 1], [11, 7, 3, 1], [7, 1], [3, 1], [5, 1], [9, 5, 1]],
    7: [[3, 1], [5, 3, 1], [5, 1], [4, 2, 1], [3], [1]],
    5: [[2, 1], [3, 1], [4, 2, 1], [3]],
    3: [[1], [2, 1], [2]],
}


def main():
    lib, L = sys.argv[1], int(sys.argv[2])
    etc = len(sys.argv) > 3
    xs = read_csda(lib)
    Lmax = xs["L"]
    sig = np.zeros((L + 2, xs["G"], xs["G"]))
    sig[:min(L + 2, Lmax + 1)] = xs["sig"][:L + 2]
    st = xs["sigma_t"].copy()
    if etc and L < Lmax:
        d = np.diag(sig[L + 1]).copy()
        st -= d
        for ell in range(L + 2):
            sig[ell][np.diag_indices(xs["G"])] -= d
    sub = dict(xs)
    sub.update(L=L, sig=sig, sigma_t=st)
    m = Model(sub)
    print(f"{os.path.basename(lib)} L={L} ETC={etc}")
    rng = np.random.default_rng(0)
    starts = [rng.standard_normal(m.G * (L + 1)) for _ in range(3)]
    for lv in [[]] + SCHEDULES[L]:
        T = m.T(15.7, levels=lv, N=16, dsa="mg")
        its = 0
        for v in starts:
            e = v.astype(complex)
            n0 = np.linalg.norm(e)
            k = 0
            while np.linalg.norm(e) > 1e-10 * n0 and k < 20000:
                e = T @ e
                k += 1
            its = max(its, k)
        sweeps = its * (1 + len(lv))
        print(f"  levels={str(lv):14s} rho={rho(T):.4f} its={its:5d} sweeps={sweeps:6d}")


if __name__ == "__main__":
    main()
