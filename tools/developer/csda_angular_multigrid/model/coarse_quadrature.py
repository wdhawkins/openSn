#!/usr/bin/env python3
"""Coarse-level angular quadratures in the slab model (the note's open issue).

Compares cascades with + WGDSA, each level on the fine S16 quadrature or on a Gauss-Legendre
quadrature of L_k + 1 points, by spectral radius (max over lambda) and by convergence per sweep.
A level of order L_k on a product quadrature costs (L_k + 1)^2 / (L + 1)^2 of a fine 3D sweep
((L_k + 1) / 16 in the slab). With --scan, also prints the spectral radius against lambda.

Usage: coarse_quadrature.py LIBRARY [--scan]   (LIBRARY of order 7, e.g. the CEPXS P7 Al library)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bxslib import read_csda  # noqa: E402
from fourier import Model, rho  # noqa: E402

N = 16
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
CASCADES = [("WGDSA", (), False), ("P7>P3>P1+WGDSA", (3, 1), False),
            ("P7>P3+WGDSA", (3,), False), ("P7>P1+WGDSA", (1,), False),
            ("P7>P5>P3>P1+WGDSA", (5, 3, 1), False),
            ("P7>P3>P1+WGDSA coarseQ", (3, 1), True),
            ("P7>P1+WGDSA coarseQ", (1,), True),
            ("P7>P3+WGDSA coarseQ", (3,), True)]


def main():
    m = Model(read_csda(sys.argv[1]))
    L = m.L

    def cost(levels, coarse, dims):
        if not coarse:
            return 1.0 + len(levels)
        if dims == 1:
            return 1.0 + sum((lk + 1) / N for lk in levels)
        return 1.0 + sum((lk + 1) ** 2 / (L + 1) ** 2 for lk in levels)

    print(f"{'scheme':26s} {'rho':>6s} {'-ln rho':>8s} {'cost1d':>6s} {'per1d':>6s} "
          f"{'cost3d':>6s} {'per3d':>6s}")
    for name, lv, cq in CASCADES:
        r = max(rho(m.T(lam, levels=lv, dsa="wg", N=N, coarse_quad=cq)) for lam in LAMS)
        a = -np.log(r)
        c1, c3 = cost(lv, cq, 1), cost(lv, cq, 3)
        print(f"{name:26s} {r:6.3f} {a:8.3f} {c1:6.2f} {a / c1:6.3f} {c3:6.2f} {a / c3:6.3f}")
    if "--scan" in sys.argv:
        print("lambda   WGDSA  MG+WGDSA  MG+WGDSA(coarseQ)")
        for lam in [0.0, 1, 10, 100, 300, 1000, 5000]:
            a = rho(m.T(lam, dsa="wg", N=N))
            b = rho(m.T(lam, levels=(3, 1), dsa="wg", N=N))
            c = rho(m.T(lam, levels=(3, 1), dsa="wg", N=N, coarse_quad=True))
            print(f"{lam:7.1f}  {a:.3f}  {b:.3f}     {c:.3f}")


if __name__ == "__main__":
    main()
