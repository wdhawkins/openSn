#!/usr/bin/env python3
"""Reference values for csda_moment_multigrid_convergence.py from the slab Fourier model alone.

For the CSDA libraries of orders 15 and 7 prints, for moment multigrid without DSA (and, at
order 15, also with the fine-sweep delta correction of moment_multigrid_fine_delta):
  - the spectral radius (max over lambda and groups, as in the test docstring) and that of SI;
  - the Richardson iteration count to l_abs_tol, obtained by iterating the lambda = 0
    infinite-medium error operator from a zero initial guess with OpenSn's stopping test
    (pointwise change relative to max(|phi_0|, |phi_m|) at the same node and group, and the
    ConvergenceRateEstimator of iterative_methods/convergence.cc);
and the infinite-medium scalar flux in groups 0, 20, 39 (unit isotropic source in every group).

The lambda = 0 operator does not couple moments of different degree, and an isotropic source
excites only the scalar moment, so the counts hold when the scalar moment converges slowest; the
script prints the spectral radius of each moment degree to check it.

Usage: mmg_test_reference.py P15_LIBRARY P7_LIBRARY [--tol 1e-10]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bxslib import read_csda  # noqa: E402
from fourier import Model, rho  # noqa: E402

ROUNDOFF = 100.0 * np.finfo(float).eps
LAMS = np.concatenate([[0.0], np.logspace(-1, 6, 36)])


def levels(L):
    out, level = [], L // 2
    while level >= 1:
        out.append(level)
        level //= 2
    return out


class RateEstimator:
    """Mirror of opensn::ConvergenceRateEstimator."""

    def __init__(self):
        self.n, self.rate, self.prev, self.prev_ratio, self.expected = 0, 0.0, 0.0, 0.0, 0.0

    def update(self, change):
        self.n += 1
        self.expected = self.rate * self.prev
        if self.n == 1:
            self.rate = 0.0
        else:
            ratio = change / self.prev if self.prev > 0.0 else 1.0
            self.rate = ratio if self.n == 2 else max(ratio, self.prev_ratio)
            self.rate = min(max(self.rate, 0.0), 1.0)
            self.prev_ratio = ratio
        self.prev = change

    def converged(self, tol):
        c = max(self.prev, self.expected)
        return c < ROUNDOFF or c < tol * (1.0 - self.rate)


def truncated(xs, L):
    sub = dict(xs)
    sub["L"] = L
    sub["sig"] = xs["sig"][:L + 2]
    return sub


def iterations(xs, L, tol, max_its=2000, fine_delta=False):
    m = Model(truncated(xs, L))
    T = m.T(0.0, levels=levels(L), N=16, fine_delta=fine_delta).real
    HF = m.H(0.0, m.st, 16, L, L).real
    Q = np.zeros(m.G * (L + 1))
    Q[::L + 1] = 1.0
    xstar = np.linalg.solve(np.eye(len(Q)) - HF @ m.Sig(L), HF @ Q)
    phi0 = np.repeat(np.abs(xstar[::L + 1]), L + 1)
    # Iterate x_{k+1} = T x_k + c from x_0 = 0; the change x_{k+1} - x_k = T^k (I - T) x*.
    x = np.zeros_like(xstar)
    est = RateEstimator()
    for k in range(max_its):
        x_new = xstar - T @ (xstar - x)
        scale = np.maximum(phi0, np.maximum(np.abs(x_new), np.abs(x)))
        est.update(np.max(np.abs(x_new - x) / scale))
        x = x_new
        if est.converged(tol):
            return k + 1
    return None


def moment_spectral_radii(xs, L):
    m = Model(truncated(xs, L))
    T = m.T(0.0, levels=levels(L), N=16).real
    out = []
    for ell in range(L + 1):
        idx = [g * (L + 1) + ell for g in range(m.G)]
        out.append(rho(T[np.ix_(idx, idx)]))
    return out


def spectral_radius(xs, L, **kw):
    r = 0.0
    for g in range(xs["G"]):
        if xs["S"][g] <= 0:
            continue
        sub = dict(G=1, L=L, sigma_t=xs["sigma_t"][[g]], sig=xs["sig"][:L + 2, [g]][:, :, [g]],
                   S=xs["S"][[g]], dE=xs["dE"][[g]])
        m = Model(sub)
        r = max(r, max(rho(m.T(lam, N=16, **kw)) for lam in LAMS))
    return r


def infinite_medium_phi(xs, L=15):
    m = Model(truncated(xs, L))
    HF = m.H(0.0, m.st, 16, L, L).real
    Q = np.zeros(m.G * (L + 1))
    Q[::L + 1] = 1.0
    x = np.linalg.solve(np.eye(len(Q)) - HF @ m.Sig(L), HF @ Q)
    return x[::L + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("p15_library")
    ap.add_argument("p7_library")
    ap.add_argument("--tol", type=float, default=1.0e-10)
    a = ap.parse_args()
    xs = read_csda(a.p15_library)
    print(f"SI spectral radius (P15): {spectral_radius(xs, 15):.4f}")
    for L, path in ((15, a.p15_library), (7, a.p7_library)):
        lib = read_csda(path)
        assert lib["L"] == L, f"{path} has order {lib['L']}, expected {L}"
        print(f"P{L} {os.path.basename(path)}: levels {levels(L)}, MMG spectral radius "
              f"{spectral_radius(lib, L, levels=levels(L)):.4f}, "
              f"iterations to {a.tol:g}: {iterations(lib, L, a.tol)}")
        print("  lambda = 0 spectral radius by moment degree: " + ", ".join(
            f"{ell} {r:.3f}" for ell, r in enumerate(moment_spectral_radii(lib, L))))
    print(f"P15 with moment_multigrid_fine_delta: MMG spectral radius "
          f"{spectral_radius(xs, 15, levels=levels(15), fine_delta=True):.4f}, "
          f"iterations to {a.tol:g}: {iterations(xs, 15, a.tol, fine_delta=True)}")
    phi = infinite_medium_phi(xs)
    print("infinite-medium phi: " + ", ".join(f"g{g} {phi[g]:.13e}" for g in (0, 20, 39)))


if __name__ == "__main__":
    main()
