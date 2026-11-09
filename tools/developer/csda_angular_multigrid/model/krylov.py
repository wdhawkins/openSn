"""Richardson vs (restarted) GMRES on the Fourier-block-diagonal CSDA operator.

The periodic-slab operator is block diagonal over Fourier modes, so each scheme's operator
I - T(lam_k) is assembled per mode and GMRES runs on the union (matvec = blockwise products).
Left preconditioning: (I - T_scheme) = P^{-1}(I - T_SI), so GMRES on I - T_scheme is
left-preconditioned GMRES with preconditioner P^{-1} = I + C*Sig (DSA / cascade).

  krylov.py LIBRARY inf|periodic [iso|beam]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bxslib import read_csda  # noqa: E402
from fourier import Model, legendre_table  # noqa: E402


def gmres(blocks, b, tol=1e-8, restart=30, maxit=3000):
    """Left-preconditioned GMRES on block-diagonal A; returns matvec count and residual history."""
    def mv(v):
        return np.concatenate([A @ v[s] for A, s in blocks])

    x = np.zeros_like(b)
    r = b.copy()
    b0 = np.linalg.norm(b)
    hist = [1.0]
    its = 0
    while its < maxit:
        beta = np.linalg.norm(r)
        V = [r / beta]
        H = np.zeros((restart + 1, restart), dtype=complex)
        e1 = np.zeros(restart + 1, dtype=complex)
        e1[0] = beta
        for j in range(restart):
            w = mv(V[j])
            its += 1
            for i in range(j + 1):
                H[i, j] = np.vdot(V[i], w)
                w = w - H[i, j] * V[i]
            H[j + 1, j] = np.linalg.norm(w)
            y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], e1[:j + 2], rcond=None)
            res = np.linalg.norm(e1[:j + 2] - H[:j + 2, :j + 1] @ y) / b0
            hist.append(res)
            if res < tol or H[j + 1, j] < 1e-300:
                break
            V.append(w / H[j + 1, j])
        x = x + np.column_stack(V[:len(y)]) @ y
        r = b - mv(x)
        if np.linalg.norm(r) / b0 < tol:
            break
    return its, hist


def richardson(blocks_T, b, tol=1e-8, maxit=20000):
    """x <- T x + b; residual measured as ||b - (I - T)x|| / ||b|| (same norm as GMRES)."""
    x = np.zeros_like(b)
    b0 = np.linalg.norm(b)
    for n in range(1, maxit + 1):
        Tx = np.concatenate([T @ x[s] for T, s in blocks_T])
        r = b - (x - Tx)
        if np.linalg.norm(r) / b0 < tol:
            return n - 1
        x = Tx + b
    return maxit


if __name__ == "__main__":
    lib = sys.argv[1]
    mode = sys.argv[2]  # "inf" (lambda = 0 only) or "periodic"
    src = sys.argv[3] if len(sys.argv) > 3 else "iso"  # iso | beam
    xs = read_csda(lib)
    m = Model(xs)
    L, G = m.L, m.G
    n = G * (L + 1)
    lv = [l for l in (7, 3, 1) if l < L]
    lams = [0.0] if mode == "inf" else [0.0] + list(np.logspace(np.log10(2 * np.pi / 0.5), 5, 24))
    schemes = {"SI": dict(), "DSA": dict(dsa="mg"), "cascade+DSA": dict(levels=lv, dsa="mg"),
               "cascade+DSA S8/4/2": dict(levels=lv, dsa="mg", coarse_quad=True)}
    sweeps = {"SI": 1.0, "DSA": 1.0, "cascade+DSA": 1.0 + len(lv),
              "cascade+DSA S8/4/2": 1.0 + sum((l + 1) / (L + 1) for l in lv)}
    # Right-hand side: one fine sweep of a unit isotropic source in every group, every mode.
    rhs = []
    T = {k: [] for k in schemes}
    for lam in lams:
        HF = m.H(lam, m.st, L + 1, L, L)
        q = np.zeros(n)
        if src == "iso":
            q[::L + 1] = 1.0
        else:  # mono-directional source along the most normal S_N direction, group 0
            mu, w = m.quad(L + 1)
            q[:L + 1] = legendre_table(np.array([mu.max()]), L)[:, 0]
        bsi = HF @ q
        for k, kw in schemes.items():
            T[k].append(m.T(lam, **kw))
        rhs.append(bsi)
    sl = [slice(i * n, (i + 1) * n) for i in range(len(lams))]
    print(f"{os.path.basename(lib)} {mode} {src}: {len(lams)} Fourier mode(s), {n} unknowns/mode; "
          "tol 1e-8 (relative residual)")
    print(f"{'scheme':20s} {'Richardson':>10s} {'GMRES(30)':>10s} {'GMRES(inf)':>10s} "
          f"{'sweeps/it':>9s}  sweep-equivalents: Rich / GMRES(30)")
    for k in schemes:
        # The preconditioner maps the SI residual; apply it to the SI right-hand side.
        Mb = []
        for i, lam in enumerate(lams):
            # P^{-1} b with P^{-1} = (I - T_k)(I - T_SI)^{-1}
            A_si = np.eye(n) - T["SI"][i]
            Mb.append((np.eye(n) - T[k][i]) @ np.linalg.solve(A_si, rhs[i]))
        b = np.concatenate(Mb).astype(complex)
        blocksT = list(zip(T[k], sl))
        blocksA = [(np.eye(n) - Ti, s) for Ti, s in blocksT]
        nr = richardson(blocksT, b)
        ng30, _ = gmres(blocksA, b, restart=30)
        ngi, _ = gmres(blocksA, b, restart=400, maxit=400)
        s = sweeps[k]
        print(f"{k:20s} {nr:10d} {ng30:10d} {ngi:10d} {s:9.2f}  {nr * s:7.0f} / {ng30 * s:7.0f}",
              flush=True)
