"""Continuous-space slab Fourier analysis of OpenSn's CSDA source iteration with
angular-multigrid (P_L cascade + optimal delta correction) and DSA.

Model: error mode exp(i*lam*x) in an infinite homogeneous slab, S_N Gauss-Legendre angles,
Legendre moments 0..L, multigroup energy with the OpenSn linear-discontinuous-in-energy CSDA
term (group-integrated flux + cellwise slope, upwinded in energy inside the sweep), all groups in
one groupset (Jacobi in group-to-group scattering, as in OpenSn's WGS).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legval


def legendre_table(mu, L):
    return np.array([legval(mu, np.eye(L + 1)[l]) for l in range(L + 1)])  # (L+1, Nd)


class Model:
    def __init__(self, xs):
        self.xs = xs
        self.G = xs["G"]
        self.L = xs["L"]
        self.sig = xs["sig"]
        self.st = xs["sigma_t"]
        self.S = xs["S"]
        self.dE = xs["dE"]
        self.charged = self.S > 0.0
        self.Mcache = {}

    # ---- directional sweep operator ------------------------------------------------------
    def Hd(self, lam, mu, st, st_slope=None):
        """Psi response (G x G) of the CSDA energy sweep for one direction to a Psi-row source.

        st_slope: total cross section of the energy-slope equation (default st)."""
        G, S, dE, ch = self.G, self.S, self.dE, self.charged
        st_slope = st if st_slope is None else st_slope
        A = np.zeros((2 * G, 2 * G), dtype=complex)
        im = 1j * lam * mu
        for g in range(G):
            if ch[g]:
                A[g, g] = im + st[g] + S[g] / dE[g]
                A[g, G + g] = -S[g]
                A[G + g, g] = 3.0 * S[g] / dE[g] ** 2
                A[G + g, G + g] = im + st_slope[g] + 3.0 * S[g] / dE[g]
                if g > 0 and ch[g - 1]:
                    A[g, g - 1] = -S[g - 1] / dE[g - 1]
                    A[g, G + g - 1] = S[g - 1]
                    A[G + g, g - 1] = -(3.0 / dE[g]) * S[g - 1] / dE[g - 1]
                    A[G + g, G + g - 1] = (3.0 / dE[g]) * S[g - 1]
            else:
                A[g, g] = im + st[g]
                A[G + g, G + g] = 1.0
        rhs = np.zeros((2 * G, G), dtype=complex)
        rhs[:G, :G] = np.eye(G)
        return np.linalg.solve(A, rhs)[:G, :]

    def quad(self, N):
        if N not in self.Mcache:
            mu, w = leggauss(N)
            self.Mcache[N] = (mu, w)
        return self.Mcache[N]

    def H(self, lam, st, N, Lin, Lout, st_slope=None):
        """Source moments (G,Lin+1) -> flux moments (G,Lout+1), (g major, l minor)."""
        mu, w = self.quad(N)
        Lmax = max(Lin, Lout)
        P = legendre_table(mu, Lmax)
        m2d = ((2 * np.arange(Lin + 1) + 1) / 2.0)[:, None] * P[:Lin + 1]  # (Lin+1, Nd)
        d2m = w[None, :] * P[:Lout + 1]  # (Lout+1, Nd)
        out = np.zeros((self.G * (Lout + 1), self.G * (Lin + 1)), dtype=complex)
        for d in range(N):
            out += np.kron(self.Hd(lam, mu[d], st, st_slope), np.outer(d2m[:, d], m2d[:, d]))
        return out

    def Sig(self, L, delta=None):
        """Scattering matrix on moments 0..L; delta (G,) subtracted from within-group moments."""
        G = self.G
        out = np.zeros((G * (L + 1), G * (L + 1)))
        for l in range(L + 1):
            s = self.sig[l].copy()
            if delta is not None:
                s[np.diag_indices(G)] -= delta
            E = np.zeros((L + 1, L + 1))
            E[l, l] = 1.0
            out += np.kron(s, E)
        return out

    def sd(self, ell):
        """Within-group scattering moment ell (zero beyond the library)."""
        return np.diag(self.sig[ell]) if ell < len(self.sig) else np.zeros(self.G)

    def restrict(self, Lfrom, Lto):
        G = self.G
        R = np.zeros((G * (Lto + 1), G * (Lfrom + 1)))
        for g in range(G):
            for l in range(Lto + 1):
                R[g * (Lto + 1) + l, g * (Lfrom + 1) + l] = 1.0
        return R

    def dsa(self, lam, kind):
        """P0 diffusion correction operator: R0 (G) -> f (G)."""
        G, st, S, dE = self.G, self.st, self.S, self.dE
        rem = np.where(self.charged, S / dE, 0.0)
        s0 = np.diag(self.sig[0])
        s1 = np.diag(self.sig[1]) if self.L >= 1 else np.zeros(G)
        if kind == "wg_nocsda":  # what WGDSA would build today (no S/dE)
            D = 1.0 / (3.0 * (st - s1))
            A = np.diag(D * lam**2 + st - s0)
        elif kind == "wg":
            D = 1.0 / (3.0 * (st - s1 + rem))
            A = np.diag(D * lam**2 + st - s0 + rem)
        elif kind == "mg":  # full groupset P0 diffusion incl. transfers and step CSDA feed
            D = 1.0 / (3.0 * (st - s1 + rem))
            A = np.diag(D * lam**2 + st + rem) - self.sig[0]
            for g in range(1, G):
                if self.charged[g] and self.charged[g - 1]:
                    A[g, g - 1] -= S[g - 1] / dE[g - 1]
        else:
            raise ValueError(kind)
        return np.linalg.inv(A)

    # ---- iteration operators -------------------------------------------------------------
    def T(self, lam, levels=(), dsa=None, delta=True, coarse_quad=False, N=None,
          fine_delta=False):
        """Error-propagation matrix of one outer iteration.

        fine_delta: the fine sweep removes the optimal delta of order L (next level levels[0])
        from the group-average equation and the within-group scattering, as OpenSn's groupset
        option moment_multigrid_fine_delta does."""
        G, L = self.G, self.L
        N = N or (L + 1)
        nf = G * (L + 1)
        I = np.eye(nf)
        df = (np.maximum(0.5 * (self.sd(levels[0] + 1) + self.sd(L)), 0.0)
              if fine_delta and len(levels) else None)
        SigF = self.Sig(L, df)
        HF = (self.H(lam, self.st - df, N, L, L, st_slope=self.st) if df is not None
              else self.H(lam, self.st, N, L, L))
        T = HF @ SigF  # x_half = T x
        R = SigF @ (T - I)  # residual source moments (all L), as operator on x
        Lprev = L
        levels = list(levels)
        for k, Lk in enumerate(levels):
            # Morel-Manteuffel optimal delta (Eq. A4) for the moments that only this level
            # corrects; the next level after the last one is the scalar-flux DSA (order 0).
            nxt = levels[k + 1] if k + 1 < len(levels) else 0
            dk = (np.maximum(0.5 * (self.sd(nxt + 1) + self.sd(Lk)), 0.0) if delta
                  else np.zeros(G))
            Nk = (Lk + 1) if coarse_quad else N
            Rk = self.restrict(Lprev, Lk) @ R
            Hk = self.H(lam, self.st - dk, Nk, Lk, Lk)
            ek = Hk @ Rk  # correction moments 0..Lk
            T = T + self.restrict(L, Lk).T @ ek
            R = self.Sig(Lk, dk) @ ek
            Lprev = Lk
        if dsa is not None:
            R0 = self.restrict(Lprev, 0) @ R
            f = self.dsa(lam, dsa) @ R0
            T = T + self.restrict(L, 0).T @ f
        return T


def rho(T):
    return np.max(np.abs(np.linalg.eigvals(T)))
