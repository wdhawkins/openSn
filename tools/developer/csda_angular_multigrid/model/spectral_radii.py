#!/usr/bin/env python3
"""Model spectral radii of SI, WGDSA, the angular multigrid, and angular multigrid + WGDSA.

For each CSDA library, the largest spectral radius over Fourier wavenumbers and charged groups of
the slab model (S16, levels L/2, L/4, ..., 1), as quoted in the note's 1D tables.

Usage: spectral_radii.py LIBRARY [LIBRARY ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bxslib import read_csda  # noqa: E402
from mmg_test_reference import levels, spectral_radius  # noqa: E402


def main():
    for lib in sys.argv[1:]:
        xs = read_csda(lib)
        L = xs["L"]
        rhos = [spectral_radius(xs, L),
                spectral_radius(xs, L, dsa="wg"),
                spectral_radius(xs, L, levels=levels(L)),
                spectral_radius(xs, L, levels=levels(L), dsa="wg")]
        print(f"{os.path.basename(lib)} P{L}: SI {rhos[0]:.4f}  WGDSA {rhos[1]:.4f}  "
              f"Ang. MG {rhos[2]:.4f}  Ang. MG + WGDSA {rhos[3]:.4f}")


if __name__ == "__main__":
    main()
