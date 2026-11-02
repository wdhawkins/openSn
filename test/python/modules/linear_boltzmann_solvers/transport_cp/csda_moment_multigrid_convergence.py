#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""Moment-multigrid convergence must follow its Fourier analysis.

An aluminum slab 0.2 cm thick (about 100 mean free paths in the least collisional group) with
vacuum boundaries and a uniform isotropic source in every group is solved with classic Richardson
and moment multigrid without DSA, starting at scattering orders 15 (coarse levels 7, 3, 1) and 7
(coarse levels 3, 1) with the same S16 quadrature at every level.

Its slowest error modes are the spatially flat modes of the interior, whose decay is independent of
the spatial discretization. A Fourier analysis of the same scheme for an infinite medium (S16
Gauss-Legendre, the CEPXS-BFP Al_40ge_p15 library truncated at the scattering order, the
linear-discontinuous-in-energy CSDA sweep, Jacobi coupling of the groups, and the delta correction
delta_g = max(sigma_{L_k+1,gg}, 0) at level L_k) gives spectral radii 0.8470 (P15) and 0.8617 (P7);
source iteration has 0.9917. Iterating that infinite-medium error operator from a zero initial
guess with OpenSn's convergence test (the pointwise change relative to the local scalar flux, with
the rate estimate of ConvergenceRateEstimator) needs 157 (P15) and 174 (P7) iterations to
l_abs_tol = 1e-10.

The test prints the iteration counts, recovered from the sweep count (one fine sweep and one sweep
per coarse level per iteration, plus the final sweep). Without the delta correction neither case
converges within the 400-iteration limit, and source iteration needs thousands of iterations.
"""

import os

from mpi4py import MPI

from pyopensn.aquad import GLProductQuadrature1DSlab
from pyopensn.mesh import OrthogonalMeshGenerator
from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
from pyopensn.source import VolumetricSource
from pyopensn.xs import MultiGroupXS

rank = MPI.COMM_WORLD.rank


def num_iterations(scattering_order):
    xs = MultiGroupXS()
    xs.LoadFromCEPXS(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "../../../../assets/xs/Al_40ge_p15_CEPXS_CSDA.bxslib"),
        material_id=0,
        csda_format=True)
    num_groups = xs.num_groups

    num_cells = 200
    width = 0.2
    grid = OrthogonalMeshGenerator(
        node_sets=[[i * width / num_cells for i in range(num_cells + 1)]]).Execute()
    grid.SetUniformBlockID(0)

    problem = DiscreteOrdinatesProblem(
        mesh=grid,
        num_groups=num_groups,
        groupsets=[
            {
                "groups_from_to": (0, num_groups - 1),
                "angular_quadrature": GLProductQuadrature1DSlab(
                    n_polar=16, scattering_order=scattering_order),
                "inner_linear_method": "classic_richardson",
                "l_abs_tol": 1.0e-10,
                "l_max_its": 400,
                "apply_moment_multigrid": True,
            }
        ],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(block_ids=[0], group_strength=[1.0] * num_groups)],
        boundary_conditions=[
            {"name": "zmin", "type": "vacuum"},
            {"name": "zmax", "type": "vacuum"},
        ],
        options={"csda_enabled": True, "verbose_inner_iterations": False},
    )
    solver = SteadyStateSourceSolver(problem=problem)
    solver.Initialize()
    solver.Execute()

    num_levels = 0
    level = scattering_order // 2
    while level >= 1:
        num_levels += 1
        level //= 2
    return (solver.GetNumSweeps() - 1) // (1 + num_levels)


if __name__ == "__main__":
    p15 = num_iterations(15)
    p7 = num_iterations(7)
    if rank == 0:
        print(f"MMG_P15_ITERATIONS={p15}")
        print(f"MMG_P7_ITERATIONS={p7}")
