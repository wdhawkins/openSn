#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
# SPDX-License-Identifier: MIT

"""Moment-multigrid convergence must follow its Fourier analysis.

An aluminum slab 0.2 cm thick (about 100 mean free paths in the least collisional group) with
vacuum boundaries and a uniform isotropic source in every group is solved with classic Richardson
and moment multigrid without DSA, from scattering order 15 (CEPXS-BFP library Al_40ge_p15,
coarse levels 7, 3, 1) and from scattering order 7 (the same deck at Legendre order 7,
Al_40ge_p7, coarse levels 3, 1), with the same S16 quadrature at every level.

Its slowest error modes are the spatially flat modes of the interior, whose decay is independent of
the spatial discretization. A Fourier analysis of the same scheme for an infinite medium (S16
Gauss-Legendre, the linear-discontinuous-in-energy CSDA sweep, Jacobi coupling of the groups, and
Morel and Manteuffel's optimal delta correction
delta_g = max((sigma_{L_{k+1}+1,gg} + sigma_{L_k,gg}) / 2, 0) at level L_k, with L_{k+1} = 0 after
the last level) gives spectral radii 0.7257 (P15) and 0.7282 (P7); source iteration has 0.9917 and
0.9792, and the multigrid without the delta correction 0.9674 and 0.9390. In both cases the scalar
moment converges slowest, so iterating that infinite-medium error operator from a zero initial
guess with OpenSn's convergence test (the pointwise change relative to the local scalar flux, with
the rate estimate of ConvergenceRateEstimator) gives the iteration counts to l_abs_tol = 1e-10:
79 (P15) and 80 (P7). tools/developer/csda_angular_multigrid/model/mmg_test_reference.py computes
these values and the infinite-medium solution below.

The test prints the iteration counts, recovered from the sweep count (one fine sweep and one sweep
per coarse level per iteration, plus the final sweep).

A third case solves a 0.001 cm slab of 4 cells between reflecting boundaries from P15 with moment
multigrid and WGDSA. Its transport goes through the lagged reflected angular fluxes, which the
acceleration corrects with the angular expansion of its moment correction; it converges in 74
iterations. The slab is an infinite medium, so its scalar flux must equal the infinite-medium
solution of the same discrete energy and angle equations, from the Fourier analysis's spatially
flat operator: 5.1452566300671e-03, 1.1857418915854e-01, and 1.5268601075267e-01 in groups 0, 20,
and 39. The test prints the largest relative difference from these.

The groupset option moment_multigrid_fine_delta also removes the optimal delta of order 15,
delta_g = max((sigma_{8,gg} + sigma_{15,gg}) / 2, 0), from the fine sweep's group-average equation
and within-group scattering. In a slab, S16 Gauss-Legendre with P15 scattering is a Galerkin
quadrature, so this leaves the solution unchanged: the reflecting case repeated with the option
must again give the infinite-medium solution. It speeds up the moments 8 to 15, which only the fine
sweep corrects, so it pays off with WGDSA: the Fourier analysis of the vacuum slab with moment
multigrid and WGDSA gives spectral radii 0.5746 without and 0.4031 with the option, and the
test prints the iteration counts of both, 32 and 21, with a 50-cell mesh.
"""

import os

from mpi4py import MPI

from pyopensn.aquad import GLProductQuadrature1DSlab
from pyopensn.fieldfunc import FieldFunctionInterpolationVolume
from pyopensn.logvol import RPPLogicalVolume
from pyopensn.mesh import OrthogonalMeshGenerator
from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
from pyopensn.source import VolumetricSource
from pyopensn.xs import MultiGroupXS

rank = MPI.COMM_WORLD.rank

INFINITE_MEDIUM_PHI = {0: 5.1452566300671e-03, 20: 1.1857418915854e-01, 39: 1.5268601075267e-01}


def solve(scattering_order, num_cells=200, width=0.2, boundary="vacuum", apply_wgdsa=False,
          fine_delta=False):
    xs = MultiGroupXS()
    xs.LoadFromCEPXS(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     f"../../../../assets/xs/Al_40ge_p{scattering_order}_CEPXS_CSDA.bxslib"),
        material_id=0,
        csda_format=True)
    num_groups = xs.num_groups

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
                "moment_multigrid_fine_delta": fine_delta,
                "apply_wgdsa": apply_wgdsa,
                "wgdsa_l_abs_tol": 1.0e-12,
                "wgdsa_solver_policy": "direct",
            }
        ],
        xs_map=[{"block_ids": [0], "xs": xs}],
        volumetric_sources=[VolumetricSource(block_ids=[0], group_strength=[1.0] * num_groups)],
        boundary_conditions=[
            {"name": "zmin", "type": boundary},
            {"name": "zmax", "type": boundary},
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
    return (solver.GetNumSweeps() - 1) // (1 + num_levels), problem


def max_relative_error_to_infinite_medium(problem):
    phi = problem.GetScalarFluxFieldFunction()
    max_err = 0.0
    for g, reference in INFINITE_MEDIUM_PHI.items():
        ffi = FieldFunctionInterpolationVolume()
        ffi.SetOperationType("avg")
        ffi.SetLogicalVolume(RPPLogicalVolume(infx=True, infy=True, infz=True))
        ffi.AddFieldFunction(phi[g])
        ffi.Execute()
        max_err = max(max_err, abs(ffi.GetValue() - reference) / reference)
    return max_err


if __name__ == "__main__":
    p15, _ = solve(15)
    p7, _ = solve(7)
    reflecting, reflecting_problem = solve(
        15, num_cells=4, width=1.0e-3, boundary="reflecting", apply_wgdsa=True)
    reflecting_err = max_relative_error_to_infinite_medium(reflecting_problem)
    _, fine_reflecting_problem = solve(
        15, num_cells=4, width=1.0e-3, boundary="reflecting", apply_wgdsa=True, fine_delta=True)
    fine_reflecting_err = max_relative_error_to_infinite_medium(fine_reflecting_problem)
    wgdsa, _ = solve(15, num_cells=50, apply_wgdsa=True)
    fine_wgdsa, _ = solve(15, num_cells=50, apply_wgdsa=True, fine_delta=True)
    if rank == 0:
        print(f"MMG_P15_ITERATIONS={p15}")
        print(f"MMG_P7_ITERATIONS={p7}")
        print(f"MMG_WGDSA_REFLECTING_ITERATIONS={reflecting}")
        print(f"MMG_WGDSA_REFLECTING_MAX_REL_ERR={reflecting_err:.6e}")
        print(f"MMG_FINE_DELTA_WGDSA_REFLECTING_MAX_REL_ERR={fine_reflecting_err:.6e}")
        print(f"MMG_WGDSA_ITERATIONS={wgdsa}")
        print(f"MMG_FINE_DELTA_WGDSA_ITERATIONS={fine_wgdsa}")
