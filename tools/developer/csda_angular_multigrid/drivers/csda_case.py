#!/usr/bin/env python3
"""One CSDA steady-state solve of the angular-multigrid study, timed for time-to-solution.

Geometries: a 1D slab, a 2D square, or the 3D unit-cell cube (tetrahedral mesh file or
hexahedral orthogonal mesh), with a uniform isotropic source in the electron groups or (slab, hex) a
normally incident beam on zmin. The solve is timed between MPI barriers: setup is
SteadyStateSourceSolver.Initialize, solve is Execute. Rank 0 prints one line

  RESULT {json}

with the timings, sweep count, and the volume-averaged scalar flux of groups 0, mid, and last of
the first groupset (for comparison with the infinite-medium solution of reflecting problems).
With --profile, rank 0 also saves the layer-averaged scalar flux of every group: per cell in a
slab, in x layers in a square, and in x-by-z layers in the cube.
"""
import argparse
import json
import os
import time

from mpi4py import MPI

from pyopensn.aquad import (GLCProductQuadrature2DXY, GLCProductQuadrature3DXYZ,
                            GLProductQuadrature1DSlab)
from pyopensn.fieldfunc import FieldFunctionInterpolationVolume
from pyopensn.logvol import RPPLogicalVolume
from pyopensn.mesh import FromFileMeshGenerator, OrthogonalMeshGenerator
from pyopensn.solver import DiscreteOrdinatesProblem, SteadyStateSourceSolver
from pyopensn.source import VolumetricSource
from pyopensn.xs import MultiGroupXS

ap = argparse.ArgumentParser()
ap.add_argument("--geom", choices=["slab", "square", "tet", "hex"], required=True)
ap.add_argument("--lib", required=True, help="CEPXS-BFP CSDA library")
ap.add_argument("--particle-order", nargs="*", default=[])
ap.add_argument("--electron-groups", type=int, default=None,
                help="electron groups (first groupset); remaining groups get their own groupset")
ap.add_argument("--L", type=int, default=None, help="scattering order (default: the library's)")
ap.add_argument("--width", type=float, default=0.2)
ap.add_argument("--cells", type=int, default=200)
ap.add_argument("--mesh-file", default=None)
ap.add_argument("--bc", choices=["vacuum", "reflecting"], default="vacuum")
ap.add_argument("--source", choices=["uniform", "beam"], default="uniform")
ap.add_argument("--hetero", type=int, default=0, help="3D: x >= half width has 10x the XS")
ap.add_argument("--npolar", type=int, default=16)
ap.add_argument("--nazimuthal", type=int, default=32)
ap.add_argument("--method", default="classic_richardson")
ap.add_argument("--restart", type=int, default=30)
ap.add_argument("--wgdsa", type=int, default=0)
ap.add_argument("--mmg", type=int, default=0)
ap.add_argument("--fine-delta", type=int, default=0,
                help="moment_multigrid_fine_delta (omitted from the input when 0)")
ap.add_argument("--tol", type=float, default=1.0e-10)
ap.add_argument("--its", type=int, default=3000)
ap.add_argument("--single-aggregation", type=int, default=0)
ap.add_argument("--profile", default=None, help="save layer-averaged group fluxes (npy)")
ap.add_argument("--profile-layers", type=int, default=8, help="layers per axis of the tet cube")
a = ap.parse_args()
comm = MPI.COMM_WORLD

xs = MultiGroupXS()
xs.LoadFromCEPXS(a.lib, material_id=0, csda_format=True, particle_order=a.particle_order)
G = xs.num_groups
Ge = a.electron_groups or G
L = a.L if a.L is not None else xs.scattering_order

if a.geom == "slab":
    grid = OrthogonalMeshGenerator(
        node_sets=[[i * a.width / a.cells for i in range(a.cells + 1)]]).Execute()
    quad = GLProductQuadrature1DSlab(n_polar=a.npolar, scattering_order=L)
    names = ("zmin", "zmax")
elif a.geom == "square":
    nodes = [i * a.width / a.cells for i in range(a.cells + 1)]
    grid = OrthogonalMeshGenerator(node_sets=[nodes, nodes]).Execute()
    quad = GLCProductQuadrature2DXY(n_polar=a.npolar, n_azimuthal=a.nazimuthal,
                                    scattering_order=L)
    names = ("xmin", "xmax", "ymin", "ymax")
else:
    if a.geom == "hex":
        nodes = [i * a.width / a.cells for i in range(a.cells + 1)]
        grid = OrthogonalMeshGenerator(node_sets=[nodes, nodes, nodes]).Execute()
    else:
        grid = FromFileMeshGenerator(filename=a.mesh_file).Execute()
        grid.SetOrthogonalBoundaries()
    quad = GLCProductQuadrature3DXYZ(n_polar=a.npolar, n_azimuthal=a.nazimuthal,
                                     scattering_order=L)
    names = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
grid.SetUniformBlockID(0)

xs_map = [{"block_ids": [0], "xs": xs}]
if a.hetero:
    grid.SetBlockIDFromLogicalVolume(
        RPPLogicalVolume(xmin=0.5 * a.width, xmax=1.0e30, infy=True, infz=True), 1, True)
    dense = MultiGroupXS()
    dense.LoadFromCEPXS(a.lib, material_id=0, csda_format=True, particle_order=a.particle_order)
    dense.Scale(10.0)
    xs_map.append({"block_ids": [1], "xs": dense})

common = {"angular_quadrature": quad, "inner_linear_method": a.method, "l_abs_tol": a.tol,
          "l_max_its": a.its, "gmres_restart_interval": a.restart}
if a.single_aggregation:
    common["angle_aggregation_type"] = "single"
groupsets = [dict(common, groups_from_to=(0, Ge - 1), apply_wgdsa=bool(a.wgdsa),
                  wgdsa_l_abs_tol=1.0e-12, wgdsa_solver_policy="direct",
                  apply_moment_multigrid=bool(a.mmg))]
if a.fine_delta:
    groupsets[0]["moment_multigrid_fine_delta"] = True
if Ge < G:
    groupsets.append(dict(common, groups_from_to=(Ge, G - 1)))

bcs = [{"name": n, "type": a.bc} for n in names]
sources = [VolumetricSource(block_ids=[0, 1] if a.hetero else [0],
                            group_strength=[1.0] * Ge + [0.0] * (G - Ge))]
if a.source == "beam":
    # Unit incident current in the top group on zmin, through the most-forward ordinates (the
    # one slab ordinate, or every azimuth of the most-forward polar level in 2D/3D).
    assert a.geom in ("slab", "hex")
    from pyopensn.math import AngularFluxFunction
    incoming = [(n, float(o.z), float(quad.weights[n])) for n, o in enumerate(quad.omegas)
                if float(o.z) > 0.0 and float(quad.weights[n]) > 0.0]
    mu_f = max(t[1] for t in incoming)
    forward = {n for n, mu, _ in incoming if mu > mu_f - 1.0e-12}
    strength = 1.0 / (mu_f * sum(w for n, _, w in incoming if n in forward))

    def beam(group, direction):
        return strength if group == 0 and direction in forward else 0.0

    bcs[names.index("zmin")] = {"name": "zmin", "type": "arbitrary",
                                "function": AngularFluxFunction(beam)}
    sources = []

problem = DiscreteOrdinatesProblem(
    mesh=grid, num_groups=G, groupsets=groupsets, xs_map=xs_map,
    volumetric_sources=sources, boundary_conditions=bcs,
    options={"csda_enabled": True, "verbose_inner_iterations": True, "max_ags_iterations": 1},
    sweep_type="AAH")
solver = SteadyStateSourceSolver(problem=problem)

comm.Barrier()
t0 = time.perf_counter()
solver.Initialize()
comm.Barrier()
t1 = time.perf_counter()
solver.Execute()
comm.Barrier()
t2 = time.perf_counter()

phi = problem.GetScalarFluxFieldFunction()
groups = sorted({0, Ge // 2, Ge - 1})
avg = {}
for g in groups:
    ffi = FieldFunctionInterpolationVolume()
    ffi.SetOperationType("avg")
    ffi.SetLogicalVolume(RPPLogicalVolume(infx=True, infy=True, infz=True))
    ffi.AddFieldFunction(phi[g])
    ffi.Execute()
    avg[g] = ffi.GetValue()

if comm.rank == 0:
    print("RESULT " + json.dumps({
        "setup_s": t1 - t0, "solve_s": t2 - t1, "sweeps": solver.GetNumSweeps(),
        "ranks": comm.size, "threads": int(os.environ.get("OPENSN_NUM_THREADS", "0")),
        "groups": G, "L": L, "phi_avg": {str(g): v for g, v in avg.items()}}))

if a.profile:
    import numpy as np

    def edges(n):
        return [i * a.width / n for i in range(n + 1)]

    def layer_avg(g, **box):
        ffi = FieldFunctionInterpolationVolume()
        ffi.SetOperationType("avg")
        ffi.SetLogicalVolume(RPPLogicalVolume(**box))
        ffi.AddFieldFunction(phi[g])
        ffi.Execute()
        return ffi.GetValue()

    G1 = len(phi)
    if a.geom == "slab":
        z = edges(a.cells)
        prof = np.array([[layer_avg(g, infx=True, infy=True, zmin=z[k], zmax=z[k + 1])
                          for g in range(G1)] for k in range(a.cells)])
    elif a.geom == "square":
        x = edges(a.cells)
        prof = np.array([[layer_avg(g, xmin=x[i], xmax=x[i + 1], infy=True, infz=True)
                          for g in range(G1)] for i in range(a.cells)])
    else:
        n = a.cells if a.geom == "hex" else a.profile_layers
        x = edges(n)
        prof = np.array([[[layer_avg(g, xmin=x[i], xmax=x[i + 1], infy=True,
                                     zmin=x[k], zmax=x[k + 1]) for g in range(G1)]
                          for k in range(n)] for i in range(n)])
    if comm.rank == 0:
        np.save(a.profile, prof)
