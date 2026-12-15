// SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
// SPDX-License-Identifier: MIT

#pragma once

#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/sweep_chunks/sweep_chunk.h"
#include <span>
#include <vector>

namespace opensn
{

struct SweepWGSContext;
class DiscreteOrdinatesProblem;

/**
 * Moment-space multigrid (Morel and Manteuffel's angular multigrid for forward-peaked scattering)
 * for a groupset of a CSDA problem.
 *
 * After a transport sweep at the problem's scattering order L, the error of the iterate satisfies
 * a transport equation whose source is the in-groupset scattering of the sweep's change. Each
 * coarse level of scattering order L_k = L/2, L/4, ..., 1 approximates that error with one sweep
 * with the same quadrature, keeping only the moments of degree ell <= L_k. Its operator applies
 * a within-group delta correction delta_g to the total and within-group scattering cross
 * sections, so the coarse operator keeps the absorption and transport cross sections of the fine
 * one. The delta is Morel and Manteuffel's optimal correction (Nucl. Sci. Eng. 107, 330 (1991),
 * Eq. A4) for the moments that no coarser level corrects, L_{k+1} < ell <= L_k:
 * delta_g = max((sigma_{L_{k+1}+1,gg} + sigma_{L_k,gg}) / 2, 0), which minimizes the largest
 * factor |sigma_{ell,gg} - delta_g| / (sigma_{0,gg} - delta_g) of those moments. The last level
 * (L_k = 1, followed by the scalar-flux diffusion correction, L_{k+1} = 0) gets
 * delta_g = sigma_{1,gg}, which makes it isotropic with the transport cross section. The coarse
 * sweep's correction is added only to the moments of degree ell <= L_k, and its residual, the
 * delta-corrected scattering of that correction, is the source of the next level. With WGDSA,
 * the residual of the last level, which has no first-moment part, drives the diffusion
 * correction.
 *
 * With the groupset option moment_multigrid_fine_delta, the fine sweep also removes the optimal
 * delta of order L (next level L/2) from its group-average equation and from the groupset's
 * within-group scattering source (DiscreteOrdinatesProblem::GetMomentMultigridFineDelta), and the
 * first level's residual is the scattering with that delta. The coarse levels replace it with
 * their own delta, relative to the cross sections.
 *
 * The lagged angular fluxes of the iteration (opposing reflecting boundaries and broken cycles)
 * enter each coarse sweep as its incoming flux: the change of the lagged fluxes over the fine
 * sweep for the first level, the lagged fluxes written by the previous coarse sweep below it.
 * The lagged fluxes themselves are corrected afterwards: those of reflecting boundaries with the
 * angular expansion of the total moment correction, those of broken cycles with its scalar-flux
 * part, as for DSA.
 */
class MomentMultigrid
{
public:
  /// Coarse scattering orders below a fine order L: L/2, L/4, ..., 1. Empty for L <= 1.
  static std::vector<unsigned int> GetLevels(unsigned int scattering_order);

  /**
   * Within-group delta correction of a sweep that keeps the moments of degree ell <= level when
   * the next coarser level keeps ell <= next_level (0 after the last level): Morel and
   * Manteuffel's optimum max((sigma_{next_level+1,gg} + sigma_{level,gg}) / 2, 0), by block id
   * and groupset group. Moments beyond the cross sections count as zero.
   */
  static SweepChunk::TotalXSShift MakeDeltaCorrection(const DiscreteOrdinatesProblem& do_problem,
                                                      const LBSGroupset& groupset,
                                                      unsigned int level,
                                                      unsigned int next_level);

  /**
   * Adds the multigrid correction, and the WGDSA correction of the last level when the groupset
   * applies WGDSA, to the groupset flux moments of `phi_new`.
   *
   * \param gs_context Sweep context of the groupset; its sweep chunk performs the coarse sweeps.
   * \param phi_change Change of the groupset flux moments over the fine sweep, the groupset's block
   *        of the flux-moment layout.
   * \param delayed_psi_change Change of the lagged angular fluxes over the fine sweep, laid out
   *        like AngleAggregation::GetNewDelayedAngularDOFsAsSTLVector().
   * \param phi_new Groupset flux moments to correct, laid out like `phi_change`. It may be the
   *        groupset's block of the problem's new flux moments, and it may be the same memory as
   *        `phi_change`.
   *
   * The coarse sweeps leave the problem's flux and slope moments, source moments, and lagged
   * angular fluxes as they were before the call. They overwrite the stored angular flux and the
   * outflow tallies, which the final sweep of the solve rebuilds. Collective.
   */
  static void Apply(SweepWGSContext& gs_context,
                    std::span<const double> phi_change,
                    const std::vector<double>& delayed_psi_change,
                    std::span<double> phi_new);
};

} // namespace opensn
