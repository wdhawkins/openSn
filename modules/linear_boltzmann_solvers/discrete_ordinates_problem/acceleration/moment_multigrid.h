// SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
// SPDX-License-Identifier: MIT

#pragma once

#include <span>
#include <vector>

namespace opensn
{

struct SweepWGSContext;

/**
 * Moment-space multigrid (Morel and Manteuffel's angular multigrid for forward-peaked scattering)
 * for a groupset of a CSDA problem.
 *
 * After a transport sweep at the problem's scattering order L, the error of the iterate satisfies
 * a transport equation whose source is the in-groupset scattering of the sweep's change. Each
 * coarse level of scattering order L_k = L/2, L/4, ..., 1 approximates that error with one sweep
 * with the same quadrature, keeping only the moments of degree ell <= L_k. Its operator applies
 * the within-group delta correction delta_g = max(sigma_{L_k+1,gg}, 0) to the total and
 * within-group scattering cross sections, so the coarse operator keeps the absorption and
 * transport cross sections of the fine one. The coarse sweep's correction is added only to the
 * moments of degree ell <= L_k, and its residual, the delta-corrected scattering of that
 * correction, is the source of the next level. With WGDSA, the scalar part of the residual of the
 * last level (L_k = 1) drives the diffusion correction.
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
