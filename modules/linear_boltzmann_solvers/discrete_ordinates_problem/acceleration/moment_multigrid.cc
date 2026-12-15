// SPDX-FileCopyrightText: 2026 The OpenSn Authors <https://open-sn.github.io/opensn/>
// SPDX-License-Identifier: MIT

#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/acceleration/moment_multigrid.h"
#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/acceleration/wgdsa.h"
#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/discrete_ordinates_problem.h"
#include "modules/linear_boltzmann_solvers/discrete_ordinates_problem/iterative_methods/sweep_wgs_context.h"
#include "framework/materials/multi_group_xs/multi_group_xs.h"
#include "framework/mesh/mesh/mesh.h"
#include "caliper/cali.h"
#include <algorithm>
#include <utility>

namespace opensn
{

namespace
{

/// Within-group scattering moment sigma_{ell,gg} of groupset group g, zero beyond the library.
double
WithinGroupMoment(const MultiGroupXS& xs, const unsigned int ell, const unsigned int row)
{
  const auto& transfer_matrices = xs.GetTransferMatrices();
  if (ell >= transfer_matrices.size())
    return 0.0;
  const auto& S = transfer_matrices[ell];
  const auto& cols = S.rowI_indices[row];
  for (size_t t = 0; t < cols.size(); ++t)
    if (cols[t] == row)
      return S.rowI_values[row][t];
  return 0.0;
}

/**
 * Calls `f(dof, moment_degree, groupset_group, block_id)` for every local groupset flux moment,
 * with `dof` the index within the groupset's block of the flux-moment layout.
 */
template <typename F>
void
ForEachGroupsetMoment(const DiscreteOrdinatesProblem& do_problem,
                      const LBSGroupset& groupset,
                      const F& f)
{
  const auto& m_to_ell_em = groupset.quadrature->GetMomentToHarmonicsIndexMap();
  const auto num_moments = do_problem.GetNumMoments();
  const auto& transport_views = do_problem.GetCellTransportViews();
  for (const auto& cell : do_problem.GetGrid()->GetLocalCells())
  {
    const auto& transport_view = transport_views[cell->local_id];
    for (int i = 0; i < transport_view.GetNumNodes(); ++i)
      for (unsigned int m = 0; m < num_moments; ++m)
      {
        const auto dof = transport_view.MapBlockDOF(i, m, groupset.first_group);
        for (unsigned int g = 0; g < groupset.GetNumGroups(); ++g)
          f(dof + g, m_to_ell_em[m].ell, g, cell->block_id);
      }
  }
}

} // namespace

SweepChunk::TotalXSShift
MomentMultigrid::MakeDeltaCorrection(const DiscreteOrdinatesProblem& do_problem,
                                     const LBSGroupset& groupset,
                                     const unsigned int level,
                                     const unsigned int next_level)
{
  SweepChunk::TotalXSShift delta;
  for (const auto& [block_id, xs] : do_problem.GetBlockID2XSMap())
  {
    auto& delta_g = delta[block_id];
    delta_g.assign(groupset.GetNumGroups(), 0.0);
    for (unsigned int g = 0; g < groupset.GetNumGroups(); ++g)
    {
      const auto row = groupset.first_group + g;
      delta_g[g] = std::max(
        0.5 * (WithinGroupMoment(*xs, next_level + 1, row) + WithinGroupMoment(*xs, level, row)),
        0.0);
    }
  }
  return delta;
}

std::vector<unsigned int>
MomentMultigrid::GetLevels(const unsigned int scattering_order)
{
  std::vector<unsigned int> levels;
  for (auto level = scattering_order / 2; level >= 1; level /= 2)
    levels.push_back(level);
  return levels;
}

void
MomentMultigrid::Apply(SweepWGSContext& gs_context,
                       std::span<const double> phi_change,
                       const std::vector<double>& delayed_psi_change,
                       std::span<double> phi_new)
{
  CALI_CXX_MARK_SCOPE("Acceleration/MomentMultigrid");

  auto& do_problem = gs_context.do_problem;
  auto& groupset = gs_context.groupset;
  auto& angle_agg = *groupset.angle_agg;
  const auto block = do_problem.GetFluxBlock(groupset);
  auto& phi_old_vector = do_problem.GetPhiOldLocal();
  auto& phi_new_vector = do_problem.GetPhiNewLocal();
  auto& q_vector = do_problem.GetQMomentsLocal();
  const auto block_size = phi_new_vector.GetBlockSize(block);
  const auto lhs_scope = gs_context.GetLHSSourceScope();

  // Sources go to scratch, so the problem's source moments are left unchanged.
  const auto q_override = gs_context.RedirectSourceMoments(true);
  const auto q = q_vector.Block(block);
  // Fine-sweep delta correction, which the groupset's source function removes from the
  // within-group scattering.
  const auto* fine_delta = do_problem.GetMomentMultigridFineDelta(groupset);

  // Sets `out` to the in-groupset scattering source of the groupset flux moments `phi`.
  const auto scattering_source = [&](std::span<const double> phi, std::vector<double>& out)
  {
    std::fill(q.begin(), q.end(), 0.0);
    {
      const GroupsetBlockedVector::ScopedBlockOverride phi_override(phi_old_vector, block, phi);
      gs_context.set_source_function(
        groupset, q_vector.Blocks(), std::as_const(phi_old_vector).ConstBlocks(), lhs_scope);
    }
    out.assign(q.begin(), q.end());
  };

  // Residual source of the first coarse level: the in-groupset scattering of the fine change, with
  // the fine-sweep delta correction of the groupset's source function. It is formed before the
  // coarse sweeps. `phi_change` and `phi_new` may be the same memory.
  std::vector<double> residual;
  scattering_source(phi_change, residual);

  // The coarse sweeps write their flux moments to `sweep_phi`, and write the energy-slope moments
  // and read and write the lagged angular fluxes of the problem, which are restored afterwards.
  ScopedRestore restore(
    [&,
     saved_phi_e = do_problem.GetPhiENewLocal(),
     saved_old_delayed = angle_agg.GetOldDelayedAngularDOFsAsSTLVector(),
     saved_new_delayed = angle_agg.GetNewDelayedAngularDOFsAsSTLVector()]
    {
      gs_context.sweep_chunk->SetTotalXSShift(nullptr);
      do_problem.GetPhiENewLocal() = saved_phi_e;
      angle_agg.SetOldDelayedAngularDOFsFromSTLVector(saved_old_delayed);
      angle_agg.SetNewDelayedAngularDOFsFromSTLVector(saved_new_delayed);
    });

  std::vector<double> sweep_phi(block_size, 0.0);
  std::vector<double> correction(block_size, 0.0);
  std::vector<double> error(block_size, 0.0);
  std::vector<double> lagged_psi = delayed_psi_change;
  const auto levels = GetLevels(groupset.quadrature->GetScatteringOrder());
  for (size_t k = 0; k < levels.size(); ++k)
  {
    // The moments above the next level are corrected by this level only. The last level is
    // followed by the scalar-flux WGDSA correction, so its delta, sigma_{1,gg}, makes it isotropic.
    const auto level = levels[k];
    const auto next_level = k + 1 < levels.size() ? levels[k + 1] : 0U;
    const auto delta = MakeDeltaCorrection(do_problem, groupset, level, next_level);

    // One sweep of the delta-corrected error equation, with the residual source restricted to
    // the moments of degree ell <= level and the lagged residual as the incoming flux.
    ForEachGroupsetMoment(do_problem,
                          groupset,
                          [&](size_t dof, unsigned int ell, unsigned int, unsigned int)
                          { q[dof] = ell <= level ? residual[dof] : 0.0; });
    angle_agg.SetOldDelayedAngularDOFsFromSTLVector(lagged_psi);
    {
      const GroupsetBlockedVector::ScopedBlockOverride phi_override(
        phi_new_vector, block, std::span<double>(sweep_phi));
      gs_context.sweep_chunk->SetTotalXSShift(&delta);
      gs_context.ApplyInverseTransportOperator(SourceFlags());
      gs_context.sweep_chunk->SetTotalXSShift(nullptr);
    }
    lagged_psi = angle_agg.GetNewDelayedAngularDOFsAsSTLVector();

    // The level corrects the moments of degree ell <= level only.
    ForEachGroupsetMoment(do_problem,
                          groupset,
                          [&](size_t dof, unsigned int ell, unsigned int, unsigned int)
                          {
                            error[dof] = ell <= level ? sweep_phi[dof] : 0.0;
                            correction[dof] += error[dof];
                          });

    // Residual of the level: the delta-corrected in-groupset scattering of its correction. The
    // groupset's source function already removes the fine-sweep delta, if any. The level's delta
    // replaces it.
    scattering_source(error, residual);
    ForEachGroupsetMoment(do_problem,
                          groupset,
                          [&](size_t dof, unsigned int, unsigned int g, unsigned int block_id)
                          {
                            const double fine = fine_delta ? fine_delta->at(block_id)[g] : 0.0;
                            residual[dof] += (fine - delta.at(block_id)[g]) * error[dof];
                          });
  }
  restore.Restore();

  if (groupset.apply_wgdsa)
    WGDSA::ApplyFromResidual(do_problem, groupset, residual, correction);

  for (size_t i = 0; i < block_size; ++i)
    phi_new[i] += correction[i];
}

} // namespace opensn
