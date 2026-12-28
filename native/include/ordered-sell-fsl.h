// Bit-exact CG solver dispatch preserving FSL MISCMATHS::CG numerical trajectories.
#ifndef ORDERED_SPARSE_FSL_H
#define ORDERED_SPARSE_FSL_H

#include <chrono>

#include "fnirt_prof.h"
#include "direct_sell_hessian.h"
#include "cg_v21.hpp"
#include "cg_v23.hpp"
#include "cg_v24.hpp"

inline NEWMAT::ReturnMatrix ordered_bf_solve(
    const MISCMATHS::BFMatrix& h,
    const NEWMAT::ColumnVector& b,
    double tol,
    int iterations) {
  if (const auto* ds = dynamic_cast<const direct_hessian::SymBlockOctantSoAV24BFMatrix*>(&h)) {
    const auto t0 = std::chrono::steady_clock::now();
    NEWMAT::ColumnVector x(b.Nrows());
    x = 0.0;
    int used = iterations;
    double achieved = tol;
    cg24::solve_cg_v24_0bit(*ds, x, b, used, achieved);
    const auto t1 = std::chrono::steady_clock::now();
    fnirt_prof::store()["cg_solve"].s += std::chrono::duration<double>(t1 - t0).count();
    fnirt_prof::store()["cg_solve"].calls += 1;
    fnirt_prof::store()["cg_iters"].s += double(used);
    fnirt_prof::store()["cg_iters"].calls += 1;
    x.Release();
    return x;
  }
  if (const auto* ds = dynamic_cast<const direct_hessian::SymBlockOctantSoAV23BFMatrix*>(&h)) {
    const auto t0 = std::chrono::steady_clock::now();
    NEWMAT::ColumnVector x(b.Nrows());
    x = 0.0;
    int used = iterations;
    double achieved = tol;
    cg23::solve_cg_v23_0bit(*ds, x, b, used, achieved);
    const auto t1 = std::chrono::steady_clock::now();
    fnirt_prof::store()["cg_solve"].s += std::chrono::duration<double>(t1 - t0).count();
    fnirt_prof::store()["cg_solve"].calls += 1;
    fnirt_prof::store()["cg_iters"].s += double(used);
    fnirt_prof::store()["cg_iters"].calls += 1;
    x.Release();
    return x;
  }
  return h.SolveForx(b, MISCMATHS::SYM_POSDEF, tol, iterations);
}

#endif  // ORDERED_SPARSE_FSL_H
