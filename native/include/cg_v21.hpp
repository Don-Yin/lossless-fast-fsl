#pragma once
// Wave 4B 0-bit FNIRT 2-Barrier L2-Hot Persistent CG Solver (-ffp-contract=off):
// Collapses 7 OpenMP barriers/iter in cg19 down to 2 barriers/iter by running the O(n) vector
// updates (n ~ 31k = 250 KB, ~9 us on core 0 in L2!) alongside the exact NEWMAT::DotProduct
// and ws.r.NormFrobenius() calls inside ONE `#pragma omp single` region per iteration.
#include "armawrap/newmat.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cg21 {

struct CgWorkspace21 {
  int cap = 0;
  NEWMAT::ColumnVector r, z, p, q;
  std::vector<double> diag;

  void ensure(int n) {
    if (n != cap) {
      cap = n;
      r.ReSize(n);
      z.ReSize(n);
      p.ReSize(n);
      q.ReSize(n);
      diag.resize(static_cast<size_t>(n));
    }
  }
};

template<typename MatT>
inline int solve_cg_2barrier_0bit(const MatT& ds, NEWMAT::ColumnVector& x,
                                  const NEWMAT::ColumnVector& b,
                                  int& max_iter, double& tol) {
  const int n = b.Nrows();
  static CgWorkspace21 ws;
  ws.ensure(n);

  double* xp = x.Store();
  const double* bp = b.Store();
  double* rp = ws.r.Store();
  double* zp = ws.z.Store();
  double* pp = ws.p.Store();
  double* qp = ws.q.Store();
  double* dp = ws.diag.data();

  for (int i = 0; i < n; ++i) {
    const double d = ds.Peek(static_cast<unsigned>(i + 1), static_cast<unsigned>(i + 1));
    if (d == 0.0) throw std::runtime_error("cg21: singular diagonal");
    dp[i] = d;
  }

  double normb = b.NormFrobenius();
  for (int i = 0; i < n; ++i) {
    xp[i] = 0.0;
    rp[i] = bp[i] - 0.0;
  }
  if (normb == 0.0) normb = 1.0;

  double resid = ws.r.NormFrobenius() / normb;
  if (resid <= tol) {
    tol = resid;
    max_iter = 0;
    return 0;
  }

  // Precompute iter 1 (z = r/d, rho = dot(r, z), p = z) on core 0 before entering parallel team!
  for (int j = 0; j < n; ++j) zp[j] = rp[j] / dp[j];
  double rho = NEWMAT::DotProduct(ws.r, ws.z);
  double rho_1 = 0.0;
  std::memcpy(pp, zp, static_cast<size_t>(n) * sizeof(double));

  int converged_iter = 0;
  int done = 0;

  #pragma omp parallel
  {
    const int tid =
#ifdef _OPENMP
        omp_get_thread_num();
#else
        0;
#endif
    const int nthr =
#ifdef _OPENMP
        omp_get_num_threads();
#else
        1;
#endif
    for (int iter = 1; iter <= max_iter; ++iter) {
      // 1. All threads compute q = A * p
      ds.apply_slice(pp, qp, tid, nthr);
      #pragma omp barrier

      // 2. Single thread finishes tail, dot(p,q), updates x/r, checks resid, AND prepares next iter's z/rho/p!
      #pragma omp single
      {
        ds.apply_imap_tail(pp, qp);
        const double alpha = rho / NEWMAT::DotProduct(ws.p, ws.q);
        for (int j = 0; j < n; ++j) {
          xp[j] = xp[j] + alpha * pp[j];
          rp[j] = rp[j] - alpha * qp[j];
        }
        resid = ws.r.NormFrobenius() / normb;
        if (resid <= tol) {
          tol = resid;
          converged_iter = iter;
          done = 1;
        } else if (iter < max_iter) {
          rho_1 = rho;
          for (int j = 0; j < n; ++j) zp[j] = rp[j] / dp[j];
          rho = NEWMAT::DotProduct(ws.r, ws.z);
          const double beta = rho / rho_1;
          for (int j = 0; j < n; ++j) pp[j] = zp[j] + beta * pp[j];
        }
      }
      // Implicit barrier at end of omp single (Barrier 2 of 2!)
      if (done) break;
    }
  }

  if (done) {
    max_iter = converged_iter;
    return 0;
  }
  tol = resid;
  return 1;
}

}  // namespace cg21
