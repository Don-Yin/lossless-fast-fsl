#pragma once
// Wave 7 FNIRT CG: v23's exact iteration, v24 padded SpMV, and two
// steady-state windows to balance work against core zero's reductions.
#include "octant_soa_v24.hpp"
#include "cg_v23.hpp"
#include <cstdio>

namespace cg24 {

inline bool cg_v24_enabled() { return direct_hessian::cg_kernel_v24_enabled(); }

inline bool cg_t0_cal_v24_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("FNIRT_CG_T0_CAL_V24");
    return v && std::strcmp(v, "1") == 0;
  }();
  return on;
}

inline double cg_t0_weight_v24() {
  static const double weight = [] {
    const char* v = std::getenv("FNIRT_CG_T0_WEIGHT_V24");
    if (!v) return 0.60;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return end != v && *end == '\0' && std::isfinite(x) && x > 0.0 && x <= 2.0 ? x : 0.60;
  }();
  return weight;
}
inline bool cg_cal_trace_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_CAL_TRACE_V24"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}
inline bool cg_nta_dot_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_NTA_DOT_V24"); return !v || std::strcmp(v, "0") != 0; }();
  return on;
}
inline void cg_nta_prime_v24(const NEWMAT::ColumnVector& a) {
#if defined(__SSE__) || defined(__x86_64__) || defined(__AVX512F__)
  // Hint only the entry of the stream. Later loads belong to NEWMAT/BLAS;
  // their cache allocation and their precise evaluation order are unchanged.
  const double* p = a.Store();
  for (int i = 0, n = std::min(32, a.Nrows()); i < n; i += 8)
    _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_NTA);
#else
  (void)a;
#endif
}
inline double cg_dot_v24(const NEWMAT::ColumnVector& a, const NEWMAT::ColumnVector& b, bool nta) {
  if (nta) { cg_nta_prime_v24(a); cg_nta_prime_v24(b); }
  // Armadillo may choose BLAS or its even/odd fold, not a scalar left fold.
  return NEWMAT::DotProduct(a, b);
}
inline double cg_norm_v24(const NEWMAT::ColumnVector& a, bool nta) {
  if (nta) cg_nta_prime_v24(a);
  return a.NormFrobenius();
}

inline void solve_cg_v24_0bit(const direct_hessian::SymBlockOctantSoAV24BFMatrix& ds,
                            NEWMAT::ColumnVector& x, const NEWMAT::ColumnVector& b,
                            int& max_iter, double& tol) {
  // The tested fastest scheduler is v23's; the matrix still supplies v24 SpMV.
  if (!cg_t0_cal_v24_enabled() || !cg_v24_enabled() || !cg23::cg_v23_enabled()) {
    (void)cg23::solve_cg_v23_0bit(ds, x, b, max_iter, tol);
    return;
  }
  const int n = b.Nrows();
  const unsigned ncoef = ds.ncoef_val();
  if (static_cast<size_t>(3u) * ncoef > static_cast<size_t>(n)) {
    (void)cg23::solve_cg_v23_0bit(ds, x, b, max_iter, tol);
    return;
  }

  using cg23::CgWorkspace23;
  static_assert(CgWorkspace23::kPadPre >= 8 && CgWorkspace23::kPadPost >= 10,
                "Unmasked x loads need 8 head and 10 tail guard doubles");
  static CgWorkspace23 ws;
  ws.ensure(n, ncoef);

  double* xp = x.Store();
  const double* bp = b.Store();
  double* rp = ws.r.Store();
  double* zp = ws.z.Store();
  double* pp = ws.p.Store();
  double* qp = ws.q.Store();
  double* dp = ws.diag.data();

  double* p0_pad = ws.p_pad.data();
  double* p1_pad = p0_pad + ws.block_stride;
  double* p2_pad = p0_pad + 2u * ws.block_stride;
  double* const pad0 = p0_pad + CgWorkspace23::kPadPre;
  double* const pad1 = p1_pad + CgWorkspace23::kPadPre;
  double* const pad2 = p2_pad + CgWorkspace23::kPadPre;
  const int n3 = static_cast<int>(3u * ncoef);

  for (int i = 0; i < n; ++i) {
    const double d = ds.Peek(static_cast<unsigned>(i + 1), static_cast<unsigned>(i + 1));
    if (d == 0.0) throw std::runtime_error("cg24: singular diagonal");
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
    return;
  }

  for (int j = 0; j < n; ++j) zp[j] = rp[j] / dp[j];
  double rho = NEWMAT::DotProduct(ws.r, ws.z);
  double rho_1 = 0.0;
  double alpha = 0.0;
  double beta = 0.0;
  std::memcpy(pp, zp, static_cast<size_t>(n) * sizeof(double));
  if (ncoef > 0) {
    std::memcpy(pad0, pp, static_cast<size_t>(ncoef) * sizeof(double));
    std::memcpy(pad1, pp + ncoef, static_cast<size_t>(ncoef) * sizeof(double));
    std::memcpy(pad2, pp + 2u * ncoef, static_cast<size_t>(ncoef) * sizeof(double));
  }

  const bool par_vec = cg23::cg_par_vec_enabled();
  const bool dyn_steal = cg23::cg_dyn_steal_enabled();
  const int aff_cpus = cg23::affinity_cpu_count();
  const bool trace = cg_cal_trace_v24_enabled();
  const bool nta = cg_nta_dot_v24_enabled();
  const double thread0_weight = cg_t0_weight_v24();

  int max_thr = 1;
#ifdef _OPENMP
  max_thr = std::max(1, omp_get_max_threads());
#endif
  // Only rebalance between complete iterations; each pencil keeps its fold.
  const size_t n_act_yz = ds.num_active_pencils();
  const size_t n_z_yz = ds.num_zero_pencils();
  const auto& aw_ps = ds.active_work_ps();
  const auto& zw_ps = ds.zero_work_ps();
  std::vector<size_t> act_split(static_cast<size_t>(max_thr) + 1u, 0u);
  std::vector<size_t> zero_split(static_cast<size_t>(max_thr) + 1u, 0u);
  struct alignas(64) Timing {
    double window = 0.0;
    double total = 0.0;
    std::array<double, 24> trace_ns{};
  };
  std::vector<Timing> timings(static_cast<size_t>(max_thr));
  int actual_threads = 1;

  auto init_splits = [&](int nt) {
    const uint64_t tot_a = aw_ps.empty() ? 0ULL : aw_ps.back();
    const uint64_t tot_z = zw_ps.empty() ? 0ULL : zw_ps.back();
    act_split[0] = 0u;
    zero_split[0] = 0u;
    for (int t = 1; t < nt; ++t) {
      const double fraction = (thread0_weight + double(t - 1)) / (thread0_weight + double(nt - 1));
      const uint64_t wa = static_cast<uint64_t>(fraction * static_cast<double>(tot_a));
      const uint64_t wz = (tot_z * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nt);
      act_split[static_cast<size_t>(t)] = static_cast<size_t>(
          std::lower_bound(aw_ps.begin(), aw_ps.end(), wa) - aw_ps.begin());
      zero_split[static_cast<size_t>(t)] = static_cast<size_t>(
          std::lower_bound(zw_ps.begin(), zw_ps.end(), wz) - zw_ps.begin());
    }
    act_split[static_cast<size_t>(nt)] = n_act_yz;
    zero_split[static_cast<size_t>(nt)] = n_z_yz;
  };

  auto calibrate_splits = [&](int nt) {
    if (nt <= 1 || n_act_yz < static_cast<size_t>(nt) * 2u || aw_ps.empty()) return;
    double tot_time = 0.0;
    for (int t = 0; t < nt; ++t) {
      if (timings[static_cast<size_t>(t)].window <= 0.0) return;
      tot_time += timings[static_cast<size_t>(t)].window;
    }
    if (tot_time <= 0.0) return;
    const double target = tot_time / static_cast<double>(nt);
    // Build measured cumulative cost at current active split boundaries and rebalance monotonically!
    std::vector<double> cum_t(static_cast<size_t>(nt) + 1u, 0.0);
    for (int t = 0; t < nt; ++t) cum_t[static_cast<size_t>(t + 1)] = cum_t[static_cast<size_t>(t)] + timings[static_cast<size_t>(t)].window;
    std::vector<size_t> next_split(static_cast<size_t>(nt) + 1u, 0u);
    next_split[0] = 0u;
    next_split[static_cast<size_t>(nt)] = n_act_yz;
    for (int k = 1; k < nt; ++k) {
      const double goal = target * static_cast<double>(k);
      int seg = 0;
      while (seg + 1 < nt && cum_t[static_cast<size_t>(seg + 1)] < goal) ++seg;
      const double seg_dt = cum_t[static_cast<size_t>(seg + 1)] - cum_t[static_cast<size_t>(seg)];
      const double frac = (seg_dt > 0.0) ? std::clamp((goal - cum_t[static_cast<size_t>(seg)]) / seg_dt, 0.0, 1.0) : 0.0;
      const size_t sb = act_split[static_cast<size_t>(seg)];
      const size_t se = act_split[static_cast<size_t>(seg + 1)];
      const uint64_t wb = aw_ps[sb], we = aw_ps[se];
      const uint64_t w_goal = wb + static_cast<uint64_t>(frac * static_cast<double>(we - wb));
      size_t cand = static_cast<size_t>(std::lower_bound(aw_ps.begin() + sb, aw_ps.begin() + se, w_goal) - aw_ps.begin());
      if (cand < next_split[static_cast<size_t>(k - 1)]) cand = next_split[static_cast<size_t>(k - 1)];
      if (cand > n_act_yz) cand = n_act_yz;
      next_split[static_cast<size_t>(k)] = cand;
    }
    act_split.swap(next_split);
  };

  auto rebalance = [&](int nt) {
    calibrate_splits(nt);
    for (int t = 0; t < nt; ++t) timings[static_cast<size_t>(t)].window = 0.0;
  };

  cg23::SpinBarrier23 bar;
  alignas(64) std::atomic<uint32_t> dyn_act_cur{0u};
  alignas(64) std::atomic<uint32_t> dyn_zero_cur{0u};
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
    #pragma omp single
    {
      const bool pin_ok = (aff_cpus > 0) && (nthr <= aff_cpus);
      bar.init(nthr, pin_ok);
      actual_threads = nthr;
      init_splits(nthr);
      dyn_act_cur.store(0u, std::memory_order_relaxed);
      dyn_zero_cur.store(0u, std::memory_order_relaxed);
    }
    // Implicit OpenMP barrier at end of setup single -> all threads see bar + initial splits!

    int local_sense = 0;
    const int j_beg = (n * tid) / nthr;
    const int j_end = (n * (tid + 1)) / nthr;
    const unsigned nc_beg = (ncoef * static_cast<unsigned>(tid)) / static_cast<unsigned>(nthr);
    const unsigned nc_end = (ncoef * static_cast<unsigned>(tid + 1)) / static_cast<unsigned>(nthr);

    for (int iter = 1; iter <= max_iter; ++iter) {
      const bool sample_window = (iter >= 4 && iter <= 9) || (iter >= 16 && iter <= 23);
      const bool measure_cal = !dyn_steal && nthr > 1 && sample_window;
      const bool do_rebalance = !dyn_steal && nthr > 1 && (iter == 10 || iter == 24);
      std::chrono::steady_clock::time_point t_s0;
      if (measure_cal || trace) t_s0 = std::chrono::steady_clock::now();

      // 1. Concurrent SpMV: spline rows (padded) + intensity-mapper tail on tid == 0!
      if (tid == 0) {
        ds.apply_imap_tail(pp, qp);
      }
      if (dyn_steal && nthr > 1) {
        constexpr uint32_t kChunk = 8u;
        while (true) {
          const uint32_t ab = dyn_act_cur.fetch_add(kChunk, std::memory_order_relaxed);
          if (ab >= n_act_yz) break;
          const size_t ae = std::min<size_t>(ab + kChunk, n_act_yz);
          ds.apply_active_range_padded(p0_pad, p1_pad, p2_pad, pp + n3, qp, ab, ae);
        }
        while (true) {
          const uint32_t zb = dyn_zero_cur.fetch_add(kChunk, std::memory_order_relaxed);
          if (zb >= n_z_yz) break;
          const size_t ze = std::min<size_t>(zb + kChunk, n_z_yz);
          ds.apply_zero_range_padded(p0_pad, p1_pad, p2_pad, pp + n3, qp, zb, ze);
        }
      } else {
        ds.apply_active_range_padded(p0_pad, p1_pad, p2_pad, pp + n3, qp,
                                     act_split[static_cast<size_t>(tid)],
                                     act_split[static_cast<size_t>(tid + 1)]);
        ds.apply_zero_range_padded(p0_pad, p1_pad, p2_pad, pp + n3, qp,
                                   zero_split[static_cast<size_t>(tid)],
                                   zero_split[static_cast<size_t>(tid + 1)]);
      }

      if (measure_cal || trace) {
        const double dt = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t_s0).count();
        auto& timing = timings[static_cast<size_t>(tid)];
        if (measure_cal) timing.window += dt;
        if (trace) {
          timing.total += dt;
          if (iter == 1 || sample_window) timing.trace_ns[static_cast<size_t>(iter - 1)] = dt;
        }
      }

      if (!par_vec) {
        // Mode A (`FNIRT_CG_PAR_VEC=0`): 1 SINGLE master-stage spin-barrier per iteration!
        // Core 0 runs exact DotProduct + AVX-512 x/r/z + NormFrobenius + DotProduct + AVX-512 p + p_pad.
        bar.wait_and_master(tid, local_sense, [&]() {
          if (do_rebalance) rebalance(nthr);
          if (dyn_steal) {
            dyn_act_cur.store(0u, std::memory_order_relaxed);
            dyn_zero_cur.store(0u, std::memory_order_relaxed);
          }
          alpha = rho / cg_dot_v24(ws.p, ws.q, nta);
          cg23::vec_update_xrz_avx512(xp, rp, zp, pp, qp, dp, alpha, 0, n);
          resid = cg_norm_v24(ws.r, nta) / normb;
          if (resid <= tol) {
            tol = resid;
            converged_iter = iter;
            done = 1;
          } else if (iter < max_iter) {
            rho_1 = rho;
            rho = cg_dot_v24(ws.r, ws.z, nta);
            beta = rho / rho_1;
            cg23::vec_update_p_pad_avx512(pp, pp + ncoef, pp + 2u * ncoef,
                                    pad0, pad1, pad2,
                                    zp, zp + ncoef, zp + 2u * ncoef,
                                    beta, 0u, ncoef);
            for (int j = n3; j < n; ++j) {
              pp[j] = zp[j] + beta * pp[j];
            }
          }
        });
        if (done) break;
      } else {
        // Mode B (`FNIRT_CG_PAR_VEC=1`, default): 3 spin-barriers + 8-core AVX-512 x/r/z & p + p_pad!
        // Spin-Barrier 1: master computes exact DotProduct(p, q) -> alpha (and calibrates splits!).
        bar.wait_and_master(tid, local_sense, [&]() {
          if (do_rebalance) rebalance(nthr);
          alpha = rho / cg_dot_v24(ws.p, ws.q, nta);
        });

        // All cores: fused 1-pass AVX-512 x += alpha*p; r -= alpha*q; z = r / d
        cg23::vec_update_xrz_avx512(xp, rp, zp, pp, qp, dp, alpha, j_beg, j_end);

        // Spin-Barrier 2: master checks exact NormFrobenius residual & computes exact DotProduct(r, z) -> beta!
        bar.wait_and_master(tid, local_sense, [&]() {
          resid = cg_norm_v24(ws.r, nta) / normb;
          if (resid <= tol) {
            tol = resid;
            converged_iter = iter;
            done = 1;
          } else if (iter < max_iter) {
            rho_1 = rho;
            rho = cg_dot_v24(ws.r, ws.z, nta);
            beta = rho / rho_1;
          }
          if (dyn_steal) {
            dyn_act_cur.store(0u, std::memory_order_relaxed);
            dyn_zero_cur.store(0u, std::memory_order_relaxed);
          }
        });
        if (done) break;

        if (iter < max_iter) {
          // All cores: AVX-512 p = z + beta*p + sync zero-padded p0_pad/p1_pad/p2_pad!
          const double b_loc = beta;
          if (tid == 0) {
            for (int j = n3; j < n; ++j) {
              pp[j] = zp[j] + b_loc * pp[j];
            }
          }
          cg23::vec_update_p_pad_avx512(pp, pp + ncoef, pp + 2u * ncoef,
                                  pad0, pad1, pad2,
                                  zp, zp + ncoef, zp + 2u * ncoef,
                                  b_loc, nc_beg, nc_end);
          // Spin-Barrier 3: all cores finish updating p & p_pad before next iter's SpMV!
          bar.wait(local_sense);
        }
      }
    }
  }

  if (trace) {
    std::fprintf(stderr, "FNIRT CG v24: SpMV ms by thread (%d threads, ncoef=%u, t0_weight=%.3f)\n",
                 actual_threads, ncoef, thread0_weight);
    for (int iter = 1; iter <= 23; ++iter) {
      if (iter != 1 && !(iter >= 4 && iter <= 9) && !(iter >= 16 && iter <= 23)) continue;
      if (timings[0].trace_ns[static_cast<size_t>(iter - 1)] == 0.0) continue;
      std::fprintf(stderr, "  iter %2d:", iter);
      for (int t = 0; t < actual_threads; ++t)
        std::fprintf(stderr, " %.4f", timings[static_cast<size_t>(t)].trace_ns[static_cast<size_t>(iter - 1)] * 1e-6);
      std::fputc('\n', stderr);
    }
    std::fprintf(stderr, "  total  :");
    for (int t = 0; t < actual_threads; ++t)
      std::fprintf(stderr, " %.4f", timings[static_cast<size_t>(t)].total * 1e-6);
    std::fputc('\n', stderr);
  }
  if (done) {
    max_iter = converged_iter;
    return;
  }
  tol = resid;
}

}  // namespace cg24
