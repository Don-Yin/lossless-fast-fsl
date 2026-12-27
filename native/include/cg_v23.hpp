#pragma once
// Wave 6 0-bit FNIRT Atomic Spin-Barrier Persistent CG Solver
// (-fno-fast-math -ffp-contract=off, ZERO FMAs):
//
// 1. Replaces `GOMP_barrier` inside pinned CG (`nthr <= affinity_cpus`) with a ~300 ns
//    sense-reversing atomic `_mm_pause()` master-stage spin-barrier (eliminates GOMP_SPINCOUNT
//    Linux `futex_wait` sleep/wake storms across 1,636 CG iterations!).
// 2. Runs `apply_imap_tail` concurrently with `apply_slice_padded`!
// 3. Iter-1 + Iter-3 wall-time calibration of contiguous `(z1, y1)` pencil splits (preserves
//    100% private L2 cache affinity across 1,636 iters while crushing Barrier-1 imbalance!),
//    plus optional `FNIRT_CG_DYN=1` 8-pencil dynamic atomic work-stealing for A/B testing!
// 4. Supports BOTH:
//      - `FNIRT_CG_PAR_VEC=1` (default): 3 spin-barriers + 8-core AVX-512 `x/r/z` & `p + p_pad`
//        calling exact `NEWMAT::DotProduct` / `NormFrobenius` on Core 0!
//      - `FNIRT_CG_PAR_VEC=0`: 1 master-stage spin-barrier + Core-0 AVX-512 `_mm512_div_pd`
//        `x/r/z/p + p_pad` (keeps entire 250 KB vector working set in Core-0 L2!).
//
//
// Env toggles:
//   FNIRT_CG_V23=1      (default ON; 0 falls back to cg21::solve_cg_2barrier_0bit)
//   FNIRT_CG_PAR_VEC=1  (default ON; 0 uses Core-0 AVX-512 1-master-barrier path)
//   FNIRT_CG_DYN=0      (opt-in '1': 8-pencil dynamic atomic stealing instead of calibrated static)
#include "armawrap/newmat.h"
#include "cg_v21.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__AVX512F__) || defined(__SSE__) || defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cg23 {

inline bool cg_v23_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_CG_V23");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

inline bool cg_par_vec_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_CG_PAR_VEC");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

inline bool cg_dyn_steal_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_CG_DYN");
    return (e && std::strcmp(e, "1") == 0);
  }();
  return on;
}

inline int affinity_cpu_count() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    const int c = CPU_COUNT(&set);
    if (c > 0) return c;
  }
#endif
  return 0;
}

inline void cpu_pause_hint() {
#if defined(__SSE2__) || defined(__x86_64__)
  _mm_pause();
#endif
}

inline void cpu_yield_fallback() {
#if defined(__linux__)
  sched_yield();
#endif
}

// Sense-reversing atomic spin-barrier with master-stage execution (separate 64B cache lines!).
struct alignas(64) SpinBarrier23 {
  alignas(64) std::atomic<int> arrived{0};
  alignas(64) std::atomic<int> sense{0};
  int nthr = 1;
  bool use_spin = false;

  void init(int nt, bool spin) {
    nthr = nt;
    use_spin = spin && (nt > 1);
    arrived.store(0, std::memory_order_relaxed);
    sense.store(0, std::memory_order_relaxed);
  }

  // Plain N-to-N spin-barrier.
  inline void wait(int& local_sense) {
    if (!use_spin) {
      #pragma omp barrier
      return;
    }
    local_sense ^= 1;
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthr - 1) {
      arrived.store(0, std::memory_order_relaxed);
      sense.store(local_sense, std::memory_order_release);
    } else {
      int spins = 0;
      while (sense.load(std::memory_order_acquire) != local_sense) {
        cpu_pause_hint();
        if (__builtin_expect(++spins == 10000000, 0)) {
          spins = 0;
          cpu_yield_fallback();
        }
      }
    }
  }

  // Fused Master-Stage spin-barrier: all workers arrive, ONLY tid==0 runs `fn()`, then releases all!
  // Collapses (barrier + single + barrier) into ONE atomic handoff (~300 ns!).
  template <typename Fn>
  inline void wait_and_master(int tid, int& local_sense, Fn&& fn) {
    if (!use_spin) {
      #pragma omp barrier
      #pragma omp single
      { fn(); }
      return;
    }
    local_sense ^= 1;
    if (tid == 0) {
      int spins = 0;
      while (arrived.load(std::memory_order_acquire) < nthr - 1) {
        cpu_pause_hint();
        if (__builtin_expect(++spins == 10000000, 0)) {
          spins = 0;
          cpu_yield_fallback();
        }
      }
      arrived.store(0, std::memory_order_relaxed);
      fn();
      sense.store(local_sense, std::memory_order_release);
    } else {
      arrived.fetch_add(1, std::memory_order_acq_rel);
      int spins = 0;
      while (sense.load(std::memory_order_acquire) != local_sense) {
        cpu_pause_hint();
        if (__builtin_expect(++spins == 10000000, 0)) {
          spins = 0;
          cpu_yield_fallback();
        }
      }
    }
  }
};

struct CgWorkspace23 {
  static constexpr unsigned kPadPre = 8u;
  static constexpr unsigned kPadPost = 24u;
  int cap = 0;
  unsigned ncoef_cap = 0;
  size_t block_stride = 0;
  NEWMAT::ColumnVector r, z, p, q;
  std::vector<double> diag;
  std::vector<double> p_pad;

  void ensure(int n, unsigned ncoef) {
    if (n != cap) {
      cap = n;
      r.ReSize(n);
      z.ReSize(n);
      p.ReSize(n);
      q.ReSize(n);
      diag.resize(static_cast<size_t>(n));
    }
    const size_t bs = static_cast<size_t>(ncoef) + kPadPre + kPadPost;
    if (ncoef != ncoef_cap || p_pad.size() < 3u * bs) {
      ncoef_cap = ncoef;
      block_stride = bs;
      p_pad.assign(3u * bs, 0.0);
    } else {
      for (int a = 0; a < 3; ++a) {
        double* blk = p_pad.data() + static_cast<size_t>(a) * block_stride;
        std::memset(blk, 0, kPadPre * sizeof(double));
        std::memset(blk + kPadPre + ncoef, 0, kPadPost * sizeof(double));
      }
    }
  }
};

// Exact non-contracted AVX-512 fused `x += alpha*p; r -= alpha*q; z = r / d` over [j0, j1).
// ZERO FMAs (-ffp-contract=off), 0-bit identical to scalar double!
inline void vec_update_xrz_avx512(double* xp, double* rp, double* zp,
                                  const double* pp, const double* qp, const double* dp,
                                  double alpha, int j0, int j1) {
  int j = j0;
#if defined(__AVX512F__)
  const __m512d va = _mm512_set1_pd(alpha);
  for (; j + 8 <= j1; j += 8) {
    const __m512d vp = _mm512_loadu_pd(pp + j);
    const __m512d vq = _mm512_loadu_pd(qp + j);
    const __m512d vx = _mm512_add_pd(_mm512_loadu_pd(xp + j), _mm512_mul_pd(va, vp));
    const __m512d vr = _mm512_sub_pd(_mm512_loadu_pd(rp + j), _mm512_mul_pd(va, vq));
    const __m512d vz = _mm512_div_pd(vr, _mm512_loadu_pd(dp + j));
    _mm512_storeu_pd(xp + j, vx);
    _mm512_storeu_pd(rp + j, vr);
    _mm512_storeu_pd(zp + j, vz);
  }
#endif
  for (; j < j1; ++j) {
    const double x_new = xp[j] + alpha * pp[j];
    const double r_new = rp[j] - alpha * qp[j];
    xp[j] = x_new;
    rp[j] = r_new;
    zp[j] = r_new / dp[j];
  }
}

// Exact non-contracted AVX-512 `p = z + beta*p` + zero-padded `p_pad` mirror over [j0, j1) of each axis.
inline void vec_update_p_pad_avx512(double* pp0, double* pp1, double* pp2,
                                    double* pad0, double* pad1, double* pad2,
                                    const double* zp0, const double* zp1, const double* zp2,
                                    double beta, unsigned j0, unsigned j1) {
  unsigned j = j0;
#if defined(__AVX512F__)
  const __m512d vb = _mm512_set1_pd(beta);
  for (; j + 8u <= j1; j += 8u) {
    const __m512d v0 = _mm512_add_pd(_mm512_loadu_pd(zp0 + j), _mm512_mul_pd(vb, _mm512_loadu_pd(pp0 + j)));
    const __m512d v1 = _mm512_add_pd(_mm512_loadu_pd(zp1 + j), _mm512_mul_pd(vb, _mm512_loadu_pd(pp1 + j)));
    const __m512d v2 = _mm512_add_pd(_mm512_loadu_pd(zp2 + j), _mm512_mul_pd(vb, _mm512_loadu_pd(pp2 + j)));
    _mm512_storeu_pd(pp0 + j, v0); _mm512_storeu_pd(pad0 + j, v0);
    _mm512_storeu_pd(pp1 + j, v1); _mm512_storeu_pd(pad1 + j, v1);
    _mm512_storeu_pd(pp2 + j, v2); _mm512_storeu_pd(pad2 + j, v2);
  }
#endif
  for (; j < j1; ++j) {
    const double v0 = zp0[j] + beta * pp0[j];
    const double v1 = zp1[j] + beta * pp1[j];
    const double v2 = zp2[j] + beta * pp2[j];
    pp0[j] = v0; pad0[j] = v0;
    pp1[j] = v1; pad1[j] = v1;
    pp2[j] = v2; pad2[j] = v2;
  }
}

template <typename MatT>
inline int solve_cg_v23_0bit(const MatT& ds, NEWMAT::ColumnVector& x,
                             const NEWMAT::ColumnVector& b,
                             int& max_iter, double& tol) {
  if (!cg_v23_enabled()) {
    return cg21::solve_cg_2barrier_0bit(ds, x, b, max_iter, tol);
  }
  const int n = b.Nrows();
  const unsigned ncoef = ds.ncoef_val();
  if (static_cast<size_t>(3u) * ncoef > static_cast<size_t>(n)) {
    return cg21::solve_cg_2barrier_0bit(ds, x, b, max_iter, tol);
  }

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
    if (d == 0.0) throw std::runtime_error("cg23: singular diagonal");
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

  const bool par_vec = cg_par_vec_enabled();
  const bool dyn_steal = cg_dyn_steal_enabled();
  const int aff_cpus = affinity_cpu_count();

  int max_thr = 1;
#ifdef _OPENMP
  max_thr = std::max(1, omp_get_max_threads());
#endif
  // Per-thread contiguous pencil split boundaries (calibrated after iter 1 & iter 3!).
  const size_t n_act_yz = ds.num_active_pencils();
  const size_t n_z_yz = ds.num_zero_pencils();
  const auto& aw_ps = ds.active_work_ps();
  const auto& zw_ps = ds.zero_work_ps();
  std::vector<size_t> act_split(static_cast<size_t>(max_thr) + 1u, 0u);
  std::vector<size_t> zero_split(static_cast<size_t>(max_thr) + 1u, 0u);
  std::vector<double> thr_spmv_ns(static_cast<size_t>(max_thr), 0.0);

  auto init_splits = [&](int nt) {
    const uint64_t tot_a = aw_ps.empty() ? 0ULL : aw_ps.back();
    const uint64_t tot_z = zw_ps.empty() ? 0ULL : zw_ps.back();
    act_split[0] = 0u;
    zero_split[0] = 0u;
    for (int t = 1; t < nt; ++t) {
      const uint64_t wa = (tot_a * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nt);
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
      if (thr_spmv_ns[static_cast<size_t>(t)] <= 0.0) return;
      tot_time += thr_spmv_ns[static_cast<size_t>(t)];
    }
    if (tot_time <= 0.0) return;
    const double target = tot_time / static_cast<double>(nt);
    // Build measured cumulative cost at current active split boundaries and rebalance monotonically!
    std::vector<double> cum_t(static_cast<size_t>(nt) + 1u, 0.0);
    for (int t = 0; t < nt; ++t) cum_t[static_cast<size_t>(t + 1)] = cum_t[static_cast<size_t>(t)] + thr_spmv_ns[static_cast<size_t>(t)];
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

  SpinBarrier23 bar;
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
      const bool measure_cal = (!dyn_steal) && (nthr > 1) && (iter == 1 || iter == 3);
      std::chrono::steady_clock::time_point t_s0;
      if (measure_cal) t_s0 = std::chrono::steady_clock::now();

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

      if (measure_cal) {
        thr_spmv_ns[static_cast<size_t>(tid)] =
            std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t_s0).count();
      }

      if (!par_vec) {
        // Mode A (`FNIRT_CG_PAR_VEC=0`): 1 SINGLE master-stage spin-barrier per iteration!
        // Core 0 runs exact DotProduct + AVX-512 x/r/z + NormFrobenius + DotProduct + AVX-512 p + p_pad.
        bar.wait_and_master(tid, local_sense, [&]() {
          if (measure_cal) calibrate_splits(nthr);
          if (dyn_steal) {
            dyn_act_cur.store(0u, std::memory_order_relaxed);
            dyn_zero_cur.store(0u, std::memory_order_relaxed);
          }
          alpha = rho / NEWMAT::DotProduct(ws.p, ws.q);
          vec_update_xrz_avx512(xp, rp, zp, pp, qp, dp, alpha, 0, n);
          resid = ws.r.NormFrobenius() / normb;
          if (resid <= tol) {
            tol = resid;
            converged_iter = iter;
            done = 1;
          } else if (iter < max_iter) {
            rho_1 = rho;
            rho = NEWMAT::DotProduct(ws.r, ws.z);
            beta = rho / rho_1;
            vec_update_p_pad_avx512(pp, pp + ncoef, pp + 2u * ncoef,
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
          if (measure_cal) calibrate_splits(nthr);
          alpha = rho / NEWMAT::DotProduct(ws.p, ws.q);
        });

        // All cores: fused 1-pass AVX-512 x += alpha*p; r -= alpha*q; z = r / d
        vec_update_xrz_avx512(xp, rp, zp, pp, qp, dp, alpha, j_beg, j_end);

        // Spin-Barrier 2: master checks exact NormFrobenius residual & computes exact DotProduct(r, z) -> beta!
        bar.wait_and_master(tid, local_sense, [&]() {
          resid = ws.r.NormFrobenius() / normb;
          if (resid <= tol) {
            tol = resid;
            converged_iter = iter;
            done = 1;
          } else if (iter < max_iter) {
            rho_1 = rho;
            rho = NEWMAT::DotProduct(ws.r, ws.z);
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
          vec_update_p_pad_avx512(pp, pp + ncoef, pp + 2u * ncoef,
                                  pad0, pad1, pad2,
                                  zp, zp + ncoef, zp + 2u * ncoef,
                                  b_loc, nc_beg, nc_end);
          // Spin-Barrier 3: all cores finish updating p & p_pad before next iter's SpMV!
          bar.wait(local_sense);
        }
      }
    }
  }

  if (done) {
    max_iter = converged_iter;
    return 0;
  }
  tol = resid;
  return 1;
}

}  // namespace cg23
