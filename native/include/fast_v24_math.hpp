// Wave 7 FAST kernels. Compile after the baseline v18-v23 FAST implementation,
// with -fno-fast-math -ffp-contract=off.
#pragma once
#include "fast_v23_math.hpp"
#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#endif

namespace fast24m {
static inline bool default_on(const char* name) {
  const char* v = std::getenv(name);
  return !v || std::strcmp(v, "0") != 0;
}

static inline int tanaka_affinity_cpus_v24() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  const int cpus = sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 0;
#if defined(_OPENMP) && _OPENMP >= 201307
  // libgomp may pin the caller to a single place before this region starts.
  if (omp_get_proc_bind() != omp_proc_bind_false) return std::max(cpus, omp_get_num_places());
#endif
  return cpus;
#else
  return 0;
#endif
}

struct TanakaBarrierV24 {
  alignas(64) std::atomic<int> arrived{0};
  alignas(64) std::atomic<unsigned> sense{0};

  void wait(int nthr, bool spin, unsigned& local) {
    if (nthr <= 1) return;
    if (!spin) {
      #pragma omp barrier
      return;
    }
    local ^= 1;
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthr - 1) {
      arrived.store(0, std::memory_order_relaxed);
      sense.store(local, std::memory_order_release);
    } else {
      while (sense.load(std::memory_order_acquire) != local) _mm_pause();
    }
  }
};

// Only the last predecessor publishes a ready tile. Workers continue directly
// to one such child; other children enter the priority queue. Once the final
// tile is claimed (not necessarily finished), idle workers can leave the queue.
struct TanakaReadyV24 {
  fast23m::PriorityTileQueue queue;
  alignas(64) std::atomic<int32_t> unclaimed{0};
  alignas(64) std::atomic<uint32_t> generation{0};
  alignas(64) std::atomic<uint32_t> waiters{0};
  bool park = false;

  void reset(const fast23m::Tile4DDagScheduleV23::ContractedDag& dag) {
    queue.reset(dag.tiles.size() + 16u, dag.cp_prio.data());
    for (int32_t root : dag.roots) queue.push_unlocked(root);
    queue.count.store(static_cast<int32_t>(queue.heap.size()), std::memory_order_relaxed);
    unclaimed.store(static_cast<int32_t>(dag.tiles.size()), std::memory_order_relaxed);
  }

  void publish() {
#if defined(__linux__)
    if (park) {
      // The generation check in FUTEX_WAIT closes the race with a notification
      // sent before the sleeper enters the kernel. The SC registration/check
      // also prevents missing a sleeper when avoiding unnecessary wake syscalls.
      generation.fetch_add(1);
      if (waiters.load() != 0)
        (void)::syscall(SYS_futex, &generation, FUTEX_WAKE_PRIVATE, std::numeric_limits<int>::max());
    }
#endif
  }

  void push(const int32_t* ids, int count) {
    queue.push_batch(ids, count);
    publish();
  }

  bool pop(int32_t& id) {
#if defined(__linux__)
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
    static_assert(std::atomic<uint32_t>::is_always_lock_free);
    unsigned misses = 0;
#endif
    while (unclaimed.load(std::memory_order_acquire) != 0) {
      if (queue.pop(id)) return true;
      _mm_pause();
#if defined(__linux__)
      if (park && ++misses == 64u) {
        misses = 0;
        const uint32_t observed = generation.load();
        waiters.fetch_add(1);
        if (queue.count.load(std::memory_order_acquire) == 0 &&
            unclaimed.load(std::memory_order_acquire) != 0)
          (void)::syscall(SYS_futex, &generation, FUTEX_WAIT_PRIVATE, observed, nullptr);
        waiters.fetch_sub(1);
      }
#endif
    }
    return false;
  }

  void claim() {
    if (unclaimed.fetch_sub(1, std::memory_order_acq_rel) == 1) publish();
  }
};

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
// Transpose eight 4-double rows into three vectors in natural row order. The
// shuffle takes blocks 0,2 from each argument; pair (0,2), not (0,4).
template <class LoadRow>
static inline void transpose3_soa8(LoadRow row, __m512d (&o)[3]) {
  const __m512d z0 = _mm512_insertf64x4(_mm512_castpd256_pd512(row(0)), row(2), 1);
  const __m512d z1 = _mm512_insertf64x4(_mm512_castpd256_pd512(row(1)), row(3), 1);
  const __m512d z2 = _mm512_insertf64x4(_mm512_castpd256_pd512(row(4)), row(6), 1);
  const __m512d z3 = _mm512_insertf64x4(_mm512_castpd256_pd512(row(5)), row(7), 1);
  const __m512d t0 = _mm512_unpacklo_pd(z0, z1), t1 = _mm512_unpackhi_pd(z0, z1);
  const __m512d t2 = _mm512_unpacklo_pd(z2, z3), t3 = _mm512_unpackhi_pd(z2, z3);
  o[0] = _mm512_shuffle_f64x2(t0, t2, 0x88);
  o[1] = _mm512_shuffle_f64x2(t1, t3, 0x88);
  o[2] = _mm512_shuffle_f64x2(t0, t2, 0xDD);
}

static inline void store3_soa8(fast19::Post4* const (&out)[8], int x, const __m256 (&q)[3]) {
  const __m256 z = _mm256_setzero_ps();
  const __m256 a = _mm256_unpacklo_ps(q[0], q[1]), b = _mm256_unpackhi_ps(q[0], q[1]);
  const __m256 c = _mm256_unpacklo_ps(q[2], z), d = _mm256_unpackhi_ps(q[2], z);
  const __m256 r0 = _mm256_shuffle_ps(a, c, 0x44), r1 = _mm256_shuffle_ps(a, c, 0xEE);
  const __m256 r2 = _mm256_shuffle_ps(b, d, 0x44), r3 = _mm256_shuffle_ps(b, d, 0xEE);
  _mm_store_ps(&out[0][x].p0, _mm256_castps256_ps128(r0));
  _mm_store_ps(&out[1][x].p0, _mm256_castps256_ps128(r1));
  _mm_store_ps(&out[2][x].p0, _mm256_castps256_ps128(r2));
  _mm_store_ps(&out[3][x].p0, _mm256_castps256_ps128(r3));
  _mm_store_ps(&out[4][x].p0, _mm256_extractf128_ps(r0, 1));
  _mm_store_ps(&out[5][x].p0, _mm256_extractf128_ps(r1, 1));
  _mm_store_ps(&out[6][x].p0, _mm256_extractf128_ps(r2, 1));
  _mm_store_ps(&out[7][x].p0, _mm256_extractf128_ps(r3, 1));
}

// Midpoint clearance in binary64 steps: reorderBound=64, vecBound=2048.
// Under RN-even, no FTZ/DAZ, nonnegative terms, |center-lc| <= 690, and
// |u| <= 0.185 + 1e-14 (the padding covers rounded folds), the vector bound
// includes argument rounding as well as the approximation. With unit roundoff
// u64=2^-53 and gamma(k)=k*u64/(1-k*u64), bound the degree-9 Estrin error by
// exp(2*|u|)*(|u|^10/10! + gamma(16)). Two rounded squares raise this to
// <8.56e-14 relative; CW7 gives <2.10e-15 using |r| < .022, exact k*hi,
// reduction error <2^-56, and the analogous degree-7 bound. The two likelihood
// argument subtractions cost <=2^-44 each, bx-center <=2^-53. Combining these,
// product rounding, and a <=1-ulp stock libm exp error gives <1820 f64 ulps.
// Separately, the two 18-term folds and beta multiplies shift the exact
// exponent by at most 2*gamma(18)*1.481, or <54 f64 ulps after exp.
// Other ranges use the wider relative Ziv test or stock-order replay. The
// exact-underflow likelihood shortcut is the only source of accepted +0 here.
static inline __mmask8 tanaka_midpoint_v24(__m512d v, __m512d like) {
  constexpr uint64_t reorder_bound = 64, stock_arg_bound = 2048, vec_bound = 2048;
  constexpr uint64_t margin = reorder_bound + stock_arg_bound + vec_bound;
  const __m512i b = _mm512_castpd_si512(v);
  // Comparing sign+exponent at once excludes negative, NaN, and Inf.
  const __m512i exp = _mm512_srli_epi64(b, 52);
  const __mmask8 normal = _mm512_cmpge_epu64_mask(exp, _mm512_set1_epi64(898)) &
                          _mm512_cmple_epu64_mask(exp, _mm512_set1_epi64(1149));
  const __m512i r = _mm512_and_si512(b, _mm512_set1_epi64(0x1FFFFFFF));
  const __mmask8 off_mid = _mm512_cmpgt_epu64_mask(
      _mm512_sub_epi64(r, _mm512_set1_epi64(0x10000000ULL - margin)),
      _mm512_set1_epi64(2 * margin));
  const __m512i zero = _mm512_setzero_si512();
  return (normal & off_mid) | (_mm512_cmpeq_epi64_mask(b, zero) &
                                _mm512_cmpeq_epi64_mask(_mm512_castpd_si512(like), zero));
}

// Wave initialization guarantees background Post4 entries are +0.0; the
// caller admits only geometrically interior runs, so no out-of-FOV reads or
// per-neighbor mask tests are needed. Leave west (offset 8) to the recurrence.
// Each ZMM here prepares two contiguous x positions (4 AoS fields each).
template <bool Pair>
static inline __m512d tanaka_nonwest_pair_v24(const fast19::Post4* p, const int64_t* offsets, __m512d w) {
  auto load = [&](int d) {
    const auto* q = p + offsets[d];
    if constexpr (Pair) {
      static_assert(sizeof(fast19::Post4) == 16);
      __m256 f;
      std::memcpy(&f, q, sizeof(f));
      return _mm512_cvtps_pd(f);
    } else {
      return _mm512_cvtps_pd(_mm256_zextps128_ps256(_mm_load_ps(&q->p0)));
    }
  };
  __m512d s = _mm512_mul_pd(w, load(0));
#define V24_EDGE(d) s = _mm512_add_pd(s, _mm512_mul_pd(w, load(d)))
#define V24_FACE(d) s = _mm512_add_pd(s, load(d))
  V24_EDGE(1); V24_FACE(2); V24_EDGE(3); V24_EDGE(4);
  V24_EDGE(5); V24_FACE(6); V24_EDGE(7); V24_FACE(9);
  V24_EDGE(10); V24_FACE(11); V24_EDGE(12); V24_EDGE(13);
  V24_EDGE(14); V24_FACE(15); V24_EDGE(16); V24_EDGE(17);
#undef V24_EDGE
#undef V24_FACE
  return s;
}

// A 24-position SoA tape is 9 KiB. Produce two x positions at once and
// transpose them before entering the dependent west-add loop, as in the
// precomputed-tape variant of the Gold microbenchmark.
constexpr int soa8_block = 24;
struct alignas(64) SoaTapeV24 { __m512d pre[3], e[3]; };

// Eight row results arrive as [row's voxel x (4 doubles), voxel x+1 (4)].
// Select the desired 256-bit half from each of two rows directly into ZMMs.
template <int Half>
static inline void transpose_pre_pair_v24(const __m512d (&r)[8], __m512d (&o)[3]) {
  constexpr int select = Half ? 0xEE : 0x44;
  const __m512d z0 = _mm512_shuffle_f64x2(r[0], r[2], select);
  const __m512d z1 = _mm512_shuffle_f64x2(r[1], r[3], select);
  const __m512d z2 = _mm512_shuffle_f64x2(r[4], r[6], select);
  const __m512d z3 = _mm512_shuffle_f64x2(r[5], r[7], select);
  const __m512d t0 = _mm512_unpacklo_pd(z0, z1), t1 = _mm512_unpackhi_pd(z0, z1);
  const __m512d t2 = _mm512_unpacklo_pd(z2, z3), t3 = _mm512_unpackhi_pd(z2, z3);
  o[0] = _mm512_shuffle_f64x2(t0, t2, 0x88);
  o[1] = _mm512_shuffle_f64x2(t1, t3, 0x88);
  o[2] = _mm512_shuffle_f64x2(t0, t2, 0xDD);
}

// Run each stage of Estrin across the three independent tissue vectors.
static inline void estrin9_soa8_v24(const __m512d (&u)[3], __m512d (&p)[3]) {
  __m512d u2[3], u4[3], p01[3], p23[3], p45[3], p67[3], p89[3];
  auto linear = [](__m512d x, double a, double b) {
    return _mm512_add_pd(_mm512_set1_pd(a), _mm512_mul_pd(x, _mm512_set1_pd(b)));
  };
  for (int c = 0; c < 3; ++c) u2[c] = _mm512_mul_pd(u[c], u[c]);
  for (int c = 0; c < 3; ++c) p01[c] = _mm512_add_pd(_mm512_set1_pd(1.0), u[c]);
  for (int c = 0; c < 3; ++c) p23[c] = linear(u[c], 0.5, 1.0 / 6.0);
  for (int c = 0; c < 3; ++c) p45[c] = linear(u[c], 1.0 / 24.0, 1.0 / 120.0);
  for (int c = 0; c < 3; ++c) p67[c] = linear(u[c], 1.0 / 720.0, 1.0 / 5040.0);
  for (int c = 0; c < 3; ++c) p89[c] = linear(u[c], 1.0 / 40320.0, 1.0 / 362880.0);
  for (int c = 0; c < 3; ++c) u4[c] = _mm512_mul_pd(u2[c], u2[c]);
  for (int c = 0; c < 3; ++c) p01[c] = _mm512_add_pd(p01[c], _mm512_mul_pd(u2[c], p23[c]));
  for (int c = 0; c < 3; ++c) p45[c] = _mm512_add_pd(p45[c], _mm512_mul_pd(u2[c], p67[c]));
  for (int c = 0; c < 3; ++c) {
    const __m512d u8 = _mm512_mul_pd(u4[c], u4[c]);
    p[c] = _mm512_add_pd(_mm512_add_pd(p01[c], _mm512_mul_pd(u4[c], p45[c])), _mm512_mul_pd(u8, p89[c]));
  }
}
// Equal wave key means distinct rows neither read nor write one another.
// Within each row: east stays unmodified until it is visited; west uses the
// immediately preceding posterior, including any exact replay result.
template <class Replay>
static inline void tanaka_soa8_block_v24(const size_t (&j)[8], const int64_t (&idx)[8], int len,
                                       __mmask8 live, const int64_t* offsets, double we,
                                       const fast22m::FactoredLik3_24* flik,
                                       float beta, double center, int n_sq, double inv_scale,
                                       fast19::Post4* p, Replay replay, int64_t& simd_fallbacks) {
  SoaTapeV24 tape[soa8_block];
  const __m512d w = _mm512_set1_pd(we);
  const __m512d zero = _mm512_setzero_pd();
  const __m256d zero4 = _mm256_setzero_pd();
  // Inactive slots use an immutable +0 source and a private output sink. They
  // never load a voxel, access flik, affect the recurrence, or replay a write.
  alignas(16) fast19::Post4 discard[soa8_block];
  fast19::Post4* dst[8];
  const fast22m::FactoredLik3_24* like[8];
  for (int l = 0; l < 8; ++l) {
    const bool on = (live & (1u << l)) != 0;
    dst[l] = on ? p + idx[l] : discard;
    like[l] = on ? flik + j[l] : nullptr;
  }
  auto pack_lik = [&](int x) {
    transpose3_soa8([&](int l) {
      return like[l] ? _mm256_maskz_loadu_pd(7, &like[l][x].e0) : zero4;
    }, tape[x].e);
  };
  int x = 0;
  for (; x + 1 < len; x += 2) {
    __m512d r[8];
    for (int l = 0; l < 8; ++l) {
      r[l] = (live & (1u << l)) ? tanaka_nonwest_pair_v24<true>(dst[l] + x, offsets, w) : zero;
    }
    transpose_pre_pair_v24<0>(r, tape[x].pre);
    transpose_pre_pair_v24<1>(r, tape[x + 1].pre);
    pack_lik(x);
    pack_lik(x + 1);
  }
  if (x < len) {
    transpose3_soa8([&](int l) {
      return (live & (1u << l)) ? _mm512_castpd512_pd256(tanaka_nonwest_pair_v24<false>(dst[l] + x, offsets, w)) : zero4;
    }, tape[x].pre);
    pack_lik(x);
  }
  __m512d west[3];
  transpose3_soa8([&](int l) {
    return (live & (1u << l)) ? _mm256_cvtps_pd(_mm_load_ps(&dst[l][-1].p0)) : zero4;
  }, west);
  const __m512d vbeta = _mm512_set1_pd(double(beta));
  const __m512d vcenter = _mm512_set1_pd(center);
  const __m512d vscale = _mm512_set1_pd(inv_scale);
  const __m512d one = _mm512_set1_pd(1.0);
  for (x = 0; x < len; ++x) {
    const auto& t = tape[x];
    __m512d u[3], poly[3], ve[3], v[3], vn[3];
    __m256 f[3], q[3];
    for (int c = 0; c < 3; ++c) {
      const __m512d a = _mm512_add_pd(t.pre[c], west[c]);
      u[c] = _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(vbeta, a), vcenter), vscale);
    }
    estrin9_soa8_v24(u, poly);
    for (int s = 0; s < n_sq; ++s)
      for (int c = 0; c < 3; ++c) poly[c] = _mm512_mul_pd(poly[c], poly[c]);
    __mmask8 mid[3];
    for (int c = 0; c < 3; ++c) ve[c] = _mm512_mul_pd(t.e[c], poly[c]);
    for (int c = 0; c < 3; ++c) mid[c] = tanaka_midpoint_v24(ve[c], t.e[c]);
    for (int c = 0; c < 3; ++c) f[c] = _mm512_cvtpd_ps(ve[c]);
    __mmask8 safe = live;
    if (__builtin_expect((mid[0] & mid[1] & mid[2] & live) != live, 0)) {
      for (int c = 0; c < 3; ++c) {
        const __mmask8 suspect = live & ~mid[c];
        if (!suspect) continue;
        __m256 band;
        const __mmask8 wide = fast23m::guard_band_rel_avx512_fast(ve[c], 0x1p-40, band, true);
        // Sentinel and nonfinite estimates must replay, never enter normalization.
        const __mmask8 eligible = _mm512_cmp_pd_mask(t.e[c], zero, _CMP_GT_OQ) &
                                  _mm512_cmp_pd_mask(ve[c], zero, _CMP_GT_OQ);
        const __mmask8 use_band = suspect & wide & eligible;
        f[c] = _mm256_mask_mov_ps(f[c], use_band, band);
        safe &= (mid[c] | use_band);
      }
      for (int c = 0; c < 3; ++c) f[c] = _mm256_maskz_mov_ps(safe, f[c]);
    }
    for (int c = 0; c < 3; ++c) v[c] = _mm512_cvtps_pd(f[c]);
    const __m512d sum = _mm512_add_pd(_mm512_add_pd(v[0], v[1]), v[2]);
    const __mmask8 pos = _mm512_cmp_pd_mask(sum, zero, _CMP_GT_OQ);
    const __m512d denom = _mm512_mask_mov_pd(one, pos, sum);
    const __m512d inv = _mm512_div_pd(one, denom);
    __mmask8 exact[3];
    for (int c = 0; c < 3; ++c) vn[c] = _mm512_mul_pd(v[c], inv);
    for (int c = 0; c < 3; ++c) q[c] = _mm512_cvtpd_ps(vn[c]);
    // For finite rounded f32 inputs and a positive sum the reciprocal product
    // is within a few binary64 ulps of stock division. Use v23's integer
    // normal-range midpoint test; all other ambiguous lanes get exact division.
    for (int c = 0; c < 3; ++c) exact[c] = pos & ~fast23m::binary64_midpoint_guard_avx512(vn[c], true);
    if (__builtin_expect((exact[0] | exact[1] | exact[2]) != 0, 0)) {
      for (int c = 0; c < 3; ++c) if (exact[c])
        q[c] = _mm256_mask_mov_ps(q[c], exact[c], _mm512_cvtpd_ps(_mm512_maskz_div_pd(exact[c], v[c], denom)));
    }
    for (int c = 0; c < 3; ++c) west[c] = _mm512_cvtps_pd(q[c]);
    // Replay needs the old lattice except for already solved independent lanes.
    if (__builtin_expect(safe == live, 1)) {
      store3_soa8(dst, x, q);
    } else {
      alignas(32) float result[3][8];
      for (int c = 0; c < 3; ++c) _mm256_store_ps(result[c], q[c]);
      for (int l = 0; l < 8; ++l) {
        if (!(live & (1u << l))) continue;
        if (safe & (1u << l)) {
          dst[l][x] = {result[0][l], result[1][l], result[2][l], 0.0f};
        } else {
          replay(j[l] + x);
          simd_fallbacks += 3;
        }
      }
      transpose3_soa8([&](int l) {
        return (live & (1u << l)) ? _mm256_cvtps_pd(_mm_load_ps(&dst[l][x].p0)) : zero4;
      }, west);
    }
  }
}

// A wave can run with a partial group. Short tails/holes can drop individual
// lanes without breaking the lockstep of the other independent rows.
static inline void tanaka_soa8_rows_v24(size_t (&j)[8], const size_t (&end)[8],
                                      const int64_t (&row_begin)[8], int nrows, int min_rows,
                                      const float* image, const float* mean, const float* variance,
                                      const float scales[4], const int64_t* br, const uint32_t* bms,
                                      const int64_t* offsets, const double* w,
                                      const fast22m::FactoredLik3_24* flik, float beta, double center,
                                      int n_sq, double inv_scale, int nx, fast19::Post4* p,
                                      int64_t& total, int64_t& fallbacks,
                                      int64_t& soa_steps, int64_t& soa_vox) {
  auto replay = [&](size_t k) {
    // Stock fold and stock exp/div for ambiguous *reordered* lanes.
    const int64_t idx = br[k];
    double a[3] = {0.0, 0.0, 0.0};
    uint32_t m = bms[k];
    while (m) {
      const int d = __builtin_ctz(m); m &= m - 1;
      const auto& t = p[idx + offsets[d]];
      a[0] += w[d] * double(t.p0); a[1] += w[d] * double(t.p1); a[2] += w[d] * double(t.p2);
    }
    float v[3];
    for (int c = 0; c < 3; ++c)
      v[c] = static_cast<float>(std::exp(double(beta) * a[c] -
          double(gaussian(image[idx], mean[c + 1], variance[c + 1], scales[c + 1]))));
    const double sum = (double(v[0]) + double(v[1])) + double(v[2]);
    if (sum > 0.0) p[idx] = {float(v[0] / sum), float(v[1] / sum), float(v[2] / sum), 0.0f};
    else p[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
  };
  unsigned active = (1u << nrows) - 1u;
  for (;;) {
    int64_t idx[8]{};
    int len = soa8_block;
    unsigned live = 0;
    for (unsigned m = active; m; m &= m - 1) {
      const int l = __builtin_ctz(m);
      if (j[l] >= end[l]) continue;
      idx[l] = br[j[l]];
      if (idx[l] == row_begin[l]) {
        fast23m::tanaka_single_row_run_v23<true>(j[l], j[l] + 1, true, image, mean, variance, scales,
            br, bms, offsets, w, flik, beta, center, n_sq, inv_scale, p, total, fallbacks);
        ++j[l];
        if (j[l] >= end[l]) continue;
        idx[l] = br[j[l]];
      }
      const int x = static_cast<int>(idx[l] - row_begin[l]);
      int lane_len = std::min<int>(nx - 1 - x, static_cast<int>(std::min<size_t>(end[l] - j[l], len)));
      // Sorted unique indices: matching endpoints prove contiguity of the run.
      while (lane_len > 3 && br[j[l] + lane_len - 1] != idx[l] + lane_len - 1) --lane_len;
      if (lane_len < 4) continue;  // this lane's tail goes to v23
      live |= 1u << l;
      len = lane_len;
    }
    const int filled = __builtin_popcount(live);
    if (filled < min_rows) return;
    tanaka_soa8_block_v24(j, idx, len, live, offsets, w[0], flik, beta, center, n_sq, inv_scale,
                         p, replay, fallbacks);
    for (unsigned m = live; m; m &= m - 1) j[__builtin_ctz(m)] += len;
    soa_steps += len;
    soa_vox += len * filled;
    total += 3 * len * filled;
    active = live;
  }
}
#endif

// Keep same-wave ordering and use masked SoA8 on eligible interior groups.
// Rows and tails within a wave can fall back independently to the v23 kernel.
static inline void exec_tanaka_tile_v24(
    const fast23m::Tile4DDagScheduleV23::ActiveTile& tile, bool fp_env_ok,
    bool eligible, int nx, int ny, int nz, int min_rows,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets, const double* w,
    const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* p, int64_t& total, int64_t& fallbacks,
    int64_t& soa_steps, int64_t& soa_vox) {
  auto baseline = [&](const fast23m::Tile4DDagScheduleV23::ActiveTile& t) {
    fast23m::exec_tanaka_tile_v23<true, true>(t, fp_env_ok, image, mean, variance, scales,
        br, bms, offsets, w, flik, beta, center, n_sq, inv_scale, p, total, fallbacks);
  };
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
  if (eligible && fp_env_ok && nx > 5) {
    // One cached scratch wave per worker. Never delay a tail into a later wave.
    using Schedule = fast23m::Tile4DDagScheduleV23;
    static thread_local Schedule::ActiveTile scratch;
    if (scratch.local_waves.empty()) scratch.local_waves.resize(1);
    auto& rem = scratch.local_waves[0].rows;
    for (const auto& wb : tile.local_waves) {
      int n = 0;
      Schedule::RowSeg group[8];
      rem.clear();
      auto flush_group = [&]() {
        if (n < min_rows) {
          for (int l = 0; l < n; ++l) rem.push_back(group[l]);
          return;
        }
        size_t j[8]{}, end[8]{};
        int64_t row_begin[8]{};
        for (int l = 0; l < n; ++l) {
          j[l] = group[l].j0;
          end[l] = group[l].j1;
          row_begin[l] = (int64_t(group[l].z) * ny + group[l].y) * nx;
        }
        tanaka_soa8_rows_v24(j, end, row_begin, n, min_rows, image, mean, variance, scales, br, bms, offsets, w, flik,
            beta, center, n_sq, inv_scale, nx, p, total, fallbacks, soa_steps, soa_vox);
        for (int l = 0; l < n; ++l) if (j[l] < end[l]) {
          group[l].j0 = j[l]; rem.push_back(group[l]);
        }
      };
      for (const auto& r : wb.rows) {
        if (r.y == 0 || r.y + 1 == ny || r.z == 0 || r.z + 1 == nz) {
          rem.push_back(r);
          continue;
        }
        group[n++] = r;
        if (n == 8) { flush_group(); n = 0; }
      }
      flush_group();
      if (!rem.empty()) baseline(scratch);
    }
    return;
  }
#endif
  baseline(tile);
}
}  // namespace fast24m

namespace fast24m {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
static inline __mmask8 finite8(__m256 x) {
  const __m256i ab = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7FFFFFFF));
  return _mm256_cmplt_epu32_mask(ab, _mm256_set1_epi32(0x7F800000));
}

// Finite binary32 operands: the exact quotient is either a binary32 midpoint
// or is separated from one by more than half a binary64 ulp (the denominator
// has at most 24 significant bits). This also covers the subnormal grid.
static inline __m256 kmeans_div_v24(__m256 a, __m256 sum, __mmask8 pos, bool fp_env_ok) {
  if (!fp_env_ok) return _mm256_mask_div_ps(a, pos, a, sum);
  const __m256i bits = _mm256_castps_si256(a);
  const __mmask8 tiny = _mm256_test_epi32_mask(bits, bits) &
                       _mm256_cmplt_epu32_mask(bits, _mm256_set1_epi32(0x0D800000));  // 2^-100
  const __mmask8 big_sum = _mm256_cmp_ps_mask(sum, _mm256_set1_ps(0x1p25f), _CMP_GT_OQ);
  const __mmask8 sub_sum = _mm256_cmplt_epu32_mask(_mm256_castps_si256(sum), _mm256_set1_epi32(0x00800000));
  const __mmask8 wide = pos & (tiny | big_sum | sub_sum) & finite8(a) & finite8(sum);
  if (!wide) return _mm256_mask_div_ps(a, pos, a, sum);
  const __m256 narrow = _mm256_mask_div_ps(a, pos & ~wide, a, sum);
  const __m512d q = _mm512_maskz_div_pd(wide, _mm512_cvtps_pd(a), _mm512_cvtps_pd(sum));
  return _mm256_mask_mov_ps(narrow, wide, _mm512_cvtpd_ps(q));
}

// Each exact product of two finite f32 values fits in f64. Keep *both* f32
// rounding sites: y*p is first narrowed, then that rounded value is widened.
static inline __m256d kmeans_accum_tissue8_v24(__m256d acc, __m512d y, __m256 p) {
  const __m512d pp = _mm512_cvtps_pd(p);
  const __m256 m = _mm512_cvtpd_ps(_mm512_mul_pd(y, pp));
  const __m256 v = _mm512_cvtpd_ps(_mm512_mul_pd(y, _mm512_cvtps_pd(m)));
  const __m256 z = _mm256_setzero_ps();
  const __m256 a = _mm256_unpacklo_ps(p, m), b = _mm256_unpackhi_ps(p, m);
  const __m256 c = _mm256_unpacklo_ps(v, z), d = _mm256_unpackhi_ps(v, z);
  const __m256 t0 = _mm256_shuffle_ps(a, c, 0x44), t1 = _mm256_shuffle_ps(a, c, 0xEE);
  const __m256 t2 = _mm256_shuffle_ps(b, d, 0x44), t3 = _mm256_shuffle_ps(b, d, 0xEE);
  // Three independent accumulators per tissue. No cross-lane reduction: add
  // the eight voxel tuples in ascending input order, exactly as stock FAST.
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(t0)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(t1)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(t2)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(t3)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(t0, 1)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(t1, 1)));
  acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(t2, 1)));
  return _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(t3, 1)));
}
#endif

// Same exact chunk order as Wave 5. Only the three independent tissue streams
// change representation while an eligible vector is being processed.
struct KmeansChunkV24 {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
  __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd();
#endif
  double lp[3] = {}, lm[3] = {}, lv[3] = {};
  bool packed = false;

  inline void finish() {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    if (packed) {
      alignas(32) double tmp[3][4];
      _mm256_store_pd(tmp[0], a0); _mm256_store_pd(tmp[1], a1); _mm256_store_pd(tmp[2], a2);
      for (int c = 0; c < 3; ++c) { lp[c] = tmp[c][0]; lm[c] = tmp[c][1]; lv[c] = tmp[c][2]; }
      packed = false;
    }
#endif
  }

  inline void add8(const float* y8, const float* p0, const float* p1, const float* p2, bool env) {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    const __m256 y = _mm256_loadu_ps(y8);
    const __m256 q0 = _mm256_loadu_ps(p0), q1 = _mm256_loadu_ps(p1), q2 = _mm256_loadu_ps(p2);
    if (env && (finite8(y) & finite8(q0) & finite8(q1) & finite8(q2)) == 0xFF) {
      if (!packed) {
        a0 = _mm256_setr_pd(lp[0], lm[0], lv[0], 0.0);
        a1 = _mm256_setr_pd(lp[1], lm[1], lv[1], 0.0);
        a2 = _mm256_setr_pd(lp[2], lm[2], lv[2], 0.0);
        packed = true;
      }
      const __m512d yd = _mm512_cvtps_pd(y);
      a0 = kmeans_accum_tissue8_v24(a0, yd, q0);
      a1 = kmeans_accum_tissue8_v24(a1, yd, q1);
      a2 = kmeans_accum_tissue8_v24(a2, yd, q2);
      return;
    }
#endif
    finish();
    for (int l = 0; l < 8; ++l) {
      const float y = y8[l], p[3] = {p0[l], p1[l], p2[l]};
      for (int c = 0; c < 3; ++c) {
        const float m = y * p[c];
        lp[c] += p[c]; lm[c] += m; lv[c] += y * m;
      }
    }
  }
};

// Keep the v23 hash/LUT path for quantized inputs. Its sample predicate is
// identical to v22's; continuous inputs can enter the v24 evaluator directly.
static inline bool kmeans_continuous_v24(const float* yy, int64_t nb) {
  std::vector<uint32_t> samp;
  const int64_t step = std::max<int64_t>(1, nb / 16384);
  samp.reserve(16400);
  for (int64_t k = 0; k < nb; k += step) samp.push_back(float_bits_u32(yy[k]));
  std::sort(samp.begin(), samp.end());
  const size_t unique = static_cast<size_t>(std::unique(samp.begin(), samp.end()) - samp.begin());
  return unique * 10 >= samp.size() * 9;
}
}  // namespace fast24m

namespace fast24m {
static inline void eval_post8_v24(
    const float y8[8], const float mu[4], const float var[4], const float sc[4], bool fp_env_ok,
    float p1[8], float p2[8], float p3[8]) {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
  const __m256 vy = _mm256_loadu_ps(y8);
  const __m512d vhalf = _mm512_set1_pd(0.5), vneg1 = _mm512_set1_pd(-1.0);
  const __m256 v_uf_lim = _mm256_set1_ps(104.5f);
  __m256 vgs[3];
  for (int t = 0; t < 3; ++t) {
    const __m256 vd = _mm256_sub_ps(vy, _mm256_set1_ps(mu[t + 1]));
    const __m512d vdd = _mm512_cvtps_pd(vd);
    const __m512d vq = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(vhalf, vdd), vdd),
                                     _mm512_set1_pd(double(var[t + 1])));
    vgs[t] = _mm256_add_ps(_mm256_set1_ps(sc[t + 1]), _mm512_cvtpd_ps(vq));
  }
  alignas(32) float ev[3][8];
  for (int t = 0; t < 3; ++t) {
    const __m256 vg = vgs[t];
    if (fp_env_ok && _mm256_cmp_ps_mask(vg, v_uf_lim, _CMP_GE_OQ) == 0xFF) {
      _mm256_store_ps(ev[t], _mm256_setzero_ps());
      continue;
    }
    const __m512d varg = _mm512_mul_pd(vneg1, _mm512_cvtps_pd(vg));
    const __m512d ve = fast22m::exp_avx512_cw7(varg);
    // Guard band 2^-30 (~1/128 ULP_32 > 4x glibc expf max error) certifies exact match to std::exp(float)!
    __m256 vf;
    const __mmask8 safe = fast23m::guard_band_rel_avx512_fast(ve, 0x1p-30, vf, fp_env_ok);
    _mm256_store_ps(ev[t], vf);
    if (__builtin_expect(safe != 0xFF, 0)) {
      alignas(32) float gs[8];
      _mm256_store_ps(gs, vg);
      uint32_t bad = static_cast<uint32_t>(~safe) & 0xFFu;
      while (bad) {
        const int l = __builtin_ctz(bad); bad &= bad - 1;
        ev[t][l] = std::exp(-gs[l]);  // exact stock float expf!
      }
    }
  }
  const __m256 v0 = _mm256_load_ps(ev[0]);
  const __m256 v1 = _mm256_load_ps(ev[1]);
  const __m256 v2 = _mm256_load_ps(ev[2]);
  const __m256 vsum = _mm256_add_ps(_mm256_add_ps(v0, v1), v2);
  const __mmask8 pos = _mm256_cmp_ps_mask(vsum, _mm256_setzero_ps(), _CMP_GT_OQ);
  _mm256_storeu_ps(p1, kmeans_div_v24(v0, vsum, pos, fp_env_ok));
  _mm256_storeu_ps(p2, kmeans_div_v24(v1, vsum, pos, fp_env_ok));
  _mm256_storeu_ps(p3, kmeans_div_v24(v2, vsum, pos, fp_env_ok));
#else
  for (int l = 0; l < 8; ++l) {
    const float v0 = std::exp(-gaussian(y8[l], mu[1], var[1], sc[1]));
    const float v1 = std::exp(-gaussian(y8[l], mu[2], var[2], sc[2]));
    const float v2 = std::exp(-gaussian(y8[l], mu[3], var[3], sc[3]));
    const float sum = (v0 + v1) + v2;
    if (sum > 0.0f) { p1[l] = v0 / sum; p2[l] = v1 / sum; p3[l] = v2 / sum; }
    else { p1[l] = v0; p2[l] = v1; p3[l] = v2; }
  }
#endif
}

}  // namespace fast24m

extern "C" {

void tanaka_dag_v24(const float* image, const uint8_t* mask, const float* mean, const float* variance,
                    float beta, const float* weights, int nx, int ny, int nz, int sweeps,
                    uint64_t mask_epoch, float* post_opt, int64_t* stats_out) {
  if (!fast24m::default_on("FAST_TANAKA_SOA8")) {
    tanaka_dag_v23(image, mask, mean, variance, beta, weights, nx, ny, nz, sweeps,
                   mask_epoch, post_opt, stats_out);
    return;
  }
  // Keep v23's cache (also used by PV classification). The geometry and
  // dependency graph are identical; only tile granularity changes.
  auto& sched = fast23m::shared_dag_v23();
  sched.ensure_geometry(mask, nx, ny, nz, mask_epoch);
  auto& dag = sweeps == 1 ? sched.dag_single : sched.dag_multi;
  // Smaller B2 creates more ready tiles; retain both knobs for silicon sweeps.
  using Schedule = fast23m::Tile4DDagScheduleV23;
  const int b1 = Schedule::read_tile_env("FAST_TANAKA_B1", 8);
  const int b2 = Schedule::read_tile_env("FAST_TANAKA_B2", 4);
  const int min_rows = std::clamp(Schedule::read_tile_env("FAST_TANAKA_MIN_ROWS", 2), 2, 8);
  sched.build_contracted(dag, sweeps, b1, b2);

  const int64_t n = int64_t(nx) * ny * nz;
  const size_t nb = sched.brain.size();
  const int64_t* br = sched.brain.data();
  const uint32_t* bms = sched.nb_bitmask.data();
  const int64_t* offsets = sched.offsets.data();

  auto& sp = fast22m::shared_paos_v22();
  bool need_zero_bg = false;
  fast19::Post4* paos_p = sp.ensure(static_cast<size_t>(n), mask_epoch, need_zero_bg);

  auto& rng = fast20::rng20();
  const bool can_jump_rng = fast21m::verify_jump_rng31_once(rng);
  fast20::InlineGlibcRng base_snap{};
  if (can_jump_rng) {
    base_snap = rng;
    const auto end_st = fast21m::jump_rng31(base_snap, static_cast<uint64_t>(nb) * 3ULL);
    for (int k = 0; k < 31; ++k) rng.tbl[k] = end_st.tbl[k];
    rng.fi = end_st.fi; rng.ri = end_st.ri;
  }

  double wd_arr[18];
  double w_max = 0.0;
  bool params_ok = (std::fegetround() == FE_TONEAREST) && std::isfinite(beta) && (beta >= 0.0f);
  for (int c = 1; c <= 3; ++c) {
    if (!std::isfinite(variance[c]) || !(variance[c] > 0.0f) || !std::isfinite(mean[c])) params_ok = false;
  }
  for (int d = 0; d < 18; ++d) {
    wd_arr[d] = double(weights[d]);
    if (!std::isfinite(wd_arr[d]) || wd_arr[d] < 0.0) params_ok = false;
    w_max += wd_arr[d];
  }
  const bool all_faces_unit = (wd_arr[2] == 1.0 && wd_arr[6] == 1.0 && wd_arr[8] == 1.0 &&
                               wd_arr[9] == 1.0 && wd_arr[11] == 1.0 && wd_arr[15] == 1.0);
  const double we0 = wd_arr[0];
  const bool all_edges_equal =
      (wd_arr[1] == we0 && wd_arr[3] == we0 && wd_arr[4] == we0 && wd_arr[5] == we0 &&
       wd_arr[7] == we0 && wd_arr[10] == we0 && wd_arr[12] == we0 && wd_arr[13] == we0 &&
       wd_arr[14] == we0 && wd_arr[16] == we0 && wd_arr[17] == we0);

  const double bx_max = double(beta) * w_max;
  const double center = 0.5 * bx_max;
  int n_sq = 0;
  double inv_scale = 1.0;
  while (n_sq < 2 && center * inv_scale > 0.185) { ++n_sq; inv_scale *= 0.5; }
  const bool estrin_range_ok = params_ok && (n_sq <= 2) && (center * inv_scale <= 0.185);
  const float scales[4] = {0.0f, logscale(variance[1]), logscale(variance[2]), logscale(variance[3])};

  static fast22m::AlignedUninitArena<fast22m::FactoredLik3_24> flik_arena;
  fast22m::FactoredLik3_24* flik_p = flik_arena.ensure(nb + 1);

  const int32_t n_act = static_cast<int32_t>(dag.tiles.size());
  static std::unique_ptr<std::atomic<int32_t>[]> dep_rem;
  static int32_t dep_rem_cap = 0;
  if (dep_rem_cap < n_act) {
    dep_rem.reset(new std::atomic<int32_t>[static_cast<size_t>(std::max<int32_t>(1, n_act))]);
    dep_rem_cap = n_act;
  }
  static fast24m::TanakaReadyV24 ready;
  fast24m::TanakaBarrierV24 barrier;
  const bool allow_spin = fast24m::default_on("FAST_TANAKA_SPIN_BARRIER")
#ifdef _OPENMP
                          && omp_get_level() == 0
#endif
      ;
  const int affinity_cpus = allow_spin ? fast24m::tanaka_affinity_cpus_v24() : 0;
  const char* park_env = std::getenv("FAST_TANAKA_QUEUE_PARK");
  ready.park = (park_env && std::strcmp(park_env, "1") == 0);
  ready.reset(dag);
  for (int32_t u = 0; u < n_act; ++u)
    dep_rem[static_cast<size_t>(u)].store(dag.init_dep[static_cast<size_t>(u)], std::memory_order_relaxed);
  if (nb > 0) flik_p[nb] = {0.0, 0.0, 0.0};

  int64_t simd_total = 0;
  int64_t simd_fallbacks = 0;
  int64_t soa_steps = 0, soa_vox = 0;

  #pragma omp parallel reduction(+:simd_total, simd_fallbacks, soa_steps, soa_vox)
  {
    // Hoist MXCSR + FE_TONEAREST check ONCE per worker thread (kills 36.6M stmxcsr stalls!)
    const bool fp_env_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();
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

    unsigned barrier_sense = 0;
    const bool spin_barrier = nthr <= affinity_cpus;
    if (can_jump_rng) {
      const size_t j_beg = (nb * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
      const size_t j_end = (nb * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
      // Zero only this worker's volume interval. Sorted foreground indices
      // ensure the subsequent RNG writes stay within it, so no barrier here.
      if (need_zero_bg) {
        const int64_t i_beg = tid == 0 ? 0 : (j_beg < nb ? br[j_beg] : n);
        const int64_t i_end = tid + 1 == nthr ? n : (j_end < nb ? br[j_end] : n);
        std::fill(paos_p + i_beg, paos_p + i_end, fast19::Post4{0.0f, 0.0f, 0.0f, 0.0f});
      }
      fast21m::LocalRng31 lrng = fast21m::jump_rng31(base_snap, static_cast<uint64_t>(j_beg) * 3ULL);
      size_t j = j_beg;
#if defined(__AVX512F__)
      const __m512 v_rmax = _mm512_set1_ps(float(RAND_MAX));
      const __m512 v_zero = _mm512_setzero_ps();
      for (; j + 16 <= j_end; j += 16) {
        alignas(64) int32_t i0[16], i1[16], i2[16];
        for (int l = 0; l < 16; ++l) { i0[l] = lrng.next(); i1[l] = lrng.next(); i2[l] = lrng.next(); }
        const __m512 r0 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i0)), v_rmax);
        const __m512 r1 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i1)), v_rmax);
        const __m512 r2 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i2)), v_rmax);
        const __m512 sum = _mm512_add_ps(_mm512_add_ps(r0, r1), r2);
        const __mmask16 pos = _mm512_cmp_ps_mask(sum, v_zero, _CMP_GT_OQ);
        alignas(64) float a0[16], a1[16], a2[16];
        _mm512_store_ps(a0, _mm512_mask_div_ps(r0, pos, r0, sum));
        _mm512_store_ps(a1, _mm512_mask_div_ps(r1, pos, r1, sum));
        _mm512_store_ps(a2, _mm512_mask_div_ps(r2, pos, r2, sum));
        for (int l = 0; l < 16; ++l) paos_p[br[j + l]] = {a0[l], a1[l], a2[l], 0.0f};
      }
#endif
      for (; j < j_end; ++j) {
        const float r0 = lrng.next() / float(RAND_MAX);
        const float r1 = lrng.next() / float(RAND_MAX);
        const float r2 = lrng.next() / float(RAND_MAX);
        const float sum = (r0 + r1) + r2;
        if (sum > 0.0f) paos_p[br[j]] = {r0 / sum, r1 / sum, r2 / sum, 0.0f};
        else paos_p[br[j]] = {r0, r1, r2, 0.0f};
      }
    } else {
      // Without RNG jump-ahead, one worker owns all posterior initialization.
      // Other workers may still prepare likelihoods, which do not read PAoS.
      #pragma omp master
      {
        if (need_zero_bg)
          std::fill_n(paos_p, n, fast19::Post4{0.0f, 0.0f, 0.0f, 0.0f});
        for (size_t j = 0; j < nb; ++j) {
          const float r0 = rng.next() / float(RAND_MAX);
          const float r1 = rng.next() / float(RAND_MAX);
          const float r2 = rng.next() / float(RAND_MAX);
          const float sum = (r0 + r1) + r2;
          if (sum > 0.0f) paos_p[br[j]] = {r0 / sum, r1 / sum, r2 / sum, 0.0f};
          else paos_p[br[j]] = {r0, r1, r2, 0.0f};
        }
      }
    }

    if (sweeps > 0 && n_act > 0) {
      #pragma omp for schedule(static) nowait
      for (size_t j = 0; j < nb; j += 8) {
#if defined(__AVX512F__)
        if (estrin_range_ok && fp_env_ok && j + 8 <= nb) {
          alignas(32) float img8[8];
          for (int l = 0; l < 8; ++l) img8[l] = image[br[j + l]];
          const __m256 vy = _mm256_load_ps(img8);
          const __m512d vhalf = _mm512_set1_pd(0.5);
          const __m512d vctr = _mm512_set1_pd(center);
          const __m512d vbxm = _mm512_set1_pd(bx_max);
          const __m512d vlo_z = _mm512_set1_pd(-104.5);
          const __m512d vlo_a = _mm512_set1_pd(-690.0), vhi_a = _mm512_set1_pd(690.0);
          const __m512d vzero = _mm512_setzero_pd(), vm1 = _mm512_set1_pd(-1.0);
          alignas(64) double e_cls[3][8];
          for (int c = 0; c < 3; ++c) {
            const __m256 vd = _mm256_sub_ps(vy, _mm256_set1_ps(mean[c + 1]));
            const __m512d vdd = _mm512_cvtps_pd(vd);
            const __m512d vq = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(vhalf, vdd), vdd),
                                             _mm512_set1_pd(double(variance[c + 1])));
            const __m256 vg = _mm256_add_ps(_mm256_set1_ps(scales[c + 1]), _mm512_cvtpd_ps(vq));
            const __m512d vlc = _mm512_cvtps_pd(vg);
            const __mmask8 fin = _mm512_cmp_pd_mask(vlc, vlc, _CMP_ORD_Q);
            const __mmask8 is_z = fin & _mm512_cmp_pd_mask(_mm512_sub_pd(vbxm, vlc), vlo_z, _CMP_LT_OQ);
            const __m512d varg = _mm512_sub_pd(vctr, vlc);
            const __mmask8 in_rng = fin & (~is_z) &
                                    _mm512_cmp_pd_mask(varg, vlo_a, _CMP_GE_OQ) &
                                    _mm512_cmp_pd_mask(varg, vhi_a, _CMP_LE_OQ);
            const __m512d vsafe_arg = _mm512_mask_mov_pd(vzero, in_rng, varg);
            __m512d ve = fast22m::exp_avx512_cw7(vsafe_arg);
            ve = _mm512_mask_mov_pd(vm1, in_rng, ve);
            ve = _mm512_mask_mov_pd(ve, is_z, vzero);
            _mm512_store_pd(e_cls[c], ve);
          }
          for (int l = 0; l < 8; ++l) flik_p[j + l] = {e_cls[0][l], e_cls[1][l], e_cls[2][l]};
          continue;
        }
#endif
        const size_t j_end = std::min(nb, j + 8);
        for (size_t k = j; k < j_end; ++k) {
          const float img = image[br[k]];
          auto mk_e = [&](double lc) -> double {
            if (!estrin_range_ok || !fp_env_ok || !std::isfinite(lc)) return -1.0;
            if (bx_max - lc < -104.5) return 0.0;
            const double arg = center - lc;
            if (arg < -690.0 || arg > 690.0) return -1.0;
            return std::exp(arg);
          };
          flik_p[k] = {
            mk_e(double(gaussian(img, mean[1], variance[1], scales[1]))),
            mk_e(double(gaussian(img, mean[2], variance[2], scales[2]))),
            mk_e(double(gaussian(img, mean[3], variance[3], scales[3]))),
          };
        }
      }

      // One handoff publishes both the RNG writes and likelihoods; the prior
      // two workshare barriers and single-section barrier are no longer needed.
      barrier.wait(nthr, spin_barrier, barrier_sense);

      auto run_tile = [&](int32_t id) {
        const auto& tile = dag.tiles[static_cast<size_t>(id)];
        if (all_faces_unit && all_edges_equal) {
          fast24m::exec_tanaka_tile_v24(
              tile, fp_env_ok, estrin_range_ok && !std::signbit(we0), nx, ny, nz, min_rows,
              image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks, soa_steps, soa_vox);
        } else if (all_faces_unit) {
          fast23m::exec_tanaka_tile_v23<true, false>(
              tile, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks);
        } else {
          fast23m::exec_tanaka_tile_v23<false, false>(
              tile, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks);
        }
      };

      // Anti-hoarding priority-DAG worker: private local chain capped at <= 1 immediate successor!
      int32_t next_local = -1;
      for (;;) {
        int32_t id = next_local;
        if (id < 0 && !ready.pop(id)) break;
        ready.claim();
        run_tile(id);

        int32_t best_local = -1;
        size_t best_prio = 0;
        int32_t push_buf[64];
        int n_push = 0;
        const uint32_t sb = dag.succ_beg[static_cast<size_t>(id)];
        const uint32_t se = dag.succ_beg[static_cast<size_t>(id + 1)];
        for (uint32_t ei = sb; ei < se; ++ei) {
          const int32_t sid = dag.succ_adj[ei];
          if (dep_rem[static_cast<size_t>(sid)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const size_t sprio = dag.cp_prio[static_cast<size_t>(sid)];
            if (best_local < 0) {
              best_local = sid;
              best_prio = sprio;
            } else if (sprio > best_prio) {
              if (n_push < 64) push_buf[n_push++] = best_local;
              else ready.push(&best_local, 1);
              best_local = sid;
              best_prio = sprio;
            } else {
              if (n_push < 64) push_buf[n_push++] = sid;
              else ready.push(&sid, 1);
            }
          }
        }
        if (n_push > 0) ready.push(push_buf, n_push);
        next_local = best_local;
      }
    }

    if (post_opt != nullptr) {
      // Queue exhaustion is not completion. Synchronize here only when this
      // team reads final voxels; otherwise the implicit parallel join suffices.
      barrier.wait(nthr, spin_barrier, barrier_sense);
      if (need_zero_bg) {
        #pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; ++i) {
          post_opt[i] = 0.0f;
          post_opt[n + i] = paos_p[i].p0;
          post_opt[2 * n + i] = paos_p[i].p1;
          post_opt[3 * n + i] = paos_p[i].p2;
        }
      } else {
        #pragma omp for schedule(static) nowait
        for (size_t j = 0; j < nb; ++j) {
          const int64_t i = br[j];
          const auto& q = paos_p[i];
          post_opt[n + i] = q.p0;
          post_opt[2 * n + i] = q.p1;
          post_opt[3 * n + i] = q.p2;
        }
      }
    }
  }

  sp.mark_bg_zeroed(mask_epoch, static_cast<size_t>(n));
  const char* profile = std::getenv("FAST_TANAKA_SOA8_PROFILE");
  if (profile && std::strcmp(profile, "1") == 0) {
    const double fill = soa_steps ? double(soa_vox) / (8.0 * double(soa_steps)) : 0.0;
    std::fprintf(stderr, "[FAST_TANAKA_SOA8] B1=%d B2=%d tiles=%d soa_steps=%lld soa_vox=%lld "
                 "updates=%.0f lane_fill=%.2f%% min_rows=%d\n", b1, b2, int(n_act),
                 static_cast<long long>(soa_steps), static_cast<long long>(soa_vox),
                 double(nb) * sweeps, 100.0 * fill, min_rows);
  }
  if (stats_out) {
    stats_out[0] = simd_total;
    stats_out[1] = simd_fallbacks;
  }
}

// Continuous-data Wave 7 k-means. Quartiles, chunk sizes, scalar tails,
// iteration count and merging match the ordered v22/v23 route.
int kmeans_v24(const float* yy, const int64_t* fi, int64_t nb, int64_t nvox, int64_t full_nvox,
               float* mu_out, float* var_out, float* post_f_opt, int write_paos) {
  if (nb < 3) return -2;
  if (!fast24m::default_on("FAST_KMEANS_V24") || std::fegetround() != FE_TONEAREST ||
      !fast22m::mxcsr_rn_no_ftz_daz() || !fast24m::kmeans_continuous_v24(yy, nb))
    return kmeans_v23(yy, fi, nb, nvox, full_nvox, mu_out, var_out, post_f_opt, write_paos);
  const int64_t CHUNK = std::max<int64_t>(static_cast<int64_t>(std::floor(std::sqrt(double(full_nvox)))), 10000) + 1;
  const int64_t nchunks = (nb + CHUNK - 1) / CHUNK;
  float ymin = yy[0], ymax = yy[0];
  int nonfinite_or_neg = 0;
  #pragma omp parallel for reduction(min:ymin) reduction(max:ymax) reduction(|:nonfinite_or_neg) schedule(static)
  for (int64_t i = 0; i < nb; ++i) {
    const float v = yy[i];
    if (!std::isfinite(v) || v < 0.0f) { nonfinite_or_neg = 1; continue; }
    if (v < ymin) ymin = v;
    if (v > ymax) ymax = v;
  }

  if (nonfinite_or_neg)
    return kmeans_v23(yy, fi, nb, nvox, full_nvox, mu_out, var_out, post_f_opt, write_paos);
  const bool hist_ok = (!nonfinite_or_neg) && (ymax > ymin) && (std::fegetround() == FE_TONEAREST);
  constexpr int NBINS = 8192;
  int64_t idx3[3];
  for (int c = 0; c < 3; ++c) idx3[c] = std::min<int64_t>(static_cast<int64_t>(float(nb) * float((c + 1) / 4.0)), nb - 1);
  mu_out[0] = 0.0f; var_out[0] = 0.0f;

  if (hist_ok) {
    static float h_edges[NBINS + 1];
    const double bin_w = (double(ymax) - double(ymin)) / double(NBINS);
    const double inv_bin_w = double(NBINS) / (double(ymax) - double(ymin));
    h_edges[0] = ymin;
    for (int b = 1; b < NBINS; ++b) h_edges[b] = static_cast<float>(double(ymin) + double(b) * bin_w);
    h_edges[NBINS] = ymax;

    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    static std::vector<std::array<uint32_t, NBINS>> t_cnt;
    if (static_cast<int>(t_cnt.size()) < nthr) t_cnt.resize(static_cast<size_t>(nthr));

    // L1-hot 32 KB per-thread uint32 histogram pass (~1.5 ms!); capture actual team size!
    int actual_nthr = 1;
    #pragma omp parallel num_threads(nthr)
    {
      #pragma omp single
      {
#ifdef _OPENMP
        actual_nthr = omp_get_num_threads();
#else
        actual_nthr = 1;
#endif
      }
      const int tid =
#ifdef _OPENMP
          omp_get_thread_num();
#else
          0;
#endif
      uint32_t* lc = t_cnt[static_cast<size_t>(tid)].data();
      std::memset(lc, 0, NBINS * sizeof(uint32_t));
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < nb; ++i) {
        const float y = yy[i];
        int b = static_cast<int>((double(y) - double(ymin)) * inv_bin_w);
        if (b < 0) b = 0; else if (b >= NBINS) b = NBINS - 1;
        while (b > 0 && y < h_edges[b]) --b;
        while (b + 1 < NBINS && y >= h_edges[b + 1]) ++b;
        lc[b] += 1u;
      }
    }

    uint32_t tot_cnt[NBINS];
    int64_t grand_tot = 0;
    for (int b = 0; b < NBINS; ++b) {
      uint32_t s = 0;
      for (int th = 0; th < actual_nthr; ++th) s += t_cnt[static_cast<size_t>(th)][static_cast<size_t>(b)];
      tot_cnt[b] = s;
      grand_tot += int64_t(s);
    }

    // Exact unique cumulative bin localization for all 3 quartiles
    int q_bin[3] = {0, 0, 0};
    int64_t q_off[3] = {0, 0, 0};
    int64_t cum = 0;
    int qc = 0;
    for (int b = 0; b < NBINS && qc < 3; ++b) {
      const int64_t next_cum = cum + int64_t(tot_cnt[b]);
      while (qc < 3 && idx3[qc] < next_cum) {
        q_bin[qc] = b;
        q_off[qc] = idx3[qc] - cum;
        ++qc;
      }
      cum = next_cum;
    }

    bool q_ok = (grand_tot == nb && qc == 3);
    if (q_ok) {
      // Collect ONLY elements in the <= 3 quartile bins (~220 floats each!) and run std::nth_element!
      std::vector<float> q_vals[3];
      for (int c = 0; c < 3; ++c) q_vals[c].reserve(static_cast<size_t>(tot_cnt[q_bin[c]]));
      const float qb_lo0 = h_edges[q_bin[0]], qb_hi0 = h_edges[q_bin[0] + 1];
      const float qb_lo1 = h_edges[q_bin[1]], qb_hi1 = h_edges[q_bin[1] + 1];
      const float qb_lo2 = h_edges[q_bin[2]], qb_hi2 = h_edges[q_bin[2] + 1];
      const bool inc_hi0 = (q_bin[0] + 1 == NBINS);
      const bool inc_hi1 = (q_bin[1] + 1 == NBINS);
      const bool inc_hi2 = (q_bin[2] + 1 == NBINS);
      for (int64_t i = 0; i < nb; ++i) {
        const float y = yy[i];
        if (y >= qb_lo0 && (inc_hi0 ? (y <= qb_hi0) : (y < qb_hi0))) q_vals[0].push_back(y);
        if (q_bin[1] != q_bin[0] && y >= qb_lo1 && (inc_hi1 ? (y <= qb_hi1) : (y < qb_hi1))) q_vals[1].push_back(y);
        if (q_bin[2] != q_bin[1] && q_bin[2] != q_bin[0] && y >= qb_lo2 && (inc_hi2 ? (y <= qb_hi2) : (y < qb_hi2))) q_vals[2].push_back(y);
      }
      for (int c = 0; c < 3; ++c) {
        int src = c;
        if (c > 0 && q_bin[c] == q_bin[c - 1]) src = c - 1;
        if (c == 2 && q_bin[2] == q_bin[0]) src = 0;
        auto& v = q_vals[src];
        if (q_off[c] < 0 || static_cast<size_t>(q_off[c]) >= v.size()) { q_ok = false; break; }
        std::nth_element(v.begin(), v.begin() + q_off[c], v.end());
        mu_out[c + 1] = v[static_cast<size_t>(q_off[c])];
      }
    }
    if (!q_ok) {
      std::vector<float> tmp(yy, yy + nb);
      std::nth_element(tmp.begin(), tmp.begin() + idx3[1], tmp.end());
      mu_out[2] = tmp[idx3[1]];
      std::nth_element(tmp.begin(), tmp.begin() + idx3[0], tmp.begin() + idx3[1]);
      mu_out[1] = tmp[idx3[0]];
      std::nth_element(tmp.begin() + idx3[1] + 1, tmp.begin() + idx3[2], tmp.end());
      mu_out[3] = tmp[idx3[2]];
    }
  } else {
    std::vector<float> tmp(yy, yy + nb);
    std::nth_element(tmp.begin(), tmp.begin() + idx3[1], tmp.end());
    mu_out[2] = tmp[idx3[1]];
    std::nth_element(tmp.begin(), tmp.begin() + idx3[0], tmp.begin() + idx3[1]);
    mu_out[1] = tmp[idx3[0]];
    std::nth_element(tmp.begin() + idx3[1] + 1, tmp.begin() + idx3[2], tmp.end());
    mu_out[3] = tmp[idx3[2]];
  }
  if (mu_out[1] == mu_out[2] || mu_out[1] == mu_out[3] || mu_out[2] == mu_out[3]) return -1;

  std::vector<double> bp(static_cast<size_t>(3 * nchunks));
  std::vector<double> bm(static_cast<size_t>(3 * nchunks));
  std::vector<double> bv(static_cast<size_t>(3 * nchunks));
  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  fast19::Post4* paos_dst = nullptr;
  if (write_paos) {
    auto& sp = fast22m::shared_paos_v22();
    bool dummy = false;
    paos_dst = sp.ensure(static_cast<size_t>(nvox), 0, dummy);
  }

  // Single persistent OpenMP region covering iter 0 (hard) + iters 1..18 (AVX-512 CW7 exp)
  // + final direct AoS paos scatter!
  #pragma omp parallel
  {
    const bool fp_env_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();
    // Iteration 0: exact hard assignment chunked reduction
    const float m1_0 = mu_out[1], m2_0 = mu_out[2], m3_0 = mu_out[3];
    #pragma omp for schedule(static)
    for (int64_t b = 0; b < nchunks; ++b) {
      const int64_t lo = b * CHUNK, hi = std::min(nb, lo + CHUNK);
      double lp[3] = {0, 0, 0}, lm[3] = {0, 0, 0}, lv[3] = {0, 0, 0};
      for (int64_t i = lo; i < hi; ++i) {
        const float y = yy[i];
        const float d1 = (y - m1_0) * (y - m1_0), d2 = (y - m2_0) * (y - m2_0), d3 = (y - m3_0) * (y - m3_0);
        int c = 0; float bd = d1;
        if (d2 < bd) { bd = d2; c = 1; }
        if (d3 < bd) { c = 2; }
        lp[c] += 1.0; lm[c] += double(y); lv[c] += double(y * y);
      }
      for (int c = 0; c < 3; ++c) {
        bp[static_cast<size_t>(c * nchunks + b)] = lp[c];
        bm[static_cast<size_t>(c * nchunks + b)] = lm[c];
        bv[static_cast<size_t>(c * nchunks + b)] = lv[c];
      }
    }
    #pragma omp single
    {
      for (int c = 0; c < 3; ++c) {
        double ps = 0, ms = 0, vs = 0;
        for (int64_t b = 0; b < nchunks; ++b) {
          ps += bp[static_cast<size_t>(c * nchunks + b)];
          ms += bm[static_cast<size_t>(c * nchunks + b)];
          vs += bv[static_cast<size_t>(c * nchunks + b)];
        }
        mu_out[c + 1] = static_cast<float>(ms / ps);
        var_out[c + 1] = static_cast<float>(vs / ps - mu_out[c + 1] * mu_out[c + 1]);
        sc[c + 1] = logscale(var_out[c + 1]);
      }
    }

    // Iterations 1..18: exact stock chunked sums using inlined AVX-512 CW7 exp (zero PLT!)
    for (int it = 1; it < 19; ++it) {
      #pragma omp for schedule(static)
      for (int64_t b = 0; b < nchunks; ++b) {
        const int64_t lo = b * CHUNK, hi = std::min(nb, lo + CHUNK);
        fast24m::KmeansChunkV24 chunk;
        int64_t i = lo;
        for (; i + 8 <= hi; i += 8) {
          float p1[8], p2[8], p3[8];
          fast24m::eval_post8_v24(yy + i, mu_out, var_out, sc, fp_env_ok, p1, p2, p3);
          chunk.add8(yy + i, p1, p2, p3, fp_env_ok);
        }
        chunk.finish();
        auto& lp = chunk.lp;
        auto& lm = chunk.lm;
        auto& lv = chunk.lv;
        for (; i < hi; ++i) {
          const float y = yy[i];
          const float v0 = std::exp(-gaussian(y, mu_out[1], var_out[1], sc[1]));
          const float v1 = std::exp(-gaussian(y, mu_out[2], var_out[2], sc[2]));
          const float v2 = std::exp(-gaussian(y, mu_out[3], var_out[3], sc[3]));
          const float s = (v0 + v1) + v2;
          const float ps[3] = {s > 0.0f ? (v0 / s) : v0, s > 0.0f ? (v1 / s) : v1, s > 0.0f ? (v2 / s) : v2};
          for (int c = 0; c < 3; ++c) { const float mv = y * ps[c]; lp[c] += ps[c]; lm[c] += mv; lv[c] += y * mv; }
        }
        for (int c = 0; c < 3; ++c) {
          bp[static_cast<size_t>(c * nchunks + b)] = lp[c];
          bm[static_cast<size_t>(c * nchunks + b)] = lm[c];
          bv[static_cast<size_t>(c * nchunks + b)] = lv[c];
        }
      }
      #pragma omp single
      {
        for (int c = 0; c < 3; ++c) {
          double ps = 0, ms = 0, vs = 0;
          for (int64_t b = 0; b < nchunks; ++b) {
            ps += bp[static_cast<size_t>(c * nchunks + b)];
            ms += bm[static_cast<size_t>(c * nchunks + b)];
            vs += bv[static_cast<size_t>(c * nchunks + b)];
          }
          mu_out[c + 1] = static_cast<float>(ms / ps);
          var_out[c + 1] = static_cast<float>(vs / ps - mu_out[c + 1] * mu_out[c + 1]);
          sc[c + 1] = logscale(var_out[c + 1]);
        }
      }
    }

    // Zero paos/post_f_opt & scatter final posteriors directly inside the SAME OMP team!
    if (paos_dst) {
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < nvox; ++i) paos_dst[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    if (post_f_opt) {
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < 4 * nvox; ++i) post_f_opt[i] = 0.0f;
    }
    #pragma omp for schedule(static)
    for (int64_t k = 0; k < nb; k += 8) {
      if (k + 8 <= nb) {
        float p1[8], p2[8], p3[8];
        fast24m::eval_post8_v24(yy + k, mu_out, var_out, sc, fp_env_ok, p1, p2, p3);
        for (int l = 0; l < 8; ++l) {
          const int64_t idx = fi[k + l];
          if (paos_dst) paos_dst[idx] = {p1[l], p2[l], p3[l], 0.0f};
          if (post_f_opt) {
            post_f_opt[nvox + idx] = p1[l];
            post_f_opt[2 * nvox + idx] = p2[l];
            post_f_opt[3 * nvox + idx] = p3[l];
          }
        }
      } else {
        for (int64_t i = k; i < nb; ++i) {
          const float y = yy[i];
          const float v0 = std::exp(-gaussian(y, mu_out[1], var_out[1], sc[1]));
          const float v1 = std::exp(-gaussian(y, mu_out[2], var_out[2], sc[2]));
          const float v2 = std::exp(-gaussian(y, mu_out[3], var_out[3], sc[3]));
          const float s = (v0 + v1) + v2;
          const float q1 = s > 0.0f ? (v0 / s) : v0;
          const float q2 = s > 0.0f ? (v1 / s) : v1;
          const float q3 = s > 0.0f ? (v2 / s) : v2;
          const int64_t idx = fi[i];
          if (paos_dst) paos_dst[idx] = {q1, q2, q3, 0.0f};
          if (post_f_opt) {
            post_f_opt[nvox + idx] = q1;
            post_f_opt[2 * nvox + idx] = q2;
            post_f_opt[3 * nvox + idx] = q3;
          }
        }
      }
    }
  }
  return 0;
}

}  // extern "C"
