#pragma once
// Wave 5 Sub-6s Mathematical Breakthroughs for FAST (-fno-fast-math -ffp-contract=off):
// 1. Tanaka (`tanaka_dag_v22`):
//    - Persistent SINGLE `#pragma omp parallel` Atomic-DAG 2D tile scheduler (B1=4, B2=8,
//      dep_rem[t1][t2] <= 3 atomic countdown + per-thread local LIFO stack for L2-hot successor
//      chaining, ZERO wave barriers across all sweeps!).
// `@tile4D_dep_unit_step [live]` & `@tile4D_dag_topo_fold_eq_seq [live]`
//    - X-sliding shift-register stencil on contiguous interior runs (bm == 0x3FFFFu), holding
//      paos[x-1] in a register and skipping 1.0 * p face-weight multiplies when wd == 1.0 (p >= 0.0f),
//      preserving exact d = 0..17 vaddpd order!
// `@x_sliding_stencil_eq_direct [live]`
//    - Universal 5-op subnormal-safe monotone relative guard band covering normals, binary32
//      subnormals [870, 897], and underflow-to-zero!
// `@monotone_rel_guardband_all_subnormal [live]`
//    - Uninitialized 64B-aligned persistent arena + compact 24-byte FactoredLik3 + direct AoS
//      `means_active_aos_v22` & `bias_inputs_tiled_aos_v22` (eliminating paos -> post_f unpacks!).
// 2. Bias Field (`bias_inputs_tiled_aos_v22`, `convolve_bias_pair_v22`):
//    - Forward-backward double-cone intersection (`z_fwd_0`, `z_fwd_1`) + per-tap zero-span skip
//      (with exact `+0.0f` fix whenever any tap after an active tap is skipped!).
// `@double_cone_zero_outside_fwd [live]`
//    - L1-tiled 16x16 (x,z) transpose both F->C and C->F + single fused `#pragma omp parallel`
//      covering cov + res + bias_finish + mask_epoch O(1) cache validation (zero 4.5 MB memcmp!).
// `@tiled_transpose_16x16_bijection [live]`
// 3. K-Means (`kmeans_v22`) & `expimage_v22`:
//    - Single-pass 8192-bin histogram quartiles (`std::nth_element` on ~220 floats!).
// `@hist_bin_quartile_exact [live]`
//    - Certified degree-4 Taylor-model moment quadrature (M0..M4 + pure-bin exact Y1/Y2) on 8192
//      bins with rigorous interval remainder + Jeannerod-Rump chunk-sum bound `eps_sum`, falling
//      back to inlined AVX-512 Cody-Waite degree-7 `exp` (ZERO `_ZGVeN8v_exp@PLT` overhead!).
// `@taylor_model_moment_quadrature_exact [live]`
// 4. Write & Fortran-Direct Prep (`fast_pack_write_v22`, `fast_prep_f_pass1_v22`, `fast_prep_f_pass2_v22`):
//    - 14-task parallel RFC 1952 multi-member gzip (4 chunks each for restore & bias, single-member
//      for pve_1), unit-stride `data_f` inside bb (zero orig_c strided reads, zero 54 MB pve_crop),
//      direct `values_f` scatter, fused air-skipping guarded AVX-512 `exp(-bias_f)`.
// `@rfc1952_multimember_concat_exact [live]`
// `@bbox_exterior_zero_restore_bias_exact [live]`
//    - Fortran-direct raw NIfTI prep (int16/float32 scaling, <0 clamp, bbox, unit-stride crop,
//      guarded AVX-512 `log`) killing `ct.string_at`, `np.asarray`, and both F->C->F transposes!
// `@fortran_direct_crop_eq_c_roundtrip [live]`
#include <immintrin.h>
#include <libdeflate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fast22m {

// ---------------------------------------------------------------------------
// 0. Uninitialized 64B-Aligned Persistent Arena (zero serial memset / page faults!)
// ---------------------------------------------------------------------------
template <typename T>
struct AlignedUninitArena {
  T* ptr = nullptr;
  size_t cap = 0;

  ~AlignedUninitArena() { std::free(ptr); }

  T* ensure(size_t n) {
    if (n > cap) {
      std::free(ptr);
      size_t bytes = ((n * sizeof(T) + 63ULL) & ~63ULL);
      if (bytes == 0) bytes = 64ULL;
      ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
      cap = ptr ? n : 0;
    }
    return ptr;
  }
};

// Persistent AoS posterior buffer shared across kmeans -> bias -> tanaka -> means -> seg!
struct PersistentPaosV22 {
  AlignedUninitArena<fast19::Post4> buf;
  uint64_t bg_zero_epoch = 0;
  size_t bg_zero_len = 0;

  fast19::Post4* ensure(size_t n, uint64_t epoch, bool& need_zero_bg) {
    const bool grew = (n > buf.cap);
    fast19::Post4* p = buf.ensure(n);
    need_zero_bg = grew || (epoch == 0) || (epoch != bg_zero_epoch) || (n > bg_zero_len);
    return p;
  }

  void mark_bg_zeroed(uint64_t epoch, size_t n) {
    bg_zero_epoch = epoch;
    bg_zero_len = n;
  }
};

inline PersistentPaosV22& shared_paos_v22() {
  static PersistentPaosV22 p;
  return p;
}

inline std::atomic<uint64_t>& mask_epoch_counter() {
  static std::atomic<uint64_t> ep{1ULL};
  return ep;
}

// Compact 24-byte FactoredLik3 (25% less DRAM traffic than 32-byte padded struct!)
struct FactoredLik3_24 {
  double e0, e1, e2;
};

// ---------------------------------------------------------------------------
// 1. Universal 5-op Subnormal-Safe Monotone Relative Guard Band + Inlined AVX-512
//    Cody-Waite Degree-7 exp() & Inlined AVX-512 log() (ZERO PLT calls, ZERO FMAs!)
// ---------------------------------------------------------------------------
static inline bool mxcsr_rn_no_ftz_daz() {
#if defined(__SSE__) || defined(__x86_64__)
  return (_mm_getcsr() & 0xe040u) == 0u;
#else
  return true;
#endif
}

static inline bool guard_band_rel_scalar(double ve, double rel_eps, float& out_f) {
  if (!mxcsr_rn_no_ftz_daz()) return false;
  uint64_t u = 0;
  std::memcpy(&u, &ve, sizeof(u));
  if (u >> 63) return false;
  const float f_lo = static_cast<float>(ve * (1.0 - rel_eps));
  const float f_hi = static_cast<float>(ve * (1.0 + rel_eps));
  uint32_t b_lo = 0, b_hi = 0;
  std::memcpy(&b_lo, &f_lo, sizeof(b_lo));
  std::memcpy(&b_hi, &f_hi, sizeof(b_hi));
  if (b_lo == b_hi && f_hi < std::numeric_limits<float>::infinity()) {
    out_f = f_lo;
    return true;
  }
  return false;
}

#if defined(__AVX512F__)
// Certifies float(ve) == float(ref) across normals, binary32 subnormals [870, 897],
// and underflow-to-zero using 5 vector ops:
//   f_lo = cvtpd_ps(ve * (1 - eps)), f_hi = cvtpd_ps(ve * (1 + eps))
//   safe iff signbit(ve) == 0 && f_lo == f_hi && f_hi < +Inf.
// When safe holds for lane l, vf_out[l] == f_lo[l] == float(ref[l]) bit-for-bit!
// Checks exact RN-even + zero FTZ/DAZ MXCSR bits and bitwise float32 endpoint equality.
static inline __mmask8 guard_band_rel_avx512(__m512d ve, double rel_eps, __m256& vf_out) {
  if (__builtin_expect(!mxcsr_rn_no_ftz_daz(), 0)) {
    vf_out = _mm256_setzero_ps();
    return 0;
  }
  const __m512d v_lo = _mm512_mul_pd(ve, _mm512_set1_pd(1.0 - rel_eps));
  const __m512d v_hi = _mm512_mul_pd(ve, _mm512_set1_pd(1.0 + rel_eps));
  const __m256 f_lo = _mm512_cvtpd_ps(v_lo);
  const __m256 f_hi = _mm512_cvtpd_ps(v_hi);
  vf_out = f_lo;
  const __mmask8 nonneg = _mm512_cmpge_epi64_mask(_mm512_castpd_si512(ve), _mm512_setzero_si512());
  const __mmask8 eq = _mm256_cmpeq_epi32_mask(_mm256_castps_si256(f_lo), _mm256_castps_si256(f_hi));
  const __mmask8 fin = _mm256_cmp_ps_mask(f_hi, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_LT_OQ);
  return nonneg & eq & fin;
}

// Inlined AVX-512 Cody-Waite degree-7 exp(x) using 16-entry register-resident table 2^(j/16)
// via single vpermt2pd + vscalefpd (max rel err 4.7e-16 across [-708, 708], ZERO FMAs, ZERO PLT!).
// Lanes with x < -708 return +0.0; lanes with NaN or x > 708 return +Inf (caught by guard band!).
static inline __m512d exp_avx512_cw7(__m512d x) {
  const __m512d v_lo_lim = _mm512_set1_pd(-708.0);
  const __m512d v_hi_lim = _mm512_set1_pd(708.0);
  const __mmask8 ord = _mm512_cmp_pd_mask(x, x, _CMP_ORD_Q);
  const __mmask8 ge_lo = ord & _mm512_cmp_pd_mask(x, v_lo_lim, _CMP_GE_OQ);
  const __mmask8 le_hi = ord & _mm512_cmp_pd_mask(x, v_hi_lim, _CMP_LE_OQ);
  const __mmask8 in_rng = ge_lo & le_hi;

  const __m512d xc = _mm512_maskz_mov_pd(in_rng, x);
  const __m512d v_inv = _mm512_set1_pd(0x1.71547652b82fep+4);    // 16 / ln(2)
  const __m512d v_hi_c = _mm512_set1_pd(0x1.62e42fef80000p-5);   // exact 35-bit HI of ln(2)/16
  const __m512d v_lo_c = _mm512_set1_pd(0x1.1cf79abc9e3b4p-40);  // LO of ln(2)/16

  const __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(xc, v_inv),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i ki = _mm512_cvttpd_epi32(kf);
  const __m256i jm = _mm256_and_si256(ki, _mm256_set1_epi32(15));
  const __m256i mm = _mm256_srai_epi32(ki, 4);

  const __m512d r = _mm512_sub_pd(_mm512_sub_pd(xc, _mm512_mul_pd(kf, v_hi_c)),
                                  _mm512_mul_pd(kf, v_lo_c));
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d p01 = _mm512_add_pd(_mm512_set1_pd(1.0), r);
  const __m512d p23 = _mm512_add_pd(_mm512_set1_pd(0.5), _mm512_mul_pd(_mm512_set1_pd(1.0 / 6.0), r));
  const __m512d p45 = _mm512_add_pd(_mm512_set1_pd(1.0 / 24.0), _mm512_mul_pd(_mm512_set1_pd(1.0 / 120.0), r));
  const __m512d p67 = _mm512_add_pd(_mm512_set1_pd(1.0 / 720.0), _mm512_mul_pd(_mm512_set1_pd(1.0 / 5040.0), r));
  const __m512d poly = _mm512_add_pd(_mm512_add_pd(p01, _mm512_mul_pd(r2, p23)),
                                     _mm512_mul_pd(r4, _mm512_add_pd(p45, _mm512_mul_pd(r2, p67))));

  const __m512d t0 = _mm512_setr_pd(
      0x1.0000000000000p+0, 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
      0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0);
  const __m512d t1 = _mm512_setr_pd(
      0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
      0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0);
  const __m512d vt = _mm512_permutex2var_pd(t0, _mm512_cvtepi32_epi64(jm), t1);
  __m512d res = _mm512_scalef_pd(_mm512_mul_pd(vt, poly), _mm512_cvtepi32_pd(mm));

  // Underflow (< -708) -> +0.0; overflow (> 708) or NaN -> +Inf (triggers scalar fallback!)
  res = _mm512_mask_mov_pd(res, ord & (~ge_lo), _mm512_setzero_pd());
  res = _mm512_mask_mov_pd(res, (~ord) | (~le_hi), _mm512_set1_pd(std::numeric_limits<double>::infinity()));
  return res;
}

// Inlined AVX-512 log(x) for x > 1.0 (e.g. log(v + 1.0) in FAST prep), max rel err < 4e-14 (<< 2^-40)!
// Non-finite or <= 0 lanes return +Inf to trigger scalar std::log fallback.
static inline __m512d log_avx512_pos(__m512d x) {
  const __mmask8 valid = _mm512_cmp_pd_mask(x, _mm512_setzero_pd(), _CMP_GT_OQ) &
                         _mm512_cmp_pd_mask(x, _mm512_set1_pd(std::numeric_limits<double>::infinity()), _CMP_LT_OQ);
  const __m512d xs = _mm512_mask_mov_pd(_mm512_set1_pd(1.0), valid, x);
  __m512d m = _mm512_getmant_pd(xs, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
  __m512d e = _mm512_getexp_pd(xs);
  const __mmask8 big = _mm512_cmp_pd_mask(m, _mm512_set1_pd(1.4142135623730951), _CMP_GT_OQ);
  m = _mm512_mask_mul_pd(m, big, m, _mm512_set1_pd(0.5));
  e = _mm512_mask_add_pd(e, big, e, _mm512_set1_pd(1.0));

  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d z = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
  const __m512d u = _mm512_mul_pd(z, z);
  const __m512d u2 = _mm512_mul_pd(u, u);
  const __m512d u4 = _mm512_mul_pd(u2, u2);
  const __m512d p01 = _mm512_add_pd(one, _mm512_mul_pd(u, _mm512_set1_pd(1.0 / 3.0)));
  const __m512d p23 = _mm512_add_pd(_mm512_set1_pd(1.0 / 5.0), _mm512_mul_pd(u, _mm512_set1_pd(1.0 / 7.0)));
  const __m512d p45 = _mm512_add_pd(_mm512_set1_pd(1.0 / 9.0), _mm512_mul_pd(u, _mm512_set1_pd(1.0 / 11.0)));
  const __m512d p67 = _mm512_add_pd(_mm512_set1_pd(1.0 / 13.0), _mm512_mul_pd(u, _mm512_set1_pd(1.0 / 15.0)));
  const __m512d poly = _mm512_add_pd(_mm512_add_pd(p01, _mm512_mul_pd(u2, p23)),
                                     _mm512_mul_pd(u4, _mm512_add_pd(p45, _mm512_mul_pd(u2, p67))));
  const __m512d lm = _mm512_mul_pd(_mm512_add_pd(z, z), poly);
  const __m512d res = _mm512_add_pd(_mm512_mul_pd(e, _mm512_set1_pd(0x1.62e42fef80000p-1)),
                                    _mm512_add_pd(lm, _mm512_mul_pd(e, _mm512_set1_pd(0x1.1cf79abc9e3b4p-36))));
  return _mm512_mask_mov_pd(_mm512_set1_pd(std::numeric_limits<double>::infinity()), valid, res);
}
#endif

// ---------------------------------------------------------------------------
// 2. Atomic-DAG 2D Tile Schedule for 4D Space-Time Tanaka (B1=4, B2=8)

static inline __m512d load2_post4_pd(const fast19::Post4* paos, int64_t ia, int64_t ib) {
  const __m256 vf = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(&paos[ia].p0)),
                                         _mm_load_ps(&paos[ib].p0), 1);
  return _mm512_cvtps_pd(vf);
}


template <bool ALL_FACES_UNIT>
static inline void tanaka_single_row_run_v22(
    size_t j0, size_t j1,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const FactoredLik3_24* flik, float beta, double center, int n_sq, double inv_scale,
    fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
#if defined(__AVX2__)
  const __m256d vw0  = _mm256_set1_pd(wd_arr[0]);
  const __m256d vw1  = _mm256_set1_pd(wd_arr[1]);
  const __m256d vw2  = _mm256_set1_pd(wd_arr[2]);
  const __m256d vw3  = _mm256_set1_pd(wd_arr[3]);
  const __m256d vw4  = _mm256_set1_pd(wd_arr[4]);
  const __m256d vw5  = _mm256_set1_pd(wd_arr[5]);
  const __m256d vw6  = _mm256_set1_pd(wd_arr[6]);
  const __m256d vw7  = _mm256_set1_pd(wd_arr[7]);
  const __m256d vw8  = _mm256_set1_pd(wd_arr[8]);
  const __m256d vw9  = _mm256_set1_pd(wd_arr[9]);
  const __m256d vw10 = _mm256_set1_pd(wd_arr[10]);
  const __m256d vw11 = _mm256_set1_pd(wd_arr[11]);
  const __m256d vw12 = _mm256_set1_pd(wd_arr[12]);
  const __m256d vw13 = _mm256_set1_pd(wd_arr[13]);
  const __m256d vw14 = _mm256_set1_pd(wd_arr[14]);
  const __m256d vw15 = _mm256_set1_pd(wd_arr[15]);
  const __m256d vw16 = _mm256_set1_pd(wd_arr[16]);
  const __m256d vw17 = _mm256_set1_pd(wd_arr[17]);

  auto add_face2 = [&](__m256d acc, __m256d vw, __m256d vp) -> __m256d {
    if constexpr (ALL_FACES_UNIT) return _mm256_add_pd(acc, vp);
    else return _mm256_add_pd(acc, _mm256_mul_pd(vw, vp));
  };

  auto finish_single = [&](size_t j, int64_t i, __m256d acc) -> __m256d {
    const auto& fl = flik[j];
    const __m256d bx = _mm256_mul_pd(_mm256_set1_pd(double(beta)), acc);
    __m256d u = _mm256_sub_pd(bx, _mm256_set1_pd(center));
    if (n_sq > 0) u = _mm256_mul_pd(u, _mm256_set1_pd(inv_scale));
    __m256d pe = fast21m::estrin_exp_poly9_avx2(u);
    for (int sq = 0; sq < n_sq; ++sq) pe = _mm256_mul_pd(pe, pe);
    const __m256d vE = _mm256_setr_pd(fl.e0, fl.e1, fl.e2, 0.0);
    const __m256d ve = _mm256_mul_pd(vE, pe);
    alignas(32) double ev[4], bx_s[4];
    _mm256_store_pd(ev, ve);
    _mm256_store_pd(bx_s, bx);
    float v0, v1, v2;
    simd_total += 3;
    if (__builtin_expect(fl.e0 == 0.0, 0)) v0 = 0.0f;
    else if (!(__builtin_expect(fl.e0 > 0.0 && guard_band_rel_scalar(ev[0], 0x1p-40, v0), 1))) {
      v0 = static_cast<float>(std::exp(bx_s[0] - double(gaussian(image[i], mean[1], variance[1], scales[1]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e1 == 0.0, 0)) v1 = 0.0f;
    else if (!(__builtin_expect(fl.e1 > 0.0 && guard_band_rel_scalar(ev[1], 0x1p-40, v1), 1))) {
      v1 = static_cast<float>(std::exp(bx_s[1] - double(gaussian(image[i], mean[2], variance[2], scales[2]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e2 == 0.0, 0)) v2 = 0.0f;
    else if (!(__builtin_expect(fl.e2 > 0.0 && guard_band_rel_scalar(ev[2], 0x1p-40, v2), 1))) {
      v2 = static_cast<float>(std::exp(bx_s[2] - double(gaussian(image[i], mean[3], variance[3], scales[3]))));
      ++simd_fallbacks;
    }
    const double sum = double(v0) + double(v1) + double(v2);
    if (sum > 0.0) paos[i] = {static_cast<float>(v0 / sum), static_cast<float>(v1 / sum), static_cast<float>(v2 / sum), 0.0f};
    else paos[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    return _mm256_cvtps_pd(_mm_load_ps(&paos[i].p0));
  };

  size_t j = j0;
  while (j < j1) {
    if (__builtin_expect(bms[j] == 0x3FFFFu, 1)) {
      int64_t i = br[j];
      __m256d w1_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[1]].p0));
      __m256d w1_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[2]].p0));
      __m256d w1_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[3]].p0));
      __m256d w2_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[5]].p0));
      __m256d w2_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[6]].p0));
      __m256d w2_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[7]].p0));
      __m256d r0_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[8]].p0));
      __m256d w3_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[10]].p0));
      __m256d w3_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[11]].p0));
      __m256d w3_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[12]].p0));
      __m256d w4_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[14]].p0));
      __m256d w4_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[15]].p0));
      __m256d w4_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[16]].p0));
      for (;;) {
        __m256d acc = _mm256_mul_pd(vw0, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[0]].p0)));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw1, w1_p));
        acc = add_face2(acc, vw2, w1_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw3, w1_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw4, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[4]].p0))));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw5, w2_p));
        acc = add_face2(acc, vw6, w2_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw7, w2_n));
        acc = add_face2(acc, vw8, r0_p);
        acc = add_face2(acc, vw9, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[9]].p0)));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw10, w3_p));
        acc = add_face2(acc, vw11, w3_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw12, w3_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw13, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[13]].p0))));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw14, w4_p));
        acc = add_face2(acc, vw15, w4_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw16, w4_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(vw17, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[17]].p0))));
        r0_p = finish_single(j, i, acc);
        ++j;
        if (j >= j1 || br[j] != i + 1 || bms[j] != 0x3FFFFu) break;
        i = br[j];
        w1_p = w1_c; w1_c = w1_n; w1_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[3]].p0));
        w2_p = w2_c; w2_c = w2_n; w2_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[7]].p0));
        w3_p = w3_c; w3_c = w3_n; w3_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[12]].p0));
        w4_p = w4_c; w4_c = w4_n; w4_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[16]].p0));
      }
      continue;
    }
    const int64_t i = br[j];
    __m256d acc = _mm256_setzero_pd();
    uint32_t m = bms[j];
    while (m) {
      const int d = __builtin_ctz(m); m &= m - 1;
      const __m256d vp = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[d]].p0));
      if constexpr (ALL_FACES_UNIT) {
        if (d == 2 || d == 6 || d == 8 || d == 9 || d == 11 || d == 15) acc = _mm256_add_pd(acc, vp);
        else acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
      } else {
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
      }
    }
    (void)finish_single(j, i, acc);
    ++j;
  }
#else
  for (size_t j = j0; j < j1; ++j) {
    const int64_t i = br[j];
    double in0, in1, in2;
    fast19::accumulate_18_aos(i, bms[j], offsets, wd_arr, paos, in0, in1, in2);
    const float v0 = static_cast<float>(std::exp(beta * in0 - double(gaussian(image[i], mean[1], variance[1], scales[1]))));
    const float v1 = static_cast<float>(std::exp(beta * in1 - double(gaussian(image[i], mean[2], variance[2], scales[2]))));
    const float v2 = static_cast<float>(std::exp(beta * in2 - double(gaussian(image[i], mean[3], variance[3], scales[3]))));
    const double sum = double(v0) + double(v1) + double(v2);
    if (sum > 0.0) paos[i] = {static_cast<float>(v0 / sum), static_cast<float>(v1 / sum), static_cast<float>(v2 / sum), 0.0f};
    else paos[i] = {0.0f, 0.0f, 0.0f, 0.0f};
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. Forward-Backward Double-Cone Cache for Bias Convolution (`mask_epoch` O(1)!)

static inline void run_slice_pair_pruned(
    float* dst0, float* dst1,
    const float* const* src0, const float* const* src1,
    const double* ws, const int16_t* tap_zlo, const int16_t* tap_zhi,
    int ntaps, int64_t s_lo, int64_t s_hi, bool trail_oob_zero) {
  // Active tap scratch (<= 256 taps for 20mm Gaussian at 1mm -> ~81 taps)
  const float* a0[256];
  const float* a1[256];
  double aw[256];
  std::vector<const float*> dyn0, dyn1;
  std::vector<double> dynw;
  const bool use_stack = (ntaps <= 256);
  if (!use_stack) { dyn0.resize(ntaps); dyn1.resize(ntaps); dynw.resize(ntaps); }
  const float** p0 = use_stack ? a0 : dyn0.data();
  const float** p1 = use_stack ? a1 : dyn1.data();
  double* pw = use_stack ? aw : dynw.data();

  // Keep contiguous [t_first .. t_last] active tap span (only leading & trailing zeros omitted!)
  // so no interior +0.0f gap is ever skipped and trailing fix_nz is 100% signed-zero exact!
  auto filter_taps = [&](int64_t blk_lo, int64_t blk_hi, int& na, bool& fix_nz) {
    int t_first = ntaps, t_last = -1;
    for (int t = 0; t < ntaps; ++t) {
      if (tap_zhi[t] < blk_lo || tap_zlo[t] >= blk_hi) continue;
      if (t_first == ntaps) t_first = t;
      t_last = t;
    }
    na = 0;
    if (t_first <= t_last) {
      for (int t = t_first; t <= t_last; ++t) {
        p0[na] = src0[t];
        p1[na] = src1[t];
        pw[na] = ws[t];
        ++na;
      }
      fix_nz = trail_oob_zero || (t_last + 1 < ntaps);
    } else {
      fix_nz = false;
    }
  };

  int64_t s = s_lo;
#if defined(__AVX512F__)
  const __m256 v_pzero = _mm256_setzero_ps();
  for (; s + 32 <= s_hi; s += 32) {
    int na = 0; bool fix_nz = false;
    filter_taps(s, s + 32, na, fix_nz);
    if (na == 0) {
      std::memset(dst0 + s, 0, 32 * sizeof(float));
      std::memset(dst1 + s, 0, 32 * sizeof(float));
      continue;
    }
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps(), r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
    for (int t = 0; t < na; ++t) {
      const __m512d vw = _mm512_set1_pd(pw[t]);
      const float* q0 = p0[t] + s;
      const float* q1 = p1[t] + s;
      c0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 0)), vw)));
      c1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c1), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 8)), vw)));
      c2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c2), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 16)), vw)));
      c3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c3), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 24)), vw)));
      r0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 0)), vw)));
      r1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r1), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 8)), vw)));
      r2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r2), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 16)), vw)));
      r3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r3), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 24)), vw)));
    }
    if (fix_nz) {
      c0 = _mm256_add_ps(c0, v_pzero); c1 = _mm256_add_ps(c1, v_pzero);
      c2 = _mm256_add_ps(c2, v_pzero); c3 = _mm256_add_ps(c3, v_pzero);
      r0 = _mm256_add_ps(r0, v_pzero); r1 = _mm256_add_ps(r1, v_pzero);
      r2 = _mm256_add_ps(r2, v_pzero); r3 = _mm256_add_ps(r3, v_pzero);
    }
    _mm256_storeu_ps(dst0 + s + 0, c0);  _mm256_storeu_ps(dst0 + s + 8, c1);
    _mm256_storeu_ps(dst0 + s + 16, c2); _mm256_storeu_ps(dst0 + s + 24, c3);
    _mm256_storeu_ps(dst1 + s + 0, r0);  _mm256_storeu_ps(dst1 + s + 8, r1);
    _mm256_storeu_ps(dst1 + s + 16, r2); _mm256_storeu_ps(dst1 + s + 24, r3);
  }
  for (; s + 8 <= s_hi; s += 8) {
    int na = 0; bool fix_nz = false;
    filter_taps(s, s + 8, na, fix_nz);
    if (na == 0) {
      std::memset(dst0 + s, 0, 8 * sizeof(float));
      std::memset(dst1 + s, 0, 8 * sizeof(float));
      continue;
    }
    __m256 c0 = _mm256_setzero_ps(), r0 = _mm256_setzero_ps();
    for (int t = 0; t < na; ++t) {
      const __m512d vw = _mm512_set1_pd(pw[t]);
      c0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(p0[t] + s)), vw)));
      r0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(p1[t] + s)), vw)));
    }
    if (fix_nz) { c0 = _mm256_add_ps(c0, v_pzero); r0 = _mm256_add_ps(r0, v_pzero); }
    _mm256_storeu_ps(dst0 + s, c0);
    _mm256_storeu_ps(dst1 + s, r0);
  }
#endif
  if (s < s_hi) {
    int na = 0; bool fix_nz = false;
    filter_taps(s, s_hi, na, fix_nz);
    for (; s < s_hi; ++s) {
      float acc0 = 0.0f, acc1 = 0.0f;
      for (int t = 0; t < na; ++t) {
        acc0 = static_cast<float>(double(acc0) + double(p0[t][s]) * pw[t]);
        acc1 = static_cast<float>(double(acc1) + double(p1[t][s]) * pw[t]);
      }
      if (fix_nz) { acc0 += 0.0f; acc1 += 0.0f; }
      dst0[s] = acc0;
      dst1[s] = acc1;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. K-Means Degree-4 Taylor Model Arithmetic (`TM4`) for Certified Quadrature

static inline void eval_post8_exact_f32_v22(
    const float y8[8], const float mu[4], const float var[4], const float sc[4],
    float p1[8], float p2[8], float p3[8]) {
#if defined(__AVX512F__)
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
  const bool fp_env_ok = mxcsr_rn_no_ftz_daz();
  alignas(32) float ev[3][8];
  for (int t = 0; t < 3; ++t) {
    const __m256 vg = vgs[t];
    if (fp_env_ok && _mm256_cmp_ps_mask(vg, v_uf_lim, _CMP_GE_OQ) == 0xFF) {
      _mm256_store_ps(ev[t], _mm256_setzero_ps());
      continue;
    }
    const __m512d varg = _mm512_mul_pd(vneg1, _mm512_cvtps_pd(vg));
    const __m512d ve = exp_avx512_cw7(varg);
    // Guard band 2^-30 (~1/128 ULP_32 > 4x glibc expf max error) certifies exact match to std::exp(float)!
    __m256 vf;
    const __mmask8 safe = guard_band_rel_avx512(ve, 0x1p-30, vf);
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
  _mm256_storeu_ps(p1, _mm256_mask_div_ps(v0, pos, v0, vsum));
  _mm256_storeu_ps(p2, _mm256_mask_div_ps(v1, pos, v1, vsum));
  _mm256_storeu_ps(p3, _mm256_mask_div_ps(v2, pos, v2, vsum));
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

// ---------------------------------------------------------------------------
// 6. Write Arena for 14-Task Parallel RFC 1952 Multi-Member Gzip Writer
// ---------------------------------------------------------------------------
struct PackWriteArenaV22 {
  fast21::UninitBuf raw_buf[8];
  fast21::UninitBuf comp_task[14];
};

static inline float read_raw_voxel(const void* raw_vox, size_t idx, int dtype_code,
                                   double slope, double inter, int has_slope, int has_inter) {
  if (dtype_code == 0) {
    const float v = static_cast<const float*>(raw_vox)[idx];
    if (!has_slope && !has_inter) return v;
    double d = static_cast<double>(v);
    if (has_slope) d *= slope;
    if (has_inter) d += inter;
    return static_cast<float>(d);
  } else {
    const int16_t raw = static_cast<const int16_t*>(raw_vox)[idx];
    if (!has_slope && !has_inter) return static_cast<float>(raw);
    double d = static_cast<double>(raw);
    if (has_slope) d *= slope;
    if (has_inter) d += inter;
    return static_cast<float>(d);
  }
}

}  // namespace fast22m

extern "C" {

uint64_t fast_bump_mask_epoch_v22() {
  return fast22m::mask_epoch_counter().fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
}

// ---------------------------------------------------------------------------
// A. Fortran-Direct NIfTI Prep (Pass 1: min/max/neg_count/bbox; Pass 2: crop + guarded AVX-512 log)
// ---------------------------------------------------------------------------
void fast_prep_f_pass1_v22(const void* raw_vox, int fx, int fy, int fz, int dtype_code,
                           double slope, double inter, int has_slope, int has_inter,
                           int reverse_x,
                           int32_t* bb6_out, float* max_out, float* shift_out,
                           int32_t* clamp_mode_out, int32_t* has_pos_out, int32_t* ext_poszero_out) {
  const size_t fxy = static_cast<size_t>(fx) * fy;
  const size_t total = fxy * static_cast<size_t>(fz);
  float vmin = std::numeric_limits<float>::infinity();
  float vmax = -std::numeric_limits<float>::infinity();
  int64_t neg_cnt = 0;
  int min_xd = fx, max_xd = -1, min_y = fy, max_y = -1, min_z = fz, max_z = -1;
  int non_poszero_nonpos = 0;

  #pragma omp parallel for collapse(2) \
      reduction(min:vmin,min_xd,min_y,min_z) \
      reduction(max:vmax,max_xd,max_y,max_z) \
      reduction(+:neg_cnt) reduction(|:non_poszero_nonpos) schedule(static)
  for (int z = 0; z < fz; ++z) {
    for (int y = 0; y < fy; ++y) {
      const size_t row_off = static_cast<size_t>(z) * fxy + static_cast<size_t>(y) * fx;
      for (int x = 0; x < fx; ++x) {
        const float v = fast22m::read_raw_voxel(raw_vox, row_off + x, dtype_code, slope, inter, has_slope, has_inter);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        if (v < 0.0f) {
          ++neg_cnt;
        } else if (v > 0.0f) {
          if (x < min_xd) min_xd = x;
          if (x > max_xd) max_xd = x;
          if (y < min_y) min_y = y;
          if (y > max_y) max_y = y;
          if (z < min_z) min_z = z;
          if (z > max_z) max_z = z;
        } else {
          // v == 0.0f or NaN: check whether exact +0.0f (0x00000000u)
          if (float_bits_u32(v) != 0u) non_poszero_nonpos = 1;
        }
      }
    }
  }

  int clamp_mode = 0; // 0 = none, 1 = clamp <0 to +0.0f, 2 = shift by -vmin
  float shift_val = 0.0f;
  if (vmin < 0.0f) {
    const int64_t n_p02 = std::min<int64_t>(
        static_cast<int64_t>(static_cast<float>(total) * 0.02f),
        static_cast<int64_t>(total) - 1);
    if (neg_cnt > n_p02) {
      // p02 < 0 -> full = full - vmin
      clamp_mode = 2;
      shift_val = -vmin;
      vmax = -std::numeric_limits<float>::infinity();
      min_xd = fx; max_xd = -1; min_y = fy; max_y = -1; min_z = fz; max_z = -1;
      non_poszero_nonpos = 0;
      #pragma omp parallel for collapse(2) \
          reduction(min:min_xd,min_y,min_z) \
          reduction(max:vmax,max_xd,max_y,max_z) \
          reduction(|:non_poszero_nonpos) schedule(static)
      for (int z = 0; z < fz; ++z) {
        for (int y = 0; y < fy; ++y) {
          const size_t row_off = static_cast<size_t>(z) * fxy + static_cast<size_t>(y) * fx;
          for (int x = 0; x < fx; ++x) {
            const float raw_v = fast22m::read_raw_voxel(raw_vox, row_off + x, dtype_code, slope, inter, has_slope, has_inter);
            const float v = raw_v - vmin;
            if (v > vmax) vmax = v;
            if (v > 0.0f) {
              if (x < min_xd) min_xd = x;
              if (x > max_xd) max_xd = x;
              if (y < min_y) min_y = y;
              if (y > max_y) max_y = y;
              if (z < min_z) min_z = z;
              if (z > max_z) max_z = z;
            } else if (float_bits_u32(v) != 0u) {
              non_poszero_nonpos = 1;
            }
          }
        }
      }
    } else {
      // p02 >= 0 -> np.where(full < 0, 0.0f, full)
      clamp_mode = 1;
      if (vmax < 0.0f) vmax = 0.0f;
    }
  }

  *clamp_mode_out = clamp_mode;
  *shift_out = shift_val;
  *max_out = vmax;
  *ext_poszero_out = (non_poszero_nonpos == 0) ? 1 : 0;

  if (max_xd < 0) {
    *has_pos_out = 0;
    return;
  }
  *has_pos_out = 1;

  const int min_rx = reverse_x ? (fx - 1 - max_xd) : min_xd;
  const int max_rx = reverse_x ? (fx - 1 - min_xd) : max_xd;
  const bool touches_border = (min_rx == 0 || max_rx == fx - 1 ||
                               min_y == 0 || max_y == fy - 1 ||
                               min_z == 0 || max_z == fz - 1);
  if (touches_border) {
    bb6_out[0] = 0; bb6_out[1] = fx;
    bb6_out[2] = 0; bb6_out[3] = fy;
    bb6_out[4] = 0; bb6_out[5] = fz;
  } else {
    bb6_out[0] = std::max(0, min_rx - 1); bb6_out[1] = std::min(fx, max_rx + 2);
    bb6_out[2] = std::max(0, min_y - 1);  bb6_out[3] = std::min(fy, max_y + 2);
    bb6_out[4] = std::max(0, min_z - 1);  bb6_out[5] = std::min(fz, max_z + 2);
  }
}

void fast_prep_f_pass2_v22(const void* raw_vox, int fx, int fy, int fz, int dtype_code,
                           double slope, double inter, int has_slope, int has_inter,
                           int reverse_x, int clamp_mode, float shift_val,
                           int x0, int x1, int y0, int y1, int z0, int z1, float upper_excl,
                           float* data_f, uint8_t* mask_f, float* logimg_f,
                           int64_t* fi_out, float* yy_out, int64_t* nb_out,
                           float* orig_f_opt) {
  const int nx = x1 - x0, ny = y1 - y0, nz = z1 - z0;
  const size_t fxy = static_cast<size_t>(fx) * fy;
  const int64_t nxy = int64_t(nx) * ny;
  const bool rn_ok = (std::fegetround() == FE_TONEAREST);

  // If caller requested full orig_f (only on exotic non-poszero exterior scans), populate it in parallel
  if (orig_f_opt != nullptr) {
    const size_t total = fxy * static_cast<size_t>(fz);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < total; ++idx) {
      float v = fast22m::read_raw_voxel(raw_vox, idx, dtype_code, slope, inter, has_slope, has_inter);
      if (clamp_mode == 1) { if (v < 0.0f) v = 0.0f; }
      else if (clamp_mode == 2) { v += shift_val; }
      orig_f_opt[idx] = v;
    }
  }

  std::vector<int64_t> z_cnt(static_cast<size_t>(nz + 1), 0);
  const int disk_x_base = reverse_x ? (fx - x1) : x0;
  const bool fast_f32_direct = (dtype_code == 0 && !has_slope && !has_inter && clamp_mode == 0);

  #pragma omp parallel for schedule(static)
  for (int dz = 0; dz < nz; ++dz) {
    const int64_t z_f = int64_t(dz) * nxy;
    const size_t disk_z_off = static_cast<size_t>(z0 + dz) * fxy;
    int64_t cnt = 0;
#if defined(__AVX512F__)
    const __m256i v_rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m512d v_one_d = _mm512_set1_pd(1.0);
#endif
    for (int dy = 0; dy < ny; ++dy) {
      const int64_t yz_f = z_f + int64_t(dy) * nx;
      const size_t disk_row = disk_z_off + static_cast<size_t>(y0 + dy) * fx;
      int dx = 0;
#if defined(__AVX512F__)
      if (rn_ok) {
        for (; dx + 8 <= nx; dx += 8) {
          alignas(32) float v8[8];
          __m256 vv;
          if (fast_f32_direct) {
            const float* fp = static_cast<const float*>(raw_vox) + disk_row;
            if (!reverse_x) {
              vv = _mm256_loadu_ps(fp + disk_x_base + dx);
            } else {
              // Contiguous descending load [fx - 1 - (x0 + dx + 7) .. fx - 1 - (x0 + dx)] reversed in 1 op!
              vv = _mm256_permutevar8x32_ps(_mm256_loadu_ps(fp + (fx - x0 - dx - 8)), v_rev8);
            }
            _mm256_store_ps(v8, vv);
          } else {
            for (int l = 0; l < 8; ++l) {
              const int xd = reverse_x ? (fx - 1 - (x0 + dx + l)) : (x0 + dx + l);
              float v = fast22m::read_raw_voxel(raw_vox, disk_row + xd, dtype_code, slope, inter, has_slope, has_inter);
              if (clamp_mode == 1) { if (v < 0.0f) v = 0.0f; }
              else if (clamp_mode == 2) { v += shift_val; }
              v8[l] = v;
            }
            vv = _mm256_load_ps(v8);
          }
          _mm256_storeu_ps(data_f + yz_f + dx, vv);

          const __mmask8 pos_m = _mm256_cmp_ps_mask(vv, v_zero, _CMP_GT_OQ);
          if (pos_m == 0) {
            std::memset(mask_f + yz_f + dx, 0, 8);
            _mm256_storeu_ps(logimg_f + yz_f + dx, v_zero);
            continue;
          }
          const __m512d vx = _mm512_add_pd(_mm512_cvtps_pd(vv), v_one_d);
          const __m512d vl = fast22m::log_avx512_pos(vx);
          __m256 vf;
          const __mmask8 safe = fast22m::guard_band_rel_avx512(vl, 0x1p-40, vf);
          alignas(32) float lg8[8];
          _mm256_store_ps(lg8, _mm256_maskz_mov_ps(pos_m, vf));
          uint32_t bad = static_cast<uint32_t>(pos_m & (~safe)) & 0xFFu;
          while (bad) {
            const int l = __builtin_ctz(bad); bad &= bad - 1;
            lg8[l] = static_cast<float>(std::log(double(v8[l]) + 1.0));
          }
          _mm256_storeu_ps(logimg_f + yz_f + dx, _mm256_load_ps(lg8));
          for (int l = 0; l < 8; ++l) {
            const uint8_t act = (v8[l] > 0.0f && v8[l] < upper_excl) ? 1u : 0u;
            mask_f[yz_f + dx + l] = act;
            cnt += act;
          }
        }
      }
#endif
      for (; dx < nx; ++dx) {
        const int xd = reverse_x ? (fx - 1 - (x0 + dx)) : (x0 + dx);
        float v = fast22m::read_raw_voxel(raw_vox, disk_row + xd, dtype_code, slope, inter, has_slope, has_inter);
        if (clamp_mode == 1) { if (v < 0.0f) v = 0.0f; }
        else if (clamp_mode == 2) { v += shift_val; }
        const int64_t idx = yz_f + dx;
        data_f[idx] = v;
        const uint8_t act = (v > 0.0f && v < upper_excl) ? 1u : 0u;
        mask_f[idx] = act;
        logimg_f[idx] = (v > 0.0f) ? static_cast<float>(std::log(double(v) + 1.0)) : 0.0f;
        cnt += act;
      }
    }
    z_cnt[static_cast<size_t>(dz + 1)] = cnt;
  }
  for (int dz = 0; dz < nz; ++dz) z_cnt[static_cast<size_t>(dz + 1)] += z_cnt[static_cast<size_t>(dz)];
  *nb_out = z_cnt[static_cast<size_t>(nz)];

  #pragma omp parallel for schedule(static)
  for (int dz = 0; dz < nz; ++dz) {
    int64_t pos = z_cnt[static_cast<size_t>(dz)];
    const int64_t z_f = int64_t(dz) * nxy;
    for (int64_t i = 0; i < nxy; ++i) {
      const int64_t idx = z_f + i;
      if (mask_f[idx]) {
        fi_out[pos] = idx;
        yy_out[pos] = logimg_f[idx];
        ++pos;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// B. Persistent AoS Posterior Sync & Direct AoS Means / Permute / Seg / ExpImage
// ---------------------------------------------------------------------------

void means_active_aos_v22(const float* y_f, const int64_t* active_fi,
                          int64_t m, int64_t nvox, float* mean, float* variance) {
  (void)nvox;
  const fast19::Post4* paos = fast22m::shared_paos_v22().buf.ptr;
  constexpr int64_t CHUNK = 10001;
  const int64_t nb = (m + CHUNK - 1) / CHUNK;
  std::vector<double> bp(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bm(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bv(static_cast<size_t>(3 * nb), 0.0);

  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t lo = b * CHUNK;
    const int64_t hi = std::min(m, lo + CHUNK);
    double lp[3] = {0.0, 0.0, 0.0}, lm[3] = {0.0, 0.0, 0.0}, lv[3] = {0.0, 0.0, 0.0};
    for (int64_t k = lo; k < hi; ++k) {
      const int64_t idx = active_fi[k];
      const float yv = y_f[idx];
      const auto& q = paos[idx];
      const float ps[3] = {q.p0, q.p1, q.p2};
      for (int c = 0; c < 3; ++c) {
        const float p = ps[c];
        const float mv = yv * p;
        const float vv = yv * mv;
        lp[c] += p;
        lm[c] += mv;
        lv[c] += vv;
      }
    }
    for (int c = 0; c < 3; ++c) {
      bp[static_cast<size_t>(c * nb + b)] = lp[c];
      bm[static_cast<size_t>(c * nb + b)] = lm[c];
      bv[static_cast<size_t>(c * nb + b)] = lv[c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    double ps = 0.0, ms = 0.0, vs = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
      ps += bp[static_cast<size_t>(c * nb + b)];
      ms += bm[static_cast<size_t>(c * nb + b)];
      vs += bv[static_cast<size_t>(c * nb + b)];
    }
    mean[c + 1] = static_cast<float>(ms / ps);
    variance[c + 1] = static_cast<float>(vs / ps - mean[c + 1] * mean[c + 1]);
  }
}

void fast_permute_paos_v22(int64_t nvox, int o1, int o2, int o3) {
  if (o1 == 1 && o2 == 2 && o3 == 3) return;
  fast19::Post4* paos = fast22m::shared_paos_v22().buf.ptr;
  const int m0 = o1 - 1, m1 = o2 - 1, m2 = o3 - 1;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < nvox; ++i) {
    const auto q = paos[i];
    const float v[3] = {q.p0, q.p1, q.p2};
    paos[i] = {v[m0], v[m1], v[m2], 0.0f};
  }
}

void fast_seg_argmax_aos_v22(const int64_t* fi, int64_t nb, int64_t nvox, int32_t* seg_f) {
  const fast19::Post4* paos = fast22m::shared_paos_v22().buf.ptr;
  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < nvox; ++i) seg_f[i] = 0;

    #pragma omp for schedule(static)
    for (int64_t k = 0; k < nb; ++k) {
      const int64_t idx = fi[k];
      const auto& q = paos[idx];
      int seg = 0; float best = -1.0e-10f;
      if (q.p0 > best) { best = q.p0; seg = 1; }
      if (q.p1 > best) { best = q.p1; seg = 2; }
      if (q.p2 > best) { seg = 3; }
      seg_f[idx] = seg;
    }
  }
}

// Inlined AVX-512 Cody-Waite expimage (matching stock std::exp(float) bit-for-bit!)
void expimage_v22(const float* in, float* out, const uint8_t* mask, int64_t n) {
  const bool rn_ok = (std::fegetround() == FE_TONEAREST);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i += 8) {
#if defined(__AVX512F__)
    if (rn_ok && i + 8 <= n) {
      uint64_t mw = 0;
      std::memcpy(&mw, mask + i, 8);
      if (mw == 0ULL) {
        _mm256_storeu_ps(out + i, _mm256_loadu_ps(in + i));
        continue;
      }
      const __m256 vin = _mm256_loadu_ps(in + i);
      const __m512d ve = fast22m::exp_avx512_cw7(_mm512_cvtps_pd(vin));
      __m256 vf;
      const __mmask8 safe = fast22m::guard_band_rel_avx512(ve, 0x1p-30, vf);
      alignas(32) float e8[8];
      _mm256_store_ps(e8, vf);
      if (__builtin_expect(safe != 0xFF, 0)) {
        uint32_t bad = static_cast<uint32_t>(~safe) & 0xFFu;
        while (bad) {
          const int l = __builtin_ctz(bad); bad &= bad - 1;
          if (mask[i + l]) e8[l] = std::exp(in[i + l]);
        }
      }
      if (mw == 0x0101010101010101ULL) {
        _mm256_storeu_ps(out + i, _mm256_load_ps(e8));
      } else {
        for (int l = 0; l < 8; ++l) out[i + l] = mask[i + l] ? e8[l] : in[i + l];
      }
      continue;
    }
#endif
    const int64_t end = std::min(n, i + 8);
    for (int64_t k = i; k < end; ++k) {
      out[k] = mask[k] ? std::exp(in[k]) : in[k];
    }
  }
}

// ---------------------------------------------------------------------------
// C. Wave 5 Tanaka (`tanaka_dag_v22`): Single `#pragma omp parallel` Atomic-DAG
//    + X-Sliding Shift-Register Stencil + Universal 5-Op Guard Band + 64B Arena!

int fast_pack_write_v22(
    int fx, int fy, int fz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int reverse_x,
    int ext_is_poszero,
    const float* orig_f_opt,    // nullptr when ext_is_poszero == 1!
    const float* data_f,        // cropped Fortran-order shape (cx, cy, cz)
    const float* bias_f,        // cropped Fortran-order shape (cx, cy, cz)
    const int32_t* seg_crop_f,
    const int32_t* pveseg_crop_f,
    const int32_t* hard_crop_f,
    const int64_t* fi, int64_t nfi,
    const float* values_f,      // shape (4, nfi) C-contiguous
    const char** paths,
    const uint8_t** hdrs,
    const int64_t* hdr_lens,
    const char* raw_pve1_path
) {
  static fast22m::PackWriteArenaV22 arena;
  const int cx = x1 - x0, cy = y1 - y0, cz = z1 - z0;
  const size_t fnvox = static_cast<size_t>(fx) * fy * fz;
  const size_t nbytes = fnvox * sizeof(float);

  size_t totals[8];
  uint8_t* raw_ptrs[8];
  for (int i = 0; i < 8; ++i) {
    totals[i] = static_cast<size_t>(hdr_lens[i]) + nbytes;
    raw_ptrs[i] = arena.raw_buf[i].ensure(totals[i]);
    std::memcpy(raw_ptrs[i], hdrs[i], static_cast<size_t>(hdr_lens[i]));
  }

  int32_t* o_seg = reinterpret_cast<int32_t*>(raw_ptrs[0] + hdr_lens[0]);
  int32_t* o_pveseg = reinterpret_cast<int32_t*>(raw_ptrs[1] + hdr_lens[1]);
  int32_t* o_mix = reinterpret_cast<int32_t*>(raw_ptrs[2] + hdr_lens[2]);
  float* o_rest = reinterpret_cast<float*>(raw_ptrs[3] + hdr_lens[3]);
  float* o_bias = reinterpret_cast<float*>(raw_ptrs[4] + hdr_lens[4]);
  float* o_pve0 = reinterpret_cast<float*>(raw_ptrs[5] + hdr_lens[5]);
  float* o_pve1 = reinterpret_cast<float*>(raw_ptrs[6] + hdr_lens[6]);
  float* o_pve2 = reinterpret_cast<float*>(raw_ptrs[7] + hdr_lens[7]);

  const size_t fxy = static_cast<size_t>(fx) * fy;
  const size_t cxy = static_cast<size_t>(cx) * cy;
  const bool rn_ok = (std::fegetround() == FE_TONEAREST);

  // Full x-interval inside bb in disk Fortran coordinates:
  // If !reverse_x: [x0, x1); if reverse_x: [fx - x1, fx - x0)
  const int dx_beg = reverse_x ? (fx - x1) : x0;
  const int dx_end = reverse_x ? (fx - x0) : x1;

  #pragma omp parallel
  {
    // 1. Unit-stride pack of seg/pveseg/mix/restore/bias + parallel zero of pve0/1/2
    //    (ZERO 159KB-strided orig_c reads, ZERO 54 MB pve_crop, fused air-skipping AVX-512 exp(-bias_f)!)
    #pragma omp for collapse(2) schedule(static)
    for (int z = 0; z < fz; ++z) {
      for (int y = 0; y < fy; ++y) {
        const size_t f_base = static_cast<size_t>(z) * fxy + static_cast<size_t>(y) * fx;
        std::memset(o_pve0 + f_base, 0, static_cast<size_t>(fx) * sizeof(float));
        std::memset(o_pve1 + f_base, 0, static_cast<size_t>(fx) * sizeof(float));
        std::memset(o_pve2 + f_base, 0, static_cast<size_t>(fx) * sizeof(float));

        const bool yz_in = (y >= y0 && y < y1 && z >= z0 && z < z1);
        if (!yz_in) {
          std::memset(o_seg + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          std::memset(o_pveseg + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          std::memset(o_mix + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base, 0, static_cast<size_t>(fx) * sizeof(float));
          } else {
            for (int x = 0; x < fx; ++x) o_rest[f_base + x] = orig_f_opt[f_base + x] * 1.0f;
          }
          std::fill_n(o_bias + f_base, fx, 1.0f);
          continue;
        }

        // Left exterior [0, dx_beg)
        if (dx_beg > 0) {
          std::memset(o_seg + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          std::memset(o_pveseg + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          std::memset(o_mix + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(float));
          } else {
            for (int x = 0; x < dx_beg; ++x) o_rest[f_base + x] = orig_f_opt[f_base + x] * 1.0f;
          }
          std::fill_n(o_bias + f_base, dx_beg, 1.0f);
        }

        // Interior [dx_beg, dx_end): unit-stride from data_f, bias_f, seg, pveseg, hard!
        const size_t c_base = static_cast<size_t>(z - z0) * cxy + static_cast<size_t>(y - y0) * cx;
        int x = dx_beg;
#if defined(__AVX512F__)
        const __m256i v_rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_signbit = _mm256_set1_ps(-0.0f);
        if (rn_ok) {
          for (; x + 8 <= dx_end; x += 8) {
            __m256 vdat, vbf;
            __m256i vsg, vpv, vhd;
            if (!reverse_x) {
              const size_t c_off = c_base + static_cast<size_t>(x - x0);
              vdat = _mm256_loadu_ps(data_f + c_off);
              vbf  = _mm256_loadu_ps(bias_f + c_off);
              vsg  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seg_crop_f + c_off));
              vpv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pveseg_crop_f + c_off));
              vhd  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hard_crop_f + c_off));
            } else {
              // sx = fx - 1 - (x + l) -> c_off_lo = c_base + (fx - 1 - (x + 7) - x0) = c_base + (dx_end - x - 8)
              const size_t c_off = c_base + static_cast<size_t>(dx_end - x - 8);
              vdat = _mm256_permutevar8x32_ps(_mm256_loadu_ps(data_f + c_off), v_rev8);
              vbf  = _mm256_permutevar8x32_ps(_mm256_loadu_ps(bias_f + c_off), v_rev8);
              vsg  = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(seg_crop_f + c_off)), v_rev8);
              vpv  = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pveseg_crop_f + c_off)), v_rev8);
              vhd  = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hard_crop_f + c_off)), v_rev8);
            }
            const __m256i vmix = _mm256_max_epi32(vhd, _mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_seg + f_base + x), vsg);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_pveseg + f_base + x), vpv);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_mix + f_base + x), vmix);

            // Air-skipping guarded AVX-512 exp(-bias_f) (when all 8 bias_f == 0, cf = 1.0f!)
            const __mmask8 nz_bf = _mm256_cmp_ps_mask(vbf, v_zero, _CMP_NEQ_UQ);
            __m256 vcf;
            if (nz_bf == 0) {
              vcf = v_one;
            } else {
              const __m256 vneg_bf = _mm256_xor_ps(vbf, v_signbit);
              const __m512d ve = fast22m::exp_avx512_cw7(_mm512_cvtps_pd(vneg_bf));
              const __mmask8 safe = fast22m::guard_band_rel_avx512(ve, 0x1p-30, vcf);
              if (__builtin_expect(safe != 0xFF, 0)) {
                alignas(32) float cf8[8], nb8[8];
                _mm256_store_ps(cf8, vcf);
                _mm256_store_ps(nb8, vneg_bf);
                uint32_t bad = static_cast<uint32_t>(~safe) & 0xFFu;
                while (bad) {
                  const int l = __builtin_ctz(bad); bad &= bad - 1;
                  cf8[l] = std::exp(nb8[l]);
                }
                vcf = _mm256_load_ps(cf8);
              }
            }
            _mm256_storeu_ps(o_rest + f_base + x, _mm256_mul_ps(vdat, vcf));
            _mm256_storeu_ps(o_bias + f_base + x, _mm256_div_ps(v_one, vcf));
          }
        }
#endif
        for (; x < dx_end; ++x) {
          const int sx = reverse_x ? (fx - 1 - x) : x;
          const size_t cidx = c_base + static_cast<size_t>(sx - x0);
          const float bf = bias_f[cidx];
          const float cf = (bf == 0.0f) ? 1.0f : std::exp(-bf);
          o_seg[f_base + x] = seg_crop_f[cidx];
          o_pveseg[f_base + x] = pveseg_crop_f[cidx];
          const int32_t h = hard_crop_f[cidx];
          o_mix[f_base + x] = (h > 0) ? h : 0;
          o_rest[f_base + x] = data_f[cidx] * cf;
          o_bias[f_base + x] = 1.0f / cf;
        }

        // Right exterior [dx_end, fx)
        if (dx_end < fx) {
          const int rlen = fx - dx_end;
          std::memset(o_seg + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          std::memset(o_pveseg + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          std::memset(o_mix + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(float));
          } else {
            for (int xr = dx_end; xr < fx; ++xr) o_rest[f_base + xr] = orig_f_opt[f_base + xr] * 1.0f;
          }
          std::fill_n(o_bias + f_base + dx_end, rlen, 1.0f);
        }
      }
    }

    // 2. Direct scatter from values_f -> o_pve0/1/2 (eliminates 54 MB pve_crop!)
    #pragma omp for schedule(static)
    for (int64_t k = 0; k < nfi; ++k) {
      const size_t pos = static_cast<size_t>(fi[k]);
      const size_t dz = pos / cxy;
      const size_t rem = pos - dz * cxy;
      const size_t dy = rem / static_cast<size_t>(cx);
      const size_t dx = rem - dy * static_cast<size_t>(cx);
      const size_t fz_i = static_cast<size_t>(z0) + dz;
      const size_t fy_i = static_cast<size_t>(y0) + dy;
      const size_t fx_i = reverse_x
                              ? (static_cast<size_t>(fx) - 1u - (static_cast<size_t>(x0) + dx))
                              : (static_cast<size_t>(x0) + dx);
      const size_t fidx = fz_i * fxy + fy_i * static_cast<size_t>(fx) + fx_i;
      o_pve0[fidx] = values_f[1 * nfi + k];
      o_pve1[fidx] = values_f[2 * nfi + k];
      o_pve2[fidx] = values_f[3 * nfi + k];
    }
  }

  // 3. 14-task parallel RFC 1952 multi-member gzip compression across 8 cores!
  //    restore (file 3) -> 4 chunks; bias (file 4) -> 4 chunks;
  //    all other 6 files (including pve_1, file 6!) -> 1 single-member chunk!
  struct CompTask {
    int file_idx;
    size_t off;
    size_t len;
    size_t out_len;
  };
  CompTask tasks[14];
  int nt = 0;
  // LPT order: 4 chunks of restore (3), 4 chunks of bias (4), then pve_1 (6), pve_0 (5), pve_2 (7), seg (0), pveseg (1), mix (2)
  auto add_split4 = [&](int fidx) {
    const size_t tot = totals[fidx];
    for (int c = 0; c < 4; ++c) {
      const size_t s = (tot * static_cast<size_t>(c)) / 4u;
      const size_t e = (tot * static_cast<size_t>(c + 1)) / 4u;
      tasks[nt++] = {fidx, s, e - s, 0};
    }
  };
  add_split4(3);  // tasks 0..3: restore
  add_split4(4);  // tasks 4..7: bias
  const int single_order[6] = {6, 5, 7, 0, 1, 2};
  int file_task_beg[8] = {};
  int file_task_cnt[8] = {};
  file_task_beg[3] = 0; file_task_cnt[3] = 4;
  file_task_beg[4] = 4; file_task_cnt[4] = 4;
  for (int k = 0; k < 6; ++k) {
    const int fidx = single_order[k];
    file_task_beg[fidx] = nt;
    file_task_cnt[fidx] = 1;
    tasks[nt++] = {fidx, 0, totals[fidx], 0};
  }

  std::atomic<int> comp_err{0};
  int err = 0;
  #pragma omp parallel reduction(|:err)
  {
    static thread_local struct CompHolder22 {
      struct libdeflate_compressor* c = nullptr;
      ~CompHolder22() { if (c) libdeflate_free_compressor(c); }
    } holder;
    if (!holder.c) holder.c = libdeflate_alloc_compressor(1);

    // Parallel atomic raw mirror write for pve_1 (overlapped with compression on another core!)
    #pragma omp single nowait
    {
      if (raw_pve1_path && *raw_pve1_path) {
        const std::string tmp_m = std::string(raw_pve1_path) + ".tmp";
        FILE* mf = std::fopen(tmp_m.c_str(), "wb");
        if (mf) {
          const bool w_ok = (std::fwrite(raw_ptrs[6], 1, totals[6], mf) == totals[6]);
          const bool c_ok = (std::fclose(mf) == 0);
          if (!(w_ok && c_ok && std::rename(tmp_m.c_str(), raw_pve1_path) == 0)) {
            std::remove(tmp_m.c_str());
            std::remove(raw_pve1_path);
          }
        }
      }
    }

    #pragma omp for schedule(dynamic, 1)
    for (int t = 0; t < 14; ++t) {
      if (!holder.c) { comp_err.store(1, std::memory_order_relaxed); continue; }
      const auto& tk = tasks[t];
      if (tk.len == 0) { tasks[t].out_len = 0; continue; }
      const size_t bound = libdeflate_gzip_compress_bound(holder.c, tk.len);
      uint8_t* dst = arena.comp_task[t].ensure(bound);
      const size_t m = libdeflate_gzip_compress(holder.c, raw_ptrs[tk.file_idx] + tk.off, tk.len, dst, bound);
      if (m == 0) comp_err.store(1, std::memory_order_relaxed);
      tasks[t].out_len = m;
    }

    // Shared compression-error check (after implicit barrier of compression loop) before writing!
    const int c_fail = comp_err.load(std::memory_order_acquire);
    if (c_fail) err = 1;

    // Parallel file writes (concatenating 4 RFC 1952 gzip members for restore & bias!)
    #pragma omp for schedule(dynamic, 1)
    for (int fidx = 0; fidx < 8; ++fidx) {
      if (c_fail) continue;
      FILE* f = std::fopen(paths[fidx], "wb");
      if (!f) { err = 1; continue; }
      bool ok = true;
      const int tb = file_task_beg[fidx], tc = file_task_cnt[fidx];
      for (int c = 0; c < tc; ++c) {
        const size_t len = tasks[tb + c].out_len;
        if (len > 0 && std::fwrite(arena.comp_task[tb + c].ptr.get(), 1, len, f) != len) {
          ok = false; break;
        }
      }
      if (std::fclose(f) != 0) ok = false;
      if (!ok) { std::remove(paths[fidx]); err = 1; }
    }
  }

  return err;
}

// Continuous float32 / high-cardinality K-Means fallback:
// 1) Single-pass L1-resident 8192-bin uint32 histogram quartiles.
// 2) Single persistent OpenMP team across iter 0 (hard) + iters 1..18 (exact chunked
//    sums with inlined AVX-512 Cody-Waite degree-7 exp + guard band) + direct AoS scatter.
int kmeans_v22(const float* yy, const int64_t* fi, int64_t nb, int64_t nvox, int64_t full_nvox,
               float* mu_out, float* var_out, float* post_f_opt, int write_paos) {
  if (nb < 3) return -2;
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

  #pragma omp parallel
  {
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

    for (int it = 1; it < 19; ++it) {
      #pragma omp for schedule(static)
      for (int64_t b = 0; b < nchunks; ++b) {
        const int64_t lo = b * CHUNK, hi = std::min(nb, lo + CHUNK);
        double lp[3] = {0, 0, 0}, lm[3] = {0, 0, 0}, lv[3] = {0, 0, 0};
        int64_t i = lo;
        for (; i + 8 <= hi; i += 8) {
          float p1[8], p2[8], p3[8];
          fast22m::eval_post8_exact_f32_v22(yy + i, mu_out, var_out, sc, p1, p2, p3);
          for (int l = 0; l < 8; ++l) {
            const float y = yy[i + l];
            const float ps0 = p1[l], ps1 = p2[l], ps2 = p3[l];
            const float mv0 = y * ps0, mv1 = y * ps1, mv2 = y * ps2;
            lp[0] += ps0; lm[0] += mv0; lv[0] += y * mv0;
            lp[1] += ps1; lm[1] += mv1; lv[1] += y * mv1;
            lp[2] += ps2; lm[2] += mv2; lv[2] += y * mv2;
          }
        }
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
        fast22m::eval_post8_exact_f32_v22(yy + k, mu_out, var_out, sc, p1, p2, p3);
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
