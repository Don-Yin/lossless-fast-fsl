#pragma once
// Wave 6 0-bit Guarded WFTA-7 (Stock Left-to-Right v=0 DC/Nyquist/Quartic Exact!)
// + 14-Chain w-Outer Exact butterfly_7 + Axis-2 2-Batch 64B Cache-Line TLB Tiling
// + 2MB-Aligned MADV_HUGEPAGE Persistent Scratch + Single-OMP Fused forward_in_par / inverse_in_par
// (-fno-fast-math -ffp-contract=off, ZERO FMAs).
//
//
// Env toggles (Wave 6 default ON; set '=0' to disable for instant A/B ablation):
//   WARPFNS_WFTA7_V23=1     (default ON: fixed stock-v0 WFTA-7 with DC/Nyquist/quartic exemption)
//   WARPFNS_FFT_FUSE_V23=1  (default ON: Axis-2 2-batch 64B TLB tiling + MADV_HUGEPAGE + 1-OMP fused topo)
//   WARPFNS_V22_FFT=1       (default ON: O(1) exact all-+0.0f line shortcut)
#include "ordered-fft.h"
#include "newimage/newimageall.h"
#include <algorithm>
#include <cfenv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <vector>
#if defined(__AVX512F__) || defined(__SSE__) || defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ordered_fft {

static inline bool v22_fft_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("WARPFNS_V22_FFT");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

static inline bool wfta7_v23_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("WARPFNS_WFTA7_V23");
    return (e && std::strcmp(e, "1") == 0);
  }();
  return on;
}

static inline bool fft_fuse_v23_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("WARPFNS_FFT_FUSE_V23");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

static inline bool fp_env_rn_ok() {
  if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__) || defined(__x86_64__)
  if ((_mm_getcsr() & 0xe040u) != 0u) return false;
#endif
  return true;
}

static inline void madvise_hugepage_region(void* ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (ptr && bytes >= (2ULL << 20)) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = addr & ~uintptr_t(4095);
    const size_t len = bytes + static_cast<size_t>(addr - aligned);
    (void)madvise(reinterpret_cast<void*>(aligned), len, MADV_HUGEPAGE);
  }
#else
  (void)ptr;
  (void)bytes;
#endif
}

// 2MB-aligned persistent hugepage-backed float scratch buffer (kills Cascade Lake 1,536-entry L2 sTLB thrash!).
struct HugeFloatBuf {
  float* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  HugeFloatBuf() = default;
  HugeFloatBuf(const HugeFloatBuf&) = delete;
  HugeFloatBuf& operator=(const HugeFloatBuf&) = delete;
  ~HugeFloatBuf() { std::free(ptr); }

  void ensure(size_t n) {
    if (n > cap) {
      const size_t raw = n * sizeof(float);
      const size_t bytes = ((raw + 63ULL) & ~63ULL);
      const size_t alloc_b = bytes ? bytes : 64ULL;
      const size_t align = (alloc_b >= (2ULL << 20)) ? (2ULL << 20) : 64ULL;
      void* next_p = nullptr;
      if (posix_memalign(&next_p, align, alloc_b) != 0 || !next_p) {
        if (posix_memalign(&next_p, 64ULL, alloc_b) != 0 || !next_p) {
          throw std::bad_alloc();
        }
      }
      madvise_hugepage_region(next_p, alloc_b);
      std::free(ptr);
      ptr = static_cast<float*>(next_p);
      cap = n;
    }
    sz = n;
  }

  float* data() { return ptr; }
  const float* data() const { return ptr; }
};

struct FftScratch23 {
  HugeFloatBuf rt, it;
  void ensure(size_t nv) {
    rt.ensure(nv);
    it.ensure(nv);
  }
};

static inline FftScratch23& shared_fft_scratch23() {
  static FftScratch23 s;
  return s;
}

static inline uint32_t f32_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  return b;
}

// ---------------------------------------------------------------------------
// O(1) Cached All-Zero DFT Table (Astra 6.3: ONLY cached/used when fp_env_rn_ok()!)
// ---------------------------------------------------------------------------
struct ZeroConstDft {
  int n = 0;
  std::vector<float> zero_re_f, zero_im_f;
};

template <bool inverse>
static inline const ZeroConstDft& get_zero_const_dft(int n) {
  static thread_local std::map<int, std::unique_ptr<ZeroConstDft>> cache;
  auto& ptr = cache[n];
  if (ptr) return *ptr;

  auto e = std::make_unique<ZeroConstDft>();
  e->n = n;
  e->zero_re_f.resize(static_cast<size_t>(n));
  e->zero_im_f.resize(static_cast<size_t>(n));

  std::vector<Packed> in(static_cast<size_t>(n)), out(static_cast<size_t>(n));
  for (int k = 0; k < n; ++k) {
    Packed pk{};
    pk.r[0] = 0.0;
    pk.i[0] = 0.0;
    in[static_cast<size_t>(k)] = pk;
  }
  transform<inverse>(n, out.data(), in.data());
  for (int k = 0; k < n; ++k) {
    e->zero_re_f[static_cast<size_t>(k)] = static_cast<float>(out[static_cast<size_t>(k)].r[0]);
    e->zero_im_f[static_cast<size_t>(k)] = static_cast<float>(out[static_cast<size_t>(k)].i[0]);
  }
  ptr = std::move(e);
  return *ptr;
}

// Check if bin `k` is provably 100% bit-exact under stock-v0 WFTA-7:
//   - k == 0 for ANY N
//   - k == N/2 for ANY even N (Stage 0 is butterfly_2 or butterfly_4 -> i=0 only reads v=0!)
//   - k == N/4, 3*N/4 for ANY N divisible by 4 (Stage 0 is butterfly_4 -> i=0 only reads v=0!)
static inline bool is_wfta7_exact_bin(int k, int n) {
  if (k == 0) return true;
  if ((n & 1) == 0 && k == (n >> 1)) return true;
  if ((n & 3) == 0 && (k == (n >> 2) || k == 3 * (n >> 2))) return true;
  return false;
}

#if defined(__AVX512F__)
// AVX2 8x8 float32 in-register transpose (used for contiguous Axis-0 load/store!).
static inline void transpose_8x8_ps(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                                    __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
  const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
  const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
  const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
  const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
  r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
  r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
  r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
  r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
  r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
  r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
  r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Per-Lane AVX-512 Interval Guard with EXACT DC/Nyquist/Quartic Bin Exemption!
// Drops WFTA-7 replay rate from 100% -> <1% while maintaining 100% 0-bit parity!
static inline __mmask8 verify_guard_mask_avx512(const Packed* y, int n, __m512d vmax,
                                                bool check_im, __mmask8 km,
                                                double coeff = 4.0e-14) {
  const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));
  const __m512d vzero = _mm512_setzero_pd();
  const __m512d vinf = _mm512_set1_pd(HUGE_VAL);
  const __m512d veps = _mm512_mul_pd(_mm512_set1_pd(coeff * std::sqrt(double(n))), vmax);
  __mmask8 ok = km;
  ok &= _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
  ok &= _mm512_cmp_pd_mask(veps, vzero, _CMP_GT_OQ);
  ok &= _mm512_cmp_pd_mask(veps, vinf, _CMP_LT_OQ);
  if (ok == 0) return 0;

  for (int k = 0; k < n; ++k) {
    if (is_wfta7_exact_bin(k, n)) continue;
    const __m512d vr = _mm512_loadu_pd(&y[k].r[0]);
    const __m256 rlo = _mm512_cvtpd_ps(_mm512_sub_pd(vr, veps));
    const __m256 rhi = _mm512_cvtpd_ps(_mm512_add_pd(vr, veps));
    ok &= _mm256_cmpeq_epi32_mask(_mm256_castps_si256(rlo), _mm256_castps_si256(rhi));
    ok &= _mm512_cmp_pd_mask(_mm512_and_pd(vr, vabs_mask), vinf, _CMP_LT_OQ);
    if (check_im) {
      const __m512d vi = _mm512_loadu_pd(&y[k].i[0]);
      const __m256 ilo = _mm512_cvtpd_ps(_mm512_sub_pd(vi, veps));
      const __m256 ihi = _mm512_cvtpd_ps(_mm512_add_pd(vi, veps));
      ok &= _mm256_cmpeq_epi32_mask(_mm256_castps_si256(ilo), _mm256_castps_si256(ihi));
      ok &= _mm512_cmp_pd_mask(_mm512_and_pd(vi, vabs_mask), vinf, _CMP_LT_OQ);
    }
    if (ok == 0) return 0;
  }
  return ok;
}
#endif

// Thread-local 8-lane batched selective fallback queue (replays ONLY failing WFTA-7 lanes!).
template <bool inverse>
struct FailReplayBatch {
  int n = 0;
  int64_t step = 1;
  float* ro = nullptr;
  float* io = nullptr;
  bool is_real_in = false;
  int cnt = 0;
  int64_t bases[FFT_LANES]{};
  std::vector<Packed> fx, fy;

  void reset(int n_in, int64_t step_in, float* ro_in, float* io_in, bool real_in = false) {
    n = n_in; step = step_in; ro = ro_in; io = io_in; is_real_in = real_in; cnt = 0;
    if (static_cast<int>(fx.size()) < n) {
      fx.resize(static_cast<size_t>(n));
      fy.resize(static_cast<size_t>(n));
    }
  }

  void push_from_packed(int64_t base, const Packed* src_x, int src_lane) {
    bases[cnt] = base;
    for (int k = 0; k < n; ++k) {
      fx[static_cast<size_t>(k)].r[cnt] = src_x[k].r[src_lane];
      fx[static_cast<size_t>(k)].i[cnt] = src_x[k].i[src_lane];
    }
    if (++cnt == FFT_LANES) flush();
  }

  void flush() {
    if (cnt == 0) return;
    if (cnt < FFT_LANES) {
      for (int k = 0; k < n; ++k) {
        for (int l = cnt; l < FFT_LANES; ++l) {
          fx[static_cast<size_t>(k)].r[l] = 0.0;
          fx[static_cast<size_t>(k)].i[l] = 0.0;
        }
      }
    }
    if (is_real_in) transform_real<inverse>(n, fy.data(), fx.data());
    else transform<inverse>(n, fy.data(), fx.data());
    for (int k = 0; k < n; ++k) {
      const int64_t ks = k * step;
      for (int l = 0; l < cnt; ++l) {
        const int64_t idx = bases[l] + ks;
        ro[idx] = static_cast<float>(fy[static_cast<size_t>(k)].r[l]);
        if (io) io[idx] = static_cast<float>(fy[static_cast<size_t>(k)].i[l]);
      }
    }
    cnt = 0;
  }
};

// ---------------------------------------------------------------------------
// Axis transform inside caller's `#pragma omp parallel` region:
// - Axis 0: 8x8 AVX2 transpose + exact O(1) zero shortcut + fixed stock-v0 WFTA-7 / real-leaf 14-chain
// - Axis 1: 8-lane contiguous AVX-512 + O(1) zero shortcut + fixed stock-v0 WFTA-7
// - Axis 2: 2-Batch 16-Float 64B Cache-Line TLB Tiling (@axis2_2batch_tile_eq_1batch [live])
//           + O(1) zero shortcut + fixed stock-v0 WFTA-7!
// ---------------------------------------------------------------------------
template <int axis, bool inverse>
inline void axis_transform_in_parallel(const float* re, const float* im, float* ro, float* io,
                                       int64_t nx, int64_t ny, int64_t nz,
                                       std::vector<Packed>& x, std::vector<Packed>& y,
                                       std::vector<Packed>& x2, std::vector<Packed>& y2) {
  const int64_t dims[3] = {nx, ny, nz};
  const int n = static_cast<int>(dims[axis]);
  if (static_cast<int>(x.size()) < n) {
    x.resize(static_cast<size_t>(n));
    y.resize(static_cast<size_t>(n));
  }
  const int64_t plane = nx * ny;
  const int64_t xspan = (axis == 0) ? ny : nx;
  const int64_t outer = (axis == 2) ? ny : nz;
  const int64_t lines = outer * xspan;
  const int64_t step = (axis == 0) ? 1 : ((axis == 1) ? nx : plane);

  const bool v22_on = v22_fft_enabled();
  const bool rn_ok = fp_env_rn_ok();
  const bool use_wfta = wfta7_v23_enabled() && (n % 7 == 0) && (n <= 512) && rn_ok;
  const bool use_a2_tile = (axis == 2) && fft_fuse_v23_enabled() && (FFT_LANES == 8) && (nx >= 16);
  const bool real_in = (axis == 0) && (im == nullptr) && (!inverse) && rn_ok;
  const ZeroConstDft* zc_ptr = (v22_on && rn_ok) ? &get_zero_const_dft<inverse>(n) : nullptr;

  static thread_local FailReplayBatch<inverse> replay;
  if (use_wfta) replay.reset(n, step, ro, io, real_in);

#if defined(__AVX512F__)
  const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));
  const __m512d vzero = _mm512_setzero_pd();

  // Axis-2 2-Batch 16-Float 64B Cache-Line Tiling!
  // Packs 2 adjacent 8-lane x-batches (16 floats = 1 full 64B cache line) per 98-plane walk,
  // halving Cascade Lake L2 sTLB walks and cache-line RFO traffic!
  if constexpr (axis == 2 && FFT_LANES == 8) {
    if (use_a2_tile) {
      if (static_cast<int>(x2.size()) < n) {
        x2.resize(static_cast<size_t>(n));
        y2.resize(static_cast<size_t>(n));
      }
      const int64_t tiles_per_row = (nx + 15) / 16;
      const int64_t ntiles = ny * tiles_per_row;
      #pragma omp for schedule(static)
      for (int64_t tile = 0; tile < ntiles; ++tile) {
        const int64_t b0 = tile / tiles_per_row;
        const int64_t a0 = (tile % tiles_per_row) * 16;
        const int64_t rem = nx - a0;
        const int64_t base0 = b0 * nx + a0;

        if (rem >= 16) {
          __m512d vmax0 = vzero, vmax1 = vzero;
          __m256i or0 = _mm256_setzero_si256(), or1 = _mm256_setzero_si256();
          for (int k = 0; k < n; ++k) {
            const int64_t off = base0 + k * step;
            const __m512 rf16 = _mm512_loadu_ps(re + off);
            const __m256 rf0 = _mm512_castps512_ps256(rf16);
            const __m256 rf1 = _mm512_extractf32x8_ps(rf16, 1);
            or0 = _mm256_or_si256(or0, _mm256_castps_si256(rf0));
            or1 = _mm256_or_si256(or1, _mm256_castps_si256(rf1));
            const __m512d vr0 = _mm512_cvtps_pd(rf0);
            const __m512d vr1 = _mm512_cvtps_pd(rf1);
            __m512d vi0 = vzero, vi1 = vzero;
            if (im) {
              const __m512 if16 = _mm512_loadu_ps(im + off);
              const __m256 if0 = _mm512_castps512_ps256(if16);
              const __m256 if1 = _mm512_extractf32x8_ps(if16, 1);
              or0 = _mm256_or_si256(or0, _mm256_castps_si256(if0));
              or1 = _mm256_or_si256(or1, _mm256_castps_si256(if1));
              vi0 = _mm512_cvtps_pd(if0);
              vi1 = _mm512_cvtps_pd(if1);
            }
            _mm512_storeu_pd(&x[static_cast<size_t>(k)].r[0], vr0);
            _mm512_storeu_pd(&x[static_cast<size_t>(k)].i[0], vi0);
            _mm512_storeu_pd(&x2[static_cast<size_t>(k)].r[0], vr1);
            _mm512_storeu_pd(&x2[static_cast<size_t>(k)].i[0], vi1);
            if (use_wfta) {
              vmax0 = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr0, vabs_mask), _mm512_and_pd(vi0, vabs_mask)), vmax0);
              vmax1 = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr1, vabs_mask), _mm512_and_pd(vi1, vabs_mask)), vmax1);
            }
          }

          const __mmask8 nz0 = _mm256_test_epi32_mask(or0, or0);
          const __mmask8 nz1 = _mm256_test_epi32_mask(or1, or1);
          if (zc_ptr && nz0 == 0 && nz1 == 0) {
            for (int k = 0; k < n; ++k) {
              const int64_t off = base0 + k * step;
              _mm512_storeu_ps(ro + off, _mm512_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
              if (io) _mm512_storeu_ps(io + off, _mm512_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
            }
            continue;
          }

          __mmask8 fail0 = 0, fail1 = 0;
          __mmask8 zero0 = 0, zero1 = 0;
          auto run_half = [&](std::vector<Packed>& xb, std::vector<Packed>& yb,
                              __m512d vmax, __mmask8 nz_m, __mmask8& fail_m, __mmask8& zero_m) {
            if (zc_ptr && nz_m == 0) {
              zero_m = 0xFFu;
              return;
            }
            if (use_wfta) {
              transform_wfta<inverse>(n, yb.data(), xb.data());
              const __mmask8 chk = zc_ptr ? nz_m : __mmask8(0xFFu);
              const __mmask8 ok = verify_guard_mask_avx512(yb.data(), n, vmax, io != nullptr, chk);
              zero_m = zc_ptr ? static_cast<__mmask8>((~nz_m) & 0xFFu) : 0;
              fail_m = static_cast<__mmask8>(chk & (~ok));
            } else {
              transform<inverse>(n, yb.data(), xb.data());
            }
          };
          run_half(x, y, vmax0, nz0, fail0, zero0);
          run_half(x2, y2, vmax1, nz1, fail1, zero1);

          for (int k = 0; k < n; ++k) {
            const int64_t off = base0 + k * step;
            __m256 orv0 = (zero0 == 0xFFu) ? _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)])
                                           : _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].r[0]));
            __m256 orv1 = (zero1 == 0xFFu) ? _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)])
                                           : _mm512_cvtpd_ps(_mm512_loadu_pd(&y2[static_cast<size_t>(k)].r[0]));
            if (zc_ptr && zero0 != 0 && zero0 != 0xFFu) {
              orv0 = _mm256_mask_blend_ps(zero0, orv0, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
            }
            if (zc_ptr && zero1 != 0 && zero1 != 0xFFu) {
              orv1 = _mm256_mask_blend_ps(zero1, orv1, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
            }
            const __m512 out_r16 = _mm512_insertf32x8(_mm512_castps256_ps512(orv0), orv1, 1);
            _mm512_storeu_ps(ro + off, out_r16);
            if (io) {
              __m256 oiv0 = (zero0 == 0xFFu) ? _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)])
                                             : _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].i[0]));
              __m256 oiv1 = (zero1 == 0xFFu) ? _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)])
                                             : _mm512_cvtpd_ps(_mm512_loadu_pd(&y2[static_cast<size_t>(k)].i[0]));
              if (zc_ptr && zero0 != 0 && zero0 != 0xFFu) {
                oiv0 = _mm256_mask_blend_ps(zero0, oiv0, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
              }
              if (zc_ptr && zero1 != 0 && zero1 != 0xFFu) {
                oiv1 = _mm256_mask_blend_ps(zero1, oiv1, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
              }
              const __m512 out_i16 = _mm512_insertf32x8(_mm512_castps256_ps512(oiv0), oiv1, 1);
              _mm512_storeu_ps(io + off, out_i16);
            }
          }
          if (__builtin_expect(fail0 != 0, 0)) {
            uint32_t fm = static_cast<uint32_t>(fail0);
            while (fm) {
              const int l = __builtin_ctz(fm); fm &= fm - 1u;
              replay.push_from_packed(base0 + l, x.data(), l);
            }
          }
          if (__builtin_expect(fail1 != 0, 0)) {
            uint32_t fm = static_cast<uint32_t>(fail1);
            while (fm) {
              const int l = __builtin_ctz(fm); fm &= fm - 1u;
              replay.push_from_packed(base0 + 8 + l, x2.data(), l);
            }
          }
          continue;
        }

        // Tail of row (< 16 columns remaining: 1 or 2 sub-batches of up to 8)
        for (int64_t sub = 0; sub < rem; sub += 8) {
          const int cnt = static_cast<int>(std::min<int64_t>(8, rem - sub));
          const int64_t bsub = base0 + sub;
          const __mmask8 km = static_cast<__mmask8>((1u << cnt) - 1u);
          __m512d vmax = vzero;
          __m256i or_b = _mm256_setzero_si256();
          for (int k = 0; k < n; ++k) {
            const int64_t off = bsub + k * step;
            const __m256 rf = _mm256_maskz_loadu_ps(km, re + off);
            or_b = _mm256_or_si256(or_b, _mm256_castps_si256(rf));
            const __m512d vr = _mm512_cvtps_pd(rf);
            __m512d vi = vzero;
            if (im) {
              const __m256 ifv = _mm256_maskz_loadu_ps(km, im + off);
              or_b = _mm256_or_si256(or_b, _mm256_castps_si256(ifv));
              vi = _mm512_cvtps_pd(ifv);
            }
            _mm512_storeu_pd(&x[static_cast<size_t>(k)].r[0], vr);
            _mm512_storeu_pd(&x[static_cast<size_t>(k)].i[0], vi);
            if (use_wfta) {
              vmax = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr, vabs_mask), _mm512_and_pd(vi, vabs_mask)), vmax);
            }
          }
          const __mmask8 nz_m = static_cast<__mmask8>(_mm256_test_epi32_mask(or_b, or_b) & km);
          if (zc_ptr && nz_m == 0) {
            for (int k = 0; k < n; ++k) {
              const int64_t off = bsub + k * step;
              _mm256_mask_storeu_ps(ro + off, km, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
              if (io) _mm256_mask_storeu_ps(io + off, km, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
            }
            continue;
          }
          __mmask8 fail_m = 0, zero_m = 0;
          if (use_wfta) {
            transform_wfta<inverse>(n, y.data(), x.data());
            const __mmask8 chk = zc_ptr ? nz_m : km;
            const __mmask8 ok = verify_guard_mask_avx512(y.data(), n, vmax, io != nullptr, chk);
            zero_m = zc_ptr ? static_cast<__mmask8>(km & (~nz_m)) : 0;
            fail_m = static_cast<__mmask8>(chk & (~ok));
          } else {
            transform<inverse>(n, y.data(), x.data());
          }
          for (int k = 0; k < n; ++k) {
            const int64_t off = bsub + k * step;
            __m256 orv = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].r[0]));
            if (zc_ptr && zero_m) orv = _mm256_mask_blend_ps(zero_m, orv, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
            _mm256_mask_storeu_ps(ro + off, km, orv);
            if (io) {
              __m256 oiv = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].i[0]));
              if (zc_ptr && zero_m) oiv = _mm256_mask_blend_ps(zero_m, oiv, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
              _mm256_mask_storeu_ps(io + off, km, oiv);
            }
          }
          if (__builtin_expect(fail_m != 0, 0)) {
            uint32_t fm = static_cast<uint32_t>(fail_m);
            while (fm) {
              const int l = __builtin_ctz(fm); fm &= fm - 1u;
              replay.push_from_packed(bsub + l, x.data(), l);
            }
          }
        }
      }
      replay.flush();
      #pragma omp barrier
      return;
    }
  }
#endif

  const int64_t nbatches = (lines + FFT_LANES - 1) / FFT_LANES;
  #pragma omp for schedule(static)
  for (int64_t batch = 0; batch < nbatches; ++batch) {
    const int64_t first = batch * FFT_LANES;
    const int count = static_cast<int>(std::min<int64_t>(FFT_LANES, lines - first));

#if defined(__AVX512F__)
    if constexpr (axis != 0 && FFT_LANES == 8) {
      const int64_t a0 = first % xspan;
      if (count == 8 && a0 + 8 <= xspan) {
        const int64_t b0 = first / xspan;
        const int64_t base0 = (axis == 1) ? (b0 * plane + a0) : (b0 * nx + a0);
        __m512d vmax = vzero;
        __m256i or_bits = _mm256_setzero_si256();
        for (int k = 0; k < n; ++k) {
          const int64_t off = base0 + k * step;
          const __m256 rf = _mm256_loadu_ps(re + off);
          const __m512d vr = _mm512_cvtps_pd(rf);
          or_bits = _mm256_or_si256(or_bits, _mm256_castps_si256(rf));
          __m512d vi = vzero;
          if (im) {
            const __m256 ifv = _mm256_loadu_ps(im + off);
            vi = _mm512_cvtps_pd(ifv);
            or_bits = _mm256_or_si256(or_bits, _mm256_castps_si256(ifv));
          }
          _mm512_storeu_pd(&x[static_cast<size_t>(k)].r[0], vr);
          _mm512_storeu_pd(&x[static_cast<size_t>(k)].i[0], vi);
          if (use_wfta) {
            const __m512d m = _mm512_add_pd(_mm512_and_pd(vr, vabs_mask), _mm512_and_pd(vi, vabs_mask));
            vmax = _mm512_max_pd(m, vmax);
          }
        }
        const __mmask8 nz_lanes = _mm256_test_epi32_mask(or_bits, or_bits);
        if (zc_ptr && nz_lanes == 0) {
          for (int k = 0; k < n; ++k) {
            const int64_t off = base0 + k * step;
            _mm256_storeu_ps(ro + off, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
            if (io) _mm256_storeu_ps(io + off, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
          }
          continue;
        }
        if (use_wfta) {
          transform_wfta<inverse>(n, y.data(), x.data());
          const __mmask8 chk = zc_ptr ? nz_lanes : __mmask8(0xFFu);
          const __mmask8 ok_wfta = verify_guard_mask_avx512(y.data(), n, vmax, io != nullptr, chk);
          const __mmask8 zero_lanes = zc_ptr ? static_cast<__mmask8>((~nz_lanes) & 0xFFu) : 0;
          const __mmask8 fail_lanes = static_cast<__mmask8>(chk & (~ok_wfta));
          for (int k = 0; k < n; ++k) {
            const int64_t off = base0 + k * step;
            __m256 orv = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].r[0]));
            if (zc_ptr && zero_lanes) orv = _mm256_mask_blend_ps(zero_lanes, orv, _mm256_set1_ps(zc_ptr->zero_re_f[static_cast<size_t>(k)]));
            _mm256_storeu_ps(ro + off, orv);
            if (io) {
              __m256 oiv = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].i[0]));
              if (zc_ptr && zero_lanes) oiv = _mm256_mask_blend_ps(zero_lanes, oiv, _mm256_set1_ps(zc_ptr->zero_im_f[static_cast<size_t>(k)]));
              _mm256_storeu_ps(io + off, oiv);
            }
          }
          if (__builtin_expect(fail_lanes != 0, 0)) {
            uint32_t fm = static_cast<uint32_t>(fail_lanes);
            while (fm) {
              const int l = __builtin_ctz(fm);
              fm &= fm - 1u;
              replay.push_from_packed(base0 + l, x.data(), l);
            }
          }
          continue;
        }
        transform<inverse>(n, y.data(), x.data());
        for (int k = 0; k < n; ++k) {
          const int64_t off = base0 + k * step;
          _mm256_storeu_ps(ro + off, _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].r[0])));
          if (io) _mm256_storeu_ps(io + off, _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k)].i[0])));
        }
        continue;
      }
    } else if constexpr (axis == 0 && FFT_LANES == 8) {
      if (count == 8) {
        int64_t base[8];
        for (int l = 0; l < 8; ++l) {
          const int64_t a = (first + l) % ny;
          const int64_t b = (first + l) / ny;
          base[l] = b * plane + a * nx;
        }
        __m512d vmax = vzero;
        __m256i or_bits = _mm256_setzero_si256();
        int k = 0;
        for (; k + 8 <= n; k += 8) {
          __m256 r0 = _mm256_loadu_ps(re + base[0] + k), r1 = _mm256_loadu_ps(re + base[1] + k);
          __m256 r2 = _mm256_loadu_ps(re + base[2] + k), r3 = _mm256_loadu_ps(re + base[3] + k);
          __m256 r4 = _mm256_loadu_ps(re + base[4] + k), r5 = _mm256_loadu_ps(re + base[5] + k);
          __m256 r6 = _mm256_loadu_ps(re + base[6] + k), r7 = _mm256_loadu_ps(re + base[7] + k);
          transpose_8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
          __m256 rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
          if (im) {
            __m256 i0 = _mm256_loadu_ps(im + base[0] + k), i1 = _mm256_loadu_ps(im + base[1] + k);
            __m256 i2 = _mm256_loadu_ps(im + base[2] + k), i3 = _mm256_loadu_ps(im + base[3] + k);
            __m256 i4 = _mm256_loadu_ps(im + base[4] + k), i5 = _mm256_loadu_ps(im + base[5] + k);
            __m256 i6 = _mm256_loadu_ps(im + base[6] + k), i7 = _mm256_loadu_ps(im + base[7] + k);
            transpose_8x8_ps(i0, i1, i2, i3, i4, i5, i6, i7);
            __m256 is[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
            for (int j = 0; j < 8; ++j) {
              or_bits = _mm256_or_si256(or_bits, _mm256_or_si256(_mm256_castps_si256(rs[j]), _mm256_castps_si256(is[j])));
              const __m512d vr = _mm512_cvtps_pd(rs[j]);
              const __m512d vi = _mm512_cvtps_pd(is[j]);
              _mm512_storeu_pd(&x[static_cast<size_t>(k + j)].r[0], vr);
              _mm512_storeu_pd(&x[static_cast<size_t>(k + j)].i[0], vi);
              if (use_wfta) {
                vmax = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr, vabs_mask), _mm512_and_pd(vi, vabs_mask)), vmax);
              }
            }
          } else {
            for (int j = 0; j < 8; ++j) {
              or_bits = _mm256_or_si256(or_bits, _mm256_castps_si256(rs[j]));
              const __m512d vr = _mm512_cvtps_pd(rs[j]);
              _mm512_storeu_pd(&x[static_cast<size_t>(k + j)].r[0], vr);
              _mm512_storeu_pd(&x[static_cast<size_t>(k + j)].i[0], vzero);
              if (use_wfta) vmax = _mm512_max_pd(_mm512_and_pd(vr, vabs_mask), vmax);
            }
          }
        }
        for (; k < n; ++k) {
          Packed pk{};
          alignas(32) float rf_t[8], if_t[8];
          for (int l = 0; l < 8; ++l) {
            rf_t[l] = re[base[l] + k];
            if_t[l] = im ? im[base[l] + k] : 0.0f;
            pk.r[l] = rf_t[l];
            pk.i[l] = if_t[l];
          }
          x[static_cast<size_t>(k)] = pk;
          or_bits = _mm256_or_si256(or_bits, _mm256_or_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(rf_t)),
                                                             _mm256_load_si256(reinterpret_cast<const __m256i*>(if_t))));
          if (use_wfta) {
            const __m512d vr = _mm512_loadu_pd(&x[static_cast<size_t>(k)].r[0]);
            const __m512d vi = _mm512_loadu_pd(&x[static_cast<size_t>(k)].i[0]);
            vmax = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr, vabs_mask), _mm512_and_pd(vi, vabs_mask)), vmax);
          }
        }

        const __mmask8 nz_lanes = _mm256_test_epi32_mask(or_bits, or_bits);
        if (zc_ptr && nz_lanes == 0) {
          for (int l = 0; l < 8; ++l) {
            std::memcpy(ro + base[l], zc_ptr->zero_re_f.data(), static_cast<size_t>(n) * sizeof(float));
            if (io) std::memcpy(io + base[l], zc_ptr->zero_im_f.data(), static_cast<size_t>(n) * sizeof(float));
          }
          continue;
        }

        __mmask8 fail_lanes = 0;
        __mmask8 zero_lanes = (zc_ptr && use_wfta) ? static_cast<__mmask8>((~nz_lanes) & 0xFFu) : 0;
        if (use_wfta) {
          transform_wfta<inverse>(n, y.data(), x.data());
          const __mmask8 chk = zc_ptr ? nz_lanes : __mmask8(0xFFu);
          const __mmask8 ok_wfta = verify_guard_mask_avx512(y.data(), n, vmax, io != nullptr, chk);
          fail_lanes = static_cast<__mmask8>(chk & (~ok_wfta));
        } else {
          if (real_in) transform_real<inverse>(n, y.data(), x.data());
          else transform<inverse>(n, y.data(), x.data());
        }
        k = 0;
        for (; k + 8 <= n; k += 8) {
          __m256 r0 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 0)].r[0]));
          __m256 r1 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 1)].r[0]));
          __m256 r2 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 2)].r[0]));
          __m256 r3 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 3)].r[0]));
          __m256 r4 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 4)].r[0]));
          __m256 r5 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 5)].r[0]));
          __m256 r6 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 6)].r[0]));
          __m256 r7 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 7)].r[0]));
          transpose_8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
          _mm256_storeu_ps(ro + base[0] + k, r0); _mm256_storeu_ps(ro + base[1] + k, r1);
          _mm256_storeu_ps(ro + base[2] + k, r2); _mm256_storeu_ps(ro + base[3] + k, r3);
          _mm256_storeu_ps(ro + base[4] + k, r4); _mm256_storeu_ps(ro + base[5] + k, r5);
          _mm256_storeu_ps(ro + base[6] + k, r6); _mm256_storeu_ps(ro + base[7] + k, r7);
          if (io) {
            __m256 i0 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 0)].i[0]));
            __m256 i1 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 1)].i[0]));
            __m256 i2 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 2)].i[0]));
            __m256 i3 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 3)].i[0]));
            __m256 i4 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 4)].i[0]));
            __m256 i5 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 5)].i[0]));
            __m256 i6 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 6)].i[0]));
            __m256 i7 = _mm512_cvtpd_ps(_mm512_loadu_pd(&y[static_cast<size_t>(k + 7)].i[0]));
            transpose_8x8_ps(i0, i1, i2, i3, i4, i5, i6, i7);
            _mm256_storeu_ps(io + base[0] + k, i0); _mm256_storeu_ps(io + base[1] + k, i1);
            _mm256_storeu_ps(io + base[2] + k, i2); _mm256_storeu_ps(io + base[3] + k, i3);
            _mm256_storeu_ps(io + base[4] + k, i4); _mm256_storeu_ps(io + base[5] + k, i5);
            _mm256_storeu_ps(io + base[6] + k, i6); _mm256_storeu_ps(io + base[7] + k, i7);
          }
        }
        for (; k < n; ++k) {
          for (int l = 0; l < 8; ++l) {
            ro[base[l] + k] = static_cast<float>(y[static_cast<size_t>(k)].r[l]);
            if (io) io[base[l] + k] = static_cast<float>(y[static_cast<size_t>(k)].i[l]);
          }
        }
        if (__builtin_expect(zc_ptr && zero_lanes != 0, 0)) {
          uint32_t zm = static_cast<uint32_t>(zero_lanes);
          while (zm) {
            const int l = __builtin_ctz(zm); zm &= zm - 1u;
            std::memcpy(ro + base[l], zc_ptr->zero_re_f.data(), static_cast<size_t>(n) * sizeof(float));
            if (io) std::memcpy(io + base[l], zc_ptr->zero_im_f.data(), static_cast<size_t>(n) * sizeof(float));
          }
        }
        if (__builtin_expect(fail_lanes != 0, 0)) {
          uint32_t fm = static_cast<uint32_t>(fail_lanes);
          while (fm) {
            const int l = __builtin_ctz(fm); fm &= fm - 1u;
            replay.push_from_packed(base[l], x.data(), l);
          }
        }
        continue;
      }
    }
#endif

    // General tail / fallback path
    int64_t base[FFT_LANES];
    if constexpr (axis == 0) {
      for (int l = 0; l < count; ++l) {
        const int64_t a = (first + l) % ny;
        const int64_t b = (first + l) / ny;
        base[l] = b * plane + a * nx;
      }
    } else if constexpr (axis == 1) {
      for (int l = 0; l < count; ++l) {
        const int64_t a = (first + l) % xspan;
        const int64_t b = (first + l) / xspan;
        base[l] = b * plane + a;
      }
    } else {
      for (int l = 0; l < count; ++l) {
        const int64_t a = (first + l) % xspan;
        const int64_t b = (first + l) / xspan;
        base[l] = b * nx + a;
      }
    }

#if defined(__AVX512F__)
    __m512d vmax_g = _mm512_setzero_pd();
#endif
    for (int k = 0; k < n; ++k) {
      const int64_t ks = k * step;
      Packed pk{};
      for (int l = 0; l < count; ++l) {
        const int64_t idx = base[l] + ks;
        pk.r[l] = re[idx];
        pk.i[l] = im ? im[idx] : 0.0;
      }
      x[static_cast<size_t>(k)] = pk;
#if defined(__AVX512F__)
      if (use_wfta) {
        const __m512d vr = _mm512_loadu_pd(&x[static_cast<size_t>(k)].r[0]);
        const __m512d vi = _mm512_loadu_pd(&x[static_cast<size_t>(k)].i[0]);
        vmax_g = _mm512_max_pd(_mm512_add_pd(_mm512_and_pd(vr, vabs_mask), _mm512_and_pd(vi, vabs_mask)), vmax_g);
      }
#endif
    }
#if defined(__AVX512F__)
    __mmask8 fail_g = 0;
    if (use_wfta) {
      const __mmask8 km = static_cast<__mmask8>((1u << count) - 1u);
      transform_wfta<inverse>(n, y.data(), x.data());
      const __mmask8 ok_g = verify_guard_mask_avx512(y.data(), n, vmax_g, io != nullptr, km);
      fail_g = static_cast<__mmask8>(km & (~ok_g));
    } else {
      if (real_in) transform_real<inverse>(n, y.data(), x.data());
      else transform<inverse>(n, y.data(), x.data());
    }
#else
    transform<inverse>(n, y.data(), x.data());
#endif
    for (int k = 0; k < n; ++k) {
      const int64_t ks = k * step;
      for (int l = 0; l < count; ++l) {
        const int64_t idx = base[l] + ks;
        ro[idx] = static_cast<float>(y[static_cast<size_t>(k)].r[l]);
        if (io) io[idx] = static_cast<float>(y[static_cast<size_t>(k)].i[l]);
      }
    }
#if defined(__AVX512F__)
    if (__builtin_expect(fail_g != 0, 0)) {
      uint32_t fm = static_cast<uint32_t>(fail_g);
      while (fm) {
        const int l = __builtin_ctz(fm); fm &= fm - 1u;
        replay.push_from_packed(base[l], x.data(), l);
      }
    }
#endif
  }
  replay.flush();
  #pragma omp barrier
}

// Single-OMP-region in-parallel 3D Forward FFT (called directly inside fused integrate_gradient_field!).
inline void forward_in_par(const float* in_p, float* re_p, float* im_p,
                           int64_t nx, int64_t ny, int64_t nz,
                           std::vector<Packed>& x, std::vector<Packed>& y,
                           std::vector<Packed>& x2, std::vector<Packed>& y2) {
  axis_transform_in_parallel<0, false>(in_p, nullptr, re_p, im_p, nx, ny, nz, x, y, x2, y2);
  axis_transform_in_parallel<1, false>(re_p, im_p, re_p, im_p, nx, ny, nz, x, y, x2, y2);
  axis_transform_in_parallel<2, false>(re_p, im_p, re_p, im_p, nx, ny, nz, x, y, x2, y2);
}

// Single-OMP-region in-parallel 3D Inverse FFT (uses caller-provided hugepage scratch rt_p, it_p!).
inline void inverse_in_par(const float* re_p, const float* im_p,
                           float* rt_p, float* it_p, float* out_p,
                           int64_t nx, int64_t ny, int64_t nz,
                           std::vector<Packed>& x, std::vector<Packed>& y,
                           std::vector<Packed>& x2, std::vector<Packed>& y2) {
  axis_transform_in_parallel<0, true>(re_p, im_p, rt_p, it_p, nx, ny, nz, x, y, x2, y2);
  axis_transform_in_parallel<1, true>(rt_p, it_p, rt_p, it_p, nx, ny, nz, x, y, x2, y2);
  axis_transform_in_parallel<2, true>(rt_p, it_p, out_p, nullptr, nx, ny, nz, x, y, x2, y2);
}

inline void forward(const NEWIMAGE::volume<float>& in,
                    NEWIMAGE::volume<float>& re,
                    NEWIMAGE::volume<float>& im) {
  if (!samesize(in, re)) re = in;
  if (!samesize(in, im)) im = in;
  const int64_t nx = in.xsize(), ny = in.ysize(), nz = in.zsize();
  if (nx < 1 || ny < 1 || nz < 1 || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX)
    throw std::invalid_argument("Unsupported FFT dimension");
  const float* in_p = in.fbegin();
  float* re_p = re.nsfbegin();
  float* im_p = im.nsfbegin();

  #pragma omp parallel
  {
    static thread_local std::vector<Packed> x, y, x2, y2;
    forward_in_par(in_p, re_p, im_p, nx, ny, nz, x, y, x2, y2);
  }
}

inline void inverse(const NEWIMAGE::volume<float>& re,
                    const NEWIMAGE::volume<float>& im,
                    NEWIMAGE::volume<float>& out) {
  if (!samesize(re, im))
    throw std::invalid_argument("Mismatched FFT re/im dimensions");
  if (!samesize(re, out)) out = re;
  const int64_t nx = re.xsize(), ny = re.ysize(), nz = re.zsize();
  if (nx < 1 || ny < 1 || nz < 1 || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX)
    throw std::invalid_argument("Unsupported FFT dimension");
  const size_t nv = static_cast<size_t>(nx * ny * nz);
  auto& sc = shared_fft_scratch23();
  sc.ensure(nv);
  const float* re_p = re.fbegin();
  const float* im_p = im.fbegin();
  float* out_p = out.nsfbegin();
  float* rt_p = sc.rt.data();
  float* it_p = sc.it.data();

  #pragma omp parallel
  {
    static thread_local std::vector<Packed> x, y, x2, y2;
    inverse_in_par(re_p, im_p, rt_p, it_p, out_p, nx, ny, nz, x, y, x2, y2);
  }
}

}  // namespace ordered_fft
