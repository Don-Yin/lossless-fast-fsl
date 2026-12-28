// Wave 7: pre-widened finite f64 tap inputs for long separable convolutions.
// Wave 6 bit-exact 0-bit AVX-512 + OpenMP Separable 3D Convolution
// (Proof 0033 + 0032 + 0011 + 0005, -fno-fast-math -ffp-contract=off, ZERO FMAs).
//
// Intercepts weak symbols NEWIMAGE::convolve_separable<float> and NEWIMAGE::convolve<float, double>
// in FLIRT, FNIRT, Post, and libfsl-newimage.so with 0-bit parity (including signed zero and all
// extrapolation modes) and exports `newimage_conv_v23::convolve_separable_into(...)` for zero-alloc
// preallocated callers (FLIRT & FNIRT!).
//
// Wave 6 upgrades over newimage_conv_v22.cpp:
// 1. Exports `newimage_conv_v23::convolve_separable_into(...)`.
// 2. Replaces `ConvScratch::buf_a/buf_b` `std::vector<float>` with 64B-aligned exception-safe
//    `UninitFloatBuf` (+ optional MADV_HUGEPAGE on Linux) for parallel first-touch (kills 57.8 MB
//    serial `memset`/zero-fill on cold allocations!).
// 3. Preserves ALL Astra 6.3 defensive guards: contiguous `[m_first..m_last]` active tap span
//, `(_mm_getcsr() & 0xe040u) == 0u`,
//    `std::fegetround() == FE_TONEAREST`, and NaN/Inf/signed-zero kernel rejections.
//
// Env toggles (default ON):
//   CONV_V23=1  (0 falls back to std::vector scratch; still supports convolve_separable_into)
//   CONV_V22=1  (0 falls back to 1-chain unpruned Y/Z loop)
#include "newimage/newimageall.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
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

namespace {

struct ConvStats {
  std::mutex mtx;
  uint64_t sep_calls = 0;
  uint64_t sep_into_calls = 0;
  uint64_t conv_calls = 0;
  uint64_t rows_total = 0;
  uint64_t rows_zero_skipped = 0;
  double wall_s = 0.0;
  ~ConvStats() {
    if (const char* p = std::getenv("CONV_PROFILE_JSON")) {
      std::ofstream out(p);
      out << "{\n"
          << "  \"sep_calls\": " << sep_calls << ",\n"
          << "  \"sep_into_calls\": " << sep_into_calls << ",\n"
          << "  \"conv_calls\": " << conv_calls << ",\n"
          << "  \"rows_total\": " << rows_total << ",\n"
          << "  \"rows_zero_skipped\": " << rows_zero_skipped << ",\n"
          << "  \"wall_s\": " << wall_s << "\n}\n";
    }
  }
};

inline ConvStats& cstats() {
  static ConvStats s;
  return s;
}

inline bool conv_v23_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("CONV_V23");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

inline bool conv_v22_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("CONV_V22");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

inline bool fp_env_rn_clean() {
  if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__) || defined(__x86_64__)
  if ((_mm_getcsr() & 0xe040u) != 0u) return false;
#endif
  return true;
}

inline uint32_t float_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

inline bool kernel_all_finite_nonneg(const double* k, int len) {
  for (int i = 0; i < len; ++i) {
    if (!std::isfinite(k[i]) || k[i] < 0.0 || std::signbit(k[i])) return false;
  }
  return true;
}

// Exception-safe 64B-aligned uninitialized float buffer (parallel first-touch, ZERO serial memset!).
struct UninitFloatBuf {
  float* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  UninitFloatBuf() = default;
  UninitFloatBuf(const UninitFloatBuf&) = delete;
  UninitFloatBuf& operator=(const UninitFloatBuf&) = delete;
  ~UninitFloatBuf() { std::free(ptr); }

  void resize(size_t n) {
    if (n > cap) {
      const size_t raw_bytes = n * sizeof(float);
      const size_t bytes = ((raw_bytes + 63ULL) & ~63ULL);
      const size_t alloc_bytes = bytes ? bytes : 64ULL;
      void* next_raw = nullptr;
      const size_t align = (alloc_bytes >= (2ULL << 20)) ? (2ULL << 20) : 64ULL;
      if (posix_memalign(&next_raw, align, alloc_bytes) != 0 || !next_raw) {
        if (posix_memalign(&next_raw, 64ULL, alloc_bytes) != 0 || !next_raw) {
          throw std::bad_alloc();
        }
      }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
      if (alloc_bytes >= (2ULL << 20)) {
        (void)madvise(next_raw, alloc_bytes, MADV_HUGEPAGE);
      }
#endif
      std::free(ptr);
      ptr = static_cast<float*>(next_raw);
      cap = n;
    }
    sz = n;
  }

  float* data() { return ptr; }
  const float* data() const { return ptr; }
  size_t size() const { return sz; }
};

// Exact bitwise non-+0.0f span scanner (treats -0.0f as nonzero, UB-free via SIMD/memcpy).
inline void find_nonzero_span(const float* p, int len, int& first_nz, int& last_nz) {
  first_nz = len;
  last_nz = -1;
  int i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= len; i += 16) {
    const __m512i vi = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const uint32_t m = static_cast<uint32_t>(_mm512_test_epi32_mask(vi, vi));
    if (m != 0u) {
      if (first_nz == len) first_nz = i + __builtin_ctz(m);
      last_nz = i + (31 - __builtin_clz(m));
    }
  }
#endif
  for (; i < len; ++i) {
    if (float_bits(p[i]) != 0u) {
      if (first_nz == len) first_nz = i;
      last_nz = i;
    }
  }
}

// Thread-safe persistent scratch buffer pool (zero serial mmap zero-faults via UninitFloatBuf!).
struct ConvScratch {
  UninitFloatBuf buf_a;
  UninitFloatBuf buf_b;
  std::vector<float> fallback_a;
  std::vector<float> fallback_b;
  std::vector<int32_t> xlo_a, xhi_a;
  std::vector<int32_t> xlo_b, xhi_b;
  std::unique_ptr<double[]> wide_buf;
  std::vector<uint8_t> wide_valid;
  size_t wide_cap = 0;
  bool in_use = false;

  bool ensure_wide(size_t nv, size_t nrows) {
    if (nv > std::numeric_limits<size_t>::max() / sizeof(double)) return false;
    if (nv > wide_cap) {
      std::unique_ptr<double[]> next(new (std::nothrow) double[nv]);
      if (!next) return false;
      wide_buf = std::move(next);
      wide_cap = nv;
    }
    wide_valid.resize(nrows);
    return true;
  }

  void ensure(size_t nv, size_t nrows, bool use_uninit) {
    if (nv > (std::numeric_limits<size_t>::max() / sizeof(float)) - 64u) {
      throw std::bad_alloc();
    }
    if (use_uninit) {
      if (buf_a.size() < nv) buf_a.resize(nv);
      if (buf_b.size() < nv) buf_b.resize(nv);
    } else {
      if (fallback_a.size() < nv) fallback_a.resize(nv);
      if (fallback_b.size() < nv) fallback_b.resize(nv);
    }
    if (xlo_a.size() < nrows) xlo_a.resize(nrows);
    if (xhi_a.size() < nrows) xhi_a.resize(nrows);
    if (xlo_b.size() < nrows) xlo_b.resize(nrows);
    if (xhi_b.size() < nrows) xhi_b.resize(nrows);
  }
};

struct ConvScratchPool {
  std::mutex mtx;
  std::vector<std::unique_ptr<ConvScratch>> slots;

  ConvScratch* acquire() {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto& s : slots) {
      if (!s->in_use) {
        s->in_use = true;
        return s.get();
      }
    }
    slots.push_back(std::make_unique<ConvScratch>());
    slots.back()->in_use = true;
    return slots.back().get();
  }

  void release(ConvScratch* s) {
    std::lock_guard<std::mutex> lk(mtx);
    s->in_use = false;
  }
};

inline ConvScratchPool& scratch_pool() {
  static ConvScratchPool pool;
  return pool;
}

struct ScratchLease {
  ConvScratch* ptr;
  ScratchLease() : ptr(scratch_pool().acquire()) {}
  ~ScratchLease() { scratch_pool().release(ptr); }
  ScratchLease(const ScratchLease&) = delete;
  ScratchLease& operator=(const ScratchLease&) = delete;
};

inline bool conv_prewiden_v24_enabled() {
#if defined(__AVX512F__)
  const char* e = std::getenv("CONV_PREWIDEN_V24");
  return !e || std::strcmp(e, "0") != 0;
#else
  return false;
#endif
}

#if defined(__AVX512F__)
// Finite binary32 -> binary64 widening is exact; the tap sequence, binary64
// multiply/add separation, and float narrowing after EVERY tap are unchanged.
inline bool widen_line_v24(const float* in, double* out, int n) {
  const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i inf = _mm256_set1_epi32(0x7F800000);
  int x = 0;
  for (; x + 8 <= n; x += 8) {
    const __m256 v = _mm256_loadu_ps(in + x);
    const __m256i ab = _mm256_and_si256(_mm256_castps_si256(v), abs_mask);
    if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(inf, ab))) != 0xFF) return false;
    _mm512_storeu_pd(out + x, _mm512_cvtps_pd(v));
  }
  for (; x < n; ++x) {
    if (!std::isfinite(in[x])) return false;
    out[x] = double(in[x]);
  }
  return true;
}

template <class Tap>
inline void conv_prewidened_v24(Tap line, const double* k, int ntaps, float* dst,
                                int x, int end, bool trailing_zero) {
  auto block = [&](auto chains_, int at) {
    constexpr int chains = decltype(chains_)::value;
    __m256 a[chains];
    for (int c = 0; c < chains; ++c) a[c] = _mm256_setzero_ps();
    for (int t = 0; t < ntaps; ++t) {
      const __m512d w = _mm512_set1_pd(k[t]);
      const double* p = line(t) + at;
      for (int c = 0; c < chains; ++c) {
        const __m512d v = _mm512_loadu_pd(p + 8 * c);
        a[c] = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(a[c]), _mm512_mul_pd(v, w)));
      }
    }
    for (int c = 0; c < chains; ++c) {
      if (trailing_zero)
        a[c] = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(a[c]), _mm512_setzero_pd()));
      _mm256_storeu_ps(dst + at + 8 * c, a[c]);
    }
  };
  for (; x + 32 <= end; x += 32) block(std::integral_constant<int, 4>{}, x);
  for (; x + 16 <= end; x += 16) block(std::integral_constant<int, 2>{}, x);
  for (; x + 8 <= end; x += 8) block(std::integral_constant<int, 1>{}, x);
  for (; x < end; ++x) {
    float a = 0.0f;
    for (int t = 0; t < ntaps; ++t) a = float(double(a) + line(t)[x] * k[t]);
    if (trailing_zero) a = float(double(a) + 0.0);
    dst[x] = a;
  }
}

inline void widen_volume_rows_in_par_v24(const float* src, double* dst, uint8_t* valid,
                                         int nx, size_t nrows) {
  const bool fp_env_ok = fp_env_rn_clean();
  #pragma omp for schedule(static)
  for (size_t r = 0; r < nrows; ++r)
    valid[r] = fp_env_ok && widen_line_v24(src + r * nx, dst + r * nx, nx);
}

constexpr int v24_max_wide_taps = 64;
inline bool conv_wide_ptrs_v24(const double* const* rows, bool wide_ok,
                               const std::vector<double>& k, float* dst, int xlo, int xhi,
                               bool trailing_zero) {
  if (!wide_ok || xhi - xlo < 8) return false;
  conv_prewidened_v24([&](int t) { return rows[t]; }, k.data(),
      static_cast<int>(k.size()), dst, xlo, xhi, trailing_zero);
  return true;
}
#else
constexpr int v24_max_wide_taps = 0;
#endif

// 4-chain AVX-512 1D contiguous X convolution over [x_lo, x_hi) (0 FMAs, exact per-tap fp32 round).
inline void conv_row_x_4chain(const float* bp, float* drow, const double* kx, int klen,
                              int x_lo, int x_hi, bool use_v22) {
  int x = x_lo;
#if defined(__AVX512F__)
  if (use_v22) {
    for (; x + 32 <= x_hi; x += 32) {
      __m256 vf0 = _mm256_setzero_ps();
      __m256 vf1 = _mm256_setzero_ps();
      __m256 vf2 = _mm256_setzero_ps();
      __m256 vf3 = _mm256_setzero_ps();
      for (int m = 0; m < klen; ++m) {
        const __m512d vk = _mm512_set1_pd(kx[m]);
        const float* p = bp + x + m;
        const __m512d s0 = _mm512_cvtps_pd(_mm256_loadu_ps(p));
        const __m512d s1 = _mm512_cvtps_pd(_mm256_loadu_ps(p + 8));
        const __m512d s2 = _mm512_cvtps_pd(_mm256_loadu_ps(p + 16));
        const __m512d s3 = _mm512_cvtps_pd(_mm256_loadu_ps(p + 24));
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(s0, vk)));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), _mm512_mul_pd(s1, vk)));
        vf2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf2), _mm512_mul_pd(s2, vk)));
        vf3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf3), _mm512_mul_pd(s3, vk)));
      }
      _mm256_storeu_ps(drow + x, vf0);
      _mm256_storeu_ps(drow + x + 8, vf1);
      _mm256_storeu_ps(drow + x + 16, vf2);
      _mm256_storeu_ps(drow + x + 24, vf3);
    }
    for (; x + 16 <= x_hi; x += 16) {
      __m256 vf0 = _mm256_setzero_ps();
      __m256 vf1 = _mm256_setzero_ps();
      for (int m = 0; m < klen; ++m) {
        const __m512d vk = _mm512_set1_pd(kx[m]);
        const float* p = bp + x + m;
        const __m512d s0 = _mm512_cvtps_pd(_mm256_loadu_ps(p));
        const __m512d s1 = _mm512_cvtps_pd(_mm256_loadu_ps(p + 8));
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(s0, vk)));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), _mm512_mul_pd(s1, vk)));
      }
      _mm256_storeu_ps(drow + x, vf0);
      _mm256_storeu_ps(drow + x + 8, vf1);
    }
  }
  for (; x + 8 <= x_hi; x += 8) {
    __m256 vf0 = _mm256_setzero_ps();
    for (int m = 0; m < klen; ++m) {
      const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(bp + x + m));
      const __m512d vk = _mm512_set1_pd(kx[m]);
      vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(vs, vk)));
    }
    _mm256_storeu_ps(drow + x, vf0);
  }
#endif
  for (; x < x_hi; ++x) {
    float val = 0.0f;
    for (int m = 0; m < klen; ++m) {
      val = static_cast<float>(double(val) + double(bp[x + m]) * kx[m]);
    }
    drow[x] = val;
  }
}

// 4-chain AVX-512 pointer-table Y/Z convolution over [x_lo, x_hi) (0 FMAs, exact per-tap fp32 round).
inline void conv_row_ptrs_4chain(const float* const* rptrs, const double* rks, int ntaps,
                                 float* drow, int x_lo, int x_hi,
                                 bool skipped_any_zero, bool use_v22) {
  int x = x_lo;
#if defined(__AVX512F__)
  const __m512d v_poszero = _mm512_setzero_pd();
  if (use_v22) {
    for (; x + 32 <= x_hi; x += 32) {
      __m256 vf0 = _mm256_setzero_ps();
      __m256 vf1 = _mm256_setzero_ps();
      __m256 vf2 = _mm256_setzero_ps();
      __m256 vf3 = _mm256_setzero_ps();
      for (int t = 0; t < ntaps; ++t) {
        const __m512d vk = _mm512_set1_pd(rks[t]);
        const float* rp = rptrs[t] + x;
        const __m512d s0 = _mm512_cvtps_pd(_mm256_loadu_ps(rp));
        const __m512d s1 = _mm512_cvtps_pd(_mm256_loadu_ps(rp + 8));
        const __m512d s2 = _mm512_cvtps_pd(_mm256_loadu_ps(rp + 16));
        const __m512d s3 = _mm512_cvtps_pd(_mm256_loadu_ps(rp + 24));
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(s0, vk)));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), _mm512_mul_pd(s1, vk)));
        vf2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf2), _mm512_mul_pd(s2, vk)));
        vf3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf3), _mm512_mul_pd(s3, vk)));
      }
      if (skipped_any_zero) {
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), v_poszero));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), v_poszero));
        vf2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf2), v_poszero));
        vf3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf3), v_poszero));
      }
      _mm256_storeu_ps(drow + x, vf0);
      _mm256_storeu_ps(drow + x + 8, vf1);
      _mm256_storeu_ps(drow + x + 16, vf2);
      _mm256_storeu_ps(drow + x + 24, vf3);
    }
    for (; x + 16 <= x_hi; x += 16) {
      __m256 vf0 = _mm256_setzero_ps();
      __m256 vf1 = _mm256_setzero_ps();
      for (int t = 0; t < ntaps; ++t) {
        const __m512d vk = _mm512_set1_pd(rks[t]);
        const float* rp = rptrs[t] + x;
        const __m512d s0 = _mm512_cvtps_pd(_mm256_loadu_ps(rp));
        const __m512d s1 = _mm512_cvtps_pd(_mm256_loadu_ps(rp + 8));
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(s0, vk)));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), _mm512_mul_pd(s1, vk)));
      }
      if (skipped_any_zero) {
        vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), v_poszero));
        vf1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf1), v_poszero));
      }
      _mm256_storeu_ps(drow + x, vf0);
      _mm256_storeu_ps(drow + x + 8, vf1);
    }
  }
  for (; x + 8 <= x_hi; x += 8) {
    __m256 vf0 = _mm256_setzero_ps();
    for (int t = 0; t < ntaps; ++t) {
      const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(rptrs[t] + x));
      const __m512d vk = _mm512_set1_pd(rks[t]);
      vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), _mm512_mul_pd(vs, vk)));
    }
    if (skipped_any_zero) {
      vf0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vf0), v_poszero));
    }
    _mm256_storeu_ps(drow + x, vf0);
  }
#endif
  for (; x < x_hi; ++x) {
    float val = 0.0f;
    for (int t = 0; t < ntaps; ++t) {
      val = static_cast<float>(double(val) + double(rptrs[t][x]) * rks[t]);
    }
    if (skipped_any_zero) val = static_cast<float>(double(val) + 0.0);
    drow[x] = val;
  }
}

// Single-pass X body (called either inside a fused parallel region or standalone).
inline void convolve_1d_x_in_par(const NEWIMAGE::volume<float>& src_vol,
                                 const float* src_ptr,
                                 float* dst_ptr,
                                 const double* kx,
                                 int klen,
                                 int32_t* out_xlo,
                                 int32_t* out_xhi,
                                 bool zero_extrap,
                                 bool kfin_rn,
                                 bool use_v22,
                                 std::vector<float>& buf,
                                 uint64_t& local_tot,
                                 uint64_t& local_skip) {
  const int nx = src_vol.xsize();
  const int ny = src_vol.ysize();
  const int nz = src_vol.zsize();
  const int midx = (klen - 1) / 2;
  const int buf_len = nx + klen - 1;
#if defined(__AVX512F__)
  const bool prewiden = klen >= 16 && kfin_rn && use_v22 && conv_prewiden_v24_enabled() && fp_env_rn_clean();
  std::vector<double> wide_x;
  if (prewiden) wide_x.resize(buf_len);
#endif
  const int64_t plane = int64_t(nx) * ny;
  if (static_cast<int>(buf.size()) < buf_len) buf.resize(static_cast<size_t>(buf_len), 0.0f);

  #pragma omp for collapse(2) schedule(dynamic, 8)
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      ++local_tot;
      const size_t row_idx = static_cast<size_t>(int64_t(z) * ny + y);
      const float* srow = src_ptr + z * plane + int64_t(y) * nx;
      float* drow = dst_ptr + z * plane + int64_t(y) * nx;

      if (klen <= 0) {
        std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
        if (out_xlo) { out_xlo[row_idx] = nx; out_xhi[row_idx] = 0; }
        ++local_skip;
        continue;
      }

      if (zero_extrap) {
        if (midx > 0) std::memset(buf.data(), 0, static_cast<size_t>(midx) * sizeof(float));
        std::memcpy(buf.data() + midx, srow, static_cast<size_t>(nx) * sizeof(float));
        const int right_n = buf_len - (midx + nx);
        if (right_n > 0) std::memset(buf.data() + midx + nx, 0, static_cast<size_t>(right_n) * sizeof(float));
      } else {
        for (int i = 0; i < midx; ++i) buf[i] = src_vol(i - midx, y, z);
        std::memcpy(buf.data() + midx, srow, static_cast<size_t>(nx) * sizeof(float));
        for (int i = midx + nx; i < buf_len; ++i) buf[i] = src_vol(i - midx, y, z);
      }

      int first_nz = 0, last_nz = buf_len - 1;
      if (kfin_rn) {
        find_nonzero_span(buf.data(), buf_len, first_nz, last_nz);
        if (last_nz < 0) {
          std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
          if (out_xlo) { out_xlo[row_idx] = nx; out_xhi[row_idx] = 0; }
          ++local_skip;
          continue;
        }
      }

      const int x_lo = std::max(0, first_nz - (klen - 1));
      const int x_hi = std::min(nx, last_nz + 1);
      if (x_lo > 0) std::memset(drow, 0, static_cast<size_t>(x_lo) * sizeof(float));
      if (x_hi < nx) std::memset(drow + x_hi, 0, static_cast<size_t>(nx - x_hi) * sizeof(float));

#if defined(__AVX512F__)
      if (prewiden && x_hi - x_lo >= 8 &&
          widen_line_v24(buf.data() + x_lo, wide_x.data() + x_lo, x_hi - x_lo + klen - 1)) {
        conv_prewidened_v24([&](int t) { return wide_x.data() + t; }, kx, klen, drow, x_lo, x_hi, false);
      } else
#endif
      conv_row_x_4chain(buf.data(), drow, kx, klen, x_lo, x_hi, use_v22);

      if (out_xlo) {
        int ofirst = 0, olast = -1;
        find_nonzero_span(drow + x_lo, x_hi - x_lo, ofirst, olast);
        if (olast < 0) {
          out_xlo[row_idx] = nx;
          out_xhi[row_idx] = 0;
        } else {
          out_xlo[row_idx] = x_lo + ofirst;
          out_xhi[row_idx] = x_lo + olast + 1;
        }
      }
    }
  }
}

// Single-pass Y body (called either inside a fused parallel region or standalone).
inline void convolve_1d_y_in_par(const NEWIMAGE::volume<float>& props_vol,
                                 const NEWIMAGE::volume<float>* ext_vol,
                                 const float* src_ptr,
                                 float* dst_ptr,
                                 const double* ky,
                                 int klen,
                                 const int32_t* in_xlo,
                                 const int32_t* in_xhi,
                                 int32_t* out_xlo,
                                 int32_t* out_xhi,
                                 bool zero_extrap,
                                 bool kfin_rn,
                                 bool use_v22,
                                 std::vector<const float*>& active_ptrs,
                                 std::vector<double>& active_k,
                                 std::vector<float>& ext_rows,
                                 uint64_t& local_tot,
                                 uint64_t& local_skip,
                                 const double* wide = nullptr,
                                 const uint8_t* wide_valid = nullptr) {
  const int nx = props_vol.xsize();
  const int ny = props_vol.ysize();
  const int nz = props_vol.zsize();
  const int midy = (klen - 1) / 2;
#if defined(__AVX512F__)
  const double* wide_worker = (wide && zero_extrap && kfin_rn && fp_env_rn_clean()) ? wide : nullptr;
#else
  (void)wide; (void)wide_valid;
#endif
  const int64_t plane = int64_t(nx) * ny;
  if (static_cast<int>(active_ptrs.capacity()) < klen) {
    active_ptrs.reserve(static_cast<size_t>(klen));
    active_k.reserve(static_cast<size_t>(klen));
  }

  #pragma omp for collapse(2) schedule(dynamic, 8)
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      ++local_tot;
      const size_t row_idx = static_cast<size_t>(int64_t(z) * ny + y);
      float* drow = dst_ptr + z * plane + int64_t(y) * nx;

      if (klen <= 0) {
        std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
        if (out_xlo) { out_xlo[row_idx] = nx; out_xhi[row_idx] = 0; }
        ++local_skip;
        continue;
      }

      active_ptrs.clear();
      active_k.clear();

      bool skipped_any_zero = false;
      int row_xlo = 0, row_xhi = nx;
#if defined(__AVX512F__)
      const double* wide_rows[v24_max_wide_taps];
      bool wide_ok = wide_worker != nullptr;
#endif

      if (zero_extrap && kfin_rn) {
        row_xlo = nx;
        row_xhi = 0;
        const int m_lo = std::max(0, midy - y);
        const int m_hi = std::min(klen, ny + midy - y);
        int m_first = m_hi, m_last = m_lo - 1;
        for (int m = m_lo; m < m_hi; ++m) {
          const int yy = y + m - midy;
          const size_t in_idx = static_cast<size_t>(int64_t(z) * ny + yy);
          const int ilo = in_xlo[in_idx];
          const int ihi = in_xhi[in_idx];
          if (ilo < ihi) {
            if (m_first == m_hi) m_first = m;
            m_last = m;
            if (ilo < row_xlo) row_xlo = ilo;
            if (ihi > row_xhi) row_xhi = ihi;
          }
        }
        if (m_first > m_last || row_xlo >= row_xhi) {
          std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
          if (out_xlo) { out_xlo[row_idx] = nx; out_xhi[row_idx] = 0; }
          ++local_skip;
          continue;
        }
        // Keep contiguous [m_first .. m_last] tap span so interior +0.0f runs stay in exact position;
        // only trailing omitted +0.0f taps (m_last + 1 < klen) can convert final -0.0f to +0.0f!
        for (int m = m_first; m <= m_last; ++m) {
          const int yy = y + m - midy;
          const size_t in_idx = static_cast<size_t>(int64_t(z) * ny + yy);
          active_ptrs.push_back(src_ptr + in_idx * nx);
          active_k.push_back(ky[m]);
#if defined(__AVX512F__)
          if (wide_ok) {
            wide_ok = wide_valid[in_idx] != 0;
            wide_rows[m - m_first] = wide_worker + in_idx * nx;
          }
#endif
        }
        skipped_any_zero = (m_last + 1 < klen);
        if (!use_v22) { row_xlo = 0; row_xhi = nx; }
      } else {
        ext_rows.resize(static_cast<size_t>(klen) * static_cast<size_t>(nx));
        for (int m = 0; m < klen; ++m) {
          const int yy = y + m - midy;
          if (yy >= 0 && yy < ny) {
            active_ptrs.push_back(src_ptr + z * plane + int64_t(yy) * nx);
          } else if (zero_extrap) {
            float* er = ext_rows.data() + static_cast<size_t>(m) * nx;
            std::memset(er, 0, static_cast<size_t>(nx) * sizeof(float));
            active_ptrs.push_back(er);
          } else {
            float* er = ext_rows.data() + static_cast<size_t>(m) * nx;
            for (int x = 0; x < nx; ++x) er[x] = (*ext_vol)(x, yy, z);
            active_ptrs.push_back(er);
          }
          active_k.push_back(ky[m]);
        }
      }

      if (row_xlo > 0) std::memset(drow, 0, static_cast<size_t>(row_xlo) * sizeof(float));
      if (row_xhi < nx) std::memset(drow + row_xhi, 0, static_cast<size_t>(nx - row_xhi) * sizeof(float));

#if defined(__AVX512F__)
      if (!conv_wide_ptrs_v24(wide_rows, wide_ok, active_k, drow, row_xlo, row_xhi, skipped_any_zero))
#endif
      conv_row_ptrs_4chain(active_ptrs.data(), active_k.data(), static_cast<int>(active_ptrs.size()),
                           drow, row_xlo, row_xhi, skipped_any_zero, use_v22);

      if (out_xlo) {
        int ofirst = 0, olast = -1;
        find_nonzero_span(drow + row_xlo, row_xhi - row_xlo, ofirst, olast);
        if (olast < 0) {
          out_xlo[row_idx] = nx;
          out_xhi[row_idx] = 0;
        } else {
          out_xlo[row_idx] = row_xlo + ofirst;
          out_xhi[row_idx] = row_xlo + olast + 1;
        }
      }
    }
  }
}

// Single-pass Z body (called either inside a fused parallel region or standalone).
inline void convolve_1d_z_in_par(const NEWIMAGE::volume<float>& props_vol,
                                 const NEWIMAGE::volume<float>* ext_vol,
                                 const float* src_ptr,
                                 float* dst_ptr,
                                 const double* kz,
                                 int klen,
                                 const int32_t* in_xlo,
                                 const int32_t* in_xhi,
                                 bool zero_extrap,
                                 bool kfin_rn,
                                 bool use_v22,
                                 std::vector<const float*>& active_ptrs,
                                 std::vector<double>& active_k,
                                 std::vector<float>& ext_rows,
                                 uint64_t& local_tot,
                                 uint64_t& local_skip,
                                 const double* wide = nullptr,
                                 const uint8_t* wide_valid = nullptr) {
  const int nx = props_vol.xsize();
  const int ny = props_vol.ysize();
  const int nz = props_vol.zsize();
  const int midz = (klen - 1) / 2;
#if defined(__AVX512F__)
  const double* wide_worker = (wide && zero_extrap && kfin_rn && fp_env_rn_clean()) ? wide : nullptr;
#else
  (void)wide; (void)wide_valid;
#endif
  const int64_t plane = int64_t(nx) * ny;
  if (static_cast<int>(active_ptrs.capacity()) < klen) {
    active_ptrs.reserve(static_cast<size_t>(klen));
    active_k.reserve(static_cast<size_t>(klen));
  }

  #pragma omp for collapse(2) schedule(dynamic, 8)
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      ++local_tot;
      float* drow = dst_ptr + z * plane + int64_t(y) * nx;

      if (klen <= 0) {
        std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
        ++local_skip;
        continue;
      }

      active_ptrs.clear();
      active_k.clear();

      bool skipped_any_zero = false;
      int row_xlo = 0, row_xhi = nx;
#if defined(__AVX512F__)
      const double* wide_rows[v24_max_wide_taps];
      bool wide_ok = wide_worker != nullptr;
#endif

      if (zero_extrap && kfin_rn) {
        row_xlo = nx;
        row_xhi = 0;
        const int m_lo = std::max(0, midz - z);
        const int m_hi = std::min(klen, nz + midz - z);
        int m_first = m_hi, m_last = m_lo - 1;
        for (int m = m_lo; m < m_hi; ++m) {
          const int zz = z + m - midz;
          const size_t in_idx = static_cast<size_t>(int64_t(zz) * ny + y);
          const int ilo = in_xlo[in_idx];
          const int ihi = in_xhi[in_idx];
          if (ilo < ihi) {
            if (m_first == m_hi) m_first = m;
            m_last = m;
            if (ilo < row_xlo) row_xlo = ilo;
            if (ihi > row_xhi) row_xhi = ihi;
          }
        }
        if (m_first > m_last || row_xlo >= row_xhi) {
          std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
          ++local_skip;
          continue;
        }
        for (int m = m_first; m <= m_last; ++m) {
          const int zz = z + m - midz;
          const size_t in_idx = static_cast<size_t>(int64_t(zz) * ny + y);
          active_ptrs.push_back(src_ptr + in_idx * nx);
          active_k.push_back(kz[m]);
#if defined(__AVX512F__)
          if (wide_ok) {
            wide_ok = wide_valid[in_idx] != 0;
            wide_rows[m - m_first] = wide_worker + in_idx * nx;
          }
#endif
        }
        skipped_any_zero = (m_last + 1 < klen);
        if (!use_v22) { row_xlo = 0; row_xhi = nx; }
      } else {
        ext_rows.resize(static_cast<size_t>(klen) * static_cast<size_t>(nx));
        for (int m = 0; m < klen; ++m) {
          const int zz = z + m - midz;
          if (zz >= 0 && zz < nz) {
            active_ptrs.push_back(src_ptr + zz * plane + int64_t(y) * nx);
          } else if (zero_extrap) {
            float* er = ext_rows.data() + static_cast<size_t>(m) * nx;
            std::memset(er, 0, static_cast<size_t>(nx) * sizeof(float));
            active_ptrs.push_back(er);
          } else {
            float* er = ext_rows.data() + static_cast<size_t>(m) * nx;
            for (int x = 0; x < nx; ++x) er[x] = (*ext_vol)(x, y, zz);
            active_ptrs.push_back(er);
          }
          active_k.push_back(kz[m]);
        }
      }

      if (row_xlo > 0) std::memset(drow, 0, static_cast<size_t>(row_xlo) * sizeof(float));
      if (row_xhi < nx) std::memset(drow + row_xhi, 0, static_cast<size_t>(nx - row_xhi) * sizeof(float));

#if defined(__AVX512F__)
      if (!conv_wide_ptrs_v24(wide_rows, wide_ok, active_k, drow, row_xlo, row_xhi, skipped_any_zero))
#endif
      conv_row_ptrs_4chain(active_ptrs.data(), active_k.data(), static_cast<int>(active_ptrs.size()),
                           drow, row_xlo, row_xhi, skipped_any_zero, use_v22);
    }
  }
}

// Core preallocated-destination separable 3D convolution driver (safe even when &dst == &source!).
inline void convolve_separable_into_raw(const NEWIMAGE::volume<float>& source_in,
                                        const double* kx, int kx_n,
                                        const double* ky, int ky_n,
                                        const double* kz, int kz_n,
                                        NEWIMAGE::volume<float>& dst,
                                        bool count_as_into) {
  const auto t0 = std::chrono::steady_clock::now();
  // Safe aliasing guard: if &dst == &source_in, copy source once before reinit/properties/writes.
  std::unique_ptr<NEWIMAGE::volume<float>> aliased_copy;
  if (&dst == &source_in) {
    aliased_copy = std::make_unique<NEWIMAGE::volume<float>>(source_in);
  }
  const NEWIMAGE::volume<float>& source = aliased_copy ? *aliased_copy : source_in;

  const int nx = source.xsize(), ny = source.ysize(), nz = source.zsize();
  if (dst.xsize() != nx || dst.ysize() != ny || dst.zsize() != nz) {
    dst.reinitialize(nx, ny, nz);
  }
  dst.copyproperties(source);
  if (nx <= 0 || ny <= 0 || nz <= 0) return;

  const int64_t plane = int64_t(nx) * ny;
  const size_t nv = static_cast<size_t>(plane * nz);
  const size_t nrows = static_cast<size_t>(int64_t(ny) * nz);
  const bool zero_extrap =
      (source.getextrapolationmethod() == NEWIMAGE::zeropad) &&
      (float_bits(source.getpadvalue()) == 0u);
  const bool rn_clean = fp_env_rn_clean();
  const bool kfin_x = rn_clean && kernel_all_finite_nonneg(kx, kx_n);
  const bool kfin_y = rn_clean && kernel_all_finite_nonneg(ky, ky_n);
  const bool kfin_z = rn_clean && kernel_all_finite_nonneg(kz, kz_n);
  const bool use_v23 = conv_v23_enabled();
  const bool use_v22 = conv_v22_enabled();

  ScratchLease lease;
  ConvScratch& sc = *lease.ptr;
  sc.ensure(nv, nrows, use_v23);

  std::unique_ptr<NEWIMAGE::volume<float>> ext_vol_y, ext_vol_z;
  const float* src_p = source.fbegin();
  float* buf_a = use_v23 ? sc.buf_a.data() : sc.fallback_a.data();
  float* buf_b = use_v23 ? sc.buf_b.data() : sc.fallback_b.data();
  float* dst_p = dst.nsfbegin();
  int32_t* xlo_a = sc.xlo_a.data();
  int32_t* xhi_a = sc.xhi_a.data();
  int32_t* xlo_b = sc.xlo_b.data();
  int32_t* xhi_b = sc.xhi_b.data();

  uint64_t rtot = 0, rskip = 0;
  const bool try_wide = zero_extrap && nx >= 8 && use_v22 && conv_prewiden_v24_enabled();
  const bool try_y = try_wide && kfin_y && ky_n >= 16 && ky_n <= v24_max_wide_taps;
  const bool try_z = try_wide && kfin_z && kz_n >= 16 && kz_n <= v24_max_wide_taps;
  // One persistent staging volume, reused only after each workshare barrier.
  const bool have_wide = (try_y || try_z) && sc.ensure_wide(nv, nrows);
  const bool wide_y = try_y && have_wide, wide_z = try_z && have_wide;
  double* wide = sc.wide_buf.get();
  uint8_t* wide_valid = sc.wide_valid.data();

  // Single fused OpenMP parallel region across X -> Y -> Z passes!
  // Implicit barriers after X and Y guarantee all reads of `source` complete before Z writes `dst`.
  #pragma omp parallel reduction(+:rtot, rskip)
  {
    std::vector<float> buf;
    std::vector<const float*> active_ptrs;
    std::vector<double> active_k;
    std::vector<float> ext_rows;

    convolve_1d_x_in_par(source, src_p, buf_a, kx, kx_n,
                         xlo_a, xhi_a, zero_extrap, kfin_x, use_v22, buf, rtot, rskip);

    if (!zero_extrap) {
      #pragma omp single
      {
        ext_vol_y = std::make_unique<NEWIMAGE::volume<float>>(nx, ny, nz);
        ext_vol_y->copyproperties(source);
        std::memcpy(ext_vol_y->nsfbegin(), buf_a, nv * sizeof(float));
      }
    }

#if defined(__AVX512F__)
    if (wide_y) widen_volume_rows_in_par_v24(buf_a, wide, wide_valid, nx, nrows);
#endif
    convolve_1d_y_in_par(source, ext_vol_y.get(), buf_a, buf_b, ky, ky_n,
                         xlo_a, xhi_a, xlo_b, xhi_b, zero_extrap, kfin_y, use_v22,
                         active_ptrs, active_k, ext_rows, rtot, rskip,
                         wide_y ? wide : nullptr, wide_valid);

    if (!zero_extrap) {
      #pragma omp single
      {
        ext_vol_z = std::make_unique<NEWIMAGE::volume<float>>(nx, ny, nz);
        ext_vol_z->copyproperties(source);
        std::memcpy(ext_vol_z->nsfbegin(), buf_b, nv * sizeof(float));
      }
    }

#if defined(__AVX512F__)
    if (wide_z) widen_volume_rows_in_par_v24(buf_b, wide, wide_valid, nx, nrows);
#endif
    convolve_1d_z_in_par(source, ext_vol_z.get(), buf_b, dst_p, kz, kz_n,
                         xlo_b, xhi_b, zero_extrap, kfin_z, use_v22,
                         active_ptrs, active_k, ext_rows, rtot, rskip,
                         wide_z ? wide : nullptr, wide_valid);
  }

  auto& st = cstats();
  {
    std::lock_guard<std::mutex> lk(st.mtx);
    if (count_as_into) st.sep_into_calls += 1;
    else st.sep_calls += 1;
    st.rows_total += rtot;
    st.rows_zero_skipped += rskip;
    st.wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
}

}  // namespace

namespace newimage_conv_v23 {

// Canonical exported zero-allocation preallocated separable convolution API
// (exact FP64 ColumnVector taps matching NEWIMAGE::convolve_separable<float>; used by FLIRT & FNIRT!).
void convolve_separable_into(const NEWIMAGE::volume<float>& source,
                             const NEWMAT::ColumnVector& kernelx,
                             const NEWMAT::ColumnVector& kernely,
                             const NEWMAT::ColumnVector& kernelz,
                             NEWIMAGE::volume<float>& dst) {
  const int kx_n = kernelx.Nrows(), ky_n = kernely.Nrows(), kz_n = kernelz.Nrows();
  std::vector<double> kxv(static_cast<size_t>(std::max(0, kx_n)));
  std::vector<double> kyv(static_cast<size_t>(std::max(0, ky_n)));
  std::vector<double> kzv(static_cast<size_t>(std::max(0, kz_n)));
  for (int i = 0; i < kx_n; ++i) kxv[static_cast<size_t>(i)] = kernelx(i + 1);
  for (int i = 0; i < ky_n; ++i) kyv[static_cast<size_t>(i)] = kernely(i + 1);
  for (int i = 0; i < kz_n; ++i) kzv[static_cast<size_t>(i)] = kernelz(i + 1);
  convolve_separable_into_raw(source, kxv.data(), kx_n, kyv.data(), ky_n, kzv.data(), kz_n, dst, true);
}

void convolve_separable_into(const NEWIMAGE::volume<float>& source,
                             const NEWIMAGE::volume<float>& kernelx,
                             const NEWIMAGE::volume<float>& kernely,
                             const NEWIMAGE::volume<float>& kernelz,
                             NEWIMAGE::volume<float>& dst) {
  const int kx_n = static_cast<int>(kernelx.nvoxels());
  const int ky_n = static_cast<int>(kernely.nvoxels());
  const int kz_n = static_cast<int>(kernelz.nvoxels());
  std::vector<double> kxv(static_cast<size_t>(std::max(0, kx_n)));
  std::vector<double> kyv(static_cast<size_t>(std::max(0, ky_n)));
  std::vector<double> kzv(static_cast<size_t>(std::max(0, kz_n)));
  const float* px = kernelx.fbegin();
  const float* py = kernely.fbegin();
  const float* pz = kernelz.fbegin();
  for (int i = 0; i < kx_n; ++i) kxv[static_cast<size_t>(i)] = static_cast<double>(px[i]);
  for (int i = 0; i < ky_n; ++i) kyv[static_cast<size_t>(i)] = static_cast<double>(py[i]);
  for (int i = 0; i < kz_n; ++i) kzv[static_cast<size_t>(i)] = static_cast<double>(pz[i]);
  convolve_separable_into_raw(source, kxv.data(), kx_n, kyv.data(), ky_n, kzv.data(), kz_n, dst, true);
}

void convolve_separable_into(const NEWIMAGE::volume<float>& source,
                             const NEWIMAGE::volume<double>& kernelx,
                             const NEWIMAGE::volume<double>& kernely,
                             const NEWIMAGE::volume<double>& kernelz,
                             NEWIMAGE::volume<float>& dst) {
  const int kx_n = static_cast<int>(kernelx.nvoxels());
  const int ky_n = static_cast<int>(kernely.nvoxels());
  const int kz_n = static_cast<int>(kernelz.nvoxels());
  convolve_separable_into_raw(source, kernelx.fbegin(), kx_n, kernely.fbegin(), ky_n, kernelz.fbegin(), kz_n, dst, true);
}

}  // namespace newimage_conv_v23

// Both ABIs are retained: v23 callers and Wave 7 patched callers share one path.
namespace newimage_conv_v24 {
void convolve_separable_into(const NEWIMAGE::volume<float>& source,
    const NEWMAT::ColumnVector& kx, const NEWMAT::ColumnVector& ky, const NEWMAT::ColumnVector& kz,
    NEWIMAGE::volume<float>& dst) {
  newimage_conv_v23::convolve_separable_into(source, kx, ky, kz, dst);
}

void convolve_separable_into(const NEWIMAGE::volume<float>& source,
    const NEWIMAGE::volume<float>& kx, const NEWIMAGE::volume<float>& ky, const NEWIMAGE::volume<float>& kz,
    NEWIMAGE::volume<float>& dst) {
  newimage_conv_v23::convolve_separable_into(source, kx, ky, kz, dst);
}

void convolve_separable_into(const NEWIMAGE::volume<float>& source,
    const NEWIMAGE::volume<double>& kx, const NEWIMAGE::volume<double>& ky, const NEWIMAGE::volume<double>& kz,
    NEWIMAGE::volume<float>& dst) {
  newimage_conv_v23::convolve_separable_into(source, kx, ky, kz, dst);
}
}  // namespace newimage_conv_v24

namespace NEWIMAGE {

// Explicit strong specialization overriding weak template in libfsl-newimage.so, flirt, fnirt, and post.
// Delegates directly to `newimage_conv_v23::convolve_separable_into` (one single verified implementation!).
template <>
volume<float> convolve_separable<float>(const volume<float>& source,
                                        const NEWMAT::ColumnVector& kernelx,
                                        const NEWMAT::ColumnVector& kernely,
                                        const NEWMAT::ColumnVector& kernelz) {
  volume<float> result(source.xsize(), source.ysize(), source.zsize());
  newimage_conv_v23::convolve_separable_into(source, kernelx, kernely, kernelz, result);
  return result;
}

// Explicit strong specialization for 1D/3D convolve<float, double>.
template <>
volume<float> convolve<float, double>(const volume<float>& source,
                                      const volume<double>& kernel) {
  const auto t0 = std::chrono::steady_clock::now();
  const int nx = source.xsize(), ny = source.ysize(), nz = source.zsize();
  const int kx = kernel.xsize(), ky = kernel.ysize(), kz = kernel.zsize();
  volume<float> result(nx, ny, nz);
  result.copyproperties(source);
  if (nx <= 0 || ny <= 0 || nz <= 0) return result;

  const bool zero_extrap =
      (source.getextrapolationmethod() == NEWIMAGE::zeropad) &&
      (float_bits(source.getpadvalue()) == 0u);
  const bool rn_clean = fp_env_rn_clean();
  const bool use_v22 = conv_v22_enabled();
  const size_t nrows = static_cast<size_t>(int64_t(ny) * nz);
  const int64_t plane = int64_t(nx) * ny;
  uint64_t rtot = 0, rskip = 0;

  if (ky == 1 && kz == 1) {
    std::vector<double> k(static_cast<size_t>(kx));
    for (int i = 0; i < kx; ++i) k[static_cast<size_t>(i)] = kernel.value(i, 0, 0);
    const bool kfin = rn_clean && kernel_all_finite_nonneg(k.data(), kx);
    #pragma omp parallel reduction(+:rtot, rskip)
    {
      std::vector<float> buf;
      convolve_1d_x_in_par(source, source.fbegin(), result.nsfbegin(), k.data(), kx,
                           nullptr, nullptr, zero_extrap, kfin, use_v22, buf, rtot, rskip);
    }
  } else if (kx == 1 && kz == 1) {
    std::vector<double> k(static_cast<size_t>(ky));
    for (int i = 0; i < ky; ++i) k[static_cast<size_t>(i)] = kernel.value(0, i, 0);
    const bool kfin = rn_clean && kernel_all_finite_nonneg(k.data(), ky);
    std::vector<int32_t> in_xlo(nrows, 0), in_xhi(nrows, nx);
    const float* sp = source.fbegin();
    #pragma omp parallel reduction(+:rtot, rskip)
    {
      if (zero_extrap && kfin && use_v22) {
        #pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < nz; ++z) {
          for (int y = 0; y < ny; ++y) {
            int f = 0, l = -1;
            find_nonzero_span(sp + z * plane + int64_t(y) * nx, nx, f, l);
            const size_t ridx = static_cast<size_t>(int64_t(z) * ny + y);
            in_xlo[ridx] = (l < 0) ? nx : f;
            in_xhi[ridx] = (l < 0) ? 0 : (l + 1);
          }
        }
      }
      std::vector<const float*> active_ptrs;
      std::vector<double> active_k;
      std::vector<float> ext_rows;
      convolve_1d_y_in_par(source, &source, sp, result.nsfbegin(), k.data(), ky,
                           in_xlo.data(), in_xhi.data(), nullptr, nullptr,
                           zero_extrap, kfin, use_v22,
                           active_ptrs, active_k, ext_rows, rtot, rskip);
    }
  } else if (kx == 1 && ky == 1) {
    std::vector<double> k(static_cast<size_t>(kz));
    for (int i = 0; i < kz; ++i) k[static_cast<size_t>(i)] = kernel.value(0, 0, i);
    const bool kfin = rn_clean && kernel_all_finite_nonneg(k.data(), kz);
    std::vector<int32_t> in_xlo(nrows, 0), in_xhi(nrows, nx);
    const float* sp = source.fbegin();
    #pragma omp parallel reduction(+:rtot, rskip)
    {
      if (zero_extrap && kfin && use_v22) {
        #pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < nz; ++z) {
          for (int y = 0; y < ny; ++y) {
            int f = 0, l = -1;
            find_nonzero_span(sp + z * plane + int64_t(y) * nx, nx, f, l);
            const size_t ridx = static_cast<size_t>(int64_t(z) * ny + y);
            in_xlo[ridx] = (l < 0) ? nx : f;
            in_xhi[ridx] = (l < 0) ? 0 : (l + 1);
          }
        }
      }
      std::vector<const float*> active_ptrs;
      std::vector<double> active_k;
      std::vector<float> ext_rows;
      convolve_1d_z_in_par(source, &source, sp, result.nsfbegin(), k.data(), kz,
                           in_xlo.data(), in_xhi.data(),
                           zero_extrap, kfin, use_v22,
                           active_ptrs, active_k, ext_rows, rtot, rskip);
    }
  } else {
    const int midx = (kx - 1) / 2, midy = (ky - 1) / 2, midz = (kz - 1) / 2;
    float* rptr = result.nsfbegin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
          float val = 0.0f;
          for (int mz = 0; mz < kz; ++mz) {
            for (int my = 0; my < ky; ++my) {
              for (int mx = 0; mx < kx; ++mx) {
                val = static_cast<float>(
                    double(val) + double(source(x + mx - midx, y + my - midy, z + mz - midz)) *
                                      kernel(mx, my, mz));
              }
            }
          }
          rptr[z * plane + int64_t(y) * nx + x] = val;
        }
      }
    }
  }

  auto& st = cstats();
  {
    std::lock_guard<std::mutex> lk(st.mtx);
    st.conv_calls += 1;
    st.rows_total += rtot;
    st.rows_zero_skipped += rskip;
    st.wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  return result;
}

}  // namespace NEWIMAGE
