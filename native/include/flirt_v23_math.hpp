#pragma once
// Wave 6 Sub-5s Bit-Exact FLIRT Mathematical Kernels (ZERO FMAs,
// -fno-fast-math -ffp-contract=off):
// 1. Two-level L1d-gated compact halo-tiled vtest support (AlignedFloatBuf, 5x5x5 512B / 9x9x9 729f)
// + uint8_t bindex_u8 inside RefRowBoundsCache (haloBrick_corner_eq_flat,
//    brick8Submask_zero_implies_bm64_zero, bindex_u8_eq_i32).
// 2. Microarch surgery: inline SSE4.1/AVX fast_floor/ceil (zero floorf@plt ZMM spills!),
// BinadeStepper16 hoisted intra-binade vpaddd stepping (hoisted_binade_chunk16_eq_seq),
//    masked tail tri_interp_reg16_masked, exact thread-local cached vtest.sampling_mat().i()
//    (FLIRT_V22_FAST_IAFF stays 0: NEVER approximate aff.i()!).
// 3. Chunked contiguous SlabArena workspace (ChunkParWorkspace) for K=24 dynamic Z-chunks,
// 4-byte unit-weight val_stream + rare 12-byte border stream (orderedChunks_replay_eq_zLoop,
//    valStream_splitBorder_eq_valEv), plus UF12 2x4 dynamic-handoff declaration
// (uf12_subteam_handoff_eq_seq).
// 4. Zero-copy preprocessing: blur_into via newimage_conv_v23::convolve_separable_into
// (conv_into_prealloc_eq_alloc), direct /dev/shm float32 NIfTI-1 reader
// (raw_nifti_f32_mmap_eq_newimage), and fused single-pass speculative vmin==0 fast_calc_cog.
// 5. All Astra 6.3 defensive guards preserved: MXCSR RN-even & no-FTZ/DAZ check once per call/worker,
//    raw uint32_t bit tests, FLT_MAX identity-resample bound, finite smoothsize > 0, no omp `if (...)`.

#include "NewNifti/NewNifti.h"
#include "armawrap/newmat.h"
#include "newimage/newimageall.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSE__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

// Exported by Builder C's shared_newimage_conv_v23.o (linked directly into flirt_v23).
// Exact FP64 ColumnVector taps; safe if &dst == &source; reinitializes dst only if dims mismatch.
namespace newimage_conv_v23 {
void convolve_separable_into(const NEWIMAGE::volume<float>& source,
                             const NEWMAT::ColumnVector& kernelx,
                             const NEWMAT::ColumnVector& kernely,
                             const NEWMAT::ColumnVector& kernelz,
                             NEWIMAGE::volume<float>& dst);
}

namespace flirt23 {

// ---------------------------------------------------------------------------
// 0. Wave 6 Env Toggles (all default ON; set =0 for instant ablation) + MXCSR
// ---------------------------------------------------------------------------
static inline bool env_default_on(const char* name) {
  const char* e = std::getenv(name);
  return !(e && e[0] == '0' && e[1] == '\0');
}

static inline bool env_default_off(const char* name) {
  const char* e = std::getenv(name);
  return (e && e[0] == '1' && e[1] == '\0');
}

inline bool toggle_halo_brick() {
  static const bool v = env_default_off("FLIRT_HALO_BRICK");
  return v;
}

inline int toggle_halo_mode() {
  static const int v = []() {
    const char* e = std::getenv("FLIRT_HALO_MODE");
    if (e && e[0] == '9' && e[1] == '\0') return 9;
    return 5;
  }();
  return v;
}

inline bool toggle_bindex_u8() {
  static const bool v = env_default_on("FLIRT_BINDEX_U8");
  return v;
}

inline bool toggle_micro() {
  static const bool v = env_default_off("FLIRT_V23_MICRO");
  return v;
}

inline bool toggle_2mm_v23() {
  static const bool v = env_default_on("FLIRT_2MM_V23");
  return v;
}

inline bool toggle_uf12_handoff() {
  static const bool v = env_default_on("FLIRT_UF12_HANDOFF");
  return v;
}

inline bool toggle_prep_v23() {
  static const bool v = env_default_on("FLIRT_PREP_V23");
  return v;
}

inline bool toggle_lpt_v23() {
  static const bool v = env_default_on("FLIRT_LPT_V23");
  return v;
}

// Check MXCSR once per call / worker thread: RN-even (bits 14:13 == 00), no FTZ (bit 15 == 0),
// no DAZ (bit 6 == 0) -> (_mm_getcsr() & 0xe040u) == 0u.
__attribute__((always_inline)) static inline bool check_rn_even_no_ftz_daz() {
#if defined(__SSE__)
  return (_mm_getcsr() & 0xe040u) == 0u;
#else
  return (std::fegetround() == FE_TONEAREST);
#endif
}

__attribute__((always_inline)) static inline uint32_t float_raw_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

// Inline single-instruction SSE4.1/AVX floor/ceil (eliminates floorf@plt / ceil@plt + ZMM spills!).
__attribute__((always_inline)) static inline float fast_floorf(float x) {
#if defined(__SSE4_1__) || defined(__AVX__)
  return _mm_cvtss_f32(_mm_floor_ss(_mm_setzero_ps(), _mm_set_ss(x)));
#else
  return std::floor(x);
#endif
}

__attribute__((always_inline)) static inline float fast_ceilf(float x) {
#if defined(__SSE4_1__) || defined(__AVX__)
  return _mm_cvtss_f32(_mm_ceil_ss(_mm_setzero_ps(), _mm_set_ss(x)));
#else
  return std::ceil(x);
#endif
}

__attribute__((always_inline)) static inline double fast_floord(double x) {
#if defined(__SSE4_1__) || defined(__AVX__)
  return _mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#else
  return std::floor(x);
#endif
}

__attribute__((always_inline)) static inline double fast_ceild(double x) {
#if defined(__SSE4_1__) || defined(__AVX__)
  return _mm_cvtsd_f64(_mm_ceil_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#else
  return std::ceil(x);
#endif
}

// Page-aligned (4 KiB) float buffer so every 512 B (5x5x5) halo brick fits in 1 single TLB page!
struct AlignedFloatBuf {
  float* ptr = nullptr;
  size_t count = 0;
  AlignedFloatBuf() = default;
  ~AlignedFloatBuf() { std::free(ptr); }
  AlignedFloatBuf(const AlignedFloatBuf&) = delete;
  AlignedFloatBuf& operator=(const AlignedFloatBuf&) = delete;
  AlignedFloatBuf(AlignedFloatBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
    o.ptr = nullptr;
    o.count = 0;
  }
  AlignedFloatBuf& operator=(AlignedFloatBuf&& o) noexcept {
    if (this != &o) {
      std::free(ptr);
      ptr = o.ptr;
      count = o.count;
      o.ptr = nullptr;
      o.count = 0;
    }
    return *this;
  }
  bool allocate(size_t n) {
    std::free(ptr);
    ptr = nullptr;
    count = 0;
    if (n == 0) return true;
    void* raw = nullptr;
    const size_t bytes = ((n * sizeof(float) + 4095u) / 4096u) * 4096u;
    if (::posix_memalign(&raw, 4096u, bytes) != 0 || !raw) return false;
    ptr = static_cast<float*>(raw);
    count = n;
    return true;
  }
  inline float* data() noexcept { return ptr; }
  inline const float* data() const noexcept { return ptr; }
  inline size_t size() const noexcept { return count; }
};

// ---------------------------------------------------------------------------
// 1. Exact IEEE-754 O(1) Binade Jump for repeated `acc += 1.0f`
// ---------------------------------------------------------------------------
__attribute__((always_inline)) static inline void binade_jump_add1(
    float& acc, uint32_t run, bool rn_even = true) {
  if (run == 0u) return;
  if (__builtin_expect(!rn_even || !(acc >= 0.0f) || !std::isfinite(acc), 0)) {
    for (uint32_t k = 0; k < run; ++k) acc += 1.0f;
    return;
  }
  if (acc < 1.0f) {
    acc += 1.0f;
    if (--run == 0u) return;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &acc, sizeof(bits));
  const int E = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (E >= 25) return;
  if (E == 24) {
    if (bits & 1u) acc += 1.0f;
    return;
  }
  const uint32_t shift = static_cast<uint32_t>(23 - E);
  const uint32_t M = (bits & 0x7FFFFFu) | 0x800000u;
  const uint32_t int_part = M >> shift;
  const uint64_t s = static_cast<uint64_t>(int_part) + static_cast<uint64_t>(run);
  if (s >= (1ULL << 24)) {
    acc = 16777216.0f;
    return;
  }
  const uint32_t s32 = static_cast<uint32_t>(s);
  const int E_new = 31 - __builtin_clz(s32);
  const uint32_t d = static_cast<uint32_t>(E_new - E);
  const uint32_t f = bits & ((1u << shift) - 1u);
  const uint32_t A = 1u << d;
  const uint32_t q = f >> d;
  const uint32_t r = f & (A - 1u);
  const uint32_t t = (2u * A) / 3u;
  const uint32_t inc = ((q & 1u) ? (r >= A - t) : (r > t)) ? 1u : 0u;
  const float sf = static_cast<float>(s32);
  uint32_t out_bits = 0;
  std::memcpy(&out_bits, &sf, sizeof(out_bits));
  out_bits += q + inc;
  std::memcpy(&acc, &out_bits, sizeof(acc));
}

__attribute__((always_inline)) static inline void binade_jump_add16(
    float& acc, bool rn_even = true) {
  if (__builtin_expect(rn_even && acc <= 16777200.0f && acc == fast_floorf(acc), 1)) {
    acc += 16.0f;
  } else {
    binade_jump_add1(acc, 16u, rn_even);
  }
}

// ---------------------------------------------------------------------------
// 2. Exact O(log n) Intra-Binade Jump + Hoisted 16-Wide `vpaddd` Stepper
// ---------------------------------------------------------------------------
__attribute__((always_inline)) static inline void advance_exact_o(
    float& o, float a, uint32_t n, bool rn_even = true) {
  if (n == 0u) return;
  if (a == 0.0f) {
    o += a;  // normalizes (-0.0f) + (+0.0f) -> +0.0f
    return;
  }
  if (__builtin_expect(!rn_even || n <= 4u || !std::isfinite(o) || !std::isfinite(a), 0)) {
    for (uint32_t k = 0; k < n; ++k) o += a;
    return;
  }
  while (n > 0u) {
    if (n <= 4u) {
      for (uint32_t k = 0; k < n; ++k) o += a;
      return;
    }
    const float s0 = o;
    const float s1 = s0 + a;
    const float s2 = s1 + a;
    uint32_t b0 = 0, b1 = 0, b2 = 0;
    std::memcpy(&b0, &s0, 4);
    std::memcpy(&b1, &s1, 4);
    std::memcpy(&b2, &s2, 4);
    const uint32_t e0 = b0 & 0xFF800000u;
    const uint32_t e1 = b1 & 0xFF800000u;
    const uint32_t e2 = b2 & 0xFF800000u;
    const uint32_t exp1 = (b1 >> 23) & 0xFFu;
    if (__builtin_expect(e0 == e1 && e1 == e2 && exp1 >= 1u && exp1 < 255u, 1)) {
      const int32_t d = static_cast<int32_t>(b2) - static_cast<int32_t>(b1);
      if (d == 0) {
        o = s1;
        return;
      } else if (d > 0) {
        const uint32_t b_hi = e1 | 0x7FFFFFu;
        const uint32_t ud = static_cast<uint32_t>(d);
        const uint32_t max_k = (b_hi - b1) / ud;
        if (max_k >= 1u) {
          const uint32_t k = std::min(n - 1u, max_k);
          const uint32_t b_new = b1 + k * ud;
          std::memcpy(&o, &b_new, 4);
          n -= (k + 1u);
          continue;
        }
      } else {
        // Keep result strictly >= e1 | 1u so intermediate exact sum stays strictly > 2^E!
        const uint32_t b_lo = e1 | 1u;
        const uint32_t ad = static_cast<uint32_t>(-d);
        if (b1 > b_lo) {
          const uint32_t max_k = (b1 - b_lo) / ad;
          if (max_k >= 1u) {
            const uint32_t k = std::min(n - 1u, max_k);
            const uint32_t b_new = b1 - k * ad;
            std::memcpy(&o, &b_new, 4);
            n -= (k + 1u);
            continue;
          }
        }
      }
    }
    o = s1;
    --n;
  }
}

__attribute__((always_inline)) static inline void advance_exact_o3(
    float& o1, float& o2, float& o3,
    float a11, float a21, float a31,
    uint32_t n, bool rn_even = true) {
  advance_exact_o(o1, a11, n, rn_even);
  advance_exact_o(o2, a21, n, rn_even);
  advance_exact_o(o3, a31, n, rn_even);
}

// Hoisted Intra-Binade Chunk-16 `vpaddd` coordinate generator (eliminates 48 serial vaddss
// + 3x STLF 4B->64B stalls per 16-voxel chunk!).
#if defined(__AVX512F__)
struct BinadeStepper16 {
  uint32_t rem_steps = 0u;
  __m512i v_cur{};
  __m512i v_inc16{};

  __attribute__((always_inline)) inline void init(float o, float a, bool rn_even_no_ftz_daz) {
    rem_steps = 0u;
    if (__builtin_expect(!rn_even_no_ftz_daz || !std::isfinite(o) || !std::isfinite(a), 0)) {
      return;
    }
    const uint32_t b0 = float_raw_bits(o);
    if (a == 0.0f) {
      if (b0 != 0x80000000u) {
        v_cur = _mm512_set1_epi32(static_cast<int>(b0));
        v_inc16 = _mm512_setzero_si512();
        rem_steps = 0x7FFFFFFFu;
      }
      return;
    }
    const float s1 = o + a;
    const float s2 = s1 + a;
    const uint32_t b1 = float_raw_bits(s1);
    const uint32_t b2 = float_raw_bits(s2);
    const uint32_t e0 = b0 & 0xFF800000u;
    const uint32_t e1 = b1 & 0xFF800000u;
    const uint32_t e2 = b2 & 0xFF800000u;
    const uint32_t exp1 = (b1 >> 23) & 0xFFu;
    if (__builtin_expect(e0 != e1 || e1 != e2 || exp1 == 0u || exp1 == 255u, 0)) {
      return;
    }
    const int32_t d01 = static_cast<int32_t>(b1) - static_cast<int32_t>(b0);
    const int32_t d12 = static_cast<int32_t>(b2) - static_cast<int32_t>(b1);
    // Require d01 == d12 so even on exact half-ULP ties, b0 already shares stable parity with b1..b_k!
    if (__builtin_expect(d01 != d12, 0)) {
      return;
    }
    uint32_t k_safe = 0u;
    if (d12 == 0) {
      k_safe = 0x7FFFFFFFu;
    } else if (d12 > 0) {
      const uint32_t b_hi = e1 | 0x7FFFFFu;
      k_safe = (b_hi - b0) / static_cast<uint32_t>(d12);
    } else {
      const uint32_t b_lo = e1 | 1u;
      if (b0 > b_lo) {
        k_safe = (b0 - b_lo) / static_cast<uint32_t>(-d12);
      }
    }
    if (k_safe < 16u) return;
    rem_steps = k_safe;
    const __m512i v_lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v_cur = _mm512_add_epi32(
        _mm512_set1_epi32(static_cast<int>(b0)),
        _mm512_mullo_epi32(v_lanes, _mm512_set1_epi32(d12)));
    v_inc16 = _mm512_set1_epi32(d12 * 16);
  }

  __attribute__((always_inline)) inline __m512 next16() {
    const __m512 out = _mm512_castsi512_ps(v_cur);
    v_cur = _mm512_add_epi32(v_cur, v_inc16);
    rem_steps -= 16u;
    return out;
  }

  __attribute__((always_inline)) inline float current_float() const {
    return _mm_cvtss_f32(_mm512_castps512_ps128(_mm512_castsi512_ps(v_cur)));
  }
};
#endif

// ---------------------------------------------------------------------------
// 3. Exact 3D Ray-AABB Empty-Segment Certification (inline floor/ceil!)
// ---------------------------------------------------------------------------
__attribute__((always_inline)) static inline bool certify_ray_outside_aabb(
    float o1, float o2, float o3,
    float a11, float a21, float a31,
    uint32_t N, double max_c,
    double L1, double U1, double L2, double U2, double L3, double U3) {
  const double drift = static_cast<double>(N) * (max_c * 1.5e-7) + 1.0e-4;
  const double dN = static_cast<double>(N);
  {
    const double s0 = static_cast<double>(o1);
    const double e = s0 + dN * static_cast<double>(a11);
    if ((s0 < L1 && e + drift < L1) || (s0 >= U1 && e - drift >= U1)) return true;
  }
  {
    const double s0 = static_cast<double>(o2);
    const double e = s0 + dN * static_cast<double>(a21);
    if ((s0 < L2 && e + drift < L2) || (s0 >= U2 && e - drift >= U2)) return true;
  }
  {
    const double s0 = static_cast<double>(o3);
    const double e = s0 + dN * static_cast<double>(a31);
    if ((s0 < L3 && e + drift < L3) || (s0 >= U3 && e - drift >= U3)) return true;
  }
  return false;
}

__attribute__((always_inline)) static inline bool propose_aabb_active_span(
    float o1, float o2, float o3,
    float a11, float a21, float a31,
    unsigned int xu0, unsigned int xu1, double max_c,
    double L1, double U1, double L2, double U2, double L3, double U3,
    unsigned int& xa0, unsigned int& xa1) {
  const unsigned int M = xu1 - xu0;
  const double pad = static_cast<double>(M) * (max_c * 2.5e-7) + 1.0e-3;
  double lo = 0.0, hi = static_cast<double>(M);
  auto clip_ax = [&](double o0, double a, double L, double U) -> bool {
    const double lo_v = L - pad;
    const double hi_v = U + pad;
    if (std::fabs(a) < 1.0e-12) {
      return (o0 >= lo_v && o0 <= hi_v);
    }
    double t1 = (lo_v - o0) / a;
    double t2 = (hi_v - o0) / a;
    if (t1 > t2) std::swap(t1, t2);
    if (t1 > lo) lo = t1;
    if (t2 < hi) hi = t2;
    return lo <= hi;
  };
  if (!clip_ax(static_cast<double>(o1), static_cast<double>(a11), L1, U1) ||
      !clip_ax(static_cast<double>(o2), static_cast<double>(a21), L2, U2) ||
      !clip_ax(static_cast<double>(o3), static_cast<double>(a31), L3, U3)) {
    xa0 = xu1 + 1u;
    xa1 = xu1;
    return false;
  }
  const unsigned int k0 = (lo <= 0.0) ? 0u : std::min(M, static_cast<unsigned int>(fast_floord(lo)));
  const unsigned int k1 = (hi >= static_cast<double>(M)) ? M : static_cast<unsigned int>(fast_ceild(hi));
  if (k0 > k1) {
    xa0 = xu1 + 1u;
    xa1 = xu1;
    return false;
  }
  xa0 = xu0 + k0;
  xa1 = xu0 + k1;
  return true;
}

static inline void compute_aabb_active_z_span(
    unsigned int rx, unsigned int ry, unsigned int rz,
    float a11, float a12, float a13, float a14,
    float a21, float a22, float a23, float a24,
    float a31, float a32, float a33, float a34,
    double L1, double U1, double L2, double U2, double L3, double U3,
    unsigned int& z_lo_out, unsigned int& z_hi_out) {
  if (rz == 0u || L1 >= U1 || L2 >= U2 || L3 >= U3) {
    z_lo_out = 1u;
    z_hi_out = 0u;
    return;
  }
  const double dx = static_cast<double>(rx > 0u ? rx - 1u : 0u);
  const double dy = static_cast<double>(ry > 0u ? ry - 1u : 0u);
  double zlo = 0.0, zhi = static_cast<double>(rz - 1u);
  auto clip_z = [&](double ax, double ay, double az, double a4, double L, double U) -> bool {
    const double x0 = dx * ax, y0 = dy * ay;
    const double min_xy = a4 + std::min(0.0, x0) + std::min(0.0, y0) - 1.0;
    const double max_xy = a4 + std::max(0.0, x0) + std::max(0.0, y0) + 1.0;
    if (std::fabs(az) < 1.0e-12) {
      return (max_xy >= L && min_xy <= U);
    }
    double t1 = (L - max_xy) / az;
    double t2 = (U - min_xy) / az;
    if (az < 0.0) {
      t1 = (U - min_xy) / az;
      t2 = (L - max_xy) / az;
    }
    if (t1 > zlo) zlo = t1;
    if (t2 < zhi) zhi = t2;
    return zlo <= zhi;
  };
  if (!clip_z(a11, a12, a13, a14, L1, U1) ||
      !clip_z(a21, a22, a23, a24, L2, U2) ||
      !clip_z(a31, a32, a33, a34, L3, U3)) {
    z_lo_out = 1u;
    z_hi_out = 0u;
    return;
  }
  z_lo_out = (zlo <= 0.0) ? 0u : std::min(rz - 1u, static_cast<unsigned int>(fast_floord(zlo)));
  z_hi_out = (zhi >= static_cast<double>(rz - 1u)) ? (rz - 1u) : static_cast<unsigned int>(fast_ceild(zhi));
}

// ---------------------------------------------------------------------------
// 4. Epoch Management, FastFlatBuf, Lock-Free RefRowBoundsCache (+ uint8_t bindex!)
// ---------------------------------------------------------------------------
template <typename T>
struct FastFlatBuf {
  static_assert(std::is_trivially_copyable<T>::value, "FastFlatBuf requires trivially copyable T");
  T* beg = nullptr;
  T* cur = nullptr;
  T* cap_end = nullptr;
  ~FastFlatBuf() { std::free(beg); }
  FastFlatBuf() = default;
  FastFlatBuf(const FastFlatBuf&) = delete;
  FastFlatBuf& operator=(const FastFlatBuf&) = delete;
  FastFlatBuf(FastFlatBuf&& o) noexcept : beg(o.beg), cur(o.cur), cap_end(o.cap_end) {
    o.beg = o.cur = o.cap_end = nullptr;
  }
  FastFlatBuf& operator=(FastFlatBuf&& o) noexcept {
    if (this != &o) {
      std::free(beg);
      beg = o.beg; cur = o.cur; cap_end = o.cap_end;
      o.beg = o.cur = o.cap_end = nullptr;
    }
    return *this;
  }
  inline void clear() noexcept { cur = beg; }
  void reserve(size_t n) {
    if (static_cast<size_t>(cap_end - beg) >= n) return;
    if (n > (SIZE_MAX / sizeof(T))) throw std::bad_alloc();
    const size_t sz = static_cast<size_t>(cur - beg);
    T* nb = static_cast<T*>(std::malloc(n * sizeof(T)));
    if (!nb) throw std::bad_alloc();
    if (sz > 0) std::memcpy(nb, beg, sz * sizeof(T));
    std::free(beg);
    beg = nb; cur = nb + sz; cap_end = nb + n;
  }
  __attribute__((noinline)) void grow_and_push(T v) {
    const size_t old_cap = static_cast<size_t>(cap_end - beg);
    reserve(old_cap ? (old_cap * 2u) : 128u);
    *cur++ = v;
  }
  inline void push_back(const T& v) {
    if (__builtin_expect(cur < cap_end, 1)) *cur++ = v;
    else grow_and_push(v);
  }
  inline const T* begin() const noexcept { return beg; }
  inline const T* end() const noexcept { return cur; }
};

inline std::atomic<uint64_t>& ref_bin_epoch_atomic() {
  static std::atomic<uint64_t> ep{1};
  return ep;
}
inline uint64_t ref_bin_epoch() {
  return ref_bin_epoch_atomic().load(std::memory_order_acquire);
}
inline void bump_ref_bin_epoch() {
  ref_bin_epoch_atomic().fetch_add(1, std::memory_order_acq_rel);
}

// Epoch-versioned per-row bin-0 bounds [row_b0_lo, row_b0_hi), z_nz, AND compact uint8_t bindex_u8!
struct RefRowBounds {
  uint64_t epoch = 0;
  const int* bindex_key = nullptr;
  unsigned int rx = 0, ry = 0, rz = 0;
  int no_bins = 0;
  bool has_u8 = false;
  std::vector<uint16_t> row_b0_lo;
  std::vector<uint16_t> row_b0_hi;
  std::vector<uint32_t> z_nz;
  std::vector<uint64_t> z_work_ps;
  std::vector<uint8_t> bindex_u8;  // 4x smaller (902 KB at 2mm, 116 KB at 4mm, 15 KB at 8mm!)
};

struct RefRowBoundsCache {
  std::mutex mtx;
  std::vector<std::shared_ptr<const RefRowBounds>> history;
  std::atomic<uint64_t> fast_ep{0};
  std::atomic<const int*> fast_bindex{nullptr};
  std::atomic<unsigned int> fast_rx{0}, fast_ry{0}, fast_rz{0};
  std::atomic<int> fast_nb{0};
  std::atomic<const RefRowBounds*> fast_ptr{nullptr};

  inline const RefRowBounds* get(
      const int* bindex, unsigned int rx, unsigned int ry, unsigned int rz, int no_bins = 256) {
    if (rx > 65535u) return nullptr;
    const uint64_t ep = ref_bin_epoch();
    if (__builtin_expect(
            fast_ep.load(std::memory_order_acquire) == ep &&
            fast_bindex.load(std::memory_order_relaxed) == bindex &&
            fast_rx.load(std::memory_order_relaxed) == rx &&
            fast_ry.load(std::memory_order_relaxed) == ry &&
            fast_rz.load(std::memory_order_relaxed) == rz &&
            fast_nb.load(std::memory_order_relaxed) == no_bins, 1)) {
      return fast_ptr.load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lk(mtx);
    if (fast_ep.load(std::memory_order_relaxed) == ep &&
        fast_bindex.load(std::memory_order_relaxed) == bindex &&
        fast_rx.load(std::memory_order_relaxed) == rx &&
        fast_ry.load(std::memory_order_relaxed) == ry &&
        fast_rz.load(std::memory_order_relaxed) == rz &&
        fast_nb.load(std::memory_order_relaxed) == no_bins) {
      return fast_ptr.load(std::memory_order_relaxed);
    }
    auto d = std::make_shared<RefRowBounds>();
    d->epoch = ep;
    d->bindex_key = bindex;
    d->rx = rx; d->ry = ry; d->rz = rz; d->no_bins = no_bins;
    const size_t nrows = static_cast<size_t>(rz) * ry;
    const size_t plane = static_cast<size_t>(rx) * ry;
    const size_t nv = static_cast<size_t>(rz) * plane;
    d->row_b0_lo.resize(nrows);
    d->row_b0_hi.resize(nrows);
    d->z_nz.assign(rz, 0u);
    d->z_work_ps.assign(static_cast<size_t>(rz) + 1u, 0ULL);

    const bool want_u8 = toggle_bindex_u8() && (no_bins > 0) && (no_bins <= 256);
    if (want_u8) {
      // +16 bytes padding so unaligned 16B SSE loads at row tails never read out of bounds!
      d->bindex_u8.resize(nv + 16u, 0u);
    }
    std::atomic<int> u8_bad{0};

    const bool allow_par =
#ifdef _OPENMP
        (!omp_in_parallel()) && (rz >= 16u && nv >= 32768u);
#else
        false;
#endif
    auto scan_z = [&](unsigned int z) {
      const size_t z_off = static_cast<size_t>(z) * plane;
      const size_t z_row = static_cast<size_t>(z) * ry;
      uint32_t nz_s = 0u;
      int lbad = 0;
      uint8_t* const u8_base = want_u8 ? (d->bindex_u8.data() + z_off) : nullptr;
      for (unsigned int y = 0; y < ry; ++y) {
        const size_t y_off = static_cast<size_t>(y) * rx;
        const int* row = bindex + z_off + y_off;
        if (u8_base) {
          uint8_t* u8_row = u8_base + y_off;
          unsigned int lo = rx, hi = 0u;
          for (unsigned int x = 0; x < rx; ++x) {
            const int b = row[x];
            if (__builtin_expect(static_cast<unsigned>(b) >= static_cast<unsigned>(no_bins), 0)) {
              lbad = 1;
            }
            u8_row[x] = static_cast<uint8_t>(b);
            if (b != 0) {
              if (lo == rx) lo = x;
              hi = x + 1u;
              ++nz_s;
            }
          }
          d->row_b0_lo[z_row + y] = static_cast<uint16_t>(lo);
          d->row_b0_hi[z_row + y] = static_cast<uint16_t>(hi);
        } else {
          unsigned int lo = 0u;
          while (lo < rx && row[lo] == 0) ++lo;
          unsigned int hi = 0u;
          if (lo < rx) {
            unsigned int k = rx;
            while (k > lo && row[k - 1u] == 0) --k;
            hi = k;
            for (unsigned int x = lo; x < hi; ++x) {
              if (row[x] != 0) ++nz_s;
            }
          }
          d->row_b0_lo[z_row + y] = static_cast<uint16_t>(lo);
          d->row_b0_hi[z_row + y] = static_cast<uint16_t>(hi);
        }
      }
      if (lbad) u8_bad.store(1, std::memory_order_relaxed);
      d->z_nz[z] = nz_s;
    };
    if (allow_par) {
      #pragma omp parallel for schedule(static)
      for (unsigned int z = 0; z < rz; ++z) scan_z(z);
    } else {
      for (unsigned int z = 0; z < rz; ++z) scan_z(z);
    }
    if (want_u8 && u8_bad.load(std::memory_order_relaxed) == 0) {
      d->has_u8 = true;
    } else {
      d->has_u8 = false;
      d->bindex_u8.clear();
      d->bindex_u8.shrink_to_fit();
    }
    for (unsigned int z = 0; z < rz; ++z) {
      d->z_work_ps[z + 1u] = d->z_work_ps[z] + 1ULL + 4ULL * static_cast<uint64_t>(d->z_nz[z]);
    }
    const RefRowBounds* raw = d.get();
    history.push_back(std::move(d));
    fast_bindex.store(bindex, std::memory_order_relaxed);
    fast_rx.store(rx, std::memory_order_relaxed);
    fast_ry.store(ry, std::memory_order_relaxed);
    fast_rz.store(rz, std::memory_order_relaxed);
    fast_nb.store(no_bins, std::memory_order_relaxed);
    fast_ptr.store(raw, std::memory_order_release);
    fast_ep.store(ep, std::memory_order_release);
    return raw;
  }
};

inline RefRowBoundsCache& ref_row_bounds_cache() {
  static RefRowBoundsCache c;
  return c;
}

// O(1) bin-0 split helpers for empty-vtest segments [x0, x1)
__attribute__((always_inline)) static inline void emit_empty_seg_serial(
    float* __restrict__ numy, const int* __restrict__ brow,
    unsigned int x0, unsigned int x1, unsigned int r_lo, unsigned int r_hi,
    bool rn_even = true) {
  if (x0 >= x1) return;
  const unsigned int m0 = (r_lo <= x0) ? x0 : ((r_lo >= x1) ? x1 : r_lo);
  const unsigned int m1 = (r_hi <= m0) ? m0 : ((r_hi >= x1) ? x1 : r_hi);
  if (m0 > x0) binade_jump_add1(numy[0], m0 - x0, rn_even);
  for (unsigned int x = m0; x < m1; ++x) numy[brow[x]] += 1.0f;
  if (x1 > m1) binade_jump_add1(numy[0], x1 - m1, rn_even);
}

__attribute__((always_inline)) static inline void emit_empty_seg_runs(
    uint32_t* __restrict__ runs, const int* __restrict__ brow,
    unsigned int x0, unsigned int x1, unsigned int r_lo, unsigned int r_hi) {
  if (x0 >= x1) return;
  const unsigned int m0 = (r_lo <= x0) ? x0 : ((r_lo >= x1) ? x1 : r_lo);
  const unsigned int m1 = (r_hi <= m0) ? m0 : ((r_hi >= x1) ? x1 : r_hi);
  if (m0 > x0) runs[0] += (m0 - x0);
  for (unsigned int x = m0; x < m1; ++x) ++runs[brow[x]];
  if (x1 > m1) runs[0] += (x1 - m1);
}

__attribute__((always_inline)) static inline void emit_empty_seg_runs_u8(
    uint32_t* __restrict__ runs, const uint8_t* __restrict__ brow,
    unsigned int x0, unsigned int x1, unsigned int r_lo, unsigned int r_hi) {
  if (x0 >= x1) return;
  const unsigned int m0 = (r_lo <= x0) ? x0 : ((r_lo >= x1) ? x1 : r_lo);
  const unsigned int m1 = (r_hi <= m0) ? m0 : ((r_hi >= x1) ? x1 : r_hi);
  if (m0 > x0) runs[0] += (m0 - x0);
  for (unsigned int x = m0; x < m1; ++x) ++runs[brow[x]];
  if (x1 > m1) runs[0] += (x1 - m1);
}

// ---------------------------------------------------------------------------
// 5. Register-Direct 8x vpgatherdq 16-Wide Trilinear (Full + Masked Tail, ZERO FMA)
// ---------------------------------------------------------------------------
// Works identically on flat tv (stride_y=tx, stride_z=tplane), Mode-5 halo (5, 25), Mode-9 halo (9, 81)!
#if defined(__AVX512F__)
__attribute__((always_inline)) static inline __m512 tri_interp_reg16(
    const float* __restrict__ base, int64_t stride_y, int64_t stride_z,
    __m512i voff, __m512 vdx, __m512 vdy, __m512 vdz) {
  const __m256i off_lo = _mm512_castsi512_si256(voff);
  const __m256i off_hi = _mm512_extracti32x8_epi32(voff, 1);
  const float* const tv_y  = base + stride_y;
  const float* const tv_z  = base + stride_z;
  const float* const tv_yz = base + stride_z + stride_y;

  const __m512 p00_lo = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_lo, base, 4));
  const __m512 p00_hi = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_hi, base, 4));
  const __m512 p10_lo = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_lo, tv_y, 4));
  const __m512 p10_hi = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_hi, tv_y, 4));
  const __m512 p01_lo = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_lo, tv_z, 4));
  const __m512 p01_hi = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_hi, tv_z, 4));
  const __m512 p11_lo = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_lo, tv_yz, 4));
  const __m512 p11_hi = _mm512_castsi512_ps(_mm512_i32gather_epi64(off_hi, tv_yz, 4));

  const __m512i v_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i v_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

  const __m512 v000 = _mm512_permutex2var_ps(p00_lo, v_even, p00_hi);
  const __m512 v100 = _mm512_permutex2var_ps(p00_lo, v_odd,  p00_hi);
  const __m512 v010 = _mm512_permutex2var_ps(p10_lo, v_even, p10_hi);
  const __m512 v110 = _mm512_permutex2var_ps(p10_lo, v_odd,  p10_hi);
  const __m512 v001 = _mm512_permutex2var_ps(p01_lo, v_even, p01_hi);
  const __m512 v101 = _mm512_permutex2var_ps(p01_lo, v_odd,  p01_hi);
  const __m512 v011 = _mm512_permutex2var_ps(p11_lo, v_even, p11_hi);
  const __m512 v111 = _mm512_permutex2var_ps(p11_lo, v_odd,  p11_hi);

  // Strict non-contracted float32 order (ZERO FMAs!)
  const __m512 t1 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v100, v000), vdx), v000);
  const __m512 t2 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v101, v001), vdx), v001);
  const __m512 t3 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v110, v010), vdx), v010);
  const __m512 t4 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v111, v011), vdx), v011);
  const __m512 t5 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t3, t1), vdy), t1);
  const __m512 t6 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t4, t2), vdy), t2);
  return _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t6, t5), vdz), t5);
}

// Masked tail 1..15 trilinear (kills scalar 8mm/4mm row tails; skips hi-half gathers if cnt <= 8!).
__attribute__((always_inline)) static inline __m512 tri_interp_reg16_masked(
    const float* __restrict__ base, int64_t stride_y, int64_t stride_z,
    __m512i voff, __m512 vdx, __m512 vdy, __m512 vdz, __mmask16 kmask) {
  const __mmask8 k_lo = static_cast<__mmask8>(kmask & 0xFFu);
  const __mmask8 k_hi = static_cast<__mmask8>((kmask >> 8) & 0xFFu);
  const __m256i off_lo = _mm512_castsi512_si256(voff);
  const __m256i off_hi = _mm512_extracti32x8_epi32(voff, 1);
  const float* const tv_y  = base + stride_y;
  const float* const tv_z  = base + stride_z;
  const float* const tv_yz = base + stride_z + stride_y;
  const __m512i vzero = _mm512_setzero_si512();

  const __m512 p00_lo = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_lo, off_lo, base, 4));
  const __m512 p10_lo = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_lo, off_lo, tv_y, 4));
  const __m512 p01_lo = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_lo, off_lo, tv_z, 4));
  const __m512 p11_lo = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_lo, off_lo, tv_yz, 4));

  __m512 p00_hi = _mm512_setzero_ps();
  __m512 p10_hi = _mm512_setzero_ps();
  __m512 p01_hi = _mm512_setzero_ps();
  __m512 p11_hi = _mm512_setzero_ps();
  if (k_hi != 0) {
    p00_hi = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_hi, off_hi, base, 4));
    p10_hi = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_hi, off_hi, tv_y, 4));
    p01_hi = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_hi, off_hi, tv_z, 4));
    p11_hi = _mm512_castsi512_ps(_mm512_mask_i32gather_epi64(vzero, k_hi, off_hi, tv_yz, 4));
  }

  const __m512i v_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i v_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

  const __m512 v000 = _mm512_permutex2var_ps(p00_lo, v_even, p00_hi);
  const __m512 v100 = _mm512_permutex2var_ps(p00_lo, v_odd,  p00_hi);
  const __m512 v010 = _mm512_permutex2var_ps(p10_lo, v_even, p10_hi);
  const __m512 v110 = _mm512_permutex2var_ps(p10_lo, v_odd,  p10_hi);
  const __m512 v001 = _mm512_permutex2var_ps(p01_lo, v_even, p01_hi);
  const __m512 v101 = _mm512_permutex2var_ps(p01_lo, v_odd,  p01_hi);
  const __m512 v011 = _mm512_permutex2var_ps(p11_lo, v_even, p11_hi);
  const __m512 v111 = _mm512_permutex2var_ps(p11_lo, v_odd,  p11_hi);

  const __m512 t1 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v100, v000), vdx), v000);
  const __m512 t2 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v101, v001), vdx), v001);
  const __m512 t3 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v110, v010), vdx), v010);
  const __m512 t4 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v111, v011), vdx), v011);
  const __m512 t5 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t3, t1), vdy), t1);
  const __m512 t6 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t4, t2), vdy), t2);
  return _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t6, t5), vdz), t5);
}
#endif

// ---------------------------------------------------------------------------
// 6. Exact `fast_iaffbig`: NEVER approximate `aff.i()` (FLIRT_V22_FAST_IAFF=0);
//    ONLY cache exact `vtest.sampling_mat().i()` & `vref.sampling_mat()`!
// ---------------------------------------------------------------------------
static inline void fast_iaffbig(
    const NEWIMAGE::volume<float>& vref,
    const NEWIMAGE::volume<float>& vtest,
    const NEWMAT::Matrix& aff,
    float& a11, float& a12, float& a13, float& a14,
    float& a21, float& a22, float& a23, float& a24,
    float& a31, float& a32, float& a33, float& a34) {
  if (__builtin_expect(toggle_micro(), 1)) {
    struct CachedMat {
      bool valid = false;
      uint32_t dx = 0, dy = 0, dz = 0;
      NEWMAT::Matrix mat;
    };
    static thread_local CachedMat tl_test_inv;
    static thread_local CachedMat tl_ref_smat;

    const uint32_t tdx = float_raw_bits(vtest.xdim());
    const uint32_t tdy = float_raw_bits(vtest.ydim());
    const uint32_t tdz = float_raw_bits(vtest.zdim());
    if (__builtin_expect(!tl_test_inv.valid || tl_test_inv.dx != tdx ||
                             tl_test_inv.dy != tdy || tl_test_inv.dz != tdz, 0)) {
      tl_test_inv.mat = vtest.sampling_mat().i();
      tl_test_inv.dx = tdx;
      tl_test_inv.dy = tdy;
      tl_test_inv.dz = tdz;
      tl_test_inv.valid = true;
    }

    const uint32_t rdx = float_raw_bits(vref.xdim());
    const uint32_t rdy = float_raw_bits(vref.ydim());
    const uint32_t rdz = float_raw_bits(vref.zdim());
    if (__builtin_expect(!tl_ref_smat.valid || tl_ref_smat.dx != rdx ||
                             tl_ref_smat.dy != rdy || tl_ref_smat.dz != rdz, 0)) {
      tl_ref_smat.mat = vref.sampling_mat();
      tl_ref_smat.dx = rdx;
      tl_ref_smat.dy = rdy;
      tl_ref_smat.dz = rdz;
      tl_ref_smat.valid = true;
    }

    // Exact stock aff.i() + exact left-to-right NEWMAT Matrix product!
    NEWMAT::Matrix iaffbig = tl_test_inv.mat * aff.i() * tl_ref_smat.mat;
    a11 = iaffbig(1, 1); a12 = iaffbig(1, 2); a13 = iaffbig(1, 3); a14 = iaffbig(1, 4);
    a21 = iaffbig(2, 1); a22 = iaffbig(2, 2); a23 = iaffbig(2, 3); a24 = iaffbig(2, 4);
    a31 = iaffbig(3, 1); a32 = iaffbig(3, 2); a33 = iaffbig(3, 3); a34 = iaffbig(3, 4);
    return;
  }
  NEWMAT::Matrix iaffbig = vtest.sampling_mat().i() * aff.i() * vref.sampling_mat();
  NEWMAT::Matrix iaff = iaffbig.SubMatrix(1, 3, 1, 3);
  a11 = iaff(1, 1); a12 = iaff(1, 2); a13 = iaff(1, 3); a14 = iaffbig(1, 4);
  a21 = iaff(2, 1); a22 = iaff(2, 2); a23 = iaff(2, 3); a24 = iaffbig(2, 4);
  a31 = iaff(3, 1); a32 = iaff(3, 2); a33 = iaff(3, 3); a34 = iaffbig(3, 4);
}

// ---------------------------------------------------------------------------
// 7. Fused 8c OpenMP Finite Min/Max + Exact `fast_robustlimits(vol)`
// ---------------------------------------------------------------------------
static inline bool fast_finite_minmax(const float* p, size_t nv, float& out_min, float& out_max) {
  if (nv == 0u) return false;
  float g_min = std::numeric_limits<float>::infinity();
  float g_max = -std::numeric_limits<float>::infinity();
  int g_bad = 0;
  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (nv >= 32768u);
#else
      false;
#endif
  auto scan_range = [&](size_t i0, size_t i1, float& lmin, float& lmax, int& lbad) {
    size_t i = i0;
#if defined(__AVX512F__)
    if (i1 - i0 >= 16u) {
      __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::infinity());
      __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
      const __m512i v_expmask = _mm512_set1_epi32(0x7F800000);
      const __m512i v_negzero = _mm512_set1_epi32(static_cast<int>(0x80000000u));
      uint32_t bad_bits = 0u;
      for (; i + 16u <= i1; i += 16u) {
        const __m512 v = _mm512_loadu_ps(p + i);
        const __m512i vi = _mm512_castps_si512(v);
        const __mmask16 km_nf = _mm512_cmp_epi32_mask(_mm512_and_si512(vi, v_expmask), v_expmask, _MM_CMPINT_EQ);
        const __mmask16 km_nz = _mm512_cmp_epi32_mask(vi, v_negzero, _MM_CMPINT_EQ);
        bad_bits |= static_cast<uint32_t>(km_nf | km_nz);
        vmin = _mm512_min_ps(vmin, v);
        vmax = _mm512_max_ps(vmax, v);
      }
      if (bad_bits) lbad = 1;
      alignas(64) float amin[16], amax[16];
      _mm512_store_ps(amin, vmin);
      _mm512_store_ps(amax, vmax);
      for (int l = 0; l < 16; ++l) {
        if (amin[l] < lmin) lmin = amin[l];
        if (amax[l] > lmax) lmax = amax[l];
      }
    }
#endif
    for (; i < i1; ++i) {
      const float v = p[i];
      const uint32_t u = float_raw_bits(v);
      if ((u & 0x7F800000u) == 0x7F800000u || u == 0x80000000u) lbad = 1;
      if (v < lmin) lmin = v;
      if (v > lmax) lmax = v;
    }
  };
  if (allow_par) {
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nth = omp_get_num_threads();
      const size_t i0 = (nv * static_cast<size_t>(tid)) / static_cast<size_t>(nth);
      const size_t i1 = (nv * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nth);
      float lmin = std::numeric_limits<float>::infinity();
      float lmax = -std::numeric_limits<float>::infinity();
      int lbad = 0;
      scan_range(i0, i1, lmin, lmax, lbad);
      #pragma omp critical
      {
        if (lbad) g_bad = 1;
        if (lmin < g_min) g_min = lmin;
        if (lmax > g_max) g_max = lmax;
      }
    }
  } else {
    scan_range(0u, nv, g_min, g_max, g_bad);
  }
  if (g_bad || !std::isfinite(g_min) || !std::isfinite(g_max)) return false;
  out_min = g_min;
  out_max = g_max;
  return true;
}

static inline std::vector<float> fast_robustlimits(const NEWIMAGE::volume<float>& vol) {
  const size_t nv = static_cast<size_t>(vol.totalElements());
  if (nv == 0u) return vol.robustlimits(NEWIMAGE::volume<float>());
  const float* const p = vol.fbegin();
  float orig_min = 0.0f, orig_max = 0.0f;
  if (!fast_finite_minmax(p, nv, orig_min, orig_max)) {
    return vol.robustlimits(NEWIMAGE::volume<float>());
  }
  constexpr int HISTOGRAM_BINS = 1000;
  constexpr int MAX_PASSES = 10;
  int top_bin = 0, bottom_bin = 0, pass = 1;
  int lowest_bin = 0, highest_bin = HISTOGRAM_BINS - 1;
  float thresh98 = 0.0f, thresh2 = 0.0f;
  float cur_min = orig_min, cur_max = orig_max;
  int64_t hist[HISTOGRAM_BINS];

  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (nv >= 32768u);
#else
      false;
#endif
  int nthr = 1;
#ifdef _OPENMP
  if (allow_par) nthr = std::max(1, omp_get_max_threads());
#endif
  std::vector<int64_t> tl_hists(static_cast<size_t>(nthr) * HISTOGRAM_BINS);

  while ((pass == 1) ||
         (static_cast<double>(static_cast<float>(thresh98 - thresh2)) <
          (static_cast<double>(static_cast<float>(cur_max - cur_min)) / 10.0))) {
    if (pass > 1) {
      bottom_bin = std::max(bottom_bin - 1, 0);
      top_bin = std::min(top_bin + 1, HISTOGRAM_BINS - 1);
      const float range_f = static_cast<float>(cur_max - cur_min);
      const float tmpmin = static_cast<float>(
          static_cast<double>(cur_min) +
          (static_cast<double>(bottom_bin) / static_cast<double>(HISTOGRAM_BINS)) * static_cast<double>(range_f));
      cur_max = static_cast<float>(
          static_cast<double>(cur_min) +
          (static_cast<double>(top_bin + 1) / static_cast<double>(HISTOGRAM_BINS)) * static_cast<double>(range_f));
      cur_min = tmpmin;
    }
    if (pass == MAX_PASSES || cur_min == cur_max) {
      cur_min = orig_min;
      cur_max = orig_max;
    }
    int64_t validsize = -1;
    if (cur_max > cur_min) {
      const float fdiff = static_cast<float>(cur_max - cur_min);
      const double fA = static_cast<double>(HISTOGRAM_BINS) / static_cast<double>(fdiff);
      const double fB = (static_cast<double>(HISTOGRAM_BINS) * static_cast<double>(static_cast<float>(-cur_min))) /
                        static_cast<double>(fdiff);
      const bool int_safe = std::isfinite(fA) && std::isfinite(fB) &&
                            std::fabs(fA * static_cast<double>(orig_max) + fB) < 2.0e9 &&
                            std::fabs(fA * static_cast<double>(orig_min) + fB) < 2.0e9;

      auto fill_chunk = [&](size_t i0, size_t i1, int64_t* lh) {
        std::memset(lh, 0, HISTOGRAM_BINS * sizeof(int64_t));
        size_t i = i0;
#if defined(__AVX512F__)
        if (int_safe && (i1 - i0 >= 8u)) {
          const __m512d vfA = _mm512_set1_pd(fA);
          const __m512d vfB = _mm512_set1_pd(fB);
          const __m256i vzero = _mm256_setzero_si256();
          const __m256i vmaxb = _mm256_set1_epi32(HISTOGRAM_BINS - 1);
          alignas(32) int idx8[8];
          for (; i + 8u <= i1; i += 8u) {
            const __m256 vf = _mm256_loadu_ps(p + i);
            const __m512d vd = _mm512_cvtps_pd(vf);
            const __m512d vlin = _mm512_add_pd(_mm512_mul_pd(vfA, vd), vfB);
            __m256i vi = _mm512_cvttpd_epi32(vlin);
            vi = _mm256_max_epi32(vzero, _mm256_min_epi32(vi, vmaxb));
            _mm256_store_si256(reinterpret_cast<__m256i*>(idx8), vi);
            ++lh[idx8[0]]; ++lh[idx8[1]]; ++lh[idx8[2]]; ++lh[idx8[3]];
            ++lh[idx8[4]]; ++lh[idx8[5]]; ++lh[idx8[6]]; ++lh[idx8[7]];
          }
        }
#endif
        for (; i < i1; ++i) {
          const double vlin = fA * static_cast<double>(p[i]) + fB;
          int b = 0;
          if (vlin >= static_cast<double>(HISTOGRAM_BINS - 1)) b = HISTOGRAM_BINS - 1;
          else if (vlin > 0.0) b = static_cast<int>(vlin);
          ++lh[b];
        }
      };

      if (allow_par && nthr > 1) {
        int actual_t = 1;
        #pragma omp parallel num_threads(nthr)
        {
          const int tid = omp_get_thread_num();
          const int nt = omp_get_num_threads();
          if (tid == 0) actual_t = nt;
          const size_t i0 = (nv * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
          const size_t i1 = (nv * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
          fill_chunk(i0, i1, tl_hists.data() + static_cast<size_t>(tid) * HISTOGRAM_BINS);
        }
        std::memset(hist, 0, sizeof(hist));
        for (int t = 0; t < actual_t; ++t) {
          const int64_t* lh = tl_hists.data() + static_cast<size_t>(t) * HISTOGRAM_BINS;
          for (int b = 0; b < HISTOGRAM_BINS; ++b) hist[b] += lh[b];
        }
      } else {
        fill_chunk(0u, nv, hist);
      }
      validsize = static_cast<int64_t>(nv);
    }

    if (validsize < 1) {
      return {cur_min, cur_max};
    }
    if (pass == MAX_PASSES) {
      validsize -= hist[lowest_bin] + hist[highest_bin];
      lowest_bin++;
      highest_bin--;
    }
    if (validsize < 0) {
      thresh2 = thresh98 = cur_min;
      break;
    }
    const double fA = static_cast<double>(static_cast<float>(cur_max - cur_min)) / static_cast<double>(HISTOGRAM_BINS);
    const int64_t target = validsize / 50;
    int64_t count = 0;
    for (count = 0, bottom_bin = lowest_bin; count < target; bottom_bin++) {
      count += hist[bottom_bin];
    }
    bottom_bin--;
    thresh2 = cur_min + static_cast<float>(static_cast<double>(bottom_bin) * fA);

    for (count = 0, top_bin = highest_bin; count < target; top_bin--) {
      count += hist[top_bin];
    }
    top_bin++;
    thresh98 = cur_min + static_cast<float>(static_cast<double>(top_bin + 1) * fA);

    if (pass == MAX_PASSES) break;
    pass++;
  }
  return {thresh2, thresh98};
}

// ---------------------------------------------------------------------------
// 8. Fused Single-Pass 8c Chunk-Blocked `fast_calc_cog(vol)`
//    Speculatively fuses `vmin == 0.0f` check + exact B=nlim+1 CoG into 1 pass!
//    If actual `vmin != 0.0f`, reuses exact `vmin` for Pass 2 (0-bit exact!).
// ---------------------------------------------------------------------------
static inline NEWMAT::ColumnVector fast_calc_cog(const NEWIMAGE::volume<float>& vol, bool scaled_mm = true) {
  const int64_t nx = vol.xsize(), ny = vol.ysize(), nz = vol.zsize();
  const int64_t nv = nx * ny * nz;
  if (nv <= 0 || vol.tsize() != 1) {
    return vol.cog(scaled_mm ? "scaled_mm" : "voxel");
  }
  const float* const p = vol.fbegin();

  int64_t nlim = static_cast<int64_t>(std::sqrt(static_cast<double>(nv)));
  if (nlim < 1000) nlim = 1000;
  const int64_t B = nlim + 1;
  const int64_t nchunks = (nv + B - 1) / B;
  const int64_t plane = nx * ny;

  struct ChunkAcc { double tot, vx, vy, vz; };
  std::vector<ChunkAcc> chunks(static_cast<size_t>(nchunks));

  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (nchunks >= 8 && nv >= 32768);
#else
      false;
#endif

  float vmin = 0.0f;
  bool need_pass2 = true;

  if (toggle_prep_v23()) {
    // Speculative single-pass assuming vmin == 0.0f (100% hit on brain MRI + clamped PVE volumes!):
    // Simultaneously verifies finiteness/no -0.0f and tracks exact global min!
    float g_min = std::numeric_limits<float>::infinity();
    int g_bad = 0;

    auto eval_chunk_spec0 = [&](int64_t c, float& lmin, int& lbad) {
      const int64_t idx0 = c * B;
      const int64_t idx1 = std::min(nv, idx0 + B);
      int64_t z = idx0 / plane;
      int64_t rem = idx0 - z * plane;
      int64_t y = rem / nx;
      int64_t x = rem - y * nx;
      double tot = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
      int64_t idx = idx0;
#if defined(__AVX512F__)
      while (idx + 16 <= idx1) {
        const __m512i vi = _mm512_loadu_si512(reinterpret_cast<const void*>(p + idx));
        if (_mm512_test_epi32_mask(vi, vi) == 0) {
          // All 16 floats are raw +0.0f: update lmin, skip all FP64 math, advance (x,y,z) in O(1)!
          if (0.0f < lmin) lmin = 0.0f;
          idx += 16;
          x += 16;
          while (__builtin_expect(x >= nx, 0)) {
            x -= nx;
            if (++y == ny) { y = 0; ++z; }
          }
          continue;
        }
        const int64_t blk_end = idx + 16;
        for (; idx < blk_end; ++idx) {
          const float pv = p[idx];
          const uint32_t u = float_raw_bits(pv);
          if (u != 0u) {
            if (__builtin_expect((u & 0x7F800000u) == 0x7F800000u || u == 0x80000000u, 0)) lbad = 1;
            if (pv < lmin) lmin = pv;
            const double val = static_cast<double>(pv);
            vx += val * static_cast<double>(x);
            vy += val * static_cast<double>(y);
            vz += val * static_cast<double>(z);
            tot += val;
          } else if (0.0f < lmin) {
            lmin = 0.0f;
          }
          if (++x == nx) {
            x = 0;
            if (++y == ny) { y = 0; ++z; }
          }
        }
      }
#endif
      for (; idx < idx1; ++idx) {
        const float pv = p[idx];
        const uint32_t u = float_raw_bits(pv);
        if (u != 0u) {
          if (__builtin_expect((u & 0x7F800000u) == 0x7F800000u || u == 0x80000000u, 0)) lbad = 1;
          if (pv < lmin) lmin = pv;
          const double val = static_cast<double>(pv);
          vx += val * static_cast<double>(x);
          vy += val * static_cast<double>(y);
          vz += val * static_cast<double>(z);
          tot += val;
        } else if (0.0f < lmin) {
          lmin = 0.0f;
        }
        if (++x == nx) {
          x = 0;
          if (++y == ny) { y = 0; ++z; }
        }
      }
      chunks[static_cast<size_t>(c)] = {tot, vx, vy, vz};
    };

    if (allow_par) {
      #pragma omp parallel
      {
        float lmin = std::numeric_limits<float>::infinity();
        int lbad = 0;
        #pragma omp for schedule(static)
        for (int64_t c = 0; c < nchunks; ++c) eval_chunk_spec0(c, lmin, lbad);
        #pragma omp critical
        {
          if (lbad) g_bad = 1;
          if (lmin < g_min) g_min = lmin;
        }
      }
    } else {
      for (int64_t c = 0; c < nchunks; ++c) eval_chunk_spec0(c, g_min, g_bad);
    }

    if (g_bad || !std::isfinite(g_min)) {
      return vol.cog(scaled_mm ? "scaled_mm" : "voxel");
    }
    vmin = g_min;
    need_pass2 = (float_raw_bits(vmin) != 0u);
  } else {
    float vmax_unused = 0.0f;
    if (!fast_finite_minmax(p, static_cast<size_t>(nv), vmin, vmax_unused)) {
      return vol.cog(scaled_mm ? "scaled_mm" : "voxel");
    }
  }

  if (need_pass2) {
    auto eval_chunk = [&](int64_t c) {
      const int64_t idx0 = c * B;
      const int64_t idx1 = std::min(nv, idx0 + B);
      int64_t z = idx0 / plane;
      int64_t rem = idx0 - z * plane;
      int64_t y = rem / nx;
      int64_t x = rem - y * nx;
      double tot = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
      for (int64_t idx = idx0; idx < idx1; ++idx) {
        const double val = static_cast<double>(static_cast<float>(p[idx] - vmin));
        vx += val * static_cast<double>(x);
        vy += val * static_cast<double>(y);
        vz += val * static_cast<double>(z);
        tot += val;
        if (++x == nx) {
          x = 0;
          if (++y == ny) { y = 0; ++z; }
        }
      }
      chunks[static_cast<size_t>(c)] = {tot, vx, vy, vz};
    };

    if (allow_par) {
      #pragma omp parallel for schedule(static)
      for (int64_t c = 0; c < nchunks; ++c) eval_chunk(c);
    } else {
      for (int64_t c = 0; c < nchunks; ++c) eval_chunk(c);
    }
  }

  double total = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
  for (int64_t c = 0; c < nchunks; ++c) {
    const auto& ch = chunks[static_cast<size_t>(c)];
    total += ch.tot;
    cx += ch.vx;
    cy += ch.vy;
    cz += ch.vz;
  }
  if (std::fabs(total) < 1e-5) {
    std::cerr << "WARNING::in calculating COG, total = 0.0" << std::endl;
    total = 1.0;
  }
  NEWMAT::ColumnVector retcog(3);
  retcog(1) = cx / total;
  retcog(2) = cy / total;
  retcog(3) = cz / total;
  if (scaled_mm) {
    NEWMAT::ColumnVector v(4);
    v << retcog(1) << retcog(2) << retcog(3) << 1.0;
    v = vol.sampling_mat() * v;
    retcog(1) = v(1);
    retcog(2) = v(2);
    retcog(3) = v(3);
  }
  return retcog;
}

// ---------------------------------------------------------------------------
// 9. Zero-Copy `blur_into`, Direct `/dev/shm` Float32 NIfTI-1 Reader,
//    `fast_isotropic_resample`, & `fast_subsample_by_2`
// ---------------------------------------------------------------------------
static inline void blur_into(
    const NEWIMAGE::volume<float>& src, float iso_resel_size, NEWIMAGE::volume<float>& dst) {
  NEWMAT::ColumnVector bmaskx, bmasky, bmaskz;
  NEWIMAGE::make_blur_mask(bmaskx, iso_resel_size, src.xdim());
  NEWIMAGE::make_blur_mask(bmasky, iso_resel_size, src.ydim());
  NEWIMAGE::make_blur_mask(bmaskz, iso_resel_size, src.zdim());
  newimage_conv_v23::convolve_separable_into(src, bmaskx, bmasky, bmaskz, dst);
}

// Direct `/dev/shm` little-endian float32 NIfTI-1 reader matching FLIRT_read_volume 100%!
// Strictly guarded on dim[0]==3, datatype==16, slope in {0,1}, inter==0, no extensions,
// radiological det < 0, and post-set_volume_properties RadiologicalFile == true!
static inline bool fast_read_volume_f32_shm(
    NEWIMAGE::volume<float>& target, const std::string& filename, short* out_dtype = nullptr) {
  if (!toggle_prep_v23()) return false;
  if (filename.empty()) return false;

  std::string mpath;
  const size_t flen = filename.size();
  const bool is_niigz = (flen >= 7 && filename.compare(flen - 7, 7, ".nii.gz") == 0);
  const bool is_nii = (!is_niigz && flen >= 4 && filename.compare(flen - 4, 4, ".nii") == 0);
  if (is_niigz) {
    const char* raw_dir = std::getenv("CPU18_RAW_DIR");
    if (!raw_dir || !*raw_dir) return false;
    const size_t slash = filename.find_last_of('/');
    const std::string base = (slash == std::string::npos) ? filename : filename.substr(slash + 1);
    mpath = std::string(raw_dir) + "/" + base + ".raw";
  } else if (is_nii) {
    mpath = filename;
  } else {
    return false;
  }

  const int fd = ::open(mpath.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 352) {
    ::close(fd);
    return false;
  }
  const size_t file_sz = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return false;

  struct UnmapGuard {
    void* p;
    size_t n;
    ~UnmapGuard() { if (p && n > 0) ::munmap(p, n); }
  } unmap_guard{mapped, file_sz};

  const unsigned char* const bytes = static_cast<const unsigned char*>(mapped);
  NiftiIO::nifti_1_header raw_hdr{};
  std::memcpy(&raw_hdr, bytes, sizeof(raw_hdr));

  // Strict NIfTI-1 little-endian 3D float32 unit-scaling & zero-extension checks
  if (raw_hdr.sizeof_hdr != 348) return false;
  if (std::memcmp(raw_hdr.magic, "n+1\0", 4) != 0) return false;
  if (raw_hdr.dim[0] != 3) return false;
  if (raw_hdr.dim[1] <= 0 || raw_hdr.dim[2] <= 0 || raw_hdr.dim[3] <= 0) return false;
  if (raw_hdr.dim[4] > 1 || raw_hdr.dim[5] > 1 || raw_hdr.dim[6] > 1 || raw_hdr.dim[7] > 1) return false;
  if (raw_hdr.datatype != 16 || raw_hdr.bitpix != 32) return false;
  if (!(raw_hdr.scl_slope == 0.0f || raw_hdr.scl_slope == 1.0f)) return false;
  if (raw_hdr.scl_inter != 0.0f) return false;
  if (bytes[348] != 0u) return false;  // reject files with NIfTI extensions

  const float vo_f = raw_hdr.vox_offset;
  if (!std::isfinite(vo_f) || vo_f < 0.0f || vo_f > 1048576.0f) return false;
  const int64_t vox_off = (vo_f < 352.0f) ? 352 : static_cast<int64_t>(vo_f);
  if ((vo_f >= 352.0f && static_cast<float>(vox_off) != vo_f) || (vox_off & 3) != 0) return false;

  const uint64_t nx = static_cast<uint64_t>(raw_hdr.dim[1]);
  const uint64_t ny = static_cast<uint64_t>(raw_hdr.dim[2]);
  const uint64_t nz = static_cast<uint64_t>(raw_hdr.dim[3]);
  const uint64_t nv = nx * ny * nz;
  if (nv == 0u || nv > (1ULL << 30)) return false;
  if (static_cast<uint64_t>(vox_off) + nv * 4ULL > static_cast<uint64_t>(file_sz)) return false;

  // Build exact FSL NiftiHeader using libfsl-NewNifti's own parser & sanitizer!
  NiftiIO::NiftiHeader niihdr;
  niihdr.readAllFieldsFromRaw(raw_hdr);
  niihdr.sanitise();
  if (niihdr.wasWrongEndian) return false;

  // Check radiological determinant (< 0) before allocating voxel buffer!
  auto det3 = [](double a00, double a01, double a02,
                 double a10, double a11, double a12,
                 double a20, double a21, double a22) -> double {
    return a00 * (a11 * a22 - a12 * a21) -
           a01 * (a10 * a22 - a12 * a20) +
           a02 * (a10 * a21 - a11 * a20);
  };
  double d3 = 0.0;
  if (niihdr.sformCode > 0) {
    d3 = det3(niihdr.sX[0], niihdr.sX[1], niihdr.sX[2],
              niihdr.sY[0], niihdr.sY[1], niihdr.sY[2],
              niihdr.sZ[0], niihdr.sZ[1], niihdr.sZ[2]);
  } else if (niihdr.qformCode > 0) {
    const NiftiIO::mat44 qm = niihdr.getQForm();
    d3 = det3(qm.m[0][0], qm.m[0][1], qm.m[0][2],
              qm.m[1][0], qm.m[1][1], qm.m[1][2],
              qm.m[2][0], qm.m[2][1], qm.m[2][2]);
  } else {
    return false;
  }
  if (!(d3 < 0.0)) return false;

  // Parallel first-touch copy from /dev/shm mmap directly into owned float buffer!
  float* tbuffer = new float[nv];
  const char* const src_bytes = reinterpret_cast<const char*>(bytes + vox_off);
  char* const dst_bytes = reinterpret_cast<char*>(tbuffer);
  const size_t total_bytes = static_cast<size_t>(nv) * sizeof(float);
  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (nv >= 65536u);
#else
      false;
#endif
  if (allow_par) {
    constexpr size_t CHUNK = 65536u;
    const size_t nchunks = (total_bytes + CHUNK - 1u) / CHUNK;
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < nchunks; ++c) {
      const size_t off = c * CHUNK;
      const size_t len = std::min(CHUNK, total_bytes - off);
      std::memcpy(dst_bytes + off, src_bytes + off, len);
    }
  } else {
    std::memcpy(dst_bytes, src_bytes, total_bytes);
  }

  target.destroy();
  target.reinitialize(static_cast<int64_t>(nx), static_cast<int64_t>(ny),
                      static_cast<int64_t>(nz), 1, tbuffer, true);
  NEWIMAGE::set_volume_properties(niihdr, target);
  if (!target.RadiologicalFile) {
    target.destroy();
    return false;
  }
  if (out_dtype) *out_dtype = static_cast<short>(NiftiIO::DT_FLOAT);
  return true;
}

static inline bool can_identity_isotropic_resample(const NEWIMAGE::volume<float>& aniso, float scale) {
  if (!check_rn_even_no_ftz_daz()) return false;
  if (!(scale > 0.0f && aniso.nvoxels() > 0 && aniso.tsize() == 1 &&
        aniso.xsize() <= 16777216 && aniso.ysize() <= 16777216 && aniso.zsize() <= 16777216)) {
    return false;
  }
  const float stepx = scale / aniso.xdim();
  const float stepy = scale / aniso.ydim();
  const float stepz = scale / aniso.zdim();
  const auto im = aniso.getinterpolationmethod();
  if (!(stepx == 1.0f && stepy == 1.0f && stepz == 1.0f &&
        (im == NEWIMAGE::trilinear || im == NEWIMAGE::nearestneighbour) &&
        std::isfinite(aniso.getpadvalue()))) {
    return false;
  }
  float mn = 0.0f, mx = 0.0f;
  const double pad_d = static_cast<double>(aniso.getpadvalue());
  const double flt_max_d = static_cast<double>(std::numeric_limits<float>::max());
  return fast_finite_minmax(aniso.fbegin(), static_cast<size_t>(aniso.nvoxels()), mn, mx) &&
         (static_cast<double>(mx) - static_cast<double>(mn)) <= flt_max_d &&
         std::fabs(pad_d - static_cast<double>(mn)) <= flt_max_d &&
         std::fabs(pad_d - static_cast<double>(mx)) <= flt_max_d;
}

static inline NEWIMAGE::volume<float> fast_isotropic_resample(const NEWIMAGE::volume<float>& aniso, float scale) {
  if (can_identity_isotropic_resample(aniso, scale)) {
    NEWIMAGE::volume<float> iso = aniso;
    iso.setdims(scale, scale, scale);
    return iso;
  }
  return NEWIMAGE::isotropic_resample(aniso, scale);
}

static inline NEWIMAGE::volume<float> fast_subsample_by_2(const NEWIMAGE::volume<float>& refvol) {
  const int64_t sx = refvol.xsize(), sy = refvol.ysize(), sz = refvol.zsize();
  if (sx <= 0 || sy <= 0 || sz <= 0 || refvol.tsize() != 1) {
    return NEWIMAGE::subsample_by_2(refvol, true);
  }
  const int64_t hx = (sx + 1) / 2, hy = (sy + 1) / 2, hz = (sz + 1) / 2;
  NEWIMAGE::volume<float> halfvol(static_cast<int>(hx), static_cast<int>(hy), static_cast<int>(hz));
  halfvol.copyproperties(refvol);
  halfvol.setdims(refvol.xdim() * 2.0f, refvol.ydim() * 2.0f, refvol.zdim() * 2.0f);

  NEWMAT::Matrix sub2mat(4, 4);
  sub2mat = NEWMAT::IdentityMatrix(4);
  sub2mat(1, 1) = 2.0;
  sub2mat(2, 2) = 2.0;
  sub2mat(3, 3) = 2.0;
  if (refvol.sform_code() != NiftiIO::NIFTI_XFORM_UNKNOWN) {
    halfvol.set_sform(refvol.sform_code(), refvol.sform_mat() * sub2mat);
  }
  if (refvol.qform_code() != NiftiIO::NIFTI_XFORM_UNKNOWN) {
    halfvol.set_qform(refvol.qform_code(), refvol.qform_mat() * sub2mat);
  }

  const float* const src = refvol.fbegin();
  float* const dst = halfvol.nsfbegin();
  const int64_t splane = sx * sy;
  const int64_t hplane = hx * hy;

  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (hz * hy >= 128 && hx * hy * hz >= 4096);
#else
      false;
#endif

  auto eval_slice = [&](int64_t z) {
    const int64_t bz = z * 2;
    const bool z_in = (bz >= 1 && bz + 1 < sz);
    for (int64_t y = 0; y < hy; ++y) {
      const int64_t by = y * 2;
      const bool yz_in = z_in && (by >= 1 && by + 1 < sy);
      float* const drow = dst + z * hplane + y * hx;
      for (int64_t x = 0; x < hx; ++x) {
        const int64_t bx = x * 2;
        if (yz_in && bx >= 1 && bx + 1 < sx) {
          const float* const c = src + bz * splane + by * sx + bx;
          const float* const cmz = c - splane;
          const float* const cpz = c + splane;
          const float s0 = c[0];
          const float s1 = (((((c[1] + c[-1]) + c[sx]) + c[-sx]) + cpz[0]) + cmz[0]);
          const float s2 = (((((((((((c[sx + 1] + c[-sx + 1]) + c[sx - 1]) + c[-sx - 1])
                                    + cpz[1]) + cmz[1]) + cpz[-1]) + cmz[-1])
                                 + cpz[sx]) + cmz[sx]) + cpz[-sx]) + cmz[-sx]);
          const float s3 = (((((((cpz[sx + 1] + cmz[sx + 1]) + cpz[-sx + 1]) + cmz[-sx + 1])
                                + cpz[sx - 1]) + cmz[sx - 1]) + cpz[-sx - 1]) + cmz[-sx - 1]);
          drow[x] = static_cast<float>(
              ((0.125 * static_cast<double>(s0) + 0.0625 * static_cast<double>(s1))
               + 0.0312 * static_cast<double>(s2))
              + 0.0156 * static_cast<double>(s3));
        } else {
          const float s0 = refvol(bx, by, bz);
          const float s1 = (((((refvol(bx + 1, by, bz) + refvol(bx - 1, by, bz))
                               + refvol(bx, by + 1, bz)) + refvol(bx, by - 1, bz))
                             + refvol(bx, by, bz + 1)) + refvol(bx, by, bz - 1));
          const float s2 = (((((((((((refvol(bx + 1, by + 1, bz) + refvol(bx + 1, by - 1, bz))
                                     + refvol(bx - 1, by + 1, bz)) + refvol(bx - 1, by - 1, bz))
                                   + refvol(bx + 1, by, bz + 1)) + refvol(bx + 1, by, bz - 1))
                                 + refvol(bx - 1, by, bz + 1)) + refvol(bx - 1, by, bz - 1))
                               + refvol(bx, by + 1, bz + 1)) + refvol(bx, by + 1, bz - 1))
                             + refvol(bx, by - 1, bz + 1)) + refvol(bx, by - 1, bz - 1));
          const float s3 = (((((((refvol(bx + 1, by + 1, bz + 1) + refvol(bx + 1, by + 1, bz - 1))
                                 + refvol(bx + 1, by - 1, bz + 1)) + refvol(bx + 1, by - 1, bz - 1))
                               + refvol(bx - 1, by + 1, bz + 1)) + refvol(bx - 1, by + 1, bz - 1))
                             + refvol(bx - 1, by - 1, bz + 1)) + refvol(bx - 1, by - 1, bz - 1));
          drow[x] = static_cast<float>(
              ((0.125 * static_cast<double>(s0) + 0.0625 * static_cast<double>(s1))
               + 0.0312 * static_cast<double>(s2))
              + 0.0156 * static_cast<double>(s3));
        }
      }
    }
  };

  if (allow_par) {
    #pragma omp parallel for schedule(static)
    for (int64_t z = 0; z < hz; ++z) eval_slice(z);
  } else {
    for (int64_t z = 0; z < hz; ++z) eval_slice(z);
  }
  return halfvol;
}

// ---------------------------------------------------------------------------
// 10. Contiguous Slab-Arena ChunkParWorkspace for Wave 6 `2mm` Inner-Par
//     (K=24 dynamic Z-chunks, 4B unit-weight val_stream + rare 12B border stream,
//      zero per-bin mallocs, zero pointer invalidation, 1 barrier per call!)
// ---------------------------------------------------------------------------
struct RleNumEv23 {
  uint32_t unit_run;
  float w_frac;
};

struct BdrValEv23 {
  uint32_t int_pos;  // number of unit-weight val_stream elements emitted before this border hit
  float w;
  float v;
};

struct alignas(64) ValBlock23 {
  ValBlock23* next;
  uint32_t cnt;
  uint32_t pad;
  float v[60];  // 16 + 240 = 256 bytes exact (4 cache lines!)
};

struct alignas(64) BdrBlock23 {
  BdrBlock23* next;
  uint32_t cnt;
  uint32_t pad;
  BdrValEv23 ev[16];
};

struct alignas(64) NumBlock23 {
  NumBlock23* next;
  uint32_t cnt;
  uint32_t pad;
  RleNumEv23 ev[30];  // 16 + 240 = 256 bytes exact!
};

template <typename BlockT, size_t BLOCKS_PER_SLAB>
struct SlabArena23 {
  std::vector<std::unique_ptr<BlockT[]>> slabs;
  size_t cur_slab = 0;
  size_t cur_idx = 0;

  inline void reset() noexcept {
    cur_slab = 0;
    cur_idx = 0;
  }

  __attribute__((noinline)) BlockT* grow_and_alloc() {
    if (cur_slab >= slabs.size()) {
      slabs.push_back(std::make_unique<BlockT[]>(BLOCKS_PER_SLAB));
    }
    BlockT* b = &slabs[cur_slab][0];
    cur_idx = 1;
    b->next = nullptr;
    b->cnt = 0u;
    return b;
  }

  __attribute__((always_inline)) inline BlockT* alloc() {
    if (__builtin_expect(cur_slab < slabs.size() && cur_idx < BLOCKS_PER_SLAB, 1)) {
      BlockT* b = &slabs[cur_slab][cur_idx++];
      b->next = nullptr;
      b->cnt = 0u;
      return b;
    }
    if (cur_slab < slabs.size()) ++cur_slab;
    return grow_and_alloc();
  }
};

struct ChunkBinMeta23 {
  ValBlock23* val_head = nullptr;
  BdrBlock23* bdr_head = nullptr;
  NumBlock23* num_head = nullptr;
  uint32_t tail_run = 0u;
};

struct alignas(64) WorkerArena23 {
  SlabArena23<ValBlock23, 512> val_arena;
  SlabArena23<BdrBlock23, 64> bdr_arena;
  SlabArena23<NumBlock23, 64> num_arena;
  // L1d-resident per-bin cursors while executing one chunk (only ~6 KB for nb=128!)
  std::vector<float*> val_ptr;
  std::vector<float*> val_end;
  std::vector<ValBlock23*> val_head;
  std::vector<ValBlock23*> val_tail;
  std::vector<uint32_t> int_cnt;
  std::vector<BdrBlock23*> bdr_head;
  std::vector<BdrBlock23*> bdr_tail;
  std::vector<NumBlock23*> num_head;
  std::vector<NumBlock23*> num_tail;
  std::vector<uint32_t> runs;

  void ensure_bins(size_t nb1) {
    if (runs.size() < nb1) {
      val_ptr.resize(nb1, nullptr);
      val_end.resize(nb1, nullptr);
      val_head.resize(nb1, nullptr);
      val_tail.resize(nb1, nullptr);
      int_cnt.resize(nb1, 0u);
      bdr_head.resize(nb1, nullptr);
      bdr_tail.resize(nb1, nullptr);
      num_head.resize(nb1, nullptr);
      num_tail.resize(nb1, nullptr);
      runs.resize(nb1, 0u);
    }
  }

  inline void begin_call() noexcept {
    val_arena.reset();
    bdr_arena.reset();
    num_arena.reset();
  }

  inline void begin_chunk(size_t nb1) noexcept {
    std::memset(val_ptr.data(), 0, nb1 * sizeof(float*));
    std::memset(val_end.data(), 0, nb1 * sizeof(float*));
    std::memset(val_head.data(), 0, nb1 * sizeof(ValBlock23*));
    std::memset(val_tail.data(), 0, nb1 * sizeof(ValBlock23*));
    std::memset(int_cnt.data(), 0, nb1 * sizeof(uint32_t));
    std::memset(bdr_head.data(), 0, nb1 * sizeof(BdrBlock23*));
    std::memset(bdr_tail.data(), 0, nb1 * sizeof(BdrBlock23*));
    std::memset(num_head.data(), 0, nb1 * sizeof(NumBlock23*));
    std::memset(num_tail.data(), 0, nb1 * sizeof(NumBlock23*));
    std::memset(runs.data(), 0, nb1 * sizeof(uint32_t));
  }

  __attribute__((noinline)) void push_unit_slow(int b, float val) {
    ValBlock23* old_t = val_tail[b];
    if (old_t) old_t->cnt = 60u;
    ValBlock23* nb = val_arena.alloc();
    if (old_t) old_t->next = nb;
    else val_head[b] = nb;
    val_tail[b] = nb;
    nb->v[0] = val;
    val_ptr[b] = nb->v + 1;
    val_end[b] = nb->v + 60;
    ++int_cnt[b];
  }

  __attribute__((always_inline)) inline void push_unit(int b, float val) {
    float* p = val_ptr[b];
    if (__builtin_expect(p < val_end[b], 1)) {
      *p = val;
      val_ptr[b] = p + 1;
      ++int_cnt[b];
    } else {
      push_unit_slow(b, val);
    }
  }

  __attribute__((noinline)) void push_bdr(int b, float w, float val) {
    BdrBlock23* t = bdr_tail[b];
    if (!t || t->cnt >= 16u) {
      BdrBlock23* nb = bdr_arena.alloc();
      if (t) t->next = nb;
      else bdr_head[b] = nb;
      bdr_tail[b] = nb;
      t = nb;
    }
    t->ev[t->cnt++] = {int_cnt[b], w, val};
  }

  __attribute__((noinline)) void push_num_frac(int b, uint32_t run, float w_frac) {
    NumBlock23* t = num_tail[b];
    if (!t || t->cnt >= 30u) {
      NumBlock23* nb = num_arena.alloc();
      if (t) t->next = nb;
      else num_head[b] = nb;
      num_tail[b] = nb;
      t = nb;
    }
    t->ev[t->cnt++] = {run, w_frac};
  }

  inline void finish_chunk(ChunkBinMeta23* dst_meta, size_t nb1) noexcept {
    for (size_t b = 0; b < nb1; ++b) {
      ValBlock23* vt = val_tail[b];
      if (vt) {
        vt->cnt = static_cast<uint32_t>(val_ptr[b] - vt->v);
      }
      dst_meta[b] = {val_head[b], bdr_head[b], num_head[b], runs[b]};
    }
  }
};

struct ChunkParWorkspace {
  static constexpr int MAX_CHUNKS = 24;
  int nthr = 0;
  int bins_cap = 0;
  std::vector<std::unique_ptr<WorkerArena23>> workers;
  std::vector<ChunkBinMeta23> chunk_meta;  // [MAX_CHUNKS * bins_cap]

  void ensure(int t, int nb) {
    const int need_bins = std::max(nb + 1, 257);
    if (nthr < t) {
      workers.resize(static_cast<size_t>(t));
      for (int i = nthr; i < t; ++i) {
        workers[static_cast<size_t>(i)] = std::make_unique<WorkerArena23>();
      }
      nthr = t;
    }
    if (bins_cap < need_bins) {
      bins_cap = need_bins;
      chunk_meta.resize(static_cast<size_t>(MAX_CHUNKS) * static_cast<size_t>(bins_cap));
    }
    for (int i = 0; i < nthr; ++i) {
      workers[static_cast<size_t>(i)]->ensure_bins(static_cast<size_t>(bins_cap));
    }
  }
};

// Cross-TU entry point (implemented in flirt_lossless_v23.cpp) for UF:1-2 2x4 dynamic-handoff!
void run_uf12_handoff_8c(void (*cand_fn)(int cand_idx, void* ctx), void* ctx);

// ---------------------------------------------------------------------------
// 11. Preserved v21/v22 Helpers (AffCostCache, RefBinCache, TwoStageWorkspace, spec_opt)
// ---------------------------------------------------------------------------
struct AffCostKey {
  uint64_t epoch;
  const int* bindex;
  const float* tv;
  uint32_t rx, ry, rz, tx, ty, tz;
  int no_bins;
  uint32_t fbits[16];
  bool operator==(const AffCostKey& o) const {
    return std::memcmp(this, &o, sizeof(AffCostKey)) == 0;
  }
};

struct AffCostCache {
  static constexpr size_t NBUCKETS = 4096;
  static constexpr size_t NSTRIPES = 64;
  struct Entry { bool valid = false; AffCostKey key{}; float val = 0.0f; };
  Entry table[NBUCKETS]{};
  std::mutex stripes[NSTRIPES];
  std::atomic<uint64_t> hits{0}, probes{0};

  static inline size_t hash_key(const AffCostKey& k) {
    uint64_t h = k.epoch * 0x9e3779b97f4a7c15ULL ^ reinterpret_cast<uintptr_t>(k.bindex) ^
                 (reinterpret_cast<uintptr_t>(k.tv) << 7) ^ uint64_t(k.no_bins);
    for (int i = 0; i < 16; ++i) {
      h ^= uint64_t(k.fbits[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<size_t>(h & (NBUCKETS - 1));
  }
  bool lookup(const AffCostKey& k, float& out_val) {
    const size_t idx = hash_key(k);
    probes.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(stripes[idx & (NSTRIPES - 1)]);
    if (table[idx].valid && table[idx].key == k) {
      out_val = table[idx].val;
      hits.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    return false;
  }
  void store(const AffCostKey& k, float val) {
    const size_t idx = hash_key(k);
    std::lock_guard<std::mutex> lk(stripes[idx & (NSTRIPES - 1)]);
    table[idx].valid = true;
    table[idx].key = k;
    table[idx].val = val;
  }
};

inline AffCostCache& aff_cost_cache() {
  static AffCostCache c;
  return c;
}

inline AffCostKey make_aff_key(uint64_t epoch, const int* bindex, const float* tv,
                               unsigned rx, unsigned ry, unsigned rz,
                               int64_t tx, int64_t ty, int64_t tz, int no_bins,
                               float a11, float a12, float a13, float a14,
                               float a21, float a22, float a23, float a24,
                               float a31, float a32, float a33, float a34,
                               float sx, float sy, float sz, float padval) {
  AffCostKey k{};
  k.epoch = epoch; k.bindex = bindex; k.tv = tv;
  k.rx = rx; k.ry = ry; k.rz = rz;
  k.tx = static_cast<uint32_t>(tx); k.ty = static_cast<uint32_t>(ty); k.tz = static_cast<uint32_t>(tz);
  k.no_bins = no_bins;
  const float fs[16] = {a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34, sx, sy, sz, padval};
  std::memcpy(k.fbits, fs, sizeof(fs));
  return k;
}

struct RefBinData {
  uint64_t epoch = 0;
  const int* bindex_key = nullptr;
  unsigned int rx = 0, ry = 0, rz = 0;
  int no_bins = 0;
  size_t plane = 0;
  size_t slice_words = 0;
  std::vector<uint64_t> bin0_mask;
  std::vector<uint16_t> bin0_ps;
  std::vector<uint32_t> bin_off;
  struct BinElem { uint32_t vox; uint32_t nz_word; uint16_t row; uint16_t x; uint8_t bit; uint8_t pad[3]; };
  std::vector<BinElem> bin_elems;
  std::vector<uint64_t> z_work_ps;
};

struct RefBinCache {
  std::mutex mtx;
  std::shared_ptr<const RefBinData> snap;
  std::shared_ptr<const RefBinData> get(const int* bindex, unsigned int rx, unsigned int ry, unsigned int rz, int no_bins) {
    const uint64_t ep = ref_bin_epoch();
    {
      auto cur = std::atomic_load(&snap);
      if (cur && cur->epoch == ep && cur->bindex_key == bindex &&
          cur->rx == rx && cur->ry == ry && cur->rz == rz && cur->no_bins == no_bins) {
        return cur;
      }
    }
    std::lock_guard<std::mutex> lk(mtx);
    {
      auto cur = std::atomic_load(&snap);
      if (cur && cur->epoch == ep && cur->bindex_key == bindex &&
          cur->rx == rx && cur->ry == ry && cur->rz == rz && cur->no_bins == no_bins) {
        return cur;
      }
    }
    auto d = std::make_shared<RefBinData>();
    d->epoch = ep; d->bindex_key = bindex;
    d->rx = rx; d->ry = ry; d->rz = rz; d->no_bins = no_bins;
    d->plane = static_cast<size_t>(rx) * ry;
    d->slice_words = (d->plane + 63u) / 64u;
    d->bin0_mask.assign(static_cast<size_t>(rz) * d->slice_words, 0ULL);
    d->bin0_ps.assign(static_cast<size_t>(rz) * ry * (rx + 1u), 0u);
    d->z_work_ps.assign(static_cast<size_t>(rz) + 1u, 0ULL);

    std::vector<uint32_t> cnt(static_cast<size_t>(no_bins + 1), 0u);
    for (unsigned int z = 0; z < rz; ++z) {
      const size_t z_off = static_cast<size_t>(z) * d->plane;
      const size_t z_w = static_cast<size_t>(z) * d->slice_words;
      uint64_t nz_slice = 0;
      for (unsigned int y = 0; y < ry; ++y) {
        const size_t row_off = z_off + static_cast<size_t>(y) * rx;
        const size_t ps_off = (static_cast<size_t>(z) * ry + y) * (rx + 1u);
        uint16_t c0 = 0;
        d->bin0_ps[ps_off] = 0;
        for (unsigned int x = 0; x < rx; ++x) {
          const int b = bindex[row_off + x];
          if (b == 0) {
            ++c0;
            const size_t p_in = static_cast<size_t>(y) * rx + x;
            d->bin0_mask[z_w + (p_in >> 6)] |= (1ULL << (p_in & 63u));
          } else if (b > 0 && b <= no_bins) {
            ++cnt[static_cast<size_t>(b)];
            ++nz_slice;
          }
          d->bin0_ps[ps_off + x + 1u] = c0;
        }
      }
      d->z_work_ps[z + 1u] = d->z_work_ps[z] + 1ULL + 4ULL * nz_slice;
    }
    d->bin_off.assign(static_cast<size_t>(no_bins + 2), 0u);
    for (int b = 1; b <= no_bins; ++b) {
      d->bin_off[static_cast<size_t>(b + 1)] = d->bin_off[static_cast<size_t>(b)] + cnt[static_cast<size_t>(b)];
    }
    d->bin_elems.resize(d->bin_off[static_cast<size_t>(no_bins + 1)]);
    std::vector<uint32_t> cur_p(d->bin_off.begin(), d->bin_off.end());
    for (unsigned int z = 0; z < rz; ++z) {
      const size_t z_off = static_cast<size_t>(z) * d->plane;
      const size_t z_w = static_cast<size_t>(z) * d->slice_words;
      for (unsigned int y = 0; y < ry; ++y) {
        const size_t row_off = z_off + static_cast<size_t>(y) * rx;
        const uint16_t row_id = static_cast<uint16_t>(z * ry + y);
        for (unsigned int x = 0; x < rx; ++x) {
          const int b = bindex[row_off + x];
          if (b > 0 && b <= no_bins) {
            const size_t p_in = static_cast<size_t>(y) * rx + x;
            d->bin_elems[cur_p[static_cast<size_t>(b)]++] = {
                static_cast<uint32_t>(row_off + x),
                static_cast<uint32_t>(z_w + (p_in >> 6)),
                row_id,
                static_cast<uint16_t>(x),
                static_cast<uint8_t>(p_in & 63u),
                {0, 0, 0},
            };
          }
        }
      }
    }
    std::shared_ptr<const RefBinData> cd = d;
    std::atomic_store(&snap, cd);
    return cd;
  }
};

inline RefBinCache& ref_bin_cache() {
  static RefBinCache c;
  return c;
}

struct TwoStageWorkspace {
  std::vector<float> d_val;
  std::vector<float> d_w;
  std::vector<uint64_t> nz_bits;
  std::vector<uint16_t> row_xmin, row_xmax, row_xu0, row_xu1;
  void ensure(size_t nv, size_t nrows, size_t nwords) {
    if (d_val.size() < nv) { d_val.resize(nv); d_w.resize(nv); }
    if (nz_bits.size() < nwords) nz_bits.resize(nwords);
    if (row_xmin.size() < nrows) {
      row_xmin.resize(nrows); row_xmax.resize(nrows);
      row_xu0.resize(nrows); row_xu1.resize(nrows);
    }
  }
};

namespace spec_opt {

static inline bool estquadmin(float& xnew, float x1, float xmid, float x2,
                              float y1, float ymid, float y2) {
  const float ad = (xmid - x2) * (ymid - y1) - (xmid - x1) * (ymid - y2);
  const float bd = -(xmid * xmid - x2 * x2) * (ymid - y1) + (xmid * xmid - x1 * x1) * (ymid - y2);
  const float det = (xmid - x2) * (x2 - x1) * (x1 - xmid);
  if ((std::fabs(det) > 1e-15) && (ad / det < 0)) {
    xnew = 0.0f;
    return false;
  }
  if (std::fabs(ad) > 1e-15) {
    xnew = -bd / (2 * ad);
    return true;
  }
  xnew = 0.0f;
  return false;
}

static inline float extrapolatept(float x1, float xmid, float x2) {
  const float extensionratio = 0.3819660;
  if (std::fabs(x2 - xmid) > std::fabs(x1 - xmid)) {
    return extensionratio * x2 + (1 - extensionratio) * xmid;
  }
  return extensionratio * x1 + (1 - extensionratio) * xmid;
}

static inline float nextpt(float x1, float xmid, float x2, float y1, float ymid, float y2) {
  float xnew = 0.0f;
  const bool quadok = estquadmin(xnew, x1, xmid, x2, y1, ymid, y2);
  if ((!quadok) || (xnew < std::min(x1, x2)) || (xnew > std::max(x1, x2))) {
    xnew = extrapolatept(x1, xmid, x2);
  }
  return xnew;
}

template <typename ParEvalFn>
static inline float optimise1d_spec(
    NEWMAT::ColumnVector& pt, const NEWMAT::ColumnVector& dir,
    const NEWMAT::ColumnVector& tol, int& iterations_done,
    float (*func)(const NEWMAT::ColumnVector&), ParEvalFn&& par_eval,
    int max_iter, float& init_value, float boundguess) {
  float y1 = 0.0f, y2 = 0.0f, ymid = 0.0f;
  float x1 = 0.0f, x2 = 0.0f, xmid = 0.0f;
  float dir_tol = 0.0f;
  NEWMAT::ColumnVector unitdir = dir / std::sqrt(dir.SumSquare());
  for (int n = 1; n <= tol.Nrows(); ++n) {
    if (std::fabs(tol(n)) > 1e-15) {
      dir_tol = static_cast<float>(static_cast<double>(dir_tol) + std::fabs(unitdir(n) / tol(n)));
    }
  }
  const float unittol = static_cast<float>(std::fabs(1.0f / dir_tol));
  xmid = 0.0f;
  x1 = boundguess * unittol;

  const float extrapolationfactor = 1.6f;
  const float x2_noswap = xmid + extrapolationfactor * (xmid - x1);
  const float x2_swap   = x1 + extrapolationfactor * (x1 - xmid);
  const bool need_init = (init_value == 0.0f);
  NEWMAT::ColumnVector cands[4];
  float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int nc = 0;
  const int idx_init = need_init ? nc++ : -1;
  const int idx_x1   = nc++;
  const int idx_x2a  = nc++;
  const int idx_x2b  = nc++;
  if (need_init) cands[idx_init] = xmid * unitdir + pt;
  cands[idx_x1]  = x1 * unitdir + pt;
  cands[idx_x2a] = x2_noswap * unitdir + pt;
  cands[idx_x2b] = x2_swap * unitdir + pt;

  par_eval(cands, vals, nc);

  if (need_init) init_value = vals[idx_init];
  ymid = init_value;
  y1 = vals[idx_x1];
  if (y1 == 0.0f) y1 = (*func)(x1 * unitdir + pt);
  if (ymid == 0.0f) ymid = (*func)(xmid * unitdir + pt);
  const bool swapped = (y1 < ymid);
  if (swapped) {
    float tx = x1, ty = y1;
    x1 = xmid; y1 = ymid;
    xmid = tx; ymid = ty;
    x2 = x2_swap;
    y2 = vals[idx_x2b];
  } else {
    x2 = x2_noswap;
    y2 = vals[idx_x2a];
  }

  const float maxextrap = extrapolationfactor * 2.0f;
  const float d_sign = (xmid < x1) ? -1.0f : 1.0f;
  while (ymid > y2) {
    const float maxx2 = xmid + maxextrap * (x2 - xmid);
    float newx2 = 0.0f;
    const bool quadok = estquadmin(newx2, x1, xmid, x2, y1, ymid, y2);
    if ((!quadok) || ((newx2 - x1) * d_sign < 0.0f) || ((newx2 - maxx2) * d_sign > 0.0f)) {
      newx2 = xmid + extrapolationfactor * (x2 - x1);
    }
    const float newy2 = (*func)(newx2 * unitdir + pt);
    if ((newx2 - xmid) * (newx2 - x1) < 0.0f) {
      if (newy2 < ymid) {
        x2 = xmid; y2 = ymid;
        xmid = newx2; ymid = newy2;
        break;
      } else {
        x1 = newx2; y1 = newy2;
      }
    } else {
      if (newy2 > ymid) {
        x2 = newx2; y2 = newy2;
        break;
      } else if ((newx2 - x2) * d_sign < 0.0f) {
        x1 = xmid; y1 = ymid;
        xmid = newx2; ymid = newy2;
      } else {
        x1 = xmid; y1 = ymid;
        xmid = x2; ymid = y2;
        x2 = newx2; y2 = newy2;
      }
    }
  }
  if ((y2 < ymid) || (y1 < ymid)) {
    std::cerr << "findinitialbound failed to bracket: current triplet is" << std::endl;
  }

  const float min_dist = 0.1 * unittol;
  float xnew = 0.0f, ynew = 0.0f;
  int it = 0;
  while (((++it) <= max_iter) && (std::fabs((x2 - x1) / unittol) > 1.0)) {
    if (it > 0) xnew = nextpt(x1, xmid, x2, y1, ymid, y2);
    else xnew = extrapolatept(x1, xmid, x2);
    const float dirn = (x2 < x1) ? -1.0f : 1.0f;
    if (std::fabs(xnew - x1) < min_dist) xnew = x1 + dirn * min_dist;
    if (std::fabs(xnew - x2) < min_dist) xnew = x2 - dirn * min_dist;
    if (std::fabs(xnew - xmid) < min_dist) xnew = extrapolatept(x1, xmid, x2);
    if (std::fabs(xmid - x1) < 0.4 * unittol) xnew = xmid + dirn * 0.5 * unittol;
    if (std::fabs(xmid - x2) < 0.4 * unittol) xnew = xmid - dirn * 0.5 * unittol;
    ynew = (*func)(xnew * unitdir + pt);
    if ((xnew - xmid) * (x2 - xmid) > 0) {
      float xtemp = x1; x1 = x2; x2 = xtemp;
      float ytemp = y1; y1 = y2; y2 = ytemp;
    }
    if (ynew < ymid) {
      x2 = xmid; y2 = ymid;
      xmid = xnew; ymid = ynew;
    } else {
      x1 = xnew; y1 = ynew;
    }
  }
  iterations_done = it;
  pt = xmid * unitdir + pt;
  return ymid;
}

template <typename ParEvalFn>
static inline float optimise_spec(
    NEWMAT::ColumnVector& pt, int numopt, const NEWMAT::ColumnVector& tol,
    float (*func)(const NEWMAT::ColumnVector&), ParEvalFn&& par_eval,
    int& iterations_done, int max_iter, const NEWMAT::ColumnVector& boundguess,
    const std::string& type) {
  NEWMAT::ColumnVector inv_tol(tol.Nrows());
  inv_tol = 0.0;
  for (int n = 1; n <= tol.Nrows(); ++n) {
    if (std::fabs(tol(n)) > 1e-15) inv_tol(n) = std::fabs(1.0 / tol(n));
  }
  inv_tol /= static_cast<float>(tol.Nrows());
  NEWMAT::Matrix dirs(pt.Nrows(), pt.Nrows());
  dirs = NEWMAT::IdentityMatrix(pt.Nrows());
  NEWMAT::ColumnVector dir(pt.Nrows()), initpt, deltaf(pt.Nrows());
  deltaf = 0.0f;
  int lit = 0, littot = 0, it = 0;
  float fval = 0.0f, fval2 = 0.0f, bndguess = 0.0f, finit = 0.0f, fend = 0.0f, fextrap = 0.0f;
  while ((++it) <= max_iter) {
    initpt = pt;
    bndguess = static_cast<float>(boundguess(std::min(it, boundguess.Nrows())));
    for (int n = 1; n <= numopt; ++n) {
      for (int m = 1; m <= pt.Nrows(); ++m) dir(m) = dirs(m, n);
      fval2 = optimise1d_spec(pt, dir, tol, lit, func, par_eval, 100, fval, bndguess);
      deltaf(n) = fval2 - fval;
      if (n == 1) finit = fval;
      fval = fval2;
      littot += lit;
    }
    const float avtol = static_cast<float>(NEWMAT::SP((initpt - pt), inv_tol).SumAbsoluteValue());
    if (avtol < 1.0f) break;
    if (type == "powell") {
      int bestm = 1;
      for (int m = 1; m <= numopt; ++m) {
        if (deltaf(m) < deltaf(bestm)) bestm = m;
      }
      fend = fval;
      fextrap = (*func)(initpt + 2 * (pt - initpt));
      const float df = std::fabs(deltaf(bestm));
      if ((2 * (finit - 2 * fend + fextrap) * (finit - fend - df) * (finit - fend - df)) <
          ((finit - fextrap) * (finit - fextrap) * df)) {
        if (fextrap < finit) {
          fval2 = optimise1d_spec(pt, pt - initpt, tol, lit, func, par_eval, 100, fval, bndguess);
          fval = fval2;
          littot += lit;
          for (int m = 1; m <= pt.Nrows(); ++m) dirs(m, bestm) = pt(m) - initpt(m);
        }
      }
    }
  }
  iterations_done = littot;
  return fval;
}

}  // namespace spec_opt

}  // namespace flirt23

namespace flirt22 = flirt23;
namespace flirt21 = flirt23;
