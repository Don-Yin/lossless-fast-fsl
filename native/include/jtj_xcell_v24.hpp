#pragma once
// Wave 7 FNIRT 0-bit JtJ: inline v23 Vec8 fold with row bitsets and fused
// cross Jte. Raster x-cell and transposed eight-target folds are opt-in.
// Compile -fno-fast-math -ffp-contract=off.
#include "octant_soa_v24.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace direct_hessian {

inline bool jtj_xcell_v24_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_XCELL_JTJ_V24");
    return e && std::strcmp(e, "1") == 0;
  }();
  return on;
}

inline bool jtj_transpose_v24_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("FNIRT_TRANSPOSE_JTJ_V24");
    return e && std::strcmp(e, "1") == 0;
  }();
  return on;
}

inline bool jtj_fuse_jte_v24_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("FNIRT_FUSE_JTE_V24");
    return !e || std::strcmp(e, "0") != 0;
  }();
  return on;
}

inline uint64_t xcell_low_mask_v24(unsigned n) {
  return n >= 64u ? ~uint64_t(0) : (uint64_t(1) << n) - 1u;
}

// Every row has one zero sentinel so a <=64-bit window can cross a word boundary.
inline uint64_t xcell_row_bits_v24(const uint64_t* row, unsigned x) {
  const unsigned bit = x & 63u;
  const uint64_t* word = row + (x >> 6);
  return bit ? ((*word >> bit) | (word[1] << (64u - bit))) : *word;
}

inline bool xcell_row_any_v24(const uint64_t* row, unsigned first, unsigned last) {
  for (; first < last; ) {
    const unsigned width = std::min(64u, last - first);
    if (xcell_row_bits_v24(row, first) & xcell_low_mask_v24(width)) return true;
    first += width;
  }
  return false;
}

#if defined(__AVX512F__)
using JteWeightV24 = float __attribute__((vector_size(16)));
using JteAccumV24 = double __attribute__((vector_size(32)));

// Expand voxels in cell order, and for each voxel update independent targets.
// The accumulator stays in the same register across the leading/full/tail cells.
template <size_t... D, typename Step>
inline __attribute__((always_inline)) void jtj_full_cell_v24(
    unsigned d, Step&& step, std::index_sequence<D...>) {
  (step(d + D), ...);
}

template <unsigned K, size_t... T>
inline __attribute__((always_inline)) void jtj_target_registers_v24(
    Vec8* acc, const unsigned* slots, const double* const* shapes,
    const Vec8* w, unsigned len, unsigned leading, std::index_sequence<T...>) {
  // Scalar pack rather than Vec8[N]: GCC was staging the array through
  // the stack around the leading/full/tail loops even after isolating it.
  auto fold = [&](auto... r) __attribute__((always_inline)) {
    auto step = [&](unsigned d) __attribute__((always_inline)) {
      const Vec8 v = w[d];
      ((r = r + v * shapes[T][d]), ...);
    };
    unsigned d = 0;
    if constexpr (K > 0) {
      #pragma GCC unroll 1
      for (; d < leading; ++d) step(d);
      for (; d + K <= len; d += K) jtj_full_cell_v24(d, step, std::make_index_sequence<K>{});
    }
    #pragma GCC unroll 1
    for (; d < len; ++d) step(d);
#if defined(__GNUC__) && !defined(__clang__)
    // Register-allocation barrier, no emitted instruction: recompute the
    // scatter addresses here instead of saving eight addresses across the fold.
    if constexpr (K > 0u && sizeof...(T) >= 8u) asm("" : "+r"(slots));
#endif
    ((acc[slots[T]] = r), ...);
  };
  fold(acc[slots[T]]...);
}

// Keep the hot fold separate from the pencil builder and its live Jte,
// packing, and geometry state. X-cell uses at most eight ZMM sums.
template <size_t N, unsigned K>
inline __attribute__((noinline)) void jtj_target_tile_v24(
    Vec8* acc, const unsigned* slots, const double* const* shapes,
    const Vec8* w, unsigned len, unsigned leading) {
  jtj_target_registers_v24<K>(acc, slots, shapes, w, len, leading, std::make_index_sequence<N>{});
}

template <unsigned K>
inline __attribute__((always_inline)) void jtj_segment_v24(
    Vec8* acc, const unsigned* slots, const double* const* shapes,
    unsigned targets, const Vec8* w, unsigned len, unsigned raster_x) {
  if constexpr (K == 0u) {
    // The v23 Vec8 segment loop: voxel outer, 16/8/4/2/1 target register chains.
    if (targets == 16u) {
      jtj_target_tile_v24<16, 0>(acc, slots, shapes, w, len, 0u);
      return;
    }
  }
  unsigned leading = 0u;
  if constexpr (K > 0u) {
    const unsigned rem = raster_x % K;
    leading = std::min(len, rem != 0u ? K - rem : 0u);
  }
  auto group = [&](auto count) {
    constexpr unsigned N = decltype(count)::value;
    if (targets >= N) {
      jtj_target_tile_v24<N, K>(acc, slots, shapes, w, len, leading);
      targets -= N; slots += N; shapes += N;
    }
  };
  group(std::integral_constant<unsigned, 8>{});
  if constexpr (K != 0u) group(std::integral_constant<unsigned, 8>{});
  group(std::integral_constant<unsigned, 4>{});
  group(std::integral_constant<unsigned, 2>{});
  group(std::integral_constant<unsigned, 1>{});
}
#endif


#if defined(__AVX512F__)
// One ZMM per component, eight independent (oz,oy) target folds in the lanes.
// Batches of two consecutive voxels, never two partial sums of a fold.
struct JtjS16PartV24 { __m512d v[6]; };

template <bool High>
inline __attribute__((noinline)) void jtj_s16_row_v24(
    JtjS16PartV24* dst, const Vec8* w, const double* s, unsigned len, uint16_t live) {
  const __mmask8 m0 = __mmask8(live);
  const __mmask8 m1 = __mmask8(live >> 8);
  const bool low = m0 != 0;
  __m512d a0 = dst[0].v[0], a1 = dst[0].v[1], a2 = dst[0].v[2];
  __m512d a3 = dst[0].v[3], a4 = dst[0].v[4], a5 = dst[0].v[5];
  __m512d b0{}, b1{}, b2{}, b3{}, b4{}, b5{};
  if constexpr (High) {
    b0 = dst[1].v[0]; b1 = dst[1].v[1]; b2 = dst[1].v[2];
    b3 = dst[1].v[3]; b4 = dst[1].v[4]; b5 = dst[1].v[5];
  }
  auto step = [&](unsigned i) __attribute__((always_inline)) {
    const double* sample = s + size_t(i) * 16u;
    const __m512d w0 = _mm512_set1_pd(w[i][0]), w1 = _mm512_set1_pd(w[i][1]);
    const __m512d w2 = _mm512_set1_pd(w[i][2]), w3 = _mm512_set1_pd(w[i][3]);
    const __m512d w4 = _mm512_set1_pd(w[i][4]), w5 = _mm512_set1_pd(w[i][5]);
    if (low) {
      const __m512d v = _mm512_load_pd(sample);
      a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(w0, v));
      a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(w1, v));
      a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(w2, v));
      a3 = _mm512_mask_add_pd(a3, m0, a3, _mm512_mul_pd(w3, v));
      a4 = _mm512_mask_add_pd(a4, m0, a4, _mm512_mul_pd(w4, v));
      a5 = _mm512_mask_add_pd(a5, m0, a5, _mm512_mul_pd(w5, v));
    }
    if constexpr (High) {
      const __m512d v = _mm512_load_pd(sample + 8);
      b0 = _mm512_mask_add_pd(b0, m1, b0, _mm512_mul_pd(w0, v));
      b1 = _mm512_mask_add_pd(b1, m1, b1, _mm512_mul_pd(w1, v));
      b2 = _mm512_mask_add_pd(b2, m1, b2, _mm512_mul_pd(w2, v));
      b3 = _mm512_mask_add_pd(b3, m1, b3, _mm512_mul_pd(w3, v));
      b4 = _mm512_mask_add_pd(b4, m1, b4, _mm512_mul_pd(w4, v));
      b5 = _mm512_mask_add_pd(b5, m1, b5, _mm512_mul_pd(w5, v));
    }
  };
  unsigned i = 0;
  for (; i + 2u <= len; i += 2u) { step(i); step(i + 1u); }
  if (i < len) step(i);
  dst[0].v[0] = a0; dst[0].v[1] = a1; dst[0].v[2] = a2;
  dst[0].v[3] = a3; dst[0].v[4] = a4; dst[0].v[5] = a5;
  if constexpr (High) {
    dst[1].v[0] = b0; dst[1].v[1] = b1; dst[1].v[2] = b2;
    dst[1].v[3] = b3; dst[1].v[4] = b4; dst[1].v[5] = b5;
  }
}

struct JtjXCellV24Cache {
  std::vector<unsigned> isz, csz, ksp;
  unsigned kx = 0, ky = 0, kz = 0;
  std::vector<double> sp_flat;
  std::vector<Geometry> geom;
  std::vector<std::array<unsigned, 3>> lo_arr;
  bool shape_clip_safe = false;
  bool s16_shift_exact = false;
  UninitBuf<double> s16;

  UninitBuf<FloatVec8> products;
  UninitBuf<uint64_t> row_bitmap;
  UninitBuf<uint16_t> r_lo, r_hi;
  std::vector<uint64_t> shape_nonzero;
  UninitBuf<JteWeightV24> jte_weights;
  UninitBuf<uint16_t> jte_lo, jte_hi;

  void ensure_grid(const std::vector<unsigned>& isz_in,
                   const std::vector<unsigned>& csz_in,
                   const std::vector<unsigned>& ksp_in) {
    const size_t nv = size_t(isz_in[0]) * isz_in[1] * isz_in[2];
    const size_t nrows = size_t(isz_in[1]) * isz_in[2];
    products.resize(nv);
    row_bitmap.resize(nrows * ((size_t(isz_in[0]) + 63u) / 64u + 1u));
    r_lo.resize(nrows);
    r_hi.resize(nrows);

    if (isz == isz_in && csz == csz_in && ksp == ksp_in && !sp_flat.empty()) return;
    isz = isz_in; csz = csz_in; ksp = ksp_in;

    Spline3D<double> sp(3, ksp);
    kx = sp.KernelSize(0); ky = sp.KernelSize(1); kz = sp.KernelSize(2);
    const unsigned totk = sp.TotalKernelSize();
    sp_flat.resize(totk);
    shape_clip_safe = true;
    for (unsigned i = 0; i < totk; ++i) {
      const double v = sp[i];
      sp_flat[i] = v;
      if (v != 0.0 && !(v >= std::ldexp(1.0, -200) && v <= 1.0)) shape_clip_safe = false;
    }

    shape_nonzero.clear();
    if (shape_clip_safe && kx <= 64u) {
      shape_nonzero.assign(size_t(ky) * kz, 0u);
      for (size_t row = 0; row < shape_nonzero.size(); ++row) {
        for (unsigned sx = 0; sx < kx; ++sx) {
          if (sp_flat[row * kx + sx] != 0.0) shape_nonzero[row] |= uint64_t(1) << sx;
        }
      }
    }

    const unsigned cx_sz = csz[0], cy_sz = csz[1], cz_sz = csz[2];
    const unsigned cxy = cx_sz * cy_sz;
    const unsigned ncoef = cxy * cz_sz;
    geom.resize(ncoef);
    lo_arr.resize(ncoef);

    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z = ci / cxy, y = (ci % cxy) / cx_sz, x = ci % cx_sz;
      std::vector<unsigned> p = {x, y, z}, f(3), l(3), o(3);
      sp.RangeInField(p, isz, f, l);
      sp.OffsetIntoKernel(p, isz, o);
      for (int d = 0; d < 3; ++d) {
        geom[ci].first[d] = f[d]; geom[ci].last[d] = l[d]; geom[ci].offset[d] = o[d];
      }
      sp.RangeOfOverlappingSplines(p, isz, f, l);
      for (int d = 0; d < 3; ++d) lo_arr[ci][d] = l[d];
    }

    // Check the actual clipped spline geometry, not just the nominal knot
    // spacing. Unusual kernels fall back to the exact Vec8 fold.
    const unsigned stride[3] = {1u, cx_sz, cxy};
    const unsigned kernel[3] = {kx, ky, kz};
    s16_shift_exact = jtj_transpose_v24_enabled() && !jtj_xcell_v24_enabled() &&
                      shape_clip_safe && totk <= 100000u;
    for (unsigned ci = 0; s16_shift_exact && ci < ncoef; ++ci) {
      const unsigned c[3] = {ci % cx_sz, (ci % cxy) / cx_sz, ci / cxy};
      const auto& a = geom[ci];
      for (unsigned d = 0; d < 3 && s16_shift_exact; ++d) {
        const unsigned end = lo_arr[ci][d];
        if (end < c[d] || end > csz[d] || end - c[d] > 4u) { s16_shift_exact = false; break; }
        const int bias = int(a.offset[d]) - int(a.first[d]);
        for (unsigned o = 0; o < end - c[d]; ++o) {
          const auto& b = geom[ci + o * stride[d]];
          const int s = bias - int(o * ksp[d]);
          if (int(b.offset[d]) - int(b.first[d]) != s ||
              int(b.first[d]) != std::max(0, -s) ||
              int(b.last[d]) != std::min(int(isz[d]), int(kernel[d]) - s)) {
            s16_shift_exact = false;
            break;
          }
        }
      }
    }
    if (s16_shift_exact) {
      s16.resize(size_t(totk) * 16u);
      #pragma omp parallel for schedule(static)
      for (unsigned yz = 0; yz < ky * kz; ++yz) {
        const unsigned sz = yz / ky, sy = yz % ky;
        for (unsigned sx = 0; sx < kx; ++sx) {
          double* row = s16.data() + (size_t(yz) * kx + sx) * 16u;
          for (unsigned oz = 0; oz < 4u; ++oz)
            for (unsigned oy = 0; oy < 4u; ++oy) {
              const int z = int(sz) - int(oz * ksp[2]);
              const int y = int(sy) - int(oy * ksp[1]);
              row[oz * 4u + oy] = (z >= 0 && y >= 0) ? sp_flat[(unsigned(z) * ky + unsigned(y)) * kx + sx] : 0.0;
            }
        }
      }
    }
  }
};
#endif

#if defined(__AVX512F__)
// Shares voxel product formation and the pencil owner with JtJ. Keep its
// accumulator and row bounds out of the inline JtJ recurrence's registers.
static inline __attribute__((noinline)) void run_cross_jte_spline_v24(
    const JtjXCellV24Cache& jc, const Geometry& g, unsigned nx, unsigned ny,
    unsigned ci, unsigned ncoef, double* out) {
  JteAccumV24 acc{};
  const unsigned kx = jc.kx, ky = jc.ky;
  const auto* shape = jc.sp_flat.data();
  for (unsigned z = g.first[2], sz = g.offset[2]; z < g.last[2]; ++z, ++sz) {
    for (unsigned y = g.first[1], sy = g.offset[1]; y < g.last[1]; ++y, ++sy) {
      const size_t r = size_t(z) * ny + y;
      const unsigned lo = std::max<unsigned>(g.first[0], jc.jte_lo[r]);
      const unsigned hi = std::min<unsigned>(g.last[0], jc.jte_hi[r]);
      const auto* w = jc.jte_weights.data() + r * nx;
      const auto* sp = shape + (size_t(sz) * ky + sy) * kx + g.offset[0];
      for (unsigned x = lo; x < hi; ++x) {
        const JteWeightV24 v = w[x];
        if (v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f) continue;
        acc = acc + __builtin_convertvector(v, JteAccumV24) * sp[x - g.first[0]];
      }
    }
  }
  for (unsigned axis = 0; axis < 3u; ++axis) out[axis * ncoef + ci] = acc[axis];
}

struct JtjPencilArgsV24 {
  const JtjXCellV24Cache& jc;
  const ToeplitzRegLut& tlut;
  const SignVariantLut23& svlut;
  const uint8_t* is_zero;
  OctantArena23& arena;
  int32_t* diag_off;
  double* diag_val;
  double data_scale;
  double* cross_jte;
};

// Compile each fold separately. Only the default's inline Vec8 recurrence
// enters its OpenMP worker; alternate fold state never enters that frame.
template <bool Transpose, unsigned Tile>
static inline __attribute__((always_inline)) void run_jtj_pencils_v24(const JtjPencilArgsV24& arg) {
  const auto& jc = arg.jc;
  const auto& tlut = arg.tlut;
  const auto& svlut = arg.svlut;
  auto& A = arg.arena;
  const auto* is_zero = arg.is_zero;
  auto* diag_off = arg.diag_off;
  auto* diag_val = arg.diag_val;
  auto* cross_jte = arg.cross_jte;
  const bool fuse = cross_jte != nullptr;
  const double data_scale = arg.data_scale;
  const unsigned cx_sz = jc.csz[0], cy_sz = jc.csz[1], cz_sz = jc.csz[2];
  const unsigned ix_sz = jc.isz[0], iy_sz = jc.isz[1];
  const unsigned cxy = cx_sz * cy_sz, ncoef = cxy * cz_sz;
  const size_t nwords = (size_t(ix_sz) + 63u) / 64u + 1u;
  const bool clip = jc.shape_clip_safe;
  const Geometry* geom = jc.geom.data();
  const FloatVec8* prod_ptr = jc.products.data();
  const uint64_t* row_bitmap = jc.row_bitmap.data();
  const uint16_t* r_lo = jc.r_lo.data();
  const uint16_t* r_hi = jc.r_hi.data();
  auto fiber_id = [cy_sz](unsigned zm, unsigned az, unsigned ym, unsigned ay, unsigned ax) -> size_t {
    return ((((size_t(zm) * 4u + az) * cy_sz + ym) * 4u + ay) * 4u + ax);
  };
  double* const h00 = A.h00(); double* const h01 = A.h01(); double* const h02 = A.h02();
  double* const h11 = A.h11(); double* const h12 = A.h12(); double* const h22 = A.h22();
  int32_t* const fbase_off = A.fiber_base_off.data();
  const unsigned kx = jc.kx, ky = jc.ky;
  const double* const shape_p = jc.sp_flat.data();
  const auto* lo_arr = jc.lo_arr.data();
  const unsigned npencils = cz_sz * cy_sz;
  const double* const s16 = Transpose ? jc.s16.data() : nullptr;

  #pragma omp parallel
  {
    std::vector<Vec8> wrow(kx);

    #pragma omp for schedule(dynamic, 4)
    for (unsigned pyz = 0; pyz < npencils; ++pyz) {
      const unsigned z1 = pyz / cy_sz;
      const unsigned y1 = pyz % cy_sz;
      const unsigned z_hi_lim = std::min(cz_sz, tlut.lo_z[z1]);
      const unsigned y_hi_lim = std::min(cy_sz, tlut.lo_y[y1]);
      const unsigned max_oz = std::min(4u, z_hi_lim - z1);
      const unsigned max_oy = std::min(4u, y_hi_lim - y1);

      bool pencil_has_fiber = false;
      for (unsigned oz = 0; oz < max_oz && !pencil_has_fiber; ++oz) {
        for (unsigned oy = 0; oy < max_oy && !pencil_has_fiber; ++oy) {
          for (unsigned ox = 0; ox < 4u; ++ox) {
            if (fbase_off[fiber_id(z1, oz, y1, oy, ox)] >= 0) { pencil_has_fiber = true; break; }
          }
        }
      }
      if (!pencil_has_fiber && !fuse) continue;

      uint8_t fib_nz[4][4][4]{};

      for (unsigned x1 = 0; x1 < cx_sz; ++x1) {
        const unsigned ci = z1 * cxy + y1 * cx_sz + x1;
        const auto& lo = lo_arr[ci];
        const unsigned nqx = lo[0] - x1;
        const unsigned nqy = lo[1] - y1;
        const unsigned nqz = lo[2] - z1;

        const auto& a = geom[ci];
        if (fuse) run_cross_jte_spline_v24(jc, a, ix_sz, iy_sz, ci, ncoef, cross_jte);
        if (!pencil_has_fiber) continue;
        if (is_zero[ci]) {
          for (unsigned oz = 0; oz < max_oz; ++oz) {
            for (unsigned oy = 0; oy < max_oy; ++oy) {
              for (unsigned ox = 0; ox < 4u && x1 + ox < cx_sz; ++ox) {
                const int32_t boff = fbase_off[fiber_id(z1, oz, y1, oy, ox)];
                if (boff < 0) continue;
                const unsigned xlen = cx_sz - ox;
                const uint8_t nvar = svlut.var_cnt[oz][oy][ox];
                const bool is_diag_f = (oz == 0 && oy == 0 && ox == 0);
                for (uint8_t v = 0; v < nvar; ++v) {
                  const double d0 = 0.0 + svlut.distinct_rs[oz][oy][ox][v];
                  const size_t p = static_cast<size_t>(boff) + static_cast<size_t>(v) * xlen + x1;
                  h00[p] = d0; h01[p] = 0.0; h02[p] = 0.0;
                  h11[p] = d0; h12[p] = 0.0; h22[p] = d0;
                  if (is_diag_f) {
                    diag_off[ci] = static_cast<int32_t>(p);
                    diag_val[ci] = d0; diag_val[ncoef + ci] = d0; diag_val[2u * ncoef + ci] = d0;
                  }
                }
              }
            }
          }
          continue;
        }

        unsigned f1x[4], endx[4]; int dx_off[4];
        for (unsigned ox = 0; ox < nqx; ++ox) {
          const auto& b = geom[z1 * cxy + y1 * cx_sz + (x1 + ox)];
          f1x[ox] = static_cast<unsigned>(std::max(int(b.first[0]) - int(a.first[0]), 0)) + a.offset[0];
          const unsigned f2x = static_cast<unsigned>(std::max(int(a.first[0]) - int(b.first[0]), 0)) + b.offset[0];
          endx[ox] = std::min(a.last[0], b.last[0]) - a.first[0] + a.offset[0];
          dx_off[ox] = int(f2x) - int(f1x[ox]);
        }
        unsigned f1y[4], f2y[4], endy[4];
        for (unsigned oy = 0; oy < nqy; ++oy) {
          const auto& b = geom[z1 * cxy + (y1 + oy) * cx_sz + x1];
          f1y[oy] = static_cast<unsigned>(std::max(int(b.first[1]) - int(a.first[1]), 0)) + a.offset[1];
          f2y[oy] = static_cast<unsigned>(std::max(int(a.first[1]) - int(b.first[1]), 0)) + b.offset[1];
          endy[oy] = std::min(a.last[1], b.last[1]) - a.first[1] + a.offset[1];
        }
        unsigned f1z[4], f2z[4], endz[4];
        for (unsigned oz = 0; oz < nqz; ++oz) {
          const auto& b = geom[(z1 + oz) * cxy + y1 * cx_sz + x1];
          f1z[oz] = static_cast<unsigned>(std::max(int(b.first[2]) - int(a.first[2]), 0)) + a.offset[2];
          f2z[oz] = static_cast<unsigned>(std::max(int(a.first[2]) - int(b.first[2]), 0)) + b.offset[2];
          endz[oz] = std::min(a.last[2], b.last[2]) - a.first[2] + a.offset[2];
        }

        alignas(64) std::conditional_t<Transpose, JtjS16PartV24[4][2], Vec8[64]> acc;
        if constexpr (Transpose) std::memset(acc, 0, sizeof(acc));
        uint16_t act_mask[4]{};
        uint8_t ox_any[4]{};
        bool any_target = false;
        for (unsigned ox = 0; ox < nqx; ++ox) {
          for (unsigned oz = 0; oz < nqz; ++oz) {
            for (unsigned oy = 0; oy < nqy; ++oy) {
              if constexpr (!Transpose) acc[ox * 16 + oz * 4 + oy] = Vec8{};
              if (fbase_off[fiber_id(z1, oz, y1, oy, ox)] >= 0) {
                const unsigned ri = (z1 + oz) * cxy + (y1 + oy) * cx_sz + (x1 + ox);
                if (!is_zero[ri]) {
                  act_mask[ox] |= uint16_t(1u << (oz * 4u + oy));
                  ox_any[ox] = 1u;
                  any_target = true;
                }
              }
            }
          }
        }

        if (any_target) {
          for (unsigned iz = a.first[2], sz = a.offset[2]; iz < a.last[2]; ++iz, ++sz) {
            unsigned oz_list[4], z2_row[4], noz = 0;
            for (unsigned oz = 0; oz < nqz; ++oz) {
              if (sz >= f1z[oz] && sz < endz[oz]) {
                oz_list[noz] = oz;
                if constexpr (!Transpose) z2_row[noz] = (f2z[oz] + (sz - f1z[oz])) * ky;
                ++noz;
              }
            }
            if (noz == 0) continue;

            for (unsigned iy = a.first[1], sy = a.offset[1]; iy < a.last[1]; ++iy, ++sy) {
              const size_t ridx = size_t(iz) * iy_sz + iy;
              const unsigned shape_row = sz * ky + sy;
              const unsigned sb = shape_row * kx;
              if (clip && (r_lo[ridx] >= a.last[0] || r_hi[ridx] <= a.first[0])) continue;
              const size_t ib = ridx * ix_sz;

              const unsigned ix_beg = clip ? std::max<unsigned>(a.first[0], r_lo[ridx]) : a.first[0];
              const unsigned ix_end = clip ? std::min<unsigned>(a.last[0], r_hi[ridx]) : a.last[0];
              if (ix_beg >= ix_end) continue;
              const unsigned sx_beg = a.offset[0] + (ix_beg - a.first[0]);
              unsigned row_fa = sx_beg, row_la = sx_beg + (ix_end - ix_beg);
              if (clip) {
                const uint64_t* bits = row_bitmap + ridx * nwords;
                if (kx <= 64u) {
                  const uint64_t live = xcell_row_bits_v24(bits, ix_beg) & xcell_low_mask_v24(ix_end - ix_beg)
                      & (jc.shape_nonzero[shape_row] >> sx_beg);
                  if (!live) continue;
                  row_fa = sx_beg + static_cast<unsigned>(__builtin_ctzll(live));
                  row_la = sx_beg + 64u - static_cast<unsigned>(__builtin_clzll(live));
                } else {
                  auto live = [&](unsigned sx) {
                    const unsigned ix = a.first[0] + (sx - a.offset[0]);
                    return ((bits[ix >> 6] >> (ix & 63u)) & 1u) && shape_p[sb + sx] != 0.0;
                  };
                  while (row_fa < row_la && !live(row_fa)) ++row_fa;
                  while (row_fa < row_la && !live(row_la - 1u)) --row_la;
                  if (row_fa == row_la) continue;
                }
              }
              // For safe nonnegative spline shapes, nonzero float weights cannot
              // underflow on the first FP64 multiply; bitset fa/la are the v23 bounds.
              for (unsigned sx = row_fa; sx < row_la; ++sx) {
                const unsigned ix = a.first[0] + (sx - a.offset[0]);
                // One AVX-512 conversion, then the first rounded multiply.
                const __m512d p = _mm512_cvtps_pd((__m256)prod_ptr[ib + ix]);
                wrow[sx] = _mm512_mul_pd(_mm512_set1_pd(shape_p[sb + sx]), p);
              }

              unsigned oy_list[4], y2_off[4], noy = 0;
              unsigned y_bits = 0;
              for (unsigned oy = 0; oy < nqy; ++oy) {
                if (sy >= f1y[oy] && sy < endy[oy]) {
                  y_bits |= 1u << oy;
                  if constexpr (!Transpose) {
                    oy_list[noy] = oy;
                    y2_off[noy++] = f2y[oy] + (sy - f1y[oy]);
                  }
                }
              }
              if (!y_bits) continue;

              unsigned yz_shape_base[16];
              uint16_t yz_present = 0;
              for (unsigned iz_i = 0; iz_i < noz; ++iz_i) {
                const unsigned zslot = oz_list[iz_i] * 4u;
                yz_present |= uint16_t(y_bits << zslot);
                if constexpr (!Transpose) {
                  const unsigned z2b = z2_row[iz_i];
                  for (unsigned iy_i = 0; iy_i < noy; ++iy_i)
                    yz_shape_base[zslot + oy_list[iy_i]] = (z2b + y2_off[iy_i]) * kx;
                }
              }

              for (unsigned ox = 0; ox < nqx; ++ox) {
                if (!ox_any[ox]) continue;
                const unsigned first = std::max(f1x[ox], row_fa);
                const unsigned last = std::min(endx[ox], row_la);
                if (first >= last) continue;

                const unsigned x0_2 = static_cast<unsigned>(int(first) + dx_off[ox]);
                unsigned live = yz_present & act_mask[ox];
                if (!live) continue;
                if constexpr (Transpose) {
                  const double* sp = s16 + (size_t(sb) + x0_2) * 16u;
                  const Vec8* wp = wrow.data() + first;
                  const unsigned len = last - first;
                  if (live & 0xff00u) jtj_s16_row_v24<true>(acc[ox], wp, sp, len, uint16_t(live));
                  else jtj_s16_row_v24<false>(acc[ox], wp, sp, len, uint16_t(live));
                } else {
                  unsigned slots[16]; const double* sptrs[16]; unsigned na = 0;
                  const unsigned ox_base = ox * 16u;
                  for (; live; live &= live - 1u) {
                    const unsigned yzi = static_cast<unsigned>(__builtin_ctz(live));
                    slots[na] = ox_base + yzi;
                    sptrs[na++] = shape_p + yz_shape_base[yzi] + x0_2;
                  }
                  if (!na) continue;
                  const Vec8* wp = wrow.data() + first;
                  const unsigned len = last - first;
                  if constexpr (Tile >= 3 && Tile <= 5) {
                    const unsigned raster_x = a.first[0] + (first - a.offset[0]);
                    jtj_segment_v24<Tile>(acc, slots, sptrs, na, wp, len, raster_x);
                  } else {

                    // Keep the measured v23 winner in this loop. The default
                    // fold has no calls or run-time tile dispatch between voxels.
                    if (na == 16) {
                      Vec8 r0 = acc[slots[0]], r1 = acc[slots[1]], r2 = acc[slots[2]], r3 = acc[slots[3]];
                      Vec8 r4 = acc[slots[4]], r5 = acc[slots[5]], r6 = acc[slots[6]], r7 = acc[slots[7]];
                      Vec8 r8 = acc[slots[8]], r9 = acc[slots[9]], r10 = acc[slots[10]], r11 = acc[slots[11]];
                      Vec8 r12 = acc[slots[12]], r13 = acc[slots[13]], r14 = acc[slots[14]], r15 = acc[slots[15]];
                      // All 16 targets are present in increasing (oz,oy) order.
                      // sptrs[4*z+y] factors into a z base and a signed y offset.
                      const double *s0=sptrs[0], *s4=sptrs[4], *s8=sptrs[8], *s12=sptrs[12];
                      const std::ptrdiff_t dy1 = sptrs[1] - s0, dy2 = sptrs[2] - s0, dy3 = sptrs[3] - s0;
                      for (unsigned d = 0; d < len; ++d) {
                        const Vec8 w = wp[d];
                        const std::ptrdiff_t d1 = d + dy1, d2 = d + dy2, d3 = d + dy3;
                        r0 = r0 + w*s0[d]; r1 = r1 + w*s0[d1]; r2 = r2 + w*s0[d2]; r3 = r3 + w*s0[d3];
                        r4 = r4 + w*s4[d]; r5 = r5 + w*s4[d1]; r6 = r6 + w*s4[d2]; r7 = r7 + w*s4[d3];
                        r8 = r8 + w*s8[d]; r9 = r9 + w*s8[d1]; r10 = r10 + w*s8[d2]; r11 = r11 + w*s8[d3];
                        r12 = r12 + w*s12[d]; r13 = r13 + w*s12[d1]; r14 = r14 + w*s12[d2]; r15 = r15 + w*s12[d3];
                      }
                      acc[slots[0]]=r0; acc[slots[1]]=r1; acc[slots[2]]=r2; acc[slots[3]]=r3;
                      acc[slots[4]]=r4; acc[slots[5]]=r5; acc[slots[6]]=r6; acc[slots[7]]=r7;
                      acc[slots[8]]=r8; acc[slots[9]]=r9; acc[slots[10]]=r10; acc[slots[11]]=r11;
                      acc[slots[12]]=r12; acc[slots[13]]=r13; acc[slots[14]]=r14; acc[slots[15]]=r15;
                      continue;
                    }
                    unsigned p = 0;
                    for (; p + 8 <= na; p += 8) {
                      Vec8 r0 = acc[slots[p+0]], r1 = acc[slots[p+1]], r2 = acc[slots[p+2]], r3 = acc[slots[p+3]];
                      Vec8 r4 = acc[slots[p+4]], r5 = acc[slots[p+5]], r6 = acc[slots[p+6]], r7 = acc[slots[p+7]];
                      const double *s0=sptrs[p+0], *s1=sptrs[p+1], *s2=sptrs[p+2], *s3=sptrs[p+3];
                      const double *s4=sptrs[p+4], *s5=sptrs[p+5], *s6=sptrs[p+6], *s7=sptrs[p+7];
                      for (unsigned d = 0; d < len; ++d) {
                        const Vec8 w = wp[d];
                        r0=r0+w*s0[d]; r1=r1+w*s1[d]; r2=r2+w*s2[d]; r3=r3+w*s3[d];
                        r4=r4+w*s4[d]; r5=r5+w*s5[d]; r6=r6+w*s6[d]; r7=r7+w*s7[d];
                      }
                      acc[slots[p+0]]=r0; acc[slots[p+1]]=r1; acc[slots[p+2]]=r2; acc[slots[p+3]]=r3;
                      acc[slots[p+4]]=r4; acc[slots[p+5]]=r5; acc[slots[p+6]]=r6; acc[slots[p+7]]=r7;
                    }
                    if (p + 4 <= na) {
                      Vec8 r0 = acc[slots[p+0]], r1 = acc[slots[p+1]], r2 = acc[slots[p+2]], r3 = acc[slots[p+3]];
                      const double *s0=sptrs[p+0], *s1=sptrs[p+1], *s2=sptrs[p+2], *s3=sptrs[p+3];
                      for (unsigned d = 0; d < len; ++d) {
                        const Vec8 w = wp[d];
                        r0=r0+w*s0[d]; r1=r1+w*s1[d]; r2=r2+w*s2[d]; r3=r3+w*s3[d];
                      }
                      acc[slots[p+0]]=r0; acc[slots[p+1]]=r1; acc[slots[p+2]]=r2; acc[slots[p+3]]=r3;
                      p += 4;
                    }
                    if (p + 2 <= na) {
                      Vec8 r0 = acc[slots[p+0]], r1 = acc[slots[p+1]];
                      const double *s0=sptrs[p+0], *s1=sptrs[p+1];
                      for (unsigned d = 0; d < len; ++d) { const Vec8 w = wp[d]; r0=r0+w*s0[d]; r1=r1+w*s1[d]; }
                      acc[slots[p+0]]=r0; acc[slots[p+1]]=r1;
                      p += 2;
                    }
                    if (p < na) {
                      Vec8 r0 = acc[slots[p]]; const double* s0 = sptrs[p];
                      for (unsigned d = 0; d < len; ++d) r0 = r0 + wp[d] * s0[d];
                      acc[slots[p]] = r0;
                    }
                  }
                }
              }
            }
          }
        }

        // Direct write into staggered `OctantArena23` `h00..h22` + track `fib_nz[oz][oy][ox]`!
        for (unsigned oz = 0; oz < max_oz; ++oz) {
          for (unsigned oy = 0; oy < max_oy; ++oy) {
            for (unsigned ox = 0; ox < 4u && x1 + ox < cx_sz; ++ox) {
              const int32_t boff = fbase_off[fiber_id(z1, oz, y1, oy, ox)];
              if (boff < 0) continue;
              const unsigned xlen = cx_sz - ox;
              const uint8_t nvar = svlut.var_cnt[oz][oy][ox];
              const bool is_diag_f = (oz == 0 && oy == 0 && ox == 0);
              const bool in_ov = (ox < nqx && oy < nqy && oz < nqz);

              if (!in_ov) {
                for (uint8_t v = 0; v < nvar; ++v) {
                  const double d0 = 0.0 + svlut.distinct_rs[oz][oy][ox][v];
                  const size_t p = static_cast<size_t>(boff) + static_cast<size_t>(v) * xlen + x1;
                  h00[p] = d0; h01[p] = 0.0; h02[p] = 0.0;
                  h11[p] = d0; h12[p] = 0.0; h22[p] = d0;
                }
                continue;
              }

              const unsigned yz = oz * 4u + oy;
              Vec8 av;
              if constexpr (Transpose) {
                const auto& s = acc[ox][yz >> 3];
                const unsigned l = yz & 7u;
                av = Vec8{s.v[0][l], s.v[1][l], s.v[2][l], s.v[3][l], s.v[4][l], s.v[5][l], 0.0, 0.0};
              } else {
                av = acc[ox * 16u + yz];
              }
              const double v00 = av[0], v11 = av[1], v22 = av[2];
              const double v01 = av[3], v02 = av[4], v12 = av[5];
              if (v00 != 0.0 || v11 != 0.0 || v22 != 0.0 || v01 != 0.0 || v02 != 0.0 || v12 != 0.0) {
                fib_nz[oz][oy][ox] = 1u;
              }
              const double s00 = v00 * data_scale;
              const double s11 = v11 * data_scale;
              const double s22 = v22 * data_scale;
              const double s01 = v01 * data_scale;
              const double s02 = v02 * data_scale;
              const double s12 = v12 * data_scale;

              for (uint8_t v = 0; v < nvar; ++v) {
                const double rs = svlut.distinct_rs[oz][oy][ox][v];
                const size_t p = static_cast<size_t>(boff) + static_cast<size_t>(v) * xlen + x1;
                const double d00 = s00 + rs;
                const double d11 = s11 + rs;
                const double d22 = s22 + rs;
                h00[p] = d00; h01[p] = s01; h02[p] = s02;
                h11[p] = d11; h12[p] = s12; h22[p] = d22;
                if (is_diag_f) {
                  diag_off[ci] = static_cast<int32_t>(p);
                  diag_val[ci] = d00; diag_val[ncoef + ci] = d11; diag_val[2u * ncoef + ci] = d22;
                }
              }
            }
          }
        }
      }

      // Prune empty non-diagonal fibers for this pencil BEFORE `build_pencil_tables_parallel`!
      for (unsigned oz = 0; oz < max_oz; ++oz) {
        for (unsigned oy = 0; oy < max_oy; ++oy) {
          for (unsigned ox = 0; ox < 4u; ++ox) {
            if (oz == 0 && oy == 0 && ox == 0) continue;
            const size_t fid = fiber_id(z1, oz, y1, oy, ox);
            if (fbase_off[fid] >= 0 && !fib_nz[oz][oy][ox]) {
              fbase_off[fid] = -1;
            }
          }
        }
      }
    }
  }
}

static inline __attribute__((noinline)) void run_jtj_inline_default_v24(const JtjPencilArgsV24& arg) {
  run_jtj_pencils_v24<false, 0>(arg);
}

static inline __attribute__((noinline)) void run_jtj_ablation_v24(const JtjPencilArgsV24& arg, unsigned tile) {
  if (arg.jc.s16_shift_exact) run_jtj_pencils_v24<true, 0>(arg);
  else if (tile == 5u) run_jtj_pencils_v24<false, 5>(arg);
  else if (tile == 4u) run_jtj_pencils_v24<false, 4>(arg);
  else run_jtj_pencils_v24<false, 3>(arg);
}
#endif

// If fusion is requested for a one-column mapper, replace cross[] with
// (-raw_Jte)*data_scale and optionally return raw_Jte as [x | y | z], 3*ncoef.
inline std::shared_ptr<SymBlockOctantSoAV24BFMatrix> build_octant_soa_v24_direct(
    const BASISFIELD::basisfield& field,
    const NEWIMAGE::volume4D<float>& partial,
    const NEWIMAGE::volume<char>& mask,
    BFMatrixPrecisionType precision,
    const ToeplitzRegLut& tlut,
    double data_scale,
    double reg_scale,
    const std::array<const MISCMATHS::BFMatrix*, 3>& cross,
    const MISCMATHS::BFMatrix& imap_h,
    double* jtj_time_out = nullptr,
    const NEWIMAGE::volume<float>* jte_ref = nullptr,
    NEWMAT::ColumnVector* out_cross_jte = nullptr) {
  if (!octant_v24_enabled()) return nullptr;
#if !defined(__AVX512F__)
  (void)field; (void)partial; (void)mask; (void)precision; (void)tlut;
  (void)data_scale; (void)reg_scale; (void)cross; (void)imap_h; (void)jtj_time_out;
  (void)jte_ref; (void)out_cross_jte;
  return nullptr;
#else
  const auto t_start = std::chrono::steady_clock::now();
  const auto* spline = dynamic_cast<const BASISFIELD::splinefield*>(&field);
  if (!spline || spline->Order() != 3 || spline->NDim() != 3 ||
      precision != MISCMATHS::BFMatrixDoublePrecision ||
      !tlut.valid || !std::isfinite(data_scale) || !std::isfinite(reg_scale) ||
      !fp_env_rn_clean_v23()) {
    return nullptr;
  }

  const std::vector<unsigned> isz = {field.FieldSz_x(), field.FieldSz_y(), field.FieldSz_z()};
  const std::vector<unsigned> csz = {field.CoefSz_x(), field.CoefSz_y(), field.CoefSz_z()};
  const std::vector<unsigned> ksp = {spline->Ksp_x(), spline->Ksp_y(), spline->Ksp_z()};
  const unsigned cx_sz = csz[0], cy_sz = csz[1], cz_sz = csz[2];
  if (cx_sz < 4u) return nullptr;
  const uint64_t ncoef64 = uint64_t(cx_sz) * uint64_t(cy_sz) * uint64_t(cz_sz);
  if (ncoef64 == 0 || ncoef64 > 65535ULL) return nullptr;

  const unsigned ix_sz = isz[0], iy_sz = isz[1], iz_sz = isz[2];
  if (ix_sz == 0u || iy_sz == 0u || iz_sz == 0u || ix_sz > 65535u) return nullptr;
  if (partial.tsize() < 3 ||
      static_cast<unsigned>(partial.xsize()) != ix_sz ||
      static_cast<unsigned>(partial.ysize()) != iy_sz ||
      static_cast<unsigned>(partial.zsize()) != iz_sz ||
      static_cast<unsigned>(mask.xsize()) != ix_sz ||
      static_cast<unsigned>(mask.ysize()) != iy_sz ||
      static_cast<unsigned>(mask.zsize()) != iz_sz) {
    return nullptr;
  }
  const unsigned cxy = cx_sz * cy_sz;
  const unsigned ncoef = static_cast<unsigned>(ncoef64);
  const size_t nrows = size_t(iy_sz) * iz_sz;
  const size_t nv = size_t(ix_sz) * nrows;
  const size_t nwords = (size_t(ix_sz) + 63u) / 64u + 1u;
  const bool fuse = jte_ref && imap_h.Ncols() == 1u && jtj_fuse_jte_v24_enabled();
  if (fuse && (jte_ref->xsize() != partial.xsize() || jte_ref->ysize() != partial.ysize() ||
               jte_ref->zsize() != partial.zsize())) return nullptr;
  if (!fuse && imap_h.Ncols() && std::any_of(cross.begin(), cross.end(), [](const auto* p) { return !p; }))
    return nullptr;

  static JtjXCellV24Cache jc;
  jc.ensure_grid(isz, csz, ksp);
  const bool clip = jc.shape_clip_safe;
  std::vector<double> cross_jte;
  if (fuse) {
    jc.jte_weights.resize(nv);
    jc.jte_lo.resize(nrows);
    jc.jte_hi.resize(nrows);
    cross_jte.resize(3u * ncoef);
  }
  const float* ref = fuse ? jte_ref->fbegin() : nullptr;
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
    const auto& lo = jc.lo_arr[ci];
    if (lo[0] < x1 || lo[0] - x1 > 4u ||
        lo[1] < y1 || lo[1] - y1 > 4u ||
        lo[2] < z1 || lo[2] - z1 > 4u ||
        lo[0] > cx_sz || lo[1] > cy_sz || lo[2] > cz_sz) {
      return nullptr;
    }
  }
  const float* px = partial.fbegin();
  const float* py = px + nv;
  const float* pz = px + 2u * nv;
  const char* pm = mask.fbegin();

  FloatVec8* prod_ptr = jc.products.data();
  uint64_t* row_bitmap = jc.row_bitmap.data();
  uint16_t* r_lo = jc.r_lo.data();
  uint16_t* r_hi = jc.r_hi.data();

  // Step 1: Parallel voxel product & [r_lo, r_hi) bounds + strict finiteness guard (Astra 6.3!).
  int all_finite = 1;
  #pragma omp parallel for collapse(2) schedule(static) reduction(&:all_finite)
  for (unsigned iz = 0; iz < iz_sz; ++iz) {
    for (unsigned iy = 0; iy < iy_sz; ++iy) {
      const size_t ridx = size_t(iz) * iy_sz + iy;
      const size_t ib = ridx * ix_sz;
      unsigned lo = ix_sz, hi = 0, jlo = ix_sz, jhi = 0;
      uint64_t activity = 0;
      uint64_t* bits = row_bitmap + ridx * nwords;
      for (unsigned ix = 0; ix < ix_sz; ++ix) {
        const size_t i = ib + ix;
        const float mv = float(pm[i]);
        const float mx = mv * px[i], my = mv * py[i], mz = mv * pz[i];
        const float p0 = mx * px[i], p1 = my * py[i], p2 = mz * pz[i];
        const float p3 = my * px[i], p4 = mz * px[i], p5 = mz * py[i];
        const bool act = (p0 != 0.0f || p1 != 0.0f || p2 != 0.0f ||
                          p3 != 0.0f || p4 != 0.0f || p5 != 0.0f);
        prod_ptr[i] = (act || !clip) ? FloatVec8{p0, p1, p2, p3, p4, p5, 0.0f, 0.0f} : FloatVec8{};
        const unsigned bit = ix & 63u;
        activity |= uint64_t(act) << bit;
        if (bit == 63u) { bits[ix >> 6] = activity; activity = 0; }
        if (fuse) {
          const float f0 = mx * ref[i], f1 = my * ref[i], f2 = mz * ref[i];
          jc.jte_weights[i] = JteWeightV24{f0, f1, f2, 0.0f};
          if (f0 != 0.0f || f1 != 0.0f || f2 != 0.0f) {
            jlo = std::min(jlo, ix);
            jhi = ix + 1u;
            if (!std::isfinite(f0) || !std::isfinite(f1) || !std::isfinite(f2)) all_finite = 0;
          }
        }
        if (act) {
          if (!std::isfinite(p0) || !std::isfinite(p1) || !std::isfinite(p2) ||
              !std::isfinite(p3) || !std::isfinite(p4) || !std::isfinite(p5)) {
            all_finite = 0;
          }
          if (ix < lo) lo = ix;
          hi = ix + 1u;
        }
      }
      if (ix_sz & 63u) bits[nwords - 2u] = activity;
      bits[nwords - 1u] = 0;
      if (fuse) {
        jc.jte_lo[ridx] = static_cast<uint16_t>(jlo);
        jc.jte_hi[ridx] = static_cast<uint16_t>(jhi);
      }
      r_lo[ridx] = static_cast<uint16_t>(lo);
      r_hi[ridx] = static_cast<uint16_t>(hi);
    }
  }
  if (!all_finite) return nullptr;

  // Step 2: Classify zero-splines in parallel.
  std::vector<uint8_t> is_zero(ncoef, 1u);
  const Geometry* geom = jc.geom.data();
  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const auto& g = geom[ci];
    bool any = false;
    for (unsigned iz = g.first[2]; iz < g.last[2] && !any; ++iz) {
      for (unsigned iy = g.first[1]; iy < g.last[1] && !any; ++iy) {
        const size_t ridx = size_t(iz) * iy_sz + iy;
        if (r_lo[ridx] >= g.last[0] || r_hi[ridx] <= g.first[0]) continue;
        const unsigned lo_x = std::max<unsigned>(g.first[0], r_lo[ridx]);
        const unsigned hi_x = std::min<unsigned>(g.last[0], r_hi[ridx]);
        any = xcell_row_any_v24(row_bitmap + ridx * nwords, lo_x, hi_x);
      }
    }
    is_zero[ci] = any ? 0u : 1u;
  }

  // Step 3: Allocate compact staggered OctantArena23 slots ONLY for fibers with ACTUAL active-voxel overlap!
  SignVariantLut23 svlut;
  svlut.init(tlut, reg_scale);

  auto arena = acquire_octant_arena23();
  OctantArena23& A = *arena;
  auto fiber_id = [cy_sz](unsigned zm, unsigned az, unsigned ym, unsigned ay, unsigned ax) -> size_t {
    return ((((size_t(zm) * 4u + az) * cy_sz + ym) * 4u + ay) * 4u + ax);
  };
  const size_t nfibers = size_t(cz_sz) * 4u * cy_sz * 4u * 4u;
  A.fiber_base_off.assign(nfibers, -1);
  std::vector<uint8_t> fiber_act(nfibers, 0u);

  #pragma omp parallel for collapse(2) schedule(static)
  for (unsigned zm = 0; zm < cz_sz; ++zm) {
    for (unsigned ym = 0; ym < cy_sz; ++ym) {
      for (unsigned az = 0; az < 4u && zm + az < tlut.lo_z[zm]; ++az) {
        for (unsigned ay = 0; ay < 4u && ym + ay < tlut.lo_y[ym]; ++ay) {
          for (unsigned ax = 0; ax < 4u; ++ax) {
            bool any = false;
            const bool is_diag_f = (az == 0 && ay == 0 && ax == 0);
            for (unsigned xm = 0; xm + ax < cx_sz && !any; ++xm) {
              if (xm + ax >= tlut.lo_x[xm]) continue;
              const unsigned ci = zm * cxy + ym * cx_sz + xm;
              if (is_zero[ci]) continue;
              if (is_diag_f) { any = true; break; }
              const unsigned ri = (zm + az) * cxy + (ym + ay) * cx_sz + (xm + ax);
              if (is_zero[ri]) continue;
              // Tight overlap check against [r_lo, r_hi) eliminates ~30% dead arena holes!
              const auto& ga = geom[ci];
              const auto& gb = geom[ri];
              const unsigned z0 = std::max(ga.first[2], gb.first[2]);
              const unsigned z1 = std::min(ga.last[2], gb.last[2]);
              const unsigned y0 = std::max(ga.first[1], gb.first[1]);
              const unsigned y1 = std::min(ga.last[1], gb.last[1]);
              const unsigned x0 = std::max(ga.first[0], gb.first[0]);
              const unsigned x1 = std::min(ga.last[0], gb.last[0]);
              if (z0 >= z1 || y0 >= y1 || x0 >= x1) continue;
              for (unsigned iz = z0; iz < z1 && !any; ++iz) {
                for (unsigned iy = y0; iy < y1 && !any; ++iy) {
                  const size_t ridx = size_t(iz) * iy_sz + iy;
                  if (r_lo[ridx] < x1 && r_hi[ridx] > x0) {
                    const unsigned lx = std::max<unsigned>(x0, r_lo[ridx]);
                    const unsigned hx = std::min<unsigned>(x1, r_hi[ridx]);
                    any = xcell_row_any_v24(row_bitmap + ridx * nwords, lx, hx);
                  }
                }
              }
            }
            if (any) fiber_act[fiber_id(zm, az, ym, ay, ax)] = 1u;
          }
        }
      }
    }
  }

  size_t total_entries = 8u;
  for (unsigned zm = 0; zm < cz_sz; ++zm) {
    for (unsigned az = 0; az < 4u; ++az) {
      for (unsigned ym = 0; ym < cy_sz; ++ym) {
        for (unsigned ay = 0; ay < 4u; ++ay) {
          for (unsigned ax = 0; ax < 4u; ++ax) {
            const size_t fid = fiber_id(zm, az, ym, ay, ax);
            if (fiber_act[fid]) {
              A.fiber_base_off[fid] = static_cast<int32_t>(total_entries);
              total_entries += static_cast<size_t>(svlut.var_cnt[az][ay][ax]) * (cx_sz - ax);
            }
          }
        }
      }
    }
  }
  if (total_entries > size_t(INT32_MAX - 1024)) return nullptr;
  A.ensure_entries(total_entries);

  const int n_tot = static_cast<int>(3u * ncoef + imap_h.Ncols());
  std::vector<int32_t> diag_off(ncoef, -1);
  std::vector<double> diag_val(static_cast<size_t>(n_tot), 0.0);

  const JtjPencilArgsV24 pencils{jc, tlut, svlut, is_zero.data(), A,
                                 diag_off.data(), diag_val.data(), data_scale,
                                 fuse ? cross_jte.data() : nullptr};
  const unsigned tile = jtj_xcell_v24_enabled() ? ksp[0] : 0u;
  if (jc.s16_shift_exact || (tile >= 3u && tile <= 5u)) run_jtj_ablation_v24(pencils, tile);
  else run_jtj_inline_default_v24(pencils);

  if (jtj_time_out) {
    *jtj_time_out = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  }

  auto result = std::make_shared<SymBlockOctantSoAV24BFMatrix>(
      SymBlockOctantSoAV24BFMatrix::DirectTag{},
      cx_sz, cy_sz, cz_sz, total_entries, nfibers,
      tlut, svlut, std::move(is_zero), std::move(diag_off), std::move(diag_val),
      std::move(arena), cross, imap_h, fuse ? cross_jte.data() : nullptr, data_scale);
  if (fuse && out_cross_jte) {
    out_cross_jte->ReSize(static_cast<int>(cross_jte.size()));
    std::copy(cross_jte.begin(), cross_jte.end(), out_cross_jte->Store());
  }
  return result;
#endif
}

}  // namespace direct_hessian
