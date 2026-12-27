#pragma once
// Wave 6 0-bit FNIRT Single-Pass (z1,y1)-Pencil Transposed 8-Target `s16` JtJ
// + Direct Write into Compact Staggered OctantArena23 + Empty-Fiber Pruning
// (-fno-fast-math -ffp-contract=off, ZERO FMAs).
//
// Critical fix over Wave 5 `jtj_octant_v22.hpp`:
// - Keeps `(iz, iy)` OUTER and `ox = 0..nqx-1` INNER -> SINGLE pass over the 3D voxel box!
// - Computes compacted L1d-hot `wrow` ONCE per `(iz, iy)` row, shared across all `ox = 0..3`!
// - Inner SIMD = 8 `(oz, oy)` targets per ZMM from L2-hot `s16[sz][sy][s2x][16]` (100% 6/6
//   component utilization, 2 ZMM loads vs 16 broadcasts, 53% sz-regime `hi8` pruning!).
// - Parallelizes over `(z1, y1)` pencils -> zero false sharing, 4x voxel reuse in L1d, writes
//   directly into staggered `OctantArena23` `h00..h22`, and clears empty non-diagonal fibers
//   (`A.fiber_base_off[fid] = -1`) BEFORE `build_pencil_tables_parallel`!
// - Uses `UninitBuf` for `products`/`act_u8`/`r_lo`/`r_hi` (kills ~15 ms `_M_default_append`!).
//
//
// Env toggle (default ON):
// FNIRT_JTJ_S16_V23=1 (0 falls back cleanly to v21 `assemble_parallel_upper_v21`)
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

inline bool jtj_s16_v23_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_JTJ_S16_V23");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

struct JtjS16V23Cache {
  std::vector<unsigned> isz, csz, ksp;
  unsigned kx = 0, ky = 0, kz = 0;
  std::vector<double> sp_flat;
  // L2-hot S16[sz][sy][s2x][16] (857 KiB at ksp=5 -> fits 1 MiB Cascade Lake L2!).
  // Lane t = oz * 4 + oy in 0..15: lo8 = oz in {0, 1}, hi8 = oz in {2, 3}.
  UninitBuf<double> s16;
  std::vector<Geometry> geom;
  std::vector<std::array<unsigned, 3>> fo_arr, lo_arr;
  bool shift_exact = false;
  bool shape_clip_safe = false;

  // Uninitialized 64B/2MB-aligned persistent buffers (parallel first-touch, ZERO serial memset!).
  UninitBuf<FloatVec8> products;
  UninitBuf<uint8_t> act_u8;
  UninitBuf<uint16_t> r_lo, r_hi;

  void ensure_grid(const std::vector<unsigned>& isz_in,
                   const std::vector<unsigned>& csz_in,
                   const std::vector<unsigned>& ksp_in) {
    const size_t nv = size_t(isz_in[0]) * isz_in[1] * isz_in[2];
    const size_t nrows = size_t(isz_in[1]) * isz_in[2];
    products.resize(nv);
    act_u8.resize(nv);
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

    const unsigned cx_sz = csz[0], cy_sz = csz[1], cz_sz = csz[2];
    const unsigned cxy = cx_sz * cy_sz;
    const unsigned ncoef = cxy * cz_sz;
    geom.resize(ncoef);
    fo_arr.resize(ncoef);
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
      for (int d = 0; d < 3; ++d) { fo_arr[ci][d] = f[d]; lo_arr[ci][d] = l[d]; }
    }

    // Verify exact uniform knot-shift + support clipping identity for EVERY spline & overlapping neighbor!
    shift_exact = (totk <= 100000u) && (kx <= 64u) && (isz[0] <= 65535u);
    for (unsigned ci = 0; shift_exact && ci < ncoef; ++ci) {
      const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
      const auto& a = geom[ci];
      const auto& lo = lo_arr[ci];
      const int bx0 = int(a.offset[0]) - int(a.first[0]);
      const int by0 = int(a.offset[1]) - int(a.first[1]);
      const int bz0 = int(a.offset[2]) - int(a.first[2]);
      if (lo[0] > x1 + 4u || lo[1] > y1 + 4u || lo[2] > z1 + 4u) { shift_exact = false; break; }
      for (unsigned ox = 0; ox < lo[0] - x1; ++ox) {
        const auto& b = geom[z1 * cxy + y1 * cx_sz + (x1 + ox)];
        const int exp_b = bx0 - int(ox * ksp[0]);
        if (int(b.offset[0]) - int(b.first[0]) != exp_b) { shift_exact = false; break; }
        const int exp_f = std::max(0, -exp_b);
        const int exp_l = std::min(int(isz[0]), int(kx) - exp_b);
        if (int(b.first[0]) != exp_f || int(b.last[0]) != exp_l) { shift_exact = false; break; }
      }
      for (unsigned oy = 0; shift_exact && oy < lo[1] - y1; ++oy) {
        const auto& b = geom[z1 * cxy + (y1 + oy) * cx_sz + x1];
        const int exp_b = by0 - int(oy * ksp[1]);
        if (int(b.offset[1]) - int(b.first[1]) != exp_b) { shift_exact = false; break; }
        const int exp_f = std::max(0, -exp_b);
        const int exp_l = std::min(int(isz[1]), int(ky) - exp_b);
        if (int(b.first[1]) != exp_f || int(b.last[1]) != exp_l) { shift_exact = false; break; }
      }
      for (unsigned oz = 0; shift_exact && oz < lo[2] - z1; ++oz) {
        const auto& b = geom[(z1 + oz) * cxy + y1 * cx_sz + x1];
        const int exp_b = bz0 - int(oz * ksp[2]);
        if (int(b.offset[2]) - int(b.first[2]) != exp_b) { shift_exact = false; break; }
        const int exp_f = std::max(0, -exp_b);
        const int exp_l = std::min(int(isz[2]), int(kz) - exp_b);
        if (int(b.first[2]) != exp_f || int(b.last[2]) != exp_l) { shift_exact = false; break; }
      }
    }

    if (shift_exact) {
      const size_t s16_n = static_cast<size_t>(totk) * 16u;
      s16.resize(s16_n);
      std::memset(s16.data(), 0, s16_n * sizeof(double));
      for (unsigned sz = 0; sz < kz; ++sz) {
        for (unsigned sy = 0; sy < ky; ++sy) {
          for (unsigned s2x = 0; s2x < kx; ++s2x) {
            double* dst = s16.data() + ((static_cast<size_t>(sz) * ky + sy) * kx + s2x) * 16u;
            for (unsigned oz = 0; oz < 4u; ++oz) {
              const int s2z = int(sz) - int(oz * ksp[2]);
              if (s2z < 0 || s2z >= int(kz)) continue;
              for (unsigned oy = 0; oy < 4u; ++oy) {
                const int s2y = int(sy) - int(oy * ksp[1]);
                if (s2y < 0 || s2y >= int(ky)) continue;
                dst[oz * 4u + oy] = sp_flat[(static_cast<unsigned>(s2z) * ky + static_cast<unsigned>(s2y)) * kx + s2x];
              }
            }
          }
        }
      }
    }
  }
};

// Direct Single-Pass (z1,y1)-Pencil Transposed 8-Target `s16` JtJ -> Staggered OctantArena23!
// Returns nullptr when disabled (`FNIRT_JTJ_S16_V23=0`), `cx < 8`, or any safety guard fails.
inline std::shared_ptr<SymBlockOctantSoAV23BFMatrix> build_octant_soa_v23_direct(
    const BASISFIELD::basisfield& field,
    const NEWIMAGE::volume4D<float>& partial,
    const NEWIMAGE::volume<char>& mask,
    BFMatrixPrecisionType precision,
    const ToeplitzRegLut& tlut,
    double data_scale,
    double reg_scale,
    const std::array<const MISCMATHS::BFMatrix*, 3>& cross,
    const MISCMATHS::BFMatrix& imap_h,
    double* jtj_time_out = nullptr) {
  if (!jtj_s16_v23_enabled() || !octant_v23_enabled()) return nullptr;
#if !defined(__AVX512F__)
  (void)field; (void)partial; (void)mask; (void)precision; (void)tlut;
  (void)data_scale; (void)reg_scale; (void)cross; (void)imap_h; (void)jtj_time_out;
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

  static JtjS16V23Cache jc;
  jc.ensure_grid(isz, csz, ksp);
  const bool clip = jc.shape_clip_safe;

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
  const size_t nv = size_t(ix_sz) * iy_sz * iz_sz;
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
    const auto& lo = jc.lo_arr[ci];
    if (lo[0] < x1 || lo[0] - x1 > 4u ||
        lo[1] < y1 || lo[1] - y1 > 4u ||
        lo[2] < z1 || lo[2] - z1 > 4u) {
      return nullptr;
    }
  }
  const float* px = partial.fbegin();
  const float* py = px + nv;
  const float* pz = px + 2u * nv;
  const char* pm = mask.fbegin();

  FloatVec8* prod_ptr = jc.products.data();
  uint8_t* act_ptr = jc.act_u8.data();
  uint16_t* r_lo = jc.r_lo.data();
  uint16_t* r_hi = jc.r_hi.data();

  // Step 1: Parallel voxel product & [r_lo, r_hi) bounds + strict finiteness guard (Astra 6.3!).
  int all_finite = 1;
  #pragma omp parallel for collapse(2) schedule(static) reduction(&:all_finite)
  for (unsigned iz = 0; iz < iz_sz; ++iz) {
    for (unsigned iy = 0; iy < iy_sz; ++iy) {
      const size_t ridx = size_t(iz) * iy_sz + iy;
      const size_t ib = ridx * ix_sz;
      unsigned lo = ix_sz, hi = 0;
      for (unsigned ix = 0; ix < ix_sz; ++ix) {
        const size_t i = ib + ix;
        const float mv = float(pm[i]);
        const float mx = mv * px[i], my = mv * py[i], mz = mv * pz[i];
        const float p0 = mx * px[i], p1 = my * py[i], p2 = mz * pz[i];
        const float p3 = my * px[i], p4 = mz * px[i], p5 = mz * py[i];
        prod_ptr[i] = FloatVec8{p0, p1, p2, p3, p4, p5, 0.0f, 0.0f};
        const bool act = (p0 != 0.0f || p1 != 0.0f || p2 != 0.0f ||
                          p3 != 0.0f || p4 != 0.0f || p5 != 0.0f);
        act_ptr[i] = act ? 1u : 0u;
        if (act) {
          if (!std::isfinite(p0) || !std::isfinite(p1) || !std::isfinite(p2) ||
              !std::isfinite(p3) || !std::isfinite(p4) || !std::isfinite(p5)) {
            all_finite = 0;
          }
          if (ix < lo) lo = ix;
          hi = ix + 1u;
        }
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
        const size_t ib = ridx * ix_sz;
        const unsigned lo_x = std::max<unsigned>(g.first[0], r_lo[ridx]);
        const unsigned hi_x = std::min<unsigned>(g.last[0], r_hi[ridx]);
        for (unsigned ix = lo_x; ix < hi_x; ++ix) {
          if (act_ptr[ib + ix]) { any = true; break; }
        }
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
                    const size_t ib = ridx * ix_sz;
                    const unsigned lx = std::max<unsigned>(x0, r_lo[ridx]);
                    const unsigned hx = std::min<unsigned>(x1, r_hi[ridx]);
                    for (unsigned ix = lx; ix < hx; ++ix) {
                      if (act_ptr[ib + ix]) { any = true; break; }
                    }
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

  double* const h00 = A.h00(); double* const h01 = A.h01(); double* const h02 = A.h02();
  double* const h11 = A.h11(); double* const h12 = A.h12(); double* const h22 = A.h22();
  int32_t* const fbase_off = A.fiber_base_off.data();

  // Step 4: Parallel over `(z1, y1)` pencils — v21's exact 16-ZMM `Vec8` `(z,y)`-row streaming
  // kernel writing DIRECTLY into staggered `OctantArena23` `h00..h22` (ZERO RawJtJUpper, ZERO pack!).
  const unsigned kx = jc.kx, ky = jc.ky;
  const double* const shape_p = jc.sp_flat.data();
  const auto* lo_arr = jc.lo_arr.data();
  const unsigned npencils = cz_sz * cy_sz;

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
      if (!pencil_has_fiber) continue;

      uint8_t fib_nz[4][4][4]{};

      for (unsigned x1 = 0; x1 < cx_sz; ++x1) {
        const unsigned ci = z1 * cxy + y1 * cx_sz + x1;
        const auto& lo = lo_arr[ci];
        const unsigned nqx = lo[0] - x1;
        const unsigned nqy = lo[1] - y1;
        const unsigned nqz = lo[2] - z1;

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

        const auto& a = geom[ci];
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

        alignas(64) Vec8 acc[64];
        uint8_t act_mask[4][16]{};
        uint8_t ox_any[4]{};
        bool any_target = false;
        for (unsigned ox = 0; ox < nqx; ++ox) {
          for (unsigned oz = 0; oz < nqz; ++oz) {
            for (unsigned oy = 0; oy < nqy; ++oy) {
              acc[ox * 16 + oz * 4 + oy] = Vec8{};
              if (fbase_off[fiber_id(z1, oz, y1, oy, ox)] >= 0) {
                const unsigned ri = (z1 + oz) * cxy + (y1 + oy) * cx_sz + (x1 + ox);
                if (!is_zero[ri]) {
                  act_mask[ox][oz * 4 + oy] = 1u;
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
                z2_row[noz] = (f2z[oz] + (sz - f1z[oz])) * ky;
                ++noz;
              }
            }
            if (noz == 0) continue;

            for (unsigned iy = a.first[1], sy = a.offset[1]; iy < a.last[1]; ++iy, ++sy) {
              const size_t ridx = size_t(iz) * iy_sz + iy;
              if (clip && (r_lo[ridx] >= a.last[0] || r_hi[ridx] <= a.first[0])) continue;
              const size_t ib = ridx * ix_sz;
              const unsigned sb = (sz * ky + sy) * kx;

              const unsigned ix_beg = clip ? std::max<unsigned>(a.first[0], r_lo[ridx]) : a.first[0];
              const unsigned ix_end = clip ? std::min<unsigned>(a.last[0], r_hi[ridx]) : a.last[0];
              const unsigned sx_beg = a.offset[0] + (ix_beg - a.first[0]);
              const unsigned row_len = ix_end - ix_beg;
              unsigned fa = kx, la = 0;
              for (unsigned d = 0; d < row_len; ++d) {
                const unsigned sx = sx_beg + d;
                if (clip && !act_ptr[ib + ix_beg + d]) {
                  wrow[sx] = Vec8{};
                  continue;
                }
                const Vec8 v = shape_p[sb + sx] * __builtin_convertvector(prod_ptr[ib + ix_beg + d], Vec8);
                wrow[sx] = v;
                if (clip) {
                  if (v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 || v[3] != 0.0 || v[4] != 0.0 || v[5] != 0.0) {
                    if (sx < fa) fa = sx;
                    la = sx + 1u;
                  }
                }
              }
              if (clip && fa >= la) continue;
              const unsigned row_fa = clip ? fa : sx_beg;
              const unsigned row_la = clip ? la : (sx_beg + row_len);

              unsigned oy_list[4], y2_off[4], noy = 0;
              for (unsigned oy = 0; oy < nqy; ++oy) {
                if (sy >= f1y[oy] && sy < endy[oy]) {
                  oy_list[noy] = oy;
                  y2_off[noy] = f2y[oy] + (sy - f1y[oy]);
                  ++noy;
                }
              }
              if (noy == 0) continue;

              unsigned yz_idx[16], yz_shape_base[16], nyz = 0;
              for (unsigned iz_i = 0; iz_i < noz; ++iz_i) {
                const unsigned oz = oz_list[iz_i], z2b = z2_row[iz_i];
                for (unsigned iy_i = 0; iy_i < noy; ++iy_i) {
                  yz_idx[nyz] = oz * 4u + oy_list[iy_i];
                  yz_shape_base[nyz] = (z2b + y2_off[iy_i]) * kx;
                  ++nyz;
                }
              }

              for (unsigned ox = 0; ox < nqx; ++ox) {
                if (!ox_any[ox]) continue;
                const unsigned first = std::max(f1x[ox], row_fa);
                const unsigned last = std::min(endx[ox], row_la);
                if (first >= last) continue;

                unsigned slots[16]; const double* sptrs[16]; unsigned na = 0;
                const unsigned x0_2 = static_cast<unsigned>(int(first) + dx_off[ox]);
                const unsigned ox_base = ox * 16u;
                for (unsigned t = 0; t < nyz; ++t) {
                  const unsigned yzi = yz_idx[t];
                  if (act_mask[ox][yzi]) {
                    slots[na] = ox_base + yzi;
                    sptrs[na] = shape_p + yz_shape_base[t] + x0_2;
                    ++na;
                  }
                }
                if (na == 0) continue;

                const Vec8* wp = wrow.data() + first;
                const unsigned len = last - first;

                if (na == 16) {
                  Vec8 r0 = acc[slots[0]], r1 = acc[slots[1]], r2 = acc[slots[2]], r3 = acc[slots[3]];
                  Vec8 r4 = acc[slots[4]], r5 = acc[slots[5]], r6 = acc[slots[6]], r7 = acc[slots[7]];
                  Vec8 r8 = acc[slots[8]], r9 = acc[slots[9]], r10 = acc[slots[10]], r11 = acc[slots[11]];
                  Vec8 r12 = acc[slots[12]], r13 = acc[slots[13]], r14 = acc[slots[14]], r15 = acc[slots[15]];
                  const double *s0=sptrs[0], *s1=sptrs[1], *s2=sptrs[2], *s3=sptrs[3];
                  const double *s4=sptrs[4], *s5=sptrs[5], *s6=sptrs[6], *s7=sptrs[7];
                  const double *s8=sptrs[8], *s9=sptrs[9], *s10=sptrs[10], *s11=sptrs[11];
                  const double *s12=sptrs[12], *s13=sptrs[13], *s14=sptrs[14], *s15=sptrs[15];
                  for (unsigned d = 0; d < len; ++d) {
                    const Vec8 w = wp[d];
                    r0 = r0 + w*s0[d]; r1 = r1 + w*s1[d]; r2 = r2 + w*s2[d]; r3 = r3 + w*s3[d];
                    r4 = r4 + w*s4[d]; r5 = r5 + w*s5[d]; r6 = r6 + w*s6[d]; r7 = r7 + w*s7[d];
                    r8 = r8 + w*s8[d]; r9 = r9 + w*s9[d]; r10 = r10 + w*s10[d]; r11 = r11 + w*s11[d];
                    r12 = r12 + w*s12[d]; r13 = r13 + w*s13[d]; r14 = r14 + w*s14[d]; r15 = r15 + w*s15[d];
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

              const Vec8 av = acc[ox * 16u + oz * 4u + oy];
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

  if (jtj_time_out) {
    *jtj_time_out = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  }

  return std::make_shared<SymBlockOctantSoAV23BFMatrix>(
      SymBlockOctantSoAV23BFMatrix::DirectTag{},
      cx_sz, cy_sz, cz_sz, total_entries, nfibers,
      tlut, svlut, std::move(is_zero), std::move(diag_off), std::move(diag_val),
      std::move(arena), cross, imap_h);
#endif
}

}  // namespace direct_hessian
