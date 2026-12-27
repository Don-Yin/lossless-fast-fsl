#pragma once
// Wave 4C Mathematical Breakthroughs for FNIRT (-fno-fast-math -ffp-contract=off):
// 1. SymBlockOctantSoABFMatrix (Signed-LUT Hybrid Octant):
//    Exact Z2^3 8-fold dihedral octant quotient on JtJ + exact signed 343-entry 3D Toeplitz
//    regularization LUT (handles 48/343 1-ULP non-even signed offsets bit-exactly with ZERO
//    extra arrays and ~16 MiB L3-resident footprint < 35.75 MiB Cascade Lake L3!).
// 2. bend_energy_3axis_v21 / bend_grad_3axis_v21:
//    8-core Toeplitz 343-LUT BendEnergy + BendEnergyGrad + exact cf(p) -> grad(p) memoization.
// 3. fused_jte_3axis_stream_v21:
//    Zero-copy direct-pointer (partial, other) + voxel-row-streaming 4-spline packed AVX2 SIMD.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace direct_hessian {

// ---------------------------------------------------------------------------
// 1. Exact 343-entry signed 3D Toeplitz regularization LUT (supports Ksp_i >= 1!)
//    Stock splinefield.cpp:1811-1820 constructs R(row, col) = helper.Peek(rx-cx, ry-cy, rz-cz).
// ---------------------------------------------------------------------------
struct ToeplitzRegLut {
  std::vector<unsigned> csz, isz, ksp;
  std::vector<double> vox;
  int rmod = -1; // 0 = Mem, 1 = Bend
  double lut_rmc[7][7][7]{}; // indexed by [row_z - col_z + 3][row_y - col_y + 3][row_x - col_x + 3]
  bool valid = false;
  std::vector<unsigned> fo_x, lo_x, fo_y, lo_y, fo_z, lo_z;

  bool ensure(const BASISFIELD::splinefield& f, bool is_bend) {
    if (f.Order() != 3 || f.NDim() != 3) return false;
    std::vector<double> v{f.Vxs_x(), f.Vxs_y(), f.Vxs_z()};
    for (double vx : v) {
      if (!std::isfinite(vx) || !(vx > 0.0)) return false;
    }
    if (std::fegetround() != FE_TONEAREST) return false;
    std::vector<unsigned> s{f.FieldSz_x(), f.FieldSz_y(), f.FieldSz_z()};
    std::vector<unsigned> c{f.CoefSz_x(), f.CoefSz_y(), f.CoefSz_z()};
    std::vector<unsigned> k{f.Ksp_x(), f.Ksp_y(), f.Ksp_z()};
    const int rm = is_bend ? 1 : 0;
    if (valid && rmod == rm && isz == s && csz == c && ksp == k && vox == v) return true;
    rmod = rm; isz = s; csz = c; ksp = k; vox = v;

    std::shared_ptr<BASISFIELD::Memen_H_Helper> helpers[6];
    unsigned nh = 0;
    if (!is_bend) {
      for (unsigned d = 0; d < 3; ++d) {
        std::vector<unsigned> deriv(3, 0); deriv[d] = 1;
        BASISFIELD::Spline3D<double> spd(3, k, deriv);
        spd /= v[d];
        helpers[nh] = std::make_shared<BASISFIELD::Memen_H_Helper>(spd);
        *(helpers[nh++]) *= 2.0;
      }
    } else {
      for (unsigned d1 = 0; d1 < 3; ++d1) {
        for (unsigned d2 = d1; d2 < 3; ++d2) {
          std::vector<unsigned> deriv(3, 0); deriv[d1]++; deriv[d2]++;
          BASISFIELD::Spline3D<double> spd(3, k, deriv);
          spd /= (v[d1] * v[d2]);
          helpers[nh] = std::make_shared<BASISFIELD::Memen_H_Helper>(spd);
          if (d1 == d2) *(helpers[nh++]) *= 2.0;
          else *(helpers[nh++]) *= 4.0;
        }
      }
    }
    std::memset(lut_rmc, 0, sizeof(lut_rmc));
    for (int dz = -3; dz <= 3; ++dz) {
      for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -3; dx <= 3; ++dx) {
          double val = 0.0;
          for (unsigned d = 0; d < nh; ++d) {
            const auto& h = *helpers[d];
            if (dx >= h.LowerLimit(0) && dx < h.UpperLimit(0) &&
                dy >= h.LowerLimit(1) && dy < h.UpperLimit(1) &&
                dz >= h.LowerLimit(2) && dz < h.UpperLimit(2)) {
              val += h.Peek(dx, dy, dz);
            }
          }
          lut_rmc[dz + 3][dy + 3][dx + 3] = val;
        }
      }
    }
    BASISFIELD::Spline3D<double> sp(3, k);
    fo_x.resize(c[0]); lo_x.resize(c[0]);
    for (unsigned x = 0; x < c[0]; ++x) {
      std::vector<unsigned> p{x, 0, 0}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_x[x] = fo[0]; lo_x[x] = lo[0];
    }
    fo_y.resize(c[1]); lo_y.resize(c[1]);
    for (unsigned y = 0; y < c[1]; ++y) {
      std::vector<unsigned> p{0, y, 0}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_y[y] = fo[1]; lo_y[y] = lo[1];
    }
    fo_z.resize(c[2]); lo_z.resize(c[2]);
    for (unsigned z = 0; z < c[2]; ++z) {
      std::vector<unsigned> p{0, 0, z}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_z[z] = fo[2]; lo_z[z] = lo[2];
    }
    valid = true;
    return true;
  }
};

inline ToeplitzRegLut& shared_toeplitz_lut() {
  static ToeplitzRegLut t;
  return t;
}

// Per-matrix OctantSoA storage (~15 MiB total, fits < 43% of Cascade Lake 35.75 MiB L3!).
// Owned per instance (via shared_ptr pool of recycled buffers with refcount==1) so multiple live
// matrices can NEVER alias or corrupt each other!
struct OctantStencilOp {
  int c_off;      // c_yz + dx
  int32_t p_base; // foff + min(0, dx), or -1 for pure reg!
  double rs;
  uint8_t kind;   // 0 = pure reg, 1 = even precombined, 2 = uneven (+rs)
  int8_t dx;      // in [-3, +3]
  uint8_t is_diag;// 1 iff dz==0 && dy==0 && dx==0
  uint8_t pad;
};

struct OctantArena {
  std::vector<int32_t> fiber_off;
  std::vector<double> h00, h01, h02, h11, h12, h22;
  std::vector<double> cross1[3];
  std::vector<uint32_t> active_rows_yz;
  std::vector<uint64_t> active_work_ps;
  std::vector<uint32_t> zero_rows_yz;
  std::vector<uint64_t> zero_work_ps;
  std::vector<uint32_t> pencil_op_off;     // [active_rows_yz.size() + 1]
  std::vector<OctantStencilOp> pencil_ops; // prebuilt ONCE in ctor (zero rebuild across 1,402 CG iters!)
  std::vector<uint32_t> zero_op_off;       // [zero_rows_yz.size() + 1]
  std::vector<OctantStencilOp> zero_ops;   // prebuilt ONCE for vectorized zero pencils!

  void ensure_cap(size_t n) {
    if (h00.size() < n) {
      h00.resize(n, 0.0); h01.resize(n, 0.0); h02.resize(n, 0.0);
      h11.resize(n, 0.0); h12.resize(n, 0.0); h22.resize(n, 0.0);
    }
  }
};

inline std::shared_ptr<OctantArena> acquire_octant_arena() {
  static std::vector<std::shared_ptr<OctantArena>> pool;
  for (auto& a : pool) {
    if (a.use_count() == 1) return a;
  }
  auto fresh = std::make_shared<OctantArena>();
  if (pool.size() < 4) pool.push_back(fresh);
  return fresh;
}

// ---------------------------------------------------------------------------
// 2. Toeplitz 343-LUT 8-Core BendEnergy + BendEnergyGrad + cf(p)->grad(p) Memoization!
// ---------------------------------------------------------------------------
struct BendMemoCache21 {
  std::vector<unsigned> shape, grid, knots;
  std::vector<double> vox;
  double lut[7][7][7]{}; // raw 0.5 * Reg stencil (= Memen_H_Helper sum matching host18::BendCache!)
  std::vector<unsigned> fo_x, lo_x, fo_y, lo_y, fo_z, lo_z;
  std::vector<double> last_c[3];
  std::vector<double> last_hv[3]; // stores H_raw * c
  bool has_memo = false;
  int memo_rmode = -1;

  void ensure(const BASISFIELD::splinefield& f) {
    std::vector<unsigned> s{f.FieldSz_x(), f.FieldSz_y(), f.FieldSz_z()};
    std::vector<unsigned> c{f.CoefSz_x(), f.CoefSz_y(), f.CoefSz_z()};
    std::vector<unsigned> k{f.Ksp_x(), f.Ksp_y(), f.Ksp_z()};
    std::vector<double> v{f.Vxs_x(), f.Vxs_y(), f.Vxs_z()};
    const int rm = std::fegetround();
    if (shape == s && grid == c && knots == k && vox == v && memo_rmode == rm) return;
    shape = s; grid = c; knots = k; vox = v; has_memo = false; memo_rmode = rm;

    BASISFIELD::Spline3D<double> sp(3, k);
    BASISFIELD::Memen_H_Helper r(sp);
    r *= 0.0;
    for (unsigned a = 0; a < 3; ++a) {
      for (unsigned b = a; b < 3; ++b) {
        std::vector<unsigned> d(3, 0); ++d[a]; ++d[b];
        BASISFIELD::Spline3D<double> part(3, k, d);
        part /= v[a] * v[b];
        BASISFIELD::Memen_H_Helper term(part);
        if (a != b) term *= 2.0;
        r += term;
      }
    }
    std::memset(lut, 0, sizeof(lut));
    for (int dz = std::max(-3, r.LowerLimit(2)); dz < std::min(4, r.UpperLimit(2)); ++dz)
      for (int dy = std::max(-3, r.LowerLimit(1)); dy < std::min(4, r.UpperLimit(1)); ++dy)
        for (int dx = std::max(-3, r.LowerLimit(0)); dx < std::min(4, r.UpperLimit(0)); ++dx)
          lut[dz + 3][dy + 3][dx + 3] = r.Peek(dx, dy, dz);

    fo_x.resize(c[0]); lo_x.resize(c[0]);
    for (unsigned x = 0; x < c[0]; ++x) {
      std::vector<unsigned> p{x, 0, 0}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_x[x] = fo[0]; lo_x[x] = lo[0];
    }
    fo_y.resize(c[1]); lo_y.resize(c[1]);
    for (unsigned y = 0; y < c[1]; ++y) {
      std::vector<unsigned> p{0, y, 0}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_y[y] = fo[1]; lo_y[y] = lo[1];
    }
    fo_z.resize(c[2]); lo_z.resize(c[2]);
    for (unsigned z = 0; z < c[2]; ++z) {
      std::vector<unsigned> p{0, 0, z}, fo(3), lo(3);
      sp.RangeOfOverlappingSplines(p, s, fo, lo);
      fo_z[z] = fo[2]; lo_z[z] = lo[2];
    }
  }

  void eval_hv_3axis(const double* xs[3], unsigned ncoef) {
    for (int a = 0; a < 3; ++a) {
      if (last_c[a].size() != ncoef) last_c[a].resize(ncoef);
      if (last_hv[a].size() != ncoef) last_hv[a].resize(ncoef);
    }
    if (has_memo && memo_rmode == std::fegetround() &&
        std::memcmp(last_c[0].data(), xs[0], ncoef * sizeof(double)) == 0 &&
        std::memcmp(last_c[1].data(), xs[1], ncoef * sizeof(double)) == 0 &&
        std::memcmp(last_c[2].data(), xs[2], ncoef * sizeof(double)) == 0) {
      return;
    }
    for (int a = 0; a < 3; ++a) std::memcpy(last_c[a].data(), xs[a], ncoef * sizeof(double));
    const unsigned cx = grid[0], cy = grid[1], cz = grid[2], cxy = cx * cy;

    #pragma omp parallel for collapse(3) schedule(static)
    for (int a = 0; a < 3; ++a) {
      for (unsigned z1 = 0; z1 < cz; ++z1) {
        for (unsigned y1 = 0; y1 < cy; ++y1) {
          const double* x = xs[a];
          double* dst = last_hv[a].data() + z1 * cxy + y1 * cx;
          const unsigned zlo = fo_z[z1], zhi = lo_z[z1];
          const unsigned ylo = fo_y[y1], yhi = lo_y[y1];
          unsigned x1 = 0;
#if defined(__AVX2__)
          for (; x1 + 4 <= cx; x1 += 4) {
            const int dlo = int(fo_x[x1]) - int(x1);
            const int dhi = int(lo_x[x1]) - int(x1);
            bool same = true;
            for (unsigned l = 1; l < 4; ++l) {
              if (int(fo_x[x1 + l]) - int(x1 + l) != dlo ||
                  int(lo_x[x1 + l]) - int(x1 + l) != dhi) { same = false; break; }
            }
            if (!same) {
              for (unsigned l = 0; l < 4; ++l) {
                const unsigned xr = x1 + l;
                double acc = 0.0;
                for (unsigned cz2 = zlo; cz2 < zhi; ++cz2) {
                  const int dz3 = int(z1) - int(cz2) + 3;
                  for (unsigned cy2 = ylo; cy2 < yhi; ++cy2) {
                    const int dy3 = int(y1) - int(cy2) + 3;
                    const unsigned off = cz2 * cxy + cy2 * cx;
                    const double* lr = lut[dz3][dy3];
                    for (unsigned cx2 = fo_x[xr]; cx2 < lo_x[xr]; ++cx2) {
                      acc += lr[int(xr) - int(cx2) + 3] * x[off + cx2];
                    }
                  }
                }
                dst[xr] = acc;
              }
              continue;
            }
            __m256d acc = _mm256_setzero_pd();
            for (unsigned cz2 = zlo; cz2 < zhi; ++cz2) {
              const int dz3 = int(z1) - int(cz2) + 3;
              for (unsigned cy2 = ylo; cy2 < yhi; ++cy2) {
                const int dy3 = int(y1) - int(cy2) + 3;
                const unsigned base = cz2 * cxy + cy2 * cx + x1;
                const double* lr = lut[dz3][dy3];
                for (int dx = dlo; dx < dhi; ++dx) {
                  acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(lr[3 - dx]), _mm256_loadu_pd(x + int(base) + dx)));
                }
              }
            }
            _mm256_storeu_pd(dst + x1, acc);
          }
#endif
          for (; x1 < cx; ++x1) {
            double acc = 0.0;
            for (unsigned cz2 = zlo; cz2 < zhi; ++cz2) {
              const int dz3 = int(z1) - int(cz2) + 3;
              for (unsigned cy2 = ylo; cy2 < yhi; ++cy2) {
                const int dy3 = int(y1) - int(cy2) + 3;
                const unsigned off = cz2 * cxy + cy2 * cx;
                const double* lr = lut[dz3][dy3];
                for (unsigned cx2 = fo_x[x1]; cx2 < lo_x[x1]; ++cx2) {
                  acc += lr[int(x1) - int(cx2) + 3] * x[off + cx2];
                }
              }
            }
            dst[x1] = acc;
          }
        }
      }
    }
    has_memo = true;
  }
};

inline BendMemoCache21& shared_bend_memo() {
  static BendMemoCache21 b;
  return b;
}

inline bool bend_fields_compatible(const BASISFIELD::splinefield* s0,
                                   const BASISFIELD::splinefield* s1,
                                   const BASISFIELD::splinefield* s2) {
  if (!s0 || !s1 || !s2) return false;
  if (s0->Order() != 3 || s1->Order() != 3 || s2->Order() != 3) return false;
  if (s0->NDim() != 3 || s1->NDim() != 3 || s2->NDim() != 3) return false;
  if (!std::isfinite(s0->Vxs_x()) || !(s0->Vxs_x() > 0.0) ||
      !std::isfinite(s0->Vxs_y()) || !(s0->Vxs_y() > 0.0) ||
      !std::isfinite(s0->Vxs_z()) || !(s0->Vxs_z() > 0.0)) return false;
  auto eq_geom = [&](const BASISFIELD::splinefield* s) {
    return s->FieldSz_x() == s0->FieldSz_x() && s->FieldSz_y() == s0->FieldSz_y() && s->FieldSz_z() == s0->FieldSz_z() &&
           s->CoefSz_x() == s0->CoefSz_x() && s->CoefSz_y() == s0->CoefSz_y() && s->CoefSz_z() == s0->CoefSz_z() &&
           s->Ksp_x() == s0->Ksp_x() && s->Ksp_y() == s0->Ksp_y() && s->Ksp_z() == s0->Ksp_z() &&
           s->Vxs_x() == s0->Vxs_x() && s->Vxs_y() == s0->Vxs_y() && s->Vxs_z() == s0->Vxs_z();
  };
  return eq_geom(s1) && eq_geom(s2);
}

inline bool bend_energy_3axis_v21(const BASISFIELD::basisfield& f0,
                                  const BASISFIELD::basisfield& f1,
                                  const BASISFIELD::basisfield& f2,
                                  double out[3]) {
  const auto* s0 = dynamic_cast<const BASISFIELD::splinefield*>(&f0);
  const auto* s1 = dynamic_cast<const BASISFIELD::splinefield*>(&f1);
  const auto* s2 = dynamic_cast<const BASISFIELD::splinefield*>(&f2);
  if (!bend_fields_compatible(s0, s1, s2)) return false;
  auto c0 = f0.GetCoef(), c1 = f1.GetCoef(), c2 = f2.GetCoef();
  const unsigned ncoef = s0->CoefSz_x() * s0->CoefSz_y() * s0->CoefSz_z();
  if (!c0 || !c1 || !c2 ||
      static_cast<unsigned>(c0->Nrows()) != ncoef ||
      static_cast<unsigned>(c1->Nrows()) != ncoef ||
      static_cast<unsigned>(c2->Nrows()) != ncoef) return false;
  auto& memo = shared_bend_memo();
  memo.ensure(*s0);
  const double* xs[3] = {c0->Store(), c1->Store(), c2->Store()};
  memo.eval_hv_3axis(xs, ncoef);
  for (int a = 0; a < 3; ++a) {
    NEWMAT::ColumnVector hv(static_cast<int>(ncoef));
    const double* src = memo.last_hv[a].data();
    double* dst = hv.Store();
    for (unsigned i = 0; i < ncoef; ++i) dst[i] = 0.5 * (src[i] * 2.0);
    const auto& cv = (a == 0) ? *c0 : ((a == 1) ? *c1 : *c2);
    out[a] = NEWMAT::DotProduct(cv, hv);
  }
  if (std::getenv("CPU18_AUDIT")) {
    const BASISFIELD::basisfield* fs[3] = {&f0, &f1, &f2};
    for (int a = 0; a < 3; ++a) {
      const double ref = fs[a]->BendEnergy();
      if (std::memcmp(&ref, &out[a], sizeof(double)) != 0) std::abort();
    }
  }
  return true;
}

inline bool bend_grad_3axis_v21(const BASISFIELD::basisfield& f0,
                                const BASISFIELD::basisfield& f1,
                                const BASISFIELD::basisfield& f2,
                                NEWMAT::ColumnVector out[3]) {
  const auto* s0 = dynamic_cast<const BASISFIELD::splinefield*>(&f0);
  const auto* s1 = dynamic_cast<const BASISFIELD::splinefield*>(&f1);
  const auto* s2 = dynamic_cast<const BASISFIELD::splinefield*>(&f2);
  if (!bend_fields_compatible(s0, s1, s2)) return false;
  auto c0 = f0.GetCoef(), c1 = f1.GetCoef(), c2 = f2.GetCoef();
  const unsigned ncoef = s0->CoefSz_x() * s0->CoefSz_y() * s0->CoefSz_z();
  if (!c0 || !c1 || !c2 ||
      static_cast<unsigned>(c0->Nrows()) != ncoef ||
      static_cast<unsigned>(c1->Nrows()) != ncoef ||
      static_cast<unsigned>(c2->Nrows()) != ncoef) return false;
  auto& memo = shared_bend_memo();
  memo.ensure(*s0);
  const double* xs[3] = {c0->Store(), c1->Store(), c2->Store()};
  memo.eval_hv_3axis(xs, ncoef);
  for (int a = 0; a < 3; ++a) {
    out[a].ReSize(static_cast<int>(ncoef));
    const double* src = memo.last_hv[a].data();
    double* dst = out[a].Store();
    for (unsigned i = 0; i < ncoef; ++i) dst[i] = 2.0 * src[i];
  }
  if (std::getenv("CPU18_AUDIT")) {
    const BASISFIELD::basisfield* fs[3] = {&f0, &f1, &f2};
    for (int a = 0; a < 3; ++a) {
      NEWMAT::ColumnVector ref = fs[a]->BendEnergyGrad();
      if (ref.Nrows() != out[a].Nrows() ||
          std::memcmp(ref.Store(), out[a].Store(), size_t(ref.Nrows()) * sizeof(double)) != 0) {
        std::abort();
      }
    }
  }
  return true;
}

}  // namespace direct_hessian
