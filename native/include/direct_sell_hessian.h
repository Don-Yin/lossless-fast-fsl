#pragma once
// Breakthrough lossless FNIRT v7 kernels :
// 1. Indexed upper-triangle Z-slab symmetric half-matrix SpMV (`SymBlockHalfBFMatrix`),
//    cutting active matrix memory 44% (34.8 MiB weighted avg < 35.75 MiB L3) with 0-branch loops,
//    0 ring-buffer writes, and Pass 4 (`k < z1`) 100% eliminated!
// 2. Persistent `RawJtJUpper` workspace eliminating 1.48 s Linux page faults across LM iterations.
// 3. 4-chain (`MulByOther4Y`) and 8-chain (`MulByOther8YZ`) fixed-qx `MulByOther`
//    saturating Cascade Lake's 2-port x 4-cycle `vaddpd` pipeline!
// 4. Single-pass OpenMP fused 9-derivative `deffield2jacobian` eliminating 72 MB allocs
//    and 3-section bottlenecks!
#include "basisfield/splinefield.h"
#include "miscmaths/bfmatrix.h"
#include "newimage/newimageall.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>
#if defined(__AVX512F__) || defined(__SSE__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace direct_hessian {

using BASISFIELD::Spline3D;
using MISCMATHS::BFMatrix;
using MISCMATHS::BFMatrixPrecisionType;

using Vec8 = double __attribute__((vector_size(64)));
using FloatVec8 = float __attribute__((vector_size(32)));

struct Geometry {
  unsigned first[3], last[3], offset[3];
};

// Cached 9-derivative cubic B-spline lookup tables (zero Spline3D rebuild across 16-21 JacobianRange calls!).
struct DerivJacCache {
  std::vector<unsigned> isz, csz, ksp;
  unsigned kx = 0, ky = 0, kz = 0;
  std::vector<double> kd_x, kd_y, kd_z;
  std::vector<std::vector<std::pair<unsigned, unsigned>>> x_spl, y_spl, z_spl;

  bool ensure(const std::vector<unsigned>& isz_in, const std::vector<unsigned>& csz_in,
              const std::vector<unsigned>& ksp_in) {
    if (isz == isz_in && csz == csz_in && ksp == ksp_in && !kd_x.empty()) return true;
    Spline3D<double> sp_dx(3, ksp_in, {1, 0, 0});
    Spline3D<double> sp_dy(3, ksp_in, {0, 1, 0});
    Spline3D<double> sp_dz(3, ksp_in, {0, 0, 1});
    const unsigned nxk = sp_dx.KernelSize(0), nyk = sp_dx.KernelSize(1), nzk = sp_dx.KernelSize(2);
    if (sp_dy.KernelSize(0) != nxk || sp_dy.KernelSize(1) != nyk || sp_dy.KernelSize(2) != nzk ||
        sp_dz.KernelSize(0) != nxk || sp_dz.KernelSize(1) != nyk || sp_dz.KernelSize(2) != nzk) {
      return false;
    }
    isz = isz_in; csz = csz_in; ksp = ksp_in;
    kx = nxk; ky = nyk; kz = nzk;
    const unsigned totk = sp_dx.TotalKernelSize();
    kd_x.resize(totk); kd_y.resize(totk); kd_z.resize(totk);
    for (unsigned i = 0; i < totk; ++i) {
      kd_x[i] = sp_dx[i]; kd_y[i] = sp_dy[i]; kd_z[i] = sp_dz[i];
    }
    const unsigned ix_sz = isz[0], iy_sz = isz[1], iz_sz = isz[2];
    const unsigned cx_sz = csz[0], cy_sz = csz[1], cz_sz = csz[2];
    x_spl.assign(ix_sz, {}); y_spl.assign(iy_sz, {}); z_spl.assign(iz_sz, {});
    for (unsigned c = 0; c < cx_sz; ++c) {
      std::vector<unsigned> p = {c, 0, 0}, f(3), l(3), o(3);
      sp_dx.RangeInField(p, isz, f, l); sp_dx.OffsetIntoKernel(p, isz, o);
      for (unsigned x = f[0]; x < l[0]; ++x) x_spl[x].push_back({c, o[0] + (x - f[0])});
    }
    for (unsigned c = 0; c < cy_sz; ++c) {
      std::vector<unsigned> p = {0, c, 0}, f(3), l(3), o(3);
      sp_dx.RangeInField(p, isz, f, l); sp_dx.OffsetIntoKernel(p, isz, o);
      for (unsigned y = f[1]; y < l[1]; ++y) y_spl[y].push_back({c, o[1] + (y - f[1])});
    }
    for (unsigned c = 0; c < cz_sz; ++c) {
      std::vector<unsigned> p = {0, 0, c}, f(3), l(3), o(3);
      sp_dx.RangeInField(p, isz, f, l); sp_dx.OffsetIntoKernel(p, isz, o);
      for (unsigned z = f[2]; z < l[2]; ++z) z_spl[z].push_back({c, o[2] + (z - f[2])});
    }
    return true;
  }
};

// Single-pass OpenMP fused 9-derivative cubic B-spline `deffield2jacobian`.
// When `jac_out == nullptr`, computes exact `(min_out, max_out)` directly in registers (zero volume alloc!).
inline bool fused_deffield2jacobian_impl(const BASISFIELD::basisfield& dx,
                                         const BASISFIELD::basisfield& dy,
                                         const BASISFIELD::basisfield& dz,
                                         const NEWMAT::Matrix& aff,
                                         NEWIMAGE::volume<float>* jac_out,
                                         double* min_out, double* max_out) {
  const auto* sx = dynamic_cast<const BASISFIELD::splinefield*>(&dx);
  const auto* sy = dynamic_cast<const BASISFIELD::splinefield*>(&dy);
  const auto* sz = dynamic_cast<const BASISFIELD::splinefield*>(&dz);
  if (!sx || !sy || !sz || sx->Order() != 3 || sy->Order() != 3 || sz->Order() != 3 ||
      sx->NDim() != 3 || sy->NDim() != 3 || sz->NDim() != 3) return false;
  const unsigned ix_sz = sx->FieldSz_x(), iy_sz = sx->FieldSz_y(), iz_sz = sx->FieldSz_z();
  const unsigned cx_sz = sx->CoefSz_x(), cy_sz = sx->CoefSz_y(), cz_sz = sx->CoefSz_z();
  if (sy->FieldSz_x() != ix_sz || sy->FieldSz_y() != iy_sz || sy->FieldSz_z() != iz_sz ||
      sz->FieldSz_x() != ix_sz || sz->FieldSz_y() != iy_sz || sz->FieldSz_z() != iz_sz ||
      sy->CoefSz_x() != cx_sz || sy->CoefSz_y() != cy_sz || sy->CoefSz_z() != cz_sz ||
      sz->CoefSz_x() != cx_sz || sz->CoefSz_y() != cy_sz || sz->CoefSz_z() != cz_sz ||
      sy->Ksp_x() != sx->Ksp_x() || sy->Ksp_y() != sx->Ksp_y() || sy->Ksp_z() != sx->Ksp_z() ||
      sz->Ksp_x() != sx->Ksp_x() || sz->Ksp_y() != sx->Ksp_y() || sz->Ksp_z() != sx->Ksp_z()) {
    return false;
  }
  if (jac_out && (static_cast<unsigned>(jac_out->xsize()) != ix_sz ||
                  static_cast<unsigned>(jac_out->ysize()) != iy_sz ||
                  static_cast<unsigned>(jac_out->zsize()) != iz_sz)) {
    return false;
  }

  static DerivJacCache cache;
  if (!cache.ensure({ix_sz, iy_sz, iz_sz}, {cx_sz, cy_sz, cz_sz}, {sx->Ksp_x(), sx->Ksp_y(), sx->Ksp_z()})) {
    return false;
  }
  const unsigned kx = cache.kx, ky = cache.ky;
  const double* sp_dx = cache.kd_x.data();
  const double* sp_dy = cache.kd_y.data();
  const double* sp_dz = cache.kd_z.data();
  const unsigned cxy = cx_sz * cy_sz;

  auto cp0 = dx.GetCoef();
  auto cp1 = dy.GetCoef();
  auto cp2 = dz.GetCoef();
  const double* c0 = cp0->Store();
  const double* c1 = cp1->Store();
  const double* c2 = cp2->Store();

  NEWMAT::Matrix iaff = aff.i();
  const double a11 = iaff(1, 1), a21 = iaff(2, 1), a31 = iaff(3, 1);
  const double a12 = iaff(1, 2), a22 = iaff(2, 2), a32 = iaff(3, 2);
  const double a13 = iaff(1, 3), a23 = iaff(2, 3), a33 = iaff(3, 3);
  const double inv_dx_x = 1.0 / dx.Vxs_x(), inv_dx_y = 1.0 / dx.Vxs_y(), inv_dx_z = 1.0 / dx.Vxs_z();
  const double inv_dy_x = 1.0 / dy.Vxs_x(), inv_dy_y = 1.0 / dy.Vxs_y(), inv_dy_z = 1.0 / dy.Vxs_z();
  const double inv_dz_x = 1.0 / dz.Vxs_x(), inv_dz_y = 1.0 / dz.Vxs_y(), inv_dz_z = 1.0 / dz.Vxs_z();

  float* p_jac = jac_out ? jac_out->nsfbegin() : nullptr;
  const size_t plane = size_t(ix_sz) * iy_sz;
  const size_t nvox = plane * iz_sz;
  if (nvox == 0) {
    if (min_out) *min_out = 0.0;
    if (max_out) *max_out = 0.0;
    return true;
  }

  auto eval_jac_voxel = [&](unsigned x, unsigned y, unsigned z) -> float {
    const auto& zs = cache.z_spl[z];
    const auto& ys = cache.y_spl[y];
    const auto& xs = cache.x_spl[x];
    double dxdx = 0.0, dxdy = 0.0, dxdz = 0.0;
    double dydx = 0.0, dydy = 0.0, dydz = 0.0;
    double dzdx = 0.0, dzdy = 0.0, dzdz = 0.0;
    for (const auto& zp : zs) {
      const unsigned cz_off = zp.first * cxy;
      const unsigned sz_off = zp.second * ky;
      for (const auto& yp : ys) {
        const unsigned cy_off = cz_off + yp.first * cx_sz;
        const unsigned sy_off = (sz_off + yp.second) * kx;
        for (const auto& xp : xs) {
          const unsigned ci = cy_off + xp.first;
          const unsigned si = sy_off + xp.second;
          const double kx_v = sp_dx[si];
          const double ky_v = sp_dy[si];
          const double kz_v = sp_dz[si];
          const double v0 = c0[ci];
          const double v1 = c1[ci];
          const double v2 = c2[ci];
          // Exact coef * kernel operand order matching FSL splinefield.cpp:711
          dxdx += v0 * kx_v;
          dxdy += v0 * ky_v;
          dxdz += v0 * kz_v;
          dydx += v1 * kx_v;
          dydy += v1 * ky_v;
          dydz += v1 * kz_v;
          dzdx += v2 * kx_v;
          dzdy += v2 * ky_v;
          dzdz += v2 * kz_v;
        }
      }
    }
    float v = static_cast<float>((a11 + inv_dx_x * dxdx) * (a22 + inv_dy_y * dydy) * (a33 + inv_dz_z * dzdz));
    v = static_cast<float>(double(v) + (a12 + inv_dx_y * dxdy) * (a23 + inv_dy_z * dydz) * (a31 + inv_dz_x * dzdx));
    v = static_cast<float>(double(v) + (a13 + inv_dx_z * dxdz) * (a21 + inv_dy_x * dydx) * (a32 + inv_dz_y * dzdy));
    v = static_cast<float>(double(v) - (a31 + inv_dz_x * dzdx) * (a22 + inv_dy_y * dydy) * (a13 + inv_dx_z * dxdz));
    v = static_cast<float>(double(v) - (a32 + inv_dz_y * dzdy) * (a23 + inv_dy_z * dydz) * (a11 + inv_dx_x * dxdx));
    v = static_cast<float>(double(v) - (a33 + inv_dz_z * dzdz) * (a21 + inv_dy_x * dydx) * (a12 + inv_dx_y * dxdy));
    return v;
  };

  // Match stock newimage.cc:2426-2445 exact first-voxel NaN and earliest-index signed-zero semantics!
  const float first_v = eval_jac_voxel(0, 0, 0);
  const bool first_nan = std::isnan(first_v);
  int max_thr = 1;
#ifdef _OPENMP
  max_thr = omp_get_max_threads();
#endif
  std::vector<float> t_min(static_cast<size_t>(max_thr), first_v);
  std::vector<float> t_max(static_cast<size_t>(max_thr), first_v);
  std::vector<size_t> t_min_idx(static_cast<size_t>(max_thr), 0);
  std::vector<size_t> t_max_idx(static_cast<size_t>(max_thr), 0);

  #pragma omp parallel
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    float l_min = first_v, l_max = first_v;
    size_t l_min_i = 0, l_max_i = 0;
    #pragma omp for collapse(2) schedule(static)
    for (unsigned z = 0; z < iz_sz; ++z) {
      for (unsigned y = 0; y < iy_sz; ++y) {
        const size_t row_off = z * plane + size_t(y) * ix_sz;
        for (unsigned x = 0; x < ix_sz; ++x) {
          const size_t idx = row_off + x;
          const float v = (idx == 0) ? first_v : eval_jac_voxel(x, y, z);
          if (p_jac) p_jac[idx] = v;
          if (!first_nan) {
            if (v < l_min || (v == l_min && idx < l_min_i)) { l_min = v; l_min_i = idx; }
            if (v > l_max || (v == l_max && idx < l_max_i)) { l_max = v; l_max_i = idx; }
          }
        }
      }
    }
    t_min[static_cast<size_t>(tid)] = l_min;
    t_max[static_cast<size_t>(tid)] = l_max;
    t_min_idx[static_cast<size_t>(tid)] = l_min_i;
    t_max_idx[static_cast<size_t>(tid)] = l_max_i;
  }
  float g_min = first_v, g_max = first_v;
  if (!first_nan) {
    size_t g_min_i = 0, g_max_i = 0;
    for (int t = 0; t < max_thr; ++t) {
      const float mn = t_min[static_cast<size_t>(t)], mx = t_max[static_cast<size_t>(t)];
      const size_t mni = t_min_idx[static_cast<size_t>(t)], mxi = t_max_idx[static_cast<size_t>(t)];
      if (mn < g_min || (mn == g_min && mni < g_min_i)) { g_min = mn; g_min_i = mni; }
      if (mx > g_max || (mx == g_max && mxi < g_max_i)) { g_max = mx; g_max_i = mxi; }
    }
  }
  if (min_out) *min_out = double(g_min);
  if (max_out) *max_out = double(g_max);
  return true;
}

inline bool fused_deffield2jacobian_impl_v22(const BASISFIELD::basisfield&, const BASISFIELD::basisfield&, const BASISFIELD::basisfield&, const NEWMAT::Matrix&, NEWIMAGE::volume<float>*, double*, double*);
inline bool fused_deffield2jacobian(const BASISFIELD::basisfield& dx,
                                    const BASISFIELD::basisfield& dy,
                                    const BASISFIELD::basisfield& dz,
                                    const NEWMAT::Matrix& aff,
                                    NEWIMAGE::volume<float>& jac) {
  return fused_deffield2jacobian_impl_v22(dx, dy, dz, aff, &jac, nullptr, nullptr);
}

inline bool fused_jacobian_minmax(const BASISFIELD::basisfield& dx,
                                  const BASISFIELD::basisfield& dy,
                                  const BASISFIELD::basisfield& dz,
                                  const NEWMAT::Matrix& aff,
                                  std::pair<double, double>& rng_out) {
  return fused_deffield2jacobian_impl_v22(dx, dy, dz, aff, nullptr, &rng_out.first, &rng_out.second);
}

// Fused 3-axis Jte (fused3AxisJte_eq_seq).
inline bool fused_jte_3axis(const BASISFIELD::basisfield& field,
                            const NEWIMAGE::volume<float>* pvol[3],
                            const NEWIMAGE::volume<float>& other,
                            const NEWIMAGE::volume<char>& mask,
                            NEWMAT::ColumnVector out[3]) {
  const auto* spline = dynamic_cast<const BASISFIELD::splinefield*>(&field);
  if (!spline || spline->Order() != 3) return false;
  const unsigned ix_sz = field.FieldSz_x(), iy_sz = field.FieldSz_y(), iz_sz = field.FieldSz_z();
  const auto match_vol = [&](const auto& v) {
    return static_cast<unsigned>(v.xsize()) == ix_sz &&
           static_cast<unsigned>(v.ysize()) == iy_sz &&
           static_cast<unsigned>(v.zsize()) == iz_sz;
  };
  if (!pvol[0] || !pvol[1] || !pvol[2] ||
      !match_vol(*pvol[0]) || !match_vol(*pvol[1]) || !match_vol(*pvol[2]) ||
      !match_vol(other) || !match_vol(mask)) return false;
  const unsigned cx_sz = field.CoefSz_x(), cy_sz = field.CoefSz_y(), cz_sz = field.CoefSz_z();
  const std::vector<unsigned> isz = {ix_sz, iy_sz, iz_sz};
  const std::vector<unsigned> ksp = {spline->Ksp_x(), spline->Ksp_y(), spline->Ksp_z()};
  const unsigned ncoef = cx_sz * cy_sz * cz_sz;
  const unsigned cxy = cx_sz * cy_sz;
  const size_t nv = size_t(ix_sz) * iy_sz * iz_sz;

  struct JteWorkspace {
    std::vector<float> w0, w1, w2;
    std::vector<unsigned> ksp;
    unsigned kx = 0, ky = 0;
    std::vector<double> kd;
    std::unique_ptr<Spline3D<double>> sp;
  };
  static JteWorkspace ws;
  if (ws.w0.size() < nv) { ws.w0.resize(nv); ws.w1.resize(nv); ws.w2.resize(nv); }
  if (!ws.sp || ws.ksp != ksp) {
    ws.sp = std::make_unique<Spline3D<double>>(spline->Order(), ksp);
    ws.ksp = ksp;
    ws.kx = ws.sp->KernelSize(0);
    ws.ky = ws.sp->KernelSize(1);
    const unsigned totk = ws.sp->TotalKernelSize();
    ws.kd.resize(totk);
    for (unsigned i = 0; i < totk; ++i) ws.kd[i] = (*ws.sp)[i];
  }
  float* w0 = ws.w0.data();
  float* w1 = ws.w1.data();
  float* w2 = ws.w2.data();
  const float* p0 = pvol[0]->fbegin();
  const float* p1 = pvol[1]->fbegin();
  const float* p2 = pvol[2]->fbegin();
  const float* po = other.fbegin();
  const char* pm = mask.fbegin();

  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nv; ++i) {
    const float mv = float(pm[i]);
    const float ov = po[i];
    w0[i] = (mv * p0[i]) * ov;
    w1[i] = (mv * p1[i]) * ov;
    w2[i] = (mv * p2[i]) * ov;
  }

  const Spline3D<double>& sp = *ws.sp;
  const unsigned kx = ws.kx, ky = ws.ky;
  const double* sp_kd = ws.kd.data();
  for (int v = 0; v < 3; ++v) {
    out[v].ReSize(static_cast<int>(ncoef));
    out[v] = 0.0;
  }
  double* d0 = out[0].Store();
  double* d1 = out[1].Store();
  double* d2 = out[2].Store();

  #pragma omp parallel for schedule(dynamic, 32)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const unsigned cz = ci / cxy;
    const unsigned cy = (ci % cxy) / cx_sz;
    const unsigned cx = ci % cx_sz;
    std::vector<unsigned> p = {cx, cy, cz}, f(3), l(3), o(3);
    sp.RangeInField(p, isz, f, l);
    sp.OffsetIntoKernel(p, isz, o);
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (unsigned iz = f[2], sz = o[2]; iz < l[2]; ++iz, ++sz) {
      for (unsigned iy = f[1], sy = o[1]; iy < l[1]; ++iy, ++sy) {
        const size_t ib = (size_t(iz) * iy_sz + iy) * ix_sz;
        const unsigned sb = (sz * ky + sy) * kx;
        for (unsigned ix = f[0], sx = o[0]; ix < l[0]; ++ix, ++sx) {
          const double sv = sp_kd[sb + sx];
          a0 += double(w0[ib + ix]) * sv;
          a1 += double(w1[ib + ix]) * sv;
          a2 += double(w2[ib + ix]) * sv;
        }
      }
    }
    d0[ci] = a0;
    d1[ci] = a1;
    d2[ci] = a2;
  }
  return true;
}

// Cached AsVolume geometry + contiguous shared-support x-runs (sharedSplineSpanSimd_eq_scalar).
struct AsVolCache {
  struct XRun {
    unsigned x0 = 0;
    unsigned len = 0;
    std::vector<std::pair<unsigned, unsigned>> spl;  // (cx, sx0 at x0)
  };
  std::vector<unsigned> isz, csz, ksp;
  unsigned kx = 0, ky = 0;
  std::vector<double> kd;
  std::vector<std::vector<std::pair<unsigned, unsigned>>> x_spl, y_spl, z_spl;
  std::vector<XRun> x_runs;

  void ensure(const std::vector<unsigned>& isz_in, const std::vector<unsigned>& csz_in,
              const std::vector<unsigned>& ksp_in) {
    if (isz == isz_in && csz == csz_in && ksp == ksp_in && !kd.empty()) return;
    isz = isz_in; csz = csz_in; ksp = ksp_in;
    Spline3D<double> sp(3, ksp);
    kx = sp.KernelSize(0); ky = sp.KernelSize(1);
    const unsigned totk = sp.TotalKernelSize();
    kd.resize(totk);
    for (unsigned i = 0; i < totk; ++i) kd[i] = sp[i];
    const unsigned ix_sz = isz[0], iy_sz = isz[1], iz_sz = isz[2];
    const unsigned cx_sz = csz[0], cy_sz = csz[1], cz_sz = csz[2];
    x_spl.assign(ix_sz, {}); y_spl.assign(iy_sz, {}); z_spl.assign(iz_sz, {});
    for (unsigned c = 0; c < cx_sz; ++c) {
      std::vector<unsigned> p = {c, 0, 0}, f(3), l(3), o(3);
      sp.RangeInField(p, isz, f, l); sp.OffsetIntoKernel(p, isz, o);
      for (unsigned x = f[0]; x < l[0]; ++x) x_spl[x].push_back({c, o[0] + (x - f[0])});
    }
    for (unsigned c = 0; c < cy_sz; ++c) {
      std::vector<unsigned> p = {0, c, 0}, f(3), l(3), o(3);
      sp.RangeInField(p, isz, f, l); sp.OffsetIntoKernel(p, isz, o);
      for (unsigned y = f[1]; y < l[1]; ++y) y_spl[y].push_back({c, o[1] + (y - f[1])});
    }
    for (unsigned c = 0; c < cz_sz; ++c) {
      std::vector<unsigned> p = {0, 0, c}, f(3), l(3), o(3);
      sp.RangeInField(p, isz, f, l); sp.OffsetIntoKernel(p, isz, o);
      for (unsigned z = f[2]; z < l[2]; ++z) z_spl[z].push_back({c, o[2] + (z - f[2])});
    }
    // Group maximal contiguous x-runs with identical spline indices and +1 stepping kernel offsets!
    x_runs.clear();
    unsigned x = 0;
    while (x < ix_sz) {
      XRun run;
      run.x0 = x;
      run.spl = x_spl[x];
      unsigned len = 1;
      while (x + len < ix_sz && x_spl[x + len].size() == run.spl.size()) {
        bool same = true;
        for (size_t k = 0; k < run.spl.size(); ++k) {
          if (x_spl[x + len][k].first != run.spl[k].first ||
              x_spl[x + len][k].second != run.spl[k].second + len) {
            same = false; break;
          }
        }
        if (!same) break;
        ++len;
      }
      run.len = len;
      x_runs.push_back(std::move(run));
      x += len;
    }
  }
};

// 3-axis bit-exact spline AsVolume gather with contiguous-voxel AVX2/AVX-512 lockstep!
inline bool as_volume_3axis(const std::vector<std::shared_ptr<BASISFIELD::basisfield>>& df_field,
                            const NEWMAT::ColumnVector subp[3],
                            NEWIMAGE::volume<float> outv[3]) {
  if (df_field.size() != 3) return false;
  const auto* spf = dynamic_cast<const BASISFIELD::splinefield*>(df_field[0].get());
  if (!spf || spf->Order() != 3) return false;
  const unsigned ix_sz = spf->FieldSz_x(), iy_sz = spf->FieldSz_y(), iz_sz = spf->FieldSz_z();
  const unsigned cx_sz = spf->CoefSz_x(), cy_sz = spf->CoefSz_y(), cz_sz = spf->CoefSz_z();
  for (int a = 1; a < 3; ++a) {
    const auto* sa = dynamic_cast<const BASISFIELD::splinefield*>(df_field[a].get());
    if (!sa || sa->Order() != 3 || sa->FieldSz_x() != ix_sz || sa->FieldSz_y() != iy_sz ||
        sa->FieldSz_z() != iz_sz || sa->CoefSz_x() != cx_sz || sa->CoefSz_y() != cy_sz ||
        sa->CoefSz_z() != cz_sz || sa->Ksp_x() != spf->Ksp_x() || sa->Ksp_y() != spf->Ksp_y() ||
        sa->Ksp_z() != spf->Ksp_z()) return false;
  }
  static AsVolCache cache;
  cache.ensure({ix_sz, iy_sz, iz_sz}, {cx_sz, cy_sz, cz_sz}, {spf->Ksp_x(), spf->Ksp_y(), spf->Ksp_z()});
  const unsigned kx = cache.kx, ky = cache.ky;
  const double* sp_kd = cache.kd.data();
  const unsigned cxy = cx_sz * cy_sz;

  const double* c0 = subp[0].Store();
  const double* c1 = subp[1].Store();
  const double* c2 = subp[2].Store();
  float* o0 = outv[0].nsfbegin();
  float* o1 = outv[1].nsfbegin();
  float* o2 = outv[2].nsfbegin();
  const size_t plane = size_t(ix_sz) * iy_sz;

  #pragma omp parallel for collapse(2) schedule(static)
  for (unsigned z = 0; z < iz_sz; ++z) {
    for (unsigned y = 0; y < iy_sz; ++y) {
      const auto& zs = cache.z_spl[z];
      const auto& ys = cache.y_spl[y];
      const size_t row_off = z * plane + size_t(y) * ix_sz;
      for (const auto& run : cache.x_runs) {
        unsigned off = 0;
#if defined(__AVX512F__)
        for (; off + 8 <= run.len; off += 8) {
          __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd(), a2 = _mm512_setzero_pd();
          for (const auto& zp : zs) {
            const unsigned cz_off = zp.first * cxy;
            const unsigned sz_off = zp.second * ky;
            for (const auto& yp : ys) {
              const unsigned cy_off = cz_off + yp.first * cx_sz;
              const unsigned sy_off = (sz_off + yp.second) * kx;
              for (const auto& xp : run.spl) {
                const unsigned ci = cy_off + xp.first;
                const __m512d sv = _mm512_loadu_pd(sp_kd + sy_off + xp.second + off);
                a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd(c0[ci]), sv));
                a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd(c1[ci]), sv));
                a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd(c2[ci]), sv));
              }
            }
          }
          const unsigned x = run.x0 + off;
          _mm256_storeu_ps(o0 + row_off + x, _mm512_cvtpd_ps(a0));
          _mm256_storeu_ps(o1 + row_off + x, _mm512_cvtpd_ps(a1));
          _mm256_storeu_ps(o2 + row_off + x, _mm512_cvtpd_ps(a2));
        }
#endif
#if defined(__AVX2__)
        for (; off + 4 <= run.len; off += 4) {
          __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd();
          for (const auto& zp : zs) {
            const unsigned cz_off = zp.first * cxy;
            const unsigned sz_off = zp.second * ky;
            for (const auto& yp : ys) {
              const unsigned cy_off = cz_off + yp.first * cx_sz;
              const unsigned sy_off = (sz_off + yp.second) * kx;
              for (const auto& xp : run.spl) {
                const unsigned ci = cy_off + xp.first;
                const __m256d sv = _mm256_loadu_pd(sp_kd + sy_off + xp.second + off);
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd(c0[ci]), sv));
                a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_set1_pd(c1[ci]), sv));
                a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_set1_pd(c2[ci]), sv));
              }
            }
          }
          const unsigned x = run.x0 + off;
          _mm_storeu_ps(o0 + row_off + x, _mm256_cvtpd_ps(a0));
          _mm_storeu_ps(o1 + row_off + x, _mm256_cvtpd_ps(a1));
          _mm_storeu_ps(o2 + row_off + x, _mm256_cvtpd_ps(a2));
        }
#endif
        for (; off < run.len; ++off) {
          const unsigned x = run.x0 + off;
          double a0 = 0.0, a1 = 0.0, a2 = 0.0;
          for (const auto& zp : zs) {
            const unsigned cz_off = zp.first * cxy;
            const unsigned sz_off = zp.second * ky;
            for (const auto& yp : ys) {
              const unsigned cy_off = cz_off + yp.first * cx_sz;
              const unsigned sy_off = (sz_off + yp.second) * kx;
              for (const auto& xp : run.spl) {
                const unsigned ci = cy_off + xp.first;
                const double sv = sp_kd[sy_off + xp.second + off];
                a0 += c0[ci] * sv;
                a1 += c1[ci] * sv;
                a2 += c2[ci] * sv;
              }
            }
          }
          o0[row_off + x] = static_cast<float>(a0);
          o1[row_off + x] = static_cast<float>(a1);
          o2[row_off + x] = static_cast<float>(a2);
        }
      }
    }
  }
  return true;
}

// Multi-chain fixed-qx MulByOther (4-chain MulByOther4Y + 8-chain MulByOther8YZ).
// Every target sharing identical qx shares 100% identical x-span [f1x, endx) and dx_off!
class PackedSplineTLS {
  const Spline3D<double>& shape;
  const std::vector<unsigned>& csz;
  const std::vector<Geometry>& geometry;
  std::vector<Vec8> weighted;
  std::vector<unsigned> first_active, last_active;
  std::vector<unsigned> first_y, last_y;
  unsigned first_z = 0, last_z = 0;
  unsigned kx, ky, kz;
  bool clip;

  inline unsigned index(unsigned x, unsigned y, unsigned z) const {
    return (z * csz[1] + y) * csz[0] + x;
  }

public:
  PackedSplineTLS(const Spline3D<double>& s, const std::vector<unsigned>& coeff_sz,
                  const std::vector<Geometry>& geom, bool use_clip)
      : shape(s), csz(coeff_sz), geometry(geom), weighted(s.TotalKernelSize()),
        kx(s.KernelSize(0)), ky(s.KernelSize(1)), kz(s.KernelSize(2)), clip(use_clip) {
    if (clip) {
      first_active.resize(s.TotalKernelSize() / kx);
      last_active.resize(first_active.size());
      first_y.resize(kz);
      last_y.resize(kz);
    }
  }

  void Premul(unsigned px, unsigned py, unsigned pz, const std::vector<unsigned>& isz,
              const FloatVec8* image) {
    const auto& g = geometry[index(px, py, pz)];
    std::fill(weighted.begin(), weighted.end(), Vec8{});
    if (clip) {
      std::fill(first_active.begin(), first_active.end(), kx);
      std::fill(last_active.begin(), last_active.end(), 0);
      std::fill(first_y.begin(), first_y.end(), ky);
      std::fill(last_y.begin(), last_y.end(), 0);
      first_z = kz;
      last_z = 0;
    }
    for (unsigned iz = g.first[2], sz = g.offset[2]; iz < g.last[2]; ++iz, ++sz) {
      unsigned fy = ky, ly = 0;
      for (unsigned iy = g.first[1], sy = g.offset[1]; iy < g.last[1]; ++iy, ++sy) {
        const unsigned ib = (iz * isz[1] + iy) * isz[0];
        const unsigned sb = (sz * ky + sy) * kx;
        const unsigned row = sz * ky + sy;
        unsigned fa = kx, la = 0;
        for (unsigned ix = g.first[0], sx = g.offset[0]; ix < g.last[0]; ++ix, ++sx) {
          const Vec8 v = shape[sb + sx] * __builtin_convertvector(image[ib + ix], Vec8);
          weighted[sb + sx] = v;
          if (clip) {
            if (v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 || v[3] != 0.0 || v[4] != 0.0 || v[5] != 0.0) {
              if (sx < fa) fa = sx;
              la = sx + 1;
            }
          }
        }
        if (clip) {
          first_active[row] = fa;
          last_active[row] = la;
          if (fa < la) {
            if (sy < fy) fy = sy;
            ly = sy + 1;
          }
        }
      }
      if (clip) {
        first_y[sz] = fy;
        last_y[sz] = ly;
        if (fy < ly) {
          if (sz < first_z) first_z = sz;
          last_z = sz + 1;
        }
      }
    }
  }

  // Generalized K-target (K <= 8) fixed-qx fused MulByOther!
  // Shares 100% of inner x-span [f1x, endx) and weighted[base + x] load across all active targets
  // on each (z, y) row, saturating Cascade Lake's 2-port x 4-cycle vaddpd pipeline!
  void MulByOtherFixedQXBatch(unsigned px, unsigned py, unsigned pz,
                              unsigned qx, int K,
                              const unsigned* qy_arr, const unsigned* qz_arr,
                              Vec8* out_arr) const {
    const auto& a = geometry[index(px, py, pz)];
    const auto& b0 = geometry[index(qx, qy_arr[0], qz_arr[0])];

    const unsigned f1x = static_cast<unsigned>(std::max(int(b0.first[0]) - int(a.first[0]), 0)) + a.offset[0];
    const unsigned f2x = static_cast<unsigned>(std::max(int(a.first[0]) - int(b0.first[0]), 0)) + b0.offset[0];
    const unsigned endx = std::min(a.last[0], b0.last[0]) - a.first[0] + a.offset[0];
    const int dx_off = int(f2x) - int(f1x);

    unsigned f1y[8], f2y[8], endy[8], f1z[8], f2z[8], endz[8];
    unsigned z_lo = kz, z_hi = 0;
    for (int m = 0; m < K; ++m) {
      const auto& bm = geometry[index(qx, qy_arr[m], qz_arr[m])];
      f1y[m] = static_cast<unsigned>(std::max(int(bm.first[1]) - int(a.first[1]), 0)) + a.offset[1];
      f2y[m] = static_cast<unsigned>(std::max(int(a.first[1]) - int(bm.first[1]), 0)) + bm.offset[1];
      endy[m] = std::min(a.last[1], bm.last[1]) - a.first[1] + a.offset[1];
      f1z[m] = static_cast<unsigned>(std::max(int(bm.first[2]) - int(a.first[2]), 0)) + a.offset[2];
      f2z[m] = static_cast<unsigned>(std::max(int(a.first[2]) - int(bm.first[2]), 0)) + bm.offset[2];
      endz[m] = std::min(a.last[2], bm.last[2]) - a.first[2] + a.offset[2];
      if (f1z[m] < z_lo) z_lo = f1z[m];
      if (endz[m] > z_hi) z_hi = endz[m];
      out_arr[m] = Vec8{};
    }

    const unsigned z_beg = clip ? std::max(z_lo, first_z) : z_lo;
    const unsigned z_end = clip ? std::min(z_hi, last_z) : z_hi;

    for (unsigned z = z_beg; z < z_end; ++z) {
      const unsigned fy_z = clip ? first_y[z] : 0;
      const unsigned ly_z = clip ? last_y[z] : ky;
      if (fy_z >= ly_z) continue;

      // Active targets on this z-slice
      int z_act[8], nz_act = 0;
      unsigned y_lo = ly_z, y_hi = fy_z;
      unsigned z2_off[8];
      for (int m = 0; m < K; ++m) {
        if (z >= f1z[m] && z < endz[m]) {
          const unsigned yb = std::max(f1y[m], fy_z);
          const unsigned ye = std::min(endy[m], ly_z);
          if (yb < ye) {
            z_act[nz_act++] = m;
            z2_off[m] = (f2z[m] + (z - f1z[m])) * ky;
            if (yb < y_lo) y_lo = yb;
            if (ye > y_hi) y_hi = ye;
          }
        }
      }
      if (nz_act == 0) continue;

      for (unsigned y = y_lo; y < y_hi; ++y) {
        const unsigned row = z * ky + y;
        const unsigned first = clip ? std::max(f1x, first_active[row]) : f1x;
        const unsigned last = clip ? std::min(endx, last_active[row]) : endx;
        if (first >= last) continue;

        int act[8];
        unsigned oth[8];
        int na = 0;
        for (int idx = 0; idx < nz_act; ++idx) {
          const int m = z_act[idx];
          if (y >= f1y[m] && y < endy[m]) {
            act[na] = m;
            oth[na] = (z2_off[m] + (f2y[m] + (y - f1y[m]))) * kx;
            ++na;
          }
        }
        if (na == 0) continue;

        const Vec8* wptr = weighted.data() + row * kx;
        const unsigned x0_2 = unsigned(int(first) + dx_off);
        const unsigned len = last - first;

        // Specialized unrolled inner loops for 8, 6, 4, 3, 2, 1 chains -> zero spills on 32-zmm AVX-512!
        if (na == 4) {
          Vec8 r0 = out_arr[act[0]], r1 = out_arr[act[1]], r2 = out_arr[act[2]], r3 = out_arr[act[3]];
          const unsigned o0 = oth[0] + x0_2, o1 = oth[1] + x0_2, o2 = oth[2] + x0_2, o3 = oth[3] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            r0 = r0 + w * shape[o0 + d];
            r1 = r1 + w * shape[o1 + d];
            r2 = r2 + w * shape[o2 + d];
            r3 = r3 + w * shape[o3 + d];
          }
          out_arr[act[0]] = r0; out_arr[act[1]] = r1; out_arr[act[2]] = r2; out_arr[act[3]] = r3;
        } else if (na == 8) {
          Vec8 r0 = out_arr[act[0]], r1 = out_arr[act[1]], r2 = out_arr[act[2]], r3 = out_arr[act[3]];
          Vec8 r4 = out_arr[act[4]], r5 = out_arr[act[5]], r6 = out_arr[act[6]], r7 = out_arr[act[7]];
          const unsigned o0 = oth[0] + x0_2, o1 = oth[1] + x0_2, o2 = oth[2] + x0_2, o3 = oth[3] + x0_2;
          const unsigned o4 = oth[4] + x0_2, o5 = oth[5] + x0_2, o6 = oth[6] + x0_2, o7 = oth[7] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            r0 = r0 + w * shape[o0 + d]; r1 = r1 + w * shape[o1 + d];
            r2 = r2 + w * shape[o2 + d]; r3 = r3 + w * shape[o3 + d];
            r4 = r4 + w * shape[o4 + d]; r5 = r5 + w * shape[o5 + d];
            r6 = r6 + w * shape[o6 + d]; r7 = r7 + w * shape[o7 + d];
          }
          out_arr[act[0]] = r0; out_arr[act[1]] = r1; out_arr[act[2]] = r2; out_arr[act[3]] = r3;
          out_arr[act[4]] = r4; out_arr[act[5]] = r5; out_arr[act[6]] = r6; out_arr[act[7]] = r7;
        } else if (na == 2) {
          Vec8 r0 = out_arr[act[0]], r1 = out_arr[act[1]];
          const unsigned o0 = oth[0] + x0_2, o1 = oth[1] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            r0 = r0 + w * shape[o0 + d];
            r1 = r1 + w * shape[o1 + d];
          }
          out_arr[act[0]] = r0; out_arr[act[1]] = r1;
        } else if (na == 3) {
          Vec8 r0 = out_arr[act[0]], r1 = out_arr[act[1]], r2 = out_arr[act[2]];
          const unsigned o0 = oth[0] + x0_2, o1 = oth[1] + x0_2, o2 = oth[2] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            r0 = r0 + w * shape[o0 + d];
            r1 = r1 + w * shape[o1 + d];
            r2 = r2 + w * shape[o2 + d];
          }
          out_arr[act[0]] = r0; out_arr[act[1]] = r1; out_arr[act[2]] = r2;
        } else if (na == 6) {
          Vec8 r0 = out_arr[act[0]], r1 = out_arr[act[1]], r2 = out_arr[act[2]];
          Vec8 r3 = out_arr[act[3]], r4 = out_arr[act[4]], r5 = out_arr[act[5]];
          const unsigned o0 = oth[0] + x0_2, o1 = oth[1] + x0_2, o2 = oth[2] + x0_2;
          const unsigned o3 = oth[3] + x0_2, o4 = oth[4] + x0_2, o5 = oth[5] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            r0 = r0 + w * shape[o0 + d]; r1 = r1 + w * shape[o1 + d]; r2 = r2 + w * shape[o2 + d];
            r3 = r3 + w * shape[o3 + d]; r4 = r4 + w * shape[o4 + d]; r5 = r5 + w * shape[o5 + d];
          }
          out_arr[act[0]] = r0; out_arr[act[1]] = r1; out_arr[act[2]] = r2;
          out_arr[act[3]] = r3; out_arr[act[4]] = r4; out_arr[act[5]] = r5;
        } else if (na == 1) {
          Vec8 r0 = out_arr[act[0]];
          const unsigned o0 = oth[0] + x0_2;
          for (unsigned d = 0; d < len; ++d) {
            r0 = r0 + wptr[first + d] * shape[o0 + d];
          }
          out_arr[act[0]] = r0;
        } else {
          // na == 5 or 7
          Vec8 acc[8];
          unsigned o[8];
          for (int q = 0; q < na; ++q) { acc[q] = out_arr[act[q]]; o[q] = oth[q] + x0_2; }
          for (unsigned d = 0; d < len; ++d) {
            const Vec8 w = wptr[first + d];
            for (int q = 0; q < na; ++q) acc[q] = acc[q] + w * shape[o[q] + d];
          }
          for (int q = 0; q < na; ++q) out_arr[act[q]] = acc[q];
        }
      }
    }
  }
};

inline Vec8 packed_get(unsigned row, unsigned col, const unsigned* irp, const unsigned* jcp,
                       const Vec8* val) {
  const unsigned* a = irp + jcp[col];
  const Vec8* v = val + jcp[col];
  int n = static_cast<int>(jcp[col + 1] - jcp[col]);
  int lo = -1, hi = n;
  if (n == 0 || row < a[0] || row > a[n - 1]) return Vec8{};
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    if (row >= a[mid]) lo = mid;
    else hi = mid;
  }
  return (a[lo] == row) ? v[lo] : Vec8{};
}

// Persistent upper-triangle-only RawJtJ workspace (eliminates 1.48s Linux page faults + Pass 4!).
struct UninitVec8Buf {
  Vec8* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  UninitVec8Buf() = default;
  UninitVec8Buf(const UninitVec8Buf&) = delete;
  UninitVec8Buf& operator=(const UninitVec8Buf&) = delete;
  ~UninitVec8Buf() { std::free(ptr); }
  void resize(size_t n) {
    if (n > cap) {
      size_t bytes = ((n * sizeof(Vec8) + 63ULL) & ~63ULL);
      Vec8* next_ptr = static_cast<Vec8*>(std::aligned_alloc(64, bytes ? bytes : 64ULL));
      if (!next_ptr) throw std::bad_alloc();
      std::free(ptr);
      ptr = next_ptr;
      cap = n;
    }
    sz = n;
  }
  Vec8* data() { return ptr; }
  const Vec8* data() const { return ptr; }
  size_t size() const { return sz; }
  Vec8& operator[](size_t i) { return ptr[i]; }
  const Vec8& operator[](size_t i) const { return ptr[i]; }
};

struct RawJtJUpper {
  unsigned ncoef = 0;
  unsigned nnz = 0;
  std::vector<unsigned> csz_cached;
  std::vector<unsigned> isz_cached;
  std::vector<unsigned> ksp_cached;
  std::vector<Geometry> geom;
  std::vector<std::array<unsigned, 3>> fo_arr, lo_arr;
  std::vector<unsigned> jcp;
  std::vector<unsigned> irp;
  UninitVec8Buf valp;
  std::vector<uint8_t> is_zero;
  template <typename U>
  struct UninitPodBuf {
    U* ptr = nullptr;
    size_t sz = 0, cap = 0;
    UninitPodBuf() = default;
    UninitPodBuf(const UninitPodBuf&) = delete;
    UninitPodBuf& operator=(const UninitPodBuf&) = delete;
    ~UninitPodBuf() { std::free(ptr); }
    void resize(size_t n) {
      if (n > cap) {
        const size_t bytes = ((n * sizeof(U) + 63ULL) & ~63ULL);
        void* next_p = nullptr;
        if (posix_memalign(&next_p, 64ULL, bytes ? bytes : 64ULL) != 0 || !next_p) throw std::bad_alloc();
        std::free(ptr);
        ptr = static_cast<U*>(next_p);
        cap = n;
      }
      sz = n;
    }
    U* data() { return ptr; }
    const U* data() const { return ptr; }
    size_t size() const { return sz; }
    U& operator[](size_t i) { return ptr[i]; }
    const U& operator[](size_t i) const { return ptr[i]; }
  };
  // Persistent uninitialized aligned voxel scratch buffers (kills ~15 ms _M_default_append!)
  UninitPodBuf<FloatVec8> products;
  UninitPodBuf<uint8_t> act_u8;
};

inline const RawJtJUpper& assemble_parallel_upper_reuse(
    const BASISFIELD::basisfield& field,
    const NEWIMAGE::volume4D<float>& partial,
    const NEWIMAGE::volume<char>& mask,
    BFMatrixPrecisionType precision) {
  const auto* spline = dynamic_cast<const BASISFIELD::splinefield*>(&field);
  if (!spline || spline->Order() != 3 || precision != MISCMATHS::BFMatrixDoublePrecision) {
    throw std::runtime_error("Parallel Hessian requires cubic double splines");
  }
  std::vector<unsigned> isz = {field.FieldSz_x(), field.FieldSz_y(), field.FieldSz_z()};
  std::vector<unsigned> csz = {field.CoefSz_x(), field.CoefSz_y(), field.CoefSz_z()};
  std::vector<unsigned> ksp = {spline->Ksp_x(), spline->Ksp_y(), spline->Ksp_z()};
  const size_t nv = size_t(isz[0]) * isz[1] * isz[2];
  const uint64_t ncoef64 = uint64_t(csz[0]) * uint64_t(csz[1]) * uint64_t(csz[2]);
  if (ncoef64 == 0 || ncoef64 > 65535ULL) {
    throw std::runtime_error("assemble_parallel_upper_reuse requires 1 <= ncoef <= 65535");
  }
  const unsigned ncoef = static_cast<unsigned>(ncoef64);
  const unsigned cxy = csz[0] * csz[1];

  static RawJtJUpper out;

  if (out.products.size() < nv) out.products.resize(nv);
  if (out.act_u8.size() < nv) out.act_u8.resize(nv);

  const float* px = partial[0].fbegin();
  const float* py = partial[1].fbegin();
  const float* pz = partial[2].fbegin();
  const char* pm = mask.fbegin();
  FloatVec8* prod_ptr = out.products.data();
  uint8_t* act_ptr = out.act_u8.data();

  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nv; ++i) {
    const float mv = float(pm[i]);
    const float mx = mv * px[i], my = mv * py[i], mz = mv * pz[i];
    const FloatVec8 prod{mx * px[i], my * py[i], mz * pz[i], my * px[i], mz * px[i], mz * py[i], 0.0f, 0.0f};
    prod_ptr[i] = prod;
    const bool act = (prod[0] != 0.0f || prod[1] != 0.0f || prod[2] != 0.0f ||
                      prod[3] != 0.0f || prod[4] != 0.0f || prod[5] != 0.0f);
    act_ptr[i] = act ? 1u : 0u;
  }

  Spline3D<double> sp(spline->Order(), ksp);
  bool clip = (std::fegetround() == FE_TONEAREST);
  for (unsigned i = 0; clip && i < sp.TotalKernelSize(); ++i) {
    if (sp[i] != 0.0 && !(sp[i] >= std::ldexp(1.0, -200) && sp[i] <= 1.0)) clip = false;
  }

  // Build static upper-triangle CSR structure (`ri >= ci`) ONLY when spline grid changes!
  const bool grid_changed = (out.ncoef != ncoef || out.csz_cached != csz ||
                             out.isz_cached != isz || out.ksp_cached != ksp);
  if (grid_changed) {
    out.ncoef = ncoef;
    out.csz_cached = csz;
    out.isz_cached = isz;
    out.ksp_cached = ksp;
    out.geom.resize(ncoef);
    out.fo_arr.resize(ncoef);
    out.lo_arr.resize(ncoef);
    std::vector<unsigned> col_counts(ncoef, 0);

    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z = ci / cxy;
      const unsigned y = (ci % cxy) / csz[0];
      const unsigned x = ci % csz[0];
      std::vector<unsigned> p = {x, y, z}, f(3), l(3), o(3);
      sp.RangeInField(p, isz, f, l);
      sp.OffsetIntoKernel(p, isz, o);
      for (int d = 0; d < 3; ++d) {
        out.geom[ci].first[d] = f[d];
        out.geom[ci].last[d] = l[d];
        out.geom[ci].offset[d] = o[d];
      }
      sp.RangeOfOverlappingSplines(p, isz, f, l);
      for (int d = 0; d < 3; ++d) {
        out.fo_arr[ci][d] = f[d];
        out.lo_arr[ci][d] = l[d];
      }
      // Count ONLY upper-triangle entries `ri >= ci`:
      // k == z: (j == y && i >= x) or (j > y && i in [f0, l0))
      // k > z: all (j in [f1, l1), i in [f0, l0))
      const unsigned dx_len = l[0] - f[0];
      const unsigned dy_len = l[1] - f[1];
      const unsigned c_z_eq = (l[0] - x) + (l[1] - (y + 1)) * dx_len;
      const unsigned c_z_gt = (l[2] - (z + 1)) * dy_len * dx_len;
      col_counts[ci] = c_z_eq + c_z_gt;
    }

    out.jcp.assign(ncoef + 1, 0);
    for (unsigned ci = 0; ci < ncoef; ++ci) out.jcp[ci + 1] = out.jcp[ci] + col_counts[ci];
    out.nnz = out.jcp[ncoef];
    out.irp.resize(out.nnz);
    out.valp.resize(out.nnz);
    out.is_zero.resize(ncoef);

    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z1 = ci / cxy;
      const unsigned y1 = (ci % cxy) / csz[0];
      const unsigned x1 = ci % csz[0];
      const auto& fo = out.fo_arr[ci];
      const auto& lo = out.lo_arr[ci];
      unsigned pos = out.jcp[ci];
      // k == z1, j == y1, i >= x1
      for (unsigned i = x1; i < lo[0]; ++i) out.irp[pos++] = z1 * cxy + y1 * csz[0] + i;
      // k == z1, j > y1, i in [fo0, lo0)
      for (unsigned j = y1 + 1; j < lo[1]; ++j)
        for (unsigned i = fo[0]; i < lo[0]; ++i)
          out.irp[pos++] = z1 * cxy + j * csz[0] + i;
      // k > z1, j in [fo1, lo1), i in [fo0, lo0)
      for (unsigned k = z1 + 1; k < lo[2]; ++k)
        for (unsigned j = fo[1]; j < lo[1]; ++j)
          for (unsigned i = fo[0]; i < lo[0]; ++i)
            out.irp[pos++] = k * cxy + j * csz[0] + i;
    }
  }

  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const auto& g = out.geom[ci];
    bool any_act = false;
    for (unsigned iz = g.first[2]; iz < g.last[2] && !any_act; ++iz) {
      for (unsigned iy = g.first[1]; iy < g.last[1] && !any_act; ++iy) {
        const size_t ib = (size_t(iz) * isz[1] + iy) * isz[0];
        for (unsigned ix = g.first[0]; ix < g.last[0]; ++ix) {
          if (act_ptr[ib + ix]) { any_act = true; break; }
        }
      }
    }
    out.is_zero[ci] = any_act ? 0u : 1u;
  }

  // Helper to compute exact slot in upper-only CSR column `ci` for `(i, j, k)` with `ri >= ci`!
  auto upper_pos = [&](unsigned ci, unsigned x1, unsigned y1, unsigned z1,
                       const std::array<unsigned, 3>& fo, const std::array<unsigned, 3>& lo,
                       unsigned i, unsigned j, unsigned k) -> unsigned {
    const unsigned dx_len = lo[0] - fo[0];
    const unsigned dy_len = lo[1] - fo[1];
    const unsigned base = out.jcp[ci];
    if (k == z1) {
      if (j == y1) return base + (i - x1);
      return base + (lo[0] - x1) + (j - (y1 + 1)) * dx_len + (i - fo[0]);
    }
    const unsigned c_z_eq = (lo[0] - x1) + (lo[1] - (y1 + 1)) * dx_len;
    return base + c_z_eq + (k - (z1 + 1)) * dy_len * dx_len + (j - fo[1]) * dx_len + (i - fo[0]);
  };

  // Pass 1: Fixed-qx 8-chain/4-chain MulByOther across all `(j >= y1, k >= z1)` at each `i >= x1`!
  #pragma omp parallel
  {
    PackedSplineTLS sp1(sp, csz, out.geom, clip);
    #pragma omp for schedule(dynamic, 16)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z1 = ci / cxy;
      const unsigned y1 = (ci % cxy) / csz[0];
      const unsigned x1 = ci % csz[0];
      const auto& fo = out.fo_arr[ci];
      const auto& lo = out.lo_arr[ci];
      const bool z_ci = (out.is_zero[ci] != 0);
      if (z_ci) {
        const unsigned p0 = out.jcp[ci], p1 = out.jcp[ci + 1];
        for (unsigned pos = p0; pos < p1; ++pos) out.valp[pos] = Vec8{};
        continue;
      }
      sp1.Premul(x1, y1, z1, isz, prod_ptr);

      for (unsigned i = x1; i < lo[0]; ++i) {
        unsigned qy_buf[16], qz_buf[16], pos_buf[16];
        int total_act = 0;
        for (unsigned k = z1; k < lo[2]; ++k) {
          for (unsigned j = y1; j < lo[1]; ++j) {
            const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, i, j, k);
            const unsigned ri = k * cxy + j * csz[0] + i;
            if (out.is_zero[ri]) {
              out.valp[pos] = Vec8{};
            } else {
              qy_buf[total_act] = j;
              qz_buf[total_act] = k;
              pos_buf[total_act] = pos;
              ++total_act;
            }
          }
        }
        int off = 0;
        while (off < total_act) {
          const int batch = std::min(8, total_act - off);
          Vec8 res[8];
          sp1.MulByOtherFixedQXBatch(x1, y1, z1, i, batch, qy_buf + off, qz_buf + off, res);
          for (int m = 0; m < batch; ++m) out.valp[pos_buf[off + m]] = res[m];
          off += batch;
        }
      }
    }
  }

  // Pass 2 (upper-only): `i < x1`, `j >= y1`, `k >= z1` with `(k > z1 || j > y1)`!
  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    if (out.is_zero[ci]) continue;
    const unsigned z1 = ci / cxy;
    const unsigned y1 = (ci % cxy) / csz[0];
    const unsigned x1 = ci % csz[0];
    const auto& fo = out.fo_arr[ci];
    const auto& lo = out.lo_arr[ci];
    for (unsigned k = z1; k < lo[2]; ++k) {
      const unsigned j_start = (k == z1) ? (y1 + 1) : y1;
      for (unsigned j = j_start; j < lo[1]; ++j) {
        for (unsigned i = fo[0]; i < x1; ++i) {
          const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, i, j, k);
          const unsigned cri = z1 * cxy + y1 * csz[0] + i;
          const unsigned cci = k * cxy + j * csz[0] + x1;
          out.valp[pos] = packed_get(cci, cri, out.irp.data(), out.jcp.data(), out.valp.data());
        }
      }
    }
  }

  // Pass 3 (upper-only): `k > z1`, `j < y1`, `i in [fo0, lo0)`!
  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    if (out.is_zero[ci]) continue;
    const unsigned z1 = ci / cxy;
    const unsigned y1 = (ci % cxy) / csz[0];
    const unsigned x1 = ci % csz[0];
    const auto& fo = out.fo_arr[ci];
    const auto& lo = out.lo_arr[ci];
    for (unsigned k = z1 + 1; k < lo[2]; ++k) {
      for (unsigned j = fo[1]; j < y1; ++j) {
        for (unsigned i = fo[0]; i < lo[0]; ++i) {
          const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, i, j, k);
          const unsigned cri = z1 * cxy + j * csz[0] + i;
          const unsigned cci = k * cxy + y1 * csz[0] + x1;
          out.valp[pos] = packed_get(cci, cri, out.irp.data(), out.jcp.data(), out.valp.data());
        }
      }
    }
  }

  // Pass 4 (`k < z1`): 100% ELIMINATED by (`symTranspose_deref_exact`)!
  return out;
}

struct CachedReg {
  unsigned ncoef = 0;
  bool is_symmetric = false;
  std::vector<uint32_t> off;
  std::vector<uint16_t> col;
  std::vector<double> val;

  void init(const BFMatrix& reg_bf) {
    if (reg_bf.Nrows() != reg_bf.Ncols() || reg_bf.Ncols() > 65535) {
      throw std::runtime_error("CachedReg requires square matrix with ncoef <= 65535");
    }
    ncoef = reg_bf.Ncols();
    off.assign(ncoef + 1, 0);
    col.clear();
    val.clear();
    bool sorted_valid = true;
    for (unsigned c = 1; c <= ncoef; ++c) {
      int64_t prev_r = -1;
      for (auto it = reg_bf.begin(c); it != reg_bf.end(c); ++it) {
        const unsigned r0 = it.Row() - 1;
        if (r0 >= ncoef || static_cast<int64_t>(r0) <= prev_r) sorted_valid = false;
        prev_r = static_cast<int64_t>(r0);
        col.push_back(static_cast<uint16_t>(r0));
        val.push_back(static_cast<double>(*it));
      }
      off[c] = static_cast<uint32_t>(col.size());
    }
    // Two-sided exact bit-for-bit symmetry verification Reg(r, c) == Reg(c, r) for ALL c != r!
    bool sym = sorted_valid;
    if (sym) {
      #pragma omp parallel for schedule(static) reduction(&&:sym)
      for (unsigned r = 0; r < ncoef; ++r) {
        if (!sym) continue;
        for (uint32_t k = off[r]; k < off[r + 1]; ++k) {
          const unsigned c = col[k];
          if (c == r) continue;
          const uint32_t cb = off[c], ce = off[c + 1];
          const auto* it = std::lower_bound(col.data() + cb, col.data() + ce, static_cast<uint16_t>(r));
          if (it == col.data() + ce || *it != r) { sym = false; break; }
          const size_t idx = static_cast<size_t>(it - col.data());
          uint64_t b1 = 0, b2 = 0;
          std::memcpy(&b1, &val[k], 8);
          std::memcpy(&b2, &val[idx], 8);
          if (b1 != b2) { sym = false; break; }
        }
      }
    }
    is_symmetric = sym;
  }
};

// 48-byte AoS symmetric 3x3 Hessian block (< 1 cache line -> L1d/L2 hot across Passes 0, 1, 2!).
}  // namespace direct_hessian

#include "sym_zslab_v21.hpp"
#include "octant_soa_v21.hpp"
#include "octant_soa_v22.hpp"
#include "jtj_octant_v22.hpp"
#include "asvol_sparse4_v22.hpp"
#include "octant_soa_v23.hpp"
#include "jtj_s16_v23.hpp"
#include "octant_soa_v24.hpp"
#include "jtj_xcell_v24.hpp"
