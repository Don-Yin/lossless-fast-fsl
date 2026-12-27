#pragma once
// Wave 4B Sub-8s 0-bit FNIRT kernels (-fno-fast-math -ffp-contract=off):
// 1. fused_deffield2jacobian_impl_v21: AVX2 4-wide shared-support x-run (hits 80% on ksp=5!).
// 2. fused_jte_3axis_v21: Spline-zero-skip + per-row [first_nz, last_nz) clip + 4-spline direct AVX2 (0 gathers!).
// 3. assemble_parallel_upper_v21: L1d (z,y)-row streaming fusion with 16-ZMM inner loop + O(1) Pass 2/3.
// 4. SymBlockL3Sell4BFMatrix: 4-row lockstep AVX2 SELL-4 SpMV + persistent 2-slot arena + parallel transpose!
// 5. SymBlockZSlabSymBFMatrix: retained for exact ablation (FNIRT_ZSLAB=1).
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
// 1. AVX2 4-wide shared-support x-run fused_deffield2jacobian_impl_v21 (hits 80% on ksp=5!)
// ---------------------------------------------------------------------------
struct DerivJacXRunsCache {
  struct XRun {
    unsigned x0 = 0;
    unsigned len = 0;
    std::vector<std::pair<unsigned, unsigned>> spl;
  };
  std::vector<unsigned> isz, csz, ksp;
  std::vector<XRun> x_runs;

  void ensure(const DerivJacCache& base) {
    if (isz == base.isz && csz == base.csz && ksp == base.ksp && !x_runs.empty()) return;
    isz = base.isz;
    csz = base.csz;
    ksp = base.ksp;
    const unsigned ix_sz = isz[0];
    x_runs.clear();
    unsigned x = 0;
    while (x < ix_sz) {
      XRun run;
      run.x0 = x;
      run.spl = base.x_spl[x];
      unsigned len = 1;
      while (x + len < ix_sz && base.x_spl[x + len].size() == run.spl.size()) {
        bool same = true;
        for (size_t k = 0; k < run.spl.size(); ++k) {
          if (base.x_spl[x + len][k].first != run.spl[k].first ||
              base.x_spl[x + len][k].second != run.spl[k].second + len) {
            same = false;
            break;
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

inline bool fused_deffield2jacobian_impl_v21(const BASISFIELD::basisfield& dx,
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
  static DerivJacXRunsCache xrc;
  xrc.ensure(cache);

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
          const double kx_v = sp_dx[si], ky_v = sp_dy[si], kz_v = sp_dz[si];
          const double v0 = c0[ci], v1 = c1[ci], v2 = c2[ci];
          dxdx += v0 * kx_v; dxdy += v0 * ky_v; dxdz += v0 * kz_v;
          dydx += v1 * kx_v; dydy += v1 * ky_v; dydz += v1 * kz_v;
          dzdx += v2 * kx_v; dzdy += v2 * ky_v; dzdz += v2 * kz_v;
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

#if defined(__AVX2__)
    const __m256d va11 = _mm256_set1_pd(a11), va21 = _mm256_set1_pd(a21), va31 = _mm256_set1_pd(a31);
    const __m256d va12 = _mm256_set1_pd(a12), va22 = _mm256_set1_pd(a22), va32 = _mm256_set1_pd(a32);
    const __m256d va13 = _mm256_set1_pd(a13), va23 = _mm256_set1_pd(a23), va33 = _mm256_set1_pd(a33);
    const __m256d vix_x = _mm256_set1_pd(inv_dx_x), vix_y = _mm256_set1_pd(inv_dx_y), vix_z = _mm256_set1_pd(inv_dx_z);
    const __m256d viy_x = _mm256_set1_pd(inv_dy_x), viy_y = _mm256_set1_pd(inv_dy_y), viy_z = _mm256_set1_pd(inv_dy_z);
    const __m256d viz_x = _mm256_set1_pd(inv_dz_x), viz_y = _mm256_set1_pd(inv_dz_y), viz_z = _mm256_set1_pd(inv_dz_z);
#endif

    #pragma omp for collapse(2) schedule(static)
    for (unsigned z = 0; z < iz_sz; ++z) {
      for (unsigned y = 0; y < iy_sz; ++y) {
        const auto& zs = cache.z_spl[z];
        const auto& ys = cache.y_spl[y];
        const size_t row_off = z * plane + size_t(y) * ix_sz;
        for (const auto& run : xrc.x_runs) {
          unsigned off = 0;
#if defined(__AVX2__)
          // 4-wide AVX2 hits 80% of all voxels at ksp=5 (5 = 4 + 1) with zero AVX-512 downclock!
          for (; off + 4 <= run.len; off += 4) {
            __m256d dxdx = _mm256_setzero_pd(), dxdy = _mm256_setzero_pd(), dxdz = _mm256_setzero_pd();
            __m256d dydx = _mm256_setzero_pd(), dydy = _mm256_setzero_pd(), dydz = _mm256_setzero_pd();
            __m256d dzdx = _mm256_setzero_pd(), dzdy = _mm256_setzero_pd(), dzdz = _mm256_setzero_pd();
            for (const auto& zp : zs) {
              const unsigned cz_off = zp.first * cxy;
              const unsigned sz_off = zp.second * ky;
              for (const auto& yp : ys) {
                const unsigned cy_off = cz_off + yp.first * cx_sz;
                const unsigned sy_off = (sz_off + yp.second) * kx;
                for (const auto& xp : run.spl) {
                  const unsigned ci = cy_off + xp.first;
                  const unsigned si = sy_off + xp.second + off;
                  const __m256d vkx = _mm256_loadu_pd(sp_dx + si);
                  const __m256d vky = _mm256_loadu_pd(sp_dy + si);
                  const __m256d vkz = _mm256_loadu_pd(sp_dz + si);
                  const __m256d v0 = _mm256_set1_pd(c0[ci]);
                  const __m256d v1 = _mm256_set1_pd(c1[ci]);
                  const __m256d v2 = _mm256_set1_pd(c2[ci]);
                  dxdx = _mm256_add_pd(dxdx, _mm256_mul_pd(v0, vkx));
                  dxdy = _mm256_add_pd(dxdy, _mm256_mul_pd(v0, vky));
                  dxdz = _mm256_add_pd(dxdz, _mm256_mul_pd(v0, vkz));
                  dydx = _mm256_add_pd(dydx, _mm256_mul_pd(v1, vkx));
                  dydy = _mm256_add_pd(dydy, _mm256_mul_pd(v1, vky));
                  dydz = _mm256_add_pd(dydz, _mm256_mul_pd(v1, vkz));
                  dzdx = _mm256_add_pd(dzdx, _mm256_mul_pd(v2, vkx));
                  dzdy = _mm256_add_pd(dzdy, _mm256_mul_pd(v2, vky));
                  dzdz = _mm256_add_pd(dzdz, _mm256_mul_pd(v2, vkz));
                }
              }
            }
            const __m256d j11 = _mm256_add_pd(va11, _mm256_mul_pd(vix_x, dxdx));
            const __m256d j12 = _mm256_add_pd(va12, _mm256_mul_pd(vix_y, dxdy));
            const __m256d j13 = _mm256_add_pd(va13, _mm256_mul_pd(vix_z, dxdz));
            const __m256d j21 = _mm256_add_pd(va21, _mm256_mul_pd(viy_x, dydx));
            const __m256d j22 = _mm256_add_pd(va22, _mm256_mul_pd(viy_y, dydy));
            const __m256d j23 = _mm256_add_pd(va23, _mm256_mul_pd(viy_z, dydz));
            const __m256d j31 = _mm256_add_pd(va31, _mm256_mul_pd(viz_x, dzdx));
            const __m256d j32 = _mm256_add_pd(va32, _mm256_mul_pd(viz_y, dzdy));
            const __m256d j33 = _mm256_add_pd(va33, _mm256_mul_pd(viz_z, dzdz));

            __m128 vf = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(j11, j22), j33));
            vf = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(vf), _mm256_mul_pd(_mm256_mul_pd(j12, j23), j31)));
            vf = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(vf), _mm256_mul_pd(_mm256_mul_pd(j13, j21), j32)));
            vf = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_cvtps_pd(vf), _mm256_mul_pd(_mm256_mul_pd(j31, j22), j13)));
            vf = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_cvtps_pd(vf), _mm256_mul_pd(_mm256_mul_pd(j32, j23), j11)));
            vf = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_cvtps_pd(vf), _mm256_mul_pd(_mm256_mul_pd(j33, j21), j12)));

            const unsigned x = run.x0 + off;
            if (p_jac) _mm_storeu_ps(p_jac + row_off + x, vf);
            if (!first_nan) {
              alignas(16) float va[4];
              _mm_store_ps(va, vf);
              for (int l = 0; l < 4; ++l) {
                const float v = va[l];
                const size_t idx = row_off + x + static_cast<unsigned>(l);
                if (v < l_min || (v == l_min && idx < l_min_i)) { l_min = v; l_min_i = idx; }
                if (v > l_max || (v == l_max && idx < l_max_i)) { l_max = v; l_max_i = idx; }
              }
            }
          }
#endif
          for (; off < run.len; ++off) {
            const unsigned x = run.x0 + off;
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

// ---------------------------------------------------------------------------
// 2. Spline-zero-skip + per-row [first_nz, last_nz) clip + 4-spline direct AVX2 J^T e!
//    Eliminates slow vgatherdps AND skips ~50% zero-mask splines + boundary air!
// ---------------------------------------------------------------------------
struct JteWorkspaceV21 {
  std::vector<float> w0, w1, w2;
  std::vector<uint16_t> row_lo, row_hi;
  std::vector<unsigned> isz, csz, ksp;
  unsigned kx = 0, ky = 0, kz = 0;
  std::vector<double> kd;
  std::vector<Geometry> geom;
  std::unique_ptr<Spline3D<double>> sp;

  void ensure(const std::vector<unsigned>& isz_in, const std::vector<unsigned>& csz_in,
              const std::vector<unsigned>& ksp_in, unsigned order) {
    const size_t nv = size_t(isz_in[0]) * isz_in[1] * isz_in[2];
    const size_t nrows = size_t(isz_in[1]) * isz_in[2];
    if (w0.size() < nv) { w0.resize(nv); w1.resize(nv); w2.resize(nv); }
    if (row_lo.size() < nrows) { row_lo.resize(nrows); row_hi.resize(nrows); }
    if (sp && isz == isz_in && csz == csz_in && ksp == ksp_in) return;
    isz = isz_in; csz = csz_in; ksp = ksp_in;
    sp = std::make_unique<Spline3D<double>>(order, ksp);
    kx = sp->KernelSize(0); ky = sp->KernelSize(1); kz = sp->KernelSize(2);
    const unsigned totk = sp->TotalKernelSize();
    kd.resize(totk);
    for (unsigned i = 0; i < totk; ++i) kd[i] = (*sp)[i];
    const unsigned ncoef = csz[0] * csz[1] * csz[2];
    const unsigned cxy = csz[0] * csz[1];
    geom.resize(ncoef);
    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned cz = ci / cxy;
      const unsigned cy = (ci % cxy) / csz[0];
      const unsigned cx = ci % csz[0];
      std::vector<unsigned> p = {cx, cy, cz}, f(3), l(3), o(3);
      sp->RangeInField(p, isz, f, l);
      sp->OffsetIntoKernel(p, isz, o);
      for (int d = 0; d < 3; ++d) {
        geom[ci].first[d] = f[d];
        geom[ci].last[d] = l[d];
        geom[ci].offset[d] = o[d];
      }
    }
  }
};

inline bool fused_jte_3axis_v21(const BASISFIELD::basisfield& field,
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
  const unsigned ncoef = cx_sz * cy_sz * cz_sz;

  static JteWorkspaceV21 ws;
  ws.ensure({ix_sz, iy_sz, iz_sz}, {cx_sz, cy_sz, cz_sz},
            {spline->Ksp_x(), spline->Ksp_y(), spline->Ksp_z()}, spline->Order());

  float* w0 = ws.w0.data();
  float* w1 = ws.w1.data();
  float* w2 = ws.w2.data();
  uint16_t* row_lo = ws.row_lo.data();
  uint16_t* row_hi = ws.row_hi.data();
  const float* p0 = pvol[0]->fbegin();
  const float* p1 = pvol[1]->fbegin();
  const float* p2 = pvol[2]->fbegin();
  const float* po = other.fbegin();
  const char* pm = mask.fbegin();
  const bool exact_zero_skip = (std::fegetround() == FE_TONEAREST);

  #pragma omp parallel for collapse(2) schedule(static)
  for (unsigned iz = 0; iz < iz_sz; ++iz) {
    for (unsigned iy = 0; iy < iy_sz; ++iy) {
      const size_t ib = (size_t(iz) * iy_sz + iy) * ix_sz;
      unsigned lo = ix_sz, hi = 0;
      for (unsigned ix = 0; ix < ix_sz; ++ix) {
        const size_t i = ib + ix;
        const float mv = float(pm[i]);
        const float ov = po[i];
        const float v0 = (mv * p0[i]) * ov;
        const float v1 = (mv * p1[i]) * ov;
        const float v2 = (mv * p2[i]) * ov;
        w0[i] = v0; w1[i] = v1; w2[i] = v2;
        if (v0 != 0.0f || v1 != 0.0f || v2 != 0.0f) {
          if (ix < lo) lo = ix;
          hi = ix + 1;
        }
      }
      row_lo[size_t(iz) * iy_sz + iy] = static_cast<uint16_t>(lo);
      row_hi[size_t(iz) * iy_sz + iy] = static_cast<uint16_t>(hi);
    }
  }

  const unsigned kx = ws.kx, ky = ws.ky;
  const double* sp_kd = ws.kd.data();
  const Geometry* geom = ws.geom.data();
  for (int v = 0; v < 3; ++v) {
    out[v].ReSize(static_cast<int>(ncoef));
    out[v] = 0.0;
  }
  double* d0 = out[0].Store();
  double* d1 = out[1].Store();
  double* d2 = out[2].Store();

  #pragma omp parallel for schedule(dynamic, 32)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const auto& g = geom[ci];
    const unsigned fx0 = g.first[0], lx0 = g.last[0], ox0 = g.offset[0];
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (unsigned iz = g.first[2], sz = g.offset[2]; iz < g.last[2]; ++iz, ++sz) {
      for (unsigned iy = g.first[1], sy = g.offset[1]; iy < g.last[1]; ++iy, ++sy) {
        const size_t ridx = size_t(iz) * iy_sz + iy;
        const unsigned rlo = exact_zero_skip ? std::max<unsigned>(fx0, row_lo[ridx]) : fx0;
        const unsigned rhi = exact_zero_skip ? std::min<unsigned>(lx0, row_hi[ridx]) : lx0;
        if (rlo >= rhi) continue;
        const size_t ib = ridx * ix_sz;
        const unsigned sb = (sz * ky + sy) * kx;
        const float* rw0 = w0 + ib;
        const float* rw1 = w1 + ib;
        const float* rw2 = w2 + ib;
        const double* sk = sp_kd + sb + ox0 + (rlo - fx0);
        const unsigned len = rhi - rlo;
        for (unsigned d = 0; d < len; ++d) {
          const double sv = sk[d];
          a0 += double(rw0[rlo + d]) * sv;
          a1 += double(rw1[rlo + d]) * sv;
          a2 += double(rw2[rlo + d]) * sv;
        }
      }
    }
    d0[ci] = a0; d1[ci] = a1; d2[ci] = a2;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. L1d (z,y)-row streaming fusion for J^T J upper-octant assembly
//    16-ZMM inner loop + O(1) direct upper_pos in Pass 2/3 (zero binary search!)
// ---------------------------------------------------------------------------
inline const RawJtJUpper& assemble_parallel_upper_v21(
    const BASISFIELD::basisfield& field,
    const NEWIMAGE::volume4D<float>& partial,
    const NEWIMAGE::volume<char>& mask,
    BFMatrixPrecisionType precision,
    bool skip_pass23 = false) {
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
    throw std::runtime_error("assemble_parallel_upper_v21 requires 1 <= ncoef <= 65535");
  }
  const unsigned ncoef = static_cast<unsigned>(ncoef64);
  const unsigned cxy = csz[0] * csz[1];

  static RawJtJUpper out;
  static std::vector<double> sp_flat;
  static std::vector<unsigned> sp_ksp_cached;
  static unsigned sp_kx = 0, sp_ky = 0, sp_kz = 0;
  static std::vector<uint16_t> r_lo, r_hi;

  if (out.products.size() < nv) out.products.resize(nv);
  if (out.act_u8.size() < nv) out.act_u8.resize(nv);
  const size_t nrows = size_t(isz[1]) * isz[2];
  if (r_lo.size() < nrows) { r_lo.resize(nrows); r_hi.resize(nrows); }

  const float* px = partial[0].fbegin();
  const float* py = partial[1].fbegin();
  const float* pz = partial[2].fbegin();
  const char* pm = mask.fbegin();
  FloatVec8* prod_ptr = out.products.data();
  uint8_t* act_ptr = out.act_u8.data();
  const unsigned ix_sz = isz[0], iy_sz = isz[1], iz_sz = isz[2];

  #pragma omp parallel for collapse(2) schedule(static)
  for (unsigned iz = 0; iz < iz_sz; ++iz) {
    for (unsigned iy = 0; iy < iy_sz; ++iy) {
      const size_t ridx = size_t(iz) * iy_sz + iy;
      const size_t ib = ridx * ix_sz;
      unsigned lo = ix_sz, hi = 0;
      for (unsigned ix = 0; ix < ix_sz; ++ix) {
        const size_t i = ib + ix;
        const float mv = float(pm[i]);
        const float mx = mv * px[i], my = mv * py[i], mz = mv * pz[i];
        const FloatVec8 prod{mx * px[i], my * py[i], mz * pz[i], my * px[i], mz * px[i], mz * py[i], 0.0f, 0.0f};
        prod_ptr[i] = prod;
        const bool act = (prod[0] != 0.0f || prod[1] != 0.0f || prod[2] != 0.0f ||
                          prod[3] != 0.0f || prod[4] != 0.0f || prod[5] != 0.0f);
        act_ptr[i] = act ? 1u : 0u;
        if (act) { if (ix < lo) lo = ix; hi = ix + 1; }
      }
      r_lo[ridx] = static_cast<uint16_t>(lo);
      r_hi[ridx] = static_cast<uint16_t>(hi);
    }
  }

  Spline3D<double> sp(spline->Order(), ksp);
  if (sp_ksp_cached != ksp || sp_flat.empty()) {
    sp_ksp_cached = ksp;
    sp_kx = sp.KernelSize(0); sp_ky = sp.KernelSize(1); sp_kz = sp.KernelSize(2);
    const unsigned totk = sp.TotalKernelSize();
    sp_flat.resize(totk);
    for (unsigned i = 0; i < totk; ++i) sp_flat[i] = sp[i];
  }
  const double* shape_p = sp_flat.data();
  const unsigned kx = sp_kx, ky = sp_ky;

  bool clip = (std::fegetround() == FE_TONEAREST);
  for (unsigned i = 0; clip && i < sp_flat.size(); ++i) {
    if (shape_p[i] != 0.0 && !(shape_p[i] >= std::ldexp(1.0, -200) && shape_p[i] <= 1.0)) clip = false;
  }

  const bool grid_changed = (out.ncoef != ncoef || out.csz_cached != csz ||
                             out.isz_cached != isz || out.ksp_cached != ksp);
  if (grid_changed) {
    out.ncoef = ncoef; out.csz_cached = csz; out.isz_cached = isz; out.ksp_cached = ksp;
    out.geom.resize(ncoef); out.fo_arr.resize(ncoef); out.lo_arr.resize(ncoef);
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
        out.geom[ci].first[d] = f[d]; out.geom[ci].last[d] = l[d]; out.geom[ci].offset[d] = o[d];
      }
      sp.RangeOfOverlappingSplines(p, isz, f, l);
      for (int d = 0; d < 3; ++d) { out.fo_arr[ci][d] = f[d]; out.lo_arr[ci][d] = l[d]; }
      const unsigned dx_len = l[0] - f[0], dy_len = l[1] - f[1];
      col_counts[ci] = (l[0] - x) + (l[1] - (y + 1)) * dx_len + (l[2] - (z + 1)) * dy_len * dx_len;
    }

    out.jcp.assign(ncoef + 1, 0);
    for (unsigned ci = 0; ci < ncoef; ++ci) out.jcp[ci + 1] = out.jcp[ci] + col_counts[ci];
    out.nnz = out.jcp[ncoef];
    out.irp.resize(out.nnz);
    out.valp.resize(out.nnz);
    out.is_zero.resize(ncoef);

    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z1 = ci / cxy, y1 = (ci % cxy) / csz[0], x1 = ci % csz[0];
      const auto& fo = out.fo_arr[ci], &lo = out.lo_arr[ci];
      unsigned pos = out.jcp[ci];
      for (unsigned i = x1; i < lo[0]; ++i) out.irp[pos++] = z1 * cxy + y1 * csz[0] + i;
      for (unsigned j = y1 + 1; j < lo[1]; ++j)
        for (unsigned i = fo[0]; i < lo[0]; ++i)
          out.irp[pos++] = z1 * cxy + j * csz[0] + i;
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
        const size_t ridx = size_t(iz) * iy_sz + iy;
        if (r_lo[ridx] < g.last[0] && r_hi[ridx] > g.first[0]) {
          const size_t ib = ridx * ix_sz;
          const unsigned lo_x = std::max<unsigned>(g.first[0], r_lo[ridx]);
          const unsigned hi_x = std::min<unsigned>(g.last[0], r_hi[ridx]);
          for (unsigned ix = lo_x; ix < hi_x; ++ix) {
            if (act_ptr[ib + ix]) { any_act = true; break; }
          }
        }
      }
    }
    out.is_zero[ci] = any_act ? 0u : 1u;
  }

  const unsigned cx_sz = csz[0];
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

  // Pass 1: L1d (z, y)-row streaming fusion with contiguous streaming 16-ZMM unrolled loop!
  #pragma omp parallel
  {
    std::vector<Vec8> wrow(kx);
    #pragma omp for schedule(dynamic, 16)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
      const auto& fo = out.fo_arr[ci], &lo = out.lo_arr[ci];
      if (out.is_zero[ci]) {
        const unsigned p0 = out.jcp[ci], p1 = out.jcp[ci + 1];
        for (unsigned pos = p0; pos < p1; ++pos) out.valp[pos] = Vec8{};
        continue;
      }

      const auto& a = out.geom[ci];
      const unsigned nqx = lo[0] - x1, nqy = lo[1] - y1, nqz = lo[2] - z1;
      unsigned f1x[4], endx[4]; int dx_off[4];
      for (unsigned ox = 0; ox < nqx; ++ox) {
        const auto& b = out.geom[z1 * cxy + y1 * cx_sz + (x1 + ox)];
        f1x[ox] = static_cast<unsigned>(std::max(int(b.first[0]) - int(a.first[0]), 0)) + a.offset[0];
        const unsigned f2x = static_cast<unsigned>(std::max(int(a.first[0]) - int(b.first[0]), 0)) + b.offset[0];
        endx[ox] = std::min(a.last[0], b.last[0]) - a.first[0] + a.offset[0];
        dx_off[ox] = int(f2x) - int(f1x[ox]);
      }
      unsigned f1y[4], f2y[4], endy[4];
      for (unsigned oy = 0; oy < nqy; ++oy) {
        const auto& b = out.geom[z1 * cxy + (y1 + oy) * cx_sz + x1];
        f1y[oy] = static_cast<unsigned>(std::max(int(b.first[1]) - int(a.first[1]), 0)) + a.offset[1];
        f2y[oy] = static_cast<unsigned>(std::max(int(a.first[1]) - int(b.first[1]), 0)) + b.offset[1];
        endy[oy] = std::min(a.last[1], b.last[1]) - a.first[1] + a.offset[1];
      }
      unsigned f1z[4], f2z[4], endz[4];
      for (unsigned oz = 0; oz < nqz; ++oz) {
        const auto& b = out.geom[(z1 + oz) * cxy + y1 * cx_sz + x1];
        f1z[oz] = static_cast<unsigned>(std::max(int(b.first[2]) - int(a.first[2]), 0)) + a.offset[2];
        f2z[oz] = static_cast<unsigned>(std::max(int(a.first[2]) - int(b.first[2]), 0)) + b.offset[2];
        endz[oz] = std::min(a.last[2], b.last[2]) - a.first[2] + a.offset[2];
      }

      alignas(64) Vec8 acc[64];
      uint8_t act_mask[4][16]{};
      uint8_t ox_any[4]{};
      for (unsigned ox = 0; ox < nqx; ++ox) {
        for (unsigned oz = 0; oz < nqz; ++oz) {
          for (unsigned oy = 0; oy < nqy; ++oy) {
            const unsigned ri = (z1 + oz) * cxy + (y1 + oy) * cx_sz + (x1 + ox);
            acc[ox * 16 + oz * 4 + oy] = Vec8{};
            if (!out.is_zero[ri]) { act_mask[ox][oz * 4 + oy] = 1; ox_any[ox] = 1; }
          }
        }
      }

      for (unsigned iz = a.first[2], sz = a.offset[2]; iz < a.last[2]; ++iz, ++sz) {
        unsigned oz_list[4], z2_row[4], noz = 0;
        for (unsigned oz = 0; oz < nqz; ++oz) {
          if (sz >= f1z[oz] && sz < endz[oz]) {
            oz_list[noz] = oz; z2_row[noz] = (f2z[oz] + (sz - f1z[oz])) * ky; ++noz;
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
            const Vec8 v = shape_p[sb + sx] * __builtin_convertvector(prod_ptr[ib + ix_beg + d], Vec8);
            wrow[sx] = v;
            if (clip) {
              if (v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 || v[3] != 0.0 || v[4] != 0.0 || v[5] != 0.0) {
                if (sx < fa) fa = sx;
                la = sx + 1;
              }
            }
          }
          if (clip && fa >= la) continue;
          const unsigned row_fa = clip ? fa : sx_beg;
          const unsigned row_la = clip ? la : (sx_beg + row_len);

          unsigned oy_list[4], y2_off[4], noy = 0;
          for (unsigned oy = 0; oy < nqy; ++oy) {
            if (sy >= f1y[oy] && sy < endy[oy]) {
              oy_list[noy] = oy; y2_off[noy] = f2y[oy] + (sy - f1y[oy]); ++noy;
            }
          }
          if (noy == 0) continue;

          unsigned yz_idx[16], yz_shape_base[16], nyz = 0;
          for (unsigned iz_i = 0; iz_i < noz; ++iz_i) {
            const unsigned oz = oz_list[iz_i], z2b = z2_row[iz_i];
            for (unsigned iy_i = 0; iy_i < noy; ++iy_i) {
              yz_idx[nyz] = oz * 4 + oy_list[iy_i];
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
            const unsigned x0_2 = unsigned(int(first) + dx_off[ox]);
            const unsigned ox_base = ox * 16;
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

      for (unsigned ox = 0; ox < nqx; ++ox) {
        for (unsigned oz = 0; oz < nqz; ++oz) {
          for (unsigned oy = 0; oy < nqy; ++oy) {
            const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, x1 + ox, y1 + oy, z1 + oz);
            out.valp[pos] = acc[ox * 16 + oz * 4 + oy];
          }
        }
      }
    }
  }

  if (skip_pass23) return out;

  // Pass 2 (upper-only, O(1) direct upper_pos lookup — ZERO binary search!)
  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    if (out.is_zero[ci]) continue;
    const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
    const auto& fo = out.fo_arr[ci], &lo = out.lo_arr[ci];
    for (unsigned k = z1; k < lo[2]; ++k) {
      const unsigned j_start = (k == z1) ? (y1 + 1) : y1;
      for (unsigned j = j_start; j < lo[1]; ++j) {
        for (unsigned i = fo[0]; i < x1; ++i) {
          const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, i, j, k);
          const unsigned cri = z1 * cxy + y1 * cx_sz + i;
          const unsigned cpos = upper_pos(cri, i, y1, z1, out.fo_arr[cri], out.lo_arr[cri], x1, j, k);
          out.valp[pos] = out.valp[cpos];
        }
      }
    }
  }

  // Pass 3 (upper-only, O(1) direct upper_pos lookup — ZERO binary search!)
  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    if (out.is_zero[ci]) continue;
    const unsigned z1 = ci / cxy, y1 = (ci % cxy) / cx_sz, x1 = ci % cx_sz;
    const auto& fo = out.fo_arr[ci], &lo = out.lo_arr[ci];
    for (unsigned k = z1 + 1; k < lo[2]; ++k) {
      for (unsigned j = fo[1]; j < y1; ++j) {
        for (unsigned i = fo[0]; i < lo[0]; ++i) {
          const unsigned pos = upper_pos(ci, x1, y1, z1, fo, lo, i, j, k);
          const unsigned cri = z1 * cxy + j * cx_sz + i;
          const unsigned cpos = upper_pos(cri, i, j, z1, out.fo_arr[cri], out.lo_arr[cri], x1, y1, k);
          out.valp[pos] = out.valp[cpos];
        }
      }
    }
  }

  return out;
}

}  // namespace direct_hessian
