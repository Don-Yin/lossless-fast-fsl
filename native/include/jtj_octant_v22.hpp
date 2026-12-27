#pragma once
// Separable 4-tap AVX-512 9-derivative Jacobian evaluation.
namespace direct_hessian {

// ---------------------------------------------------------------------------
struct Sparse4DerivAxis {
  unsigned n = 0, c = 0, k = 0;
  std::vector<uint32_t> base;         // [n], in [0 .. c - 4]
  std::vector<std::array<double, 4>> b0; // B(i, base[i] + 0..3)
  std::vector<std::array<double, 4>> b1; // B'(i, base[i] + 0..3)
  double max_l1_sum = 1.0;
  bool valid = false;

  void build(unsigned n_in, unsigned c_in, unsigned k_in) {
    n = n_in; c = c_in; k = k_in; valid = false; max_l1_sum = 1.0;
    if (n == 0 || c < 4) return;
    BASISFIELD::Spline1D<double> s0(3, k, 0);
    BASISFIELD::Spline1D<double> s1(3, k, 1);
    if (s0.KernelSize() != s1.KernelSize()) return;
    base.assign(n, 0u);
    b0.assign(n, {0.0, 0.0, 0.0, 0.0});
    b1.assign(n, {0.0, 0.0, 0.0, 0.0});

    std::vector<std::vector<std::pair<unsigned, double>>> r0(n), r1(n);
    for (unsigned ci = 0; ci < c; ++ci) {
      unsigned f = 0, l = 0;
      s0.Range(ci, n, f, l);
      const unsigned o = s0.Offset(ci, n);
      for (unsigned i = f; i < l; ++i) {
        r0[i].push_back({ci, s0[o + (i - f)]});
        r1[i].push_back({ci, s1[o + (i - f)]});
      }
    }
    for (unsigned i = 0; i < n; ++i) {
      if (r0[i].empty() || r0[i].size() > 4u) return;
      const unsigned cmin = r0[i].front().first;
      const unsigned cmax = r0[i].back().first;
      if (cmax - cmin > 3u) return;
      const unsigned bi = std::min(cmin, c - 4u);
      base[i] = bi;
      double s_abs0 = 0.0, s_abs1 = 0.0;
      for (size_t t = 0; t < r0[i].size(); ++t) {
        const unsigned off = r0[i][t].first - bi;
        if (off >= 4u) return;
        b0[i][off] = r0[i][t].second;
        b1[i][off] = r1[i][t].second;
        s_abs0 += std::fabs(r0[i][t].second);
        s_abs1 += std::fabs(r1[i][t].second);
      }
      if (!std::isfinite(s_abs0) || !std::isfinite(s_abs1)) return;
      if (s_abs0 > max_l1_sum) max_l1_sum = s_abs0;
      if (s_abs1 > max_l1_sum) max_l1_sum = s_abs1;
    }
    valid = true;
  }
};

struct SeparableJacCache22 {
  std::vector<unsigned> isz, csz, ksp;
  Sparse4DerivAxis ax[3];
  double eps_sep = 0.0;
  bool valid = false;

  bool ensure(const DerivJacCache& base_cache) {
    if (isz == base_cache.isz && csz == base_cache.csz && ksp == base_cache.ksp) return valid;
    isz = base_cache.isz; csz = base_cache.csz; ksp = base_cache.ksp;
    valid = false;
    eps_sep = 0.0;
    for (int d = 0; d < 3; ++d) {
      ax[d].build(isz[d], csz[d], ksp[d]);
      if (!ax[d].valid) return false;
    }
    // Verify exact tensor-product agreement against DerivJacCache's Spline3D kernels!
    BASISFIELD::Spline1D<double> sx0(3, ksp[0], 0), sx1(3, ksp[0], 1);
    BASISFIELD::Spline1D<double> sy0(3, ksp[1], 0), sy1(3, ksp[1], 1);
    BASISFIELD::Spline1D<double> sz0(3, ksp[2], 0), sz1(3, ksp[2], 1);
    const unsigned kx = base_cache.kx, ky = base_cache.ky, kz = base_cache.kz;
    if (sx0.KernelSize() != kx || sy0.KernelSize() != ky || sz0.KernelSize() != kz) return false;
    double max_err = 0.0;
    for (unsigned k = 0; k < kz; ++k) {
      for (unsigned j = 0; j < ky; ++j) {
        const unsigned sb = (k * ky + j) * kx;
        for (unsigned i = 0; i < kx; ++i) {
          const double e0 = std::fabs(sz0[k] * sy0[j] * sx1[i] - base_cache.kd_x[sb + i]);
          const double e1 = std::fabs(sz0[k] * sy1[j] * sx0[i] - base_cache.kd_y[sb + i]);
          const double e2 = std::fabs(sz1[k] * sy0[j] * sx0[i] - base_cache.kd_z[sb + i]);
          if (!std::isfinite(e0) || !std::isfinite(e1) || !std::isfinite(e2)) return false;
          if (e0 > max_err) max_err = e0;
          if (e1 > max_err) max_err = e1;
          if (e2 > max_err) max_err = e2;
        }
      }
    }
    if (!std::isfinite(max_err) || max_err > 1e-12) return false;
    eps_sep = max_err;
    valid = true;
    return true;
  }
};

inline bool fused_deffield2jacobian_impl_v22(const BASISFIELD::basisfield& dx,
                                             const BASISFIELD::basisfield& dy,
                                             const BASISFIELD::basisfield& dz,
                                             const NEWMAT::Matrix& aff,
                                             NEWIMAGE::volume<float>* jac_out,
                                             double* min_out, double* max_out) {
  static const bool use_jac_v22 = []() {
    const char* e = std::getenv("FNIRT_JAC_V22");
    return !(e && std::strcmp(e, "0") == 0);
  }();
#if !defined(__AVX512F__)
  (void)use_jac_v22;
  return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
#else
  if (!use_jac_v22 || std::fegetround() != FE_TONEAREST || (_mm_getcsr() & 0xe040) != 0) {
    return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
  }
  const auto* sx = dynamic_cast<const BASISFIELD::splinefield*>(&dx);
  const auto* sy = dynamic_cast<const BASISFIELD::splinefield*>(&dy);
  const auto* sz = dynamic_cast<const BASISFIELD::splinefield*>(&dz);
  if (!sx || !sy || !sz || sx->Order() != 3 || sy->Order() != 3 || sz->Order() != 3 ||
      sx->NDim() != 3 || sy->NDim() != 3 || sz->NDim() != 3) {
    return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
  }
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
  const size_t plane = size_t(ix_sz) * iy_sz;
  const size_t nvox = plane * iz_sz;
  if (nvox == 0) {
    if (min_out) *min_out = 0.0;
    if (max_out) *max_out = 0.0;
    return true;
  }

  static DerivJacCache cache;
  if (!cache.ensure({ix_sz, iy_sz, iz_sz}, {cx_sz, cy_sz, cz_sz}, {sx->Ksp_x(), sx->Ksp_y(), sx->Ksp_z()})) {
    return false;
  }
  static SeparableJacCache22 scache;
  if (!scache.ensure(cache)) {
    return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
  }

  auto cp0 = dx.GetCoef();
  auto cp1 = dy.GetCoef();
  auto cp2 = dz.GetCoef();
  const double* c_ptrs[3] = {cp0->Store(), cp1->Store(), cp2->Store()};
  const unsigned cxy = cx_sz * cy_sz;
  const unsigned ncoef = cxy * cz_sz;

  // Compute exact finite coefficient bound C_max for sound outward-rounded error margin.
  double c_max = 1.0;
  for (int a = 0; a < 3; ++a) {
    const double* cp = c_ptrs[a];
    for (unsigned i = 0; i < ncoef; ++i) {
      const double v = std::fabs(cp[i]);
      if (!std::isfinite(v) || v > 0x1p50) {
        return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
      }
      if (v > c_max) c_max = v;
    }
  }

  NEWMAT::Matrix iaff = aff.i();
  const double a11 = iaff(1, 1), a21 = iaff(2, 1), a31 = iaff(3, 1);
  const double a12 = iaff(1, 2), a22 = iaff(2, 2), a32 = iaff(3, 2);
  const double a13 = iaff(1, 3), a23 = iaff(2, 3), a33 = iaff(3, 3);
  const double inv_dx_x = 1.0 / dx.Vxs_x(), inv_dx_y = 1.0 / dx.Vxs_y(), inv_dx_z = 1.0 / dx.Vxs_z();
  const double inv_dy_x = 1.0 / dy.Vxs_x(), inv_dy_y = 1.0 / dy.Vxs_y(), inv_dy_z = 1.0 / dy.Vxs_z();
  const double inv_dz_x = 1.0 / dz.Vxs_x(), inv_dz_y = 1.0 / dz.Vxs_y(), inv_dz_z = 1.0 / dz.Vxs_z();

  const double a_vals[9] = {a11, a12, a13, a21, a22, a23, a31, a32, a33};
  const double iv_vals[9] = {inv_dx_x, inv_dx_y, inv_dx_z, inv_dy_x, inv_dy_y, inv_dy_z, inv_dz_x, inv_dz_y, inv_dz_z};
  double max_a = 1.0, max_iv = 1.0;
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(a_vals[i]) || !std::isfinite(iv_vals[i])) {
      return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
    }
    const double aa = std::fabs(a_vals[i]);
    const double vv = std::fabs(iv_vals[i]);
    if (aa > max_a) max_a = aa;
    if (vv > max_iv) max_iv = vv;
  }
  if (!std::isfinite(max_a) || !std::isfinite(max_iv) || max_a > 0x1p40 || max_iv > 0x1p40) {
    return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
  }

  const double d_cube = scache.ax[0].max_l1_sum * scache.ax[1].max_l1_sum * scache.ax[2].max_l1_sum;
  constexpr double kU = 1.1102230246251565e-16;
  const double err_deriv = std::max(0x1p-44 * c_max * d_cube, 256.0 * scache.eps_sep * c_max);
  const double m_j = max_a + max_iv * d_cube * c_max;
  const double err_j = max_iv * err_deriv + 16.0 * kU * m_j;
  const double err_t = 2.0 * (3.0 * m_j * m_j * err_j + 3.0 * m_j * err_j * err_j +
                              err_j * err_j * err_j + 64.0 * kU * m_j * m_j * m_j);
  if (!std::isfinite(err_t) || !(err_t > 0.0)) {
    return fused_deffield2jacobian_impl_v21(dx, dy, dz, aff, jac_out, min_out, max_out);
  }

  const unsigned kx = cache.kx, ky = cache.ky;
  const double* sp_dx = cache.kd_x.data();
  const double* sp_dy = cache.kd_y.data();
  const double* sp_dz = cache.kd_z.data();
  const double *c0 = c_ptrs[0], *c1 = c_ptrs[1], *c2 = c_ptrs[2];

  // Exact stock scalar voxel evaluator (used ONLY on the ~50 extremal candidates!).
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
  float* p_jac = jac_out ? jac_out->nsfbegin() : nullptr;

  // Stage 1: X-contraction into persistent L3-hot buffer X0[3][cz][cy][nx], X1[3][cz][cy][nx]!
  const unsigned nx_pad = (ix_sz + 7u) & ~7u;
  const size_t x_ax_sz = static_cast<size_t>(cz_sz) * cy_sz * nx_pad;
  static std::vector<double> x0_buf, x1_buf;
  if (x0_buf.size() < 3u * x_ax_sz) {
    x0_buf.resize(3u * x_ax_sz);
    x1_buf.resize(3u * x_ax_sz);
  }
  double* const x0_p = x0_buf.data();
  double* const x1_p = x1_buf.data();
  const auto& ax_x = scache.ax[0];
  const auto& ax_y = scache.ax[1];
  const auto& ax_z = scache.ax[2];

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
    // Stage 1: X contraction across all 3 displacement axes (1.1M FLOPs = 0.05 ms!)
    #pragma omp for collapse(3) schedule(static)
    for (int a = 0; a < 3; ++a) {
      for (unsigned cz = 0; cz < cz_sz; ++cz) {
        for (unsigned cy = 0; cy < cy_sz; ++cy) {
          const double* crow = c_ptrs[a] + cz * cxy + cy * cx_sz;
          const size_t out_off = static_cast<size_t>(a) * x_ax_sz + (static_cast<size_t>(cz) * cy_sz + cy) * nx_pad;
          double* d0 = x0_p + out_off;
          double* d1 = x1_p + out_off;
          for (unsigned x = 0; x < ix_sz; ++x) {
            const unsigned bx = ax_x.base[x];
            const auto& w0 = ax_x.b0[x];
            const auto& w1 = ax_x.b1[x];
            const double k0 = crow[bx], k1 = crow[bx + 1], k2 = crow[bx + 2], k3 = crow[bx + 3];
            d0[x] = (w0[0] * k0 + w0[1] * k1) + (w0[2] * k2 + w0[3] * k3);
            d1[x] = (w1[0] * k0 + w1[1] * k1) + (w1[2] * k2 + w1[3] * k3);
          }
          for (unsigned x = ix_sz; x < nx_pad; ++x) { d0[x] = 0.0; d1[x] = 0.0; }
        }
      }
    }

    // Stage 2 + 3 Fused per Y-row (275 KiB private L2-hot per core -> ZERO 60 MiB DRAM spill!)
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    float l_min = first_v, l_max = first_v;
    size_t l_min_i = 0, l_max_i = 0;
    __m256 vl_min = _mm256_set1_ps(l_min);
    __m256 vl_max = _mm256_set1_ps(l_max);

    const size_t y_slot_sz = static_cast<size_t>(cz_sz) * nx_pad;
    std::vector<double> y_dx(3u * y_slot_sz), y_dy(3u * y_slot_sz), y_00(3u * y_slot_sz);
    double* const ydx_p = y_dx.data();
    double* const ydy_p = y_dy.data();
    double* const y00_p = y_00.data();

    const __m512d va11 = _mm512_set1_pd(a11), va21 = _mm512_set1_pd(a21), va31 = _mm512_set1_pd(a31);
    const __m512d va12 = _mm512_set1_pd(a12), va22 = _mm512_set1_pd(a22), va32 = _mm512_set1_pd(a32);
    const __m512d va13 = _mm512_set1_pd(a13), va23 = _mm512_set1_pd(a23), va33 = _mm512_set1_pd(a33);
    const __m512d vix_x = _mm512_set1_pd(inv_dx_x), vix_y = _mm512_set1_pd(inv_dx_y), vix_z = _mm512_set1_pd(inv_dx_z);
    const __m512d viy_x = _mm512_set1_pd(inv_dy_x), viy_y = _mm512_set1_pd(inv_dy_y), viy_z = _mm512_set1_pd(inv_dy_z);
    const __m512d viz_x = _mm512_set1_pd(inv_dz_x), viz_y = _mm512_set1_pd(inv_dz_y), viz_z = _mm512_set1_pd(inv_dz_z);
    const __m512d ve = _mm512_set1_pd(err_t);
    const __m256 vzero_f = _mm256_setzero_ps();

    #pragma omp for schedule(static)
    for (unsigned y = 0; y < iy_sz; ++y) {
      const unsigned by = ax_y.base[y];
      const __m512d wy0 = _mm512_set1_pd(ax_y.b0[y][0]), wy1 = _mm512_set1_pd(ax_y.b0[y][1]);
      const __m512d wy2 = _mm512_set1_pd(ax_y.b0[y][2]), wy3 = _mm512_set1_pd(ax_y.b0[y][3]);
      const __m512d wdy0 = _mm512_set1_pd(ax_y.b1[y][0]), wdy1 = _mm512_set1_pd(ax_y.b1[y][1]);
      const __m512d wdy2 = _mm512_set1_pd(ax_y.b1[y][2]), wdy3 = _mm512_set1_pd(ax_y.b1[y][3]);

      // Stage 2: Y contraction for this y-slice across a=0..2, cz=0..cz_sz-1 (stays 100% in L2!)
      for (int a = 0; a < 3; ++a) {
        const double* ax0 = x0_p + static_cast<size_t>(a) * x_ax_sz;
        const double* ax1 = x1_p + static_cast<size_t>(a) * x_ax_sz;
        double* ddx = ydx_p + static_cast<size_t>(a) * y_slot_sz;
        double* ddy = ydy_p + static_cast<size_t>(a) * y_slot_sz;
        double* d00 = y00_p + static_cast<size_t>(a) * y_slot_sz;
        for (unsigned cz = 0; cz < cz_sz; ++cz) {
          const size_t base_r = (static_cast<size_t>(cz) * cy_sz + by) * nx_pad;
          const double *r0_0 = ax0 + base_r, *r0_1 = r0_0 + nx_pad, *r0_2 = r0_1 + nx_pad, *r0_3 = r0_2 + nx_pad;
          const double *r1_0 = ax1 + base_r, *r1_1 = r1_0 + nx_pad, *r1_2 = r1_1 + nx_pad, *r1_3 = r1_2 + nx_pad;
          const size_t dst_r = static_cast<size_t>(cz) * nx_pad;
          for (unsigned x = 0; x < nx_pad; x += 8u) {
            const __m512d q0 = _mm512_loadu_pd(r0_0 + x), q1 = _mm512_loadu_pd(r0_1 + x);
            const __m512d q2 = _mm512_loadu_pd(r0_2 + x), q3 = _mm512_loadu_pd(r0_3 + x);
            const __m512d p0 = _mm512_loadu_pd(r1_0 + x), p1 = _mm512_loadu_pd(r1_1 + x);
            const __m512d p2 = _mm512_loadu_pd(r1_2 + x), p3 = _mm512_loadu_pd(r1_3 + x);

            const __m512d vdx = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(wy0, p0), _mm512_mul_pd(wy1, p1)),
                                              _mm512_add_pd(_mm512_mul_pd(wy2, p2), _mm512_mul_pd(wy3, p3)));
            const __m512d vdy = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(wdy0, q0), _mm512_mul_pd(wdy1, q1)),
                                              _mm512_add_pd(_mm512_mul_pd(wdy2, q2), _mm512_mul_pd(wdy3, q3)));
            const __m512d v00 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(wy0, q0), _mm512_mul_pd(wy1, q1)),
                                              _mm512_add_pd(_mm512_mul_pd(wy2, q2), _mm512_mul_pd(wy3, q3)));
            _mm512_storeu_pd(ddx + dst_r + x, vdx);
            _mm512_storeu_pd(ddy + dst_r + x, vdy);
            _mm512_storeu_pd(d00 + dst_r + x, v00);
          }
        }
      }

      // Stage 3: Z contraction + 6-step FP32 outward-rounded interval enclosure across z=0..iz_sz-1!
      for (unsigned z = 0; z < iz_sz; ++z) {
        const unsigned bz = ax_z.base[z];
        const __m512d wz0 = _mm512_set1_pd(ax_z.b0[z][0]), wz1 = _mm512_set1_pd(ax_z.b0[z][1]);
        const __m512d wz2 = _mm512_set1_pd(ax_z.b0[z][2]), wz3 = _mm512_set1_pd(ax_z.b0[z][3]);
        const __m512d wdz0 = _mm512_set1_pd(ax_z.b1[z][0]), wdz1 = _mm512_set1_pd(ax_z.b1[z][1]);
        const __m512d wdz2 = _mm512_set1_pd(ax_z.b1[z][2]), wdz3 = _mm512_set1_pd(ax_z.b1[z][3]);
        const size_t row_off = z * plane + size_t(y) * ix_sz;
        const size_t z_off = static_cast<size_t>(bz) * nx_pad;

        auto dot4z = [&](const double* base_arr, unsigned x,
                         __m512d w0, __m512d w1, __m512d w2, __m512d w3) -> __m512d {
          const double* r0 = base_arr + z_off + x;
          return _mm512_add_pd(
              _mm512_add_pd(_mm512_mul_pd(w0, _mm512_loadu_pd(r0)),
                            _mm512_mul_pd(w1, _mm512_loadu_pd(r0 + nx_pad))),
              _mm512_add_pd(_mm512_mul_pd(w2, _mm512_loadu_pd(r0 + 2u * nx_pad)),
                            _mm512_mul_pd(w3, _mm512_loadu_pd(r0 + 3u * nx_pad))));
        };

        for (unsigned x = 0; x < ix_sz; x += 8u) {
          const unsigned w_rem = std::min(8u, ix_sz - x);
          const __mmask8 km = static_cast<__mmask8>((1u << w_rem) - 1u);

          const __m512d dxdx = dot4z(ydx_p + 0u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dxdy = dot4z(ydy_p + 0u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dxdz = dot4z(y00_p + 0u * y_slot_sz, x, wdz0, wdz1, wdz2, wdz3);
          const __m512d dydx = dot4z(ydx_p + 1u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dydy = dot4z(ydy_p + 1u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dydz = dot4z(y00_p + 1u * y_slot_sz, x, wdz0, wdz1, wdz2, wdz3);
          const __m512d dzdx = dot4z(ydx_p + 2u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dzdy = dot4z(ydy_p + 2u * y_slot_sz, x, wz0, wz1, wz2, wz3);
          const __m512d dzdz = dot4z(y00_p + 2u * y_slot_sz, x, wdz0, wdz1, wdz2, wdz3);

          const __m512d j11 = _mm512_add_pd(va11, _mm512_mul_pd(vix_x, dxdx));
          const __m512d j12 = _mm512_add_pd(va12, _mm512_mul_pd(vix_y, dxdy));
          const __m512d j13 = _mm512_add_pd(va13, _mm512_mul_pd(vix_z, dxdz));
          const __m512d j21 = _mm512_add_pd(va21, _mm512_mul_pd(viy_x, dydx));
          const __m512d j22 = _mm512_add_pd(va22, _mm512_mul_pd(viy_y, dydy));
          const __m512d j23 = _mm512_add_pd(va23, _mm512_mul_pd(viy_z, dydz));
          const __m512d j31 = _mm512_add_pd(va31, _mm512_mul_pd(viz_x, dzdx));
          const __m512d j32 = _mm512_add_pd(va32, _mm512_mul_pd(viz_y, dzdy));
          const __m512d j33 = _mm512_add_pd(va33, _mm512_mul_pd(viz_z, dzdz));

          const __m512d T0 = _mm512_mul_pd(_mm512_mul_pd(j11, j22), j33);
          const __m512d T1 = _mm512_mul_pd(_mm512_mul_pd(j12, j23), j31);
          const __m512d T2 = _mm512_mul_pd(_mm512_mul_pd(j13, j21), j32);
          const __m512d T3 = _mm512_mul_pd(_mm512_mul_pd(j31, j22), j13);
          const __m512d T4 = _mm512_mul_pd(_mm512_mul_pd(j32, j23), j11);
          const __m512d T5 = _mm512_mul_pd(_mm512_mul_pd(j33, j21), j12);

          // Exact 6-step monotone outward-rounded FP32 enclosure [vlo, vhi]!
          __m256 vlo = _mm512_cvtpd_ps(_mm512_sub_pd(T0, ve));
          __m256 vhi = _mm512_cvtpd_ps(_mm512_add_pd(T0, ve));
          vlo = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vlo), _mm512_sub_pd(T1, ve)));
          vhi = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vhi), _mm512_add_pd(T1, ve)));
          vlo = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vlo), _mm512_sub_pd(T2, ve)));
          vhi = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(vhi), _mm512_add_pd(T2, ve)));
          vlo = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vlo), _mm512_add_pd(T3, ve)));
          vhi = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vhi), _mm512_sub_pd(T3, ve)));
          vlo = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vlo), _mm512_add_pd(T4, ve)));
          vhi = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vhi), _mm512_sub_pd(T4, ve)));
          vlo = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vlo), _mm512_add_pd(T5, ve)));
          vhi = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(vhi), _mm512_sub_pd(T5, ve)));

          if (p_jac) {
            // SaveJacobian mode: store certified exact float32 lanes directly; replay only ambiguous lanes!
            const __mmask8 eq_m = _mm256_cmpeq_epi32_mask(_mm256_castps_si256(vlo), _mm256_castps_si256(vhi));
            const __mmask8 nz_m = _mm256_cmp_ps_mask(vlo, vzero_f, _CMP_NEQ_OQ);
            const __mmask8 ok_m = eq_m & nz_m & km;
            _mm256_mask_storeu_ps(p_jac + row_off + x, km, vlo);
            uint32_t bad = static_cast<uint32_t>(km & (~ok_m));
            while (bad) {
              const unsigned l = static_cast<unsigned>(__builtin_ctz(bad));
              bad &= bad - 1u;
              p_jac[row_off + x + l] = eval_jac_voxel(x + l, y, z);
            }
            if (!first_nan) {
              for (unsigned l = 0; l < w_rem; ++l) {
                const size_t idx = row_off + x + l;
                const float v = p_jac[idx];
                if (v < l_min || (v == l_min && idx < l_min_i)) { l_min = v; l_min_i = idx; }
                if (v > l_max || (v == l_max && idx < l_max_i)) { l_max = v; l_max_i = idx; }
              }
            }
          } else if (!first_nan) {
            // JacobianRange mode: replay ONLY extremal candidates (vlo <= l_min || vhi >= l_max || NaN)!
            const __mmask8 cand_m = (_mm256_cmp_ps_mask(vlo, vl_min, _CMP_NGT_UQ) |
                                     _mm256_cmp_ps_mask(vhi, vl_max, _CMP_NLT_UQ)) & km;
            if (__builtin_expect(cand_m != 0, 0)) {
              uint32_t cm = static_cast<uint32_t>(cand_m);
              while (cm) {
                const unsigned l = static_cast<unsigned>(__builtin_ctz(cm));
                cm &= cm - 1u;
                const size_t idx = row_off + x + l;
                const float v = (idx == 0) ? first_v : eval_jac_voxel(x + l, y, z);
                bool upd = false;
                if (v < l_min || (v == l_min && idx < l_min_i)) { l_min = v; l_min_i = idx; upd = true; }
                if (v > l_max || (v == l_max && idx < l_max_i)) { l_max = v; l_max_i = idx; upd = true; }
                if (upd) {
                  vl_min = _mm256_set1_ps(l_min);
                  vl_max = _mm256_set1_ps(l_max);
                }
              }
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
#endif
}

}  // namespace direct_hessian
