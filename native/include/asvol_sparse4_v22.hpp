#pragma once
// Wave 5 0-bit FNIRT Sparse 4-Tap Separable B-Spline AsVolume & Fused SetDefField
// (-fno-fast-math -ffp-contract=off, ZERO FMAs):
// 1. Replaces 81%-zero dense cblas_dgemm in guarded_as_volume_3axis with sparse 4-tap AVX-512
//    X/Y/Z contraction + AVX-512 interval guard writing DIRECTLY into `df->nsfbegin()`!
//    (Eliminates 173 MiB ws.x + 86 MiB outv[3] + 172 MiB (*df)[i]=outv[i] RAM traffic!)
// 2. Fuses all 3 `SetDefField` `t=0..2` axes into ONE OpenMP parallel region + zero-copy vfield input!
//
//
// Env toggle: FNIRT_ASVOL_V22=1 (default ON; set FNIRT_ASVOL_V22=0 to fall back to host18).
#include "basisfield/splinefield.h"
#include <algorithm>
#include <array>
#include <cblas.h>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace asvol22 {

using Triple = std::array<int, 3>;

inline bool asvol_v22_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("FNIRT_ASVOL_V22");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

struct Sparse4AxisFactors {
  int n = 0, c = 0, k = 0;
  // Dense col-major projection matrix M = (AS^T AS)^-1 A^T (c x n) for exact ordered cblas_dgemv fit.
  std::vector<double> fit_colmajor;
  // Sparse 4-tap evaluation rows: for each voxel i in [0, n), base[i] in [0, c-4] and w[i][0..3].
  std::vector<uint32_t> base;
  std::vector<std::array<double, 4>> w;
  bool sparse4_valid = false;
};

inline const Sparse4AxisFactors& get_sparse4_factors(int n, int c, int k) {
  static std::map<Triple, Sparse4AxisFactors> cache;
  Triple key{n, c, k};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  BASISFIELD::Spline1D<double> sp(3, static_cast<unsigned>(k));
  NEWMAT::Matrix A = sp.GetAMatrix(static_cast<unsigned>(n), static_cast<unsigned>(c));
  NEWMAT::Matrix S(n, c);
  S = 0.0;
  S(1, 1) = 2.0; S(1, 2) = -1.0; S(1, c) = -1.0;
  S(n, 1) = -1.0; S(n, c - 1) = -1.0; S(n, c) = 2.0;
  NEWMAT::Matrix AS = A & 0.005 * S;
  NEWMAT::Matrix M = (AS.t() * AS).i() * A.t();

  Sparse4AxisFactors f;
  f.n = n; f.c = c; f.k = k;
  f.fit_colmajor.resize(static_cast<size_t>(c) * static_cast<size_t>(n));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < c; ++i)
      f.fit_colmajor[static_cast<size_t>(j) * c + i] = M(i + 1, j + 1);

  f.sparse4_valid = (c >= 4 && c <= 256);
  if (f.sparse4_valid) {
    f.base.assign(static_cast<size_t>(n), 0u);
    f.w.assign(static_cast<size_t>(n), {0.0, 0.0, 0.0, 0.0});
    for (int i = 0; i < n; ++i) {
      int jmin = c, jmax = -1, supp = 0;
      double sum_abs = 0.0;
      bool row_ok = true;
      for (int j = 0; j < c; ++j) {
        const double v = A(i + 1, j + 1);
        if (!std::isfinite(v)) { row_ok = false; break; }
        if (v != 0.0) {
          if (j < jmin) jmin = j;
          if (j > jmax) jmax = j;
          ++supp;
          sum_abs += std::fabs(v);
        }
      }
      if (!row_ok || !std::isfinite(sum_abs) || supp == 0 || supp > 4 || (jmax - jmin) > 3 || sum_abs > 1.001) {
        f.sparse4_valid = false;
        break;
      }
      const int bi = std::min(jmin, c - 4);
      f.base[static_cast<size_t>(i)] = static_cast<uint32_t>(bi);
      for (int t = 0; t < 4; ++t) {
        f.w[static_cast<size_t>(i)][t] = A(i + 1, bi + t + 1);
      }
    }
  }
  return cache.emplace(key, std::move(f)).first->second;
}

struct Sparse4Plan {
  Triple n{0, 0, 0}, c{0, 0, 0}, k{0, 0, 0};
  const Sparse4AxisFactors* axes[3] = {nullptr, nullptr, nullptr};
  bool ok = false;

  explicit Sparse4Plan(const std::vector<std::shared_ptr<BASISFIELD::basisfield>>& fields) {
    if (fields.size() != 3) return;
    for (int a = 0; a < 3; ++a) {
      const auto* s = dynamic_cast<const BASISFIELD::splinefield*>(fields[a].get());
      if (!s || s->Order() != 3 || s->NDim() != 3) return;
      Triple nn{int(s->FieldSz_x()), int(s->FieldSz_y()), int(s->FieldSz_z())};
      Triple cc{int(s->CoefSz_x()), int(s->CoefSz_y()), int(s->CoefSz_z())};
      Triple kk{int(s->Ksp_x()), int(s->Ksp_y()), int(s->Ksp_z())};
      if (nn[0] <= 1 || nn[1] <= 1 || nn[2] <= 1 || cc[0] < 4 || cc[1] < 4 || cc[2] < 4 ||
          nn[0] > 512 || nn[1] > 512 || nn[2] > 512 || cc[0] > 512 || cc[1] > 512 || cc[2] > 512) return;
      if (a == 0) { n = nn; c = cc; k = kk; }
      else if (nn != n || cc != c || kk != k) return;
    }
    for (int d = 0; d < 3; ++d) axes[d] = &get_sparse4_factors(n[d], c[d], k[d]);
    ok = true;
  }
};

struct Sparse4Ws {
  std::vector<double> t1; // [3][cz][cy][nx_pad]
  std::vector<double> t2; // [3][cz][ny][nx_pad]
  // Fit workspaces (used only by set_def_field_3axis_v22)
  std::vector<double> fit_x, fit_y, fit_z;

  void ensure_eval(const Triple& n, const Triple& c, int nx_pad) {
    const size_t s1 = 3ULL * static_cast<size_t>(c[2]) * c[1] * nx_pad;
    const size_t s2 = 3ULL * static_cast<size_t>(c[2]) * n[1] * nx_pad;
    if (t1.size() < s1) t1.resize(s1);
    if (t2.size() < s2) t2.resize(s2);
  }

  void ensure_fit(const Triple& n, const Triple& c) {
    const size_t sx = 3ULL * static_cast<size_t>(c[0]) * c[1] * c[2];
    const size_t sy = 3ULL * static_cast<size_t>(c[0]) * n[1] * n[2];
    const size_t sz = 3ULL * static_cast<size_t>(c[0]) * c[1] * n[2];
    if (fit_x.size() < sx) fit_x.resize(sx);
    if (fit_y.size() < sy) fit_y.resize(sy);
    if (fit_z.size() < sz) fit_z.resize(sz);
  }
};

inline float replay_asvol_voxel(const direct_hessian::AsVolCache& cache,
                                const double* coef,
                                int x, int y, int z, int cx, int cy) {
  double sum = 0.0;
  for (const auto& kz : cache.z_spl[z]) {
    const int cz_b = static_cast<int>(kz.first) * cy;
    const unsigned sz_b = kz.second * cache.ky;
    for (const auto& ky : cache.y_spl[y]) {
      const int cy_b = (cz_b + static_cast<int>(ky.first)) * cx;
      const unsigned sy_b = (sz_b + ky.second) * cache.kx;
      for (const auto& kx : cache.x_spl[x]) {
        sum += coef[cy_b + static_cast<int>(kx.first)] * cache.kd[sy_b + kx.second];
      }
    }
  }
  return static_cast<float>(sum);
}

// Sparse 4-tap AVX-512 AsVolume with fused Z-contraction + AVX-512 interval guard writing DIRECTLY
// into `df_ptr` (`df->nsfbegin()`, layout `[3][nz][ny][nx]`).
inline bool guarded_as_volume_3axis_direct_v22(
    const std::vector<std::shared_ptr<BASISFIELD::basisfield>>& fields,
    const NEWMAT::ColumnVector coef[3],
    float* df_ptr) {
  if (!asvol_v22_enabled() || !df_ptr) return false;
  if (std::fegetround() != FE_TONEAREST || (_mm_getcsr() & 0xe040) != 0) return false;
  Sparse4Plan p(fields);
  if (!p.ok || !p.axes[0]->sparse4_valid || !p.axes[1]->sparse4_valid || !p.axes[2]->sparse4_valid) {
    return false;
  }
  const int nx = p.n[0], ny = p.n[1], nz = p.n[2];
  const int cx = p.c[0], cy = p.c[1], cz = p.c[2];
  const size_t plane = static_cast<size_t>(nx) * ny;
  const size_t ni = plane * nz;
  const int nc = cx * cy * cz;

  const double* inputs[3];
  double radius[3];
  for (int t = 0; t < 3; ++t) {
    if (coef[t].Nrows() != nc) return false;
    inputs[t] = coef[t].Store();
    double bound = 1.0;
    for (int j = 0; j < nc; ++j) {
      const double v = std::fabs(inputs[t][j]);
      if (!std::isfinite(v) || v > 0x1p100) return false;
      if (v > bound) bound = v;
    }
    radius[t] = 0x1p-44 * bound;
  }

  static Sparse4Ws ws;
  const int nx_pad = (nx + 7) & ~7;
  ws.ensure_eval(p.n, p.c, nx_pad);
  double* const t1_p = ws.t1.data();
  double* const t2_p = ws.t2.data();
  const size_t t1_ax = static_cast<size_t>(cz) * cy * nx_pad;
  const size_t t2_ax = static_cast<size_t>(cz) * ny * nx_pad;

  static direct_hessian::AsVolCache cache;
  cache.ensure({unsigned(nx), unsigned(ny), unsigned(nz)},
               {unsigned(cx), unsigned(cy), unsigned(cz)},
               {unsigned(p.k[0]), unsigned(p.k[1]), unsigned(p.k[2])});

  const auto& ax = *p.axes[0];
  const auto& ay = *p.axes[1];
  const auto& az = *p.axes[2];

  // Single fused OpenMP parallel region across Stage 1 (X) -> Stage 2 (Y) -> Stage 3 (Z + Guard -> df_ptr)!
  #pragma omp parallel
  {
    // Stage 1: Sparse 4-tap X contraction (3 * cz * cy rows)
    #pragma omp for collapse(3) schedule(static)
    for (int t = 0; t < 3; ++t) {
      for (int k = 0; k < cz; ++k) {
        for (int j = 0; j < cy; ++j) {
          const double* crow = inputs[t] + (static_cast<size_t>(k) * cy + j) * cx;
          double* dst = t1_p + static_cast<size_t>(t) * t1_ax + (static_cast<size_t>(k) * cy + j) * nx_pad;
          for (int x = 0; x < nx; ++x) {
            const uint32_t bx = ax.base[static_cast<size_t>(x)];
            const auto& wx = ax.w[static_cast<size_t>(x)];
            dst[x] = (wx[0] * crow[bx] + wx[1] * crow[bx + 1]) +
                     (wx[2] * crow[bx + 2] + wx[3] * crow[bx + 3]);
          }
          for (int x = nx; x < nx_pad; ++x) dst[x] = 0.0;
        }
      }
    }

    // Stage 2: Sparse 4-tap AVX-512 Y contraction (unit-stride along x!)
    #pragma omp for collapse(3) schedule(static)
    for (int t = 0; t < 3; ++t) {
      for (int k = 0; k < cz; ++k) {
        for (int y = 0; y < ny; ++y) {
          const uint32_t by = ay.base[static_cast<size_t>(y)];
          const auto& wy = ay.w[static_cast<size_t>(y)];
          const double* base_r = t1_p + static_cast<size_t>(t) * t1_ax + (static_cast<size_t>(k) * cy + by) * nx_pad;
          const double* r0 = base_r;
          const double* r1 = base_r + nx_pad;
          const double* r2 = base_r + 2u * nx_pad;
          const double* r3 = base_r + 3u * nx_pad;
          double* dst = t2_p + static_cast<size_t>(t) * t2_ax + (static_cast<size_t>(k) * ny + y) * nx_pad;
          int x = 0;
#if defined(__AVX512F__)
          const __m512d vw0 = _mm512_set1_pd(wy[0]), vw1 = _mm512_set1_pd(wy[1]);
          const __m512d vw2 = _mm512_set1_pd(wy[2]), vw3 = _mm512_set1_pd(wy[3]);
          for (; x + 8 <= nx_pad; x += 8) {
            const __m512d v = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(vw0, _mm512_loadu_pd(r0 + x)),
                              _mm512_mul_pd(vw1, _mm512_loadu_pd(r1 + x))),
                _mm512_add_pd(_mm512_mul_pd(vw2, _mm512_loadu_pd(r2 + x)),
                              _mm512_mul_pd(vw3, _mm512_loadu_pd(r3 + x))));
            _mm512_storeu_pd(dst + x, v);
          }
#endif
          for (; x < nx; ++x) {
            dst[x] = (wy[0] * r0[x] + wy[1] * r1[x]) + (wy[2] * r2[x] + wy[3] * r3[x]);
          }
        }
      }
    }

    // Stage 3: Fused Sparse 4-tap AVX-512 Z contraction + AVX-512 Interval Guard -> direct write to df_ptr!
    const size_t t2_z_stride = static_cast<size_t>(ny) * nx_pad;
    #pragma omp for collapse(3) schedule(static)
    for (int t = 0; t < 3; ++t) {
      for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
          const uint32_t bz = az.base[static_cast<size_t>(z)];
          const auto& wz = az.w[static_cast<size_t>(z)];
          const double* base_r = t2_p + static_cast<size_t>(t) * t2_ax + static_cast<size_t>(bz) * t2_z_stride +
                                 static_cast<size_t>(y) * nx_pad;
          const double* r0 = base_r;
          const double* r1 = base_r + t2_z_stride;
          const double* r2 = base_r + 2u * t2_z_stride;
          const double* r3 = base_r + 3u * t2_z_stride;
          float* dst = df_ptr + static_cast<size_t>(t) * ni + static_cast<size_t>(z) * plane + static_cast<size_t>(y) * nx;
          const double rad = radius[t];
          int x = 0;
#if defined(__AVX512F__)
          const __m512d vw0 = _mm512_set1_pd(wz[0]), vw1 = _mm512_set1_pd(wz[1]);
          const __m512d vw2 = _mm512_set1_pd(wz[2]), vw3 = _mm512_set1_pd(wz[3]);
          const __m512d vrad = _mm512_set1_pd(rad);
          const __m256 vzero_f = _mm256_setzero_ps();
          for (; x + 8 <= nx; x += 8) {
            const __m512d vg = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(vw0, _mm512_loadu_pd(r0 + x)),
                              _mm512_mul_pd(vw1, _mm512_loadu_pd(r1 + x))),
                _mm512_add_pd(_mm512_mul_pd(vw2, _mm512_loadu_pd(r2 + x)),
                              _mm512_mul_pd(vw3, _mm512_loadu_pd(r3 + x))));
            const __m256 vlo = _mm512_cvtpd_ps(_mm512_sub_pd(vg, vrad));
            const __m256 vhi = _mm512_cvtpd_ps(_mm512_add_pd(vg, vrad));
            const __mmask8 eq_m = _mm256_cmpeq_epi32_mask(_mm256_castps_si256(vlo), _mm256_castps_si256(vhi));
            const __mmask8 nz_m = _mm256_cmp_ps_mask(vlo, vzero_f, _CMP_NEQ_OQ);
            const __mmask8 ok_m = eq_m & nz_m;
            _mm256_storeu_ps(dst + x, vlo);
            if (__builtin_expect(ok_m != 0xFF, 0)) {
              uint32_t bad = static_cast<uint32_t>(~ok_m) & 0xFFu;
              while (bad) {
                const int l = __builtin_ctz(bad);
                bad &= bad - 1u;
                dst[x + l] = replay_asvol_voxel(cache, inputs[t], x + l, y, z, cx, cy);
              }
            }
          }
#endif
          for (; x < nx; ++x) {
            const double g = (wz[0] * r0[x] + wz[1] * r1[x]) + (wz[2] * r2[x] + wz[3] * r3[x]);
            const float lo = static_cast<float>(g - rad);
            const float hi = static_cast<float>(g + rad);
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, &lo, 4); std::memcpy(&b1, &hi, 4);
            if (std::isfinite(lo) && b0 == b1 && lo != 0.0f) dst[x] = lo;
            else dst[x] = replay_asvol_voxel(cache, inputs[t], x, y, z, cx, cy);
          }
        }
      }
    }
  }
  return true;
}

// Fused 1-OMP-region SetDefField across all 3 axes (zero v0/v1/v2 copies, direct write to df_ptr!).
inline bool set_def_field_3axis_v22(const std::vector<std::shared_ptr<BASISFIELD::basisfield>>& fields,
                                    const NEWIMAGE::volume4D<float>& vfield,
                                    float* df_ptr) {
  if (!asvol_v22_enabled() || !df_ptr || std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__) || defined(__x86_64__)
  if ((_mm_getcsr() & 0xe040u) != 0u) return false;
#endif
  Sparse4Plan p(fields);
  if (!p.ok) return false;
  if (vfield.tsize() < 3 || vfield.xsize() != p.n[0] || vfield.ysize() != p.n[1] || vfield.zsize() != p.n[2]) {
    return false;
  }
  for (int t = 0; t < 3; ++t) {
    const auto* s = dynamic_cast<const BASISFIELD::splinefield*>(fields[t].get());
    if (!s || s->Vxs_x() != vfield.xdim() || s->Vxs_y() != vfield.ydim() || s->Vxs_z() != vfield.zdim()) {
      return false;
    }
  }

  static Sparse4Ws ws;
  ws.ensure_fit(p.n, p.c);
  const float* const vf_p = vfield.fbegin();
  double* const fy_p = ws.fit_y.data();
  double* const fz_p = ws.fit_z.data();
  double* const fx_p = ws.fit_x.data();

  const double* const m0 = p.axes[0]->fit_colmajor.data();
  const double* const m1 = p.axes[1]->fit_colmajor.data();
  const double* const m2 = p.axes[2]->fit_colmajor.data();
  const int n0 = p.n[0], n1 = p.n[1], n2 = p.n[2];
  const int c0 = p.c[0], c1 = p.c[1], c2 = p.c[2];

  // Single fused OpenMP parallel region for ALL 3 axes (t=0..2) across X-fit -> Y-fit -> Z-fit!
  #pragma omp parallel
  {
    double line[512], res[512];

    // X-fit: 3 * n1 * n2 lines (stride 1, k=n0 -> m=c0)
    const int x_lines = 3 * n1 * n2;
    #pragma omp for schedule(static)
    for (int idx = 0; idx < x_lines; ++idx) {
      const float* start = vf_p + static_cast<size_t>(idx) * n0;
      for (int j = 0; j < n0; ++j) line[j] = static_cast<double>(start[j]);
      cblas_dgemv(CblasColMajor, CblasNoTrans, c0, n0, 1.0, m0, c0, line, 1, 0.0, res, 1);
      std::memcpy(fy_p + static_cast<size_t>(idx) * c0, res, static_cast<size_t>(c0) * sizeof(double));
    }

    // Y-fit: 3 * n2 planes x c0 cols (stride c0, k=n1 -> m=c1)
    const int y_lines = 3 * n2 * c0;
    #pragma omp for schedule(static)
    for (int idx = 0; idx < y_lines; ++idx) {
      const int col = idx % c0, plane = idx / c0;
      const double* start = fy_p + static_cast<size_t>(plane) * c0 * n1 + col;
      for (int j = 0; j < n1; ++j) line[j] = start[static_cast<size_t>(j) * c0];
      cblas_dgemv(CblasColMajor, CblasNoTrans, c1, n1, 1.0, m1, c1, line, 1, 0.0, res, 1);
      double* dest = fz_p + static_cast<size_t>(plane) * c0 * c1 + col;
      for (int j = 0; j < c1; ++j) dest[static_cast<size_t>(j) * c0] = res[j];
    }

    // Z-fit: 3 planes x (c0*c1) cols (stride c0*c1, k=n2 -> m=c2)
    const int stride_z = c0 * c1;
    const int z_lines = 3 * stride_z;
    #pragma omp for schedule(static)
    for (int idx = 0; idx < z_lines; ++idx) {
      const int col = idx % stride_z, plane = idx / stride_z;
      const double* start = fz_p + static_cast<size_t>(plane) * stride_z * n2 + col;
      for (int j = 0; j < n2; ++j) line[j] = start[static_cast<size_t>(j) * stride_z];
      cblas_dgemv(CblasColMajor, CblasNoTrans, c2, n2, 1.0, m2, c2, line, 1, 0.0, res, 1);
      double* dest = fx_p + static_cast<size_t>(plane) * stride_z * c2 + col;
      for (int j = 0; j < c2; ++j) dest[static_cast<size_t>(j) * stride_z] = res[j];
    }
  }

  const int nc = c0 * c1 * c2;
  NEWMAT::ColumnVector subp[3];
  for (int t = 0; t < 3; ++t) {
    subp[t].ReSize(nc);
    std::memcpy(subp[t].Store(), fx_p + static_cast<size_t>(t) * nc, static_cast<size_t>(nc) * sizeof(double));
    fields[t]->SetCoef(subp[t]);
  }
  if (!guarded_as_volume_3axis_direct_v22(fields, subp, df_ptr)) {
    const size_t ni = static_cast<size_t>(n0) * n1 * n2;
    NEWIMAGE::volume<float> outv[3];
    for (int t = 0; t < 3; ++t) {
      outv[t].reinitialize(n0, n1, n2);
      outv[t].setdims(vfield.xdim(), vfield.ydim(), vfield.zdim());
    }
    if (!direct_hessian::as_volume_3axis(fields, subp, outv)) {
      #pragma omp parallel for schedule(static)
      for (int t = 0; t < 3; ++t) fields[t]->AsVolume(outv[t]);
    }
    for (int t = 0; t < 3; ++t) {
      std::memcpy(df_ptr + static_cast<size_t>(t) * ni, outv[t].fbegin(), ni * sizeof(float));
    }
  }
  return true;
}

}  // namespace asvol22
