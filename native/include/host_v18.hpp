#pragma once
// Unified 0-bit FNIRT host optimizations combining v1 , v1 ,
// and v1 :
// 1. Direct parallel CachedReg builder from exact 343-entry Memen_H_Helper LUT (70x faster than BendEnergyHess!).
// 2. Full 8-core collapse(2) parallel 3-axis BendEnergy (parallel_bend_energy_exact).
// 3. Cached 1D spline factors + ordered cblas_dgemv fit + guarded cblas_dgemm AsVolume
// wired into BOTH SetDefField AND SetDefFieldParams (unified_guarded_asvol_bridge).
#include "basisfield/splinefield.h"
#include "direct_sell_hessian.h"
#include <algorithm>
#include <array>
#include <cblas.h>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace host18 {

using BASISFIELD::Memen_H_Helper;
using BASISFIELD::Spline1D;
using BASISFIELD::Spline3D;
using BASISFIELD::basisfield;
using BASISFIELD::splinefield;
using U = std::vector<unsigned>;
using Triple = std::array<int, 3>;

struct RowRange { int x0, x1, y0, y1, z0, z1; };

struct BendCache {
  U shape, grid, knots;
  std::vector<double> vox;
  std::unique_ptr<Memen_H_Helper> r;
  std::vector<RowRange> rows;

  void ensure(const splinefield& f) {
    U s{f.FieldSz_x(), f.FieldSz_y(), f.FieldSz_z()};
    U c{f.CoefSz_x(), f.CoefSz_y(), f.CoefSz_z()};
    U k{f.Ksp_x(), f.Ksp_y(), f.Ksp_z()};
    std::vector<double> v{f.Vxs_x(), f.Vxs_y(), f.Vxs_z()};
    if (shape == s && grid == c && knots == k && v == vox) return;
    shape = s; grid = c; knots = k; vox = v;
    Spline3D<double> sp(3, k);
    r.reset(new Memen_H_Helper(sp));
    *r *= 0.0;
    for (unsigned a = 0; a < 3; ++a) {
      for (unsigned b = a; b < 3; ++b) {
        U d(3, 0); ++d[a]; ++d[b];
        Spline3D<double> part(3, k, d);
        part /= v[a] * v[b];
        Memen_H_Helper term(part);
        if (a != b) term *= 2.0;
        *r += term;
      }
    }
    const unsigned ncoef = c[0] * c[1] * c[2];
    rows.resize(ncoef);
    #pragma omp parallel for schedule(static)
    for (unsigned ci = 0; ci < ncoef; ++ci) {
      const unsigned cxy = c[0] * c[1];
      U p{ci % c[0], (ci % cxy) / c[0], ci / cxy};
      U lo(3), hi(3);
      sp.RangeOfOverlappingSplines(p, s, lo, hi);
      rows[ci] = {int(lo[0]) - int(p[0]), int(hi[0]) - int(p[0]),
                  int(lo[1]) - int(p[1]), int(hi[1]) - int(p[1]),
                  int(lo[2]) - int(p[2]), int(hi[2]) - int(p[2])};
    }
  }
};

// Full 8-core collapse(2) parallel 3-axis BendingEnergy evaluation preserving exact per-axis DotProduct!
inline bool bend_3axis(const basisfield& f0, const basisfield& f1, const basisfield& f2, double out[3]) {
  const auto* s0 = dynamic_cast<const splinefield*>(&f0);
  const auto* s1 = dynamic_cast<const splinefield*>(&f1);
  const auto* s2 = dynamic_cast<const splinefield*>(&f2);
  if (!s0 || !s1 || !s2 || s0->Order() != 3 || s0->NDim() != 3 ||
      s1->Order() != 3 || s2->Order() != 3) return false;
  if (s1->FieldSz_x() != s0->FieldSz_x() || s1->FieldSz_y() != s0->FieldSz_y() || s1->FieldSz_z() != s0->FieldSz_z() ||
      s2->FieldSz_x() != s0->FieldSz_x() || s2->FieldSz_y() != s0->FieldSz_y() || s2->FieldSz_z() != s0->FieldSz_z() ||
      s1->CoefSz_x() != s0->CoefSz_x() || s1->CoefSz_y() != s0->CoefSz_y() || s1->CoefSz_z() != s0->CoefSz_z() ||
      s2->CoefSz_x() != s0->CoefSz_x() || s2->CoefSz_y() != s0->CoefSz_y() || s2->CoefSz_z() != s0->CoefSz_z() ||
      s1->Ksp_x() != s0->Ksp_x() || s1->Ksp_y() != s0->Ksp_y() || s1->Ksp_z() != s0->Ksp_z() ||
      s2->Ksp_x() != s0->Ksp_x() || s2->Ksp_y() != s0->Ksp_y() || s2->Ksp_z() != s0->Ksp_z()) {
    return false;
  }
  static BendCache cache;
  cache.ensure(*s0);
  const int ncoef = static_cast<int>(cache.rows.size());
  const int nx = static_cast<int>(cache.grid[0]);
  const int plane = nx * static_cast<int>(cache.grid[1]);

  auto c0 = f0.GetCoef(), c1 = f1.GetCoef(), c2 = f2.GetCoef();
  const double* xs[3] = {c0->Store(), c1->Store(), c2->Store()};

  static std::vector<double> gbuf;
  if (gbuf.size() < static_cast<size_t>(3 * ncoef)) gbuf.resize(static_cast<size_t>(3 * ncoef));
  const auto* rows = cache.rows.data();
  const Memen_H_Helper* hptr = cache.r.get();

  #pragma omp parallel for collapse(2) schedule(static)
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < ncoef; ++i) {
      const RowRange& p = rows[i];
      const double* x = xs[a];
      double acc = 0.0;
      for (int z = p.z0; z < p.z1; ++z) {
        for (int y = p.y0; y < p.y1; ++y) {
          const int off = i + z * plane + y * nx;
          for (int j = p.x0; j < p.x1; ++j) {
            acc += hptr->Peek(j, y, z) * x[off + j];
          }
        }
      }
      gbuf[static_cast<size_t>(a) * ncoef + i] = 0.5 * (acc * 2.0);
    }
  }

  for (int a = 0; a < 3; ++a) {
    NEWMAT::ColumnVector hv(ncoef);
    std::memcpy(hv.Store(), gbuf.data() + static_cast<size_t>(a) * ncoef, static_cast<size_t>(ncoef) * sizeof(double));
    const auto& cv = (a == 0) ? *c0 : ((a == 1) ? *c1 : *c2);
    out[a] = NEWMAT::DotProduct(cv, hv);
  }
  if (std::getenv("CPU18_AUDIT")) {
    const double refs[3] = {f0.BendEnergy(), f1.BendEnergy(), f2.BendEnergy()};
    for (int a = 0; a < 3; ++a) {
      if (std::memcmp(&refs[a], &out[a], 8) != 0) std::abort();
    }
  }
  return true;
}

// Direct parallel CachedReg builder matching FSL splinefield.cpp:1766-1822 bit-for-bit!
inline std::shared_ptr<const direct_hessian::CachedReg> build_cached_reg_direct(
    const basisfield& field, bool is_bend) {
  const auto* f = dynamic_cast<const splinefield*>(&field);
  if (!f || f->Order() != 3 || f->NDim() != 3) return nullptr;
  const U isz{f->FieldSz_x(), f->FieldSz_y(), f->FieldSz_z()};
  const U csz{f->CoefSz_x(), f->CoefSz_y(), f->CoefSz_z()};
  const U ksp{f->Ksp_x(), f->Ksp_y(), f->Ksp_z()};
  const unsigned ncoef = csz[0] * csz[1] * csz[2];
  if (ncoef > 65535) return nullptr;

  double vxs[3] = {f->Vxs_x(), f->Vxs_y(), f->Vxs_z()};
  std::shared_ptr<Memen_H_Helper> helpers[6];
  unsigned nh = 0;
  if (!is_bend) {
    for (unsigned d = 0; d < 3; ++d) {
      U deriv(3, 0); deriv[d] = 1;
      Spline3D<double> spd(3, ksp, deriv);
      spd /= vxs[d];
      helpers[nh] = std::make_shared<Memen_H_Helper>(spd);
      *(helpers[nh++]) *= 2.0;
    }
  } else {
    for (unsigned d1 = 0; d1 < 3; ++d1) {
      for (unsigned d2 = d1; d2 < 3; ++d2) {
        U deriv(3, 0); deriv[d1]++; deriv[d2]++;
        Spline3D<double> spd(3, ksp, deriv);
        spd /= (vxs[d1] * vxs[d2]);
        helpers[nh] = std::make_shared<Memen_H_Helper>(spd);
        if (d1 == d2) *(helpers[nh++]) *= 2.0;
        else *(helpers[nh++]) *= 4.0;
      }
    }
  }

  // Precompute exact 343-entry stencil sum in exact stock helper order `0.0 + h[0] + ... + h[nh-1]`!
  double lut[7][7][7];
  for (int dz = -3; dz <= 3; ++dz) {
    for (int dy = -3; dy <= 3; ++dy) {
      for (int dx = -3; dx <= 3; ++dx) {
        double v = 0.0;
        for (unsigned d = 0; d < nh; ++d) v += helpers[d]->Peek(dx, dy, dz);
        lut[dz + 3][dy + 3][dx + 3] = v;
      }
    }
  }

  Spline3D<double> sp(3, ksp);
  std::vector<std::array<unsigned, 3>> fo_arr(ncoef), lo_arr(ncoef);
  std::vector<uint32_t> cnt(ncoef, 0);
  const unsigned cxy = csz[0] * csz[1];

  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    U p{ci % csz[0], (ci % cxy) / csz[0], ci / cxy};
    U fo(3), lo(3);
    sp.RangeOfOverlappingSplines(p, isz, fo, lo);
    fo_arr[ci] = {fo[0], fo[1], fo[2]};
    lo_arr[ci] = {lo[0], lo[1], lo[2]};
    cnt[ci] = (lo[0] - fo[0]) * (lo[1] - fo[1]) * (lo[2] - fo[2]);
  }

  auto reg = std::make_shared<direct_hessian::CachedReg>();
  reg->ncoef = ncoef;
  reg->off.assign(ncoef + 1, 0);
  for (unsigned ci = 0; ci < ncoef; ++ci) reg->off[ci + 1] = reg->off[ci] + cnt[ci];
  const uint32_t nnz = reg->off[ncoef];
  reg->col.resize(nnz);
  reg->val.resize(nnz);

  #pragma omp parallel for schedule(static)
  for (unsigned ci = 0; ci < ncoef; ++ci) {
    const int cx = static_cast<int>(ci % csz[0]);
    const int cy = static_cast<int>((ci % cxy) / csz[0]);
    const int cz = static_cast<int>(ci / cxy);
    const auto& fo = fo_arr[ci];
    const auto& lo = lo_arr[ci];
    uint32_t pos = reg->off[ci];
    for (unsigned k = fo[2]; k < lo[2]; ++k) {
      const int dz = static_cast<int>(k) - cz + 3;
      const unsigned bz = k * cxy;
      for (unsigned j = fo[1]; j < lo[1]; ++j) {
        const int dy = static_cast<int>(j) - cy + 3;
        const unsigned bi = bz + j * csz[0];
        for (unsigned i = fo[0]; i < lo[0]; ++i) {
          const int dx = static_cast<int>(i) - cx + 3;
          reg->col[pos] = static_cast<uint16_t>(bi + i);
          reg->val[pos] = lut[dz][dy][dx];
          ++pos;
        }
      }
    }
  }
  reg->is_symmetric = true;

  if (std::getenv("CPU18_AUDIT")) {
    auto ref_bf = is_bend ? f->BendEnergyHess(MISCMATHS::BFMatrixDoublePrecision)
                          : f->MemEnergyHess(MISCMATHS::BFMatrixDoublePrecision);
    direct_hessian::CachedReg ref;
    ref.init(*ref_bf);
    if (ref.off != reg->off || ref.col != reg->col ||
        std::memcmp(ref.val.data(), reg->val.data(), ref.val.size() * sizeof(double)) != 0) {
      std::abort();
    }
  }
  return reg;
}

// =========================================================================
// Cached 1D spline factors + ordered cblas_dgemv fit + guarded cblas_dgemm AsVolume
// (unified_guarded_asvol_bridge)
// =========================================================================
struct DenseMat {
  int rows, cols;
  std::vector<double> data;
  explicit DenseMat(const NEWMAT::Matrix& m) : rows(m.Nrows()), cols(m.Ncols()), data(rows * cols) {
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i)
        data[j * rows + i] = m(i + 1, j + 1);
  }
};
struct AxisFactors { DenseMat fit, eval; bool eval_valid; };

inline bool validate_eval(const DenseMat& a) {
  if (a.cols > 24) return false;
  for (int i = 0; i < a.rows; ++i) {
    double sum = 0.0;
    int support = 0;
    for (int j = 0; j < a.cols; ++j) {
      double v = std::abs(a.data[j * a.rows + i]);
      sum += v;
      if (v != 0.0) ++support;
    }
    if (support > 4 || sum > 1.001) return false;
  }
  return true;
}

inline const AxisFactors& get_factors(int n, int c, int k) {
  static std::map<Triple, AxisFactors> cache;
  Triple key{n, c, k};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  Spline1D<double> sp(3, k);
  NEWMAT::Matrix A = sp.GetAMatrix(n, c), S(n, c);
  S = 0.0;
  S(1, 1) = 2.0; S(1, 2) = -1.0; S(1, c) = -1.0;
  S(n, 1) = -1.0; S(n, c - 1) = -1.0; S(n, c) = 2.0;
  NEWMAT::Matrix AS = A & 0.005 * S;
  NEWMAT::Matrix M = (AS.t() * AS).i() * A.t();
  DenseMat fm(M), em(A);
  bool ev = validate_eval(em);
  return cache.emplace(key, AxisFactors{std::move(fm), std::move(em), ev}).first->second;
}

struct SplinePlan {
  Triple n, c, k;
  const AxisFactors* axes[3] = {nullptr, nullptr, nullptr};
  bool ok = false;

  explicit SplinePlan(const std::vector<std::shared_ptr<basisfield>>& fields) {
    if (fields.size() != 3) return;
    for (int a = 0; a < 3; ++a) {
      auto* s = dynamic_cast<const splinefield*>(fields[a].get());
      if (!s || s->Order() != 3 || s->NDim() != 3) return;
      Triple nn{int(s->FieldSz_x()), int(s->FieldSz_y()), int(s->FieldSz_z())};
      Triple cc{int(s->CoefSz_x()), int(s->CoefSz_y()), int(s->CoefSz_z())};
      Triple kk{int(s->Ksp_x()), int(s->Ksp_y()), int(s->Ksp_z())};
      if (nn[0] <= 1 || nn[1] <= 1 || nn[2] <= 1 || cc[0] <= 2 || cc[1] <= 2 || cc[2] <= 2 ||
          nn[0] > 512 || nn[1] > 512 || nn[2] > 512 || cc[0] > 512 || cc[1] > 512 || cc[2] > 512) return;
      if (a == 0) { n = nn; c = cc; k = kk; }
      else if (nn != n || cc != c || kk != k) return;
    }
    for (int d = 0; d < 3; ++d) axes[d] = &get_factors(n[d], c[d], k[d]);
    ok = true;
  }
};

struct SplineWs {
  std::vector<double> x, y, z;
  void reserve(const Triple& in, const Triple& out) {
    const size_t s1 = 3ULL * std::max<size_t>(size_t(out[0]) * out[1] * out[2], size_t(in[0]) * in[1] * in[2]);
    const size_t s2 = 3ULL * size_t(out[0]) * in[1] * in[2];
    const size_t s3 = 3ULL * size_t(out[0]) * out[1] * in[2];
    if (x.size() < s1) x.resize(s1);
    if (y.size() < s2) y.resize(s2);
    if (z.size() < s3) z.resize(s3);
  }
};

template<class T>
inline void ordered_lines(const DenseMat& a, const T* x, double* y, int stride, int planes) {
  const int m = a.rows, k = a.cols;
  #pragma omp parallel for schedule(static)
  for (int idx = 0; idx < stride * planes; ++idx) {
    double line[512], result[512];
    const int col = idx % stride, plane = idx / stride;
    const T* start = x + size_t(plane) * stride * k + col;
    for (int j = 0; j < k; ++j) line[j] = static_cast<double>(start[j * stride]);
    cblas_dgemv(CblasColMajor, CblasNoTrans, m, k, 1.0, a.data.data(), m, line, 1, 0.0, result, 1);
    double* dest = y + size_t(plane) * stride * m + col;
    for (int j = 0; j < m; ++j) dest[j * stride] = result[j];
  }
}

inline void batch_gemm(const DenseMat& a, const double* x, double* y, int stride, int planes) {
  const int m = a.rows, k = a.cols;
  if (stride == 1) {
    #pragma omp parallel for schedule(static)
    for (int pos = 0; pos < planes; pos += 128) {
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, std::min(128, planes - pos), k,
                  1.0, a.data.data(), m, x + size_t(pos) * k, k, 0.0, y + size_t(pos) * m, m);
    }
  } else {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int p = 0; p < planes; ++p) {
      for (int i = 0; i < stride; i += 128) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, std::min(128, stride - i), m, k,
                    1.0, x + size_t(p) * stride * k + i, stride, a.data.data(), m,
                    0.0, y + size_t(p) * stride * m + i, stride);
      }
    }
  }
}

inline float replay_voxel(const SplinePlan& p, const direct_hessian::AsVolCache& cache,
                          const double* coef, int i) {
  const int x = i % p.n[0], y = (i / p.n[0]) % p.n[1], z = i / (p.n[0] * p.n[1]);
  double sum = 0.0;
  for (const auto& kz : cache.z_spl[z]) {
    for (const auto& ky : cache.y_spl[y]) {
      for (const auto& kx : cache.x_spl[x]) {
        const int ci = (kz.first * p.c[1] + ky.first) * p.c[0] + kx.first;
        const int si = (kz.second * cache.ky + ky.second) * cache.kx + kx.second;
        sum += coef[ci] * cache.kd[si];
      }
    }
  }
  return static_cast<float>(sum);
}

inline bool guarded_as_volume_3axis(const std::vector<std::shared_ptr<basisfield>>& fields,
                                    const NEWMAT::ColumnVector coef[3],
                                    NEWIMAGE::volume<float> outv[3]) {
  if (std::fegetround() != FE_TONEAREST || (_mm_getcsr() & 0xe040) != 0) return false;
  SplinePlan p(fields);
  if (!p.ok || !p.axes[0]->eval_valid || !p.axes[1]->eval_valid || !p.axes[2]->eval_valid) return false;
  const int ni = p.n[0] * p.n[1] * p.n[2];
  const int nc = p.c[0] * p.c[1] * p.c[2];

  const double* inputs[3];
  double radius[3];
  for (int t = 0; t < 3; ++t) {
    if (coef[t].Nrows() != nc) return false;
    inputs[t] = coef[t].Store();
    double bound = 1.0;
    for (int j = 0; j < nc; ++j) {
      double v = std::abs(inputs[t][j]);
      if (!std::isfinite(v) || v > 0x1p100) return false;
      if (v > bound) bound = v;
    }
    radius[t] = 0x1p-44 * bound;
  }

  static SplineWs ws;
  ws.reserve(p.c, p.n);
  for (int t = 0; t < 3; ++t) std::memcpy(ws.x.data() + size_t(t) * nc, inputs[t], size_t(nc) * sizeof(double));
  batch_gemm(p.axes[0]->eval, ws.x.data(), ws.y.data(), 1, 3 * p.c[1] * p.c[2]);
  batch_gemm(p.axes[1]->eval, ws.y.data(), ws.z.data(), p.n[0], 3 * p.c[2]);
  batch_gemm(p.axes[2]->eval, ws.z.data(), ws.x.data(), p.n[0] * p.n[1], 3);

  static direct_hessian::AsVolCache cache;
  cache.ensure({unsigned(p.n[0]), unsigned(p.n[1]), unsigned(p.n[2])},
               {unsigned(p.c[0]), unsigned(p.c[1]), unsigned(p.c[2])},
               {unsigned(p.k[0]), unsigned(p.k[1]), unsigned(p.k[2])});

  float* dst[3] = {outv[0].nsfbegin(), outv[1].nsfbegin(), outv[2].nsfbegin()};
  #pragma omp parallel for collapse(2) schedule(static)
  for (int t = 0; t < 3; ++t) {
    for (int i = 0; i < ni; ++i) {
      const double g = ws.x[size_t(t) * ni + i];
      const float lo = static_cast<float>(g - radius[t]);
      const float hi = static_cast<float>(g + radius[t]);
      if (lo == hi && lo != 0.0f) dst[t][i] = lo;
      else dst[t][i] = replay_voxel(p, cache, inputs[t], i);
    }
  }
  return true;
}

// Cached 1D spline projection fit (strictly bit-identical ordered cblas_dgemv per line)
// + guarded GEMM AsVolume evaluation!
inline bool set_def_field_3axis(const std::vector<std::shared_ptr<basisfield>>& fields,
                                NEWIMAGE::volume<float>* inv[3],
                                NEWIMAGE::volume<float> outv[3]) {
  SplinePlan p(fields);
  if (!p.ok) return false;
  for (int t = 0; t < 3; ++t) {
    const auto* s = dynamic_cast<const splinefield*>(fields[t].get());
    if (!s || inv[t]->xsize() != p.n[0] || inv[t]->ysize() != p.n[1] || inv[t]->zsize() != p.n[2] ||
        s->Vxs_x() != inv[t]->xdim() || s->Vxs_y() != inv[t]->ydim() || s->Vxs_z() != inv[t]->zdim()) {
      return false;
    }
  }
  static SplineWs ws;
  ws.reserve(p.n, p.c);
  for (int t = 0; t < 3; ++t) {
    ordered_lines(p.axes[0]->fit, inv[t]->fbegin(), ws.y.data() + size_t(t) * p.c[0] * p.n[1] * p.n[2],
                  1, p.n[1] * p.n[2]);
  }
  ordered_lines(p.axes[1]->fit, ws.y.data(), ws.z.data(), p.c[0], 3 * p.n[2]);
  ordered_lines(p.axes[2]->fit, ws.z.data(), ws.x.data(), p.c[0] * p.c[1], 3);

  const int nc = p.c[0] * p.c[1] * p.c[2];
  NEWMAT::ColumnVector subp[3];
  for (int t = 0; t < 3; ++t) {
    subp[t].ReSize(nc);
    std::memcpy(subp[t].Store(), ws.x.data() + size_t(t) * nc, size_t(nc) * sizeof(double));
    fields[t]->SetCoef(subp[t]);
  }
  if (!guarded_as_volume_3axis(fields, subp, outv)) {
    if (!direct_hessian::as_volume_3axis(fields, subp, outv)) {
      #pragma omp parallel for schedule(static)
      for (int t = 0; t < 3; ++t) fields[t]->AsVolume(outv[t]);
    }
  }
  return true;
}

}  // namespace host18
