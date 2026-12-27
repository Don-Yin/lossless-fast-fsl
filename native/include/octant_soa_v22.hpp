#pragma once
// Shared DirectTag and voxel-row-streaming Jte fallback.
namespace direct_hessian {

struct DirectTag {};

// ---------------------------------------------------------------------------
// 3. Zero-Copy Voxel-Row-Streaming Jte V22 with optional fused diff_out = obj - sref!
// ---------------------------------------------------------------------------
inline bool fused_jte_3axis_stream_v22(const BASISFIELD::basisfield& field,
                                       const NEWIMAGE::volume4D<float>& partial,
                                       const NEWIMAGE::volume<float>& other_a,
                                       const NEWIMAGE::volume<float>* other_b_sub,
                                       const NEWIMAGE::volume<char>& mask,
                                       NEWMAT::ColumnVector out[3],
                                       float* diff_out = nullptr) {
  const auto* spline = dynamic_cast<const BASISFIELD::splinefield*>(&field);
  if (!spline || spline->Order() != 3 || spline->NDim() != 3) return false;
  const unsigned ix_sz = field.FieldSz_x(), iy_sz = field.FieldSz_y(), iz_sz = field.FieldSz_z();
  const unsigned cx_sz = field.CoefSz_x(), cy_sz = field.CoefSz_y(), cz_sz = field.CoefSz_z();
  if (ix_sz > 65535u || cx_sz > 65535u) return false;
  const auto match_v = [&](const auto& v) {
    return static_cast<unsigned>(v.xsize()) == ix_sz &&
           static_cast<unsigned>(v.ysize()) == iy_sz &&
           static_cast<unsigned>(v.zsize()) == iz_sz;
  };
  if (partial.tsize() < 3 || !match_v(partial) || !match_v(other_a) || !match_v(mask) ||
      (other_b_sub && !match_v(*other_b_sub))) return false;

  const unsigned cxy = cx_sz * cy_sz;
  const unsigned ncoef = cxy * cz_sz;
  const size_t nv = size_t(ix_sz) * iy_sz * iz_sz;

  static JteWorkspaceV21 ws;
  ws.ensure({ix_sz, iy_sz, iz_sz}, {cx_sz, cy_sz, cz_sz},
            {spline->Ksp_x(), spline->Ksp_y(), spline->Ksp_z()}, spline->Order());
  if (ws.kx > 65535u) return false;

  struct XSplInc { uint8_t cnt; uint16_t cx[4]; uint16_t sx[4]; };
  static std::vector<unsigned> xinc_isz, xinc_csz, xinc_ksp;
  static std::vector<XSplInc> xinc;
  static bool xinc_ok = false;
  if (xinc_isz != ws.isz || xinc_csz != ws.csz || xinc_ksp != ws.ksp || xinc.size() != ix_sz) {
    xinc_isz = ws.isz; xinc_csz = ws.csz; xinc_ksp = ws.ksp;
    xinc.assign(ix_sz, {0, {0,0,0,0}, {0,0,0,0}});
    xinc_ok = true;
    for (unsigned cx = 0; cx < cx_sz && xinc_ok; ++cx) {
      const auto& g = ws.geom[cx];
      for (unsigned ix = g.first[0], sx = g.offset[0]; ix < g.last[0]; ++ix, ++sx) {
        auto& e = xinc[ix];
        if (e.cnt >= 4) { xinc_ok = false; break; }
        e.cx[e.cnt] = static_cast<uint16_t>(cx);
        e.sx[e.cnt] = static_cast<uint16_t>(sx);
        ++e.cnt;
      }
    }
  }
  if (!xinc_ok) return false;

  float* w0 = ws.w0.data();
  float* w1 = ws.w1.data();
  float* w2 = ws.w2.data();
  uint16_t* row_lo = ws.row_lo.data();
  uint16_t* row_hi = ws.row_hi.data();
  const float* p0 = partial.fbegin();
  const float* p1 = p0 + nv;
  const float* p2 = p0 + 2 * nv;
  const float* pa = other_a.fbegin();
  const float* pb = other_b_sub ? other_b_sub->fbegin() : nullptr;
  const char* pm = mask.fbegin();
  const bool exact_zero_skip = (std::fegetround() == FE_TONEAREST);

  #pragma omp parallel for collapse(2) schedule(static)
  for (unsigned iz = 0; iz < iz_sz; ++iz) {
    for (unsigned iy = 0; iy < iy_sz; ++iy) {
      const size_t ridx = size_t(iz) * iy_sz + iy;
      const size_t ib = ridx * ix_sz;
      unsigned lo = ix_sz, hi = 0;
      for (unsigned ix = 0; ix < ix_sz; ++ix) {
        const size_t i = ib + ix;
        const float mv = float(pm[i]);
        const float ov = pb ? (pa[i] - pb[i]) : pa[i];
        if (diff_out) diff_out[i] = ov;
        const float v0 = (mv * p0[i]) * ov;
        const float v1 = (mv * p1[i]) * ov;
        const float v2 = (mv * p2[i]) * ov;
        w0[i] = v0; w1[i] = v1; w2[i] = v2;
        if (v0 != 0.0f || v1 != 0.0f || v2 != 0.0f) {
          if (ix < lo) lo = ix;
          hi = ix + 1;
        }
      }
      row_lo[ridx] = static_cast<uint16_t>(lo);
      row_hi[ridx] = static_cast<uint16_t>(hi);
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

  #pragma omp parallel
  {
    std::vector<double> a0(cx_sz), a1(cx_sz), a2(cx_sz);
    #pragma omp for collapse(2) schedule(dynamic, 4)
    for (unsigned cz = 0; cz < cz_sz; ++cz) {
      for (unsigned cy = 0; cy < cy_sz; ++cy) {
        const unsigned base_ci = cz * cxy + cy * cx_sz;
        const auto& g0 = geom[base_ci];
        std::fill_n(a0.data(), cx_sz, 0.0);
        std::fill_n(a1.data(), cx_sz, 0.0);
        std::fill_n(a2.data(), cx_sz, 0.0);

        for (unsigned iz = g0.first[2], sz = g0.offset[2]; iz < g0.last[2]; ++iz, ++sz) {
          for (unsigned iy = g0.first[1], sy = g0.offset[1]; iy < g0.last[1]; ++iy, ++sy) {
            const size_t ridx = size_t(iz) * iy_sz + iy;
            const unsigned rlo = exact_zero_skip ? static_cast<unsigned>(row_lo[ridx]) : 0u;
            const unsigned rhi = exact_zero_skip ? static_cast<unsigned>(row_hi[ridx]) : ix_sz;
            if (rlo >= rhi) continue;
            const size_t ib = ridx * ix_sz;
            const double* sk = sp_kd + (sz * ky + sy) * kx;
            const float* rw0 = w0 + ib;
            const float* rw1 = w1 + ib;
            const float* rw2 = w2 + ib;

            for (unsigned ix = rlo; ix < rhi; ++ix) {
              const float f0 = rw0[ix], f1 = rw1[ix], f2 = rw2[ix];
              if (exact_zero_skip && f0 == 0.0f && f1 == 0.0f && f2 == 0.0f) continue;
              const auto& xi = xinc[ix];
              const double v0 = double(f0), v1 = double(f1), v2 = double(f2);
#if defined(__AVX2__)
              if (xi.cnt == 4 && xi.cx[3] == xi.cx[0] + 3) {
                const unsigned c0_i = xi.cx[0];
                const __m256d vs = _mm256_setr_pd(sk[xi.sx[0]], sk[xi.sx[1]], sk[xi.sx[2]], sk[xi.sx[3]]);
                _mm256_storeu_pd(a0.data() + c0_i, _mm256_add_pd(_mm256_loadu_pd(a0.data() + c0_i), _mm256_mul_pd(_mm256_set1_pd(v0), vs)));
                _mm256_storeu_pd(a1.data() + c0_i, _mm256_add_pd(_mm256_loadu_pd(a1.data() + c0_i), _mm256_mul_pd(_mm256_set1_pd(v1), vs)));
                _mm256_storeu_pd(a2.data() + c0_i, _mm256_add_pd(_mm256_loadu_pd(a2.data() + c0_i), _mm256_mul_pd(_mm256_set1_pd(v2), vs)));
                continue;
              }
#endif
              for (uint8_t k = 0; k < xi.cnt; ++k) {
                const unsigned ci_x = xi.cx[k];
                const double sv = sk[xi.sx[k]];
                a0[ci_x] += v0 * sv;
                a1[ci_x] += v1 * sv;
                a2[ci_x] += v2 * sv;
              }
            }
          }
        }
        for (unsigned cx = 0; cx < cx_sz; ++cx) {
          d0[base_ci + cx] = a0[cx];
          d1[base_ci + cx] = a1[cx];
          d2[base_ci + cx] = a2[cx];
        }
      }
    }
  }
  return true;
}

}  // namespace direct_hessian
