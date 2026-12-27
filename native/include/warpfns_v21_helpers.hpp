#pragma once
// Wave 4 Sub-8s 0-bit warpfns helpers (-fno-fast-math -ffp-contract=off):
// 1. 16-wide AVX-512 tetrahedral Jacobian check (warpfns_avx512_jac8_eq_scalar).
// 2. Parallel 3-axis exact mean + fused OpenMP scale+add eliminating constrain_topology dark time.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace warpfns21 {

#if defined(__AVX512F__)
static inline __m512 det3_16(__m512 ax, __m512 ay, __m512 az,
                             __m512 bx, __m512 by, __m512 bz,
                             __m512 cx, __m512 cy, __m512 cz,
                             __m512 vscale) {
  const __m512 t0 = _mm512_mul_ps(ax, _mm512_sub_ps(_mm512_mul_ps(by, cz), _mm512_mul_ps(cy, bz)));
  const __m512 t1 = _mm512_mul_ps(bx, _mm512_sub_ps(_mm512_mul_ps(ay, cz), _mm512_mul_ps(cy, az)));
  const __m512 t2 = _mm512_mul_ps(cx, _mm512_sub_ps(_mm512_mul_ps(ay, bz), _mm512_mul_ps(by, az)));
  return _mm512_mul_ps(_mm512_add_ps(_mm512_sub_ps(t0, t1), t2), vscale);
}

template <typename JacViolT>
static inline void jac_row_avx512(
    int x_end, int y, int z, int64_t row0, int nx, int64_t plane,
    const float* w0, const float* w1, const float* w2,
    float volscale, float minJ, float maxJ,
    double& g_min, double& g_max, long long& g_lo, long long& g_hi,
    std::vector<JacViolT>& lv, int& x_out) {
  const __m512 vs = _mm512_set1_ps(volscale);
  const __m512 vminJ = _mm512_set1_ps(minJ);
  const __m512 vmaxJ = _mm512_set1_ps(maxJ);
  __m512 v_rmin = _mm512_set1_ps(static_cast<float>(g_min));
  __m512 v_rmax = _mm512_set1_ps(static_cast<float>(g_max));

  int x = 0;
  for (; x + 16 <= x_end; x += 16) {
    const int64_t i000 = row0 + x;
    const int64_t i010 = i000 + nx;
    const int64_t i001 = i000 + plane;
    const int64_t i011 = i001 + nx;

    const __m512 wx000 = _mm512_loadu_ps(w0 + i000), wx100 = _mm512_loadu_ps(w0 + i000 + 1);
    const __m512 wx010 = _mm512_loadu_ps(w0 + i010), wx110 = _mm512_loadu_ps(w0 + i010 + 1);
    const __m512 wx001 = _mm512_loadu_ps(w0 + i001), wx101 = _mm512_loadu_ps(w0 + i001 + 1);
    const __m512 wx011 = _mm512_loadu_ps(w0 + i011), wx111 = _mm512_loadu_ps(w0 + i011 + 1);

    const __m512 wy000 = _mm512_loadu_ps(w1 + i000), wy100 = _mm512_loadu_ps(w1 + i000 + 1);
    const __m512 wy010 = _mm512_loadu_ps(w1 + i010), wy110 = _mm512_loadu_ps(w1 + i010 + 1);
    const __m512 wy001 = _mm512_loadu_ps(w1 + i001), wy101 = _mm512_loadu_ps(w1 + i001 + 1);
    const __m512 wy011 = _mm512_loadu_ps(w1 + i011), wy111 = _mm512_loadu_ps(w1 + i011 + 1);

    const __m512 wz000 = _mm512_loadu_ps(w2 + i000), wz100 = _mm512_loadu_ps(w2 + i000 + 1);
    const __m512 wz010 = _mm512_loadu_ps(w2 + i010), wz110 = _mm512_loadu_ps(w2 + i010 + 1);
    const __m512 wz001 = _mm512_loadu_ps(w2 + i001), wz101 = _mm512_loadu_ps(w2 + i001 + 1);
    const __m512 wz011 = _mm512_loadu_ps(w2 + i011), wz111 = _mm512_loadu_ps(w2 + i011 + 1);

    const __m512 dx00 = _mm512_sub_ps(wx100, wx000), dy00 = _mm512_sub_ps(wy100, wy000), dz00 = _mm512_sub_ps(wz100, wz000);
    const __m512 dx10 = _mm512_sub_ps(wx110, wx010), dy10 = _mm512_sub_ps(wy110, wy010), dz10 = _mm512_sub_ps(wz110, wz010);
    const __m512 dx01 = _mm512_sub_ps(wx101, wx001), dy01 = _mm512_sub_ps(wy101, wy001), dz01 = _mm512_sub_ps(wz101, wz001);
    const __m512 dx11 = _mm512_sub_ps(wx111, wx011), dy11 = _mm512_sub_ps(wy111, wy011), dz11 = _mm512_sub_ps(wz111, wz011);

    const __m512 ex00 = _mm512_sub_ps(wx010, wx000), ey00 = _mm512_sub_ps(wy010, wy000), ez00 = _mm512_sub_ps(wz010, wz000);
    const __m512 ex10 = _mm512_sub_ps(wx110, wx100), ey10 = _mm512_sub_ps(wy110, wy100), ez10 = _mm512_sub_ps(wz110, wz100);
    const __m512 ex01 = _mm512_sub_ps(wx011, wx001), ey01 = _mm512_sub_ps(wy011, wy001), ez01 = _mm512_sub_ps(wz011, wz001);
    const __m512 ex11 = _mm512_sub_ps(wx111, wx101), ey11 = _mm512_sub_ps(wy111, wy101), ez11 = _mm512_sub_ps(wz111, wz101);

    const __m512 fx00 = _mm512_sub_ps(wx001, wx000), fy00 = _mm512_sub_ps(wy001, wy000), fz00 = _mm512_sub_ps(wz001, wz000);
    const __m512 fx10 = _mm512_sub_ps(wx101, wx100), fy10 = _mm512_sub_ps(wy101, wy100), fz10 = _mm512_sub_ps(wz101, wz100);
    const __m512 fx01 = _mm512_sub_ps(wx011, wx010), fy01 = _mm512_sub_ps(wy011, wy010), fz01 = _mm512_sub_ps(wz011, wz010);
    const __m512 fx11 = _mm512_sub_ps(wx111, wx110), fy11 = _mm512_sub_ps(wy111, wy110), fz11 = _mm512_sub_ps(wz111, wz110);

    const __m512 J[8] = {
      det3_16(dx00, dy00, dz00, ex00, ey00, ez00, fx00, fy00, fz00, vs),
      det3_16(dx00, dy00, dz00, ex10, ey10, ez10, fx10, fy10, fz10, vs),
      det3_16(dx10, dy10, dz10, ex00, ey00, ez00, fx01, fy01, fz01, vs),
      det3_16(dx01, dy01, dz01, ex01, ey01, ez01, fx00, fy00, fz00, vs),
      det3_16(dx11, dy11, dz11, ex01, ey01, ez01, fx01, fy01, fz01, vs),
      det3_16(dx01, dy01, dz01, ex11, ey11, ez11, fx10, fy10, fz10, vs),
      det3_16(dx10, dy10, dz10, ex10, ey10, ez10, fx11, fy11, fz11, vs),
      det3_16(dx11, dy11, dz11, ex11, ey11, ez11, fx11, fy11, fz11, vs),
    };

    __m512 bmin = _mm512_min_ps(_mm512_min_ps(_mm512_min_ps(J[0], J[1]), _mm512_min_ps(J[2], J[3])),
                                _mm512_min_ps(_mm512_min_ps(J[4], J[5]), _mm512_min_ps(J[6], J[7])));
    __m512 bmax = _mm512_max_ps(_mm512_max_ps(_mm512_max_ps(J[0], J[1]), _mm512_max_ps(J[2], J[3])),
                                _mm512_max_ps(_mm512_max_ps(J[4], J[5]), _mm512_max_ps(J[6], J[7])));
    v_rmin = _mm512_min_ps(v_rmin, bmin);
    v_rmax = _mm512_max_ps(v_rmax, bmax);

    const __mmask16 bad_lo = _mm512_cmp_ps_mask(bmin, vminJ, _CMP_LT_OQ);
    const __mmask16 bad_hi = _mm512_cmp_ps_mask(bmax, vmaxJ, _CMP_GT_OQ);
    uint32_t bad = static_cast<uint32_t>(bad_lo | bad_hi);
    if (__builtin_expect(bad != 0u, 0)) {
      alignas(64) float ja[8][16];
      for (int jn = 0; jn < 8; ++jn) _mm512_store_ps(ja[jn], J[jn]);
      // Exact lexicographic lane + jn order matching scalar loop!
      for (int l = 0; l < 16; ++l) {
        if (!(bad & (1u << l))) continue;
        for (int jn = 0; jn < 8; ++jn) {
          const float v = ja[jn][l];
          if (v < minJ) { ++g_lo; lv.push_back({x + l, y, z, jn}); }
          else if (v > maxJ) { ++g_hi; lv.push_back({x + l, y, z, jn}); }
        }
      }
    }
  }
  const float fmin = _mm512_reduce_min_ps(v_rmin);
  const float fmax = _mm512_reduce_max_ps(v_rmax);
  if (double(fmin) < g_min) g_min = double(fmin);
  if (double(fmax) > g_max) g_max = double(fmax);
  x_out = x;
}
#endif

}  // namespace warpfns21
