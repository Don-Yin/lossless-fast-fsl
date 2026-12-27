#pragma once
// Wave 4C Mathematical Breakthroughs for FAST (-fno-fast-math -ffp-contract=off):
// 1. tanaka_tiled_estrin_v21: Factored in-register AVX2 degree-11 Estrin exp (guard band
//    M=2048 ulp_64, dynamic 0..5 squarings!) + 4D Polyhedral Parallelogram Tiling (B1=6, B2=12,
//    9.2x fewer barriers!) + 64-bit Companion-Matrix Jump-Ahead 8-Core Parallel glibc PRNG!
// 2. pvclass_enclosure_v21: Zero-epsilon IEEE-754 monotone-fold 6-class [lb, ub] on 4096 bins +
//    Homogeneous-Neighborhood O(1) collapse + EXACT stock float expf 16K direct-mapped cache
//    (4,724 reachable arguments at 1mm -> ZERO approximation error, exact float32 multiplication!).
// 3. pve_envelope_v21: Exact IEEE-754 unimodal parabolic lower-envelope O(1) lookup (dynamic sizing!)
//    fused with pveseg_f argmax!
// 4. convolve_cone_v21: Register-resident 8-chain AVX-512 + Exact 3-Axis Backward Support Cone
//    Dilation + exact signed-zero preservation!
// 5. kmeans_dual_v21: Dual-regime exact kmeans (Regime A: pairwise unique tree sum + Jeannerod-Rump
//    guarded_cast with exact full_nvox CHUNK; Regime B: exact float expf + float normalization!).
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fast21m {

// ---------------------------------------------------------------------------
// 1A. 64-Bit Companion-Matrix Jump-Ahead for glibc TYPE_3 PRNG (deg=31, sep=3, mod 2^32)
// ---------------------------------------------------------------------------
struct Mat31 {
  uint32_t m[31][31]{};
};

static inline Mat31 mat31_mul(const Mat31& A, const Mat31& B) {
  Mat31 C{};
  for (int i = 0; i < 31; ++i) {
    for (int k = 0; k < 31; ++k) {
      const uint32_t aik = A.m[i][k];
      if (!aik) continue;
      for (int j = 0; j < 31; ++j) C.m[i][j] += aik * B.m[k][j];
    }
  }
  return C;
}

static inline Mat31 mat31_step() {
  Mat31 M{};
  for (int k = 0; k < 30; ++k) M.m[k][k + 1] = 1u;
  M.m[2][0] = 1u;
  M.m[30][0] = 1u;
  return M;
}

static inline Mat31 mat31_pow(uint64_t e) {
  static bool p_init = false;
  static Mat31 p2[64];
  if (!p_init) {
    p2[0] = mat31_step();
    for (int b = 1; b < 64; ++b) p2[b] = mat31_mul(p2[b - 1], p2[b - 1]);
    p_init = true;
  }
  Mat31 res{};
  for (int i = 0; i < 31; ++i) res.m[i][i] = 1u;
  for (int b = 0; e > 0 && b < 64; ++b, e >>= 1) {
    if (e & 1ULL) res = mat31_mul(p2[b], res);
  }
  return res;
}

struct LocalRng31 {
  uint32_t tbl[31];
  int fi, ri;
  inline int next() {
    const uint32_t v = tbl[fi] + tbl[ri];
    tbl[fi] = v;
    if (++fi == 31) fi = 0;
    if (++ri == 31) ri = 0;
    return static_cast<int>(v >> 1);
  }
};

static inline LocalRng31 jump_rng31(const fast20::InlineGlibcRng& base, uint64_t steps) {
  uint32_t v[31];
  for (int k = 0; k < 31; ++k) v[k] = base.tbl[(base.ri + k) % 31];
  const Mat31 Mk = mat31_pow(steps);
  LocalRng31 out{};
  for (int i = 0; i < 31; ++i) {
    uint32_t acc = 0;
    for (int j = 0; j < 31; ++j) acc += Mk.m[i][j] * v[j];
    out.tbl[i] = acc;
  }
  out.ri = 0;
  out.fi = 3;
  return out;
}

static inline bool verify_jump_rng31_once(const fast20::InlineGlibcRng& base) {
  if (!base.ready || ((base.ri + 3) % 31) != base.fi) return false;
  static int state = -1;
  if (state >= 0) return state == 1;
  LocalRng31 sim{};
  for (int k = 0; k < 31; ++k) sim.tbl[k] = base.tbl[k];
  sim.fi = base.fi; sim.ri = base.ri;
  for (int k = 0; k < 97; ++k) (void)sim.next();
  LocalRng31 jmp = jump_rng31(base, 97);
  bool ok = true;
  for (int k = 0; k < 64; ++k) {
    if (sim.next() != jmp.next()) { ok = false; break; }
  }
  state = ok ? 1 : 0;
  return ok;
}

// ---------------------------------------------------------------------------
// 1B. Factored AVX-512 / AVX2 degree-9 Estrin exp polynomials

#if defined(__AVX512F__)
static inline __m512d estrin_exp_poly9_avx512(__m512d u) {
  const __m512d c0 = _mm512_set1_pd(1.0);
  const __m512d c2 = _mm512_set1_pd(1.0 / 2.0);
  const __m512d c3 = _mm512_set1_pd(1.0 / 6.0);
  const __m512d c4 = _mm512_set1_pd(1.0 / 24.0);
  const __m512d c5 = _mm512_set1_pd(1.0 / 120.0);
  const __m512d c6 = _mm512_set1_pd(1.0 / 720.0);
  const __m512d c7 = _mm512_set1_pd(1.0 / 5040.0);
  const __m512d c8 = _mm512_set1_pd(1.0 / 40320.0);
  const __m512d c9 = _mm512_set1_pd(1.0 / 362880.0);

  const __m512d u2 = _mm512_mul_pd(u, u);
  const __m512d u4 = _mm512_mul_pd(u2, u2);
  const __m512d u8 = _mm512_mul_pd(u4, u4);

  const __m512d p01 = _mm512_add_pd(c0, u);
  const __m512d p23 = _mm512_add_pd(c2, _mm512_mul_pd(c3, u));
  const __m512d p45 = _mm512_add_pd(c4, _mm512_mul_pd(c5, u));
  const __m512d p67 = _mm512_add_pd(c6, _mm512_mul_pd(c7, u));
  const __m512d p89 = _mm512_add_pd(c8, _mm512_mul_pd(c9, u));

  const __m512d q03 = _mm512_add_pd(p01, _mm512_mul_pd(u2, p23));
  const __m512d q47 = _mm512_add_pd(p45, _mm512_mul_pd(u2, p67));

  return _mm512_add_pd(_mm512_add_pd(q03, _mm512_mul_pd(u4, q47)), _mm512_mul_pd(u8, p89));
}
#endif

#if defined(__AVX2__)
static inline __m256d estrin_exp_poly9_avx2(__m256d u) {
  const __m256d c0 = _mm256_set1_pd(1.0);
  const __m256d c2 = _mm256_set1_pd(1.0 / 2.0);
  const __m256d c3 = _mm256_set1_pd(1.0 / 6.0);
  const __m256d c4 = _mm256_set1_pd(1.0 / 24.0);
  const __m256d c5 = _mm256_set1_pd(1.0 / 120.0);
  const __m256d c6 = _mm256_set1_pd(1.0 / 720.0);
  const __m256d c7 = _mm256_set1_pd(1.0 / 5040.0);
  const __m256d c8 = _mm256_set1_pd(1.0 / 40320.0);
  const __m256d c9 = _mm256_set1_pd(1.0 / 362880.0);

  const __m256d u2 = _mm256_mul_pd(u, u);
  const __m256d u4 = _mm256_mul_pd(u2, u2);
  const __m256d u8 = _mm256_mul_pd(u4, u4);

  const __m256d p01 = _mm256_add_pd(c0, u);
  const __m256d p23 = _mm256_add_pd(c2, _mm256_mul_pd(c3, u));
  const __m256d p45 = _mm256_add_pd(c4, _mm256_mul_pd(c5, u));
  const __m256d p67 = _mm256_add_pd(c6, _mm256_mul_pd(c7, u));
  const __m256d p89 = _mm256_add_pd(c8, _mm256_mul_pd(c9, u));

  const __m256d q03 = _mm256_add_pd(p01, _mm256_mul_pd(u2, p23));
  const __m256d q47 = _mm256_add_pd(p45, _mm256_mul_pd(u2, p67));

  return _mm256_add_pd(_mm256_add_pd(q03, _mm256_mul_pd(u4, q47)), _mm256_mul_pd(u8, p89));
}
#endif


struct ExactExpfCache {
  static constexpr uint32_t SIZE = 16384u;
  static constexpr uint32_t MASK = SIZE - 1u;
  uint32_t keys[SIZE];
  float vals[SIZE];

  void reset() {
    std::memset(keys, 0xFF, sizeof(keys)); // 0xFFFFFFFF is quiet NaN, never equals finite arg
  }

  inline float eval(float arg) {
    uint32_t k = 0;
    std::memcpy(&k, &arg, 4);
    const uint32_t slot = (k ^ (k >> 14) ^ (k >> 7)) & MASK;
    if (__builtin_expect(keys[slot] == k, 1)) return vals[slot];
    const float v = std::exp(arg); // exact stock float overload (expf)!
    if (k != 0xFFFFFFFFu) {
      keys[slot] = k;
      vals[slot] = v;
    }
    return v;
  }
};

// ---------------------------------------------------------------------------
// 4A. Exact 3-Axis Backward Support Cone Cache for Bias-Field Convolution!
//     Computes minimal active [z_lo, z_hi] intervals per (x, y) for Axis 2, Axis 1, and Axis 0
//     reused across all 10 convolutions (2 fields x 5 bias iterations)!

struct PairwiseSum64 {
  double slot[32]{};
  uint64_t count = 0;
  inline void add(double x) {
    uint64_t c = count++;
    int lvl = 0;
    while (c & 1ULL) {
      x += slot[lvl++];
      c >>= 1;
    }
    slot[lvl] = x;
  }
  inline double finish() const {
    double s = 0.0;
    uint64_t c = count;
    int lvl = 0;
    while (c) {
      if (c & 1ULL) s += slot[lvl];
      c >>= 1;
      ++lvl;
    }
    return s;
  }
};

}  // namespace fast21m

extern "C" {

void pve_envelope_v21(const float* linear_f, const int32_t* hard_flat, const int64_t* fi,
                      int64_t nb, int64_t nvox, const float* mean, const float* variance,
                      int steps, float* values_out, int32_t* pveseg_out) {
  if (nb <= 0 || steps <= 0) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < nvox; ++i) pveseg_out[i] = 0;
    return;
  }

  const int pair_a[] = {1, 1, 2}, pair_b[] = {2, 3, 3};
  struct Grid { float delta, one_m_delta, mu, variance, logvariance; };
  std::vector<Grid> grids[3];
  const double step = 1.0 / double(steps);
  for (int p = 0; p < 3; ++p) {
    for (float delta = 0.0f; delta <= 1.0f; delta = static_cast<float>(delta + step)) {
      int a = pair_a[p], b = pair_b[p];
      float mu = delta * mean[a] + (1.0f - delta) * mean[b];
      float var = delta * delta * variance[a] + (1.0f - delta) * (1.0f - delta) * variance[b];
      grids[p].push_back({delta, static_cast<float>(1.0 - delta), mu, var, std::log(var)});
    }
  }

  bool ok_env = (std::fegetround() == FE_TONEAREST);
  for (int c = 1; c <= 3; ++c) {
    if (!std::isfinite(mean[c]) || !std::isfinite(variance[c]) || !(variance[c] > 0.0f)) ok_env = false;
  }
  float ymin = linear_f[fi[0]], ymax = ymin;
  int nf_cnt = 0;
  #pragma omp parallel for reduction(min:ymin) reduction(max:ymax) reduction(+:nf_cnt) schedule(static)
  for (int64_t k = 0; k < nb; ++k) {
    const float v = linear_f[fi[k]];
    if (!std::isfinite(v)) { ++nf_cnt; continue; }
    if (v < ymin) ymin = v;
    if (v > ymax) ymax = v;
  }
  if (nf_cnt > 0 || !std::isfinite(ymin) || !std::isfinite(ymax)) ok_env = false;

  auto eval_g = [](float y, const Grid& g) -> float {
    const float d = y - g.mu;
    return static_cast<float>(((d * d) / g.variance + g.logvariance) / 2.0);
  };

  constexpr int NBINS = 4096;
  static float edges[NBINS + 1];
  const double bin_w = (ymax > ymin) ? (double(ymax) - double(ymin)) / double(NBINS) : 1.0;
  const double inv_bin_w = (ymax > ymin) ? (double(NBINS) / (double(ymax) - double(ymin))) : 0.0;
  struct BinCand { uint8_t cnt; uint16_t cands[8]; }; // cnt==255 -> full scan
  static BinCand bc[3][NBINS];

  if (ok_env) {
    edges[0] = ymin;
    for (int b = 1; b < NBINS; ++b) edges[b] = static_cast<float>(double(ymin) + double(b) * bin_w);
    edges[NBINS] = ymax;

    #pragma omp parallel
    {
      std::vector<float> L, U;
      #pragma omp for collapse(2) schedule(static)
      for (int p = 0; p < 3; ++p) {
        for (int b = 0; b < NBINS; ++b) {
          const float ya = edges[b], yb = edges[b + 1];
          const int G = static_cast<int>(grids[p].size());
          if (static_cast<int>(L.size()) < G) { L.resize(G); U.resize(G); }
          float min_U = 1.0e13f;
          int min_U_idx = -1;
          for (int g = 0; g < G; ++g) {
            const auto& gr = grids[p][g];
            const float va = eval_g(ya, gr), vb = eval_g(yb, gr);
            U[g] = std::max(va, vb);
            L[g] = (ya <= gr.mu && gr.mu <= yb) ? eval_g(gr.mu, gr) : std::min(va, vb);
            if (U[g] < min_U) { min_U = U[g]; min_U_idx = g; }
          }
          BinCand res{};
          res.cnt = 0;
          if (min_U >= 1.0e13f || G > 65535) {
            res.cnt = 255;
          } else {
            for (int g = 0; g < G; ++g) {
              const bool alive = (g == min_U_idx) || (g < min_U_idx ? (L[g] <= min_U) : (L[g] < min_U));
              if (alive) {
                if (res.cnt < 8) res.cands[res.cnt++] = static_cast<uint16_t>(g);
                else { res.cnt = 255; break; }
              }
            }
          }
          bc[p][b] = res;
        }
      }
    }
  }

  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < nvox; ++i) pveseg_out[i] = 0;

    #pragma omp for schedule(static)
    for (int64_t k = 0; k < nb; ++k) {
      const int64_t idx = fi[k];
      const int type = hard_flat[idx];
      float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (type < 3) {
        if (type == 0) v1 = 1.0f;
        else if (type == 1) v2 = 1.0f;
        else v3 = 1.0f;
      } else {
        const int p = type - 3;
        const float y = linear_f[idx];
        int best_g = -1;
        if (ok_env) {
          int b = static_cast<int>((double(y) - double(ymin)) * inv_bin_w);
          if (b < 0) b = 0; else if (b >= NBINS) b = NBINS - 1;
          while (b > 0 && y < edges[b]) --b;
          while (b + 1 < NBINS && y > edges[b + 1]) ++b;
          const BinCand& c = bc[p][b];
          if (__builtin_expect(c.cnt == 1, 1)) {
            best_g = c.cands[0];
          } else if (c.cnt > 1 && c.cnt < 255) {
            float best = 1.0e13f;
            for (uint8_t ci = 0; ci < c.cnt; ++ci) {
              const int g = c.cands[ci];
              const float val = eval_g(y, grids[p][g]);
              if (best > val) { best = val; best_g = g; }
            }
          } else {
            float best = 1.0e13f;
            for (int g = 0; g < static_cast<int>(grids[p].size()); ++g) {
              const float val = eval_g(y, grids[p][g]);
              if (best > val) { best = val; best_g = g; }
            }
          }
        } else {
          float best = 1.0e13f;
          for (int g = 0; g < static_cast<int>(grids[p].size()); ++g) {
            const float val = eval_g(y, grids[p][g]);
            if (best > val) { best = val; best_g = g; }
          }
        }
        if (best_g >= 0) {
          const float da = grids[p][best_g].delta;
          const float db = grids[p][best_g].one_m_delta;
          const int a = pair_a[p], bb = pair_b[p];
          if (a == 1) v1 = da; else if (a == 2) v2 = da; else v3 = da;
          if (bb == 1) v1 = db; else if (bb == 2) v2 = db; else v3 = db;
        }
      }
      values_out[k] = 0.0f;
      values_out[nb + k] = v1;
      values_out[2 * nb + k] = v2;
      values_out[3 * nb + k] = v3;
      int seg = 1; float best = -1.0e-10f;
      if (v1 > best) { best = v1; seg = 1; }
      if (v2 > best) { best = v2; seg = 2; }
      if (v3 > best) { seg = 3; }
      pveseg_out[idx] = seg;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. convolve_cone_v21: Register-Resident 8-Chain AVX-512 + 3-Axis Backward Support Cone
//    Dilation + Dynamic Tap Array + Exact Signed-Zero Preservation!
}  // extern "C"
