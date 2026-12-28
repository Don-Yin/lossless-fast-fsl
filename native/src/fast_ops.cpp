#include "fast_v18.hpp"
// Breakthrough lossless FAST v7 kernels:
// 1. 4D space-time pipelined wavefront Tanaka (W(s,y,z) = y + 2z + 4s,
// 4.84x fewer barriers) + static 18-bit stencil bitmask + single-voxel
// AVX2 4-wide `_ZGVdN4v_exp` with guard band!
// 2. C-level OpenMP parallel zlib-1 NIfTI-1 writer (zero Python GIL, variable header length).
// 3. OpenMP parallel kmeans scatter + bias_finish + hardened AVX-512 convolve.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <zlib.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
extern "C" __m512d _ZGVeN8v_exp(__m512d x);
#endif
#if defined(__AVX2__)
extern "C" __m256d _ZGVdN4v_exp(__m256d x);
#endif

static inline float logscale(float variance) {
  const float pi = 3.14159265f;
  return static_cast<float>(1.0 * std::log(std::sqrt(2.0 * pi * variance)));
}

static inline float gaussian(float y, float mean, float variance, float scale) {
  float d = y - mean;
  d = static_cast<float>(0.5 * d * d / variance);
  return scale + d;
}

static inline uint32_t float_bits_u32(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static inline bool guard_band_safe_f32(double y, bool allow_zero_underflow) {
  uint64_t bits = 0;
  std::memcpy(&bits, &y, sizeof(bits));
  if (bits >> 63) return false;
  const uint64_t exp64 = (bits >> 52) & 0x7FFULL;
  if (exp64 >= 898ULL && exp64 <= 1149ULL) {
    const uint64_t r = bits & 0x1FFFFFFFULL;
    const uint64_t off = r - (0x10000000ULL - 64ULL);
    return off > 128ULL;
  }
  return allow_zero_underflow && (exp64 < 870ULL);
}

extern "C" {

void kernel(float sigma, int radius, double* out) {
  float sum = 0.0f;
  const double denom = 2.0 * double(sigma) * double(sigma);
  for (int j = -radius; j <= radius; ++j) {
    const double jj = double(int64_t(j) * int64_t(j));
    float val = static_cast<float>(std::exp(-jj / denom));
    out[j + radius] = val;
    sum += val;
  }
  for (int j = 0; j < 2 * radius + 1; ++j) out[j] *= 1.0 / sum;
}


void initclass(const float* y, int64_t n, const float* mean, const float* variance, float* post) {
  const float scale[4] = {0.0f, logscale(variance[1]), logscale(variance[2]), logscale(variance[3])};
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    float sum = 0.0f;
    for (int c = 1; c <= 3; ++c) {
      float p = static_cast<float>(std::exp(-gaussian(y[i], mean[c], variance[c], scale[c])));
      post[c * n + i] = p;
      sum += p;
    }
    if (sum > 0.0f) {
      for (int c = 1; c <= 3; ++c) post[c * n + i] /= sum;
    }
  }
}

float mask_mean_active(const float* in_f, const int64_t* active_fi, int64_t m) {
  constexpr int64_t CHUNK = 10001;
  const int64_t nb = (m + CHUNK - 1) / CHUNK;
  std::vector<double> partials(static_cast<size_t>(nb), 0.0);
  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t lo = b * CHUNK;
    const int64_t hi = std::min(m, lo + CHUNK);
    double acc = 0.0;
    for (int64_t k = lo; k < hi; ++k) acc += in_f[active_fi[k]];
    partials[static_cast<size_t>(b)] = acc;
  }
  double sum = 0.0;
  for (int64_t b = 0; b < nb; ++b) sum += partials[static_cast<size_t>(b)];
  return static_cast<float>(sum / m);
}


void means_indexed(const float* y, const float* post, const int64_t* index, int64_t n,
                   int64_t unique_n, float* mean, float* variance) {
  constexpr int64_t CHUNK = 10001;
  const int64_t nb = (n + CHUNK - 1) / CHUNK;
  std::vector<double> bp(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bm(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bv(static_cast<size_t>(3 * nb), 0.0);

  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t lo = b * CHUNK;
    const int64_t hi = std::min(n, lo + CHUNK);
    double lp[3] = {0.0, 0.0, 0.0}, lm[3] = {0.0, 0.0, 0.0}, lv[3] = {0.0, 0.0, 0.0};
    for (int64_t i = lo; i < hi; ++i) {
      const float yv = y[i];
      const int64_t u = index[i];
      for (int c = 0; c < 3; ++c) {
        const float p = post[(c + 1) * unique_n + u];
        const float mv = yv * p;
        const float vv = yv * mv;
        lp[c] += p;
        lm[c] += mv;
        lv[c] += vv;
      }
    }
    for (int c = 0; c < 3; ++c) {
      bp[static_cast<size_t>(c * nb + b)] = lp[c];
      bm[static_cast<size_t>(c * nb + b)] = lm[c];
      bv[static_cast<size_t>(c * nb + b)] = lv[c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    double ps = 0.0, ms = 0.0, vs = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
      ps += bp[static_cast<size_t>(c * nb + b)];
      ms += bm[static_cast<size_t>(c * nb + b)];
      vs += bv[static_cast<size_t>(c * nb + b)];
    }
    mean[c + 1] = static_cast<float>(ms / ps);
    variance[c + 1] = static_cast<float>(vs / ps - mean[c + 1] * mean[c + 1]);
  }
}

}  // extern "C"

#include "tanaka_kmeans_v19.hpp"

#include "fast_v20.hpp"

#include "fast_v21.hpp"
#include "fast_v21_math.hpp"

#include "fast_v22_math.hpp"

#include "fast_v23_math.hpp"
#include "fast_v24_math.hpp"
