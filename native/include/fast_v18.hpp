#pragma once
// Unified 0-bit FAST v18 C++ extensions (linked with -ldeflate -lz -lmvec -lm, -ffp-contract=off):
// 1. Z-only 8-chain AVX-512 convolution .
// 2. Single-shot libdeflate .nii.gz reader for Python nibabel.Nifti1Image.from_bytes.
// 3. OpenMP C++ parallel restore/flip/bias + direct libdeflate level-1 writer (cpp_restore_pack_exact).
#include <libdeflate.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fast18 {

template<int V>
inline void zfold(float* dst, int z, const float* const* rows, const double* weights, int count) {
  __m256 a[V];
  for (int v = 0; v < V; ++v) a[v] = _mm256_setzero_ps();
  for (int k = 0; k < count; ++k) {
    const __m512d w = _mm512_set1_pd(weights[k]);
    for (int v = 0; v < V; ++v) {
      auto in = _mm512_cvtps_pd(_mm256_loadu_ps(rows[k] + z + v * 8));
      a[v] = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(a[v]), _mm512_mul_pd(in, w)));
    }
  }
  for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + z + v * 8, a[v]);
}

inline void zline(float* dst, int n, const float* const* rows, const double* w, int count) {
  int z = 0;
  for (; z + 64 <= n; z += 64) zfold<8>(dst, z, rows, w, count);
  if (z + 32 <= n) { zfold<4>(dst, z, rows, w, count); z += 32; }
  if (z + 16 <= n) { zfold<2>(dst, z, rows, w, count); z += 16; }
  if (z + 8 <= n) { zfold<1>(dst, z, rows, w, count); z += 8; }
  if (z < n && n >= 8) {
    zfold<1>(dst, n - 8, rows, w, count);
  } else {
    for (; z < n; ++z) {
      float a = 0.0f;
      for (int k = 0; k < count; ++k) a = float(double(a) + double(rows[k][z]) * w[k]);
      dst[z] = a;
    }
  }
}

}  // namespace fast18

extern "C" {

void set_fast_omp_threads(int n) {
#ifdef _OPENMP
  omp_set_num_threads(n > 0 ? n : 1);
#else
  (void)n;
#endif
}

int read_nii_gz_libdeflate(const char* path, uint8_t** out_buf, int64_t* out_len) {
  *out_buf = nullptr;
  *out_len = 0;
  FILE* f = std::fopen(path, "rb");
  if (!f) return 1;
  if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return 2; }
  long fsz = std::ftell(f);
  if (fsz < 18 || fsz > (512L << 20) || std::fseek(f, 0, SEEK_SET) != 0) {
    std::fclose(f);
    return 3;
  }
  const size_t clen = static_cast<size_t>(fsz);
  std::vector<uint8_t> comp(clen);
  if (std::fread(comp.data(), 1, clen, f) != clen) { std::fclose(f); return 4; }
  std::fclose(f);
  if (comp[0] != 0x1f || comp[1] != 0x8b) return 5;
  uint32_t isize = static_cast<uint32_t>(comp[clen - 4]) |
                   (static_cast<uint32_t>(comp[clen - 3]) << 8) |
                   (static_cast<uint32_t>(comp[clen - 2]) << 16) |
                   (static_cast<uint32_t>(comp[clen - 1]) << 24);
  if (isize == 0 || isize > (512U << 20)) return 6;
  auto* decomp = libdeflate_alloc_decompressor();
  if (!decomp) return 7;
  auto* out = static_cast<uint8_t*>(std::malloc(isize));
  if (!out) { libdeflate_free_decompressor(decomp); return 8; }
  size_t actual_in = 0, actual_out = 0;
  libdeflate_result r = libdeflate_gzip_decompress_ex(
      decomp, comp.data(), clen, out, isize, &actual_in, &actual_out);
  libdeflate_free_decompressor(decomp);
  if (r != LIBDEFLATE_SUCCESS || actual_in != clen) {
    std::free(out);
    return 9;
  }
  *out_buf = out;
  *out_len = static_cast<int64_t>(actual_out);
  return 0;
}

void free_libdeflate_buf(uint8_t* ptr) { std::free(ptr); }

}  // extern "C"
