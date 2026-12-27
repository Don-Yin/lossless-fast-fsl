#pragma once
#include <cstdint>
#include <cstring>

namespace fast19 {

struct alignas(16) Post4 {
  float p0, p1, p2, pad;
};


static inline void accumulate_18_aos(
    int64_t i, uint32_t bm, const int64_t* offsets, const double* wd_arr,
    const Post4* paos, double& in0, double& in1, double& in2) {
  in0 = 0.0; in1 = 0.0; in2 = 0.0;
  if (__builtin_expect(bm == 0x3FFFFu, 1)) {
    for (int d = 0; d < 18; ++d) {
      const Post4& q = paos[i + offsets[d]];
      const double wd = wd_arr[d];
      in0 += wd * q.p0;
      in1 += wd * q.p1;
      in2 += wd * q.p2;
    }
  } else {
    uint32_t m = bm;
    while (m) {
      const int d = __builtin_ctz(m);
      m &= m - 1;
      const Post4& q = paos[i + offsets[d]];
      const double wd = wd_arr[d];
      in0 += wd * q.p0;
      in1 += wd * q.p1;
      in2 += wd * q.p2;
    }
  }
}


static inline uint32_t f32_to_radix_key(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  // Normalize -0.0f to +0.0f? Keep exact IEEE-754 bits like numpy.unique (for log(in+1) > 0, all keys are positive finite!)
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

static inline float radix_key_to_f32(uint32_t k) {
  const uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  const uint32_t u = k ^ mask;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

}  // namespace fast19
