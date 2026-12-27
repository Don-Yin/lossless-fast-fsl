#pragma once
// Wave 3 X-ray 0-bit FAST v20 kernels (-fno-fast-math -ffp-contract=off):
// 1. Inlined 31-word glibc TYPE_3 ring PRNG (glibc_type3_ring_step_exact).
// 2. Persistent AoS background zeros across Tanaka calls (persistent_paos_bg_zero_invariant).
// 3. Certified IEEE-754 half-ULP / underflow exp skip + single-OMP-team MRF sweep in pvclass_guardband_v20
// (pvclass_grid_skip_fold_exact).
// 4. OpenMP float32 vector subtraction replacing serial NumPy `logimg_f - bias_f`.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fast20 {

struct InlineGlibcRng {
  bool ready = false;
  bool verified = false;
  uint32_t tbl[31]{};
  int fi = 3;
  int ri = 0;

  void reset_minus_one() {
    char statebuf[128]{};
    struct random_data rdata{};
    if (initstate_r(static_cast<unsigned int>(-1), statebuf, sizeof(statebuf), &rdata) != 0 ||
        rdata.rand_type != 3 || rdata.rand_deg != 31 || !rdata.state || !rdata.fptr || !rdata.rptr) {
      ready = false;
      std::srand(static_cast<unsigned int>(-1));
      return;
    }
    for (int k = 0; k < 31; ++k) tbl[k] = static_cast<uint32_t>(rdata.state[k]);
    fi = static_cast<int>(rdata.fptr - rdata.state);
    ri = static_cast<int>(rdata.rptr - rdata.state);
    if (fi < 0 || fi >= 31 || ri < 0 || ri >= 31) {
      ready = false;
      std::srand(static_cast<unsigned int>(-1));
      return;
    }
    ready = true;
    if (!verified) {
      std::srand(static_cast<unsigned int>(-1));
      bool ok = true;
      for (int k = 0; k < 64; ++k) {
        if (next() != std::rand()) { ok = false; break; }
      }
      verified = ok;
      ready = ok;
      std::srand(static_cast<unsigned int>(-1));
      if (ready) {
        std::memset(statebuf, 0, sizeof(statebuf));
        std::memset(&rdata, 0, sizeof(rdata));
        initstate_r(static_cast<unsigned int>(-1), statebuf, sizeof(statebuf), &rdata);
        for (int k = 0; k < 31; ++k) tbl[k] = static_cast<uint32_t>(rdata.state[k]);
        fi = static_cast<int>(rdata.fptr - rdata.state);
        ri = static_cast<int>(rdata.rptr - rdata.state);
      } else {
        std::srand(static_cast<unsigned int>(-1));
      }
    }
  }

  inline int next() {
    if (__builtin_expect(ready, 1)) {
      const uint32_t v = tbl[fi] + tbl[ri];
      tbl[fi] = v;
      if (++fi == 31) fi = 0;
      if (++ri == 31) ri = 0;
      return static_cast<int>(v >> 1);
    }
    return std::rand();
  }
};

inline InlineGlibcRng& rng20() {
  static InlineGlibcRng r;
  return r;
}

// Shared Tanaka/PVClass static cache (computed once per brain mask!)
}  // namespace fast20

extern "C" {

void reset_rng_v20() {
  std::srand(static_cast<unsigned int>(-1));
  fast20::rng20().reset_minus_one();
}

}  // extern "C"
