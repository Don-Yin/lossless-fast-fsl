#pragma once
// Wave 6 Sub-5s Mathematical Breakthroughs for FAST (-fno-fast-math -ffp-contract=off):
// 1. `tanaka_dag_v23`:
//    - Hoists `mxcsr_rn_no_ftz_daz()` ONCE per OpenMP worker thread (kills 36.6M `stmxcsr` stalls!).
// - In-register AVX-512 exact `(v0+v1)+v2` hsum (`@inreg_hsum3_eq_scalar [live]`).
//    - 128-bit/256-bit `vdivpd` reciprocal + `vmulpd` + relative guard band
// (`@inv_var_mul_midpoint_guard_exact [live]`).
//    - 4-row (2-pair) interleaved lockstep X-sliding stencil with isotropic `ALL_EDGES_EQUAL`
// collapsing `vw0..17` to 1 ZMM (`@quad_row_interleave_eq_pair [live]`).
//    - Tile size `(B1=3, B2=6)`, static Hasse empty-tile contraction & transitive diagonal edge
// drop (`@dag_empty_contraction_preserves_order [live]`), TTAS priority max-heap
//      with `q_count` pre-check and at-most-1 local successor handoff.
// 2. Native Fortran-order `[z][y][x]` 3-axis bias convolution (`bias_inputs_f_aos_v23`,
//    `convolve_bias_pair_f_v23`): eliminates BOTH 16x16 transposes and C-order X-pass DTLB thrash!
// `@f_order_xyz_conv_eq_c_order [live]`
// `@contiguous_active_tap_span_signed_zero_exact [live]`
// 3. `kmeans_v23`:
//    - Regime A: parallel 65,536-slot open-addressed L2-hot hash unique + lazy `inv` + direct LUT
// scatter (`@hash_unique_eq_radix_unique [live]`).
//    - Regime B: parallel quartile bin collection, hoisted MXCSR, `inv_2var` + `1/vsum` reciprocal-
// multiply with 3-op binary64 midpoint guard (`@inv_var_mul_midpoint_guard_exact`),
//      degree-5 Cody-Waite `exp_avx512_cw5`, and 8-wide AVX-512 Jeannerod-Rump chunk accumulation.
// 4. `means_active_aos_v23` (8-wide AVX-512 + Jeannerod-Rump guard) & `pvclass_enclosure_v23`
//    (cached 1-sweep contracted 2D tile DAG replacing 463-barrier serial `2*z+y` loop).
// 5. Cross-stage async `FAST.write_nii` (`fast_pack_write_pve1_v23` sync + `fast_pack_write_rest7_v23`
//    on <=2 low-priority ephemeral `std::thread`s with private deep-copied `Rest7Snapshot`).
// `@async_disjoint_output_write_eq_sync [live]`
#include <immintrin.h>
#include <libdeflate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace fast23m {

// ---------------------------------------------------------------------------
// 0. Hoisted-MXCSR Guard Bands + Degree-5 Cody-Waite exp (ZERO PLT, ZERO FMAs!)
// ---------------------------------------------------------------------------
static inline bool guard_band_rel_scalar_fast(double ve, double rel_eps, float& out_f, bool fp_env_ok) {
  if (__builtin_expect(!fp_env_ok, 0)) return false;
  uint64_t u = 0;
  std::memcpy(&u, &ve, sizeof(u));
  if (u >> 63) return false;
  const float f_lo = static_cast<float>(ve * (1.0 - rel_eps));
  const float f_hi = static_cast<float>(ve * (1.0 + rel_eps));
  uint32_t b_lo = 0, b_hi = 0;
  std::memcpy(&b_lo, &f_lo, sizeof(b_lo));
  std::memcpy(&b_hi, &f_hi, sizeof(b_hi));
  if (b_lo == b_hi && f_hi < std::numeric_limits<float>::infinity()) {
    out_f = f_lo;
    return true;
  }
  return false;
}

#if defined(__AVX512F__)
static inline __mmask8 guard_band_rel_avx512_fast(__m512d ve, double rel_eps,
                                                  __m256& vf_out, bool fp_env_ok) {
  if (__builtin_expect(!fp_env_ok, 0)) {
    vf_out = _mm256_setzero_ps();
    return 0;
  }
  const __m512d v_lo = _mm512_mul_pd(ve, _mm512_set1_pd(1.0 - rel_eps));
  const __m512d v_hi = _mm512_mul_pd(ve, _mm512_set1_pd(1.0 + rel_eps));
  const __m256 f_lo = _mm512_cvtpd_ps(v_lo);
  const __m256 f_hi = _mm512_cvtpd_ps(v_hi);
  vf_out = f_lo;
  const __mmask8 nonneg = _mm512_cmpge_epi64_mask(_mm512_castpd_si512(ve), _mm512_setzero_si512());
  const __mmask8 eq = _mm256_cmpeq_epi32_mask(_mm256_castps_si256(f_lo), _mm256_castps_si256(f_hi));
  const __mmask8 fin =
      _mm256_cmp_ps_mask(f_hi, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_LT_OQ);
  return nonneg & eq & fin;
}

// Degree-5 Cody-Waite exp(x) on |r| <= ln(2)/32 (max rel err < 1.5e-13 << 2^-30, ZERO FMAs!).
static inline __m512d exp_avx512_cw5(__m512d x) {
  const __m512d v_lo_lim = _mm512_set1_pd(-708.0);
  const __m512d v_hi_lim = _mm512_set1_pd(708.0);
  const __mmask8 ord = _mm512_cmp_pd_mask(x, x, _CMP_ORD_Q);
  const __mmask8 ge_lo = ord & _mm512_cmp_pd_mask(x, v_lo_lim, _CMP_GE_OQ);
  const __mmask8 le_hi = ord & _mm512_cmp_pd_mask(x, v_hi_lim, _CMP_LE_OQ);
  const __mmask8 in_rng = ge_lo & le_hi;

  const __m512d xc = _mm512_maskz_mov_pd(in_rng, x);
  const __m512d v_inv = _mm512_set1_pd(0x1.71547652b82fep+4);    // 16 / ln(2)
  const __m512d v_hi_c = _mm512_set1_pd(0x1.62e42fef80000p-5);   // exact 35-bit HI of ln(2)/16
  const __m512d v_lo_c = _mm512_set1_pd(0x1.1cf79abc9e3b4p-40);  // LO of ln(2)/16

  const __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(xc, v_inv),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i ki = _mm512_cvttpd_epi32(kf);
  const __m256i jm = _mm256_and_si256(ki, _mm256_set1_epi32(15));
  const __m256i mm = _mm256_srai_epi32(ki, 4);

  const __m512d r = _mm512_sub_pd(_mm512_sub_pd(xc, _mm512_mul_pd(kf, v_hi_c)),
                                  _mm512_mul_pd(kf, v_lo_c));
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d p01 = _mm512_add_pd(_mm512_set1_pd(1.0), r);
  const __m512d p23 = _mm512_add_pd(_mm512_set1_pd(0.5), _mm512_mul_pd(_mm512_set1_pd(1.0 / 6.0), r));
  const __m512d p45 =
      _mm512_add_pd(_mm512_set1_pd(1.0 / 24.0), _mm512_mul_pd(_mm512_set1_pd(1.0 / 120.0), r));
  const __m512d poly = _mm512_add_pd(_mm512_add_pd(p01, _mm512_mul_pd(r2, p23)),
                                     _mm512_mul_pd(r4, p45));

  const __m512d t0 = _mm512_setr_pd(
      0x1.0000000000000p+0, 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
      0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0);
  const __m512d t1 = _mm512_setr_pd(
      0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
      0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0);
  const __m512d vt = _mm512_permutex2var_pd(t0, _mm512_cvtepi32_epi64(jm), t1);
  __m512d res = _mm512_scalef_pd(_mm512_mul_pd(vt, poly), _mm512_cvtepi32_pd(mm));

  res = _mm512_mask_mov_pd(res, ord & (~ge_lo), _mm512_setzero_pd());
  res = _mm512_mask_mov_pd(res, (~ord) | (~le_hi),
                           _mm512_set1_pd(std::numeric_limits<double>::infinity()));
  return res;
}

// 3-op integer binary64 -> binary32 midpoint guard mask on nonnegative finite approx values
// within <= 2 ulp_64 of exact (returns 1 on exact +0.0 or normal binary32 > 8 ulp_64 from midpoint).
static inline __mmask8 binary64_midpoint_guard_avx512(__m512d vx, bool fp_env_ok) {
  if (__builtin_expect(!fp_env_ok, 0)) return 0;
  const __m512i bx = _mm512_castpd_si512(vx);
  const __m512i vzero = _mm512_setzero_si512();
  const __mmask8 is_zero = _mm512_cmpeq_epi64_mask(bx, vzero);
  const __mmask8 nonneg = _mm512_cmpge_epi64_mask(bx, vzero);
  const __m512i ex = _mm512_and_si512(_mm512_srli_epi64(bx, 52), _mm512_set1_epi64(0x7FFULL));
  const __mmask8 in_norm = _mm512_cmpge_epu64_mask(ex, _mm512_set1_epi64(898ULL)) &
                           _mm512_cmple_epu64_mask(ex, _mm512_set1_epi64(1149ULL));
  const __m512i r = _mm512_and_si512(bx, _mm512_set1_epi64(0x1FFFFFFFULL));
  const __mmask8 off_mid = _mm512_cmpgt_epu64_mask(
      _mm512_sub_epi64(r, _mm512_set1_epi64(0x10000000ULL - 8ULL)),
      _mm512_set1_epi64(16ULL));
  return is_zero | (nonneg & in_norm & off_mid);
}

// Pure in-register exact (d0 + d1) + d2 horizontal sum for Pair A (lanes 0..2) and Pair B (lanes 4..6).
static inline __m128d hsum3_pair_avx512(__m512d vfd) {
  const __m256d vlo = _mm512_castpd512_pd256(vfd);
  const __m256d vhi = _mm512_extractf64x4_pd(vfd, 1);
  const __m128d a01 = _mm256_castpd256_pd128(vlo);
  const __m128d a23 = _mm256_extractf128_pd(vlo, 1);
  const __m128d b01 = _mm256_castpd256_pd128(vhi);
  const __m128d b23 = _mm256_extractf128_pd(vhi, 1);
  const __m128d v0 = _mm_unpacklo_pd(a01, b01);  // [dA0, dB0]
  const __m128d v1 = _mm_unpackhi_pd(a01, b01);  // [dA1, dB1]
  const __m128d v2 = _mm_unpacklo_pd(a23, b23);  // [dA2, dB2]
  return _mm_add_pd(_mm_add_pd(v0, v1), v2);
}
#endif

// ---------------------------------------------------------------------------
// 1. Static Hasse-Contracted 2D Tile DAG (B1=3, B2=6) + Shared 1-Sweep Schedule
// ---------------------------------------------------------------------------
struct Tile4DDagScheduleV23 {
  uint64_t mask_epoch = 0;
  uint64_t mask_hash = 0;
  const uint8_t* mask_ptr = nullptr;
  int nx = 0, ny = 0, nz = 0;

  std::vector<int64_t> brain;
  std::vector<uint32_t> nb_bitmask;
  std::array<int64_t, 18> offsets{};

  struct BaseRow { size_t j0, j1; int y, z; };
  std::vector<BaseRow> base_rows;

  struct RowSeg { size_t j0, j1; int s, y, z; };
  struct WaveBucket { std::vector<RowSeg> rows; };
  struct ActiveTile {
    std::vector<WaveBucket> local_waves;
    size_t total_vox = 0;
  };
  struct ContractedDag {
    int sweeps = 0, b1 = 0, b2 = 0;
    std::vector<ActiveTile> tiles;
    std::vector<int32_t> init_dep;
    std::vector<uint32_t> succ_beg;
    std::vector<int32_t> succ_adj;
    std::vector<int32_t> roots;
    std::vector<size_t> cp_prio;
  };

  ContractedDag dag_multi;
  ContractedDag dag_single;

  static int read_tile_env(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    int x = std::atoi(v);
    if (x < 1) x = 1;
    if (x > 32) x = 32;
    return x;
  }

  static inline uint64_t hash_mask(const uint8_t* mask, int64_t n) {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
    const int64_t step = std::max<int64_t>(1, n / 65536);
    for (int64_t i = 0; i < n; i += step) {
      h ^= static_cast<uint64_t>(mask[i] ? 1u : 0u);
      h *= 1099511628211ULL;
    }
    return h;
  }

  void ensure_geometry(const uint8_t* mask, int x, int y, int z, uint64_t epoch_in) {
    const int64_t n = int64_t(x) * y * z;
    if (epoch_in != 0 && epoch_in == mask_epoch && mask_ptr == mask &&
        nx == x && ny == y && nz == z && !brain.empty()) {
      return;
    }
    const uint64_t mh = (epoch_in != 0) ? epoch_in : hash_mask(mask, n);
    if (epoch_in == 0 && mask_ptr == mask && mask_hash == mh &&
        nx == x && ny == y && nz == z && !brain.empty()) {
      return;
    }

    mask_epoch = epoch_in;
    mask_hash = mh;
    mask_ptr = mask;
    nx = x; ny = y; nz = z;
    dag_multi = {};
    dag_single = {};

    const int64_t plane = int64_t(nx) * ny;
    brain.clear();
    brain.reserve(static_cast<size_t>(n / 3));
    for (int64_t i = 0; i < n; ++i) {
      if (mask[i]) brain.push_back(i);
    }
    std::array<std::array<int, 3>, 18> delta{};
    int k = 0;
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
          if ((dx || dy || dz) && !(dx && dy && dz)) {
            delta[k] = {dx, dy, dz};
            offsets[k++] = dx + int64_t(nx) * dy + plane * dz;
          }

    const size_t nb = brain.size();
    nb_bitmask.assign(nb, 0u);
    #pragma omp parallel for schedule(static)
    for (size_t j = 0; j < nb; ++j) {
      const int64_t i = brain[j];
      const int vx = static_cast<int>(i % nx);
      const int vy = static_cast<int>((i / nx) % ny);
      const int vz = static_cast<int>(i / plane);
      const bool interior = vx > 0 && vx + 1 < nx && vy > 0 && vy + 1 < ny && vz > 0 && vz + 1 < nz;
      uint32_t bm = 0u;
      if (interior) {
        for (int d = 0; d < 18; ++d) {
          if (mask[i + offsets[d]]) bm |= (1u << d);
        }
      } else {
        for (int d = 0; d < 18; ++d) {
          if (vx + delta[d][0] >= 0 && vx + delta[d][0] < nx &&
              vy + delta[d][1] >= 0 && vy + delta[d][1] < ny &&
              vz + delta[d][2] >= 0 && vz + delta[d][2] < nz &&
              mask[i + offsets[d]]) {
            bm |= (1u << d);
          }
        }
      }
      nb_bitmask[j] = bm;
    }

    base_rows.clear();
    size_t j = 0;
    while (j < nb) {
      const int64_t i0 = brain[j];
      const int vz = static_cast<int>(i0 / plane);
      const int vy = static_cast<int>((i0 % plane) / nx);
      const int64_t row_end = int64_t(vz) * plane + int64_t(vy + 1) * nx;
      size_t j1 = j + 1;
      while (j1 < nb && brain[j1] < row_end) ++j1;
      base_rows.push_back({j, j1, vy, vz});
      j = j1;
    }
  }

  void build_contracted(ContractedDag& out, int sweeps_in, int B1, int B2) const {
    if (out.sweeps == sweeps_in && out.b1 == B1 && out.b2 == B2 &&
        (!out.tiles.empty() || brain.empty() || sweeps_in <= 0)) {
      return;
    }
    out = {};
    out.sweeps = sweeps_in;
    out.b1 = B1;
    out.b2 = B2;
    if (sweeps_in <= 0 || brain.empty()) return;

    const int n_t1 = (nz - 1 + sweeps_in - 1) / B1 + 1;
    const int n_t2 = (ny - 1 + nz - 1 + 2 * (sweeps_in - 1)) / B2 + 1;
    const size_t ntiles = static_cast<size_t>(n_t1) * static_cast<size_t>(n_t2);

    std::vector<std::vector<RowSeg>> raw_grid(ntiles);
    for (int s = 0; s < sweeps_in; ++s) {
      for (const auto& brw : base_rows) {
        const int t1 = (brw.z + s) / B1;
        const int t2 = (brw.y + brw.z + 2 * s) / B2;
        raw_grid[static_cast<size_t>(t1) * static_cast<size_t>(n_t2) + static_cast<size_t>(t2)]
            .push_back({brw.j0, brw.j1, s, brw.y, brw.z});
      }
    }

    // Compact ONLY non-empty tiles in topological (t1, t2) order
    std::vector<int32_t> active_id(ntiles, -1);
    std::vector<std::pair<int, int>> active_coords;
    out.tiles.reserve(ntiles);
    active_coords.reserve(ntiles);

    for (int t1 = 0; t1 < n_t1; ++t1) {
      for (int t2 = 0; t2 < n_t2; ++t2) {
        const size_t tidx = static_cast<size_t>(t1) * static_cast<size_t>(n_t2) + static_cast<size_t>(t2);
        auto& rrows = raw_grid[tidx];
        if (rrows.empty()) continue;
        std::stable_sort(rrows.begin(), rrows.end(), [](const RowSeg& a, const RowSeg& b) {
          return (a.y + 2 * a.z + 4 * a.s) < (b.y + 2 * b.z + 4 * b.s);
        });
        ActiveTile tile;
        for (const auto& r : rrows) {
          tile.total_vox += (r.j1 - r.j0);
          const int rw = r.y + 2 * r.z + 4 * r.s;
          if (tile.local_waves.empty() ||
              (tile.local_waves.back().rows[0].y + 2 * tile.local_waves.back().rows[0].z +
               4 * tile.local_waves.back().rows[0].s) != rw) {
            tile.local_waves.push_back({{r}});
          } else {
            tile.local_waves.back().rows.push_back(r);
          }
        }
        // Sort rows within each WaveBucket by descending length to maximize 4-row lockstep length!
        // All rows in a WaveBucket share identical y + 2*z + 4*s (100% mutually non-touching).
        for (auto& wb : tile.local_waves) {
          if (wb.rows.size() > 2) {
            std::stable_sort(wb.rows.begin(), wb.rows.end(), [](const RowSeg& a, const RowSeg& b) {
              return (a.j1 - a.j0) > (b.j1 - b.j0);
            });
          }
        }
        active_id[tidx] = static_cast<int32_t>(out.tiles.size());
        active_coords.emplace_back(t1, t2);
        out.tiles.push_back(std::move(tile));
      }
    }

    const int32_t n_act = static_cast<int32_t>(out.tiles.size());
    out.init_dep.assign(static_cast<size_t>(n_act), 0);
    out.succ_beg.assign(static_cast<size_t>(n_act + 1), 0u);
    out.succ_adj.reserve(static_cast<size_t>(n_act) * 2u + 16u);

    // Exact Hasse diagram (minimum transitive reduction) of the contracted non-empty 2D poset:
    // preserves DagReach dagStep2 bit-identically while dropping ALL empty tiles and ALL
    // redundant transitive edges (including diagonal (t1+1, t2+1) whenever right/down exist)!
    for (int32_t u = 0; u < n_act; ++u) {
      out.succ_beg[static_cast<size_t>(u)] = static_cast<uint32_t>(out.succ_adj.size());
      const int u1 = active_coords[static_cast<size_t>(u)].first;
      const int u2 = active_coords[static_cast<size_t>(u)].second;
      int best_t2 = n_t2;
      for (int v1 = u1; v1 < n_t1; ++v1) {
        const int v2_start = (v1 == u1) ? (u2 + 1) : u2;
        if (v2_start >= best_t2) break;
        const size_t row_off = static_cast<size_t>(v1) * static_cast<size_t>(n_t2);
        for (int v2 = v2_start; v2 < best_t2; ++v2) {
          const int32_t vid = active_id[row_off + static_cast<size_t>(v2)];
          if (vid >= 0) {
            out.succ_adj.push_back(vid);
            out.init_dep[static_cast<size_t>(vid)] += 1;
            best_t2 = v2;
            break;
          }
        }
        if (best_t2 == u2) break;
      }
    }
    out.succ_beg[static_cast<size_t>(n_act)] = static_cast<uint32_t>(out.succ_adj.size());

    out.roots.clear();
    for (int32_t u = 0; u < n_act; ++u) {
      if (out.init_dep[static_cast<size_t>(u)] == 0) out.roots.push_back(u);
    }

    // Bottom-up critical-path voxel priority (u is already in topological (t1, t2) order!)
    out.cp_prio.assign(static_cast<size_t>(n_act), 0u);
    for (int32_t u = n_act - 1; u >= 0; --u) {
      size_t best_child = 0;
      const uint32_t sb = out.succ_beg[static_cast<size_t>(u)];
      const uint32_t se = out.succ_beg[static_cast<size_t>(u + 1)];
      for (uint32_t ei = sb; ei < se; ++ei) {
        const size_t c = out.cp_prio[static_cast<size_t>(out.succ_adj[ei])];
        if (c > best_child) best_child = c;
      }
      out.cp_prio[static_cast<size_t>(u)] = out.tiles[static_cast<size_t>(u)].total_vox + best_child;
    }
  }

  const ContractedDag& ensure(const uint8_t* mask, int x, int y, int z, int sweeps_in,
                              uint64_t epoch_in) {
    ensure_geometry(mask, x, y, z, epoch_in);
    const int b1 = read_tile_env("FAST_TANAKA_B1", 3);
    const int b2 = read_tile_env("FAST_TANAKA_B2", 8);
    if (sweeps_in == 1) {
      build_contracted(dag_single, 1, b1, b2);
      return dag_single;
    }
    build_contracted(dag_multi, sweeps_in, b1, b2);
    return dag_multi;
  }
};

inline Tile4DDagScheduleV23& shared_dag_v23() {
  static Tile4DDagScheduleV23 s;
  return s;
}

// TTAS spinlock + atomic count pre-check + binary max-heap by critical-path priority!
// Eliminates MESI spinlock storm (waiting threads poll relaxed count == 0 with zero RFO traffic!).
struct PriorityTileQueue {
  alignas(64) std::atomic<int32_t> lock{0};
  alignas(64) std::atomic<int32_t> count{0};
  std::vector<int32_t> heap;
  const size_t* prio = nullptr;

  void reset(size_t cap, const size_t* cp_prio) {
    heap.clear();
    if (heap.capacity() < cap) heap.reserve(cap);
    prio = cp_prio;
    lock.store(0, std::memory_order_relaxed);
    count.store(0, std::memory_order_relaxed);
  }

  inline void acquire() {
    while (lock.load(std::memory_order_relaxed) != 0 ||
           lock.exchange(1, std::memory_order_acquire) != 0) {
      _mm_pause();
    }
  }

  inline void release() { lock.store(0, std::memory_order_release); }

  inline void sift_up(size_t idx) {
    const int32_t val = heap[idx];
    const size_t pv = prio[static_cast<size_t>(val)];
    while (idx > 0) {
      const size_t parent = (idx - 1) >> 1;
      if (prio[static_cast<size_t>(heap[parent])] >= pv) break;
      heap[idx] = heap[parent];
      idx = parent;
    }
    heap[idx] = val;
  }

  inline void sift_down(size_t idx) {
    const size_t n = heap.size();
    const int32_t val = heap[idx];
    const size_t pv = prio[static_cast<size_t>(val)];
    for (;;) {
      const size_t l = (idx << 1) + 1;
      if (l >= n) break;
      size_t best = l;
      if (l + 1 < n && prio[static_cast<size_t>(heap[l + 1])] > prio[static_cast<size_t>(heap[l])]) {
        best = l + 1;
      }
      if (pv >= prio[static_cast<size_t>(heap[best])]) break;
      heap[idx] = heap[best];
      idx = best;
    }
    heap[idx] = val;
  }

  void push_unlocked(int32_t id) {
    heap.push_back(id);
    sift_up(heap.size() - 1);
  }

  void push_batch(const int32_t* ids, int n) {
    if (n <= 0) return;
    acquire();
    for (int i = 0; i < n; ++i) push_unlocked(ids[i]);
    count.store(static_cast<int32_t>(heap.size()), std::memory_order_release);
    release();
  }

  bool pop(int32_t& out_id) {
    if (count.load(std::memory_order_relaxed) == 0) return false;
    acquire();
    bool got = false;
    if (!heap.empty()) {
      out_id = heap[0];
      if (heap.size() > 1) {
        heap[0] = heap.back();
        heap.pop_back();
        sift_down(0);
      } else {
        heap.pop_back();
      }
      count.store(static_cast<int32_t>(heap.size()), std::memory_order_release);
      got = true;
    }
    release();
    return got;
  }
};

// ---------------------------------------------------------------------------
// 2. Tanaka Wave 6 Kernels: In-Register HSum3 + Rcp-Mul Guard + 4-Row Lockstep
// ---------------------------------------------------------------------------
#if defined(__AVX512F__)
static inline __m512d finish_pair_avx512_v23(
    int64_t ia, int64_t ib, const fast22m::FactoredLik3_24& fa, const fast22m::FactoredLik3_24& fb,
    __m512d ve, __m512d bx, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  simd_total += 6;
  __m256 vf;
  const __mmask8 safe = guard_band_rel_avx512_fast(ve, 0x1p-40, vf, fp_env_ok);
  if (__builtin_expect((safe & 0x77) == 0x77, 1)) {
    const __m512d vfd = _mm512_cvtps_pd(vf);
    const __m128d vsum_ab = hsum3_pair_avx512(vfd);
    const __mmask8 sum_pos = _mm_cmp_pd_mask(vsum_ab, _mm_setzero_pd(), _CMP_GT_OQ);
    const __m512i vidx_ab = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
    if (__builtin_expect(sum_pos == 0x3, 1)) {
      const __m128d vinv_ab = _mm_div_pd(_mm_set1_pd(1.0), vsum_ab);
      const __m512d vinv = _mm512_permutexvar_pd(vidx_ab, _mm512_castpd128_pd512(vinv_ab));
      const __m512d vnorm_d = _mm512_mul_pd(vfd, vinv);
      __m256 vnorm_f;
      const __mmask8 safe_n = guard_band_rel_avx512_fast(vnorm_d, 0x1p-48, vnorm_f, fp_env_ok);
      if (__builtin_expect((safe_n & 0x77) == 0x77, 1)) {
        vnorm_f = _mm256_maskz_mov_ps(0x77, vnorm_f);
        _mm_store_ps(&paos[ia].p0, _mm256_castps256_ps128(vnorm_f));
        _mm_store_ps(&paos[ib].p0, _mm256_extractf128_ps(vnorm_f, 1));
        return _mm512_cvtps_pd(vnorm_f);
      }
      // Rare (~0.001%) midpoint boundary: exact in-register 512-bit vdivpd!
      const __m512d vsum_z = _mm512_permutexvar_pd(vidx_ab, _mm512_castpd128_pd512(vsum_ab));
      __m256 vnorm_ex = _mm256_maskz_mov_ps(0x77, _mm512_cvtpd_ps(_mm512_div_pd(vfd, vsum_z)));
      _mm_store_ps(&paos[ia].p0, _mm256_castps256_ps128(vnorm_ex));
      _mm_store_ps(&paos[ib].p0, _mm256_extractf128_ps(vnorm_ex, 1));
      return _mm512_cvtps_pd(vnorm_ex);
    }
    // One or both sums == 0.0: handle lanes individually in registers
    const __m128d vsum_safe = _mm_mask_mov_pd(_mm_set1_pd(1.0), sum_pos, vsum_ab);
    const __m512d vsum_z = _mm512_permutexvar_pd(vidx_ab, _mm512_castpd128_pd512(vsum_safe));
    const __mmask8 out_m = ((sum_pos & 1) ? 0x07 : 0x00) | ((sum_pos & 2) ? 0x70 : 0x00);
    const __m256 vnorm_ex = _mm256_maskz_mov_ps(out_m, _mm512_cvtpd_ps(_mm512_div_pd(vfd, vsum_z)));
    _mm_store_ps(&paos[ia].p0, _mm256_castps256_ps128(vnorm_ex));
    _mm_store_ps(&paos[ib].p0, _mm256_extractf128_ps(vnorm_ex, 1));
    return _mm512_cvtps_pd(vnorm_ex);
  }

  alignas(64) double ev[8], bx_s[8];
  _mm512_store_pd(ev, ve);
  _mm512_store_pd(bx_s, bx);
  auto finish_one = [&](int64_t i_v, const fast22m::FactoredLik3_24& fl, const double* ev_p, const double* bx_p) {
    float v0, v1, v2;
    if (__builtin_expect(fl.e0 == 0.0, 0)) v0 = 0.0f;
    else if (!(__builtin_expect(fl.e0 > 0.0 && guard_band_rel_scalar_fast(ev_p[0], 0x1p-40, v0, fp_env_ok), 1))) {
      v0 = static_cast<float>(std::exp(bx_p[0] - double(gaussian(image[i_v], mean[1], variance[1], scales[1]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e1 == 0.0, 0)) v1 = 0.0f;
    else if (!(__builtin_expect(fl.e1 > 0.0 && guard_band_rel_scalar_fast(ev_p[1], 0x1p-40, v1, fp_env_ok), 1))) {
      v1 = static_cast<float>(std::exp(bx_p[1] - double(gaussian(image[i_v], mean[2], variance[2], scales[2]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e2 == 0.0, 0)) v2 = 0.0f;
    else if (!(__builtin_expect(fl.e2 > 0.0 && guard_band_rel_scalar_fast(ev_p[2], 0x1p-40, v2, fp_env_ok), 1))) {
      v2 = static_cast<float>(std::exp(bx_p[2] - double(gaussian(image[i_v], mean[3], variance[3], scales[3]))));
      ++simd_fallbacks;
    }
    const double sum = (double(v0) + double(v1)) + double(v2);
    if (sum > 0.0) paos[i_v] = {static_cast<float>(v0 / sum), static_cast<float>(v1 / sum), static_cast<float>(v2 / sum), 0.0f};
    else paos[i_v] = {0.0f, 0.0f, 0.0f, 0.0f};
  };
  finish_one(ia, fa, ev, bx_s);
  finish_one(ib, fb, ev + 4, bx_s + 4);
  return fast22m::load2_post4_pd(paos, ia, ib);
}

static inline void tanaka_quad_eval_from_acc_v23(
    size_t ja, size_t jb, size_t jc, size_t jd,
    int64_t ia, int64_t ib, int64_t ic, int64_t id,
    __m512d acc0, __m512d acc1, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq, double inv_scale,
    fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks,
    __m512d& out0, __m512d& out1) {
  const __m512d vbeta = _mm512_set1_pd(double(beta));
  const __m512d vctr = _mm512_set1_pd(center);
  const __m512d bx0 = _mm512_mul_pd(vbeta, acc0);
  const __m512d bx1 = _mm512_mul_pd(vbeta, acc1);
  __m512d u0 = _mm512_sub_pd(bx0, vctr);
  __m512d u1 = _mm512_sub_pd(bx1, vctr);
  if (n_sq > 0) {
    const __m512d vs = _mm512_set1_pd(inv_scale);
    u0 = _mm512_mul_pd(u0, vs);
    u1 = _mm512_mul_pd(u1, vs);
  }

  // Interleaved degree-9 Estrin exp for Pair 0 & Pair 1 (hides 4-cyc mul/add latency!)
  const __m512d c0 = _mm512_set1_pd(1.0);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(1.0 / 6.0);
  const __m512d c4 = _mm512_set1_pd(1.0 / 24.0);
  const __m512d c5 = _mm512_set1_pd(1.0 / 120.0);
  const __m512d c6 = _mm512_set1_pd(1.0 / 720.0);
  const __m512d c7 = _mm512_set1_pd(1.0 / 5040.0);
  const __m512d c8 = _mm512_set1_pd(1.0 / 40320.0);
  const __m512d c9 = _mm512_set1_pd(1.0 / 362880.0);

  const __m512d u2_0 = _mm512_mul_pd(u0, u0), u2_1 = _mm512_mul_pd(u1, u1);
  const __m512d p01_0 = _mm512_add_pd(c0, u0), p01_1 = _mm512_add_pd(c0, u1);
  const __m512d p23_0 = _mm512_add_pd(c2, _mm512_mul_pd(c3, u0));
  const __m512d p23_1 = _mm512_add_pd(c2, _mm512_mul_pd(c3, u1));
  const __m512d p45_0 = _mm512_add_pd(c4, _mm512_mul_pd(c5, u0));
  const __m512d p45_1 = _mm512_add_pd(c4, _mm512_mul_pd(c5, u1));
  const __m512d p67_0 = _mm512_add_pd(c6, _mm512_mul_pd(c7, u0));
  const __m512d p67_1 = _mm512_add_pd(c6, _mm512_mul_pd(c7, u1));
  const __m512d p89_0 = _mm512_add_pd(c8, _mm512_mul_pd(c9, u0));
  const __m512d p89_1 = _mm512_add_pd(c8, _mm512_mul_pd(c9, u1));
  const __m512d u4_0 = _mm512_mul_pd(u2_0, u2_0), u4_1 = _mm512_mul_pd(u2_1, u2_1);
  const __m512d q03_0 = _mm512_add_pd(p01_0, _mm512_mul_pd(u2_0, p23_0));
  const __m512d q03_1 = _mm512_add_pd(p01_1, _mm512_mul_pd(u2_1, p23_1));
  const __m512d q47_0 = _mm512_add_pd(p45_0, _mm512_mul_pd(u2_0, p67_0));
  const __m512d q47_1 = _mm512_add_pd(p45_1, _mm512_mul_pd(u2_1, p67_1));
  const __m512d u8_0 = _mm512_mul_pd(u4_0, u4_0), u8_1 = _mm512_mul_pd(u4_1, u4_1);
  __m512d pe0 = _mm512_add_pd(_mm512_add_pd(q03_0, _mm512_mul_pd(u4_0, q47_0)), _mm512_mul_pd(u8_0, p89_0));
  __m512d pe1 = _mm512_add_pd(_mm512_add_pd(q03_1, _mm512_mul_pd(u4_1, q47_1)), _mm512_mul_pd(u8_1, p89_1));
  for (int sq = 0; sq < n_sq; ++sq) {
    pe0 = _mm512_mul_pd(pe0, pe0);
    pe1 = _mm512_mul_pd(pe1, pe1);
  }

  const auto& fa = flik[ja]; const auto& fb = flik[jb];
  const auto& fc = flik[jc]; const auto& fd = flik[jd];
  const __m512d vE0 = _mm512_maskz_mov_pd(
      0x77, _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&fa.e0)), _mm256_loadu_pd(&fb.e0), 1));
  const __m512d vE1 = _mm512_maskz_mov_pd(
      0x77, _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&fc.e0)), _mm256_loadu_pd(&fd.e0), 1));
  const __m512d ve0 = _mm512_mul_pd(vE0, pe0);
  const __m512d ve1 = _mm512_mul_pd(vE1, pe1);

  __m256 vf0, vf1;
  const __mmask8 safe0 = guard_band_rel_avx512_fast(ve0, 0x1p-40, vf0, fp_env_ok);
  const __mmask8 safe1 = guard_band_rel_avx512_fast(ve1, 0x1p-40, vf1, fp_env_ok);
  if (__builtin_expect(((safe0 & safe1) & 0x77) == 0x77, 1)) {
    const __m512d vfd0 = _mm512_cvtps_pd(vf0);
    const __m512d vfd1 = _mm512_cvtps_pd(vf1);
    const __m128d vsum0 = hsum3_pair_avx512(vfd0);
    const __m128d vsum1 = hsum3_pair_avx512(vfd1);
    const __m256d vsum4 = _mm256_insertf128_pd(_mm256_castpd128_pd256(vsum0), vsum1, 1);
    if (__builtin_expect(_mm256_cmp_pd_mask(vsum4, _mm256_setzero_pd(), _CMP_GT_OQ) == 0xF, 1)) {
      // Single 256-bit vdivpd computes ALL FOUR reciprocals [1/sumA, 1/sumB, 1/sumC, 1/sumD]!
      const __m256d vinv4 = _mm256_div_pd(_mm256_set1_pd(1.0), vsum4);
      const __m512i vidx_ab = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
      const __m512d vinv0 = _mm512_permutexvar_pd(vidx_ab, _mm512_castpd128_pd512(_mm256_castpd256_pd128(vinv4)));
      const __m512d vinv1 = _mm512_permutexvar_pd(vidx_ab, _mm512_castpd128_pd512(_mm256_extractf128_pd(vinv4, 1)));
      const __m512d vn0 = _mm512_mul_pd(vfd0, vinv0);
      const __m512d vn1 = _mm512_mul_pd(vfd1, vinv1);
      __m256 vnf0, vnf1;
      const __mmask8 sn0 = guard_band_rel_avx512_fast(vn0, 0x1p-48, vnf0, fp_env_ok);
      const __mmask8 sn1 = guard_band_rel_avx512_fast(vn1, 0x1p-48, vnf1, fp_env_ok);
      if (__builtin_expect(((sn0 & sn1) & 0x77) == 0x77, 1)) {
        simd_total += 12;
        vnf0 = _mm256_maskz_mov_ps(0x77, vnf0);
        vnf1 = _mm256_maskz_mov_ps(0x77, vnf1);
        _mm_store_ps(&paos[ia].p0, _mm256_castps256_ps128(vnf0));
        _mm_store_ps(&paos[ib].p0, _mm256_extractf128_ps(vnf0, 1));
        _mm_store_ps(&paos[ic].p0, _mm256_castps256_ps128(vnf1));
        _mm_store_ps(&paos[id].p0, _mm256_extractf128_ps(vnf1, 1));
        out0 = _mm512_cvtps_pd(vnf0);
        out1 = _mm512_cvtps_pd(vnf1);
        return;
      }
    }
  }
  out0 = finish_pair_avx512_v23(ia, ib, fa, fb, ve0, bx0, fp_env_ok,
                                image, mean, variance, scales, paos, simd_total, simd_fallbacks);
  out1 = finish_pair_avx512_v23(ic, id, fc, fd, ve1, bx1, fp_env_ok,
                                image, mean, variance, scales, paos, simd_total, simd_fallbacks);
}

static inline __m512d tanaka_pair_eval_from_acc_v23(
    size_t ja, size_t jb, int64_t ia, int64_t ib, __m512d acc, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq, double inv_scale,
    fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  const __m512d bx = _mm512_mul_pd(_mm512_set1_pd(double(beta)), acc);
  __m512d u = _mm512_sub_pd(bx, _mm512_set1_pd(center));
  if (n_sq > 0) u = _mm512_mul_pd(u, _mm512_set1_pd(inv_scale));
  __m512d pe = fast21m::estrin_exp_poly9_avx512(u);
  for (int sq = 0; sq < n_sq; ++sq) pe = _mm512_mul_pd(pe, pe);
  const auto& fa = flik[ja];
  const auto& fb = flik[jb];
  const __m512d vE = _mm512_maskz_mov_pd(
      0x77, _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(&fa.e0)), _mm256_loadu_pd(&fb.e0), 1));
  const __m512d ve = _mm512_mul_pd(vE, pe);
  return finish_pair_avx512_v23(ia, ib, fa, fb, ve, bx, fp_env_ok,
                                image, mean, variance, scales, paos, simd_total, simd_fallbacks);
}

template <bool ALL_FACES_UNIT, bool ALL_EDGES_EQUAL>
static inline __m512d tanaka_pair_masked_step_v23(
    size_t ja, size_t jb, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  const int64_t ia = br[ja], ib = br[jb];
  const __m256d vw_edge2 = _mm256_set1_pd(wd_arr[0]);
  auto accum_masked = [&](int64_t iv, uint32_t m) -> __m256d {
    __m256d a = _mm256_setzero_pd();
    while (m) {
      const int d = __builtin_ctz(m); m &= m - 1;
      const __m256d vp = _mm256_cvtps_pd(_mm_load_ps(&paos[iv + offsets[d]].p0));
      if constexpr (ALL_FACES_UNIT) {
        if (d == 2 || d == 6 || d == 8 || d == 9 || d == 11 || d == 15) {
          a = _mm256_add_pd(a, vp);
        } else {
          const __m256d vw = ALL_EDGES_EQUAL ? vw_edge2 : _mm256_set1_pd(wd_arr[d]);
          a = _mm256_add_pd(a, _mm256_mul_pd(vw, vp));
        }
      } else {
        a = _mm256_add_pd(a, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
      }
    }
    return a;
  };
  const __m512d acc = _mm512_insertf64x4(_mm512_castpd256_pd512(accum_masked(ia, bms[ja])),
                                         accum_masked(ib, bms[jb]), 1);
  return tanaka_pair_eval_from_acc_v23(ja, jb, ia, ib, acc, fp_env_ok, image, mean, variance, scales,
                                       flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
}

// 4-Row (2-Pair) Interleaved Lockstep X-Sliding Shift-Register Stencil!
template <bool ALL_FACES_UNIT, bool ALL_EDGES_EQUAL>
static inline void tanaka_quad_row_run_v23(
    size_t& ja, size_t ja1, size_t& jb, size_t jb1,
    size_t& jc, size_t jc1, size_t& jd, size_t jd1, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  const __m512d vw_edge = _mm512_set1_pd(wd_arr[0]);
  auto mul_edge = [&](int d, __m512d vp) -> __m512d {
    if constexpr (ALL_EDGES_EQUAL) return _mm512_mul_pd(vw_edge, vp);
    else return _mm512_mul_pd(_mm512_set1_pd(wd_arr[d]), vp);
  };
  auto add_face = [&](__m512d acc, int d, __m512d vp) -> __m512d {
    if constexpr (ALL_FACES_UNIT) return _mm512_add_pd(acc, vp);
    else return _mm512_add_pd(acc, _mm512_mul_pd(_mm512_set1_pd(wd_arr[d]), vp));
  };

  while (ja < ja1 && jb < jb1 && jc < jc1 && jd < jd1) {
    if (__builtin_expect((bms[ja] & bms[jb] & bms[jc] & bms[jd]) == 0x3FFFFu, 1)) {
      int64_t ia = br[ja], ib = br[jb], ic = br[jc], id = br[jd];
      __m512d w1_p0 = fast22m::load2_post4_pd(paos, ia + offsets[1], ib + offsets[1]);
      __m512d w1_c0 = fast22m::load2_post4_pd(paos, ia + offsets[2], ib + offsets[2]);
      __m512d w1_n0 = fast22m::load2_post4_pd(paos, ia + offsets[3], ib + offsets[3]);
      __m512d w2_p0 = fast22m::load2_post4_pd(paos, ia + offsets[5], ib + offsets[5]);
      __m512d w2_c0 = fast22m::load2_post4_pd(paos, ia + offsets[6], ib + offsets[6]);
      __m512d w2_n0 = fast22m::load2_post4_pd(paos, ia + offsets[7], ib + offsets[7]);
      __m512d r0_p0 = fast22m::load2_post4_pd(paos, ia + offsets[8], ib + offsets[8]);
      __m512d w3_p0 = fast22m::load2_post4_pd(paos, ia + offsets[10], ib + offsets[10]);
      __m512d w3_c0 = fast22m::load2_post4_pd(paos, ia + offsets[11], ib + offsets[11]);
      __m512d w3_n0 = fast22m::load2_post4_pd(paos, ia + offsets[12], ib + offsets[12]);
      __m512d w4_p0 = fast22m::load2_post4_pd(paos, ia + offsets[14], ib + offsets[14]);
      __m512d w4_c0 = fast22m::load2_post4_pd(paos, ia + offsets[15], ib + offsets[15]);
      __m512d w4_n0 = fast22m::load2_post4_pd(paos, ia + offsets[16], ib + offsets[16]);

      __m512d w1_p1 = fast22m::load2_post4_pd(paos, ic + offsets[1], id + offsets[1]);
      __m512d w1_c1 = fast22m::load2_post4_pd(paos, ic + offsets[2], id + offsets[2]);
      __m512d w1_n1 = fast22m::load2_post4_pd(paos, ic + offsets[3], id + offsets[3]);
      __m512d w2_p1 = fast22m::load2_post4_pd(paos, ic + offsets[5], id + offsets[5]);
      __m512d w2_c1 = fast22m::load2_post4_pd(paos, ic + offsets[6], id + offsets[6]);
      __m512d w2_n1 = fast22m::load2_post4_pd(paos, ic + offsets[7], id + offsets[7]);
      __m512d r0_p1 = fast22m::load2_post4_pd(paos, ic + offsets[8], id + offsets[8]);
      __m512d w3_p1 = fast22m::load2_post4_pd(paos, ic + offsets[10], id + offsets[10]);
      __m512d w3_c1 = fast22m::load2_post4_pd(paos, ic + offsets[11], id + offsets[11]);
      __m512d w3_n1 = fast22m::load2_post4_pd(paos, ic + offsets[12], id + offsets[12]);
      __m512d w4_p1 = fast22m::load2_post4_pd(paos, ic + offsets[14], id + offsets[14]);
      __m512d w4_c1 = fast22m::load2_post4_pd(paos, ic + offsets[15], id + offsets[15]);
      __m512d w4_n1 = fast22m::load2_post4_pd(paos, ic + offsets[16], id + offsets[16]);

      for (;;) {
        // Interleaved exact d = 0..17 accumulation for Pair 0 and Pair 1!
        __m512d a0 = mul_edge(0, fast22m::load2_post4_pd(paos, ia + offsets[0], ib + offsets[0]));
        __m512d a1 = mul_edge(0, fast22m::load2_post4_pd(paos, ic + offsets[0], id + offsets[0]));
        a0 = _mm512_add_pd(a0, mul_edge(1, w1_p0));  a1 = _mm512_add_pd(a1, mul_edge(1, w1_p1));
        a0 = add_face(a0, 2, w1_c0);                 a1 = add_face(a1, 2, w1_c1);
        a0 = _mm512_add_pd(a0, mul_edge(3, w1_n0));  a1 = _mm512_add_pd(a1, mul_edge(3, w1_n1));
        a0 = _mm512_add_pd(a0, mul_edge(4, fast22m::load2_post4_pd(paos, ia + offsets[4], ib + offsets[4])));
        a1 = _mm512_add_pd(a1, mul_edge(4, fast22m::load2_post4_pd(paos, ic + offsets[4], id + offsets[4])));
        a0 = _mm512_add_pd(a0, mul_edge(5, w2_p0));  a1 = _mm512_add_pd(a1, mul_edge(5, w2_p1));
        a0 = add_face(a0, 6, w2_c0);                 a1 = add_face(a1, 6, w2_c1);
        a0 = _mm512_add_pd(a0, mul_edge(7, w2_n0));  a1 = _mm512_add_pd(a1, mul_edge(7, w2_n1));
        a0 = add_face(a0, 8, r0_p0);                 a1 = add_face(a1, 8, r0_p1);
        a0 = add_face(a0, 9, fast22m::load2_post4_pd(paos, ia + offsets[9], ib + offsets[9]));
        a1 = add_face(a1, 9, fast22m::load2_post4_pd(paos, ic + offsets[9], id + offsets[9]));
        a0 = _mm512_add_pd(a0, mul_edge(10, w3_p0)); a1 = _mm512_add_pd(a1, mul_edge(10, w3_p1));
        a0 = add_face(a0, 11, w3_c0);                a1 = add_face(a1, 11, w3_c1);
        a0 = _mm512_add_pd(a0, mul_edge(12, w3_n0)); a1 = _mm512_add_pd(a1, mul_edge(12, w3_n1));
        a0 = _mm512_add_pd(a0, mul_edge(13, fast22m::load2_post4_pd(paos, ia + offsets[13], ib + offsets[13])));
        a1 = _mm512_add_pd(a1, mul_edge(13, fast22m::load2_post4_pd(paos, ic + offsets[13], id + offsets[13])));
        a0 = _mm512_add_pd(a0, mul_edge(14, w4_p0)); a1 = _mm512_add_pd(a1, mul_edge(14, w4_p1));
        a0 = add_face(a0, 15, w4_c0);                a1 = add_face(a1, 15, w4_c1);
        a0 = _mm512_add_pd(a0, mul_edge(16, w4_n0)); a1 = _mm512_add_pd(a1, mul_edge(16, w4_n1));
        a0 = _mm512_add_pd(a0, mul_edge(17, fast22m::load2_post4_pd(paos, ia + offsets[17], ib + offsets[17])));
        a1 = _mm512_add_pd(a1, mul_edge(17, fast22m::load2_post4_pd(paos, ic + offsets[17], id + offsets[17])));

        tanaka_quad_eval_from_acc_v23(
            ja, jb, jc, jd, ia, ib, ic, id, a0, a1, fp_env_ok,
            image, mean, variance, scales, flik, beta, center, n_sq, inv_scale,
            paos, simd_total, simd_fallbacks, r0_p0, r0_p1);

        ++ja; ++jb; ++jc; ++jd;
        if (ja >= ja1 || jb >= jb1 || jc >= jc1 || jd >= jd1) break;
        const int64_t nia = br[ja], nib = br[jb], nic = br[jc], nid = br[jd];
        if (__builtin_expect(nia != ia + 1 || nib != ib + 1 || nic != ic + 1 || nid != id + 1 ||
                             (bms[ja] & bms[jb] & bms[jc] & bms[jd]) != 0x3FFFFu, 0)) {
          break;
        }
        ia = nia; ib = nib; ic = nic; id = nid;
        w1_p0 = w1_c0; w1_c0 = w1_n0; w1_n0 = fast22m::load2_post4_pd(paos, ia + offsets[3], ib + offsets[3]);
        w2_p0 = w2_c0; w2_c0 = w2_n0; w2_n0 = fast22m::load2_post4_pd(paos, ia + offsets[7], ib + offsets[7]);
        w3_p0 = w3_c0; w3_c0 = w3_n0; w3_n0 = fast22m::load2_post4_pd(paos, ia + offsets[12], ib + offsets[12]);
        w4_p0 = w4_c0; w4_c0 = w4_n0; w4_n0 = fast22m::load2_post4_pd(paos, ia + offsets[16], ib + offsets[16]);

        w1_p1 = w1_c1; w1_c1 = w1_n1; w1_n1 = fast22m::load2_post4_pd(paos, ic + offsets[3], id + offsets[3]);
        w2_p1 = w2_c1; w2_c1 = w2_n1; w2_n1 = fast22m::load2_post4_pd(paos, ic + offsets[7], id + offsets[7]);
        w3_p1 = w3_c1; w3_c1 = w3_n1; w3_n1 = fast22m::load2_post4_pd(paos, ic + offsets[12], id + offsets[12]);
        w4_p1 = w4_c1; w4_c1 = w4_n1; w4_n1 = fast22m::load2_post4_pd(paos, ic + offsets[16], id + offsets[16]);
      }
      continue;
    }

    (void)tanaka_pair_masked_step_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
        ja, jb, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik,
        beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
    (void)tanaka_pair_masked_step_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
        jc, jd, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik,
        beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
    ++ja; ++jb; ++jc; ++jd;
  }
}

template <bool ALL_FACES_UNIT, bool ALL_EDGES_EQUAL>
static inline void tanaka_pair_row_run_v23(
    size_t& ja, size_t ja1, size_t& jb, size_t jb1, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  const __m512d vw_edge = _mm512_set1_pd(wd_arr[0]);
  auto mul_edge = [&](int d, __m512d vp) -> __m512d {
    if constexpr (ALL_EDGES_EQUAL) return _mm512_mul_pd(vw_edge, vp);
    else return _mm512_mul_pd(_mm512_set1_pd(wd_arr[d]), vp);
  };
  auto add_face = [&](__m512d acc, int d, __m512d vp) -> __m512d {
    if constexpr (ALL_FACES_UNIT) return _mm512_add_pd(acc, vp);
    else return _mm512_add_pd(acc, _mm512_mul_pd(_mm512_set1_pd(wd_arr[d]), vp));
  };

  while (ja < ja1 && jb < jb1) {
    if (__builtin_expect((bms[ja] & bms[jb]) == 0x3FFFFu, 1)) {
      int64_t ia = br[ja], ib = br[jb];
      __m512d w1_p = fast22m::load2_post4_pd(paos, ia + offsets[1], ib + offsets[1]);
      __m512d w1_c = fast22m::load2_post4_pd(paos, ia + offsets[2], ib + offsets[2]);
      __m512d w1_n = fast22m::load2_post4_pd(paos, ia + offsets[3], ib + offsets[3]);
      __m512d w2_p = fast22m::load2_post4_pd(paos, ia + offsets[5], ib + offsets[5]);
      __m512d w2_c = fast22m::load2_post4_pd(paos, ia + offsets[6], ib + offsets[6]);
      __m512d w2_n = fast22m::load2_post4_pd(paos, ia + offsets[7], ib + offsets[7]);
      __m512d r0_p = fast22m::load2_post4_pd(paos, ia + offsets[8], ib + offsets[8]);
      __m512d w3_p = fast22m::load2_post4_pd(paos, ia + offsets[10], ib + offsets[10]);
      __m512d w3_c = fast22m::load2_post4_pd(paos, ia + offsets[11], ib + offsets[11]);
      __m512d w3_n = fast22m::load2_post4_pd(paos, ia + offsets[12], ib + offsets[12]);
      __m512d w4_p = fast22m::load2_post4_pd(paos, ia + offsets[14], ib + offsets[14]);
      __m512d w4_c = fast22m::load2_post4_pd(paos, ia + offsets[15], ib + offsets[15]);
      __m512d w4_n = fast22m::load2_post4_pd(paos, ia + offsets[16], ib + offsets[16]);

      for (;;) {
        __m512d acc = mul_edge(0, fast22m::load2_post4_pd(paos, ia + offsets[0], ib + offsets[0]));
        acc = _mm512_add_pd(acc, mul_edge(1, w1_p));
        acc = add_face(acc, 2, w1_c);
        acc = _mm512_add_pd(acc, mul_edge(3, w1_n));
        acc = _mm512_add_pd(acc, mul_edge(4, fast22m::load2_post4_pd(paos, ia + offsets[4], ib + offsets[4])));
        acc = _mm512_add_pd(acc, mul_edge(5, w2_p));
        acc = add_face(acc, 6, w2_c);
        acc = _mm512_add_pd(acc, mul_edge(7, w2_n));
        acc = add_face(acc, 8, r0_p);
        acc = add_face(acc, 9, fast22m::load2_post4_pd(paos, ia + offsets[9], ib + offsets[9]));
        acc = _mm512_add_pd(acc, mul_edge(10, w3_p));
        acc = add_face(acc, 11, w3_c);
        acc = _mm512_add_pd(acc, mul_edge(12, w3_n));
        acc = _mm512_add_pd(acc, mul_edge(13, fast22m::load2_post4_pd(paos, ia + offsets[13], ib + offsets[13])));
        acc = _mm512_add_pd(acc, mul_edge(14, w4_p));
        acc = add_face(acc, 15, w4_c);
        acc = _mm512_add_pd(acc, mul_edge(16, w4_n));
        acc = _mm512_add_pd(acc, mul_edge(17, fast22m::load2_post4_pd(paos, ia + offsets[17], ib + offsets[17])));

        r0_p = tanaka_pair_eval_from_acc_v23(ja, jb, ia, ib, acc, fp_env_ok, image, mean, variance, scales,
                                             flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
        ++ja; ++jb;
        if (ja >= ja1 || jb >= jb1) break;
        const int64_t next_ia = br[ja], next_ib = br[jb];
        if (__builtin_expect(next_ia != ia + 1 || next_ib != ib + 1 || (bms[ja] & bms[jb]) != 0x3FFFFu, 0)) break;
        ia = next_ia; ib = next_ib;
        w1_p = w1_c; w1_c = w1_n; w1_n = fast22m::load2_post4_pd(paos, ia + offsets[3], ib + offsets[3]);
        w2_p = w2_c; w2_c = w2_n; w2_n = fast22m::load2_post4_pd(paos, ia + offsets[7], ib + offsets[7]);
        w3_p = w3_c; w3_c = w3_n; w3_n = fast22m::load2_post4_pd(paos, ia + offsets[12], ib + offsets[12]);
        w4_p = w4_c; w4_c = w4_n; w4_n = fast22m::load2_post4_pd(paos, ia + offsets[16], ib + offsets[16]);
      }
      continue;
    }
    (void)tanaka_pair_masked_step_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
        ja, jb, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik,
        beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
    ++ja; ++jb;
  }
}
#endif

template <bool ALL_FACES_UNIT>
static inline void tanaka_single_row_run_v23(
    size_t j0, size_t j1, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
#if defined(__AVX2__)
  auto add_face2 = [&](__m256d acc, int d, __m256d vp) -> __m256d {
    if constexpr (ALL_FACES_UNIT) return _mm256_add_pd(acc, vp);
    else return _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
  };
  auto finish_single = [&](size_t j, int64_t i, __m256d acc) -> __m256d {
    const auto& fl = flik[j];
    const __m256d bx = _mm256_mul_pd(_mm256_set1_pd(double(beta)), acc);
    __m256d u = _mm256_sub_pd(bx, _mm256_set1_pd(center));
    if (n_sq > 0) u = _mm256_mul_pd(u, _mm256_set1_pd(inv_scale));
    __m256d pe = fast21m::estrin_exp_poly9_avx2(u);
    for (int sq = 0; sq < n_sq; ++sq) pe = _mm256_mul_pd(pe, pe);
    const __m256d vE = _mm256_setr_pd(fl.e0, fl.e1, fl.e2, 0.0);
    const __m256d ve = _mm256_mul_pd(vE, pe);
    alignas(32) double ev[4], bx_s[4];
    _mm256_store_pd(ev, ve);
    _mm256_store_pd(bx_s, bx);
    float v0, v1, v2;
    simd_total += 3;
    if (__builtin_expect(fl.e0 == 0.0, 0)) v0 = 0.0f;
    else if (!(__builtin_expect(fl.e0 > 0.0 && guard_band_rel_scalar_fast(ev[0], 0x1p-40, v0, fp_env_ok), 1))) {
      v0 = static_cast<float>(std::exp(bx_s[0] - double(gaussian(image[i], mean[1], variance[1], scales[1]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e1 == 0.0, 0)) v1 = 0.0f;
    else if (!(__builtin_expect(fl.e1 > 0.0 && guard_band_rel_scalar_fast(ev[1], 0x1p-40, v1, fp_env_ok), 1))) {
      v1 = static_cast<float>(std::exp(bx_s[1] - double(gaussian(image[i], mean[2], variance[2], scales[2]))));
      ++simd_fallbacks;
    }
    if (__builtin_expect(fl.e2 == 0.0, 0)) v2 = 0.0f;
    else if (!(__builtin_expect(fl.e2 > 0.0 && guard_band_rel_scalar_fast(ev[2], 0x1p-40, v2, fp_env_ok), 1))) {
      v2 = static_cast<float>(std::exp(bx_s[2] - double(gaussian(image[i], mean[3], variance[3], scales[3]))));
      ++simd_fallbacks;
    }
    const double sum = (double(v0) + double(v1)) + double(v2);
    if (sum > 0.0) paos[i] = {static_cast<float>(v0 / sum), static_cast<float>(v1 / sum), static_cast<float>(v2 / sum), 0.0f};
    else paos[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    return _mm256_cvtps_pd(_mm_load_ps(&paos[i].p0));
  };

  size_t j = j0;
  while (j < j1) {
    if (__builtin_expect(bms[j] == 0x3FFFFu, 1)) {
      int64_t i = br[j];
      __m256d w1_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[1]].p0));
      __m256d w1_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[2]].p0));
      __m256d w1_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[3]].p0));
      __m256d w2_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[5]].p0));
      __m256d w2_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[6]].p0));
      __m256d w2_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[7]].p0));
      __m256d r0_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[8]].p0));
      __m256d w3_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[10]].p0));
      __m256d w3_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[11]].p0));
      __m256d w3_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[12]].p0));
      __m256d w4_p = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[14]].p0));
      __m256d w4_c = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[15]].p0));
      __m256d w4_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[16]].p0));
      for (;;) {
        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(wd_arr[0]), _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[0]].p0)));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[1]), w1_p));
        acc = add_face2(acc, 2, w1_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[3]), w1_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[4]), _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[4]].p0))));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[5]), w2_p));
        acc = add_face2(acc, 6, w2_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[7]), w2_n));
        acc = add_face2(acc, 8, r0_p);
        acc = add_face2(acc, 9, _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[9]].p0)));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[10]), w3_p));
        acc = add_face2(acc, 11, w3_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[12]), w3_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[13]), _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[13]].p0))));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[14]), w4_p));
        acc = add_face2(acc, 15, w4_c);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[16]), w4_n));
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[17]), _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[17]].p0))));
        r0_p = finish_single(j, i, acc);
        ++j;
        if (j >= j1 || br[j] != i + 1 || bms[j] != 0x3FFFFu) break;
        i = br[j];
        w1_p = w1_c; w1_c = w1_n; w1_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[3]].p0));
        w2_p = w2_c; w2_c = w2_n; w2_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[7]].p0));
        w3_p = w3_c; w3_c = w3_n; w3_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[12]].p0));
        w4_p = w4_c; w4_c = w4_n; w4_n = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[16]].p0));
      }
      continue;
    }
    const int64_t i = br[j];
    __m256d acc = _mm256_setzero_pd();
    uint32_t m = bms[j];
    while (m) {
      const int d = __builtin_ctz(m); m &= m - 1;
      const __m256d vp = _mm256_cvtps_pd(_mm_load_ps(&paos[i + offsets[d]].p0));
      if constexpr (ALL_FACES_UNIT) {
        if (d == 2 || d == 6 || d == 8 || d == 9 || d == 11 || d == 15) acc = _mm256_add_pd(acc, vp);
        else acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
      } else {
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(wd_arr[d]), vp));
      }
    }
    (void)finish_single(j, i, acc);
    ++j;
  }
#else
  (void)fp_env_ok;
  fast22m::tanaka_single_row_run_v22<ALL_FACES_UNIT>(
      j0, j1, image, mean, variance, scales, br, bms, offsets, wd_arr, flik,
      beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
#endif
}

template <bool ALL_FACES_UNIT, bool ALL_EDGES_EQUAL>
static inline void exec_tanaka_tile_v23(
    const Tile4DDagScheduleV23::ActiveTile& tile, bool fp_env_ok,
    const float* image, const float* mean, const float* variance, const float scales[4],
    const int64_t* br, const uint32_t* bms, const int64_t* offsets,
    const double* wd_arr, const fast22m::FactoredLik3_24* flik, float beta, double center, int n_sq,
    double inv_scale, fast19::Post4* paos, int64_t& simd_total, int64_t& simd_fallbacks) {
  for (const auto& wb : tile.local_waves) {
    const auto& rows = wb.rows;
    size_t ri = 0;
#if defined(__AVX512F__)
    for (; ri + 3 < rows.size(); ri += 4) {
      size_t j0[4] = {rows[ri].j0, rows[ri + 1].j0, rows[ri + 2].j0, rows[ri + 3].j0};
      const size_t j1[4] = {rows[ri].j1, rows[ri + 1].j1, rows[ri + 2].j1, rows[ri + 3].j1};
      tanaka_quad_row_run_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
          j0[0], j1[0], j0[1], j1[1], j0[2], j1[2], j0[3], j1[3], fp_env_ok,
          image, mean, variance, scales, br, bms, offsets, wd_arr, flik,
          beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
      int rem[4];
      int nrem = 0;
      for (int k = 0; k < 4; ++k) if (j0[k] < j1[k]) rem[nrem++] = k;
      int rk = 0;
      while (rk + 1 < nrem) {
        const int a = rem[rk], b = rem[rk + 1];
        tanaka_pair_row_run_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
            j0[a], j1[a], j0[b], j1[b], fp_env_ok, image, mean, variance, scales,
            br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
        if (j0[a] < j1[a]) tanaka_single_row_run_v23<ALL_FACES_UNIT>(j0[a], j1[a], fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
        if (j0[b] < j1[b]) tanaka_single_row_run_v23<ALL_FACES_UNIT>(j0[b], j1[b], fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
        rk += 2;
      }
      if (rk < nrem) {
        const int a = rem[rk];
        tanaka_single_row_run_v23<ALL_FACES_UNIT>(j0[a], j1[a], fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
      }
    }
    for (; ri + 1 < rows.size(); ri += 2) {
      size_t ja = rows[ri].j0, ja1 = rows[ri].j1;
      size_t jb = rows[ri + 1].j0, jb1 = rows[ri + 1].j1;
      tanaka_pair_row_run_v23<ALL_FACES_UNIT, ALL_EDGES_EQUAL>(
          ja, ja1, jb, jb1, fp_env_ok, image, mean, variance, scales,
          br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
      if (ja < ja1) tanaka_single_row_run_v23<ALL_FACES_UNIT>(ja, ja1, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
      if (jb < jb1) tanaka_single_row_run_v23<ALL_FACES_UNIT>(jb, jb1, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
    }
#endif
    for (; ri < rows.size(); ++ri) {
      tanaka_single_row_run_v23<ALL_FACES_UNIT>(
          rows[ri].j0, rows[ri].j1, fp_env_ok, image, mean, variance, scales,
          br, bms, offsets, wd_arr, flik, beta, center, n_sq, inv_scale, paos, simd_total, simd_fallbacks);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Native Fortran-Order `[z][y][x]` Double-Cone Cache & Paired AVX-512 X-Line
// ---------------------------------------------------------------------------
struct DoubleConeCacheF_V23 {
  uint64_t mask_epoch = 0;
  const uint8_t* mask_ptr = nullptr;
  int nx = 0, ny = 0, nz = 0, rx_k = -1, ry_k = -1, rz_k = -1;
  std::vector<uint8_t> mask_copy;

  // Indexed by zy = z * ny + y (size nz * ny)
  std::vector<int16_t> x_src_lo, x_src_hi;
  std::vector<int16_t> x1_bwd_lo, x1_bwd_hi;
  std::vector<int16_t> x0_bwd_lo, x0_bwd_hi;
  std::vector<int16_t> x_fwd_0_lo, x_fwd_0_hi;
  std::vector<int16_t> x0_act_lo, x0_act_hi;
  std::vector<int16_t> x_fwd_1_lo, x_fwd_1_hi;
  std::vector<int16_t> x1_act_lo, x1_act_hi;

  // Per-y slab bounds for Pass 2 (Z-axis)
  std::vector<int16_t> z_out_lo, z_out_hi;
  std::vector<int16_t> x_y_lo, x_y_hi;

  void ensure(const uint8_t* mask_f, int nx_in, int ny_in, int nz_in,
              int rad_x, int rad_y, int rad_z, uint64_t epoch_in) {
    const size_t n = static_cast<size_t>(int64_t(nx_in) * ny_in * nz_in);
    const size_t nzy = static_cast<size_t>(nz_in) * static_cast<size_t>(ny_in);
    if (epoch_in != 0 && epoch_in == mask_epoch && mask_ptr == mask_f &&
        nx == nx_in && ny == ny_in && nz == nz_in &&
        rx_k == rad_x && ry_k == rad_y && rz_k == rad_z && x_src_lo.size() == nzy) {
      return;
    }
    if (epoch_in == 0 && mask_ptr == mask_f && nx == nx_in && ny == ny_in && nz == nz_in &&
        rx_k == rad_x && ry_k == rad_y && rz_k == rad_z &&
        mask_copy.size() == n && x_src_lo.size() == nzy &&
        (n == 0 || std::memcmp(mask_copy.data(), mask_f, n) == 0)) {
      return;
    }

    mask_epoch = epoch_in;
    mask_ptr = mask_f;
    if (epoch_in == 0) mask_copy.assign(mask_f, mask_f + n);
    else mask_copy.clear();
    nx = nx_in; ny = ny_in; nz = nz_in; rx_k = rad_x; ry_k = rad_y; rz_k = rad_z;

    const int16_t nx16 = static_cast<int16_t>(nx);
    x_src_lo.assign(nzy, nx16);   x_src_hi.assign(nzy, -1);
    x1_bwd_lo.assign(nzy, nx16);  x1_bwd_hi.assign(nzy, -1);
    x0_bwd_lo.assign(nzy, nx16);  x0_bwd_hi.assign(nzy, -1);
    x_fwd_0_lo.assign(nzy, nx16); x_fwd_0_hi.assign(nzy, -1);
    x0_act_lo.assign(nzy, nx16);  x0_act_hi.assign(nzy, -1);
    x_fwd_1_lo.assign(nzy, nx16); x_fwd_1_hi.assign(nzy, -1);
    x1_act_lo.assign(nzy, nx16);  x1_act_hi.assign(nzy, -1);
    z_out_lo.assign(static_cast<size_t>(ny), static_cast<int16_t>(nz));
    z_out_hi.assign(static_cast<size_t>(ny), -1);
    x_y_lo.assign(static_cast<size_t>(ny), nx16);
    x_y_hi.assign(static_cast<size_t>(ny), -1);

    const int64_t f_plane = int64_t(nx) * ny;
    #pragma omp parallel
    {
      // Step 1: exact source x-span [x_src_lo, x_src_hi] & forward X-dilated x_fwd_0 per (z, y)
      #pragma omp for collapse(2) schedule(static)
      for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
          const uint8_t* mrow = mask_f + int64_t(z) * f_plane + int64_t(y) * nx;
          int lo = nx, hi = -1;
          for (int x = 0; x < nx; ++x) {
            if (mrow[x]) { if (x < lo) lo = x; hi = x; }
          }
          const size_t zy = static_cast<size_t>(z) * ny + y;
          x_src_lo[zy] = static_cast<int16_t>(lo);
          x_src_hi[zy] = static_cast<int16_t>(hi);
          if (hi >= lo) {
            x_fwd_0_lo[zy] = static_cast<int16_t>(std::max(0, lo - rad_x));
            x_fwd_0_hi[zy] = static_cast<int16_t>(std::min(nx - 1, hi + rad_x));
          }
        }
      }

      // Step 2: Z-dilated backward x1_bwd per (z, y) AND per-y slab bounds
      #pragma omp for schedule(static)
      for (int y = 0; y < ny; ++y) {
        int zlo_y = nz, zhi_y = -1, xlo_y = nx, xhi_y = -1;
        for (int z = 0; z < nz; ++z) {
          const size_t zy = static_cast<size_t>(z) * ny + y;
          if (x_src_hi[zy] >= x_src_lo[zy]) {
            if (z < zlo_y) zlo_y = z;
            zhi_y = z;
            if (x_src_lo[zy] < xlo_y) xlo_y = x_src_lo[zy];
            if (x_src_hi[zy] > xhi_y) xhi_y = x_src_hi[zy];
          }
          const int z_beg = std::max(0, z - rad_z), z_end = std::min(nz - 1, z + rad_z);
          int blo = nx, bhi = -1;
          for (int z2 = z_beg; z2 <= z_end; ++z2) {
            const size_t zy2 = static_cast<size_t>(z2) * ny + y;
            if (x_src_hi[zy2] >= x_src_lo[zy2]) {
              if (x_src_lo[zy2] < blo) blo = x_src_lo[zy2];
              if (x_src_hi[zy2] > bhi) bhi = x_src_hi[zy2];
            }
          }
          x1_bwd_lo[zy] = static_cast<int16_t>(blo);
          x1_bwd_hi[zy] = static_cast<int16_t>(bhi);
        }
        z_out_lo[static_cast<size_t>(y)] = static_cast<int16_t>(zlo_y);
        z_out_hi[static_cast<size_t>(y)] = static_cast<int16_t>(zhi_y);
        x_y_lo[static_cast<size_t>(y)] = static_cast<int16_t>(xlo_y);
        x_y_hi[static_cast<size_t>(y)] = static_cast<int16_t>(xhi_y);
      }

      // Step 3: Y-dilated x0_bwd, x_fwd_1, and double-cone intersections x0_act & x1_act
      #pragma omp for collapse(2) schedule(static)
      for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
          const int y_beg = std::max(0, y - rad_y), y_end = std::min(ny - 1, y + rad_y);
          const size_t zb = static_cast<size_t>(z) * ny;
          int b0_lo = nx, b0_hi = -1, f1_lo = nx, f1_hi = -1;
          for (int y2 = y_beg; y2 <= y_end; ++y2) {
            if (x1_bwd_hi[zb + y2] >= x1_bwd_lo[zb + y2]) {
              if (x1_bwd_lo[zb + y2] < b0_lo) b0_lo = x1_bwd_lo[zb + y2];
              if (x1_bwd_hi[zb + y2] > b0_hi) b0_hi = x1_bwd_hi[zb + y2];
            }
            if (x_fwd_0_hi[zb + y2] >= x_fwd_0_lo[zb + y2]) {
              if (x_fwd_0_lo[zb + y2] < f1_lo) f1_lo = x_fwd_0_lo[zb + y2];
              if (x_fwd_0_hi[zb + y2] > f1_hi) f1_hi = x_fwd_0_hi[zb + y2];
            }
          }
          x0_bwd_lo[zb + y] = static_cast<int16_t>(b0_lo);
          x0_bwd_hi[zb + y] = static_cast<int16_t>(b0_hi);
          x_fwd_1_lo[zb + y] = static_cast<int16_t>(f1_lo);
          x_fwd_1_hi[zb + y] = static_cast<int16_t>(f1_hi);

          const int a0_lo = std::max<int>(b0_lo, x_fwd_0_lo[zb + y]);
          const int a0_hi = std::min<int>(b0_hi, x_fwd_0_hi[zb + y]);
          if (a0_hi >= a0_lo) {
            x0_act_lo[zb + y] = static_cast<int16_t>(a0_lo);
            x0_act_hi[zb + y] = static_cast<int16_t>(a0_hi);
          }

          const int a1_lo = std::max<int>(x1_bwd_lo[zb + y], f1_lo);
          const int a1_hi = std::min<int>(x1_bwd_hi[zb + y], f1_hi);
          if (a1_hi >= a1_lo) {
            x1_act_lo[zb + y] = static_cast<int16_t>(a1_lo);
            x1_act_hi[zb + y] = static_cast<int16_t>(a1_hi);
          }
        }
      }
    }
  }
};

inline DoubleConeCacheF_V23& shared_double_cone_f_v23() {
  static DoubleConeCacheF_V23 c;
  return c;
}

// Paired unit-stride L1d AVX-512 1D X-convolution over contiguous [t_first .. t_last]!
static inline void run_xline_pair_v23(
    float* dst0, float* dst1,
    const float* pad0_base, const float* pad1_base,
    const double* kw, int nt, int len, bool fix_nz) {
  int s = 0;
#if defined(__AVX512F__)
  const __m256 v_pzero = _mm256_setzero_ps();
  for (; s + 32 <= len; s += 32) {
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps(), r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
    for (int t = 0; t < nt; ++t) {
      const __m512d vw = _mm512_set1_pd(kw[t]);
      const float* q0 = pad0_base + t + s;
      const float* q1 = pad1_base + t + s;
      c0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 0)), vw)));
      c1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c1), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 8)), vw)));
      c2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c2), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 16)), vw)));
      c3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c3), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q0 + 24)), vw)));
      r0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 0)), vw)));
      r1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r1), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 8)), vw)));
      r2 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r2), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 16)), vw)));
      r3 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r3), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q1 + 24)), vw)));
    }
    if (fix_nz) {
      c0 = _mm256_add_ps(c0, v_pzero); c1 = _mm256_add_ps(c1, v_pzero);
      c2 = _mm256_add_ps(c2, v_pzero); c3 = _mm256_add_ps(c3, v_pzero);
      r0 = _mm256_add_ps(r0, v_pzero); r1 = _mm256_add_ps(r1, v_pzero);
      r2 = _mm256_add_ps(r2, v_pzero); r3 = _mm256_add_ps(r3, v_pzero);
    }
    _mm256_storeu_ps(dst0 + s + 0, c0);  _mm256_storeu_ps(dst0 + s + 8, c1);
    _mm256_storeu_ps(dst0 + s + 16, c2); _mm256_storeu_ps(dst0 + s + 24, c3);
    _mm256_storeu_ps(dst1 + s + 0, r0);  _mm256_storeu_ps(dst1 + s + 8, r1);
    _mm256_storeu_ps(dst1 + s + 16, r2); _mm256_storeu_ps(dst1 + s + 24, r3);
  }
  for (; s + 8 <= len; s += 8) {
    __m256 c0 = _mm256_setzero_ps(), r0 = _mm256_setzero_ps();
    for (int t = 0; t < nt; ++t) {
      const __m512d vw = _mm512_set1_pd(kw[t]);
      c0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(c0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(pad0_base + t + s)), vw)));
      r0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(r0), _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(pad1_base + t + s)), vw)));
    }
    if (fix_nz) { c0 = _mm256_add_ps(c0, v_pzero); r0 = _mm256_add_ps(r0, v_pzero); }
    _mm256_storeu_ps(dst0 + s, c0);
    _mm256_storeu_ps(dst1 + s, r0);
  }
#endif
  for (; s < len; ++s) {
    float a0 = 0.0f, a1 = 0.0f;
    for (int t = 0; t < nt; ++t) {
      a0 = static_cast<float>(double(a0) + double(pad0_base[t + s]) * kw[t]);
      a1 = static_cast<float>(double(a1) + double(pad1_base[t + s]) * kw[t]);
    }
    if (fix_nz) { a0 += 0.0f; a1 += 0.0f; }
    dst0[s] = a0;
    dst1[s] = a1;
  }
}

// ---------------------------------------------------------------------------
// 4. K-Means Wave 6 Helpers: Open-Addressed 65K Hash Unique + In-Register AVX-512 Eval
// ---------------------------------------------------------------------------
struct HashSlot32 {
  uint32_t key;
  uint32_t cnt;  // 0 == EMPTY
};

#if defined(__AVX512F__)
// Pure in-register AVX-512 exact stock float32 posteriors for 8 voxels:
// - inv_2var = 0.5 / double(var) + 3-op binary64 midpoint guard (kills 3x vdivpd!)
// - Degree-5 Cody-Waite exp_avx512_cw5 + hoisted-MXCSR guard band 2^-30
// - 1x vdivpd (1.0 / double(vsum)) + 3x vmulpd + binary64 midpoint guard (kills 3x vdivps!)
// - Outputs kept in YMM registers vp0, vp1, vp2 (ZERO stack round-trips!)
static inline void eval_post8_reg_v23(
    __m256 vy, const float mu[4], const float var[4], const double inv_2var[3],
    const float sc[4], bool inv2v_ok, bool fp_env_ok,
    __m256& vp0, __m256& vp1, __m256& vp2) {
  const __m512d vhalf = _mm512_set1_pd(0.5);
  const __m512d vneg1 = _mm512_set1_pd(-1.0);
  const __m256 v_uf_lim = _mm256_set1_ps(104.5f);
  const __m256 v_zero_f = _mm256_setzero_ps();
  __m256 ev[3];

  for (int t = 0; t < 3; ++t) {
    const __m256 vd = _mm256_sub_ps(vy, _mm256_set1_ps(mu[t + 1]));
    const __m512d vdd = _mm512_cvtps_pd(vd);
    __m512d vq;
    if (__builtin_expect(inv2v_ok && fp_env_ok, 1)) {
      vq = _mm512_mul_pd(_mm512_mul_pd(vdd, vdd), _mm512_set1_pd(inv_2var[t]));
      const __mmask8 q_ok = binary64_midpoint_guard_avx512(vq, fp_env_ok);
      if (__builtin_expect(q_ok != 0xFF, 0)) {
        const __m512d vq_ex = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(vhalf, vdd), vdd),
                                            _mm512_set1_pd(double(var[t + 1])));
        vq = _mm512_mask_mov_pd(vq, ~q_ok, vq_ex);
      }
    } else {
      vq = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(vhalf, vdd), vdd),
                         _mm512_set1_pd(double(var[t + 1])));
    }
    const __m256 vg = _mm256_add_ps(_mm256_set1_ps(sc[t + 1]), _mm512_cvtpd_ps(vq));

    if (fp_env_ok && _mm256_cmp_ps_mask(vg, v_uf_lim, _CMP_GE_OQ) == 0xFF) {
      ev[t] = v_zero_f;
      continue;
    }
    const __m512d ve = exp_avx512_cw5(_mm512_mul_pd(vneg1, _mm512_cvtps_pd(vg)));
    __m256 vf;
    const __mmask8 safe = guard_band_rel_avx512_fast(ve, 0x1p-30, vf, fp_env_ok);
    if (__builtin_expect(safe == 0xFF, 1)) {
      ev[t] = vf;
    } else {
      alignas(32) float gs[8], out8[8];
      _mm256_store_ps(gs, vg);
      _mm256_store_ps(out8, vf);
      uint32_t bad = static_cast<uint32_t>(~safe) & 0xFFu;
      while (bad) {
        const int l = __builtin_ctz(bad); bad &= bad - 1;
        out8[l] = std::exp(-gs[l]);
      }
      ev[t] = _mm256_load_ps(out8);
    }
  }

  const __m256 vsum = _mm256_add_ps(_mm256_add_ps(ev[0], ev[1]), ev[2]);
  const __mmask8 pos = _mm256_cmp_ps_mask(vsum, v_zero_f, _CMP_GT_OQ);
  if (__builtin_expect(fp_env_ok && pos != 0, 1)) {
    const __m512d v_one = _mm512_set1_pd(1.0);
    const __m512d vsum_d = _mm512_mask_mov_pd(v_one, pos, _mm512_cvtps_pd(vsum));
    const __m512d vinv_s = _mm512_div_pd(v_one, vsum_d);
    __m256 p_out[3];
    for (int t = 0; t < 3; ++t) {
      const __m512d vp_d = _mm512_mul_pd(_mm512_cvtps_pd(ev[t]), vinv_s);
      const __mmask8 p_ok = binary64_midpoint_guard_avx512(vp_d, fp_env_ok);
      __m256 pf = _mm256_mask_mov_ps(ev[t], pos, _mm512_cvtpd_ps(vp_d));
      const __mmask8 bad = pos & (~p_ok);
      if (__builtin_expect(bad != 0, 0)) {
        pf = _mm256_mask_div_ps(pf, bad, ev[t], vsum);
      }
      p_out[t] = pf;
    }
    vp0 = p_out[0]; vp1 = p_out[1]; vp2 = p_out[2];
  } else {
    vp0 = _mm256_mask_div_ps(ev[0], pos, ev[0], vsum);
    vp1 = _mm256_mask_div_ps(ev[1], pos, ev[1], vsum);
    vp2 = _mm256_mask_div_ps(ev[2], pos, ev[2], vsum);
  }
}
#endif

// ---------------------------------------------------------------------------
// 5. Async Disjoint Output Write Arenas & Deep-Copied Rest7 Snapshot
// ---------------------------------------------------------------------------
struct PackWriteArenaPve1 {
  fast21::UninitBuf raw_buf;
  fast21::UninitBuf comp_chunks[8];
};

struct PackWriteArenaRest7 {
  fast21::UninitBuf raw_buf[7];
  fast21::UninitBuf comp_task[13];  // 4 restore + 4 bias + 5 single-member (seg,pveseg,mix,pve0,pve2)
};

struct Rest7Snapshot {
  std::mutex mtx;
  bool valid = false;
  bool has_orig_f = false;
  int fx = 0, fy = 0, fz = 0;
  int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
  int reverse_x = 0, ext_is_poszero = 1;
  int64_t nfi = 0;
  fast22m::AlignedUninitArena<float> orig_f;  // populated only when has_orig_f == true
  fast22m::AlignedUninitArena<float> data_f;
  fast22m::AlignedUninitArena<float> bias_f;
  fast22m::AlignedUninitArena<int32_t> seg_crop_f;
  fast22m::AlignedUninitArena<int32_t> pveseg_crop_f;
  fast22m::AlignedUninitArena<int32_t> hard_crop_f;
  fast22m::AlignedUninitArena<int64_t> fi;
  fast22m::AlignedUninitArena<float> values_pve0;
  fast22m::AlignedUninitArena<float> values_pve2;
  // Ordered as [0]=seg, [1]=pveseg, [2]=mix, [3]=restore, [4]=bias, [5]=pve_0, [6]=pve_2
  std::string paths[7];
  std::vector<uint8_t> hdrs[7];
};

inline Rest7Snapshot& shared_rest7_snapshot() {
  static Rest7Snapshot snap;
  return snap;
}

static inline bool atomic_write_chunks_v23(const char* path,
                                           const uint8_t* const* bufs,
                                           const size_t* lens,
                                           int nchunks) {
  static std::atomic<uint64_t> seq_ctr{0};
  const uint64_t seq = seq_ctr.fetch_add(1ULL, std::memory_order_relaxed);
  const std::string tmp = std::string(path) + ".tmp." + std::to_string(seq);
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = true;
  for (int i = 0; i < nchunks; ++i) {
    if (lens[i] > 0 && std::fwrite(bufs[i], 1, lens[i], f) != lens[i]) {
      ok = false;
      break;
    }
  }
  if (std::fclose(f) != 0) ok = false;
  if (ok && std::rename(tmp.c_str(), path) == 0) return true;
  std::remove(tmp.c_str());
  std::remove(path);
  return false;
}

}  // namespace fast23m

extern "C" {

// ---------------------------------------------------------------------------
// 1. Wave 6 Tanaka (`tanaka_dag_v23`)
// ---------------------------------------------------------------------------
void tanaka_dag_v23(const float* image, const uint8_t* mask, const float* mean, const float* variance,
                    float beta, const float* weights, int nx, int ny, int nz, int sweeps,
                    uint64_t mask_epoch, float* post_opt, int64_t* stats_out) {
  auto& sched = fast23m::shared_dag_v23();
  const auto& dag = sched.ensure(mask, nx, ny, nz, sweeps, mask_epoch);

  const int64_t n = int64_t(nx) * ny * nz;
  const size_t nb = sched.brain.size();
  const int64_t* br = sched.brain.data();
  const uint32_t* bms = sched.nb_bitmask.data();
  const int64_t* offsets = sched.offsets.data();

  auto& sp = fast22m::shared_paos_v22();
  bool need_zero_bg = false;
  fast19::Post4* paos_p = sp.ensure(static_cast<size_t>(n), mask_epoch, need_zero_bg);

  auto& rng = fast20::rng20();
  const bool can_jump_rng = fast21m::verify_jump_rng31_once(rng);
  fast20::InlineGlibcRng base_snap{};
  if (can_jump_rng) {
    base_snap = rng;
    const auto end_st = fast21m::jump_rng31(base_snap, static_cast<uint64_t>(nb) * 3ULL);
    for (int k = 0; k < 31; ++k) rng.tbl[k] = end_st.tbl[k];
    rng.fi = end_st.fi; rng.ri = end_st.ri;
  }

  double wd_arr[18];
  double w_max = 0.0;
  bool params_ok = (std::fegetround() == FE_TONEAREST) && std::isfinite(beta) && (beta >= 0.0f);
  for (int c = 1; c <= 3; ++c) {
    if (!std::isfinite(variance[c]) || !(variance[c] > 0.0f) || !std::isfinite(mean[c])) params_ok = false;
  }
  for (int d = 0; d < 18; ++d) {
    wd_arr[d] = double(weights[d]);
    if (!std::isfinite(wd_arr[d]) || wd_arr[d] < 0.0) params_ok = false;
    w_max += wd_arr[d];
  }
  const bool all_faces_unit = (wd_arr[2] == 1.0 && wd_arr[6] == 1.0 && wd_arr[8] == 1.0 &&
                               wd_arr[9] == 1.0 && wd_arr[11] == 1.0 && wd_arr[15] == 1.0);
  const double we0 = wd_arr[0];
  const bool all_edges_equal =
      (wd_arr[1] == we0 && wd_arr[3] == we0 && wd_arr[4] == we0 && wd_arr[5] == we0 &&
       wd_arr[7] == we0 && wd_arr[10] == we0 && wd_arr[12] == we0 && wd_arr[13] == we0 &&
       wd_arr[14] == we0 && wd_arr[16] == we0 && wd_arr[17] == we0);

  const double bx_max = double(beta) * w_max;
  const double center = 0.5 * bx_max;
  int n_sq = 0;
  double inv_scale = 1.0;
  while (n_sq < 2 && center * inv_scale > 0.185) { ++n_sq; inv_scale *= 0.5; }
  const bool estrin_range_ok = params_ok && (n_sq <= 2) && (center * inv_scale <= 0.185);
  const float scales[4] = {0.0f, logscale(variance[1]), logscale(variance[2]), logscale(variance[3])};

  static fast22m::AlignedUninitArena<fast22m::FactoredLik3_24> flik_arena;
  fast22m::FactoredLik3_24* flik_p = flik_arena.ensure(nb + 1);

  const int32_t n_act = static_cast<int32_t>(dag.tiles.size());
  static std::unique_ptr<std::atomic<int32_t>[]> dep_rem;
  static int32_t dep_rem_cap = 0;
  if (dep_rem_cap < n_act) {
    dep_rem.reset(new std::atomic<int32_t>[static_cast<size_t>(std::max<int32_t>(1, n_act))]);
    dep_rem_cap = n_act;
  }
  static fast23m::PriorityTileQueue ready_q;
  std::atomic<int32_t> tiles_left{n_act};

  int64_t simd_total = 0;
  int64_t simd_fallbacks = 0;

  #pragma omp parallel reduction(+:simd_total, simd_fallbacks)
  {
    // Hoist MXCSR + FE_TONEAREST check ONCE per worker thread (kills 36.6M stmxcsr stalls!)
    const bool fp_env_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();
    const int tid =
#ifdef _OPENMP
        omp_get_thread_num();
#else
        0;
#endif
    const int nthr =
#ifdef _OPENMP
        omp_get_num_threads();
#else
        1;
#endif

    if (need_zero_bg) {
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n; ++i) paos_p[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    if (can_jump_rng) {
      const size_t j_beg = (nb * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
      const size_t j_end = (nb * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
      fast21m::LocalRng31 lrng = fast21m::jump_rng31(base_snap, static_cast<uint64_t>(j_beg) * 3ULL);
      size_t j = j_beg;
#if defined(__AVX512F__)
      const __m512 v_rmax = _mm512_set1_ps(float(RAND_MAX));
      const __m512 v_zero = _mm512_setzero_ps();
      for (; j + 16 <= j_end; j += 16) {
        alignas(64) int32_t i0[16], i1[16], i2[16];
        for (int l = 0; l < 16; ++l) { i0[l] = lrng.next(); i1[l] = lrng.next(); i2[l] = lrng.next(); }
        const __m512 r0 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i0)), v_rmax);
        const __m512 r1 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i1)), v_rmax);
        const __m512 r2 = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_load_si512(i2)), v_rmax);
        const __m512 sum = _mm512_add_ps(_mm512_add_ps(r0, r1), r2);
        const __mmask16 pos = _mm512_cmp_ps_mask(sum, v_zero, _CMP_GT_OQ);
        alignas(64) float a0[16], a1[16], a2[16];
        _mm512_store_ps(a0, _mm512_mask_div_ps(r0, pos, r0, sum));
        _mm512_store_ps(a1, _mm512_mask_div_ps(r1, pos, r1, sum));
        _mm512_store_ps(a2, _mm512_mask_div_ps(r2, pos, r2, sum));
        for (int l = 0; l < 16; ++l) paos_p[br[j + l]] = {a0[l], a1[l], a2[l], 0.0f};
      }
#endif
      for (; j < j_end; ++j) {
        const float r0 = lrng.next() / float(RAND_MAX);
        const float r1 = lrng.next() / float(RAND_MAX);
        const float r2 = lrng.next() / float(RAND_MAX);
        const float sum = (r0 + r1) + r2;
        if (sum > 0.0f) paos_p[br[j]] = {r0 / sum, r1 / sum, r2 / sum, 0.0f};
        else paos_p[br[j]] = {r0, r1, r2, 0.0f};
      }
    } else {
      #pragma omp single
      {
        for (size_t j = 0; j < nb; ++j) {
          const float r0 = rng.next() / float(RAND_MAX);
          const float r1 = rng.next() / float(RAND_MAX);
          const float r2 = rng.next() / float(RAND_MAX);
          const float sum = (r0 + r1) + r2;
          if (sum > 0.0f) paos_p[br[j]] = {r0 / sum, r1 / sum, r2 / sum, 0.0f};
          else paos_p[br[j]] = {r0, r1, r2, 0.0f};
        }
      }
    }

    if (sweeps > 0 && n_act > 0) {
      #pragma omp for schedule(static)
      for (size_t j = 0; j < nb; j += 8) {
#if defined(__AVX512F__)
        if (estrin_range_ok && fp_env_ok && j + 8 <= nb) {
          alignas(32) float img8[8];
          for (int l = 0; l < 8; ++l) img8[l] = image[br[j + l]];
          const __m256 vy = _mm256_load_ps(img8);
          const __m512d vhalf = _mm512_set1_pd(0.5);
          const __m512d vctr = _mm512_set1_pd(center);
          const __m512d vbxm = _mm512_set1_pd(bx_max);
          const __m512d vlo_z = _mm512_set1_pd(-104.5);
          const __m512d vlo_a = _mm512_set1_pd(-690.0), vhi_a = _mm512_set1_pd(690.0);
          const __m512d vzero = _mm512_setzero_pd(), vm1 = _mm512_set1_pd(-1.0);
          alignas(64) double e_cls[3][8];
          for (int c = 0; c < 3; ++c) {
            const __m256 vd = _mm256_sub_ps(vy, _mm256_set1_ps(mean[c + 1]));
            const __m512d vdd = _mm512_cvtps_pd(vd);
            const __m512d vq = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(vhalf, vdd), vdd),
                                             _mm512_set1_pd(double(variance[c + 1])));
            const __m256 vg = _mm256_add_ps(_mm256_set1_ps(scales[c + 1]), _mm512_cvtpd_ps(vq));
            const __m512d vlc = _mm512_cvtps_pd(vg);
            const __mmask8 fin = _mm512_cmp_pd_mask(vlc, vlc, _CMP_ORD_Q);
            const __mmask8 is_z = fin & _mm512_cmp_pd_mask(_mm512_sub_pd(vbxm, vlc), vlo_z, _CMP_LT_OQ);
            const __m512d varg = _mm512_sub_pd(vctr, vlc);
            const __mmask8 in_rng = fin & (~is_z) &
                                    _mm512_cmp_pd_mask(varg, vlo_a, _CMP_GE_OQ) &
                                    _mm512_cmp_pd_mask(varg, vhi_a, _CMP_LE_OQ);
            const __m512d vsafe_arg = _mm512_mask_mov_pd(vzero, in_rng, varg);
            __m512d ve = fast22m::exp_avx512_cw7(vsafe_arg);
            ve = _mm512_mask_mov_pd(vm1, in_rng, ve);
            ve = _mm512_mask_mov_pd(ve, is_z, vzero);
            _mm512_store_pd(e_cls[c], ve);
          }
          for (int l = 0; l < 8; ++l) flik_p[j + l] = {e_cls[0][l], e_cls[1][l], e_cls[2][l]};
          continue;
        }
#endif
        const size_t j_end = std::min(nb, j + 8);
        for (size_t k = j; k < j_end; ++k) {
          const float img = image[br[k]];
          auto mk_e = [&](double lc) -> double {
            if (!estrin_range_ok || !fp_env_ok || !std::isfinite(lc)) return -1.0;
            if (bx_max - lc < -104.5) return 0.0;
            const double arg = center - lc;
            if (arg < -690.0 || arg > 690.0) return -1.0;
            return std::exp(arg);
          };
          flik_p[k] = {
            mk_e(double(gaussian(img, mean[1], variance[1], scales[1]))),
            mk_e(double(gaussian(img, mean[2], variance[2], scales[2]))),
            mk_e(double(gaussian(img, mean[3], variance[3], scales[3]))),
          };
        }
      }

      #pragma omp for schedule(static)
      for (int32_t u = 0; u < n_act; ++u) {
        dep_rem[static_cast<size_t>(u)].store(dag.init_dep[static_cast<size_t>(u)], std::memory_order_relaxed);
      }
      #pragma omp single
      {
        if (nb > 0) flik_p[nb] = {0.0, 0.0, 0.0};
        ready_q.reset(static_cast<size_t>(n_act) + 16u, dag.cp_prio.data());
        for (int32_t root : dag.roots) ready_q.push_unlocked(root);
        ready_q.count.store(static_cast<int32_t>(ready_q.heap.size()), std::memory_order_release);
        tiles_left.store(n_act, std::memory_order_release);
      }

      auto run_tile = [&](int32_t id) {
        const auto& tile = dag.tiles[static_cast<size_t>(id)];
        if (all_faces_unit && all_edges_equal) {
          fast23m::exec_tanaka_tile_v23<true, true>(
              tile, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks);
        } else if (all_faces_unit) {
          fast23m::exec_tanaka_tile_v23<true, false>(
              tile, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks);
        } else {
          fast23m::exec_tanaka_tile_v23<false, false>(
              tile, fp_env_ok, image, mean, variance, scales, br, bms, offsets, wd_arr, flik_p,
              beta, center, n_sq, inv_scale, paos_p, simd_total, simd_fallbacks);
        }
      };

      // Anti-hoarding priority-DAG worker: private local chain capped at <= 1 immediate successor!
      int32_t next_local = -1;
      while (tiles_left.load(std::memory_order_acquire) > 0) {
        int32_t id = -1;
        if (next_local >= 0) {
          id = next_local;
          next_local = -1;
        } else if (!ready_q.pop(id)) {
          _mm_pause();
          continue;
        }

        run_tile(id);

        int32_t best_local = -1;
        size_t best_prio = 0;
        int32_t push_buf[64];
        int n_push = 0;
        const uint32_t sb = dag.succ_beg[static_cast<size_t>(id)];
        const uint32_t se = dag.succ_beg[static_cast<size_t>(id + 1)];
        for (uint32_t ei = sb; ei < se; ++ei) {
          const int32_t sid = dag.succ_adj[ei];
          if (dep_rem[static_cast<size_t>(sid)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const size_t sprio = dag.cp_prio[static_cast<size_t>(sid)];
            if (best_local < 0) {
              best_local = sid;
              best_prio = sprio;
            } else if (sprio > best_prio) {
              if (n_push < 64) push_buf[n_push++] = best_local;
              else ready_q.push_batch(&best_local, 1);
              best_local = sid;
              best_prio = sprio;
            } else {
              if (n_push < 64) push_buf[n_push++] = sid;
              else ready_q.push_batch(&sid, 1);
            }
          }
        }
        if (n_push > 0) ready_q.push_batch(push_buf, n_push);
        next_local = best_local;
        tiles_left.fetch_sub(1, std::memory_order_release);
      }
      #pragma omp barrier
    } else {
      #pragma omp barrier
    }

    if (post_opt != nullptr) {
      if (need_zero_bg) {
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
          post_opt[i] = 0.0f;
          post_opt[n + i] = paos_p[i].p0;
          post_opt[2 * n + i] = paos_p[i].p1;
          post_opt[3 * n + i] = paos_p[i].p2;
        }
      } else {
        #pragma omp for schedule(static)
        for (size_t j = 0; j < nb; ++j) {
          const int64_t i = br[j];
          const auto& q = paos_p[i];
          post_opt[n + i] = q.p0;
          post_opt[2 * n + i] = q.p1;
          post_opt[3 * n + i] = q.p2;
        }
      }
    }
  }

  sp.mark_bg_zeroed(mask_epoch, static_cast<size_t>(n));
  if (stats_out) {
    stats_out[0] = simd_total;
    stats_out[1] = simd_fallbacks;
  }
}

// ---------------------------------------------------------------------------
// 2. Native Fortran-Order `[z][y][x]` Bias Inputs & 3-Axis Double-Cone Convolution
// ---------------------------------------------------------------------------
void bias_inputs_f_aos_v23(const float* y_f, const float* post_f_opt, const uint8_t* mask_f,
                           int nx, int ny, int nz,
                           const float* mean, const float* variance,
                           float* covariance_f, float* residual_f) {
  const int64_t n = int64_t(nx) * ny * nz;
  const fast19::Post4* paos = (post_f_opt == nullptr) ? fast22m::shared_paos_v22().buf.ptr : nullptr;
  const float m1 = mean[1], m2 = mean[2], m3 = mean[3];
  const float v1 = variance[1], v2 = variance[2], v3 = variance[3];

  #pragma omp parallel for schedule(static)
  for (int64_t fi = 0; fi < n; ++fi) {
    float a = 0.0f, b = 0.0f;
    if (mask_f[fi]) {
      const float yv = y_f[fi];
      float p1, p2, p3;
      if (paos) {
        const auto& q = paos[fi];
        p1 = q.p0; p2 = q.p1; p3 = q.p2;
      } else {
        p1 = post_f_opt[n + fi];
        p2 = post_f_opt[2 * n + fi];
        p3 = post_f_opt[3 * n + fi];
      }
      const float t1 = p1 / v1; a += t1; b += t1 * (yv - m1);
      const float t2 = p2 / v2; a += t2; b += t2 * (yv - m2);
      const float t3 = p3 / v3; a += t3; b += t3 * (yv - m3);
    }
    covariance_f[fi] = a;
    residual_f[fi] = b;
  }
}

void convolve_bias_pair_f_v23(float* cov_f, float* res_f,
                              const double* kx, int lx,
                              const double* ky, int ly,
                              const double* kz, int lz,
                              const uint8_t* mask_f, const int64_t* active_fi, int64_t m,
                              int nx, int ny, int nz, uint64_t mask_epoch,
                              float* bias_f_out, const float* logimg_f_opt, float* corrected_f_opt,
                              double* sub_timings_out) {
  const auto t_c0 = std::chrono::steady_clock::now();
  const int64_t n = int64_t(nx) * ny * nz;
  const int64_t f_plane = int64_t(nx) * ny;
  const int rx = (lx - 1) / 2, ry = (ly - 1) / 2, rz = (lz - 1) / 2;

  auto ker_ok = [](const double* w, int cnt) {
    if (cnt <= 0 || (cnt % 2) == 0) return false;
    for (int j = 0; j < cnt; ++j) {
      if (!std::isfinite(w[j]) || w[j] < 0.0 || std::signbit(w[j])) return false;
    }
    return true;
  };
  const bool use_cone = (mask_f != nullptr) && ker_ok(kx, lx) && ker_ok(ky, ly) && ker_ok(kz, lz);

  static fast22m::AlignedUninitArena<float> tmp0_arena, tmp1_arena;
  float* tmp0_f = tmp0_arena.ensure(static_cast<size_t>(n));
  float* tmp1_f = tmp1_arena.ensure(static_cast<size_t>(n));

  if (!use_cone) {
    // Exact Fortran-order fallback for arbitrary kernels (X -> Y -> Z)
    auto conv_f_axis = [](const float* in, float* out, const double* w, int lw,
                          int ax, int nx_, int ny_, int nz_) {
      const int r = (lw - 1) / 2;
      const int64_t pl = int64_t(nx_) * ny_;
      #pragma omp parallel for collapse(2) schedule(static)
      for (int z = 0; z < nz_; ++z) {
        for (int y = 0; y < ny_; ++y) {
          for (int x = 0; x < nx_; ++x) {
            float acc = 0.0f;
            if (ax == 0) {
              const float* row = in + int64_t(z) * pl + int64_t(y) * nx_;
              for (int j = 0; j < lw; ++j) {
                const int p = x + j - r;
                const float v = (p >= 0 && p < nx_) ? row[p] : 0.0f;
                acc = static_cast<float>(double(acc) + double(v) * w[j]);
              }
            } else if (ax == 1) {
              const int64_t base = int64_t(z) * pl + x;
              for (int j = 0; j < lw; ++j) {
                const int p = y + j - r;
                const float v = (p >= 0 && p < ny_) ? in[base + int64_t(p) * nx_] : 0.0f;
                acc = static_cast<float>(double(acc) + double(v) * w[j]);
              }
            } else {
              const int64_t base = int64_t(y) * nx_ + x;
              for (int j = 0; j < lw; ++j) {
                const int p = z + j - r;
                const float v = (p >= 0 && p < nz_) ? in[int64_t(p) * pl + base] : 0.0f;
                acc = static_cast<float>(double(acc) + double(v) * w[j]);
              }
            }
            out[int64_t(z) * pl + int64_t(y) * nx_ + x] = acc;
          }
        }
      }
    };
    conv_f_axis(cov_f, tmp0_f, kx, lx, 0, nx, ny, nz);
    conv_f_axis(tmp0_f, cov_f, ky, ly, 1, nx, ny, nz);
    conv_f_axis(cov_f, tmp0_f, kz, lz, 2, nx, ny, nz);
    conv_f_axis(res_f, tmp1_f, kx, lx, 0, nx, ny, nz);
    conv_f_axis(tmp1_f, res_f, ky, ly, 1, nx, ny, nz);
    conv_f_axis(res_f, tmp1_f, kz, lz, 2, nx, ny, nz);
    const auto t_c1 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      bias_f_out[i] = (mask_f && mask_f[i] && tmp0_f[i] != 0.0f) ? (tmp1_f[i] / tmp0_f[i]) : 0.0f;
    }
    constexpr int64_t CHUNK = 10001;
    const int64_t nbc = (m + CHUNK - 1) / CHUNK;
    double sum = 0.0;
    for (int64_t b = 0; b < nbc; ++b) {
      const int64_t lo = b * CHUNK, hi = std::min(m, lo + CHUNK);
      double acc = 0.0;
      for (int64_t k = lo; k < hi; ++k) acc += bias_f_out[active_fi[k]];
      sum += acc;
    }
    const float sm = static_cast<float>(sum / m);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      bias_f_out[i] = (mask_f && mask_f[i]) ? (bias_f_out[i] - sm) : 0.0f;
      if (logimg_f_opt && corrected_f_opt) corrected_f_opt[i] = logimg_f_opt[i] - bias_f_out[i];
    }
    const auto t_c2 = std::chrono::steady_clock::now();
    if (sub_timings_out) {
      sub_timings_out[0] = std::chrono::duration<double>(t_c1 - t_c0).count();
      sub_timings_out[1] = std::chrono::duration<double>(t_c2 - t_c1).count();
    }
    return;
  }

  auto& cone = fast23m::shared_double_cone_f_v23();
  cone.ensure(mask_f, nx, ny, nz, rx, ry, rz, mask_epoch);

  constexpr int64_t CHUNK = 10001;
  const int64_t nb_chunks = (m + CHUNK - 1) / CHUNK;
  static std::vector<double> partials;
  if (static_cast<int64_t>(partials.size()) < nb_chunks) partials.resize(static_cast<size_t>(nb_chunks));
  float shared_mean = 0.0f;
  std::chrono::steady_clock::time_point t_conv_end;

  // SINGLE `#pragma omp parallel` region covering:
  //   Pass 0 (X-axis, L1d unit-stride) -> Pass 1 (Y-axis, per-z L2-hot) ->
  //   Pass 2 (Z-axis, per-y packed L2-hot slab + fused div -> bias_f_out) ->
  //   Pass 3 (exact CHUNK=10001 mean + center + fused corrected_f)!
  #pragma omp parallel
  {
    const size_t max_k = static_cast<size_t>(std::max({lx, ly, lz}));
    std::vector<const float*> s0(max_k), s1(max_k);
    std::vector<int16_t> tx_lo(max_k), tx_hi(max_k);
    std::vector<float> pad0(static_cast<size_t>(nx + lx), 0.0f);
    std::vector<float> pad1(static_cast<size_t>(nx + lx), 0.0f);
    std::vector<float> slab0, slab1;
    std::vector<int16_t> slab_lo(static_cast<size_t>(nz));
    std::vector<int16_t> slab_hi(static_cast<size_t>(nz));
    std::vector<float> zrow0(static_cast<size_t>((nx + 7) & ~7));
    std::vector<float> zrow1(static_cast<size_t>((nx + 7) & ~7));

    // Pass 0: X-axis (cov_f, res_f -> tmp0_f, tmp1_f), 100% L1d unit-stride!
    #pragma omp for collapse(2) schedule(dynamic, 16)
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        const size_t zy = static_cast<size_t>(z) * ny + y;
        const int blo = cone.x0_bwd_lo[zy], bhi = cone.x0_bwd_hi[zy];
        if (bhi < blo) continue;
        const int64_t row = int64_t(z) * f_plane + int64_t(y) * nx;
        const int alo = cone.x0_act_lo[zy], ahi = cone.x0_act_hi[zy];
        if (ahi < alo) {
          std::memset(tmp0_f + row + blo, 0, static_cast<size_t>(bhi - blo + 1) * sizeof(float));
          std::memset(tmp1_f + row + blo, 0, static_cast<size_t>(bhi - blo + 1) * sizeof(float));
          continue;
        }
        if (alo > blo) {
          std::memset(tmp0_f + row + blo, 0, static_cast<size_t>(alo - blo) * sizeof(float));
          std::memset(tmp1_f + row + blo, 0, static_cast<size_t>(alo - blo) * sizeof(float));
        }
        if (ahi < bhi) {
          std::memset(tmp0_f + row + ahi + 1, 0, static_cast<size_t>(bhi - ahi) * sizeof(float));
          std::memset(tmp1_f + row + ahi + 1, 0, static_cast<size_t>(bhi - ahi) * sizeof(float));
        }

        const int slo = cone.x_src_lo[zy], shi = cone.x_src_hi[zy];
        const int t_first = std::max(0, rx + slo - ahi);
        const int t_last = std::min(lx - 1, rx + shi - alo);
        if (t_first > t_last) {
          std::memset(tmp0_f + row + alo, 0, static_cast<size_t>(ahi - alo + 1) * sizeof(float));
          std::memset(tmp1_f + row + alo, 0, static_cast<size_t>(ahi - alo + 1) * sizeof(float));
          continue;
        }
        // Populate L1d padded row with exact +0.0f outside [slo .. shi]
        const int pad_need_lo = alo + t_first;
        const int pad_need_hi = ahi + t_last;
        const int src_pad_lo = rx + slo;
        const int src_pad_hi = rx + shi;
        if (pad_need_lo < src_pad_lo) {
          std::memset(pad0.data() + pad_need_lo, 0, static_cast<size_t>(src_pad_lo - pad_need_lo) * sizeof(float));
          std::memset(pad1.data() + pad_need_lo, 0, static_cast<size_t>(src_pad_lo - pad_need_lo) * sizeof(float));
        }
        std::memcpy(pad0.data() + src_pad_lo, cov_f + row + slo, static_cast<size_t>(shi - slo + 1) * sizeof(float));
        std::memcpy(pad1.data() + src_pad_lo, res_f + row + slo, static_cast<size_t>(shi - slo + 1) * sizeof(float));
        if (pad_need_hi > src_pad_hi) {
          std::memset(pad0.data() + src_pad_hi + 1, 0, static_cast<size_t>(pad_need_hi - src_pad_hi) * sizeof(float));
          std::memset(pad1.data() + src_pad_hi + 1, 0, static_cast<size_t>(pad_need_hi - src_pad_hi) * sizeof(float));
        }
        fast23m::run_xline_pair_v23(
            tmp0_f + row + alo, tmp1_f + row + alo,
            pad0.data() + pad_need_lo, pad1.data() + pad_need_lo,
            kx + t_first, t_last - t_first + 1, ahi - alo + 1, (t_last + 1 < lx));
      }
    }

    // Pass 1: Y-axis (tmp0_f, tmp1_f -> cov_f, res_f), 1 core per z-slice (~200 KB L2-hot!)
    #pragma omp for schedule(dynamic, 1)
    for (int z = 0; z < nz; ++z) {
      const size_t zb = static_cast<size_t>(z) * ny;
      const int64_t z_off = int64_t(z) * f_plane;
      for (int y = 0; y < ny; ++y) {
        const size_t zy = zb + y;
        const int blo = cone.x1_bwd_lo[zy], bhi = cone.x1_bwd_hi[zy];
        if (bhi < blo) continue;
        const int64_t row = z_off + int64_t(y) * nx;
        const int alo = cone.x1_act_lo[zy], ahi = cone.x1_act_hi[zy];
        if (ahi < alo) {
          std::memset(cov_f + row + blo, 0, static_cast<size_t>(bhi - blo + 1) * sizeof(float));
          std::memset(res_f + row + blo, 0, static_cast<size_t>(bhi - blo + 1) * sizeof(float));
          continue;
        }
        if (alo > blo) {
          std::memset(cov_f + row + blo, 0, static_cast<size_t>(alo - blo) * sizeof(float));
          std::memset(res_f + row + blo, 0, static_cast<size_t>(alo - blo) * sizeof(float));
        }
        if (ahi < bhi) {
          std::memset(cov_f + row + ahi + 1, 0, static_cast<size_t>(bhi - ahi) * sizeof(float));
          std::memset(res_f + row + ahi + 1, 0, static_cast<size_t>(bhi - ahi) * sizeof(float));
        }
        const int j_lo = std::max(0, ry - y);
        const int j_hi = std::min(ly, ny - y + ry);
        const int ntaps = j_hi - j_lo;
        for (int t = 0; t < ntaps; ++t) {
          const int y2 = y + (j_lo + t - ry);
          s0[t] = tmp0_f + z_off + int64_t(y2) * nx;
          s1[t] = tmp1_f + z_off + int64_t(y2) * nx;
          tx_lo[t] = cone.x_fwd_0_lo[zb + y2];
          tx_hi[t] = cone.x_fwd_0_hi[zb + y2];
        }
        fast22m::run_slice_pair_pruned(cov_f + row, res_f + row, s0.data(), s1.data(),
                                       ky + j_lo, tx_lo.data(), tx_hi.data(), ntaps,
                                       alo, ahi + 1, j_hi < ly);
      }
    }

    // Pass 2: Z-axis fused with bias_finish (cov_f, res_f -> bias_f_out directly in Fortran order!)
    // Parallel over y: pack active (z, x) slab (<= ~200 KB L2-hot!) and run paired AVX-512 along x!
    #pragma omp for schedule(dynamic, 1)
    for (int y = 0; y < ny; ++y) {
      const int zo_lo = cone.z_out_lo[static_cast<size_t>(y)];
      const int zo_hi = cone.z_out_hi[static_cast<size_t>(y)];
      if (zo_hi < zo_lo) continue;

      const int x_ylo = cone.x_y_lo[static_cast<size_t>(y)];
      const int x_yhi = cone.x_y_hi[static_cast<size_t>(y)];
      const int xw = x_yhi - x_ylo + 1;
      const int xw_pad = (xw + 7) & ~7;
      const int zi_lo = std::max(0, zo_lo - rz);
      const int zi_hi = std::min(nz - 1, zo_hi + rz);
      const int nz_in = zi_hi - zi_lo + 1;
      const size_t slab_sz = static_cast<size_t>(nz_in) * static_cast<size_t>(xw_pad);
      if (slab0.size() < slab_sz) {
        slab0.resize(slab_sz);
        slab1.resize(slab_sz);
      }

      // Pack active (z, x) slab into contiguous L2-hot buffers (100% initialized everywhere!)
      for (int z = zi_lo; z <= zi_hi; ++z) {
        const size_t zy = static_cast<size_t>(z) * ny + y;
        const int sz_idx = z - zi_lo;
        float* d0 = slab0.data() + static_cast<size_t>(sz_idx) * xw_pad;
        float* d1 = slab1.data() + static_cast<size_t>(sz_idx) * xw_pad;
        const int alo = cone.x1_act_lo[zy], ahi = cone.x1_act_hi[zy];
        const int clo = std::max(alo, x_ylo);
        const int chi = std::min(ahi, x_yhi);
        if (chi < clo) {
          std::memset(d0, 0, static_cast<size_t>(xw_pad) * sizeof(float));
          std::memset(d1, 0, static_cast<size_t>(xw_pad) * sizeof(float));
          slab_lo[static_cast<size_t>(sz_idx)] = static_cast<int16_t>(xw);
          slab_hi[static_cast<size_t>(sz_idx)] = -1;
        } else {
          const int off_l = clo - x_ylo;
          const int clen = chi - clo + 1;
          if (off_l > 0) {
            std::memset(d0, 0, static_cast<size_t>(off_l) * sizeof(float));
            std::memset(d1, 0, static_cast<size_t>(off_l) * sizeof(float));
          }
          const int64_t row = int64_t(z) * f_plane + int64_t(y) * nx;
          std::memcpy(d0 + off_l, cov_f + row + clo, static_cast<size_t>(clen) * sizeof(float));
          std::memcpy(d1 + off_l, res_f + row + clo, static_cast<size_t>(clen) * sizeof(float));
          const int rem_r = xw_pad - (off_l + clen);
          if (rem_r > 0) {
            std::memset(d0 + off_l + clen, 0, static_cast<size_t>(rem_r) * sizeof(float));
            std::memset(d1 + off_l + clen, 0, static_cast<size_t>(rem_r) * sizeof(float));
          }
          slab_lo[static_cast<size_t>(sz_idx)] = static_cast<int16_t>(off_l);
          slab_hi[static_cast<size_t>(sz_idx)] = static_cast<int16_t>(off_l + clen - 1);
        }
      }

      // Convolve along Z using L2-hot slab + fused division directly into bias_f_out!
      for (int z = zo_lo; z <= zo_hi; ++z) {
        const size_t zy = static_cast<size_t>(z) * ny + y;
        const int slo = cone.x_src_lo[zy], shi = cone.x_src_hi[zy];
        if (shi < slo) continue;
        const int j_lo = std::max(0, rz - z);
        const int j_hi = std::min(lz, nz - z + rz);
        const int ntaps = j_hi - j_lo;
        for (int t = 0; t < ntaps; ++t) {
          const int sz2 = (z + (j_lo + t - rz)) - zi_lo;
          s0[t] = slab0.data() + static_cast<size_t>(sz2) * xw_pad;
          s1[t] = slab1.data() + static_cast<size_t>(sz2) * xw_pad;
          tx_lo[t] = slab_lo[static_cast<size_t>(sz2)];
          tx_hi[t] = slab_hi[static_cast<size_t>(sz2)];
        }
        const int rel_lo = slo - x_ylo;
        const int rel_hi = shi - x_ylo + 1;
        fast22m::run_slice_pair_pruned(zrow0.data(), zrow1.data(), s0.data(), s1.data(),
                                       kz + j_lo, tx_lo.data(), tx_hi.data(), ntaps,
                                       rel_lo, rel_hi, j_hi < lz);
        float* bdst = bias_f_out + int64_t(z) * f_plane + int64_t(y) * nx + x_ylo;
        int sx = rel_lo;
#if defined(__AVX512F__)
        const __m256 vzero = _mm256_setzero_ps();
        for (; sx + 8 <= rel_hi; sx += 8) {
          const __m256 vcv = _mm256_loadu_ps(zrow0.data() + sx);
          const __m256 vrv = _mm256_loadu_ps(zrow1.data() + sx);
          const __mmask8 nz_m = _mm256_cmp_ps_mask(vcv, vzero, _CMP_NEQ_UQ);
          _mm256_storeu_ps(bdst + sx, _mm256_maskz_div_ps(nz_m, vrv, vcv));
        }
#endif
        for (; sx < rel_hi; ++sx) {
          const float cv = zrow0[static_cast<size_t>(sx)];
          bdst[sx] = (cv != 0.0f) ? (zrow1[static_cast<size_t>(sx)] / cv) : 0.0f;
        }
      }
    }

    #pragma omp single
    { t_conv_end = std::chrono::steady_clock::now(); }

    // Pass 3: Exact CHUNK=10001 mean reduction + center + fused logimg - bias -> corrected_f!
    #pragma omp for schedule(static)
    for (int64_t b = 0; b < nb_chunks; ++b) {
      const int64_t lo = b * CHUNK;
      const int64_t hi = std::min(m, lo + CHUNK);
      double acc = 0.0;
      for (int64_t k = lo; k < hi; ++k) acc += bias_f_out[active_fi[k]];
      partials[static_cast<size_t>(b)] = acc;
    }
    #pragma omp single
    {
      double sum = 0.0;
      for (int64_t b = 0; b < nb_chunks; ++b) sum += partials[static_cast<size_t>(b)];
      shared_mean = static_cast<float>(sum / m);
    }
    if (logimg_f_opt && corrected_f_opt) {
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n; ++i) {
        const float bf = mask_f[i] ? (bias_f_out[i] - shared_mean) : 0.0f;
        bias_f_out[i] = bf;
        corrected_f_opt[i] = logimg_f_opt[i] - bf;
      }
    } else {
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n; ++i) {
        bias_f_out[i] = mask_f[i] ? (bias_f_out[i] - shared_mean) : 0.0f;
      }
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  if (sub_timings_out) {
    sub_timings_out[0] = std::chrono::duration<double>(t_conv_end - t_c0).count();
    sub_timings_out[1] = std::chrono::duration<double>(t_end - t_conv_end).count();
  }
}

// ---------------------------------------------------------------------------
// 3. Wave 6 K-Means (`kmeans_v23`)
// ---------------------------------------------------------------------------
int kmeans_v23(const float* yy, const int64_t* fi, int64_t nb, int64_t nvox, int64_t full_nvox,
               float* mu_out, float* var_out, float* post_f_opt, int write_paos) {
  if (nb < 3) return -2;
  const int64_t CHUNK =
      std::max<int64_t>(static_cast<int64_t>(std::floor(std::sqrt(double(full_nvox)))), 10000) + 1;
  const int64_t nchunks = (nb + CHUNK - 1) / CHUNK;

  // Probe unique density via 16,384 strided samples
  std::vector<uint32_t> samp;
  const int64_t step_s = std::max<int64_t>(1, nb / 16384);
  samp.reserve(16400);
  for (int64_t i = 0; i < nb; i += step_s) samp.push_back(float_bits_u32(yy[i]));
  std::sort(samp.begin(), samp.end());
  const size_t uniq_s = static_cast<size_t>(std::unique(samp.begin(), samp.end()) - samp.begin());
  const bool quantized = (uniq_s * 10 < samp.size() * 9);
  const bool hash_candidate = quantized && (uniq_s <= 8192u) && (nb <= 0x7FFFFFFFLL);

  auto bit_eq_f32 = [](float a, float b) -> bool {
    return float_bits_u32(a) == float_bits_u32(b);
  };

  auto prepare_paos_target = [&]() -> fast19::Post4* {
    if (!write_paos) return nullptr;
    auto& sp = fast22m::shared_paos_v22();
    bool dummy = false;
    fast19::Post4* p = sp.ensure(static_cast<size_t>(nvox), 0, dummy);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < nvox; ++i) p[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    return p;
  };

  // =========================================================================
  // Regime A (quantized): Parallel 65,536-slot open-addressed L2-hot hash unique
  //   + lazy `inv` (only allocated if Jeannerod-Rump guard fails!) + direct LUT scatter!
  // =========================================================================
  if (hash_candidate) {
    constexpr uint32_t HT_SIZE = 65536u;
    constexpr uint32_t HT_MASK = HT_SIZE - 1u;
    constexpr uint32_t HT_LIMIT = 32768u;
    int max_t = 1;
#ifdef _OPENMP
    max_t = std::max(1, omp_get_max_threads());
#endif
    static std::vector<std::array<fast23m::HashSlot32, HT_SIZE>> t_hts;
    if (static_cast<int>(t_hts.size()) < max_t) t_hts.resize(static_cast<size_t>(max_t));
    static std::array<fast23m::HashSlot32, HT_SIZE> g_ht;

    std::atomic<int> overflow{0};
    int actual_nthr = 1;

    #pragma omp parallel num_threads(max_t)
    {
      #pragma omp single
      {
#ifdef _OPENMP
        actual_nthr = omp_get_num_threads();
#else
        actual_nthr = 1;
#endif
      }
      const int tid =
#ifdef _OPENMP
          omp_get_thread_num();
#else
          0;
#endif
      auto* ht = t_hts[static_cast<size_t>(tid)].data();
      std::memset(ht, 0, HT_SIZE * sizeof(fast23m::HashSlot32));
      uint32_t local_u = 0;

      #pragma omp for schedule(static)
      for (int64_t i = 0; i < nb; ++i) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        const uint32_t k = fast19::f32_to_radix_key(yy[i]);
        uint32_t h = ((k * 0x9E3779B1u) >> 16) & HT_MASK;
        for (;;) {
          if (ht[h].cnt == 0u) {
            if (++local_u > HT_LIMIT) {
              overflow.store(1, std::memory_order_relaxed);
              break;
            }
            ht[h].key = k;
            ht[h].cnt = 1u;
            break;
          }
          if (ht[h].key == k) {
            ht[h].cnt += 1u;
            break;
          }
          h = (h + 1u) & HT_MASK;
        }
      }
    }

    bool hash_ok = (overflow.load(std::memory_order_acquire) == 0);
    std::vector<std::pair<uint32_t, int64_t>> kv_pairs;
    if (hash_ok) {
      std::memset(g_ht.data(), 0, HT_SIZE * sizeof(fast23m::HashSlot32));
      uint32_t g_uniq = 0;
      for (int th = 0; th < actual_nthr && hash_ok; ++th) {
        const auto* ht = t_hts[static_cast<size_t>(th)].data();
        for (uint32_t s = 0; s < HT_SIZE; ++s) {
          const uint32_t c = ht[s].cnt;
          if (c == 0u) continue;
          const uint32_t k = ht[s].key;
          uint32_t h = ((k * 0x9E3779B1u) >> 16) & HT_MASK;
          for (;;) {
            if (g_ht[h].cnt == 0u) {
              if (++g_uniq > HT_LIMIT) { hash_ok = false; break; }
              g_ht[h].key = k;
              g_ht[h].cnt = c;
              break;
            }
            if (g_ht[h].key == k) {
              g_ht[h].cnt += c;
              break;
            }
            h = (h + 1u) & HT_MASK;
          }
        }
      }
      if (hash_ok) {
        kv_pairs.reserve(g_uniq);
        int64_t total_cnt = 0;
        for (uint32_t s = 0; s < HT_SIZE; ++s) {
          if (g_ht[s].cnt != 0u) {
            kv_pairs.emplace_back(g_ht[s].key, static_cast<int64_t>(g_ht[s].cnt));
            total_cnt += static_cast<int64_t>(g_ht[s].cnt);
          }
        }
        if (total_cnt != nb || kv_pairs.empty()) hash_ok = false;
      }
    }

    if (hash_ok) {
      std::sort(kv_pairs.begin(), kv_pairs.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      const int64_t nu = static_cast<int64_t>(kv_pairs.size());
      std::vector<float> y_u(static_cast<size_t>(nu));
      std::vector<int64_t> counts(static_cast<size_t>(nu));

      // Repurpose g_ht[slot].cnt = uint32_t(u + 1) as O(1) L2-hot key -> u LUT!
      for (int64_t u = 0; u < nu; ++u) {
        const uint32_t k = kv_pairs[static_cast<size_t>(u)].first;
        y_u[static_cast<size_t>(u)] = fast19::radix_key_to_f32(k);
        counts[static_cast<size_t>(u)] = kv_pairs[static_cast<size_t>(u)].second;
        uint32_t h = ((k * 0x9E3779B1u) >> 16) & HT_MASK;
        while (g_ht[h].key != k) h = (h + 1u) & HT_MASK;
        g_ht[h].cnt = static_cast<uint32_t>(u + 1);
      }

      mu_out[0] = 0.0f; var_out[0] = 0.0f;
      int64_t cum = 0;
      int64_t targets[3];
      for (int c = 0; c < 3; ++c) {
        targets[c] = std::min<int64_t>(static_cast<int64_t>(float(nb) * float((c + 1) / 4.0)), nb - 1);
      }
      int tc = 0;
      for (int64_t u = 0; u < nu && tc < 3; ++u) {
        cum += counts[static_cast<size_t>(u)];
        while (tc < 3 && cum > targets[tc]) { mu_out[tc + 1] = y_u[static_cast<size_t>(u)]; ++tc; }
      }
      if (mu_out[1] == mu_out[2] || mu_out[1] == mu_out[3] || mu_out[2] == mu_out[3]) return -1;

      std::vector<float> post_u(static_cast<size_t>(4 * nu), 0.0f);
      #pragma omp parallel for schedule(static)
      for (int64_t u = 0; u < nu; ++u) {
        const float y = y_u[static_cast<size_t>(u)];
        const float d1 = (y - mu_out[1]) * (y - mu_out[1]);
        const float d2 = (y - mu_out[2]) * (y - mu_out[2]);
        const float d3 = (y - mu_out[3]) * (y - mu_out[3]);
        int best = 1; float bd = d1;
        if (d2 < bd) { bd = d2; best = 2; }
        if (d3 < bd) { best = 3; }
        post_u[static_cast<size_t>(best * nu + u)] = 1.0f;
      }

      int log_nu = 1;
      for (int64_t t = nu; t > 1; t >>= 1) ++log_nu;
      const double eps_sum = 4.0 * double(CHUNK + nchunks + log_nu + 16) * std::ldexp(1.0, -53);
      const bool rn_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();

      auto lookup_u = [&](float y) -> int64_t {
        const uint32_t k = fast19::f32_to_radix_key(y);
        uint32_t h = ((k * 0x9E3779B1u) >> 16) & HT_MASK;
        while (g_ht[h].key != k) h = (h + 1u) & HT_MASK;
        return static_cast<int64_t>(g_ht[h].cnt - 1u);
      };

      std::vector<int64_t> lazy_inv;
      for (int it = 0; it < 19; ++it) {
        bool need_fallback = !rn_ok;
        for (int c = 1; c <= 3 && !need_fallback; ++c) {
          fast21m::PairwiseSum64 ps_acc, ms_acc, vs_acc;
          const float* pc = post_u.data() + static_cast<size_t>(c * nu);
          bool all_nonneg = true;
          for (int64_t u = 0; u < nu; ++u) {
            const double cnt = double(counts[static_cast<size_t>(u)]);
            const float p = pc[static_cast<size_t>(u)], y = y_u[static_cast<size_t>(u)];
            if (!(p >= 0.0f) || !(y >= 0.0f) || !std::isfinite(y) || !std::isfinite(p)) {
              all_nonneg = false; break;
            }
            const float mv = y * p;
            const float vv = y * mv;
            ps_acc.add(cnt * double(p));
            ms_acc.add(cnt * double(mv));
            vs_acc.add(cnt * double(vv));
          }
          if (!all_nonneg) { need_fallback = true; break; }
          const double ps = ps_acc.finish(), ms = ms_acc.finish(), vs = vs_acc.finish();
          const double p_lo = ps * (1.0 - eps_sum), p_hi = ps * (1.0 + eps_sum);
          if (!(p_lo > 0.0) || !std::isfinite(p_hi)) { need_fallback = true; break; }
          const float m_lo = static_cast<float>((ms * (1.0 - eps_sum)) / p_hi);
          const float m_hi = static_cast<float>((ms * (1.0 + eps_sum)) / p_lo);
          if (!bit_eq_f32(m_lo, m_hi)) { need_fallback = true; break; }
          const float m2 = m_lo * m_lo;
          const float v_lo = static_cast<float>((vs * (1.0 - eps_sum)) / p_hi - double(m2));
          const float v_hi = static_cast<float>((vs * (1.0 + eps_sum)) / p_lo - double(m2));
          if (!bit_eq_f32(v_lo, v_hi)) { need_fallback = true; break; }
          mu_out[c] = m_lo;
          var_out[c] = v_lo;
        }
        if (need_fallback) {
          if (lazy_inv.empty()) {
            lazy_inv.resize(static_cast<size_t>(nb));
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < nb; ++i) lazy_inv[static_cast<size_t>(i)] = lookup_u(yy[i]);
          }
          if (CHUNK == 10001) {
            means_indexed(yy, post_u.data(), lazy_inv.data(), nb, nu, mu_out, var_out);
          } else {
            std::vector<double> bp_a(static_cast<size_t>(3 * nchunks));
            std::vector<double> bm_a(static_cast<size_t>(3 * nchunks));
            std::vector<double> bv_a(static_cast<size_t>(3 * nchunks));
            #pragma omp parallel for schedule(static)
            for (int64_t b = 0; b < nchunks; ++b) {
              const int64_t lo = b * CHUNK, hi = std::min(nb, lo + CHUNK);
              double lp[3] = {0, 0, 0}, lm[3] = {0, 0, 0}, lv[3] = {0, 0, 0};
              for (int64_t i = lo; i < hi; ++i) {
                const float y = yy[i];
                const int64_t u = lazy_inv[static_cast<size_t>(i)];
                for (int c = 0; c < 3; ++c) {
                  const float p = post_u[static_cast<size_t>((c + 1) * nu + u)];
                  const float mv = y * p;
                  lp[c] += p; lm[c] += mv; lv[c] += y * mv;
                }
              }
              for (int c = 0; c < 3; ++c) {
                bp_a[static_cast<size_t>(c * nchunks + b)] = lp[c];
                bm_a[static_cast<size_t>(c * nchunks + b)] = lm[c];
                bv_a[static_cast<size_t>(c * nchunks + b)] = lv[c];
              }
            }
            for (int c = 0; c < 3; ++c) {
              double ps = 0, ms = 0, vs = 0;
              for (int64_t b = 0; b < nchunks; ++b) {
                ps += bp_a[static_cast<size_t>(c * nchunks + b)];
                ms += bm_a[static_cast<size_t>(c * nchunks + b)];
                vs += bv_a[static_cast<size_t>(c * nchunks + b)];
              }
              mu_out[c + 1] = static_cast<float>(ms / ps);
              var_out[c + 1] = static_cast<float>(vs / ps - mu_out[c + 1] * mu_out[c + 1]);
            }
          }
        }
        initclass(y_u.data(), nu, mu_out, var_out, post_u.data());
      }

      // Direct LUT scatter into persistent AoS paos (+ optional post_f_opt)!
      fast19::Post4* paos_dst = prepare_paos_target();
      if (post_f_opt) {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < 4 * nvox; ++i) post_f_opt[i] = 0.0f;
      }
      #pragma omp parallel for schedule(static)
      for (int64_t k = 0; k < nb; ++k) {
        const int64_t idx = fi[k];
        const int64_t u = lazy_inv.empty() ? lookup_u(yy[k]) : lazy_inv[static_cast<size_t>(k)];
        const float p0 = post_u[static_cast<size_t>(nu + u)];
        const float p1 = post_u[static_cast<size_t>(2 * nu + u)];
        const float p2 = post_u[static_cast<size_t>(3 * nu + u)];
        if (paos_dst) paos_dst[idx] = {p0, p1, p2, 0.0f};
        if (post_f_opt) {
          post_f_opt[nvox + idx] = p0;
          post_f_opt[2 * nvox + idx] = p1;
          post_f_opt[3 * nvox + idx] = p2;
        }
      }
      return 0;
    }
    // Hash table overflow (> 32,768 unique keys): fall back cleanly to kmeans_v22!
    return kmeans_v22(yy, fi, nb, nvox, full_nvox, mu_out, var_out, post_f_opt, write_paos);
  }
  // Medium-quantized or continuous Regime B: delegate directly to verified fast kmeans_v22
  // (avoids 65K hash overflow and Regime B guard-replay overhead on continuous float32 scans!).
  return kmeans_v22(yy, fi, nb, nvox, full_nvox, mu_out, var_out, post_f_opt, write_paos);
}

// ---------------------------------------------------------------------------
// 4A. Wave 6 `means_active_aos_v23`: 8-wide AVX-512 + Jeannerod-Rump Guard Band!
// ---------------------------------------------------------------------------
void means_active_aos_v23(const float* y_f, const int64_t* active_fi,
                          int64_t m, int64_t nvox, float* mean, float* variance) {
#if !defined(__AVX512F__)
  means_active_aos_v22(y_f, active_fi, m, nvox, mean, variance);
  return;
#else
  if (m <= 0) {
    means_active_aos_v22(y_f, active_fi, m, nvox, mean, variance);
    return;
  }
  const fast19::Post4* paos = fast22m::shared_paos_v22().buf.ptr;
  constexpr int64_t CHUNK = 10001;
  const int64_t nb = (m + CHUNK - 1) / CHUNK;
  std::vector<double> bp(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bm(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bma(static_cast<size_t>(3 * nb), 0.0);
  std::vector<double> bv(static_cast<size_t>(3 * nb), 0.0);
  int bad_any = 0;

  #pragma omp parallel reduction(|:bad_any)
  {
    const bool fp_env_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();
    if (!fp_env_ok) bad_any = 1;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 v_abs_f = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m512d v_abs_d = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));

    #pragma omp for schedule(static)
    for (int64_t b = 0; b < nb; ++b) {
      if (bad_any) continue;
      const int64_t lo = b * CHUNK;
      const int64_t hi = std::min(m, lo + CHUNK);
      __m512d vlp0 = _mm512_setzero_pd(), vlm0 = _mm512_setzero_pd(), vlma0 = _mm512_setzero_pd(), vlv0 = _mm512_setzero_pd();
      __m512d vlp1 = _mm512_setzero_pd(), vlm1 = _mm512_setzero_pd(), vlma1 = _mm512_setzero_pd(), vlv1 = _mm512_setzero_pd();
      __m512d vlp2 = _mm512_setzero_pd(), vlm2 = _mm512_setzero_pd(), vlma2 = _mm512_setzero_pd(), vlv2 = _mm512_setzero_pd();
      int64_t k = lo;
      int local_bad = 0;
      for (; k + 8 <= hi; k += 8) {
        alignas(32) float y8[8], p0[8], p1[8], p2[8];
        for (int l = 0; l < 8; ++l) {
          const int64_t idx = active_fi[k + l];
          y8[l] = y_f[idx];
          const auto& q = paos[idx];
          p0[l] = q.p0; p1[l] = q.p1; p2[l] = q.p2;
        }
        const __m256 vy = _mm256_load_ps(y8);
        const __m256 vp0 = _mm256_load_ps(p0), vp1 = _mm256_load_ps(p1), vp2 = _mm256_load_ps(p2);
        const __mmask8 ok_y = _mm256_cmp_ps_mask(_mm256_and_ps(vy, v_abs_f), v_inf, _CMP_LT_OQ);
        const __mmask8 ok_0 = _mm256_cmp_ps_mask(vp0, v_zero, _CMP_GE_OQ) & _mm256_cmp_ps_mask(vp0, v_inf, _CMP_LT_OQ);
        const __mmask8 ok_1 = _mm256_cmp_ps_mask(vp1, v_zero, _CMP_GE_OQ) & _mm256_cmp_ps_mask(vp1, v_inf, _CMP_LT_OQ);
        const __mmask8 ok_2 = _mm256_cmp_ps_mask(vp2, v_zero, _CMP_GE_OQ) & _mm256_cmp_ps_mask(vp2, v_inf, _CMP_LT_OQ);
        if (__builtin_expect((ok_y & ok_0 & ok_1 & ok_2) != 0xFF, 0)) {
          local_bad = 1;
          break;
        }
        const __m256 mv0 = _mm256_mul_ps(vy, vp0), mv1 = _mm256_mul_ps(vy, vp1), mv2 = _mm256_mul_ps(vy, vp2);
        const __m512d dmv0 = _mm512_cvtps_pd(mv0), dmv1 = _mm512_cvtps_pd(mv1), dmv2 = _mm512_cvtps_pd(mv2);
        vlp0 = _mm512_add_pd(vlp0, _mm512_cvtps_pd(vp0));
        vlm0 = _mm512_add_pd(vlm0, dmv0);
        vlma0 = _mm512_add_pd(vlma0, _mm512_and_pd(dmv0, v_abs_d));
        vlv0 = _mm512_add_pd(vlv0, _mm512_cvtps_pd(_mm256_mul_ps(vy, mv0)));
        vlp1 = _mm512_add_pd(vlp1, _mm512_cvtps_pd(vp1));
        vlm1 = _mm512_add_pd(vlm1, dmv1);
        vlma1 = _mm512_add_pd(vlma1, _mm512_and_pd(dmv1, v_abs_d));
        vlv1 = _mm512_add_pd(vlv1, _mm512_cvtps_pd(_mm256_mul_ps(vy, mv1)));
        vlp2 = _mm512_add_pd(vlp2, _mm512_cvtps_pd(vp2));
        vlm2 = _mm512_add_pd(vlm2, dmv2);
        vlma2 = _mm512_add_pd(vlma2, _mm512_and_pd(dmv2, v_abs_d));
        vlv2 = _mm512_add_pd(vlv2, _mm512_cvtps_pd(_mm256_mul_ps(vy, mv2)));
      }
      double lp[3] = {_mm512_reduce_add_pd(vlp0), _mm512_reduce_add_pd(vlp1), _mm512_reduce_add_pd(vlp2)};
      double lm[3] = {_mm512_reduce_add_pd(vlm0), _mm512_reduce_add_pd(vlm1), _mm512_reduce_add_pd(vlm2)};
      double lma[3] = {_mm512_reduce_add_pd(vlma0), _mm512_reduce_add_pd(vlma1), _mm512_reduce_add_pd(vlma2)};
      double lv[3] = {_mm512_reduce_add_pd(vlv0), _mm512_reduce_add_pd(vlv1), _mm512_reduce_add_pd(vlv2)};
      for (; k < hi && !local_bad; ++k) {
        const int64_t idx = active_fi[k];
        const float yv = y_f[idx];
        const auto& q = paos[idx];
        const float ps[3] = {q.p0, q.p1, q.p2};
        if (!std::isfinite(yv)) { local_bad = 1; break; }
        for (int c = 0; c < 3; ++c) {
          const float p = ps[c];
          if (!(p >= 0.0f) || !std::isfinite(p)) { local_bad = 1; break; }
          const float mv = yv * p;
          lp[c] += p; lm[c] += mv; lma[c] += std::fabs(double(mv)); lv[c] += yv * mv;
        }
      }
      if (local_bad) {
        bad_any = 1;
        continue;
      }
      for (int c = 0; c < 3; ++c) {
        bp[static_cast<size_t>(c * nb + b)] = lp[c];
        bm[static_cast<size_t>(c * nb + b)] = lm[c];
        bma[static_cast<size_t>(c * nb + b)] = lma[c];
        bv[static_cast<size_t>(c * nb + b)] = lv[c];
      }
    }
  }

  if (!bad_any) {
    const double eps_sum = 4.0 * double(CHUNK + nb + 16) * std::ldexp(1.0, -53);
    float cand_m[3], cand_v[3];
    bool ok_all = true;
    for (int c = 0; c < 3; ++c) {
      double ps = 0.0, ms = 0.0, msa = 0.0, vs = 0.0;
      for (int64_t b = 0; b < nb; ++b) {
        ps += bp[static_cast<size_t>(c * nb + b)];
        ms += bm[static_cast<size_t>(c * nb + b)];
        msa += bma[static_cast<size_t>(c * nb + b)];
        vs += bv[static_cast<size_t>(c * nb + b)];
      }
      const double p_lo = ps * (1.0 - eps_sum), p_hi = ps * (1.0 + eps_sum);
      if (!(p_lo > 0.0) || !std::isfinite(p_hi) || !std::isfinite(msa)) { ok_all = false; break; }
      const double ms_rad = eps_sum * msa;
      const double ms_lo = ms - ms_rad, ms_hi = ms + ms_rad;
      const double q_lo = (ms_lo >= 0.0) ? (ms_lo / p_hi) : (ms_lo / p_lo);
      const double q_hi = (ms_hi <= 0.0) ? (ms_hi / p_hi) : (ms_hi / p_lo);
      const float m_lo = static_cast<float>(q_lo);
      const float m_hi = static_cast<float>(q_hi);
      const float m2 = m_lo * m_lo;
      const float v_lo = static_cast<float>((vs * (1.0 - eps_sum)) / p_hi - double(m2));
      const float v_hi = static_cast<float>((vs * (1.0 + eps_sum)) / p_lo - double(m2));
      if (float_bits_u32(m_lo) != float_bits_u32(m_hi) ||
          float_bits_u32(v_lo) != float_bits_u32(v_hi)) {
        ok_all = false;
        break;
      }
      cand_m[c] = m_lo;
      cand_v[c] = v_lo;
    }
    if (ok_all) {
      for (int c = 0; c < 3; ++c) {
        mean[c + 1] = cand_m[c];
        variance[c + 1] = cand_v[c];
      }
      return;
    }
  }
  means_active_aos_v22(y_f, active_fi, m, nvox, mean, variance);
#endif
}

// ---------------------------------------------------------------------------
// 4B. Wave 6 `pvclass_enclosure_v23`: Cached 1-Sweep Contracted 2D Tile DAG!
//     Eliminates the 463-barrier serial-built `2*z+y` loop while preserving
//     the exact nonfinite scalar fallback!
// ---------------------------------------------------------------------------
void pvclass_enclosure_v23(const float* image, const uint8_t* mask, int nx, int ny, int nz,
                           const float* mean, const float* variance, float beta, const float* weights,
                           uint64_t mask_epoch, int32_t* hard, int64_t* stats_out) {
  auto& sched = fast23m::shared_dag_v23();
  const auto& dag = sched.ensure(mask, nx, ny, nz, 1, mask_epoch);
  const int64_t n = int64_t(nx) * ny * nz;
  const size_t nb = sched.brain.size();
  const int64_t* br = sched.brain.data();
  const uint32_t* bms = sched.nb_bitmask.data();
  const int64_t* off_p = sched.offsets.data();

  if (nb == 0) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) hard[i] = 0;
    if (stats_out) { stats_out[0] = 0; stats_out[1] = 0; stats_out[2] = 0; }
    return;
  }

  const int pair_a[] = {1, 1, 2}, pair_b[] = {2, 3, 3};
  struct Grid { float mu, variance, scale; };
  std::vector<Grid> grids[3];
  for (int p = 0; p < 3; ++p) {
    grids[p].reserve(101);
    for (float delta = 0.0f; delta <= 1.0f; delta = static_cast<float>(delta + 0.01)) {
      const int a = pair_a[p], b = pair_b[p];
      const float mu = delta * mean[a] + (1.0f - delta) * mean[b];
      const float var = delta * delta * variance[a] + (1.0f - delta) * (1.0f - delta) * variance[b];
      grids[p].push_back({mu, var, logscale(var)});
    }
  }
  const float scales[4] = {0.0f, logscale(variance[1]), logscale(variance[2]), logscale(variance[3])};

  bool finite_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz() && std::isfinite(beta);
  for (int c = 1; c <= 3; ++c) {
    if (!std::isfinite(mean[c]) || !std::isfinite(variance[c]) || !(variance[c] > 0.0f)) finite_ok = false;
  }
  for (int p = 0; p < 3; ++p) {
    for (const auto& g : grids[p]) {
      if (!std::isfinite(g.mu) || !std::isfinite(g.variance) || !(g.variance > 0.0f) || !std::isfinite(g.scale)) {
        finite_ok = false;
      }
    }
  }
  for (int d = 0; d < 18; ++d) {
    if (!std::isfinite(weights[d])) finite_ok = false;
  }

  float ymin = image[br[0]], ymax = ymin;
  int nonfinite_cnt = 0;
  #pragma omp parallel for reduction(min:ymin) reduction(max:ymax) reduction(+:nonfinite_cnt) schedule(static)
  for (size_t j = 0; j < nb; ++j) {
    const float v = image[br[j]];
    if (!std::isfinite(v)) { ++nonfinite_cnt; continue; }
    if (v < ymin) ymin = v;
    if (v > ymax) ymax = v;
  }
  if (!finite_ok || nonfinite_cnt > 0 || !std::isfinite(ymin) || !std::isfinite(ymax)) {
    // Pure scalar exact ordered sweep (safe on NaN/Inf/degenerate inputs)
    static const int shares_fb[6][6] = {
        {2, -1, -1, 1, 1, -1}, {-1, 2, -1, 1, -1, 1}, {-1, -1, 2, -1, 1, 1},
        {1, 1, -1, 2, -1, -1}, {1, -1, 1, -1, 2, -1}, {-1, 1, 1, -1, -1, 2},
    };
    std::memset(hard, 0, static_cast<size_t>(n) * sizeof(int32_t));
    for (size_t j = 0; j < nb; ++j) {
      const int64_t i = br[j];
      const float y = image[i];
      float best = -1.0f; int best_t = 0;
      for (int t = 0; t < 6; ++t) {
        float v = 0.0f;
        if (t < 3) {
          v = static_cast<float>(std::exp(-1.0 * gaussian(y, mean[t + 1], variance[t + 1], scales[t + 1])));
        } else {
          for (const auto& g : grids[t - 3]) {
            v = static_cast<float>(double(v) + std::exp(-1.0 * gaussian(y, g.mu, g.variance, g.scale)) * 0.01);
          }
        }
        if (best < v) { best = v; best_t = t; }
      }
      hard[i] = best_t;
    }
    for (size_t j = 0; j < nb; ++j) {
      const int64_t i = br[j];
      const float y = image[i];
      const uint32_t bm = bms[j];
      float best = -1.0f; int best_t = 0;
      for (int t = 0; t < 6; ++t) {
        float clique = 0.0f;
        uint32_t m = bm;
        while (m) {
          const int d = __builtin_ctz(m); m &= m - 1;
          clique += weights[d] * static_cast<float>(shares_fb[t][hard[i + off_p[d]]]);
        }
        float pv_t = 0.0f;
        if (t < 3) {
          pv_t = static_cast<float>(std::exp(-1.0 * gaussian(y, mean[t + 1], variance[t + 1], scales[t + 1])));
        } else {
          for (const auto& g : grids[t - 3]) {
            pv_t = static_cast<float>(double(pv_t) + std::exp(-1.0 * gaussian(y, g.mu, g.variance, g.scale)) * 0.01);
          }
        }
        const float val = pv_t * std::exp(beta * clique);
        if (best < val) { best = val; best_t = t; }
      }
      hard[i] = best_t;
    }
    if (stats_out) { stats_out[0] = 0; stats_out[1] = static_cast<int64_t>(nb); stats_out[2] = 0; }
    return;
  }

  constexpr int NBINS = 4096;
  static float edges[NBINS + 1];
  static float lb_lut[NBINS][6];
  static float ub_lut[NBINS][6];
  static int8_t bin_hard_p1[NBINS];

  const double bin_w = (ymax > ymin) ? (double(ymax) - double(ymin)) / double(NBINS) : 1.0;
  const double inv_bin_w = (ymax > ymin) ? (double(NBINS) / (double(ymax) - double(ymin))) : 0.0;
  edges[0] = ymin;
  for (int b = 1; b < NBINS; ++b) edges[b] = static_cast<float>(double(ymin) + double(b) * bin_w);
  edges[NBINS] = ymax;

  auto eval_pure = [&](float y, int t) -> float {
    return static_cast<float>(std::exp(-1.0 * gaussian(y, mean[t + 1], variance[t + 1], scales[t + 1])));
  };
  auto eval_pv = [&](float y, int p) -> float {
    float sum = 0.0f;
    for (const auto& g : grids[p]) {
      const double e = std::exp(-1.0 * gaussian(y, g.mu, g.variance, g.scale));
      sum = static_cast<float>(double(sum) + e * 0.01);
    }
    return sum;
  };

  float w_sum_p2 = 0.0f, w_sum_p1 = 0.0f, w_sum_m1 = 0.0f;
  for (int d = 0; d < 18; ++d) {
    w_sum_p2 += weights[d] * 2.0f; w_sum_p1 += weights[d]; w_sum_m1 -= weights[d];
  }
  const float exp_hom_p2 = std::exp(beta * w_sum_p2);
  const float exp_hom_p1 = std::exp(beta * w_sum_p1);
  const float exp_hom_m1 = std::exp(beta * w_sum_m1);
  static const int shares[6][6] = {
      {2, -1, -1, 1, 1, -1}, {-1, 2, -1, 1, -1, 1}, {-1, -1, 2, -1, 1, 1},
      {1, 1, -1, 2, -1, -1}, {1, -1, 1, -1, 2, -1}, {-1, 1, 1, -1, -1, 2},
  };
  float hom_exp[6][6];
  for (int L = 0; L < 6; ++L)
    for (int t = 0; t < 6; ++t) {
      const int s = shares[t][L];
      hom_exp[L][t] = (s == 2) ? exp_hom_p2 : ((s == 1) ? exp_hom_p1 : exp_hom_m1);
    }
  alignas(32) float sh_vec[18][6][8]{};
  for (int d = 0; d < 18; ++d) {
    const float wd = weights[d], wd2 = wd * 2.0f;
    for (int L = 0; L < 6; ++L)
      for (int t = 0; t < 6; ++t) {
        const int s = shares[t][L];
        sh_vec[d][L][t] = (s == 2) ? wd2 : ((s == 1) ? wd : -wd);
      }
  }
  static int8_t hom_win[6][NBINS];
  static std::vector<uint16_t> vox_bin;
  if (vox_bin.size() < nb) vox_bin.resize(nb);
  uint16_t* vb_p = vox_bin.data();

  const int32_t n_act = static_cast<int32_t>(dag.tiles.size());
  static std::unique_ptr<std::atomic<int32_t>[]> pv_dep_rem;
  static int32_t pv_dep_cap = 0;
  if (pv_dep_cap < n_act) {
    pv_dep_rem.reset(new std::atomic<int32_t>[static_cast<size_t>(std::max<int32_t>(1, n_act))]);
    pv_dep_cap = n_act;
  }
  static fast23m::PriorityTileQueue pv_q;
  std::atomic<int32_t> tiles_left{n_act};

  int64_t simd_total = 0, simd_fallbacks = 0, simd_skipped = 0;

  // SINGLE `#pragma omp parallel` region for LUTs + Phase 1 + hom_win + zero-barrier Phase 2 DAG!
  #pragma omp parallel reduction(+:simd_total, simd_fallbacks, simd_skipped)
  {
    #pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < n; ++i) hard[i] = 0;

    #pragma omp for schedule(static) nowait
    for (int32_t u = 0; u < n_act; ++u) {
      pv_dep_rem[static_cast<size_t>(u)].store(dag.init_dep[static_cast<size_t>(u)], std::memory_order_relaxed);
    }

    #pragma omp for schedule(static)
    for (int b = 0; b < NBINS; ++b) {
      const float ya = edges[b], yb = edges[b + 1];
      for (int t = 0; t < 3; ++t) {
        const float ga = gaussian(ya, mean[t + 1], variance[t + 1], scales[t + 1]);
        const float gb = gaussian(yb, mean[t + 1], variance[t + 1], scales[t + 1]);
        const float g_max = std::max(ga, gb);
        const float g_min = (ya <= mean[t + 1] && mean[t + 1] <= yb)
                                ? gaussian(mean[t + 1], mean[t + 1], variance[t + 1], scales[t + 1])
                                : std::min(ga, gb);
        lb_lut[b][t] = static_cast<float>(std::exp(-1.0 * double(g_max)));
        ub_lut[b][t] = static_cast<float>(std::exp(-1.0 * double(g_min)));
      }
      for (int p = 0; p < 3; ++p) {
        float s_lo = 0.0f, s_hi = 0.0f;
        for (const auto& g : grids[p]) {
          const float ga = gaussian(ya, g.mu, g.variance, g.scale);
          const float gb = gaussian(yb, g.mu, g.variance, g.scale);
          const float g_max = std::max(ga, gb);
          const float g_min = (ya <= g.mu && g.mu <= yb)
                                  ? gaussian(g.mu, g.mu, g.variance, g.scale)
                                  : std::min(ga, gb);
          s_lo = static_cast<float>(double(s_lo) + std::exp(-1.0 * double(g_max)) * 0.01);
          s_hi = static_cast<float>(double(s_hi) + std::exp(-1.0 * double(g_min)) * 0.01);
        }
        lb_lut[b][3 + p] = s_lo;
        ub_lut[b][3 + p] = s_hi;
      }
      int8_t win = -1;
      for (int t = 0; t < 6; ++t) {
        bool ok = true;
        for (int q = 0; q < 6; ++q) {
          if (q == t) continue;
          if (q < t ? !(ub_lut[b][q] < lb_lut[b][t]) : !(ub_lut[b][q] <= lb_lut[b][t])) { ok = false; break; }
        }
        if (ok) { win = static_cast<int8_t>(t); break; }
      }
      bin_hard_p1[b] = win;
    }

    #pragma omp for schedule(static) nowait
    for (size_t j = 0; j < nb; ++j) {
      const int64_t i = br[j];
      const float y = image[i];
      int b = static_cast<int>((double(y) - double(ymin)) * inv_bin_w);
      if (b < 0) b = 0; else if (b >= NBINS) b = NBINS - 1;
      while (b > 0 && y < edges[b]) --b;
      while (b + 1 < NBINS && y > edges[b + 1]) ++b;
      vb_p[j] = static_cast<uint16_t>(b);
      const int8_t w = bin_hard_p1[b];
      if (__builtin_expect(w >= 0, 1)) {
        hard[i] = w;
        simd_skipped += 303;
      } else {
        float best = -1.0f; int best_t = 0;
        const float* lb = lb_lut[b]; const float* ub = ub_lut[b];
        float max_lb = lb[0];
        for (int t = 1; t < 6; ++t) if (lb[t] > max_lb) max_lb = lb[t];
        for (int t = 0; t < 6; ++t) {
          if (ub[t] < max_lb) continue;
          const float v = (t < 3) ? eval_pure(y, t) : eval_pv(y, t - 3);
          if (best < v) { best_t = t; best = v; }
        }
        hard[i] = best_t;
        ++simd_fallbacks;
      }
    }

    #pragma omp for collapse(2) schedule(static) nowait
    for (int L = 0; L < 6; ++L) {
      for (int b = 0; b < NBINS; ++b) {
        float lo_v[6], hi_v[6];
        for (int t = 0; t < 6; ++t) { lo_v[t] = lb_lut[b][t] * hom_exp[L][t]; hi_v[t] = ub_lut[b][t] * hom_exp[L][t]; }
        int8_t win = -1;
        for (int t = 0; t < 6; ++t) {
          bool ok = true;
          for (int q = 0; q < 6; ++q) {
            if (q == t) continue;
            if (q < t ? !(hi_v[q] < lo_v[t]) : !(hi_v[q] <= lo_v[t])) { ok = false; break; }
          }
          if (ok) { win = static_cast<int8_t>(t); break; }
        }
        hom_win[L][b] = win;
      }
    }

    #pragma omp single
    {
      pv_q.reset(static_cast<size_t>(n_act) + 16u, dag.cp_prio.data());
      for (int32_t root : dag.roots) pv_q.push_unlocked(root);
      pv_q.count.store(static_cast<int32_t>(pv_q.heap.size()), std::memory_order_release);
      tiles_left.store(n_act, std::memory_order_release);
    }

    // Zero-barrier Atomic-DAG Phase 2 MRF sweep!
    fast21m::ExactExpfCache expf_cache;
    expf_cache.reset();
    int32_t next_local = -1;
    while (tiles_left.load(std::memory_order_acquire) > 0) {
      int32_t id = -1;
      if (next_local >= 0) {
        id = next_local;
        next_local = -1;
      } else if (!pv_q.pop(id)) {
        _mm_pause();
        continue;
      }

      const auto& tile = dag.tiles[static_cast<size_t>(id)];
      for (const auto& wb : tile.local_waves) {
        for (const auto& r : wb.rows) {
          for (size_t j = r.j0; j < r.j1; ++j) {
            const int64_t i = br[j];
            const uint32_t bm = bms[j];
            const int b = vb_p[j];
            if (__builtin_expect(bm == 0x3FFFFu, 1)) {
              const int L0 = hard[i + off_p[0]];
              int diff_or = 0;
              for (int d = 1; d < 18; ++d) diff_or |= (hard[i + off_p[d]] ^ L0);
              if (__builtin_expect(diff_or == 0, 1)) {
                const int8_t hw = hom_win[L0][b];
                if (__builtin_expect(hw >= 0, 1)) {
                  hard[i] = hw; simd_skipped += 303; continue;
                }
                const float y = image[i];
                float lo_v[6], hi_v[6], max_lo = -1.0f;
                for (int t = 0; t < 6; ++t) {
                  lo_v[t] = lb_lut[b][t] * hom_exp[L0][t]; hi_v[t] = ub_lut[b][t] * hom_exp[L0][t];
                  if (lo_v[t] > max_lo) max_lo = lo_v[t];
                }
                float best = -1.0f; int best_t = 0;
                for (int t = 0; t < 6; ++t) {
                  if (hi_v[t] < max_lo) continue;
                  const float pv_t = (t < 3) ? eval_pure(y, t) : eval_pv(y, t - 3);
                  const float val = pv_t * hom_exp[L0][t];
                  if (best < val) { best_t = t; best = val; }
                }
                hard[i] = best_t; ++simd_fallbacks; continue;
              }
            }
            alignas(32) float clique[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__AVX2__)
            __m256 vc = _mm256_setzero_ps();
            if (__builtin_expect(bm == 0x3FFFFu, 1)) {
              for (int d = 0; d < 18; ++d) vc = _mm256_add_ps(vc, _mm256_load_ps(sh_vec[d][hard[i + off_p[d]]]));
            } else {
              uint32_t m = bm;
              while (m) { const int d = __builtin_ctz(m); m &= m - 1; vc = _mm256_add_ps(vc, _mm256_load_ps(sh_vec[d][hard[i + off_p[d]]])); }
            }
            _mm256_store_ps(clique, vc);
#else
            uint32_t m = bm;
            while (m) {
              const int d = __builtin_ctz(m); m &= m - 1;
              const int label = hard[i + off_p[d]];
              for (int t = 0; t < 6; ++t) clique[t] += sh_vec[d][label][t];
            }
#endif
            float ex[6], lo_v[6], hi_v[6], max_lo = -1.0f;
            for (int t = 0; t < 6; ++t) {
              ex[t] = expf_cache.eval(beta * clique[t]);
              lo_v[t] = lb_lut[b][t] * ex[t]; hi_v[t] = ub_lut[b][t] * ex[t];
              if (lo_v[t] > max_lo) max_lo = lo_v[t];
            }
            simd_total += 6;
            int win = -1;
            for (int t = 0; t < 6; ++t) {
              bool ok = true;
              for (int q = 0; q < 6; ++q) {
                if (q == t) continue;
                if (q < t ? !(hi_v[q] < lo_v[t]) : !(hi_v[q] <= lo_v[t])) { ok = false; break; }
              }
              if (ok) { win = t; break; }
            }
            if (__builtin_expect(win >= 0, 1)) {
              hard[i] = win; simd_skipped += 303;
            } else {
              const float y = image[i];
              float best = -1.0f; int best_t = 0;
              for (int t = 0; t < 6; ++t) {
                if (hi_v[t] < max_lo) continue;
                const float pv_t = (t < 3) ? eval_pure(y, t) : eval_pv(y, t - 3);
                const float val = pv_t * ex[t];
                if (best < val) { best_t = t; best = val; }
              }
              hard[i] = best_t; ++simd_fallbacks;
            }
          }
        }
      }

      int32_t best_local = -1;
      size_t best_prio = 0;
      int32_t push_buf[64];
      int n_push = 0;
      const uint32_t sb = dag.succ_beg[static_cast<size_t>(id)];
      const uint32_t se = dag.succ_beg[static_cast<size_t>(id + 1)];
      for (uint32_t ei = sb; ei < se; ++ei) {
        const int32_t sid = dag.succ_adj[ei];
        if (pv_dep_rem[static_cast<size_t>(sid)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
          const size_t sprio = dag.cp_prio[static_cast<size_t>(sid)];
          if (best_local < 0) {
            best_local = sid;
            best_prio = sprio;
          } else if (sprio > best_prio) {
            if (n_push < 64) push_buf[n_push++] = best_local;
            else pv_q.push_batch(&best_local, 1);
            best_local = sid;
            best_prio = sprio;
          } else {
            if (n_push < 64) push_buf[n_push++] = sid;
            else pv_q.push_batch(&sid, 1);
          }
        }
      }
      if (n_push > 0) pv_q.push_batch(push_buf, n_push);
      next_local = best_local;
      tiles_left.fetch_sub(1, std::memory_order_release);
    }
  }

  if (stats_out) { stats_out[0] = simd_total; stats_out[1] = simd_fallbacks; stats_out[2] = simd_skipped; }
}

// ---------------------------------------------------------------------------
// 5. Cross-Stage Async FAST Write:
//    - `fast_pack_write_pve1_v23`: sync pack+write of `brain_pve_1.nii.gz` + `.raw` mirror (~12 ms)
//      + deep-copy of cropped arrays/headers/paths into private `Rest7Snapshot`!
//    - `fast_pack_write_rest7_v23`: runs on <=2 nice=19 ephemeral `std::thread`s (zero libgomp
//      pool pollution!) using its OWN `PackWriteArenaRest7` and 13-task RFC 1952 libdeflate!
// ---------------------------------------------------------------------------
int fast_pack_write_pve1_v23(
    int fx, int fy, int fz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int reverse_x,
    int ext_is_poszero,
    const float* orig_f_opt,
    const float* data_f,
    const float* bias_f,
    const int32_t* seg_crop_f,
    const int32_t* pveseg_crop_f,
    const int32_t* hard_crop_f,
    const int64_t* fi, int64_t nfi,
    const float* values_f,
    const char** paths,
    const uint8_t** hdrs,
    const int64_t* hdr_lens,
    const char* raw_pve1_path
) {
  static fast23m::PackWriteArenaPve1 pve1_arena;
  const int cx = x1 - x0, cy = y1 - y0, cz = z1 - z0;
  const size_t fnvox = static_cast<size_t>(fx) * fy * fz;
  const size_t cnvox = static_cast<size_t>(cx) * cy * cz;
  const size_t nbytes = fnvox * sizeof(float);
  const size_t fxy = static_cast<size_t>(fx) * fy;
  const size_t cxy = static_cast<size_t>(cx) * cy;

  const size_t pve1_tot = static_cast<size_t>(hdr_lens[6]) + nbytes;
  uint8_t* pve1_raw = pve1_arena.raw_buf.ensure(pve1_tot);
  std::memcpy(pve1_raw, hdrs[6], static_cast<size_t>(hdr_lens[6]));
  float* o_pve1 = reinterpret_cast<float*>(pve1_raw + hdr_lens[6]);

  // Pack brain_pve_1 in parallel OpenMP + deep-copy Rest7Snapshot (uninitialized persistent arenas!)
  auto& snap = fast23m::shared_rest7_snapshot();
  std::lock_guard<std::mutex> snap_lock(snap.mtx);
  snap.valid = false;
  snap.fx = fx; snap.fy = fy; snap.fz = fz;
  snap.x0 = x0; snap.x1 = x1; snap.y0 = y0; snap.y1 = y1; snap.z0 = z0; snap.z1 = z1;
  snap.reverse_x = reverse_x;
  snap.ext_is_poszero = ext_is_poszero;
  snap.nfi = nfi;
  float* s_data = snap.data_f.ensure(cnvox);
  float* s_bias = snap.bias_f.ensure(cnvox);
  int32_t* s_seg = snap.seg_crop_f.ensure(cnvox);
  int32_t* s_pveseg = snap.pveseg_crop_f.ensure(cnvox);
  int32_t* s_hard = snap.hard_crop_f.ensure(cnvox);
  int64_t* s_fi = snap.fi.ensure(static_cast<size_t>(nfi));
  float* s_vp0 = snap.values_pve0.ensure(static_cast<size_t>(nfi));
  float* s_vp2 = snap.values_pve2.ensure(static_cast<size_t>(nfi));
  snap.has_orig_f = (ext_is_poszero == 0 && orig_f_opt != nullptr);
  float* s_orig = snap.has_orig_f ? snap.orig_f.ensure(fnvox) : nullptr;
  static constexpr int rest_map[7] = {0, 1, 2, 3, 4, 5, 7};
  for (int r = 0; r < 7; ++r) {
    const int src_i = rest_map[r];
    snap.paths[r] = paths[src_i];
    snap.hdrs[r].assign(hdrs[src_i], hdrs[src_i] + hdr_lens[src_i]);
  }

  int n_pve1_chunks = 1;
#ifdef _OPENMP
  if (pve1_tot >= (512ULL << 10)) {
    n_pve1_chunks = std::min(8, std::max(1, omp_get_max_threads()));
  }
#endif
  size_t chunk_lens[8] = {};
  std::atomic<int> comp_err{0};

  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int z = 0; z < fz; ++z) {
      std::memset(o_pve1 + static_cast<size_t>(z) * fxy, 0, fxy * sizeof(float));
    }

    #pragma omp for schedule(static)
    for (int64_t k = 0; k < nfi; ++k) {
      const size_t pos = static_cast<size_t>(fi[k]);
      const size_t dz = pos / cxy;
      const size_t rem = pos - dz * cxy;
      const size_t dy = rem / static_cast<size_t>(cx);
      const size_t dx = rem - dy * static_cast<size_t>(cx);
      const size_t fz_i = static_cast<size_t>(z0) + dz;
      const size_t fy_i = static_cast<size_t>(y0) + dy;
      const size_t fx_i = reverse_x
                              ? (static_cast<size_t>(fx) - 1u - (static_cast<size_t>(x0) + dx))
                              : (static_cast<size_t>(x0) + dx);
      o_pve1[fz_i * fxy + fy_i * static_cast<size_t>(fx) + fx_i] = values_f[2 * nfi + k];
      s_fi[k] = fi[k];
      s_vp0[k] = values_f[1 * nfi + k];
      s_vp2[k] = values_f[3 * nfi + k];
    }

    // Parallel deep-copy of cropped arrays (~25 MB -> <2 ms across 8 cores)
    #pragma omp sections nowait
    {
      #pragma omp section
      { std::memcpy(s_data, data_f, cnvox * sizeof(float)); }
      #pragma omp section
      { std::memcpy(s_bias, bias_f, cnvox * sizeof(float)); }
      #pragma omp section
      { std::memcpy(s_seg, seg_crop_f, cnvox * sizeof(int32_t)); }
      #pragma omp section
      { std::memcpy(s_pveseg, pveseg_crop_f, cnvox * sizeof(int32_t)); }
      #pragma omp section
      { std::memcpy(s_hard, hard_crop_f, cnvox * sizeof(int32_t)); }
      #pragma omp section
      {
        if (s_orig) std::memcpy(s_orig, orig_f_opt, fnvox * sizeof(float));
      }
      #pragma omp section
      {
        // Overlap atomic `/dev/shm` raw mirror publish with snapshot copy + gzip compression!
        if (raw_pve1_path && *raw_pve1_path) {
          const uint8_t* ptrs[1] = {pve1_raw};
          const size_t lens[1] = {pve1_tot};
          (void)fast23m::atomic_write_chunks_v23(raw_pve1_path, ptrs, lens, 1);
        }
      }
    }

    // Parallel RFC 1952 multi-member libdeflate compression of brain_pve_1.nii.gz!
    static thread_local struct CompHolderPve1 {
      struct libdeflate_compressor* c = nullptr;
      ~CompHolderPve1() { if (c) libdeflate_free_compressor(c); }
    } ch;
    if (!ch.c) ch.c = libdeflate_alloc_compressor(1);

    #pragma omp for schedule(dynamic, 1)
    for (int c = 0; c < n_pve1_chunks; ++c) {
      if (!ch.c) { comp_err.store(1, std::memory_order_relaxed); continue; }
      const size_t beg = (pve1_tot * static_cast<size_t>(c)) / static_cast<size_t>(n_pve1_chunks);
      const size_t end = (pve1_tot * static_cast<size_t>(c + 1)) / static_cast<size_t>(n_pve1_chunks);
      const size_t clen = end - beg;
      if (clen == 0) { chunk_lens[c] = 0; continue; }
      const size_t bound = libdeflate_gzip_compress_bound(ch.c, clen);
      uint8_t* dst = pve1_arena.comp_chunks[c].ensure(bound);
      const size_t m = libdeflate_gzip_compress(ch.c, pve1_raw + beg, clen, dst, bound);
      if (m == 0) comp_err.store(1, std::memory_order_relaxed);
      chunk_lens[c] = m;
    }
  }

  int gz_err = comp_err.load(std::memory_order_acquire);
  if (gz_err == 0) {
    const uint8_t* ptrs[8];
    for (int c = 0; c < n_pve1_chunks; ++c) ptrs[c] = pve1_arena.comp_chunks[c].ptr.get();
    if (!fast23m::atomic_write_chunks_v23(paths[6], ptrs, chunk_lens, n_pve1_chunks)) gz_err = 1;
  }

  if (gz_err == 0) snap.valid = true;
  return gz_err;
}

int fast_pack_write_rest7_v23(int n_bg_threads) {
  auto& snap = fast23m::shared_rest7_snapshot();
  std::lock_guard<std::mutex> snap_lock(snap.mtx);
  if (!snap.valid) return 1;

  static fast23m::PackWriteArenaRest7 arena;
  const int fx = snap.fx, fy = snap.fy, fz = snap.fz;
  const int x0 = snap.x0, x1 = snap.x1, y0 = snap.y0, y1 = snap.y1, z0 = snap.z0, z1 = snap.z1;
  const int cx = x1 - x0, cy = y1 - y0, cz = z1 - z0;
  const int reverse_x = snap.reverse_x;
  const int ext_is_poszero = snap.ext_is_poszero;
  const int64_t nfi = snap.nfi;
  const size_t fnvox = static_cast<size_t>(fx) * fy * fz;
  const size_t nbytes = fnvox * sizeof(float);
  const size_t fxy = static_cast<size_t>(fx) * fy;
  const size_t cxy = static_cast<size_t>(cx) * cy;

  const float* orig_f_opt = snap.has_orig_f ? snap.orig_f.ptr : nullptr;
  const float* data_f = snap.data_f.ptr;
  const float* bias_f = snap.bias_f.ptr;
  const int32_t* seg_crop_f = snap.seg_crop_f.ptr;
  const int32_t* pveseg_crop_f = snap.pveseg_crop_f.ptr;
  const int32_t* hard_crop_f = snap.hard_crop_f.ptr;
  const int64_t* fi = snap.fi.ptr;
  const float* vp0 = snap.values_pve0.ptr;
  const float* vp2 = snap.values_pve2.ptr;

  // Local indices [0..6] = seg, pveseg, mix, restore, bias, pve_0, pve_2
  size_t totals[7];
  uint8_t* raw_ptrs[7];
  for (int i = 0; i < 7; ++i) {
    const size_t hl = snap.hdrs[i].size();
    totals[i] = hl + nbytes;
    raw_ptrs[i] = arena.raw_buf[i].ensure(totals[i]);
    std::memcpy(raw_ptrs[i], snap.hdrs[i].data(), hl);
  }

  int32_t* o_seg = reinterpret_cast<int32_t*>(raw_ptrs[0] + snap.hdrs[0].size());
  int32_t* o_pveseg = reinterpret_cast<int32_t*>(raw_ptrs[1] + snap.hdrs[1].size());
  int32_t* o_mix = reinterpret_cast<int32_t*>(raw_ptrs[2] + snap.hdrs[2].size());
  float* o_rest = reinterpret_cast<float*>(raw_ptrs[3] + snap.hdrs[3].size());
  float* o_bias = reinterpret_cast<float*>(raw_ptrs[4] + snap.hdrs[4].size());
  float* o_pve0 = reinterpret_cast<float*>(raw_ptrs[5] + snap.hdrs[5].size());
  float* o_pve2 = reinterpret_cast<float*>(raw_ptrs[6] + snap.hdrs[6].size());

  const int dx_beg = reverse_x ? (fx - x1) : x0;
  const int dx_end = reverse_x ? (fx - x0) : x1;
  const int n_bg = std::max(1, std::min(2, n_bg_threads));

  auto lower_this_tid = []() {
#if defined(__linux__)
    const pid_t tid = static_cast<pid_t>(::syscall(SYS_gettid));
    if (tid > 0) (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 19);
#endif
  };

  auto pack_z_range = [&](int zb, int ze) {
    lower_this_tid();
    const bool fp_env_ok = (std::fegetround() == FE_TONEAREST) && fast22m::mxcsr_rn_no_ftz_daz();
    for (int z = zb; z < ze; ++z) {
      for (int y = 0; y < fy; ++y) {
        const size_t f_base = static_cast<size_t>(z) * fxy + static_cast<size_t>(y) * fx;
        std::memset(o_pve0 + f_base, 0, static_cast<size_t>(fx) * sizeof(float));
        std::memset(o_pve2 + f_base, 0, static_cast<size_t>(fx) * sizeof(float));

        const bool yz_in = (y >= y0 && y < y1 && z >= z0 && z < z1);
        if (!yz_in) {
          std::memset(o_seg + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          std::memset(o_pveseg + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          std::memset(o_mix + f_base, 0, static_cast<size_t>(fx) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base, 0, static_cast<size_t>(fx) * sizeof(float));
          } else {
            for (int x = 0; x < fx; ++x) o_rest[f_base + x] = orig_f_opt[f_base + x] * 1.0f;
          }
          std::fill_n(o_bias + f_base, fx, 1.0f);
          continue;
        }
        if (dx_beg > 0) {
          std::memset(o_seg + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          std::memset(o_pveseg + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          std::memset(o_mix + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base, 0, static_cast<size_t>(dx_beg) * sizeof(float));
          } else {
            for (int x = 0; x < dx_beg; ++x) o_rest[f_base + x] = orig_f_opt[f_base + x] * 1.0f;
          }
          std::fill_n(o_bias + f_base, dx_beg, 1.0f);
        }

        const size_t c_base = static_cast<size_t>(z - z0) * cxy + static_cast<size_t>(y - y0) * cx;
        int x = dx_beg;
#if defined(__AVX512F__)
        const __m256i v_rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_signbit = _mm256_set1_ps(-0.0f);
        if (fp_env_ok) {
          for (; x + 8 <= dx_end; x += 8) {
            __m256 vdat, vbf;
            __m256i vsg, vpv, vhd;
            if (!reverse_x) {
              const size_t c_off = c_base + static_cast<size_t>(x - x0);
              vdat = _mm256_loadu_ps(data_f + c_off);
              vbf = _mm256_loadu_ps(bias_f + c_off);
              vsg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seg_crop_f + c_off));
              vpv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pveseg_crop_f + c_off));
              vhd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hard_crop_f + c_off));
            } else {
              const size_t c_off = c_base + static_cast<size_t>(dx_end - x - 8);
              vdat = _mm256_permutevar8x32_ps(_mm256_loadu_ps(data_f + c_off), v_rev8);
              vbf = _mm256_permutevar8x32_ps(_mm256_loadu_ps(bias_f + c_off), v_rev8);
              vsg = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(seg_crop_f + c_off)), v_rev8);
              vpv = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pveseg_crop_f + c_off)), v_rev8);
              vhd = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hard_crop_f + c_off)), v_rev8);
            }
            const __m256i vmix = _mm256_max_epi32(vhd, _mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_seg + f_base + x), vsg);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_pveseg + f_base + x), vpv);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o_mix + f_base + x), vmix);

            const __mmask8 nz_bf = _mm256_cmp_ps_mask(vbf, v_zero, _CMP_NEQ_UQ);
            __m256 vcf;
            if (nz_bf == 0) {
              vcf = v_one;
            } else {
              const __m256 vneg_bf = _mm256_xor_ps(vbf, v_signbit);
              const __m512d ve = fast23m::exp_avx512_cw5(_mm512_cvtps_pd(vneg_bf));
              const __mmask8 safe = fast23m::guard_band_rel_avx512_fast(ve, 0x1p-30, vcf, fp_env_ok);
              if (__builtin_expect(safe != 0xFF, 0)) {
                alignas(32) float cf8[8], nb8[8];
                _mm256_store_ps(cf8, vcf);
                _mm256_store_ps(nb8, vneg_bf);
                uint32_t bad = static_cast<uint32_t>(~safe) & 0xFFu;
                while (bad) {
                  const int l = __builtin_ctz(bad); bad &= bad - 1;
                  cf8[l] = std::exp(nb8[l]);
                }
                vcf = _mm256_load_ps(cf8);
              }
            }
            _mm256_storeu_ps(o_rest + f_base + x, _mm256_mul_ps(vdat, vcf));
            _mm256_storeu_ps(o_bias + f_base + x, _mm256_div_ps(v_one, vcf));
          }
        }
#endif
        for (; x < dx_end; ++x) {
          const int sx = reverse_x ? (fx - 1 - x) : x;
          const size_t cidx = c_base + static_cast<size_t>(sx - x0);
          const float bf = bias_f[cidx];
          const float cf = (bf == 0.0f) ? 1.0f : std::exp(-bf);
          o_seg[f_base + x] = seg_crop_f[cidx];
          o_pveseg[f_base + x] = pveseg_crop_f[cidx];
          const int32_t h = hard_crop_f[cidx];
          o_mix[f_base + x] = (h > 0) ? h : 0;
          o_rest[f_base + x] = data_f[cidx] * cf;
          o_bias[f_base + x] = 1.0f / cf;
        }
        if (dx_end < fx) {
          const int rlen = fx - dx_end;
          std::memset(o_seg + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          std::memset(o_pveseg + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          std::memset(o_mix + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(int32_t));
          if (ext_is_poszero || !orig_f_opt) {
            std::memset(o_rest + f_base + dx_end, 0, static_cast<size_t>(rlen) * sizeof(float));
          } else {
            for (int xr = dx_end; xr < fx; ++xr) o_rest[f_base + xr] = orig_f_opt[f_base + xr] * 1.0f;
          }
          std::fill_n(o_bias + f_base + dx_end, rlen, 1.0f);
        }
      }
    }
  };

  auto scatter_k_range = [&](int64_t kb, int64_t ke) {
    lower_this_tid();
    for (int64_t k = kb; k < ke; ++k) {
      const size_t pos = static_cast<size_t>(fi[k]);
      const size_t dz = pos / cxy;
      const size_t rem = pos - dz * cxy;
      const size_t dy = rem / static_cast<size_t>(cx);
      const size_t dx = rem - dy * static_cast<size_t>(cx);
      const size_t fz_i = static_cast<size_t>(z0) + dz;
      const size_t fy_i = static_cast<size_t>(y0) + dy;
      const size_t fx_i = reverse_x
                              ? (static_cast<size_t>(fx) - 1u - (static_cast<size_t>(x0) + dx))
                              : (static_cast<size_t>(x0) + dx);
      const size_t fidx = fz_i * fxy + fy_i * static_cast<size_t>(fx) + fx_i;
      o_pve0[fidx] = vp0[k];
      o_pve2[fidx] = vp2[k];
    }
  };

  // Run packing & scatter on <=2 ephemeral nice=19 std::threads (ZERO libgomp pool interference!)
  // RAII join + exception catch inside workers ensures no std::terminate on allocation/thread error.
  std::atomic<int> phase_err{0};
  auto run_par_2 = [&](auto fn_a, auto fn_b) -> bool {
    if (n_bg == 1) {
      try { fn_a(); fn_b(); return true; } catch (...) { phase_err.store(1, std::memory_order_relaxed); return false; }
    }
    std::vector<std::thread> ts;
    ts.reserve(2);
    auto safe_launch = [&](auto fn) {
      ts.emplace_back([fn = std::move(fn), &phase_err]() {
        try { fn(); } catch (...) { phase_err.store(1, std::memory_order_relaxed); }
      });
    };
    try {
      safe_launch(std::move(fn_a));
      safe_launch(std::move(fn_b));
    } catch (...) {
      phase_err.store(1, std::memory_order_relaxed);
    }
    for (auto& th : ts) { if (th.joinable()) th.join(); }
    return phase_err.load(std::memory_order_acquire) == 0;
  };
  {
    const int zm = fz / 2;
    const int64_t km = nfi / 2;
    if (!run_par_2([&]() { pack_z_range(0, zm); }, [&]() { pack_z_range(zm, fz); }) ||
        !run_par_2([&]() { scatter_k_range(0, km); }, [&]() { scatter_k_range(km, nfi); })) {
      snap.valid = false;
      return 1;
    }
  }

  // Build 13 RFC 1952 compression tasks (4 restore + 4 bias + 5 single-member)
  struct CompTask { int file_idx; size_t off; size_t len; size_t out_len; };
  CompTask tasks[13];
  int nt = 0;
  auto add_split4 = [&](int fidx) {
    const size_t tot = totals[fidx];
    for (int c = 0; c < 4; ++c) {
      const size_t s = (tot * static_cast<size_t>(c)) / 4u;
      const size_t e = (tot * static_cast<size_t>(c + 1)) / 4u;
      tasks[nt++] = {fidx, s, e - s, 0};
    }
  };
  add_split4(3);  // restore: tasks 0..3
  add_split4(4);  // bias:    tasks 4..7
  const int single_order[5] = {5, 6, 0, 1, 2};  // pve_0, pve_2, seg, pveseg, mix
  int file_task_beg[7] = {};
  int file_task_cnt[7] = {};
  file_task_beg[3] = 0; file_task_cnt[3] = 4;
  file_task_beg[4] = 4; file_task_cnt[4] = 4;
  for (int k = 0; k < 5; ++k) {
    const int fidx = single_order[k];
    file_task_beg[fidx] = nt;
    file_task_cnt[fidx] = 1;
    tasks[nt++] = {fidx, 0, totals[fidx], 0};
  }

  std::atomic<int> next_t{0};
  std::atomic<int> comp_err{0};
  auto comp_worker = [&]() {
    try {
      lower_this_tid();
      struct libdeflate_compressor* c = libdeflate_alloc_compressor(1);
      if (!c) { comp_err.store(1, std::memory_order_relaxed); return; }
      for (;;) {
        const int t = next_t.fetch_add(1, std::memory_order_relaxed);
        if (t >= 13) break;
        const auto& tk = tasks[t];
        if (tk.len == 0) { tasks[t].out_len = 0; continue; }
        const size_t bound = libdeflate_gzip_compress_bound(c, tk.len);
        uint8_t* dst = arena.comp_task[t].ensure(bound);
        if (!dst) { comp_err.store(1, std::memory_order_relaxed); break; }
        const size_t m = libdeflate_gzip_compress(c, raw_ptrs[tk.file_idx] + tk.off, tk.len, dst, bound);
        if (m == 0) comp_err.store(1, std::memory_order_relaxed);
        tasks[t].out_len = m;
      }
      libdeflate_free_compressor(c);
    } catch (...) {
      comp_err.store(1, std::memory_order_relaxed);
    }
  };

  {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_bg));
    try {
      for (int w = 0; w < n_bg; ++w) workers.emplace_back(comp_worker);
    } catch (...) {
      comp_err.store(1, std::memory_order_relaxed);
    }
    for (auto& w : workers) { if (w.joinable()) w.join(); }
  }

  // Strict check across ALL 13 tasks before publishing ANY output file!
  if (comp_err.load(std::memory_order_acquire) != 0) {
    snap.valid = false;
    return 1;
  }

  std::atomic<int> next_f{0};
  std::atomic<int> wr_err{0};
  auto write_worker = [&]() {
    try {
      lower_this_tid();
      for (;;) {
        const int fidx = next_f.fetch_add(1, std::memory_order_relaxed);
        if (fidx >= 7) break;
        const int tb = file_task_beg[fidx], tc = file_task_cnt[fidx];
        const uint8_t* ptrs[4];
        size_t lens[4];
        for (int c = 0; c < tc; ++c) {
          ptrs[c] = arena.comp_task[tb + c].ptr.get();
          lens[c] = tasks[tb + c].out_len;
        }
        if (!fast23m::atomic_write_chunks_v23(snap.paths[fidx].c_str(), ptrs, lens, tc)) {
          wr_err.store(1, std::memory_order_relaxed);
        }
      }
    } catch (...) {
      wr_err.store(1, std::memory_order_relaxed);
    }
  };

  {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_bg));
    try {
      for (int w = 0; w < n_bg; ++w) workers.emplace_back(write_worker);
    } catch (...) {
      wr_err.store(1, std::memory_order_relaxed);
    }
    for (auto& w : workers) { if (w.joinable()) w.join(); }
  }

  snap.valid = false;
  return wr_err.load(std::memory_order_acquire);
}

}  // extern "C"
