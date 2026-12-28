#include "flirt_v23_math.hpp"
#include "flirt_v24_math.hpp"
// Bit-exact FLIRT v8 with L1d-resident 4x4x4 empty-brick
// octree skipping + 16-wide AVX-512 trilinear interpolation (0 contracted FMAs, 0 data races).
#include "newimage/costfns.h"
#include "armawrap/newmatio.h"
#include "miscmaths/miscmaths.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct FlirtStats {
  std::mutex mtx;
  uint64_t calls = 0;
  uint64_t calls_8mm = 0, calls_4mm = 0, calls_2mm = 0;
  uint64_t outer_par_calls = 0;
  double s_8mm = 0.0, s_4mm = 0.0, s_2mm = 0.0;
  uint64_t total_vox = 0;
  uint64_t slab_vox = 0;
  uint64_t brick_empty_skips = 0;
  uint64_t zero_cell_skips = 0;
  uint64_t unit_weight_hits = 0;
  uint64_t findrangex_rows = 0;
  uint64_t findrangex_o1_hits = 0;
  double wall_s = 0.0;
  ~FlirtStats() {
    if (const char* p = std::getenv("FLIRT_PROFILE_JSON")) {
      std::ofstream out(p);
      out << "{\n"
          << "  \"calls\": " << calls << ",\n"
          << "  \"outer_par_calls\": " << outer_par_calls << ",\n"
          << "  \"calls_8mm\": " << calls_8mm << ",\n"
          << "  \"s_8mm\": " << s_8mm << ",\n"
          << "  \"calls_4mm\": " << calls_4mm << ",\n"
          << "  \"s_4mm\": " << s_4mm << ",\n"
          << "  \"calls_2mm\": " << calls_2mm << ",\n"
          << "  \"s_2mm\": " << s_2mm << ",\n"
          << "  \"total_vox\": " << total_vox << ",\n"
          << "  \"slab_vox\": " << slab_vox << ",\n"
          << "  \"brick_empty_skips\": " << brick_empty_skips << ",\n"
          << "  \"zero_cell_skips\": " << zero_cell_skips << ",\n"
          << "  \"unit_weight_hits\": " << unit_weight_hits << ",\n"
          << "  \"findrangex_rows\": " << findrangex_rows << ",\n"
          << "  \"findrangex_o1_hits\": " << findrangex_o1_hits << ",\n"
          << "  \"p_corr_ratio_smoothed_s\": " << wall_s << "\n}\n";
    }
  }
};

inline FlirtStats& fstats() {
  static FlirtStats s;
  return s;
}

// Immutable snapshot holding L0 brick8_submask (<= 15 KB L1d), L1 4x4x4 brick_mask64,
// compact occupied Halo-Tiled Bricks (Mode 5: 5x5x5 = 128f = 512B 4K-aligned; Mode 9: 9x9x9 = 729f),
// and tight nonzero-cell AABB!
struct CellOctreeGrid {
  int64_t cx = 0, cy = 0, cz = 0;
  int64_t bx = 0, by = 0, bz = 0;
  int64_t sx = 0, sy = 0, sz = 0;
  int64_t nz_xmin = 1, nz_xmax = 0;
  int64_t nz_ymin = 1, nz_ymax = 0;
  int64_t nz_zmin = 1, nz_zmax = 0;
  bool v24_bounded_samples = false;
  int halo_mode = 0;  // 0=flat, 5=5x5x5 (128f), 9=9x9x9 (729f)
  std::vector<uint64_t> brick_mask64;     // 1 bit per cell, 64 cells per 4x4x4 brick
  std::vector<uint8_t> brick8_submask;    // 1 bit per 4x4x4 sub-brick inside 8x8x8 super-brick (+4B pad)
  std::vector<int32_t> brick_slot;        // Mode 5: occupied 4x4x4 slot index (-1 if empty)
  std::vector<int32_t> sbrick_slot;       // Mode 9: occupied 8x8x8 slot index (-1 if empty)
  flirt23::AlignedFloatBuf halo_data;     // 4 KiB page-aligned occupied halo bricks
};

__attribute__((always_inline)) static inline bool cell_is_nz64(
    const uint64_t* __restrict__ bm64, int64_t bx, int64_t by, int ix, int iy, int iz,
    uint64_t& bskip, uint64_t& zskip) {
  const uint64_t w = bm64[(static_cast<int64_t>(iz >> 2) * by + static_cast<int64_t>(iy >> 2)) * bx +
                          static_cast<int64_t>(ix >> 2)];
  if (!w) { ++bskip; ++zskip; return false; }
  const unsigned bit = static_cast<unsigned>(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (!((w >> bit) & 1ULL)) { ++zskip; return false; }
  return true;
}

__attribute__((always_inline)) static inline bool cell_is_nz_l0(
    const uint8_t* __restrict__ submask, int64_t sx, int64_t sy,
    const uint64_t* __restrict__ bm64, int64_t bx, int64_t by,
    int ix, int iy, int iz, int64_t& out_bidx, int64_t& out_sidx,
    uint64_t& bskip, uint64_t& zskip) {
  const int64_t sidx = (static_cast<int64_t>(iz >> 3) * sy + static_cast<int64_t>(iy >> 3)) * sx +
                       static_cast<int64_t>(ix >> 3);
  const unsigned sbit = static_cast<unsigned>((iz & 4) | ((iy & 4) >> 1) | ((ix & 4) >> 2));
  if (!((submask[sidx] >> sbit) & 1u)) {
    ++bskip; ++zskip;
    return false;
  }
  const int64_t bidx = (static_cast<int64_t>(iz >> 2) * by + static_cast<int64_t>(iy >> 2)) * bx +
                       static_cast<int64_t>(ix >> 2);
  const uint64_t w = bm64[bidx];
  const unsigned bit = static_cast<unsigned>(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (!((w >> bit) & 1ULL)) {
    ++zskip;
    return false;
  }
  out_bidx = bidx;
  out_sidx = sidx;
  return true;
}

struct CellNzCache {
  std::mutex mtx;
  const float* ptr = nullptr;
  const float* trusted_ptr = nullptr;
  int64_t tx = 0, ty = 0, tz = 0;
  uint64_t fp = 0;
  bool has_cached_fp = false;
  std::shared_ptr<const CellOctreeGrid> grid;
  std::atomic<const float*> fast_ptr{nullptr};
  std::atomic<const CellOctreeGrid*> fast_grid{nullptr};
  std::atomic<int64_t> fast_tx{0}, fast_ty{0}, fast_tz{0};

  static uint64_t fingerprint(const float* p, int64_t n) {
    uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL;
    if (n <= 0) return h;
    const int64_t pairs = n / 2;
    for (int64_t i = 0; i < pairs; ++i) {
      uint64_t w = 0;
      std::memcpy(&w, p + 2 * i, sizeof(w));
      h ^= w + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    if (n & 1) {
      uint32_t bits = 0;
      std::memcpy(&bits, p + n - 1, sizeof(bits));
      h ^= uint64_t(bits) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }

  void invalidate() {
    std::lock_guard<std::mutex> lk(mtx);
    ptr = nullptr;
    trusted_ptr = nullptr;
    tx = ty = tz = 0;
    fp = 0;
    has_cached_fp = false;
    grid.reset();
    fast_ptr.store(nullptr, std::memory_order_release);
    fast_grid.store(nullptr, std::memory_order_release);
  }

  __attribute__((always_inline)) inline const CellOctreeGrid* get_fast_trusted(
      const float* tv, int64_t nx, int64_t ny, int64_t nz_dim) const {
    if (fast_ptr.load(std::memory_order_acquire) == tv &&
        fast_tx.load(std::memory_order_relaxed) == nx &&
        fast_ty.load(std::memory_order_relaxed) == ny &&
        fast_tz.load(std::memory_order_relaxed) == nz_dim) {
      return fast_grid.load(std::memory_order_acquire);
    }
    return nullptr;
  }

  std::shared_ptr<const CellOctreeGrid> get(
      const float* tv, int64_t nx, int64_t ny, int64_t nz_dim, bool mark_trusted = false) {
    if (nx < 2 || ny < 2 || nz_dim < 2) return {};
    bool can_match_cached = false;
    {
      std::lock_guard<std::mutex> lk(mtx);
      if (trusted_ptr == tv && tx == nx && ty == ny && tz == nz_dim && grid) {
        return grid;
      }
      can_match_cached = (grid != nullptr && has_cached_fp && ptr == tv && tx == nx && ty == ny && tz == nz_dim);
    }
    // Wave 6 Breakthrough 4B: skip dead 28.9 MB single-threaded fingerprint() when grid == nullptr
    // (right after invalidate() on every usrsetscale prewarm)! Untrusted callers still fingerprint.
    const bool skip_dead_fp = flirt23::toggle_prep_v23() && mark_trusted && !can_match_cached;
    uint64_t cur_fp = 0;
    bool computed_fp = false;
    if (!skip_dead_fp) {
      const int64_t n = nx * ny * nz_dim;
      cur_fp = fingerprint(tv, n);
      computed_fp = true;
      if (can_match_cached) {
        std::lock_guard<std::mutex> lk(mtx);
        if (ptr == tv && tx == nx && ty == ny && tz == nz_dim && has_cached_fp && fp == cur_fp && grid) {
          if (mark_trusted) {
            trusted_ptr = tv;
            fast_tx.store(nx, std::memory_order_relaxed);
            fast_ty.store(ny, std::memory_order_relaxed);
            fast_tz.store(nz_dim, std::memory_order_relaxed);
            fast_grid.store(grid.get(), std::memory_order_release);
            fast_ptr.store(tv, std::memory_order_release);
          }
          return grid;
        }
      }
    }

    auto g = std::make_shared<CellOctreeGrid>();
    g->cx = nx - 1; g->cy = ny - 1; g->cz = nz_dim - 1;
    g->bx = (g->cx + 3) >> 2; g->by = (g->cy + 3) >> 2; g->bz = (g->cz + 3) >> 2;
    g->sx = (g->bx + 1) >> 1; g->sy = (g->by + 1) >> 1; g->sz = (g->bz + 1) >> 1;
    const int64_t plane = nx * ny;
    g->brick_mask64.assign(static_cast<size_t>(g->bx * g->by * g->bz), 0ULL);
    g->brick8_submask.assign(static_cast<size_t>(g->sx * g->sy * g->sz) + 4u, 0u);

    const bool want_halo = flirt23::toggle_halo_brick();
    const int req_mode = want_halo ? flirt23::toggle_halo_mode() : 0;
    std::vector<int64_t> occ_per_sz(static_cast<size_t>(g->sz), 0);
    std::vector<int64_t> slot_base_sz(static_cast<size_t>(g->sz) + 1u, 0);

    int64_t g_xmin = g->cx, g_xmax = -1;
    int64_t g_ymin = g->cy, g_ymax = -1;
    int64_t g_zmin = g->cz, g_zmax = -1;

    const bool allow_par =
#ifdef _OPENMP
        (!omp_in_parallel()) && (g->bz * g->by > 32);
#else
        false;
#endif

#if defined(__AVX512F__)
    std::atomic<bool> bounded_samples{(flirt24::rowfifo_on() || flirt24::slabtail_on()) &&
        req_mode == 0 && !flirt23::toggle_micro()};
#endif
    // Pass 1: Build bm64, L0 brick8_submask, AABB, and per-sz occupied brick counts in raw uint32_t bits!
    auto build_sz_pass1 = [&](int64_t sz_i,
                              int64_t& lxmin, int64_t& lxmax,
                              int64_t& lymin, int64_t& lymax,
                              int64_t& lzmin, int64_t& lzmax) {
#if defined(__AVX512F__)
      const int64_t first_z = sz_i * 8;
      const int64_t end_z = sz_i + 1 == g->sz ? nz_dim : first_z + 8;
      if (bounded_samples.load(std::memory_order_relaxed) &&
          !flirt24::finite_bounded_samples(tv + first_z * plane, size_t((end_z - first_z) * plane)))
        bounded_samples.store(false, std::memory_order_relaxed);
#endif
      const int64_t bz_lo = sz_i << 1;
      const int64_t bz_hi = std::min(g->bz, bz_lo + 2);
      int64_t occ4 = 0, occ8 = 0;
      for (int64_t sy_i = 0; sy_i < g->sy; ++sy_i) {
        const int64_t by_lo = sy_i << 1;
        const int64_t by_hi = std::min(g->by, by_lo + 2);
        uint8_t* srow = g->brick8_submask.data() + (sz_i * g->sy + sy_i) * g->sx;
        for (int64_t sx_i = 0; sx_i < g->sx; ++sx_i) {
          const int64_t bx_lo = sx_i << 1;
          const int64_t bx_hi = std::min(g->bx, bx_lo + 2);
          uint8_t sm = 0u;
          for (int64_t bz_i = bz_lo; bz_i < bz_hi; ++bz_i) {
            const int64_t z0 = bz_i << 2;
            const int64_t z1 = std::min(g->cz, z0 + 4);
            const unsigned sb_z = static_cast<unsigned>((bz_i & 1) << 2);
            for (int64_t by_i = by_lo; by_i < by_hi; ++by_i) {
              const int64_t y0 = by_i << 2;
              const int64_t y1 = std::min(g->cy, y0 + 4);
              const unsigned sb_zy = sb_z | static_cast<unsigned>((by_i & 1) << 1);
              uint64_t* brow = g->brick_mask64.data() + (bz_i * g->by + by_i) * g->bx;
              for (int64_t bx_i = bx_lo; bx_i < bx_hi; ++bx_i) {
                const int64_t x0 = bx_i << 2;
                const int64_t x1 = std::min(g->cx, x0 + 4);
                uint64_t mask = 0ULL;
                for (int64_t z = z0; z < z1; ++z) {
                  const int64_t dz_sh = (z & 3) << 4;
                  for (int64_t y = y0; y < y1; ++y) {
                    const int64_t dyz_sh = dz_sh | ((y & 3) << 2);
                    const float* r00 = tv + z * plane + y * nx;
                    const float* r10 = r00 + nx;
                    const float* r01 = r00 + plane;
                    const float* r11 = r10 + plane;
                    for (int64_t x = x0; x < x1; ++x) {
                      // Raw uint32_t bit test (Astra 6.3 guard: treats -0.0f as nonzero!)
                      if ((flirt23::float_raw_bits(r00[x]) | flirt23::float_raw_bits(r00[x + 1]) |
                           flirt23::float_raw_bits(r10[x]) | flirt23::float_raw_bits(r10[x + 1]) |
                           flirt23::float_raw_bits(r01[x]) | flirt23::float_raw_bits(r01[x + 1]) |
                           flirt23::float_raw_bits(r11[x]) | flirt23::float_raw_bits(r11[x + 1])) != 0u) {
                        mask |= (1ULL << static_cast<unsigned>(dyz_sh | (x & 3)));
                        if (x < lxmin) lxmin = x;
                        if (x > lxmax) lxmax = x;
                        if (y < lymin) lymin = y;
                        if (y > lymax) lymax = y;
                        if (z < lzmin) lzmin = z;
                        if (z > lzmax) lzmax = z;
                      }
                    }
                  }
                }
                brow[bx_i] = mask;
                if (mask != 0ULL) {
                  sm |= static_cast<uint8_t>(1u << (sb_zy | static_cast<unsigned>(bx_i & 1)));
                  ++occ4;
                }
              }
            }
          }
          srow[sx_i] = sm;
          if (sm != 0u) ++occ8;
        }
      }
      occ_per_sz[static_cast<size_t>(sz_i)] = (req_mode == 9) ? occ8 : occ4;
    };

    // Prepare halo allocation (called once between Pass 1 and Pass 2)
    auto prepare_halo_alloc = [&]() {
      if (req_mode == 0) { g->halo_mode = 0; return; }
      slot_base_sz[0] = 0;
      for (int64_t s = 0; s < g->sz; ++s) {
        slot_base_sz[static_cast<size_t>(s + 1)] =
            slot_base_sz[static_cast<size_t>(s)] + occ_per_sz[static_cast<size_t>(s)];
      }
      const int64_t total_occ = slot_base_sz[static_cast<size_t>(g->sz)];
      const int64_t brick_elems = (req_mode == 9) ? 729LL : 128LL;
      // Guard max_off < (1LL << 31) with flat fallback!
      if (total_occ > 0 && total_occ <= ((1LL << 31) - 1024LL) / brick_elems &&
          g->bx * g->by * g->bz <= 2147483647LL) {
        if (g->halo_data.allocate(static_cast<size_t>(total_occ * brick_elems + 16LL))) {
          if (req_mode == 5) {
            g->brick_slot.assign(static_cast<size_t>(g->bx * g->by * g->bz), -1);
            g->halo_mode = 5;
          } else {
            g->sbrick_slot.assign(static_cast<size_t>(g->sx * g->sy * g->sz), -1);
            g->halo_mode = 9;
          }
        }
      }
    };

    // Pass 2: Populate occupied compact halo bricks in parallel (exact raw float32 corner bits!)
    auto build_sz_pass2 = [&](int64_t sz_i) {
      if (g->halo_mode == 0) return;
      int32_t cur_slot = static_cast<int32_t>(slot_base_sz[static_cast<size_t>(sz_i)]);
      float* const hbase = g->halo_data.data();
      if (g->halo_mode == 5) {
        const int64_t bz_lo = sz_i << 1;
        const int64_t bz_hi = std::min(g->bz, bz_lo + 2);
        for (int64_t sy_i = 0; sy_i < g->sy; ++sy_i) {
          const int64_t by_lo = sy_i << 1;
          const int64_t by_hi = std::min(g->by, by_lo + 2);
          const uint8_t* srow = g->brick8_submask.data() + (sz_i * g->sy + sy_i) * g->sx;
          for (int64_t sx_i = 0; sx_i < g->sx; ++sx_i) {
            if (srow[sx_i] == 0u) continue;
            const int64_t bx_lo = sx_i << 1;
            const int64_t bx_hi = std::min(g->bx, bx_lo + 2);
            for (int64_t bz_i = bz_lo; bz_i < bz_hi; ++bz_i) {
              const int64_t z0 = bz_i << 2;
              for (int64_t by_i = by_lo; by_i < by_hi; ++by_i) {
                const int64_t y0 = by_i << 2;
                const int64_t row_b = (bz_i * g->by + by_i) * g->bx;
                for (int64_t bx_i = bx_lo; bx_i < bx_hi; ++bx_i) {
                  if (g->brick_mask64[static_cast<size_t>(row_b + bx_i)] == 0ULL) continue;
                  const int32_t slot = cur_slot++;
                  g->brick_slot[static_cast<size_t>(row_b + bx_i)] = slot;
                  float* dst = hbase + (static_cast<int64_t>(slot) << 7);
                  const int64_t x0 = bx_i << 2;
                  for (int64_t hz = 0; hz < 5; ++hz) {
                    const int64_t gz = z0 + hz;
                    float* dz_p = dst + hz * 25;
                    if (gz >= nz_dim) { std::memset(dz_p, 0, 25 * sizeof(float)); continue; }
                    for (int64_t hy = 0; hy < 5; ++hy) {
                      const int64_t gy = y0 + hy;
                      float* dy_p = dz_p + hy * 5;
                      if (gy >= ny) { std::memset(dy_p, 0, 5 * sizeof(float)); continue; }
                      const float* sptr = tv + gz * plane + gy * nx + x0;
                      const int64_t avail = std::min<int64_t>(5, nx - x0);
                      if (avail > 0) std::memcpy(dy_p, sptr, static_cast<size_t>(avail) * sizeof(float));
                      for (int64_t hx = avail; hx < 5; ++hx) dy_p[hx] = 0.0f;
                    }
                  }
                  dst[125] = 0.0f; dst[126] = 0.0f; dst[127] = 0.0f;
                }
              }
            }
          }
        }
      } else if (g->halo_mode == 9) {
        const int64_t z0 = sz_i << 3;
        for (int64_t sy_i = 0; sy_i < g->sy; ++sy_i) {
          const int64_t y0 = sy_i << 3;
          const int64_t srow_off = (sz_i * g->sy + sy_i) * g->sx;
          for (int64_t sx_i = 0; sx_i < g->sx; ++sx_i) {
            if (g->brick8_submask[static_cast<size_t>(srow_off + sx_i)] == 0u) continue;
            const int32_t slot = cur_slot++;
            g->sbrick_slot[static_cast<size_t>(srow_off + sx_i)] = slot;
            float* dst = hbase + static_cast<int64_t>(slot) * 729LL;
            const int64_t x0 = sx_i << 3;
            for (int64_t hz = 0; hz < 9; ++hz) {
              const int64_t gz = z0 + hz;
              float* dz_p = dst + hz * 81;
              if (gz >= nz_dim) { std::memset(dz_p, 0, 81 * sizeof(float)); continue; }
              for (int64_t hy = 0; hy < 9; ++hy) {
                const int64_t gy = y0 + hy;
                float* dy_p = dz_p + hy * 9;
                if (gy >= ny) { std::memset(dy_p, 0, 9 * sizeof(float)); continue; }
                const float* sptr = tv + gz * plane + gy * nx + x0;
                const int64_t avail = std::min<int64_t>(9, nx - x0);
                if (avail > 0) std::memcpy(dy_p, sptr, static_cast<size_t>(avail) * sizeof(float));
                for (int64_t hx = avail; hx < 9; ++hx) dy_p[hx] = 0.0f;
              }
            }
          }
        }
      }
    };

    if (allow_par) {
      #pragma omp parallel
      {
        int64_t lxmin = g->cx, lxmax = -1;
        int64_t lymin = g->cy, lymax = -1;
        int64_t lzmin = g->cz, lzmax = -1;
        #pragma omp for schedule(static)
        for (int64_t sz_i = 0; sz_i < g->sz; ++sz_i) {
          build_sz_pass1(sz_i, lxmin, lxmax, lymin, lymax, lzmin, lzmax);
        }
        #pragma omp critical
        {
          if (lxmin < g_xmin) g_xmin = lxmin;
          if (lxmax > g_xmax) g_xmax = lxmax;
          if (lymin < g_ymin) g_ymin = lymin;
          if (lymax > g_ymax) g_ymax = lymax;
          if (lzmin < g_zmin) g_zmin = lzmin;
          if (lzmax > g_zmax) g_zmax = lzmax;
        }
        #pragma omp barrier
        #pragma omp single
        {
          prepare_halo_alloc();
        }
        if (g->halo_mode != 0) {
          #pragma omp for schedule(static)
          for (int64_t sz_i = 0; sz_i < g->sz; ++sz_i) {
            build_sz_pass2(sz_i);
          }
        }
      }
    } else {
      for (int64_t sz_i = 0; sz_i < g->sz; ++sz_i) {
        build_sz_pass1(sz_i, g_xmin, g_xmax, g_ymin, g_ymax, g_zmin, g_zmax);
      }
      prepare_halo_alloc();
      if (g->halo_mode != 0) {
        for (int64_t sz_i = 0; sz_i < g->sz; ++sz_i) {
          build_sz_pass2(sz_i);
        }
      }
    }

#if defined(__AVX512F__)
    g->v24_bounded_samples = bounded_samples.load(std::memory_order_relaxed);
#endif
    if (g_xmax >= g_xmin) {
      g->nz_xmin = g_xmin; g->nz_xmax = g_xmax;
      g->nz_ymin = g_ymin; g->nz_ymax = g_ymax;
      g->nz_zmin = g_zmin; g->nz_zmax = g_zmax;
    } else {
      g->nz_xmin = 1; g->nz_xmax = 0;
      g->nz_ymin = 1; g->nz_ymax = 0;
      g->nz_zmin = 1; g->nz_zmax = 0;
    }

    std::lock_guard<std::mutex> lk(mtx);
    grid = g;
    tx = nx; ty = ny; tz = nz_dim;
    fp = cur_fp;
    has_cached_fp = computed_fp;
    ptr = tv;
    trusted_ptr = mark_trusted ? tv : nullptr;
    if (mark_trusted) {
      fast_tx.store(nx, std::memory_order_relaxed);
      fast_ty.store(ny, std::memory_order_relaxed);
      fast_tz.store(nz_dim, std::memory_order_relaxed);
      fast_grid.store(grid.get(), std::memory_order_release);
      fast_ptr.store(tv, std::memory_order_release);
    } else {
      fast_ptr.store(nullptr, std::memory_order_release);
      fast_grid.store(nullptr, std::memory_order_release);
    }
    return grid;
  }
};

inline CellNzCache& cell_nz_cache() {
  static CellNzCache c;
  return c;
}

inline bool fast_in_interp_bounds(int64_t tx, int64_t ty, int64_t tz, float x, float y, float z) {
  const int64_t ix = static_cast<int64_t>(x);
  const int64_t iy = static_cast<int64_t>(y);
  const int64_t iz = static_cast<int64_t>(z);
  return (ix >= 0 && iy >= 0 && iz >= 0 && ix + 1 < tx && iy + 1 < ty && iz + 1 < tz);
}

__attribute__((always_inline)) inline void finish_findrangex_v24(
    unsigned int& xmin1, unsigned int& xmax1, float o1, float o2, float o3,
    float a11, float a21, float a31, float xb2, float yb2, float zb2,
    uint64_t& rows_cnt, uint64_t& o1_hits) {
  ++rows_cnt;
  const unsigned int xminT = xmin1, xmaxT = xmax1;
  float x = o1, y = o2, z = o3;
  x += xminT * a11; y += xminT * a21; z += xminT * a31;

  const unsigned int N = xmaxT - xminT;
  if (x >= 0.0f && x <= xb2 && y >= 0.0f && y <= yb2 && z >= 0.0f && z <= zb2) {
    const double max_c = double(std::max({xb2, yb2, zb2})) + 1.0;
    const double margin = double(N) * max_c * 2.0e-7 + 1.0e-4;
    const double xe = double(x) + double(N) * double(a11);
    const double ye = double(y) + double(N) * double(a21);
    const double ze = double(z) + double(N) * double(a31);
    if (xe >= margin && xe <= double(xb2) - margin &&
        ye >= margin && ye <= double(yb2) - margin &&
        ze >= margin && ze <= double(zb2) - margin) {
      ++o1_hits;
      return;
    }
  }
  for (unsigned int xc = xminT; xc <= xmaxT; ++xc) {
    const bool inbounds = ((x <= xb2) && (x >= 0.0f) && (y <= yb2) && (y >= 0.0f) &&
                           (z <= zb2) && (z >= 0.0f));
    if ((xc == xmin1) && (!inbounds)) xmin1++;
    else if (!inbounds) { xmax1 = xc - 1; return; }
    x += a11; y += a21; z += a31;
  }
}

__attribute__((always_inline)) inline void certified_findrangex(unsigned int& xmin1, unsigned int& xmax1,
                                 float o1, float o2, float o3,
                                 float a11, float a21, float a31,
                                 unsigned int xb1, float xb2, float yb2, float zb2,
                                 uint64_t& rows_cnt, uint64_t& o1_hits) {
  float x1, x2, xmin, xmax, xmin0 = 0.0f, xmax0 = static_cast<float>(xb1);
  if (std::fabs(double(a11)) < 1e-8) {
    if ((0.0f <= o1) && (o1 <= xb2)) { x1 = -1.0e8f; x2 = 1.0e8f; }
    else { x1 = -1.0e8f; x2 = -1.0e8f; }
  } else { x1 = -o1 / a11; x2 = (xb2 - o1) / a11; }
  xmin = std::min(x1, x2); xmax = std::max(x1, x2);
  xmin0 = std::max(xmin0, xmin); xmax0 = std::min(xmax0, xmax);

  if (std::fabs(double(a21)) < 1e-8) {
    if ((0.0f <= o2) && (o2 <= yb2)) { x1 = -1.0e8f; x2 = 1.0e8f; }
    else { x1 = -1.0e8f; x2 = -1.0e8f; }
  } else { x1 = -o2 / a21; x2 = (yb2 - o2) / a21; }
  xmin = std::min(x1, x2); xmax = std::max(x1, x2);
  xmin0 = std::max(xmin0, xmin); xmax0 = std::min(xmax0, xmax);

  if (std::fabs(double(a31)) < 1e-8) {
    if ((0.0f <= o3) && (o3 <= zb2)) { x1 = -1.0e8f; x2 = 1.0e8f; }
    else { x1 = -1.0e8f; x2 = -1.0e8f; }
  } else { x1 = -o3 / a31; x2 = (zb2 - o3) / a31; }
  xmin = std::min(x1, x2); xmax = std::max(x1, x2);
  xmin0 = std::max(xmin0, xmin); xmax0 = std::min(xmax0, xmax);

  if (xmax0 < xmin0) { xmax1 = 0; xmin1 = 1; return; }
  xmin1 = static_cast<unsigned int>(flirt23::fast_ceilf(xmin0));
  xmax1 = static_cast<unsigned int>(flirt23::fast_floorf(xmax0));
  if (xmax1 < xmin1) return;

  finish_findrangex_v24(xmin1, xmax1, o1, o2, o3, a11, a21, a31,
                       xb2, yb2, zb2, rows_cnt, o1_hits);
}

__attribute__((always_inline)) inline bool propose_unit_slab(unsigned int xmin, unsigned int xmax,
                              float o1_min, float o2_min, float o3_min,
                              float a11, float a21, float a31,
                              float xb2, float yb2, float zb2,
                              float sx, float sy, float sz,
                              unsigned int& xu0, unsigned int& xu1) {
  if (xmax < xmin + 3) return false;
  const double max_c = double(std::max({xb2, yb2, zb2})) + 1.0;
  const double pad = double(xmax - xmin) * max_c * 3.0e-7 + 2.0e-3;
  double lo = double(xmin + 1), hi = double(xmax - 1);
  auto clip_axis = [&](double o0, double a, double sm, double b2) -> bool {
    const double lo_v = std::max(0.0, sm) + pad;
    const double hi_v = b2 - std::max(0.0, sm) - pad;
    if (lo_v >= hi_v) return false;
    if (std::fabs(a) < 1.0e-12) return (o0 >= lo_v && o0 <= hi_v);
    double t1 = (lo_v - o0) / a, t2 = (hi_v - o0) / a;
    if (t1 > t2) std::swap(t1, t2);
    lo = std::max(lo, double(xmin) + t1);
    hi = std::min(hi, double(xmin) + t2);
    return lo <= hi;
  };
  if (!clip_axis(double(o1_min), double(a11), double(sx), double(xb2))) return false;
  if (!clip_axis(double(o2_min), double(a21), double(sy), double(yb2))) return false;
  if (!clip_axis(double(o3_min), double(a31), double(sz), double(zb2))) return false;
  const unsigned int c0 = static_cast<unsigned int>(flirt23::fast_ceild(lo));
  const unsigned int c1 = static_cast<unsigned int>(flirt23::fast_floord(hi));
  if (c0 > c1 || c0 <= xmin || c1 >= xmax) return false;
  xu0 = c0; xu1 = c1;
  return true;
}

__attribute__((always_inline)) inline bool verify_unit_slab_start(float o1, float o2, float o3,
                                   float a11, float a21, float a31,
                                   unsigned int M,
                                   float xb2, float yb2, float zb2,
                                   float sx, float sy, float sz,
                                   int64_t tx, int64_t ty, int64_t tz) {
  const float lo1 = std::max(0.0f, sx), hi1 = std::min(xb2 - sx, float(tx - 1) - 1.0e-3f);
  const float lo2 = std::max(0.0f, sy), hi2 = std::min(yb2 - sy, float(ty - 1) - 1.0e-3f);
  const float lo3 = std::max(0.0f, sz), hi3 = std::min(zb2 - sz, float(tz - 1) - 1.0e-3f);
  if (!(o1 >= lo1 && o1 <= hi1 && (xb2 - o1) >= sx &&
        o2 >= lo2 && o2 <= hi2 && (yb2 - o2) >= sy &&
        o3 >= lo3 && o3 <= hi3 && (zb2 - o3) >= sz)) return false;
  const double max_c = double(std::max({xb2, yb2, zb2})) + 1.0;
  const double margin = double(M) * max_c * 2.5e-7 + 1.0e-4;
  const double e1 = double(o1) + double(M) * double(a11);
  const double e2 = double(o2) + double(M) * double(a21);
  const double e3 = double(o3) + double(M) * double(a31);
  return (e1 >= double(lo1) + margin && e1 <= double(hi1) - margin &&
          e2 >= double(lo2) + margin && e2 <= double(hi2) - margin &&
          e3 >= double(lo3) + margin && e3 <= double(hi3) - margin);
}

__attribute__((always_inline)) inline float tri_interp_ptr(const float* tv, int64_t tx, int64_t plane,
                            int ix, int iy, int iz, float o1, float o2, float o3) {
  const float dx = o1 - ix, dy = o2 - iy, dz = o3 - iz;
  const float* p0 = tv + iz * plane + iy * tx + ix;
  const float v000 = p0[0], v100 = p0[1];
  const float v010 = p0[tx], v110 = p0[tx + 1];
  const float* p1 = p0 + plane;
  const float v001 = p1[0], v101 = p1[1];
  const float v011 = p1[tx], v111 = p1[tx + 1];
  const float temp1 = (v100 - v000) * dx + v000;
  const float temp2 = (v101 - v001) * dx + v001;
  const float temp3 = (v110 - v010) * dx + v010;
  const float temp4 = (v111 - v011) * dx + v011;
  const float temp5 = (temp3 - temp1) * dy + temp1;
  const float temp6 = (temp4 - temp2) * dy + temp2;
  return (temp6 - temp5) * dz + temp5;
}

// 16-wide AVX-512F non-contracted trilinear interpolation (0 FMAs, exact float32 order!).
#if defined(__AVX512F__)
inline void tri_interp_batch16(const float* const p0[16], int64_t tx, int64_t plane,
                               const float dx[16], const float dy[16], const float dz[16],
                               float out[16]) {
  alignas(64) float a000[16], a100[16], a010[16], a110[16], a001[16], a101[16], a011[16], a111[16];
  for (int l = 0; l < 16; ++l) {
    const float* q0 = p0[l];
    const float* q1 = q0 + plane;
    a000[l] = q0[0];  a100[l] = q0[1];
    a010[l] = q0[tx]; a110[l] = q0[tx + 1];
    a001[l] = q1[0];  a101[l] = q1[1];
    a011[l] = q1[tx]; a111[l] = q1[tx + 1];
  }
  const __m512 vdx = _mm512_load_ps(dx);
  const __m512 vdy = _mm512_load_ps(dy);
  const __m512 vdz = _mm512_load_ps(dz);
  const __m512 v000 = _mm512_load_ps(a000), v100 = _mm512_load_ps(a100);
  const __m512 v010 = _mm512_load_ps(a010), v110 = _mm512_load_ps(a110);
  const __m512 v001 = _mm512_load_ps(a001), v101 = _mm512_load_ps(a101);
  const __m512 v011 = _mm512_load_ps(a011), v111 = _mm512_load_ps(a111);
  const __m512 t1 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v100, v000), vdx), v000);
  const __m512 t2 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v101, v001), vdx), v001);
  const __m512 t3 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v110, v010), vdx), v010);
  const __m512 t4 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(v111, v011), vdx), v011);
  const __m512 t5 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t3, t1), vdy), t1);
  const __m512 t6 = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t4, t2), vdy), t2);
  const __m512 vr = _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(t6, t5), vdz), t5);
  _mm512_store_ps(out, vr);
}
#endif

struct RleNumEv { uint32_t unit_run; float w_frac; };
struct ValEv { float w; float v; };

struct ParWorkspace {
  int nthr = 0, bins_cap = 0;
  std::vector<flirt21::FastFlatBuf<RleNumEv>> num_buf;
  std::vector<flirt21::FastFlatBuf<ValEv>> val_buf;
  std::vector<uint32_t> cur_run;
  void ensure(int t, int nb) {
    const int need_bins = nb + 1;
    if (nthr != t || bins_cap < need_bins) {
      nthr = t; bins_cap = std::max(need_bins, 257);
      const size_t tot = static_cast<size_t>(nthr) * static_cast<size_t>(bins_cap);
      num_buf.clear(); num_buf.resize(tot);
      val_buf.clear(); val_buf.resize(tot);
      cur_run.assign(tot, 0u);
      for (int th = 0; th < nthr; ++th) {
        val_buf[static_cast<size_t>(th) * static_cast<size_t>(bins_cap)].reserve(4096);
        for (int b = 1; b < bins_cap; ++b) {
          val_buf[static_cast<size_t>(th) * static_cast<size_t>(bins_cap) + static_cast<size_t>(b)].reserve(256);
        }
      }
    }
  }
};

__attribute__((always_inline)) static inline float tri_interp_strided(
    const float* __restrict__ p0, int64_t sy, int64_t sz, float dx, float dy, float dz) {
  const float v000 = p0[0], v100 = p0[1];
  const float v010 = p0[sy], v110 = p0[sy + 1];
  const float* p1 = p0 + sz;
  const float v001 = p1[0], v101 = p1[1];
  const float v011 = p1[sy], v111 = p1[sy + 1];
  const float t1 = (v100 - v000) * dx + v000;
  const float t2 = (v101 - v001) * dx + v001;
  const float t3 = (v110 - v010) * dx + v010;
  const float t4 = (v111 - v011) * dx + v011;
  const float t5 = (t3 - t1) * dy + t1;
  const float t6 = (t4 - t2) * dy + t2;
  return (t6 - t5) * dz + t5;
}

__attribute__((always_inline)) inline void replay_rle_add(
    float& acc, uint32_t run, float w_frac, bool rn_even = true) {
  if (run > 0u) flirt23::binade_jump_add1(acc, run, rn_even);
  if (w_frac >= 0.0f) acc += w_frac;
}

}  // namespace

extern "C" void flirt_v5_prewarm_cell_nz(const NEWIMAGE::volume<float>* vtest) {
  if (vtest) cell_nz_cache().get(vtest->fbegin(), vtest->xsize(), vtest->ysize(), vtest->zsize(), true);
}

extern "C" void flirt_v5_invalidate_cell_nz() {
  cell_nz_cache().invalidate();
}

static thread_local int g_v21_inner_thr = 0;
extern "C" void flirt_v21_set_inner_threads(int n) { g_v21_inner_thr = n; }
extern "C" void flirt_v21_bump_bin_epoch() { flirt21::bump_ref_bin_epoch(); }
extern "C" uint64_t flirt_v21_get_bin_epoch() { return flirt21::ref_bin_epoch(); }

struct SliceWorkCache {
  struct Snap {
    uint64_t epoch = 0;
    const int* bindex_key = nullptr;
    unsigned int rx = 0, ry = 0, rz = 0;
    std::vector<uint64_t> ps;
  };
  std::mutex mtx;
  std::shared_ptr<const Snap> snap;

  std::shared_ptr<const Snap> get_ps(const int* bindex, unsigned int rx, unsigned int ry, unsigned int rz) {
    const uint64_t ep = flirt21::ref_bin_epoch();
    {
      auto cur = std::atomic_load(&snap);
      if (cur && cur->epoch == ep && cur->bindex_key == bindex &&
          cur->rx == rx && cur->ry == ry && cur->rz == rz) {
        return cur;
      }
    }
    std::lock_guard<std::mutex> lk(mtx);
    {
      auto cur = std::atomic_load(&snap);
      if (cur && cur->epoch == ep && cur->bindex_key == bindex &&
          cur->rx == rx && cur->ry == ry && cur->rz == rz) {
        return cur;
      }
    }
    auto s = std::make_shared<Snap>();
    s->epoch = ep; s->bindex_key = bindex; s->rx = rx; s->ry = ry; s->rz = rz;
    s->ps.assign(static_cast<size_t>(rz) + 1, 0);
    const size_t plane = static_cast<size_t>(rx) * ry;
    for (unsigned int z = 0; z < rz; ++z) {
      const int* zp = bindex + z * plane;
      uint64_t nz = 0;
      for (size_t i = 0; i < plane; ++i) {
        if (zp[i] > 0) ++nz;
      }
      s->ps[z + 1] = s->ps[z] + 1ULL + 4ULL * nz;
    }
    std::shared_ptr<const Snap> cs = s;
    std::atomic_store(&snap, cs);
    return cs;
  }
};
static SliceWorkCache& slice_work_cache() {
  static SliceWorkCache c;
  return c;
}

namespace NEWIMAGE {

// ---------------------------------------------------------------------------
// Wave 6 Unified Serial & 2mm Chunk-Arena / UF:1-2 Dynamic-Handoff Kernels
// ---------------------------------------------------------------------------
namespace {

struct alignas(64) LocalStats23 {
  uint64_t vox = 0, slab = 0, bskip = 0, zskip = 0, unit = 0, rows = 0, o1 = 0;
};

static inline float reduce_bins_v24(float* numy, float* sumy, float* sumy2, int no_bins) {
  float corr_ratio = 0.0f, var = 0.0f, totsumy = 0.0f, totsumy2 = 0.0f, numtoty = 0.0f;
  numy[no_bins - 1] += numy[no_bins];
  sumy[no_bins - 1] += sumy[no_bins];
  sumy2[no_bins - 1] += sumy2[no_bins];
  numy[no_bins] = 0.0f; sumy[no_bins] = 0.0f; sumy2[no_bins] = 0.0f;

  for (int b = 0; b < no_bins; ++b) {
    if (numy[b] > 2.0f) {
      numtoty += numy[b];
      totsumy += sumy[b];
      totsumy2 += sumy2[b];
      var = (sumy2[b] - sumy[b] * sumy[b] / numy[b]) / (numy[b] - 1);
      corr_ratio += var * ((float)numy[b]);
    }
  }
  if (numtoty > 0) corr_ratio /= ((float)numtoty);
  if (numtoty > 1) var = (totsumy2 - totsumy * totsumy / numtoty) / (numtoty - 1);
  if (var > 0.0f) corr_ratio /= var;

  return ((numtoty <= 1) || (var <= 0.0f)) ? 0.0f : (1.0f - corr_ratio);
}

struct EvalParams23 {
  const float* tv = nullptr;
  const CellOctreeGrid* gptr = nullptr;
  const flirt23::RefRowBounds* rb_ptr = nullptr;
  const int* bindex = nullptr;
  const uint8_t* bindex_u8 = nullptr;
  unsigned int rx = 0, ry = 0, rz = 0;
  unsigned int xb1 = 0, yb1 = 0, zb1 = 0;
  int64_t tx = 0, ty = 0, tz = 0, tplane = 0;
  float xb2 = 0.0f, yb2 = 0.0f, zb2 = 0.0f, padval = 0.0f;
  float a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f;
  float a21 = 0.0f, a22 = 0.0f, a23 = 0.0f, a24 = 0.0f;
  float a31 = 0.0f, a32 = 0.0f, a33 = 0.0f, a34 = 0.0f;
  float smoothx = 0.0f, smoothy = 0.0f, smoothz = 0.0f;
  double max_c = 0.0;
  int no_bins = 0;
  int halo_mode = 0;
  bool vox32_safe = false;
  bool use_aabb = false;
  bool aabb_empty = false;
  bool aabb_worth_split = false;
  bool use_micro = true;
  bool want_prof = false;
  double aabb_L1 = 0.0, aabb_U1 = 0.0, aabb_L2 = 0.0, aabb_U2 = 0.0, aabb_L3 = 0.0, aabb_U3 = 0.0;
  float aabb_fL1 = 0.0f, aabb_fU1 = 0.0f, aabb_fL2 = 0.0f, aabb_fU2 = 0.0f, aabb_fL3 = 0.0f, aabb_fU3 = 0.0f;
};

#if defined(__AVX512F__)
static inline bool row_geometry_safe_v24(const EvalParams23& p, bool rn_even, const float a[3][4]) {
  return rn_even && p.rx > 0 && p.ry > 0 && p.rz > 0 &&
      p.rx <= 65535u && p.ry <= 65535u && p.rz <= 65535u &&
      std::isfinite(p.smoothx) && std::isfinite(p.smoothy) && std::isfinite(p.smoothz) &&
      p.smoothx > 0.f && p.smoothy > 0.f && p.smoothz > 0.f &&
      flirt24::finite_bounded_ray(a, p.rx, p.ry, p.rz);
}
#endif

// Core per-z-range kernel specialized on <HALO_MODE, USE_U8, IS_DIRECT>:
// - HALO_MODE == 0: flat tv; HALO_MODE == 5: 5x5x5 128f halo bricks; HALO_MODE == 9: 9x9x9 729f halo bricks
// - USE_U8: compact uint8_t bindex_u8 (16B SSE load + ptest) vs int32_t bindex
// - IS_DIRECT == true: writes directly into numy/sumy/sumy2 with RLE uint32_t runs[] (serial or Chunk 0)
// - IS_DIRECT == false: writes into WorkerArena23 (4B unit ValBlock23 + rare 12B BdrBlock23 + NumBlock23)
template <int HALO_MODE, bool USE_U8, bool IS_DIRECT, bool USE_MICRO = false, bool USE_FIFO = false, bool USE_TAIL = false>
static inline void eval_z_range_v23(
    const EvalParams23& P,
    unsigned int z_lo, unsigned int z_hi,
    bool rn_even,
    float* __restrict__ numy,
    float* __restrict__ sumy,
    float* __restrict__ sumy2,
    uint32_t* __restrict__ runs,
    flirt23::WorkerArena23* arena,
    LocalStats23& st) {
  const float* const __restrict__ l_tv = P.tv;
  const CellOctreeGrid* const gptr = P.gptr;
  const uint64_t* const __restrict__ l_bm64 = gptr ? gptr->brick_mask64.data() : nullptr;
  const uint8_t* const __restrict__ l_submask = gptr ? gptr->brick8_submask.data() : nullptr;
  const float* const __restrict__ l_halo = (HALO_MODE != 0 && gptr) ? gptr->halo_data.data() : nullptr;
  const int32_t* const __restrict__ l_bslot = (HALO_MODE == 5 && gptr) ? gptr->brick_slot.data() : nullptr;
  const int32_t* const __restrict__ l_sslot = (HALO_MODE == 9 && gptr) ? gptr->sbrick_slot.data() : nullptr;
  const int64_t l_bx = gptr ? gptr->bx : 0, l_by = gptr ? gptr->by : 0;
  const int64_t l_sx = gptr ? gptr->sx : 0, l_sy = gptr ? gptr->sy : 0;
  const int64_t l_tx = P.tx, l_ty = P.ty, l_tz = P.tz, l_tplane = P.tplane;
  const unsigned int rx = P.rx, ry = P.ry, xb1 = P.xb1, yb1 = P.yb1;
  const float xb2 = P.xb2, yb2 = P.yb2, zb2 = P.zb2, padval = P.padval;
  const float a11 = P.a11, a12 = P.a12, a13 = P.a13, a14 = P.a14;
  const float a21 = P.a21, a22 = P.a22, a23 = P.a23, a24 = P.a24;
  const float a31 = P.a31, a32 = P.a32, a33 = P.a33, a34 = P.a34;
  const float smoothx = P.smoothx, smoothy = P.smoothy, smoothz = P.smoothz;
  const double max_c = P.max_c;
  const uint16_t* const __restrict__ l_b0_lo = P.rb_ptr ? P.rb_ptr->row_b0_lo.data() : nullptr;
  const uint16_t* const __restrict__ l_b0_hi = P.rb_ptr ? P.rb_ptr->row_b0_hi.data() : nullptr;
  const bool use_aabb = P.use_aabb, aabb_empty = P.aabb_empty, aabb_worth_split = P.aabb_worth_split;
  const bool use_micro = P.use_micro, vox32_safe = P.vox32_safe;

  constexpr int64_t H_SY = (HALO_MODE == 5) ? 5 : ((HALO_MODE == 9) ? 9 : 0);
  constexpr int64_t H_SZ = (HALO_MODE == 5) ? 25 : ((HALO_MODE == 9) ? 81 : 0);
  const float* const __restrict__ tri_base = (HALO_MODE != 0) ? l_halo : l_tv;
  const int64_t tri_sy = (HALO_MODE != 0) ? H_SY : l_tx;
  const int64_t tri_sz = (HALO_MODE != 0) ? H_SZ : l_tplane;

  auto push_val_unit = [&](int b, float val) __attribute__((always_inline)) {
    if constexpr (IS_DIRECT) {
      sumy[b] += val;
      sumy2[b] += val * val;
    } else {
      arena->push_unit(b, val);
    }
  };

  auto scalar_eval_cell = [&](int ix, int iy, int iz, float o1, float o2, float o3, float& out_val)
      __attribute__((always_inline)) -> bool {
    if constexpr (HALO_MODE != 0) {
      int64_t bidx = 0, sidx = 0;
      if (!cell_is_nz_l0(l_submask, l_sx, l_sy, l_bm64, l_bx, l_by, ix, iy, iz, bidx, sidx, st.bskip, st.zskip)) {
        return false;
      }
      const float dx = o1 - ix, dy = o2 - iy, dz = o3 - iz;
      if constexpr (HALO_MODE == 5) {
        const int64_t off = (static_cast<int64_t>(l_bslot[bidx]) << 7) +
                            static_cast<int64_t>(iz & 3) * 25 + static_cast<int64_t>(iy & 3) * 5 + (ix & 3);
        out_val = tri_interp_strided(l_halo + off, 5, 25, dx, dy, dz);
      } else {
        const int64_t off = static_cast<int64_t>(l_sslot[sidx]) * 729LL +
                            static_cast<int64_t>(iz & 7) * 81 + static_cast<int64_t>(iy & 7) * 9 + (ix & 7);
        out_val = tri_interp_strided(l_halo + off, 9, 81, dx, dy, dz);
      }
      return true;
    } else {
      if (l_bm64 && !cell_is_nz64(l_bm64, l_bx, l_by, ix, iy, iz, st.bskip, st.zskip)) return false;
      out_val = tri_interp_ptr(l_tv, l_tx, l_tplane, ix, iy, iz, o1, o2, o3);
      return true;
    }
  };

  // Wave 6 Breakthrough 2C: ALWAYS-INLINE eval_border (eliminates 116ms out-of-line calls!)
  auto eval_border = [&](unsigned int x, unsigned int xmin, unsigned int xmax,
                         int b, float o1, float o2, float o3) __attribute__((always_inline)) {
    if (!((x == xmin) || (x == xmax)) || fast_in_interp_bounds(l_tx, l_ty, l_tz, o1, o2, o3)) {
      ++st.vox;
      float weight = 1.0f;
      bool is_unit = true;
      if (o1 < smoothx) { weight *= o1 / smoothx; is_unit = false; }
      else if ((xb2 - o1) < smoothx) { weight *= (xb2 - o1) / smoothx; is_unit = false; }
      if (o2 < smoothy) { weight *= o2 / smoothy; is_unit = false; }
      else if ((yb2 - o2) < smoothy) { weight *= (yb2 - o2) / smoothy; is_unit = false; }
      if (o3 < smoothz) { weight *= o3 / smoothz; is_unit = false; }
      else if ((zb2 - o3) < smoothz) { weight *= (zb2 - o3) / smoothz; is_unit = false; }
      if (weight < 0.0f) { weight = 0.0f; is_unit = false; }

      if (is_unit) {
        ++st.unit;
        ++runs[b];
      } else {
        if constexpr (IS_DIRECT) {
          if (runs[b] > 0u) {
            flirt23::binade_jump_add1(numy[b], runs[b], rn_even);
            runs[b] = 0u;
          }
          numy[b] += weight;
        } else {
          arena->push_num_frac(b, runs[b], weight);
          runs[b] = 0u;
        }
      }

      const int ix = static_cast<int>(o1), iy = static_cast<int>(o2), iz = static_cast<int>(o3);
      if (ix >= 0 && iy >= 0 && iz >= 0 && ix < l_tx - 1 && iy < l_ty - 1 && iz < l_tz - 1) {
        float val = 0.0f;
        if (scalar_eval_cell(ix, iy, iz, o1, o2, o3, val) && val != 0.0f) {
          if (is_unit) {
            push_val_unit(b, val);
          } else if constexpr (IS_DIRECT) {
            const float wv = weight * val;
            sumy[b] += wv;
            sumy2[b] += wv * val;
          } else {
            arena->push_bdr(b, weight, val);
          }
        }
      } else if (padval != 0.0f) {
        if (is_unit) {
          push_val_unit(b, padval);
        } else if constexpr (IS_DIRECT) {
          const float wv = weight * padval;
          sumy[b] += wv;
          sumy2[b] += wv * padval;
        } else {
          arena->push_bdr(b, weight, padval);
        }
      }
    }
  };

#if defined(__AVX512F__)
  const __m512i v_bx = _mm512_set1_epi32(static_cast<int>(l_bx));
  const __m512i v_by = _mm512_set1_epi32(static_cast<int>(l_by));
  const __m512i v_sx = _mm512_set1_epi32(static_cast<int>(l_sx));
  const __m512i v_sy = _mm512_set1_epi32(static_cast<int>(l_sy));
  const __m512i v_tx = _mm512_set1_epi32(static_cast<int>(l_tx));
  const __m512i v_ty = _mm512_set1_epi32(static_cast<int>(l_ty));
  const __m512i v_mask3 = _mm512_set1_epi32(3);
  const __m512i v_mask7 = _mm512_set1_epi32(7);
  const __m512i v_four  = _mm512_set1_epi32(4);
  const __m512i v_one32 = _mm512_set1_epi32(1);
  const __m512i v_729   = _mm512_set1_epi32(729);
  const __m512i v_one64 = _mm512_set1_epi64(1ULL);
  const __m512i v_zero  = _mm512_setzero_si512();

  alignas(64) int32_t buf_off[32]{}, buf_b[32]{};
  alignas(64) float buf_dx[32]{}, buf_dy[32]{}, buf_dz[32]{}, out16[16]{};
  int act_cnt = 0;
  const float affine24[3][4] = {{a11,a12,a13,a14},{a21,a22,a23,a24},{a31,a32,a33,a34}};
  const flirt24::FlatInterp flat24{l_tv, int(l_tx), int(l_ty), int(l_tz),
                                  {xb2,yb2,zb2}, {smoothx,smoothy,smoothz}, padval};
  const bool row16_on = flirt24::row16_prologue_on() &&
      row_geometry_safe_v24(P, rn_even, affine24);
  constexpr bool fifo_on = USE_FIFO;
  constexpr bool use_mask_tail = USE_TAIL;
  flirt24::Row16 rows24;
  flirt24::EventFifo fifo24;

  auto flush_fifo = [&]() __attribute__((noinline)) {
    const unsigned n = std::min(fifo24.n, 16u);
    alignas(64) float val[16], w[16];
    flirt24::eval_fifo_packet(flat24, fifo24, n, val, w);
    for (unsigned i = 0; i < n; ++i) {
      const int b = fifo24.bin[i];
      if ((fifo24.frac >> i) & 1u) {
        if constexpr (IS_DIRECT) {
          flirt23::binade_jump_add1(numy[b], fifo24.preceding[i], rn_even);
          numy[b] += w[i];
          if (val[i] != 0.f) {
            const float wv = w[i] * val[i];
            sumy[b] += wv;
            sumy2[b] += wv * val[i];
          }
        } else {
          arena->push_num_frac(b, fifo24.preceding[i], w[i]);
          if (val[i] != 0.f) arena->push_bdr(b, w[i], val[i]);
        }
      } else if (val[i] != 0.f) {
        push_val_unit(b, val[i]);
      }
    }
    fifo24.n -= n;
    fifo24.raw = fifo24.frac = 0;
    // Only a compressed unit-slab append can have overflow into the next packet.
    if (fifo24.n) {
      const auto k = flirt24::lanes16(fifo24.n);
      _mm512_store_si512(fifo24.off, _mm512_maskz_loadu_epi32(k, fifo24.off + 16));
      _mm512_store_si512(fifo24.bin, _mm512_maskz_loadu_epi32(k, fifo24.bin + 16));
      _mm512_store_ps(fifo24.x, _mm512_maskz_loadu_ps(k, fifo24.x + 16));
      _mm512_store_ps(fifo24.y, _mm512_maskz_loadu_ps(k, fifo24.y + 16));
      _mm512_store_ps(fifo24.z, _mm512_maskz_loadu_ps(k, fifo24.z + 16));
    }
  };
  auto push_raw = [&](int b, float x, float y, float z, bool frac) __attribute__((always_inline)) {
    const unsigned l = fifo24.n++;
    fifo24.raw |= uint16_t(1u << l);
    if (frac) {
      fifo24.frac |= uint16_t(1u << l);
      fifo24.preceding[l] = runs[b];
      runs[b] = 0u;
    } else {
      ++runs[b];
    }
    fifo24.bin[l] = b;
    fifo24.x[l] = x; fifo24.y[l] = y; fifo24.z[l] = z;
    if (fifo24.n == 16) flush_fifo();
  };

  auto flush_buf16 = [&]() __attribute__((always_inline)) {
    const __m512i voff = _mm512_load_si512(buf_off);
    const __m512 vdx = _mm512_load_ps(buf_dx);
    const __m512 vdy = _mm512_load_ps(buf_dy);
    const __m512 vdz = _mm512_load_ps(buf_dz);
    const __m512 vr = flirt23::tri_interp_reg16(tri_base, tri_sy, tri_sz, voff, vdx, vdy, vdz);
    _mm512_store_ps(out16, vr);
    for (int l = 0; l < 16; ++l) {
      const float val = out16[l];
      if (val != 0.0f) push_val_unit(buf_b[l], val);
    }
    act_cnt -= 16;
    if (act_cnt > 0) {
      const __mmask16 km = static_cast<__mmask16>((1u << act_cnt) - 1u);
      _mm512_store_si512(buf_off, _mm512_maskz_loadu_epi32(km, buf_off + 16));
      _mm512_store_si512(buf_b,   _mm512_maskz_loadu_epi32(km, buf_b   + 16));
      _mm512_store_ps(buf_dx, _mm512_maskz_loadu_ps(km, buf_dx + 16));
      _mm512_store_ps(buf_dy, _mm512_maskz_loadu_ps(km, buf_dy + 16));
      _mm512_store_ps(buf_dz, _mm512_maskz_loadu_ps(km, buf_dz + 16));
    }
  };

  auto flush_tail = [&]() __attribute__((always_inline)) {
    if (act_cnt <= 0) return;
    if constexpr (USE_MICRO) {
      // Masked tail AVX-512 trilinear (1..15 lanes, skips hi-half gathers if act_cnt <= 8!)
      const __mmask16 km = static_cast<__mmask16>((1u << act_cnt) - 1u);
      const __m512i voff = _mm512_load_si512(buf_off);
      const __m512 vdx = _mm512_load_ps(buf_dx);
      const __m512 vdy = _mm512_load_ps(buf_dy);
      const __m512 vdz = _mm512_load_ps(buf_dz);
      const __m512 vr = flirt23::tri_interp_reg16_masked(tri_base, tri_sy, tri_sz, voff, vdx, vdy, vdz, km);
      _mm512_store_ps(out16, vr);
      for (int l = 0; l < act_cnt; ++l) {
        const float val = out16[l];
        if (val != 0.0f) push_val_unit(buf_b[l], val);
      }
    } else {
      for (int l = 0; l < act_cnt; ++l) {
        const float val = tri_interp_strided(tri_base + buf_off[l], tri_sy, tri_sz, buf_dx[l], buf_dy[l], buf_dz[l]);
        if (val != 0.0f) push_val_unit(buf_b[l], val);
      }
    }
    act_cnt = 0;
  };

  // Process 16-lane AVX-512 chunk (full k_valid == 0xFFFF or masked tail k_valid = (1<<rem)-1)
  auto process_chunk16 = [&](__m512 vo1, __m512 vo2, __m512 vo3,
                             const uint8_t* bptr_u8, const int* bptr_i32,
                             __mmask16 k_valid, int n_valid) __attribute__((always_inline)) {
    // 1. Update runs[] (with 16B SSE zero-test for uint8_t bindex!)
    __m128i vb16_u8{};
    __m512i vb16_i32{};
    bool all_b0 = false;
    if (k_valid == 0xFFFF) {
      if constexpr (USE_U8) {
        vb16_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bptr_u8));
        if (__builtin_expect(_mm_testz_si128(vb16_u8, vb16_u8), 1)) {
          runs[0] += 16u;
          all_b0 = true;
        } else {
          for (int l = 0; l < 16; ++l) ++runs[bptr_u8[l]];
        }
      } else {
        vb16_i32 = _mm512_loadu_si512(bptr_i32);
        if (__builtin_expect(_mm512_test_epi32_mask(vb16_i32, vb16_i32) == 0, 1)) {
          runs[0] += 16u;
          all_b0 = true;
        } else {
          for (int l = 0; l < 16; ++l) ++runs[bptr_i32[l]];
        }
      }
    } else {
      if constexpr (USE_U8) {
        // bindex_u8 has +16B padding so 16B load is always in-bounds!
        vb16_u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bptr_u8));
        for (int l = 0; l < n_valid; ++l) ++runs[bptr_u8[l]];
      } else {
        vb16_i32 = _mm512_maskz_loadu_epi32(k_valid, bptr_i32);
        for (int l = 0; l < n_valid; ++l) ++runs[bptr_i32[l]];
      }
    }

    const __m512i vix = _mm512_cvttps_epi32(vo1);
    const __m512i viy = _mm512_cvttps_epi32(vo2);
    const __m512i viz = _mm512_cvttps_epi32(vo3);

    // 2. Level-0 L1d-resident brick8_submask gate (when HALO_MODE != 0)
    __m512i vsidx{};
    __mmask16 l0_mask = k_valid;
    if constexpr (HALO_MODE != 0) {
      vsidx = _mm512_add_epi32(
          _mm512_mullo_epi32(_mm512_add_epi32(
              _mm512_mullo_epi32(_mm512_srli_epi32(viz, 3), v_sy),
              _mm512_srli_epi32(viy, 3)), v_sx),
          _mm512_srli_epi32(vix, 3));
      const __m512i vsm_raw = (k_valid == 0xFFFF)
          ? _mm512_i32gather_epi32(vsidx, l_submask, 1)
          : _mm512_mask_i32gather_epi32(v_zero, k_valid, vsidx, l_submask, 1);
      const __m512i v_sbit = _mm512_or_si512(
          _mm512_or_si512(_mm512_and_si512(viz, v_four),
                          _mm512_srli_epi32(_mm512_and_si512(viy, v_four), 1)),
          _mm512_srli_epi32(_mm512_and_si512(vix, v_four), 2));
      l0_mask = static_cast<__mmask16>(
          _mm512_test_epi32_mask(_mm512_srlv_epi32(vsm_raw, v_sbit), v_one32) & k_valid);
      if (l0_mask == 0) return;  // 100% L1d early bailout! Zero bm64 / halo / tv traffic!
    }

    // 3. Level-1 4x4x4 brick_mask64 gather (masked by l0_mask!)
    const __m512i vbidx = _mm512_add_epi32(
        _mm512_mullo_epi32(_mm512_add_epi32(
            _mm512_mullo_epi32(_mm512_srli_epi32(viz, 2), v_by),
            _mm512_srli_epi32(viy, 2)), v_bx),
        _mm512_srli_epi32(vix, 2));
    const __mmask8 k0_lo = static_cast<__mmask8>(l0_mask & 0xFFu);
    const __mmask8 k0_hi = static_cast<__mmask8>((l0_mask >> 8) & 0xFFu);
    const __m512i w_lo = (k0_lo == 0xFF)
        ? _mm512_i32gather_epi64(_mm512_castsi512_si256(vbidx), l_bm64, 8)
        : (k0_lo ? _mm512_mask_i32gather_epi64(v_zero, k0_lo, _mm512_castsi512_si256(vbidx), l_bm64, 8) : v_zero);
    const __m512i w_hi = (k0_hi == 0xFF)
        ? _mm512_i32gather_epi64(_mm512_extracti32x8_epi32(vbidx, 1), l_bm64, 8)
        : (k0_hi ? _mm512_mask_i32gather_epi64(v_zero, k0_hi, _mm512_extracti32x8_epi32(vbidx, 1), l_bm64, 8) : v_zero);

    const __m512i w_or = _mm512_or_si512(w_lo, w_hi);
    if (_mm512_test_epi64_mask(w_or, w_or) == 0) return;

    const __m512i vbit = _mm512_or_si512(
        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(viz, v_mask3), 4),
                        _mm512_slli_epi32(_mm512_and_si512(viy, v_mask3), 2)),
        _mm512_and_si512(vix, v_mask3));
    const __m512i b_lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(vbit));
    const __m512i b_hi = _mm512_cvtepu32_epi64(_mm512_extracti32x8_epi32(vbit, 1));
    const __mmask8 m_lo = _mm512_test_epi64_mask(_mm512_srlv_epi64(w_lo, b_lo), v_one64);
    const __mmask8 m_hi = _mm512_test_epi64_mask(_mm512_srlv_epi64(w_hi, b_hi), v_one64);
    const __mmask16 act_mask = static_cast<__mmask16>((uint32_t(m_lo) | (uint32_t(m_hi) << 8)) & uint32_t(k_valid));
    if (act_mask == 0) return;

    const __m512 vdx = _mm512_sub_ps(vo1, _mm512_cvtepi32_ps(vix));
    const __m512 vdy = _mm512_sub_ps(vo2, _mm512_cvtepi32_ps(viy));
    const __m512 vdz = _mm512_sub_ps(vo3, _mm512_cvtepi32_ps(viz));

    // 4. Compute Halo Brick offset (Mode 5 / Mode 9) or Flat volume offset (Mode 0)
    __m512i voff;
    if constexpr (HALO_MODE == 5) {
      const __m512i vslot = _mm512_mask_i32gather_epi32(v_zero, act_mask, vbidx, l_bslot, 4);
      const __m512i vlx = _mm512_and_si512(vix, v_mask3);
      const __m512i vly = _mm512_and_si512(viy, v_mask3);
      const __m512i vlz = _mm512_and_si512(viz, v_mask3);
      const __m512i vly5 = _mm512_add_epi32(_mm512_slli_epi32(vly, 2), vly);
      const __m512i vlz5 = _mm512_add_epi32(_mm512_slli_epi32(vlz, 2), vlz);
      const __m512i vlz25 = _mm512_add_epi32(_mm512_slli_epi32(vlz5, 2), vlz5);
      voff = _mm512_add_epi32(
          _mm512_slli_epi32(vslot, 7),
          _mm512_add_epi32(_mm512_add_epi32(vlz25, vly5), vlx));
    } else if constexpr (HALO_MODE == 9) {
      const __m512i vslot = _mm512_mask_i32gather_epi32(v_zero, act_mask, vsidx, l_sslot, 4);
      const __m512i vlx = _mm512_and_si512(vix, v_mask7);
      const __m512i vly = _mm512_and_si512(viy, v_mask7);
      const __m512i vlz = _mm512_and_si512(viz, v_mask7);
      const __m512i vly9 = _mm512_add_epi32(_mm512_slli_epi32(vly, 3), vly);
      const __m512i vlz9 = _mm512_add_epi32(_mm512_slli_epi32(vlz, 3), vlz);
      const __m512i vlz81 = _mm512_add_epi32(_mm512_slli_epi32(vlz9, 3), vlz9);
      voff = _mm512_add_epi32(
          _mm512_mullo_epi32(vslot, v_729),
          _mm512_add_epi32(_mm512_add_epi32(vlz81, vly9), vlx));
    } else {
      voff = _mm512_add_epi32(
          _mm512_mullo_epi32(_mm512_add_epi32(_mm512_mullo_epi32(viz, v_ty), viy), v_tx),
          vix);
    }

    if (fifo_on) {
      const auto vb = all_b0 ? v_zero : (USE_U8 ? _mm512_cvtepu8_epi32(vb16_u8) : vb16_i32);
      _mm512_mask_compressstoreu_epi32(fifo24.off + fifo24.n, act_mask, voff);
      _mm512_mask_compressstoreu_epi32(fifo24.bin + fifo24.n, act_mask, vb);
      _mm512_mask_compressstoreu_ps(fifo24.x + fifo24.n, act_mask, vdx);
      _mm512_mask_compressstoreu_ps(fifo24.y + fifo24.n, act_mask, vdy);
      _mm512_mask_compressstoreu_ps(fifo24.z + fifo24.n, act_mask, vdz);
      fifo24.n += __builtin_popcount(act_mask);
      if (fifo24.n >= 16) flush_fifo();
    } else if (use_mask_tail && k_valid != 0xFFFF && __builtin_popcount(act_mask) >= 4) {
      // Previous unit events were drained first. Scatter-free, no cross-row
      // state: only occupied cells of this one certified slab tail are gathered.
      const __m512 vr = flirt23::tri_interp_reg16_masked(tri_base, tri_sy, tri_sz, voff, vdx, vdy, vdz, act_mask);
      _mm512_store_ps(out16, vr);
      for (unsigned m = act_mask; m; m &= m - 1) {
        const unsigned l = __builtin_ctz(m);
        const float val = out16[l];
        if (val != 0.f) push_val_unit(USE_U8 ? static_cast<int>(bptr_u8[l]) : bptr_i32[l], val);
      }
    } else if (act_mask == 0xFFFF && act_cnt == 0) {
      const __m512 vr = flirt23::tri_interp_reg16(tri_base, tri_sy, tri_sz, voff, vdx, vdy, vdz);
      _mm512_store_ps(out16, vr);
      if (__builtin_expect(all_b0, 1)) {
        for (int l = 0; l < 16; ++l) {
          const float val = out16[l];
          if (val != 0.0f) push_val_unit(0, val);
        }
      } else if constexpr (USE_U8) {
        for (int l = 0; l < 16; ++l) {
          const float val = out16[l];
          if (val != 0.0f) push_val_unit(static_cast<int>(bptr_u8[l]), val);
        }
      } else {
        for (int l = 0; l < 16; ++l) {
          const float val = out16[l];
          if (val != 0.0f) push_val_unit(bptr_i32[l], val);
        }
      }
    } else {
      const __m512i vb_pack = all_b0 ? v_zero : (USE_U8 ? _mm512_cvtepu8_epi32(vb16_u8) : vb16_i32);
      _mm512_mask_compressstoreu_epi32(buf_off + act_cnt, act_mask, voff);
      _mm512_mask_compressstoreu_ps(buf_dx + act_cnt, act_mask, vdx);
      _mm512_mask_compressstoreu_ps(buf_dy + act_cnt, act_mask, vdy);
      _mm512_mask_compressstoreu_ps(buf_dz + act_cnt, act_mask, vdz);
      _mm512_mask_compressstoreu_epi32(buf_b + act_cnt, act_mask, vb_pack);
      act_cnt += __builtin_popcount(act_mask);
      if (act_cnt >= 16) flush_buf16();
    }
  };
#endif

  auto border_or_fifo = [&](unsigned x, unsigned xmin, unsigned xmax, int b,
                            float o1, float o2, float o3) __attribute__((always_inline)) {
#if defined(__AVX512F__)
    if (fifo_on) {
      if ((x == xmin || x == xmax) && !fast_in_interp_bounds(l_tx, l_ty, l_tz, o1, o2, o3)) return;
      ++st.vox;
      const bool frac = o1 < smoothx || (xb2 - o1) < smoothx ||
                        o2 < smoothy || (yb2 - o2) < smoothy ||
                        o3 < smoothz || (zb2 - o3) < smoothz;
      if (!frac) ++st.unit;
      push_raw(b, o1, o2, o3, frac);
      return;
    }
#endif
    eval_border(x, xmin, xmax, b, o1, o2, o3);
  };
  auto tail_or_fifo = [&](int b, float o1, float o2, float o3) __attribute__((always_inline)) {
#if defined(__AVX512F__)
    if (fifo_on) {
      push_raw(b, o1, o2, o3, false);
      return;
    }
#endif
    ++runs[b];
    const int ix = static_cast<int>(o1), iy = static_cast<int>(o2), iz = static_cast<int>(o3);
    float val = 0.f;
    if (scalar_eval_cell(ix, iy, iz, o1, o2, o3, val) && val != 0.f) push_val_unit(b, val);
  };
  for (unsigned int z = z_lo; z < z_hi; ++z) {
    const size_t z_row = static_cast<size_t>(z) * ry;
    const int64_t z_off = static_cast<int64_t>(z) * static_cast<int64_t>(ry) * static_cast<int64_t>(rx);
    for (unsigned int y = 0; y <= yb1; ++y) {
      float o1, o2, o3;
      unsigned int xmin, xmax;
#if defined(__AVX512F__)
      if (row16_on) {
        const unsigned lane = y & 15u;
        if (lane == 0) {
          const unsigned nr = std::min(16u, ry - y);
          flirt24::range16(rows24, y, z, xb1, affine24, flat24.b);
          for (unsigned j = 0; j < nr; ++j) {
            auto& mn = rows24.xmin[j]; auto& mx = rows24.xmax[j];
            if (mx < mn) continue;
            finish_findrangex_v24(mn, mx, rows24.o[0][j], rows24.o[1][j], rows24.o[2][j],
                                  a11, a21, a31, xb2, yb2, zb2, st.rows, st.o1);
            rows24.o[0][j] += mn * a11; rows24.o[1][j] += mn * a21; rows24.o[2][j] += mn * a31;
          }
          if (l_bm64) flirt24::slab16(rows24, nr, affine24, flat24.b, flat24.sm, max_c);
        }
        xmin = rows24.xmin[lane]; xmax = rows24.xmax[lane];
        if (xmax < xmin) continue;
        o1 = rows24.o[0][lane]; o2 = rows24.o[1][lane]; o3 = rows24.o[2][lane];
      } else
#endif
      {
        o1 = y * a12 + z * a13 + a14;
        o2 = y * a22 + z * a23 + a24;
        o3 = y * a32 + z * a33 + a34;
        certified_findrangex(xmin, xmax, o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2, st.rows, st.o1);
        if (xmax < xmin) continue;
        o1 += xmin * a11; o2 += xmin * a21; o3 += xmin * a31;

      }

      const int64_t row_off = z_off + static_cast<int64_t>(y) * static_cast<int64_t>(rx);
      const int* const brow_i32 = P.bindex + row_off;
      const uint8_t* const brow_u8 = USE_U8 ? (P.bindex_u8 + row_off) : nullptr;
      auto get_b = [&](unsigned int xi) __attribute__((always_inline)) -> int {
        if constexpr (USE_U8) return static_cast<int>(brow_u8[xi]);
        else return brow_i32[xi];
      };
      auto emit_empty = [&](unsigned int x0, unsigned int x1, unsigned int r_lo, unsigned int r_hi)
          __attribute__((always_inline)) {
        if constexpr (USE_U8) flirt23::emit_empty_seg_runs_u8(runs, brow_u8, x0, x1, r_lo, r_hi);
        else flirt23::emit_empty_seg_runs(runs, brow_i32, x0, x1, r_lo, r_hi);
      };

      unsigned int xu0 = 1, xu1 = 0;
      bool has_prop;
#if defined(__AVX512F__)
      if (row16_on && l_bm64) {
        xu0 = rows24.xu0[y & 15u]; xu1 = rows24.xu1[y & 15u];
        has_prop = xu0 <= xu1;
      } else
#endif
      has_prop = (l_bm64 != nullptr) && propose_unit_slab(
          xmin, xmax, o1, o2, o3, a11, a21, a31, xb2, yb2, zb2, smoothx, smoothy, smoothz, xu0, xu1);

      unsigned int x = xmin;
      if (has_prop) {
        for (; x < xu0; ++x) {
          border_or_fifo(x, xmin, xmax, get_b(x), o1, o2, o3);
          o1 += a11; o2 += a21; o3 += a31;
        }
        if (verify_unit_slab_start(o1, o2, o3, a11, a21, a31, xu1 - xu0,
                                   xb2, yb2, zb2, smoothx, smoothy, smoothz, l_tx, l_ty, l_tz)) {
          const unsigned int slab_len = xu1 - xu0 + 1u;
          st.vox += slab_len; st.slab += slab_len; st.unit += slab_len;
          unsigned int x_end = xu1;
          bool slab_done = false;
          if (use_aabb) {
            const size_t rid = z_row + y;
            const unsigned int r_lo = l_b0_lo[rid], r_hi = l_b0_hi[rid];
            if (aabb_empty) {
              emit_empty(xu0, xu1 + 1u, r_lo, r_hi);
              if (xu1 < xmax) flirt23::advance_exact_o3(o1, o2, o3, a11, a21, a31, slab_len, rn_even);
              x = xu1 + 1u;
              slab_done = true;
            } else {
              const bool start_out = (o1 < P.aabb_fL1 || o1 >= P.aabb_fU1 ||
                                      o2 < P.aabb_fL2 || o2 >= P.aabb_fU2 ||
                                      o3 < P.aabb_fL3 || o3 >= P.aabb_fU3);
              if (start_out && flirt23::certify_ray_outside_aabb(
                      o1, o2, o3, a11, a21, a31, xu1 - xu0, max_c,
                      P.aabb_L1, P.aabb_U1, P.aabb_L2, P.aabb_U2, P.aabb_L3, P.aabb_U3)) {
                emit_empty(xu0, xu1 + 1u, r_lo, r_hi);
                if (xu1 < xmax) flirt23::advance_exact_o3(o1, o2, o3, a11, a21, a31, slab_len, rn_even);
                x = xu1 + 1u;
                slab_done = true;
              } else if (aabb_worth_split && slab_len >= 32u) {
                unsigned int xa0 = xu0, xa1 = xu1;
                if (flirt23::propose_aabb_active_span(
                        o1, o2, o3, a11, a21, a31, xu0, xu1, max_c,
                        P.aabb_L1, P.aabb_U1, P.aabb_L2, P.aabb_U2, P.aabb_L3, P.aabb_U3, xa0, xa1)) {
                  if (xa0 >= xu0 + 16u && start_out && flirt23::certify_ray_outside_aabb(
                          o1, o2, o3, a11, a21, a31, xa0 - 1u - xu0, max_c,
                          P.aabb_L1, P.aabb_U1, P.aabb_L2, P.aabb_U2, P.aabb_L3, P.aabb_U3)) {
                    emit_empty(xu0, xa0, r_lo, r_hi);
                    flirt23::advance_exact_o3(o1, o2, o3, a11, a21, a31, xa0 - xu0, rn_even);
                    x = xa0;
                  }
                  if (xu1 >= xa1 + 16u) x_end = xa1;
                }
              }
            }
          }

          if (!slab_done) {
#if defined(__AVX512F__)
            if (vox32_safe) {
              if constexpr (USE_MICRO) {
                if (rn_even && (x + 15u <= x_end)) {
                  // Wave 6 Breakthrough 2B (opt-in): Hoisted Intra-Binade `vpaddd` 16-voxel highway
                  flirt23::BinadeStepper16 st1, st2, st3;
                  while (x + 15u <= x_end) {
                    st1.init(o1, a11, rn_even);
                    st2.init(o2, a21, rn_even);
                    st3.init(o3, a31, rn_even);
                    const uint32_t min_rem = std::min({st1.rem_steps, st2.rem_steps, st3.rem_steps});
                    const unsigned int rem_x = x_end - x + 1u;
                    const unsigned int fast_chunks = std::min(min_rem, rem_x) >> 4;
                    if (fast_chunks >= 1u) {
                      for (unsigned int c = 0; c < fast_chunks; ++c) {
                        const __m512 vo1 = st1.next16();
                        const __m512 vo2 = st2.next16();
                        const __m512 vo3 = st3.next16();
                        process_chunk16(vo1, vo2, vo3,
                                        USE_U8 ? (brow_u8 + x) : nullptr,
                                        USE_U8 ? nullptr : (brow_i32 + x),
                                        static_cast<__mmask16>(0xFFFF), 16);
                        x += 16u;
                      }
                      o1 = st1.current_float();
                      o2 = st2.current_float();
                      o3 = st3.current_float();
                    } else {
                      alignas(64) float o1a[16], o2a[16], o3a[16];
                      for (int l = 0; l < 16; ++l) {
                        o1a[l] = o1; o2a[l] = o2; o3a[l] = o3;
                        o1 += a11; o2 += a21; o3 += a31;
                      }
                      process_chunk16(_mm512_load_ps(o1a), _mm512_load_ps(o2a), _mm512_load_ps(o3a),
                                      USE_U8 ? (brow_u8 + x) : nullptr,
                                      USE_U8 ? nullptr : (brow_i32 + x),
                                      static_cast<__mmask16>(0xFFFF), 16);
                      x += 16u;
                    }
                  }
                } else {
                  for (; x + 15u <= x_end; x += 16u) {
                    alignas(64) float o1a[16], o2a[16], o3a[16];
                    for (int l = 0; l < 16; ++l) {
                      o1a[l] = o1; o2a[l] = o2; o3a[l] = o3;
                      o1 += a11; o2 += a21; o3 += a31;
                    }
                    process_chunk16(_mm512_load_ps(o1a), _mm512_load_ps(o2a), _mm512_load_ps(o3a),
                                    USE_U8 ? (brow_u8 + x) : nullptr,
                                    USE_U8 ? nullptr : (brow_i32 + x),
                                    static_cast<__mmask16>(0xFFFF), 16);
                  }
                }
                if (x <= x_end) {
                  const int rem = static_cast<int>(x_end - x + 1u);
                  if (rem >= 1 && rem <= 15) {
                    alignas(64) float o1a[16] = {0}, o2a[16] = {0}, o3a[16] = {0};
                    for (int l = 0; l < rem; ++l) {
                      o1a[l] = o1; o2a[l] = o2; o3a[l] = o3;
                      o1 += a11; o2 += a21; o3 += a31;
                    }
                    const __mmask16 km = static_cast<__mmask16>((1u << rem) - 1u);
                    process_chunk16(_mm512_load_ps(o1a), _mm512_load_ps(o2a), _mm512_load_ps(o3a),
                                    USE_U8 ? (brow_u8 + x) : nullptr,
                                    USE_U8 ? nullptr : (brow_i32 + x),
                                    km, rem);
                    x = x_end + 1u;
                  }
                }
              } else {
                // One call site for full and masked unit tails. Only the exact
                // coordinate recurrence remains lane-serial, not interpolation.
                while (x <= x_end && (fifo_on || x_end - x >= (use_mask_tail ? 7u : 15u))) {
                  const unsigned n = (fifo_on || use_mask_tail) ? std::min(16u, x_end - x + 1u) : 16u;
                  if (use_mask_tail && n < 16u && act_cnt > 0) flush_tail();
                  alignas(64) float o1a[16], o2a[16], o3a[16];
                  for (unsigned l = 0; l < n; ++l) {
                    o1a[l] = o1; o2a[l] = o2; o3a[l] = o3;
                    o1 += a11; o2 += a21; o3 += a31;
                  }
                  const auto mask = flirt24::lanes16(n);
                  process_chunk16(_mm512_maskz_load_ps(mask, o1a), _mm512_maskz_load_ps(mask, o2a),
                                  _mm512_maskz_load_ps(mask, o3a), USE_U8 ? (brow_u8 + x) : nullptr,
                                  USE_U8 ? nullptr : (brow_i32 + x), mask, int(n));
                  x += n;
                }
              }
              if (!fifo_on && act_cnt > 0) flush_tail();
            }
#endif
            for (; x <= x_end; ++x) {
              tail_or_fifo(get_b(x), o1, o2, o3);
              o1 += a11; o2 += a21; o3 += a31;
            }
            // RightAir O(1) certified skip after ActiveBox [x_end + 1, xu1]
            if (x <= xu1) {
              const size_t rid = z_row + y;
              if (use_aabb && flirt23::certify_ray_outside_aabb(
                      o1, o2, o3, a11, a21, a31, xu1 - x, max_c,
                      P.aabb_L1, P.aabb_U1, P.aabb_L2, P.aabb_U2, P.aabb_L3, P.aabb_U3)) {
                emit_empty(x, xu1 + 1u, l_b0_lo[rid], l_b0_hi[rid]);
                if (xu1 < xmax) flirt23::advance_exact_o3(o1, o2, o3, a11, a21, a31, xu1 - x + 1u, rn_even);
                x = xu1 + 1u;
              } else {
                for (; x <= xu1; ++x) {
                  tail_or_fifo(get_b(x), o1, o2, o3);
                  o1 += a11; o2 += a21; o3 += a31;
                }
              }
            }
          }
        }
      }
      for (; x <= xmax; ++x) {
        border_or_fifo(x, xmin, xmax, get_b(x), o1, o2, o3);
        o1 += a11; o2 += a21; o3 += a31;
      }
    }
  }
#if defined(__AVX512F__)
  if (fifo_on && fifo24.n) flush_fifo();
#endif
}

template <bool IS_DIRECT>
static inline void dispatch_z_range_v23(
    const EvalParams23& P,
    unsigned int z_lo, unsigned int z_hi,
    bool rn_even,
    float* __restrict__ numy,
    float* __restrict__ sumy,
    float* __restrict__ sumy2,
    uint32_t* __restrict__ runs,
    flirt23::WorkerArena23* arena,
    LocalStats23& st) {
  const bool u8 = (P.bindex_u8 != nullptr);
#if defined(__AVX512F__)
  // The default instantiation contains no FIFO packet dispatch or state.
  if (P.halo_mode == 0 && !P.use_micro && P.vox32_safe && P.gptr && P.gptr->v24_bounded_samples &&
      flirt24::rowfifo_on() && std::fabs(P.padval) <= 1.e12f) {
    const float a[3][4] = {{P.a11,P.a12,P.a13,P.a14},{P.a21,P.a22,P.a23,P.a24},{P.a31,P.a32,P.a33,P.a34}};
    if (row_geometry_safe_v24(P, rn_even, a)) {
      if (u8) eval_z_range_v23<0,true,IS_DIRECT,false,true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      else    eval_z_range_v23<0,false,IS_DIRECT,false,true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      return;
    }
  }
  if (P.halo_mode == 0 && !P.use_micro && P.vox32_safe && P.gptr && P.gptr->v24_bounded_samples &&
      rn_even && flirt24::slabtail_on()) {
    if (u8) eval_z_range_v23<0,true,IS_DIRECT,false,false,true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    else    eval_z_range_v23<0,false,IS_DIRECT,false,false,true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    return;
  }
#endif
  if (__builtin_expect(P.halo_mode == 0 && !P.use_micro, 1)) {
    if (u8) eval_z_range_v23<0, true,  IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    else    eval_z_range_v23<0, false, IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    return;
  }
  if (P.halo_mode == 5) {
    if (P.use_micro) {
      if (u8) eval_z_range_v23<5, true,  IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      else    eval_z_range_v23<5, false, IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    } else {
      if (u8) eval_z_range_v23<5, true,  IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      else    eval_z_range_v23<5, false, IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    }
  } else if (P.halo_mode == 9) {
    if (P.use_micro) {
      if (u8) eval_z_range_v23<9, true,  IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      else    eval_z_range_v23<9, false, IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    } else {
      if (u8) eval_z_range_v23<9, true,  IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
      else    eval_z_range_v23<9, false, IS_DIRECT, false>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    }
  } else {
    if (u8) eval_z_range_v23<0, true,  IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
    else    eval_z_range_v23<0, false, IS_DIRECT, true>(P, z_lo, z_hi, rn_even, numy, sumy, sumy2, runs, arena, st);
  }
}

// Compute K <= 24 contiguous Z-chunk boundaries [bd[c], bd[c+1]) weighted by AABB-active z_nz.
static inline int build_z_chunks_v23(
    const EvalParams23& P,
    unsigned int bd[flirt23::ChunkParWorkspace::MAX_CHUNKS + 1]) {
  const unsigned int rz = P.rz;
  if (rz == 0u) { bd[0] = 0u; return 0; }
  const int K = std::min<int>(flirt23::ChunkParWorkspace::MAX_CHUNKS, static_cast<int>(rz));
  uint64_t stack_eff_ps[1025];
  std::vector<uint64_t> heap_eff_ps;
  uint64_t* eff_ps = stack_eff_ps;
  if (rz > 1024u) {
    heap_eff_ps.resize(static_cast<size_t>(rz) + 1u);
    eff_ps = heap_eff_ps.data();
  }
  unsigned int z_act_lo = 0u, z_act_hi = rz - 1u;
  if (P.use_aabb) {
    flirt23::compute_aabb_active_z_span(
        P.rx, P.ry, rz,
        P.a11, P.a12, P.a13, P.a14, P.a21, P.a22, P.a23, P.a24, P.a31, P.a32, P.a33, P.a34,
        P.aabb_L1, P.aabb_U1, P.aabb_L2, P.aabb_U2, P.aabb_L3, P.aabb_U3, z_act_lo, z_act_hi);
  }
  eff_ps[0] = 0ULL;
  const uint32_t* const z_nz_ptr = P.rb_ptr ? P.rb_ptr->z_nz.data() : nullptr;
  for (unsigned int z = 0; z < rz; ++z) {
    const bool in_act = (z_act_lo <= z_act_hi) && (z >= z_act_lo && z <= z_act_hi);
    const uint64_t w = in_act
        ? (16ULL + 4ULL * (z_nz_ptr ? static_cast<uint64_t>(z_nz_ptr[z]) : static_cast<uint64_t>(P.rx) * P.ry))
        : 1ULL;
    eff_ps[z + 1u] = eff_ps[z] + w;
  }
  const uint64_t eff_tot = eff_ps[rz];
  bd[0] = 0u;
  for (int c = 1; c < K; ++c) {
    const uint64_t w_t = (eff_tot * static_cast<uint64_t>(c)) / static_cast<uint64_t>(K);
    bd[c] = static_cast<unsigned int>(std::lower_bound(eff_ps, eff_ps + rz + 1u, w_t) - eff_ps);
  }
  bd[K] = rz;
  return K;
}

// Shared Job Context for BOTH standalone 8c 2mm AND UF:1-2 2x4 Dynamic-Handoff!
struct alignas(64) ChunkJob23 {
  EvalParams23 P;
  float* numy = nullptr;
  float* sumy = nullptr;
  float* sumy2 = nullptr;
  flirt23::ChunkParWorkspace* ws = nullptr;
  int K = 0;
  int stride = 0;
  unsigned int bd[flirt23::ChunkParWorkspace::MAX_CHUNKS + 1]{};
  alignas(64) std::atomic<int> next_chunk{1};
  alignas(64) std::atomic<int> next_bin{1};
  LocalStats23 tl_stats[64]{};
};

// Replay one bin `b` across ascending chunks c = 1 .. K-1 onto Chunk 0's numy[b]/sumy[b]/sumy2[b]!
static inline void replay_bin_chunks_v23(
    const ChunkJob23& job, int b, bool rn_even) {
  float nb_acc = job.numy[b];
  float sy_acc = job.sumy[b];
  float sy2_acc = job.sumy2[b];
  const int K = job.K;
  const bool fold0 = b == 0 && rn_even && flirt24::intfold_on();
  const int stride = job.stride;
  const flirt23::ChunkBinMeta23* const meta = job.ws->chunk_meta.data();

  for (int c = 1; c < K; ++c) {
    const auto& m = meta[static_cast<size_t>(c) * static_cast<size_t>(stride) + static_cast<size_t>(b)];
    // 1. Replay numy RLE stream
    for (const flirt23::NumBlock23* nb = m.num_head; nb != nullptr; nb = nb->next) {
      const uint32_t cnt = nb->cnt;
      for (uint32_t j = 0; j < cnt; ++j) {
        replay_rle_add(nb_acc, nb->ev[j].unit_run, nb->ev[j].w_frac, rn_even);
      }
    }
    if (m.tail_run > 0u) {
      flirt23::binade_jump_add1(nb_acc, m.tail_run, rn_even);
    }
    // 2. Replay compact 4B unit val_stream (+ rare border stream if present!)
    if (__builtin_expect(m.bdr_head == nullptr, 1)) {
      for (const flirt23::ValBlock23* vb = m.val_head; vb != nullptr; vb = vb->next) {
        const float* const __restrict__ vp = vb->v;
        const uint32_t cnt = vb->cnt;
        flirt24::replay_unit_block(vp, cnt, sy_acc, sy2_acc, fold0);
      }
    } else {
      const flirt23::ValBlock23* vb = m.val_head;
      uint32_t vb_i = 0u;
      uint32_t cur_pos = 0u;
      auto drain_to = [&](uint32_t target) {
        while (cur_pos < target && vb != nullptr) {
          const uint32_t avail = vb->cnt - vb_i;
          const uint32_t need = target - cur_pos;
          const uint32_t take = (avail < need) ? avail : need;
          const float* const __restrict__ vp = vb->v + vb_i;
          flirt24::replay_unit_block(vp, take, sy_acc, sy2_acc, fold0);
          vb_i += take;
          cur_pos += take;
          if (vb_i == vb->cnt) {
            vb = vb->next;
            vb_i = 0u;
          }
        }
      };
      for (const flirt23::BdrBlock23* bb = m.bdr_head; bb != nullptr; bb = bb->next) {
        const uint32_t bcnt = bb->cnt;
        for (uint32_t j = 0; j < bcnt; ++j) {
          const auto& be = bb->ev[j];
          if (cur_pos < be.int_pos) drain_to(be.int_pos);
          const float wv = be.w * be.v;
          sy_acc += wv;
          sy2_acc += wv * be.v;
        }
      }
      while (vb != nullptr) {
        const float* const __restrict__ vp = vb->v + vb_i;
        const uint32_t rem = vb->cnt - vb_i;
        flirt24::replay_unit_block(vp, rem, sy_acc, sy2_acc, fold0);
        vb = vb->next;
        vb_i = 0u;
      }
    }
  }
  job.numy[b] = nb_acc;
  job.sumy[b] = sy_acc;
  job.sumy2[b] = sy2_acc;
}

// Unified worker executed by BOTH standalone 8c `#pragma omp parallel` AND UF:1-2 2x4 sub-teams!
// 1 single barrier between Stage 1 (dynamic K=24 Z-chunks) and Stage 2 (tid==0 -> b=0 + dynamic 1..no_bins)!
template <typename BarrierFn>
static inline void eval_2mm_worker_v23(int sub_tid, int nt, ChunkJob23& job, BarrierFn&& mid_barrier) {
  (void)nt;
  const bool w_rn_even = flirt23::check_rn_even_no_ftz_daz();
  auto& wa = *(job.ws->workers[static_cast<size_t>(sub_tid)]);
  wa.begin_call();
  const int no_bins = job.P.no_bins;
  const size_t nb1 = static_cast<size_t>(no_bins + 1);
  const int K = job.K;
  const int stride = job.stride;
  LocalStats23 lst{};

  // Stage 1: Chunk 0 direct on sub_tid==0; dynamic K-1 chunks [1..K-1] across all workers!
  if (sub_tid == 0 && K >= 1) {
    std::memset(wa.runs.data(), 0, nb1 * sizeof(uint32_t));
    if (job.bd[0] < job.bd[1]) {
      dispatch_z_range_v23<true>(
          job.P, job.bd[0], job.bd[1], w_rn_even,
          job.numy, job.sumy, job.sumy2, wa.runs.data(), nullptr, lst);
      for (int b = 0; b <= no_bins; ++b) {
        if (wa.runs[static_cast<size_t>(b)] > 0u) {
          flirt23::binade_jump_add1(job.numy[b], wa.runs[static_cast<size_t>(b)], w_rn_even);
        }
      }
    }
  }
  while (true) {
    const int c = job.next_chunk.fetch_add(1, std::memory_order_relaxed);
    if (c >= K) break;
    wa.begin_chunk(nb1);
    if (job.bd[c] < job.bd[c + 1]) {
      dispatch_z_range_v23<false>(
          job.P, job.bd[c], job.bd[c + 1], w_rn_even,
          nullptr, nullptr, nullptr, wa.runs.data(), &wa, lst);
    }
    wa.finish_chunk(job.ws->chunk_meta.data() + static_cast<size_t>(c) * static_cast<size_t>(stride), nb1);
  }
  if (job.P.want_prof && sub_tid < 64) {
    job.tl_stats[sub_tid] = lst;
  }

  // Single barrier separating Stage 1 and Stage 2!
  if constexpr (std::is_same<decltype(mid_barrier()), bool>::value) {
    if (!mid_barrier()) return;  // canceled: chunk metadata may be incomplete
  } else {
    mid_barrier();  // unmodified v23 team barriers
  }

  // Stage 2: Direct sub_tid==0 -> b=0 (crushes b=0 straggler!), dynamic 1..no_bins across all workers!
  if (K > 1) {
    if (sub_tid == 0) {
      replay_bin_chunks_v23(job, 0, w_rn_even);
    }
    while (true) {
      const int b = job.next_bin.fetch_add(1, std::memory_order_relaxed);
      if (b > no_bins) break;
      replay_bin_chunks_v23(job, b, w_rn_even);
    }
  }
}

// ---------------------------------------------------------------------------
// Lock-Free Sense-Reversing 2x4 Sub-Team Dynamic-Handoff Pool for `UF:1-2`
// Zero nested `omp parallel`, zero `pthread_create`, deadlock-free RAII finish!
// ---------------------------------------------------------------------------
struct alignas(64) SubTeamCtx23 {
  alignas(64) std::atomic<uint64_t> job_gen{0};
  alignas(64) std::atomic<uint64_t> donor_gen{0};
  alignas(64) std::atomic<int> donor_ready{0};
  alignas(64) std::atomic<bool> finished{false};
  alignas(64) std::atomic<int> mid_arrived{0};
  alignas(64) std::atomic<uint64_t> mid_sense{0};
  alignas(64) std::atomic<int> done_cnt{0};
  int active_nt = 4;
  uint64_t leader_seq = 0;
  flirt23::ChunkParWorkspace ws;
  ChunkJob23 job;

  void reset_for_run() {
    job_gen.store(0, std::memory_order_relaxed);
    donor_gen.store(0, std::memory_order_relaxed);
    donor_ready.store(0, std::memory_order_relaxed);
    finished.store(false, std::memory_order_relaxed);
    mid_arrived.store(0, std::memory_order_relaxed);
    mid_sense.store(0, std::memory_order_relaxed);
    done_cnt.store(0, std::memory_order_relaxed);
    active_nt = 4;
    leader_seq = 0;
    ws.ensure(8, 256);
  }

  inline void atomic_mid_barrier(int nt, uint64_t seq) noexcept {
    if (nt <= 1) return;
    if (mid_arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nt) {
      mid_sense.store(seq, std::memory_order_release);
    } else {
      while (mid_sense.load(std::memory_order_acquire) < seq) {
#if defined(__SSE2__)
        _mm_pause();
#endif
      }
    }
  }

  void run_helper_loop(int sub_tid) {
    uint64_t my_gen = 0;
    while (true) {
      uint64_t g = job_gen.load(std::memory_order_acquire);
      while (g == my_gen) {
        if (finished.load(std::memory_order_acquire)) return;
#if defined(__SSE2__)
        _mm_pause();
#endif
        g = job_gen.load(std::memory_order_acquire);
      }
      my_gen = g;
      const int nt = active_nt;
      eval_2mm_worker_v23(sub_tid, nt, job, [&]() { atomic_mid_barrier(nt, my_gen); });
      done_cnt.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  void run_donor_loop(int donor_rank) {
    if (finished.load(std::memory_order_acquire)) return;
    donor_ready.fetch_add(1, std::memory_order_acq_rel);
    const int sub_tid = 4 + donor_rank;
    uint64_t my_dgen = 0;
    while (true) {
      uint64_t g = donor_gen.load(std::memory_order_acquire);
      while (g == my_dgen) {
        if (finished.load(std::memory_order_acquire)) return;
#if defined(__SSE2__)
        _mm_pause();
#endif
        g = donor_gen.load(std::memory_order_acquire);
      }
      my_dgen = g;
      const int nt = active_nt;  // always 8 once leader publishes donor_gen!
      eval_2mm_worker_v23(sub_tid, nt, job, [&]() { atomic_mid_barrier(nt, my_dgen); });
      done_cnt.fetch_add(1, std::memory_order_acq_rel);
    }
  }
};


#if defined(_OPENMP)
// Idle workers never claim another optimizer. A candidate leader borrows an
// immutable snapshot of their ranks at a cost boundary. Only selected tickets
// publish the current job; retirement waits for each selected worker's release.
struct Handoff4 {
  struct alignas(64) Ticket { std::atomic<unsigned> generation{0}; int rank = 0; };
  Ticket ticket[8];
  alignas(64) std::atomic<unsigned> idle{0}, arrived{0}, mid{0}, done{0};
  std::atomic<bool> busy{false}, failed{false};
  std::atomic_flag err_lock = ATOMIC_FLAG_INIT;
  std::exception_ptr err;
  unsigned seq = 0, team_size = 1;
  const bool persist_2mm;
  ChunkJob23 job;
  flirt23::ChunkParWorkspace ws;

  explicit Handoff4(bool persist = false) : persist_2mm(persist) {}
  bool accepts(int64_t nv) const {
    return persist_2mm ? nv >= 250000 : nv >= 40000 && nv < 250000;
  }

  void record_err() noexcept {
    unsigned spins = 0;
    while (err_lock.test_and_set(std::memory_order_acquire)) flirt24::idle_wait(spins);
    if (!err) err = std::current_exception();
    // The cancellation/publication handshake uses one sequentially consistent
    // order across failed and busy, including failures from unrelated leaders.
    failed.store(true, std::memory_order_seq_cst);
    err_lock.clear(std::memory_order_release);
  }

  void eval(int rank, unsigned generation) noexcept {
    if (failed.load(std::memory_order_acquire)) return;
    try {
      eval_2mm_worker_v23(rank, team_size, job, [&]() {
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == team_size) {
          mid.store(generation, std::memory_order_release);
        } else {
          unsigned spins = 0;
          while (mid.load(std::memory_order_acquire) != generation && !failed.load(std::memory_order_acquire))
            flirt24::idle_wait(spins);
        }
        return !failed.load(std::memory_order_acquire);
      });
    } catch (...) {
      record_err();
    }
  }

  bool try_eval(const EvalParams23& p, float* num, float* sum, float* sq, LocalStats23& st) {
    if (failed.load(std::memory_order_acquire)) std::rethrow_exception(err);
    if (!idle.load(std::memory_order_acquire) || busy.exchange(true, std::memory_order_seq_cst)) return false;
    struct Unlock { std::atomic<bool>& flag; ~Unlock() { flag.store(false, std::memory_order_seq_cst); } } unlock{busy};
    // Acquire the publication lease BEFORE rechecking failure. A canceled
    // donor can exit after the lease drops: no new tickets can follow it.
    if (failed.load(std::memory_order_seq_cst)) std::rethrow_exception(err);
    const unsigned mask = idle.load(std::memory_order_acquire);
    team_size = 1u + __builtin_popcount(mask);
    job.P = p; job.numy = num; job.sumy = sum; job.sumy2 = sq; job.ws = &ws;
    job.stride = ws.bins_cap; job.K = build_z_chunks_v23(p, job.bd);
    job.next_chunk.store(1, std::memory_order_relaxed);
    job.next_bin.store(1, std::memory_order_relaxed);
    arrived.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);
    ++seq;
    int rank = 1;
    for (unsigned m = mask; m; m &= m - 1) {
      auto& t = ticket[__builtin_ctz(m)];
      t.rank = rank++;
      t.generation.store(seq, std::memory_order_release);
    }
    eval(0, seq);
    unsigned spins = 0;
    while (done.load(std::memory_order_acquire) + 1 < team_size && !failed.load(std::memory_order_acquire))
      flirt24::idle_wait(spins);
    if (failed.load(std::memory_order_acquire)) {
      // Rendezvous is canceled, but all published tickets must acknowledge
      // before this frame's accumulators die. Even skipped jobs acknowledge.
      while (done.load(std::memory_order_acquire) + 1 < team_size) flirt24::idle_wait(spins);
      std::rethrow_exception(err);  // caught by the outer team, not by OpenMP
    }
    if (auto* t = flirt24::phase_trace()) {
      auto& counter = persist_2mm ? t->persist2_evals : t->handoff4_donated_evals;
      counter.fetch_add(1, std::memory_order_relaxed);
    }
    if (p.want_prof) {
      for (unsigned i = 0; i < team_size; ++i) {
        const auto& s = job.tl_stats[i];
        st.vox += s.vox; st.slab += s.slab; st.bskip += s.bskip; st.zskip += s.zskip;
        st.unit += s.unit; st.rows += s.rows; st.o1 += s.o1;
      }
    }
    return true;
  }

  void donate(unsigned tid) {
    idle.fetch_or(1u << tid, std::memory_order_acq_rel);
    unsigned seen = 0, spins = 0;
    for (;;) {
      const unsigned gen = ticket[tid].generation.load(std::memory_order_acquire);
      if (gen != seen) {
        seen = gen;
        eval(ticket[tid].rank, gen);
        done.fetch_add(1, std::memory_order_acq_rel);
      } else if (idle.load(std::memory_order_acquire) == 255u ||
                 (failed.load(std::memory_order_seq_cst) && !busy.load(std::memory_order_seq_cst))) {
        return;
      } else {
        flirt24::idle_wait(spins);
      }
    }
  }
};
static thread_local Handoff4* tl_handoff4 = nullptr;
#endif
static thread_local SubTeamCtx23* tl_subteam_leader = nullptr;

inline SubTeamCtx23& uf12_team(int idx) {
  static SubTeamCtx23 teams[2];
  return teams[idx & 1];
}

}  // namespace

}  // namespace NEWIMAGE

namespace flirt24 {
void run_handoff4(size_t n, int bins, void (*work)(size_t, void*), void* ctx) {
#if defined(_OPENMP)
  NEWIMAGE::Handoff4 pool;
  pool.ws.ensure(8, bins);
  if (auto* t = phase_trace()) {
    t->handoff4_calls.fetch_add(1, std::memory_order_relaxed);
    if (n <= 64) t->handoff4_batch_sizes[n].fetch_add(1, std::memory_order_relaxed);
  }
  std::atomic<size_t> next{0};
  #pragma omp parallel num_threads(8)
  {
    const bool donate = omp_get_num_threads() == 8;
    NEWIMAGE::tl_handoff4 = donate ? &pool : nullptr;
    try {
      while (!pool.failed.load(std::memory_order_acquire)) {
        const size_t k = next.fetch_add(1, std::memory_order_relaxed);
        if (k >= n) break;
        work(k, ctx);
      }
    } catch (...) {
      pool.record_err();
    }
    NEWIMAGE::tl_handoff4 = nullptr;
    if (donate) pool.donate(static_cast<unsigned>(omp_get_thread_num()));
  }
  if (pool.err) std::rethrow_exception(pool.err);
#else
  (void)bins;
  for (size_t k = 0; k < n; ++k) work(k, ctx);
#endif
}
// Keep one team per serial Powell strategy1 invocation. The original caller
// remains tid 0; only cost evaluations are distributed, never optimizer state.
void run_persist2(int bins, void (*work)(void*), void* ctx) {
#if defined(_OPENMP)
  NEWIMAGE::Handoff4 pool(true);
  pool.ws.ensure(8, bins);
  if (auto* t = phase_trace()) t->persist2_calls.fetch_add(1, std::memory_order_relaxed);
  #pragma omp parallel num_threads(8)
  {
    unsigned tid = static_cast<unsigned>(omp_get_thread_num());
    if (omp_get_num_threads() != 8) {
      if (tid == 0) {
        try { work(ctx); } catch (...) { pool.record_err(); }
      }
    } else {
      if (tid != 0) pool.idle.fetch_or(1u << tid, std::memory_order_acq_rel);
      #pragma omp barrier
      if (tid == 0) {
        NEWIMAGE::tl_handoff4 = &pool;
        try { work(ctx); } catch (...) { pool.record_err(); }
        NEWIMAGE::tl_handoff4 = nullptr;
        pool.idle.fetch_or(1u, std::memory_order_release);
      } else {
        pool.donate(tid);
      }
    }
  }
  if (pool.err) std::rethrow_exception(pool.err);
#else
  (void)bins;
  work(ctx);
#endif
}
} // namespace flirt24

namespace flirt23 {

void run_uf12_handoff_8c(void (*cand_fn)(int cand_idx, void* ctx), void* ctx) {
  auto& t0 = NEWIMAGE::uf12_team(0);
  auto& t1 = NEWIMAGE::uf12_team(1);
  t0.reset_for_run();
  t1.reset_for_run();

  #pragma omp parallel num_threads(8)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    if (__builtin_expect(nt != 8, 0)) {
      if (tid == 0) {
        cand_fn(0, ctx);
        cand_fn(1, ctx);
      }
    } else {
      const int my_team = (tid < 4) ? 0 : 1;
      const int my_rank = tid & 3;
      auto& mine = NEWIMAGE::uf12_team(my_team);
      auto& other = NEWIMAGE::uf12_team(1 - my_team);
      if (my_rank == 0) {
        struct LeaderFinishGuard {
          NEWIMAGE::SubTeamCtx23& team;
          ~LeaderFinishGuard() {
            NEWIMAGE::tl_subteam_leader = nullptr;
            team.finished.store(true, std::memory_order_release);
          }
        } guard{mine};
        NEWIMAGE::tl_subteam_leader = &mine;
        cand_fn(my_team, ctx);
      } else {
        mine.run_helper_loop(my_rank);
      }
      // All 4 threads (leader + 3 helpers) donate to the other candidate at its next eval boundary!
      other.run_donor_loop(my_rank);
    }
  }
}

}  // namespace flirt23

namespace NEWIMAGE {

float p_corr_ratio_smoothed(const volume<float>& vref,
                            const volume<float>& vtest,
                            int* bindex,
                            const NEWMAT::Matrix& aff,
                            const int no_bins,
                            const float smoothsize) {
  if (no_bins <= 0) return 0.0f;
  static const bool want_prof = (std::getenv("FLIRT_PROFILE_JSON") != nullptr);
  const auto t0 = want_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  float a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34;
  flirt23::fast_iaffbig(vref, vtest, aff, a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34);

  const unsigned int rx = static_cast<unsigned int>(vref.xsize());
  const unsigned int ry = static_cast<unsigned int>(vref.ysize());
  const unsigned int rz = static_cast<unsigned int>(vref.zsize());
  const unsigned int xb1 = rx - 1, yb1 = ry - 1, zb1 = rz - 1;
  const int64_t tx = vtest.xsize(), ty = vtest.ysize(), tz = vtest.zsize();
  const int64_t tplane = tx * ty;
  const float xb2 = static_cast<float>(static_cast<double>(tx) - 1.0001);
  const float yb2 = static_cast<float>(static_cast<double>(ty) - 1.0001);
  const float zb2 = static_cast<float>(static_cast<double>(tz) - 1.0001);
  const float padval = vtest.getpadvalue();

  const float smoothx = smoothsize / vtest.xdim();
  const float smoothy = smoothsize / vtest.ydim();
  const float smoothz = smoothsize / vtest.zdim();
  const double max_c = static_cast<double>(std::max({xb2, yb2, zb2})) + 1.0;

  const float* const tv = vtest.fbegin();
  // Astra 6.3 guard: check MXCSR RN-even & no-FTZ/DAZ ONCE per call (never inside inner loops!)
  const bool rn_even = flirt23::check_rn_even_no_ftz_daz();

  static const bool use_aff_memo = []() {
    const char* e = std::getenv("FLIRT_AFF_MEMO");
    return (e && e[0] == '1');
  }();
  flirt23::AffCostKey aff_key{};
  if (use_aff_memo && rn_even) {
    aff_key = flirt23::make_aff_key(
        flirt23::ref_bin_epoch(), bindex, tv, rx, ry, rz, tx, ty, tz, no_bins,
        a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34,
        smoothx, smoothy, smoothz, padval);
    float cached_val = 0.0f;
    if (flirt23::aff_cost_cache().lookup(aff_key, cached_val)) return cached_val;
  }

  std::shared_ptr<const CellOctreeGrid> grid_owner;
  const CellOctreeGrid* gptr = cell_nz_cache().get_fast_trusted(tv, tx, ty, tz);
  if (!gptr) {
    grid_owner = cell_nz_cache().get(tv, tx, ty, tz);
    gptr = grid_owner.get();
  }
  const uint64_t* const bm64 = gptr ? gptr->brick_mask64.data() : nullptr;
  const int64_t bx = gptr ? gptr->bx : 0;
  const int64_t by = gptr ? gptr->by : 0;
  const bool vox32_safe = gptr &&
                          (tx * ty * tz <= 2147483647LL) &&
                          (bx * by * gptr->bz <= 2147483647LL);

  const flirt23::RefRowBounds* const rb_ptr = flirt23::ref_row_bounds_cache().get(bindex, rx, ry, rz, no_bins);

  static const bool use_aabb_cfg = []() {
    const char* e = std::getenv("FLIRT_V22_AABB");
    return !(e && e[0] == '0');
  }();
  const bool use_aabb = use_aabb_cfg && (gptr != nullptr) && (rb_ptr != nullptr);
  const bool aabb_empty = gptr && (gptr->nz_xmin > gptr->nz_xmax);
  const int64_t aabb_cells = (gptr && !aabb_empty)
      ? (gptr->nz_xmax - gptr->nz_xmin + 1) * (gptr->nz_ymax - gptr->nz_ymin + 1) * (gptr->nz_zmax - gptr->nz_zmin + 1)
      : 0;
  const int64_t tot_cells = gptr ? (gptr->cx * gptr->cy * gptr->cz) : 1;
  const bool aabb_worth_split = use_aabb && !aabb_empty && (aabb_cells * 10 < tot_cells * 7);
  const double aabb_L1 = gptr ? static_cast<double>(gptr->nz_xmin) : 0.0;
  const double aabb_U1 = gptr ? static_cast<double>(gptr->nz_xmax + 1) : 0.0;
  const double aabb_L2 = gptr ? static_cast<double>(gptr->nz_ymin) : 0.0;
  const double aabb_U2 = gptr ? static_cast<double>(gptr->nz_ymax + 1) : 0.0;
  const double aabb_L3 = gptr ? static_cast<double>(gptr->nz_zmin) : 0.0;
  const double aabb_U3 = gptr ? static_cast<double>(gptr->nz_zmax + 1) : 0.0;

  float stack_numy[2049], stack_sumy[2049], stack_sumy2[2049];
  std::vector<float> heap_numy, heap_sumy, heap_sumy2;
  float *numy, *sumy, *sumy2;
  if (no_bins <= 2048) {
    std::memset(stack_numy, 0, static_cast<size_t>(no_bins + 1) * sizeof(float));
    std::memset(stack_sumy, 0, static_cast<size_t>(no_bins + 1) * sizeof(float));
    std::memset(stack_sumy2, 0, static_cast<size_t>(no_bins + 1) * sizeof(float));
    numy = stack_numy; sumy = stack_sumy; sumy2 = stack_sumy2;
  } else {
    heap_numy.assign(static_cast<size_t>(no_bins + 1), 0.0f);
    heap_sumy.assign(static_cast<size_t>(no_bins + 1), 0.0f);
    heap_sumy2.assign(static_cast<size_t>(no_bins + 1), 0.0f);
    numy = heap_numy.data(); sumy = heap_sumy.data(); sumy2 = heap_sumy2.data();
  }

  const int64_t nvref = int64_t(rx) * ry * rz;
  const bool in_outer_par =
#ifdef _OPENMP
      (omp_in_parallel() != 0);
#else
      false;
#endif
  SubTeamCtx23* const st_leader = tl_subteam_leader;
  int max_thr = 1;
#ifdef _OPENMP
  max_thr = in_outer_par ? (g_v21_inner_thr > 1 ? g_v21_inner_thr : 1) : omp_get_max_threads();
#endif
  int use_thr = 1;
  if (max_thr > 1 && no_bins <= 2048) {
    if (nvref >= 250000) use_thr = max_thr;
    else if (nvref >= 40000) use_thr = std::min(max_thr, 8);
  }

  EvalParams23 P{};
  P.tv = tv;
  P.gptr = gptr;
  P.rb_ptr = rb_ptr;
  P.bindex = bindex;
  P.bindex_u8 = (rb_ptr && rb_ptr->has_u8) ? rb_ptr->bindex_u8.data() : nullptr;
  P.rx = rx; P.ry = ry; P.rz = rz;
  P.xb1 = xb1; P.yb1 = yb1; P.zb1 = zb1;
  P.tx = tx; P.ty = ty; P.tz = tz; P.tplane = tplane;
  P.xb2 = xb2; P.yb2 = yb2; P.zb2 = zb2; P.padval = padval;
  P.a11 = a11; P.a12 = a12; P.a13 = a13; P.a14 = a14;
  P.a21 = a21; P.a22 = a22; P.a23 = a23; P.a24 = a24;
  P.a31 = a31; P.a32 = a32; P.a33 = a33; P.a34 = a34;
  P.smoothx = smoothx; P.smoothy = smoothy; P.smoothz = smoothz;
  P.max_c = max_c;
  P.no_bins = no_bins;
  P.halo_mode = (gptr && flirt23::toggle_halo_brick()) ? gptr->halo_mode : 0;
  P.vox32_safe = vox32_safe;
  P.use_aabb = use_aabb;
  P.aabb_empty = aabb_empty;
  P.aabb_worth_split = aabb_worth_split;
  P.use_micro = flirt23::toggle_micro();
  P.want_prof = want_prof;
  P.aabb_L1 = aabb_L1; P.aabb_U1 = aabb_U1;
  P.aabb_L2 = aabb_L2; P.aabb_U2 = aabb_U2;
  P.aabb_L3 = aabb_L3; P.aabb_U3 = aabb_U3;
  P.aabb_fL1 = static_cast<float>(aabb_L1); P.aabb_fU1 = static_cast<float>(aabb_U1);
  P.aabb_fL2 = static_cast<float>(aabb_L2); P.aabb_fU2 = static_cast<float>(aabb_U2);
  P.aabb_fL3 = static_cast<float>(aabb_L3); P.aabb_fU3 = static_cast<float>(aabb_U3);

  uint64_t local_vox = 0, local_slab = 0, local_bskip = 0, local_zskip = 0, local_unit = 0, local_rows = 0, local_o1 = 0;

#if defined(_OPENMP)
  LocalStats23 h4_stats{};
  if (tl_handoff4 && rn_even && tl_handoff4->accepts(nvref) &&
      tl_handoff4->try_eval(P, numy, sumy, sumy2, h4_stats)) {
    local_vox = h4_stats.vox; local_slab = h4_stats.slab; local_bskip = h4_stats.bskip;
    local_zskip = h4_stats.zskip; local_unit = h4_stats.unit; local_rows = h4_stats.rows; local_o1 = h4_stats.o1;
  } else
#endif
  // Path A: UF:1-2 2x4 Dynamic-Handoff Sub-Team Dispatch (zero nested omp parallel!)
  if (st_leader != nullptr && nvref >= 250000 && no_bins <= 2048 && flirt23::toggle_2mm_v23()) {
    st_leader->ws.ensure(8, no_bins);
    auto& job = st_leader->job;
    job.P = P;
    job.numy = numy; job.sumy = sumy; job.sumy2 = sumy2;
    job.ws = &st_leader->ws;
    job.stride = st_leader->ws.bins_cap;
    job.K = build_z_chunks_v23(P, job.bd);
    job.next_chunk.store(1, std::memory_order_relaxed);
    job.next_bin.store(1, std::memory_order_relaxed);

    const bool have_donors = (st_leader->donor_ready.load(std::memory_order_acquire) == 4);
    const int nt = have_donors ? 8 : 4;
    st_leader->active_nt = nt;
    st_leader->mid_arrived.store(0, std::memory_order_relaxed);
    st_leader->done_cnt.store(0, std::memory_order_relaxed);
    const uint64_t seq = ++st_leader->leader_seq;
    st_leader->job_gen.store(seq, std::memory_order_release);
    if (have_donors) {
      st_leader->donor_gen.store(seq, std::memory_order_release);
    }

    eval_2mm_worker_v23(0, nt, job, [&]() { st_leader->atomic_mid_barrier(nt, seq); });

    while (st_leader->done_cnt.load(std::memory_order_acquire) < nt - 1) {
#if defined(__SSE2__)
      _mm_pause();
#endif
    }
    if (want_prof) {
      for (int t = 0; t < nt; ++t) {
        const auto& s = job.tl_stats[t];
        local_vox += s.vox; local_slab += s.slab; local_bskip += s.bskip;
        local_zskip += s.zskip; local_unit += s.unit; local_rows += s.rows; local_o1 += s.o1;
      }
    }
  } else if (use_thr <= 1) {
    // Path B: Serial (8mm / 4mm outer-par workers / 1c): RLE uint32_t runs[] -> ZERO floorf@plt ZMM spills!
    uint32_t stack_runs[2049];
    std::vector<uint32_t> heap_runs;
    uint32_t* runs = stack_runs;
    if (no_bins <= 2048) {
      std::memset(stack_runs, 0, static_cast<size_t>(no_bins + 1) * sizeof(uint32_t));
    } else {
      heap_runs.assign(static_cast<size_t>(no_bins + 1), 0u);
      runs = heap_runs.data();
    }
    LocalStats23 lst{};
    dispatch_z_range_v23<true>(P, 0u, rz, rn_even, numy, sumy, sumy2, runs, nullptr, lst);
    for (int b = 0; b <= no_bins; ++b) {
      if (runs[b] > 0u) flirt23::binade_jump_add1(numy[b], runs[b], rn_even);
    }
    local_vox = lst.vox; local_slab = lst.slab; local_bskip = lst.bskip;
    local_zskip = lst.zskip; local_unit = lst.unit; local_rows = lst.rows; local_o1 = lst.o1;
  } else if (flirt23::toggle_2mm_v23()) {
    // Path C: Wave 6 2mm Inner-Par Overhaul (K=24 dynamic Z-chunks, 4B slab-arena val_stream,
    // ZERO GOMP_atomic, 1 barrier per call, direct tid==0 -> b=0!)
    static thread_local flirt23::ChunkParWorkspace tl_cws;
    tl_cws.ensure(use_thr, no_bins);
    ChunkJob23 job{};
    job.P = P;
    job.numy = numy; job.sumy = sumy; job.sumy2 = sumy2;
    job.ws = &tl_cws;
    job.stride = tl_cws.bins_cap;
    job.K = build_z_chunks_v23(P, job.bd);
    job.next_chunk.store(1, std::memory_order_relaxed);
    job.next_bin.store(1, std::memory_order_relaxed);

    int actual_thr = 1;
    #pragma omp parallel num_threads(use_thr)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      if (tid == 0) actual_thr = nt;
      eval_2mm_worker_v23(tid, nt, job, [&]() {
        #pragma omp barrier
      });
    }
    if (want_prof) {
      const int nlim = std::min(actual_thr, 64);
      for (int t = 0; t < nlim; ++t) {
        const auto& s = job.tl_stats[t];
        local_vox += s.vox; local_slab += s.slab; local_bskip += s.bskip;
        local_zskip += s.zskip; local_unit += s.unit; local_rows += s.rows; local_o1 += s.o1;
      }
    }
  } else {
    // Path D: Ablation fallback (`FLIRT_2MM_V23=0`) — v22 static z-slab ParWorkspace!
    static thread_local ParWorkspace tl_ws;
    ParWorkspace* const ws_p = &tl_ws;
    ws_p->ensure(use_thr, no_bins);
    const int stride = ws_p->bins_cap;

    uint64_t stack_eff_ps[1025];
    std::vector<uint64_t> heap_eff_ps;
    uint64_t* eff_ps_ptr = stack_eff_ps;
    if (rz > 1024u) {
      heap_eff_ps.resize(static_cast<size_t>(rz) + 1u);
      eff_ps_ptr = heap_eff_ps.data();
    }
    unsigned int z_act_lo = 0u, z_act_hi = (rz > 0u ? rz - 1u : 0u);
    if (use_aabb) {
      flirt23::compute_aabb_active_z_span(
          rx, ry, rz, a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34,
          aabb_L1, aabb_U1, aabb_L2, aabb_U2, aabb_L3, aabb_U3, z_act_lo, z_act_hi);
    }
    eff_ps_ptr[0] = 0ULL;
    const uint32_t* const z_nz_ptr = rb_ptr ? rb_ptr->z_nz.data() : nullptr;
    for (unsigned int z = 0; z < rz; ++z) {
      const bool in_act = (z_act_lo <= z_act_hi) && (z >= z_act_lo && z <= z_act_hi);
      const uint64_t w = in_act
          ? (16ULL + 4ULL * (z_nz_ptr ? static_cast<uint64_t>(z_nz_ptr[z]) : static_cast<uint64_t>(rx) * ry))
          : 1ULL;
      eff_ps_ptr[z + 1u] = eff_ps_ptr[z] + w;
    }
    const uint64_t eff_tot = eff_ps_ptr[rz];

    #pragma omp parallel num_threads(use_thr)
    {
      auto& ws = *ws_p;
      const bool w_rn_even = flirt23::check_rn_even_no_ftz_daz();
      const int tid = omp_get_thread_num();
      const int actual_thr = omp_get_num_threads();
      const uint64_t w_lo = (eff_tot * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(actual_thr);
      const uint64_t w_hi = (eff_tot * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(actual_thr);
      const unsigned int z_lo = (tid == 0) ? 0u : static_cast<unsigned int>(
          std::lower_bound(eff_ps_ptr, eff_ps_ptr + rz + 1, w_lo) - eff_ps_ptr);
      const unsigned int z_hi = (tid + 1 == actual_thr) ? rz : static_cast<unsigned int>(
          std::lower_bound(eff_ps_ptr, eff_ps_ptr + rz + 1, w_hi) - eff_ps_ptr);
      const size_t base = static_cast<size_t>(tid) * static_cast<size_t>(stride);
      uint32_t* const __restrict__ runs = ws.cur_run.data() + base;
      std::memset(runs, 0, static_cast<size_t>(no_bins + 1) * sizeof(uint32_t));
      if (tid > 0) {
        for (int b = 0; b <= no_bins; ++b) {
          ws.num_buf[base + static_cast<size_t>(b)].clear();
          ws.val_buf[base + static_cast<size_t>(b)].clear();
        }
      }
      auto eval_b_fb = [&](unsigned int x, unsigned int xmin, unsigned int xmax,
                           int b, float o1, float o2, float o3) __attribute__((always_inline)) {
        if (!((x == xmin) || (x == xmax)) || fast_in_interp_bounds(tx, ty, tz, o1, o2, o3)) {
          float weight = 1.0f; bool is_unit = true;
          if (o1 < smoothx) { weight *= o1 / smoothx; is_unit = false; }
          else if ((xb2 - o1) < smoothx) { weight *= (xb2 - o1) / smoothx; is_unit = false; }
          if (o2 < smoothy) { weight *= o2 / smoothy; is_unit = false; }
          else if ((yb2 - o2) < smoothy) { weight *= (yb2 - o2) / smoothy; is_unit = false; }
          if (o3 < smoothz) { weight *= o3 / smoothz; is_unit = false; }
          else if ((zb2 - o3) < smoothz) { weight *= (zb2 - o3) / smoothz; is_unit = false; }
          if (weight < 0.0f) { weight = 0.0f; is_unit = false; }
          if (is_unit) ++runs[b];
          else if (tid == 0) {
            if (runs[b] > 0u) { flirt23::binade_jump_add1(numy[b], runs[b], w_rn_even); runs[b] = 0u; }
            numy[b] += weight;
          } else {
            ws.num_buf[base + static_cast<size_t>(b)].push_back({runs[b], weight});
            runs[b] = 0u;
          }
          const int ix = static_cast<int>(o1), iy = static_cast<int>(o2), iz = static_cast<int>(o3);
          uint64_t dummy_b = 0, dummy_z = 0;
          if (ix >= 0 && iy >= 0 && iz >= 0 && ix < tx - 1 && iy < ty - 1 && iz < tz - 1) {
            if (!bm64 || cell_is_nz64(bm64, bx, by, ix, iy, iz, dummy_b, dummy_z)) {
              const float val = tri_interp_ptr(tv, tx, tplane, ix, iy, iz, o1, o2, o3);
              if (val != 0.0f) {
                if (tid == 0) {
                  if (is_unit) { sumy[b] += val; sumy2[b] += val * val; }
                  else { const float wv = weight * val; sumy[b] += wv; sumy2[b] += wv * val; }
                } else {
                  ws.val_buf[base + static_cast<size_t>(b)].push_back({weight, val});
                }
              }
            }
          } else if (padval != 0.0f) {
            if (tid == 0) {
              if (is_unit) { sumy[b] += padval; sumy2[b] += padval * padval; }
              else { const float wv = weight * padval; sumy[b] += wv; sumy2[b] += wv * padval; }
            } else {
              ws.val_buf[base + static_cast<size_t>(b)].push_back({weight, padval});
            }
          }
        }
      };
      uint64_t dr = 0, do1 = 0, db = 0, dz = 0;
      for (unsigned int z = z_lo; z < z_hi; ++z) {
        for (unsigned int y = 0; y <= yb1; ++y) {
          float o1 = y * a12 + z * a13 + a14;
          float o2 = y * a22 + z * a23 + a24;
          float o3 = y * a32 + z * a33 + a34;
          unsigned int xmin, xmax;
          certified_findrangex(xmin, xmax, o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2, dr, do1);
          if (xmax < xmin) continue;
          o1 += xmin * a11; o2 += xmin * a21; o3 += xmin * a31;
          const int* bptr = bindex + (static_cast<int64_t>(z) * ry + y) * rx + xmin;
          for (unsigned int x = xmin; x <= xmax; ++x) {
            eval_b_fb(x, xmin, xmax, *bptr++, o1, o2, o3);
            o1 += a11; o2 += a21; o3 += a31;
          }
        }
      }
      (void)db; (void)dz;
      if (tid == 0) {
        for (int b = 0; b <= no_bins; ++b) {
          if (runs[b] > 0u) { flirt23::binade_jump_add1(numy[b], runs[b], w_rn_even); runs[b] = 0u; }
        }
      } else {
        for (int b = 0; b <= no_bins; ++b) {
          if (runs[b] > 0u) ws.num_buf[base + static_cast<size_t>(b)].push_back({runs[b], -1.0f});
        }
      }
      #pragma omp barrier
      #pragma omp for schedule(dynamic, 1) nowait
      for (int b = 0; b <= no_bins; ++b) {
        float nb_acc = numy[b], sy_acc = sumy[b], sy2_acc = sumy2[b];
        for (int t = 1; t < actual_thr; ++t) {
          const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(stride) + static_cast<size_t>(b);
          for (const auto& e : ws.num_buf[idx]) replay_rle_add(nb_acc, e.unit_run, e.w_frac, w_rn_even);
          for (const auto& e : ws.val_buf[idx]) {
            if (e.w == 1.0f) { sy_acc += e.v; sy2_acc += e.v * e.v; }
            else { const float wv = e.w * e.v; sy_acc += wv; sy2_acc += wv * e.v; }
          }
        }
        numy[b] = nb_acc; sumy[b] = sy_acc; sumy2[b] = sy2_acc;
      }
    }
  }

  const float final_cost = reduce_bins_v24(numy, sumy, sumy2, no_bins);

  if (want_prof) {
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto& st = fstats();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.calls += 1;
    if (in_outer_par) st.outer_par_calls += 1;
    if (nvref < 40000) { st.calls_8mm += 1; st.s_8mm += dt; }
    else if (nvref < 250000) { st.calls_4mm += 1; st.s_4mm += dt; }
    else { st.calls_2mm += 1; st.s_2mm += dt; }
    st.total_vox += local_vox; st.slab_vox += local_slab;
    st.brick_empty_skips += local_bskip; st.zero_cell_skips += local_zskip;
    st.unit_weight_hits += local_unit; st.findrangex_rows += local_rows;
    st.findrangex_o1_hits += local_o1; st.wall_s += dt;
  }

  if (use_aff_memo && rn_even) {
    flirt23::aff_cost_cache().store(aff_key, final_cost);
  }
  return final_cost;
}

}  // namespace NEWIMAGE


namespace flirt24 {
bool corr_lockstep(const NEWIMAGE::volume<float>& ref, const NEWIMAGE::volume<float>& test,
                   const int* bins, int nb, float smooth, const NEWMAT::Matrix* affine, int n, float* out) {
#if defined(__AVX512F__)
  if (n < 2 || n > 16 || nb <= 0 || nb > 256 || !flirt23::check_rn_even_no_ftz_daz()) return false;
  const unsigned rx = ref.xsize(), ry = ref.ysize(), rz = ref.zsize();
  const int64_t tx = test.xsize(), ty = test.ysize(), tz = test.zsize();
  if (!rx || !ry || !rz || rx > 65535u || ry > 65535u || rz > 65535u ||
      tx < 2 || ty < 2 || tz < 2 || tx > (1<<20) || ty > (1<<20) || tz > (1<<20) ||
      tx * ty * tz > INT32_MAX) return false;
  const FlatInterp p{test.fbegin(), int(tx), int(ty), int(tz),
                     {float(double(tx)-1.0001), float(double(ty)-1.0001), float(double(tz)-1.0001)},
                     {smooth / test.xdim(), smooth / test.ydim(), smooth / test.zdim()}, test.getpadvalue()};
  for (const float s : p.sm) if (!(s > 0.f) || !std::isfinite(s)) return false;
  alignas(64) float a[16][3][4]{}, sx[3][16]{};
  for (int k = 0; k < n; ++k) {
    auto& v = a[k];
    flirt23::fast_iaffbig(ref, test, affine[k], v[0][0],v[0][1],v[0][2],v[0][3],
                        v[1][0],v[1][1],v[1][2],v[1][3],v[2][0],v[2][1],v[2][2],v[2][3]);
    if (!finite_bounded_ray(v, rx, ry, rz)) return false;
    for (int j = 0; j < 3; ++j) sx[j][k] = v[j][0];
  }
  struct alignas(64) Bin16 { __m512 num{}, sum{}, sq{}; };
  Bin16 acc[257]{};
  const __m512 stepx = _mm512_load_ps(sx[0]), stepy = _mm512_load_ps(sx[1]), stepz = _mm512_load_ps(sx[2]);
  uint64_t rows = 0, hits = 0;
  for (unsigned z = 0; z < rz; ++z) {
    for (unsigned y = 0; y < ry; ++y) {
      alignas(64) float o[3][16]{};
      alignas(64) int start[16], stop[16];
      std::fill_n(start, 16, int(rx)); std::fill_n(stop, 16, -1);
      unsigned x0 = rx, x1 = 0;
      for (int k = 0; k < n; ++k) {
        const auto& v = a[k];
        for (int j = 0; j < 3; ++j) o[j][k] = y*v[j][1] + z*v[j][2] + v[j][3];
        unsigned mn, mx;
        certified_findrangex(mn,mx,o[0][k],o[1][k],o[2][k],sx[0][k],sx[1][k],sx[2][k],
                                      rx-1,p.b[0],p.b[1],p.b[2],rows,hits);
        if (mx < mn) continue;
        start[k] = int(mn); stop[k] = int(mx);
        x0 = std::min(x0, mn); x1 = std::max(x1, mx);
        for (int j = 0; j < 3; ++j) o[j][k] += mn * sx[j][k];
      }
      const __m512i mn = _mm512_load_si512(start), mx = _mm512_load_si512(stop);
      __m512 ox = _mm512_load_ps(o[0]), oy = _mm512_load_ps(o[1]), oz = _mm512_load_ps(o[2]);
      const int* brow = bins + (size_t(z) * ry + y)*rx;
      for (unsigned x = x0; x <= x1; ++x) {
        const __m512i vx = _mm512_set1_epi32(int(x));
        __mmask16 active = _mm512_cmple_epi32_mask(mn, vx) & _mm512_cmple_epi32_mask(vx, mx);
        const __mmask16 edge = active & (_mm512_cmpeq_epi32_mask(vx, mn) | _mm512_cmpeq_epi32_mask(vx, mx));
        if (edge) {
          const __m512i ix = _mm512_maskz_cvttps_epi32(edge, ox), iy = _mm512_maskz_cvttps_epi32(edge, oy),
                        iz = _mm512_maskz_cvttps_epi32(edge, oz);
          const __mmask16 ib = _mm512_cmplt_epu32_mask(ix, _mm512_set1_epi32(p.tx-1)) &
                               _mm512_cmplt_epu32_mask(iy, _mm512_set1_epi32(p.ty-1)) &
                               _mm512_cmplt_epu32_mask(iz, _mm512_set1_epi32(p.tz-1));
          active &= ~(edge & ~ib);
        }
        if (active) {
          const __m512 v = interpolate(p, active, active, _mm512_setzero_si512(), ox, oy, oz);
          const __m512 w = _mm512_maskz_mov_ps(active, weights(p, active, ox, oy, oz));
          auto& b = acc[brow[x]];
          lockstep_add(b.num, b.sum, b.sq, w, v);
        }
        // Advance even rejected xmin endpoints, but not lanes before their xmin.
        const __mmask16 step = _mm512_cmple_epi32_mask(mn, vx) & _mm512_cmplt_epi32_mask(vx, mx);
        ox = _mm512_mask_add_ps(ox, step, ox, stepx);
        oy = _mm512_mask_add_ps(oy, step, oy, stepy);
        oz = _mm512_mask_add_ps(oz, step, oz, stepz);
      }
    }
  }
  alignas(64) float num[257][16], sum[257][16], sq[257][16];
  for (int b = 0; b <= nb; ++b) {
    _mm512_store_ps(num[b], acc[b].num); _mm512_store_ps(sum[b], acc[b].sum); _mm512_store_ps(sq[b], acc[b].sq);
  }
  for (int j = 0; j < n; ++j) {
    float nn[257], ss[257], qq[257];
    for (int b = 0; b <= nb; ++b) { nn[b] = num[b][j]; ss[b] = sum[b][j]; qq[b] = sq[b][j]; }
    out[j] = static_cast<float>(1.0 - double(NEWIMAGE::reduce_bins_v24(nn, ss, qq, nb)));
  }
  return true;
#else
  (void)ref; (void)test; (void)bins; (void)nb; (void)smooth; (void)affine; (void)n; (void)out;
  return false;
#endif
}
} // namespace flirt24
