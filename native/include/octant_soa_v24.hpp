#pragma once
// Wave 7 FNIRT OctantSoA: reuse the v23 arena, packing, epilogues, and stock
// fallback; dispatch the padded active pencils to the v24 AVX-512 kernel.
// Compile in strict IEEE mode (-fno-fast-math -ffp-contract=off).
#include "octant_soa_v23.hpp"
#include <type_traits>

namespace direct_hessian {

inline bool octant_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_OCTANT_V24"); return !v || std::strcmp(v, "0") != 0; }();
  return on;
}
inline bool cg_kernel_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_V24"); return !v || std::strcmp(v, "0") != 0; }();
  return on;
}
inline bool cg_prefetch_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_PREFETCH_V24"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}
inline bool cg_pref2_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_PREF2_V24"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}
inline bool cg_unmask_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_UNMASK_V24"); return !v || std::strcmp(v, "0") != 0; }();
  return on;
}
inline bool cg_share_offdiag_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_SHARE_OFFDIAG_V24"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}
inline bool cg_stagger_v24_enabled() {
  static const bool on = [] { const char* v = std::getenv("FNIRT_CG_STAGGER_V24"); return v && std::strcmp(v, "1") == 0; }();
  return on;
}

class SymBlockOctantSoAV24BFMatrix : public MISCMATHS::BFMatrix {
  unsigned cx_ = 0, cy_ = 0, cz_ = 0, cxy_ = 0, ncoef_ = 0;
  unsigned nimap_ = 0;
  int n_ = 0;
  SignVariantLut23 svlut_{};
  std::vector<unsigned> fo_x_, lo_x_, fo_y_, lo_y_, fo_z_, lo_z_;
  std::vector<uint8_t> is_zero_spline_;
  std::vector<int32_t> diag_off_; // entry index in h00/h11/h22, or -1 for pure-zero pencil
  std::vector<double> diag_val_;

  std::shared_ptr<OctantArena23> arena_;
  bool flat_cross1_ = false;
  bool uniform_x_overlap_ = false;
  std::array<std::vector<std::vector<std::pair<unsigned, double>>>, 3> cross_rows_;
  std::array<std::vector<std::vector<std::pair<unsigned, double>>>, 3> cross_cols_;
  std::vector<std::vector<std::pair<unsigned, double>>> imap_rows_;

  inline size_t fiber_id(unsigned zm, unsigned az, unsigned ym, unsigned ay, unsigned ax) const {
    return ((((size_t(zm) * 4u + az) * cy_ + ym) * 4u + ay) * 4u + ax);
  }

  void init_cross_and_imap(const std::array<const MISCMATHS::BFMatrix*, 3>& cross,
                           const MISCMATHS::BFMatrix& imap_h,
                           const double* fused_jte = nullptr, double cross_scale = 1.0) {
    OctantArena23& A = *arena_;
    if (nimap_ == 1) {
      flat_cross1_ = true;
      for (int a = 0; a < 3; ++a) {
        auto& cv = A.cross1[a];
        if (cv.size() < ncoef_ + 8u) cv.resize(ncoef_ + 8u, 0.0);
        std::fill_n(cv.begin(), ncoef_ + 8u, 0.0);
        cross_cols_[a].resize(1);
        cross_cols_[a][0].reserve(ncoef_);
        if (fused_jte) {
          const double* src = fused_jte + a * ncoef_;
          for (unsigned r = 0; r < ncoef_; ++r) {
            const double v = (-src[r]) * cross_scale;
            if (v != 0.0) { cv[r] = v; cross_cols_[a][0].push_back({r, v}); }
          }
        } else {
          for (auto it = cross[a]->begin(1); it != cross[a]->end(1); ++it) {
            const unsigned r = it.Row() - 1;
            const double v = static_cast<double>(*it);
            if (v != 0.0) { cv[r] = v; cross_cols_[a][0].push_back({r, v}); }
          }
        }
      }
    } else {
      flat_cross1_ = false;
      for (int a = 0; a < 3; ++a) {
        cross_cols_[a].resize(nimap_);
        cross_rows_[a].resize(ncoef_);
        for (unsigned m = 0; m < nimap_; ++m) {
          for (auto it = cross[a]->begin(m + 1); it != cross[a]->end(m + 1); ++it) {
            const unsigned r = it.Row() - 1;
            const double v = static_cast<double>(*it);
            if (v != 0.0) {
              cross_cols_[a][m].push_back({r, v});
              cross_rows_[a][r].push_back({m, v});
            }
          }
        }
      }
    }
    imap_rows_.resize(nimap_);
    for (unsigned c = 0; c < nimap_; ++c) {
      for (auto it = imap_h.begin(c + 1); it != imap_h.end(c + 1); ++it) {
        imap_rows_[it.Row() - 1].push_back({c, static_cast<double>(*it)});
      }
    }
    for (unsigned m = 0; m < nimap_; ++m) {
      for (const auto& kv : imap_rows_[m]) {
        if (kv.first == m) diag_val_[3u * ncoef_ + m] = kv.second;
      }
    }
  }

  // Parallelized pencil_ops and zero_ops construction across all 8 cores!
  void build_pencil_tables_parallel(size_t total_entries, size_t nfibers) {
    OctantArena23& A = *arena_;
    uniform_x_overlap_ = (cx_ >= 1u);
    for (unsigned x = 0; uniform_x_overlap_ && x < cx_; ++x) {
      const unsigned exp_fo = (x >= 3u) ? (x - 3u) : 0u;
      const unsigned exp_lo = std::min(cx_, x + 4u);
      if (fo_x_[x] != exp_fo || lo_x_[x] != exp_lo) uniform_x_overlap_ = false;
    }

    const double rs_diag = 0.0 + svlut_.lut_s[3][3][3];
    A.active_rows_yz.clear();
    A.active_work_ps.clear();
    A.active_work_ps.push_back(0);
    A.zero_rows_yz.clear();
    A.zero_work_ps.clear();
    A.zero_work_ps.push_back(0);
    const int32_t* foff_p = A.fiber_base_off.data();

    for (unsigned z1 = 0; z1 < cz_; ++z1) {
      for (unsigned y1 = 0; y1 < cy_; ++y1) {
        unsigned n_act_x = 0;
        const unsigned base = z1 * cxy_ + y1 * cx_;
        for (unsigned x1 = 0; x1 < cx_; ++x1) {
          const unsigned r = base + x1;
          if (is_zero_spline_[r]) {
            diag_val_[r] = rs_diag;
            diag_val_[ncoef_ + r] = rs_diag;
            diag_val_[2u * ncoef_ + r] = rs_diag;
          } else {
            ++n_act_x;
          }
        }
        if (n_act_x > 0) {
          uint64_t w_yz = 0;
          for (unsigned cz = fo_z_[z1]; cz < lo_z_[z1]; ++cz) {
            const unsigned zm = (cz < z1) ? cz : z1;
            const unsigned az = (cz < z1) ? (z1 - cz) : (cz - z1);
            for (unsigned cy = fo_y_[y1]; cy < lo_y_[y1]; ++cy) {
              const unsigned ym = (cy < y1) ? cy : y1;
              const unsigned ay = (cy < y1) ? (y1 - cy) : (cy - y1);
              const size_t fb = fiber_id(zm, az, ym, ay, 0);
              for (unsigned ax = 0; ax < 4u && ax < cx_; ++ax) {
                w_yz += (foff_p[fb + ax] >= 0) ? 12ULL : 2ULL;
              }
            }
          }
          A.active_rows_yz.push_back(z1 * cy_ + y1);
          A.active_work_ps.push_back(A.active_work_ps.back() + w_yz);
        } else {
          const uint64_t zw = uint64_t(lo_z_[z1] - fo_z_[z1]) * uint64_t(lo_y_[y1] - fo_y_[y1]);
          A.zero_rows_yz.push_back(z1 * cy_ + y1);
          A.zero_work_ps.push_back(A.zero_work_ps.back() + zw);
        }
      }
    }

    A.pencil_op_off.clear();
    A.pencil_ops.clear();
    A.zero_op_off.clear();
    A.zero_ops.clear();
    const bool build_ops = uniform_x_overlap_ || (cx_ >= 7u);
    if (build_ops) {
      const int max_d = std::min(3, static_cast<int>(cx_) - 1);
      const int int_dlo = uniform_x_overlap_ ? -max_d : (int(fo_x_[3]) - 3);
      const int int_dhi = uniform_x_overlap_ ? (max_d + 1) : (int(lo_x_[3]) - 3);
      const unsigned dx_cnt = static_cast<unsigned>(std::max(0, int_dhi - int_dlo));

      const size_t n_act = A.active_rows_yz.size();
      A.pencil_op_off.resize(n_act + 1);
      A.pencil_op_off[0] = 0;
      for (size_t idx = 0; idx < n_act; ++idx) {
        const unsigned yz = A.active_rows_yz[idx];
        const unsigned z1 = yz / cy_, y1 = yz % cy_;
        A.pencil_op_off[idx + 1] = A.pencil_op_off[idx] + (lo_z_[z1] - fo_z_[z1]) * (lo_y_[y1] - fo_y_[y1]) * dx_cnt;
      }
      A.pencil_ops.resize(A.pencil_op_off[n_act]);

      #pragma omp parallel for schedule(static)
      for (size_t idx = 0; idx < n_act; ++idx) {
        const unsigned yz = A.active_rows_yz[idx];
        const unsigned z1 = yz / cy_, y1 = yz % cy_;
        uint32_t out_p = A.pencil_op_off[idx];
        for (unsigned cz = fo_z_[z1]; cz < lo_z_[z1]; ++cz) {
          const int dz = int(cz) - int(z1);
          const unsigned zm = (cz < z1) ? cz : z1;
          const unsigned az = static_cast<unsigned>(std::abs(dz));
          const uint8_t sz_b = (dz < 0) ? 4u : 0u;
          for (unsigned cy = fo_y_[y1]; cy < lo_y_[y1]; ++cy) {
            const int dy = int(cy) - int(y1);
            const unsigned ym = (cy < y1) ? cy : y1;
            const unsigned ay = static_cast<unsigned>(std::abs(dy));
            const uint8_t sy_b = (dy < 0) ? 2u : 0u;
            const unsigned c_yz = cz * cxy_ + cy * cx_;
            const size_t fb = fiber_id(zm, az, ym, ay, 0);
            const double* lut_row = svlut_.lut_s[dz + 3][dy + 3];
            for (int dx = int_dlo; dx < int_dhi; ++dx) {
              const unsigned ax = static_cast<unsigned>(std::abs(dx));
              const int32_t base_off = (ax < cx_) ? foff_p[fb + ax] : -1;
              const double rs = lut_row[dx + 3];
              const uint32_t isd = (dz == 0 && dy == 0 && dx == 0) ? 1u : 0u;
              const uint32_t c_idx = static_cast<uint32_t>(int(c_yz) + dx + 8);
              const uint32_t c_packed = (c_idx & 0xFFFFFFu) | (static_cast<uint32_t>(dx + 3) << 24) | (isd << 28);
              if (base_off < 0) {
                A.pencil_ops[out_p++] = {rs, c_packed, -1};
              } else {
                const uint8_t sx_b = (dx < 0) ? 1u : 0u;
                const uint8_t vid = svlut_.var_map[az][ay][ax][sz_b | sy_b | sx_b];
                const int32_t off_v = base_off + static_cast<int32_t>(static_cast<unsigned>(vid) * (cx_ - ax));
                const int32_t pb = off_v + (dx < 0 ? dx : 0);
                A.pencil_ops[out_p++] = {0.0, c_packed, pb};
              }
            }
          }
        }
      }

      if (uniform_x_overlap_) {
        const size_t n_z = A.zero_rows_yz.size();
        A.zero_op_off.resize(n_z + 1);
        A.zero_op_off[0] = 0;
        for (size_t idx = 0; idx < n_z; ++idx) {
          const unsigned yz = A.zero_rows_yz[idx];
          const unsigned z1 = yz / cy_, y1 = yz % cy_;
          A.zero_op_off[idx + 1] = A.zero_op_off[idx] + (lo_z_[z1] - fo_z_[z1]) * (lo_y_[y1] - fo_y_[y1]) * dx_cnt;
        }
        A.zero_ops.resize(A.zero_op_off[n_z]);

        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < n_z; ++idx) {
          const unsigned yz = A.zero_rows_yz[idx];
          const unsigned z1 = yz / cy_, y1 = yz % cy_;
          uint32_t out_p = A.zero_op_off[idx];
          for (unsigned cz = fo_z_[z1]; cz < lo_z_[z1]; ++cz) {
            const int dz = int(cz) - int(z1);
            for (unsigned cy = fo_y_[y1]; cy < lo_y_[y1]; ++cy) {
              const int dy = int(cy) - int(y1);
              const unsigned c_yz = cz * cxy_ + cy * cx_;
              const double* lut_row = svlut_.lut_s[dz + 3][dy + 3];
              for (int dx = int_dlo; dx < int_dhi; ++dx) {
                const uint32_t isd = (dz == 0 && dy == 0 && dx == 0) ? 1u : 0u;
                const uint32_t c_idx = static_cast<uint32_t>(int(c_yz) + dx + 8);
                const uint32_t c_packed = (c_idx & 0xFFFFFFu) | (static_cast<uint32_t>(dx + 3) << 24) | (isd << 28);
                A.zero_ops[out_p++] = {lut_row[dx + 3], c_packed, -1};
              }
            }
          }
        }
      }
    }

    active_bytes_ = uint64_t(total_entries) * 6u * sizeof(double) + uint64_t(nfibers) * sizeof(int32_t);
  }

  // Helper: vectorized cross epilogue for 1/2/3 ZMM chunks (preserves exact C++ `cr != 0.0`!).
  template <int NChunks>
  inline void store_epilogue_zmm(unsigned r_yz, const double* cr0, const double* cr1, const double* cr2,
                                 const double* xm_p, double xm0, double* y0, double* y1_p, double* y2,
                                 __mmask8 fm_last,
                                 __m512d a0_0, __m512d a0_1, __m512d a0_2,
                                 __m512d a1_0, __m512d a1_1, __m512d a1_2,
                                 __m512d a2_0, __m512d a2_1, __m512d a2_2) const {
#if defined(__AVX512F__)
    const __m512d vxm0 = _mm512_set1_pd(xm0);
    const __m512d vzero = _mm512_setzero_pd();
    if (flat_cross1_) {
      if constexpr (NChunks == 1) {
        const __m512d c0 = _mm512_maskz_loadu_pd(fm_last, cr0 + r_yz);
        const __m512d c1 = _mm512_maskz_loadu_pd(fm_last, cr1 + r_yz);
        const __m512d c2 = _mm512_maskz_loadu_pd(fm_last, cr2 + r_yz);
        a0_0 = _mm512_mask_add_pd(a0_0, _mm512_mask_cmp_pd_mask(fm_last, c0, vzero, _CMP_NEQ_UQ), a0_0, _mm512_mul_pd(c0, vxm0));
        a1_0 = _mm512_mask_add_pd(a1_0, _mm512_mask_cmp_pd_mask(fm_last, c1, vzero, _CMP_NEQ_UQ), a1_0, _mm512_mul_pd(c1, vxm0));
        a2_0 = _mm512_mask_add_pd(a2_0, _mm512_mask_cmp_pd_mask(fm_last, c2, vzero, _CMP_NEQ_UQ), a2_0, _mm512_mul_pd(c2, vxm0));
        _mm512_mask_storeu_pd(y0 + r_yz, fm_last, a0_0);
        _mm512_mask_storeu_pd(y1_p + r_yz, fm_last, a1_0);
        _mm512_mask_storeu_pd(y2 + r_yz, fm_last, a2_0);
      } else if constexpr (NChunks == 2) {
        const __m512d c00 = _mm512_loadu_pd(cr0 + r_yz), c01 = _mm512_maskz_loadu_pd(fm_last, cr0 + r_yz + 8);
        const __m512d c10 = _mm512_loadu_pd(cr1 + r_yz), c11 = _mm512_maskz_loadu_pd(fm_last, cr1 + r_yz + 8);
        const __m512d c20 = _mm512_loadu_pd(cr2 + r_yz), c21 = _mm512_maskz_loadu_pd(fm_last, cr2 + r_yz + 8);
        a0_0 = _mm512_mask_add_pd(a0_0, _mm512_cmp_pd_mask(c00, vzero, _CMP_NEQ_UQ), a0_0, _mm512_mul_pd(c00, vxm0));
        a0_1 = _mm512_mask_add_pd(a0_1, _mm512_mask_cmp_pd_mask(fm_last, c01, vzero, _CMP_NEQ_UQ), a0_1, _mm512_mul_pd(c01, vxm0));
        a1_0 = _mm512_mask_add_pd(a1_0, _mm512_cmp_pd_mask(c10, vzero, _CMP_NEQ_UQ), a1_0, _mm512_mul_pd(c10, vxm0));
        a1_1 = _mm512_mask_add_pd(a1_1, _mm512_mask_cmp_pd_mask(fm_last, c11, vzero, _CMP_NEQ_UQ), a1_1, _mm512_mul_pd(c11, vxm0));
        a2_0 = _mm512_mask_add_pd(a2_0, _mm512_cmp_pd_mask(c20, vzero, _CMP_NEQ_UQ), a2_0, _mm512_mul_pd(c20, vxm0));
        a2_1 = _mm512_mask_add_pd(a2_1, _mm512_mask_cmp_pd_mask(fm_last, c21, vzero, _CMP_NEQ_UQ), a2_1, _mm512_mul_pd(c21, vxm0));
        _mm512_storeu_pd(y0 + r_yz, a0_0); _mm512_mask_storeu_pd(y0 + r_yz + 8, fm_last, a0_1);
        _mm512_storeu_pd(y1_p + r_yz, a1_0); _mm512_mask_storeu_pd(y1_p + r_yz + 8, fm_last, a1_1);
        _mm512_storeu_pd(y2 + r_yz, a2_0); _mm512_mask_storeu_pd(y2 + r_yz + 8, fm_last, a2_1);
      } else {
        const __m512d c00 = _mm512_loadu_pd(cr0 + r_yz), c01 = _mm512_loadu_pd(cr0 + r_yz + 8), c02 = _mm512_maskz_loadu_pd(fm_last, cr0 + r_yz + 16);
        const __m512d c10 = _mm512_loadu_pd(cr1 + r_yz), c11 = _mm512_loadu_pd(cr1 + r_yz + 8), c12 = _mm512_maskz_loadu_pd(fm_last, cr1 + r_yz + 16);
        const __m512d c20 = _mm512_loadu_pd(cr2 + r_yz), c21 = _mm512_loadu_pd(cr2 + r_yz + 8), c22 = _mm512_maskz_loadu_pd(fm_last, cr2 + r_yz + 16);
        a0_0 = _mm512_mask_add_pd(a0_0, _mm512_cmp_pd_mask(c00, vzero, _CMP_NEQ_UQ), a0_0, _mm512_mul_pd(c00, vxm0));
        a0_1 = _mm512_mask_add_pd(a0_1, _mm512_cmp_pd_mask(c01, vzero, _CMP_NEQ_UQ), a0_1, _mm512_mul_pd(c01, vxm0));
        a0_2 = _mm512_mask_add_pd(a0_2, _mm512_mask_cmp_pd_mask(fm_last, c02, vzero, _CMP_NEQ_UQ), a0_2, _mm512_mul_pd(c02, vxm0));
        a1_0 = _mm512_mask_add_pd(a1_0, _mm512_cmp_pd_mask(c10, vzero, _CMP_NEQ_UQ), a1_0, _mm512_mul_pd(c10, vxm0));
        a1_1 = _mm512_mask_add_pd(a1_1, _mm512_cmp_pd_mask(c11, vzero, _CMP_NEQ_UQ), a1_1, _mm512_mul_pd(c11, vxm0));
        a1_2 = _mm512_mask_add_pd(a1_2, _mm512_mask_cmp_pd_mask(fm_last, c12, vzero, _CMP_NEQ_UQ), a1_2, _mm512_mul_pd(c12, vxm0));
        a2_0 = _mm512_mask_add_pd(a2_0, _mm512_cmp_pd_mask(c20, vzero, _CMP_NEQ_UQ), a2_0, _mm512_mul_pd(c20, vxm0));
        a2_1 = _mm512_mask_add_pd(a2_1, _mm512_cmp_pd_mask(c21, vzero, _CMP_NEQ_UQ), a2_1, _mm512_mul_pd(c21, vxm0));
        a2_2 = _mm512_mask_add_pd(a2_2, _mm512_mask_cmp_pd_mask(fm_last, c22, vzero, _CMP_NEQ_UQ), a2_2, _mm512_mul_pd(c22, vxm0));
        _mm512_storeu_pd(y0 + r_yz, a0_0); _mm512_storeu_pd(y0 + r_yz + 8, a0_1); _mm512_mask_storeu_pd(y0 + r_yz + 16, fm_last, a0_2);
        _mm512_storeu_pd(y1_p + r_yz, a1_0); _mm512_storeu_pd(y1_p + r_yz + 8, a1_1); _mm512_mask_storeu_pd(y1_p + r_yz + 16, fm_last, a1_2);
        _mm512_storeu_pd(y2 + r_yz, a2_0); _mm512_storeu_pd(y2 + r_yz + 8, a2_1); _mm512_mask_storeu_pd(y2 + r_yz + 16, fm_last, a2_2);
      }
    } else if (nimap_ == 0) {
      if constexpr (NChunks == 1) {
        _mm512_mask_storeu_pd(y0 + r_yz, fm_last, a0_0);
        _mm512_mask_storeu_pd(y1_p + r_yz, fm_last, a1_0);
        _mm512_mask_storeu_pd(y2 + r_yz, fm_last, a2_0);
      } else if constexpr (NChunks == 2) {
        _mm512_storeu_pd(y0 + r_yz, a0_0); _mm512_mask_storeu_pd(y0 + r_yz + 8, fm_last, a0_1);
        _mm512_storeu_pd(y1_p + r_yz, a1_0); _mm512_mask_storeu_pd(y1_p + r_yz + 8, fm_last, a1_1);
        _mm512_storeu_pd(y2 + r_yz, a2_0); _mm512_mask_storeu_pd(y2 + r_yz + 8, fm_last, a2_1);
      } else {
        _mm512_storeu_pd(y0 + r_yz, a0_0); _mm512_storeu_pd(y0 + r_yz + 8, a0_1); _mm512_mask_storeu_pd(y0 + r_yz + 16, fm_last, a0_2);
        _mm512_storeu_pd(y1_p + r_yz, a1_0); _mm512_storeu_pd(y1_p + r_yz + 8, a1_1); _mm512_mask_storeu_pd(y1_p + r_yz + 16, fm_last, a1_2);
        _mm512_storeu_pd(y2 + r_yz, a2_0); _mm512_storeu_pd(y2 + r_yz + 8, a2_1); _mm512_mask_storeu_pd(y2 + r_yz + 16, fm_last, a2_2);
      }
    } else {
      alignas(64) double v0[24], v1[24], v2[24];
      if constexpr (NChunks == 1) {
        _mm512_mask_storeu_pd(v0, fm_last, a0_0);
        _mm512_mask_storeu_pd(v1, fm_last, a1_0);
        _mm512_mask_storeu_pd(v2, fm_last, a2_0);
      } else if constexpr (NChunks == 2) {
        _mm512_store_pd(v0, a0_0); _mm512_mask_storeu_pd(v0 + 8, fm_last, a0_1);
        _mm512_store_pd(v1, a1_0); _mm512_mask_storeu_pd(v1 + 8, fm_last, a1_1);
        _mm512_store_pd(v2, a2_0); _mm512_mask_storeu_pd(v2 + 8, fm_last, a2_1);
      } else {
        _mm512_store_pd(v0, a0_0); _mm512_store_pd(v0 + 8, a0_1); _mm512_mask_storeu_pd(v0 + 16, fm_last, a0_2);
        _mm512_store_pd(v1, a1_0); _mm512_store_pd(v1 + 8, a1_1); _mm512_mask_storeu_pd(v1 + 16, fm_last, a1_2);
        _mm512_store_pd(v2, a2_0); _mm512_store_pd(v2 + 8, a2_1); _mm512_mask_storeu_pd(v2 + 16, fm_last, a2_2);
      }
      for (unsigned l = 0; l < cx_; ++l) {
        const unsigned r = r_yz + l;
        double o0 = v0[l], o1 = v1[l], o2 = v2[l];
        for (const auto& kv : cross_rows_[0][r]) o0 += kv.second * xm_p[kv.first];
        for (const auto& kv : cross_rows_[1][r]) o1 += kv.second * xm_p[kv.first];
        for (const auto& kv : cross_rows_[2][r]) o2 += kv.second * xm_p[kv.first];
        y0[r] = o0; y1_p[r] = o1; y2[r] = o2;
      }
    }
#endif
  }

#if defined(__AVX512F__)
  template <bool Unmask>
  static inline __m512d load_operand_v24(const double* p, __mmask8 m) {
    if constexpr (Unmask) return _mm512_loadu_pd(p);
    return _mm512_maskz_loadu_pd(m, p);
  }

  // Leaf: at most nine sums, one input axis, no prefetch or matrix epilogue.
  template <int N, int Axis>
  static inline __attribute__((noinline)) void run_unmasked_leaf_v24(
      const OctantStencilOp23* op, const OctantStencilOp23* end, const double* x,
      const double* const h[3], const uint32_t* masks, __m512d (&acc)[3][3]) {
    const double* const h0 = h[0];
    const double* const h1 = h[1];
    const double* const h2 = h[2];
    // Explicit scalar locals avoid GCC lowering aggregate copies to a stack
    // staging array before and after the stencil loop.
    __m512d a00 = acc[0][0], a10 = acc[1][0], a20 = acc[2][0];
    __m512d a01{}, a11{}, a21{}, a02{}, a12{}, a22{};
    if constexpr (N >= 2) { a01 = acc[0][1]; a11 = acc[1][1]; a21 = acc[2][1]; }
    if constexpr (N >= 3) { a02 = acc[0][2]; a12 = acc[1][2]; a22 = acc[2][2]; }
    for (; op != end; ++op) {
      const unsigned c = op->c_packed & 0xffffffu;
      const uint32_t packed = masks[(op->c_packed >> 24) & 0xfu];
      if (op->p_base < 0) {
        const __m512d rs = _mm512_set1_pd(op->rs);
        auto reg = [&](unsigned k, __m512d& a0, __m512d& a1, __m512d& a2) __attribute__((always_inline)) {
          auto& a = Axis == 0 ? a0 : Axis == 1 ? a1 : a2;
          const __m512d v = _mm512_loadu_pd(x + c + 8 * k);
          a = _mm512_mask_add_pd(a, __mmask8(packed >> (8 * k)), a, _mm512_mul_pd(rs, v));
        };
        reg(0, a00, a10, a20);
        if constexpr (N >= 2) reg(1, a01, a11, a21);
        if constexpr (N >= 3) reg(2, a02, a12, a22);
      } else {
        const size_t p = static_cast<size_t>(op->p_base);
        auto data = [&](unsigned k, __m512d& a0, __m512d& a1, __m512d& a2) __attribute__((always_inline)) {
          const __mmask8 m = __mmask8(packed >> (8 * k));
          const __m512d v = _mm512_loadu_pd(x + c + 8 * k);
          a0 = _mm512_mask_add_pd(a0, m, a0, _mm512_mul_pd(_mm512_loadu_pd(h0 + p + 8 * k), v));
          a1 = _mm512_mask_add_pd(a1, m, a1, _mm512_mul_pd(_mm512_loadu_pd(h1 + p + 8 * k), v));
          a2 = _mm512_mask_add_pd(a2, m, a2, _mm512_mul_pd(_mm512_loadu_pd(h2 + p + 8 * k), v));
        };
        data(0, a00, a10, a20);
        if constexpr (N >= 2) data(1, a01, a11, a21);
        if constexpr (N >= 3) data(2, a02, a12, a22);
      }
    }
    acc[0][0] = a00; acc[1][0] = a10; acc[2][0] = a20;
    if constexpr (N >= 2) { acc[0][1] = a01; acc[1][1] = a11; acc[2][1] = a21; }
    if constexpr (N >= 3) { acc[0][2] = a02; acc[1][2] = a12; acc[2][2] = a22; }
  }

  // Each off-diagonal block supplies two independent outputs from one load.
  // Complete input-axis folds are ordered 0,1,2 for each output; one fused
  // traversal in stencil order would interleave these terms and change bits.
  template <int N, int I, int J>
  static inline __attribute__((noinline)) void run_shared_block_v24(
      const OctantStencilOp23* op, const OctantStencilOp23* end, const double* const x[3],
      const double* h, const uint32_t* masks, __m512d (&a)[3][3]) {
    constexpr bool diag = I == J;
    const double* const xi = x[I];
    const double* const xj = x[J];
    __m512d u0 = a[I][0], u1{}, u2{};
    __m512d v0{}, v1{}, v2{};
    if constexpr (N >= 2) u1 = a[I][1];
    if constexpr (N >= 3) u2 = a[I][2];
    if constexpr (!diag) {
      v0 = a[J][0];
      if constexpr (N >= 2) v1 = a[J][1];
      if constexpr (N >= 3) v2 = a[J][2];
    }
    for (; op != end; ++op) {
      const int32_t p = op->p_base;
      if constexpr (!diag) if (p < 0) continue;
      const unsigned c = op->c_packed & 0xffffffu;
      const uint32_t packed = masks[(op->c_packed >> 24) & 0xfu];
      auto step = [&](unsigned k, __m512d& u, __m512d& v) __attribute__((always_inline)) {
        __m512d w;
        if constexpr (diag) w = p < 0 ? _mm512_set1_pd(op->rs) : _mm512_loadu_pd(h + p + 8 * k);
        else w = _mm512_loadu_pd(h + p + 8 * k);
        const __mmask8 m = __mmask8(packed >> (8 * k));
        u = _mm512_mask_add_pd(u, m, u, _mm512_mul_pd(w, _mm512_loadu_pd(xj + c + 8 * k)));
        if constexpr (!diag) v = _mm512_mask_add_pd(v, m, v, _mm512_mul_pd(w, _mm512_loadu_pd(xi + c + 8 * k)));
      };
      step(0, u0, v0);
      if constexpr (N >= 2) step(1, u1, v1);
      if constexpr (N >= 3) step(2, u2, v2);
    }
    a[I][0] = u0;
    if constexpr (N >= 2) a[I][1] = u1;
    if constexpr (N >= 3) a[I][2] = u2;
    if constexpr (!diag) {
      a[J][0] = v0;
      if constexpr (N >= 2) a[J][1] = v1;
      if constexpr (N >= 3) a[J][2] = v2;
    }
  }

  // At most three hints per upcoming active (z,y) pencil, outside GEMV.
  static inline __attribute__((noinline)) void prefetch_lean_pencil_v24(
      const OctantArena23& A, size_t idx) {
    const unsigned begin = A.pencil_op_off[idx];
    const unsigned end = std::min(A.pencil_op_off[idx + 1], begin + 8u);
    for (unsigned j = begin; j < end; ++j) {
      const int32_t p = A.pencil_ops[j].p_base;
      if (p < 0) continue;
      _mm_prefetch(reinterpret_cast<const char*>(A.h00() + p), _MM_HINT_T1);
      _mm_prefetch(reinterpret_cast<const char*>(A.h11() + p), _MM_HINT_T1);
      _mm_prefetch(reinterpret_cast<const char*>(A.h22() + p), _MM_HINT_T1);
      break;
    }
  }

  template <int N, unsigned Components>
  static inline void prefetch_fibre_v24(const double* const h[6], size_t p) {
    // Each component starts on a 64 B boundary. Include the last straddled line.
    const size_t first = p & ~size_t(7);
    const size_t last = (p + 8u * N - 1u) & ~size_t(7);
    for (int c = 0; c < 6; ++c) {
      if (!(Components & (1u << c))) continue;
      for (size_t line = first; line <= last; line += 8u)
        _mm_prefetch(reinterpret_cast<const char*>(h[c] + line), _MM_HINT_T1);
    }
  }

  template <int N, bool Unmask, bool Prefetch, bool Stagger, int Phase>
  static inline void run_phase_v24(const OctantStencilOp23* ops, unsigned nops,
                                   const double* const x[3], const double* const h[6],
                                   const __mmask8 (&masks)[N][7], __m512d (&acc)[3][3]) {
    // Component memory order is 00, 01, 02, 11, 12, 22.
    constexpr unsigned cols[3][3] = {{0,1,2},{1,3,4},{2,4,5}};
    constexpr unsigned pf_comps = Stagger ? (Phase == 2 ? (1u << 2) | (1u << 3) :
        1u << (Phase < 2 ? Phase : Phase + 1)) :
        (1u << cols[Phase < 3 ? Phase : 0][0]) |
        (1u << cols[Phase < 3 ? Phase : 0][1]) |
        (1u << cols[Phase < 3 ? Phase : 0][2]);
    for (unsigned oi = 0; oi < nops; ++oi) {
      const auto& op = ops[oi];
      if constexpr (Prefetch) {
        constexpr unsigned lead = 7u;
        if (oi + lead < nops) {
          const int32_t pb = ops[oi + lead].p_base;
          if (pb >= 0) prefetch_fibre_v24<N, pf_comps>(h, static_cast<size_t>(pb));
        }
      }
      const unsigned c = op.c_packed & 0xffffffu;
      const unsigned dx = (op.c_packed >> 24) & 0xfu;
      const bool reg = op.p_base < 0;
      constexpr int reg_axis = Stagger ? (Phase == 0 ? 0 : Phase == 2 ? 1 : Phase == 4 ? 2 : -1) : Phase;
      if constexpr (reg_axis < 0) {
        if (reg) continue;
      }
      const __m512d vr = reg ? _mm512_set1_pd(op.rs) : _mm512_setzero_pd();
      for (int k = 0; k < N; ++k) {
        const unsigned i = 8u * k;
        const __mmask8 m = masks[k][dx];
        auto load_x = [&](int axis) { return load_operand_v24<Unmask>(x[axis] + c + i, m); };
        auto load_h = [&](unsigned block) { return load_operand_v24<Unmask>(h[block] + op.p_base + i, m); };
        auto add = [&](int axis, __m512d v, __m512d coef) {
          auto& a = acc[axis][k];
          a = _mm512_mask_add_pd(a, m, a, _mm512_mul_pd(coef, v));
        };
        if constexpr (reg_axis >= 0) {
          if (reg) {
            add(reg_axis, load_x(reg_axis), vr);
            continue;
          }
        }
        if constexpr (!Stagger) {
          const __m512d v = load_x(Phase);
          add(0, v, load_h(cols[Phase][0]));
          add(1, v, load_h(cols[Phase][1]));
          add(2, v, load_h(cols[Phase][2]));
        } else if constexpr (Phase == 0) {
          add(0, load_x(0), load_h(0));
        } else if constexpr (Phase == 1) {
          const __m512d w = load_h(1);
          add(0, load_x(1), w);
          add(1, load_x(0), w);
        } else if constexpr (Phase == 2) {
          const __m512d w = load_h(2);
          add(0, load_x(2), w);
          add(1, load_x(1), load_h(3));
          add(2, load_x(0), w);
        } else if constexpr (Phase == 3) {
          const __m512d w = load_h(4);
          add(1, load_x(2), w);
          add(2, load_x(1), w);
        } else {
          add(2, load_x(2), load_h(5));
        }
      }
    }
  }

  // Through all five phases each output still consumes x0, x1, then x2, each
  // in the original z/y/x stencil order. Shared off-diagonal loads are used
  // for both chains while resident in the same register.
  template <int N, bool Unmask, bool Prefetch, bool Stagger, bool Share>
  void apply_padded_zmm_v24(const double* const x[3], const double* xm_p, double* y,
                            size_t abeg, size_t aend) const {
    const auto& A = *arena_;
    const double* const h[6] = {A.h00(), A.h01(), A.h02(), A.h11(), A.h12(), A.h22()};
    const double* cr0 = flat_cross1_ ? A.cross1[0].data() : nullptr;
    const double* cr1 = flat_cross1_ ? A.cross1[1].data() : nullptr;
    const double* cr2 = flat_cross1_ ? A.cross1[2].data() : nullptr;
    const double xm0 = nimap_ ? xm_p[0] : 0.0;
    __mmask8 masks[N][7]{};
    for (int k = 0; k < N; ++k) {
      const int width = std::min(8, int(cx_) - 8 * k);
      for (int dx = -3; dx <= 3; ++dx) {
        for (int l = 0; l < width; ++l) {
          const int ix = 8 * k + l + dx;
          if (ix >= 0 && ix < int(cx_)) masks[k][dx + 3] |= __mmask8(1u << l);
        }
      }
    }
    constexpr bool lean_unmask = Unmask && !Prefetch && !Stagger;
    static_assert(!Share || lean_unmask, "shared blocks require the unmasked leaf path");
    const bool pref2 = !Prefetch && cg_pref2_v24_enabled();
    const double* const block_rows[3][3] = {{h[0],h[1],h[2]}, {h[1],h[3],h[4]}, {h[2],h[4],h[5]}};
    uint32_t packed_masks[7]{};
    if constexpr (lean_unmask) {
      for (int dx = 0; dx < 7; ++dx)
        for (int k = 0; k < N; ++k) packed_masks[dx] |= uint32_t(masks[k][dx]) << (8 * k);
    }
    const __mmask8 last_mask = __mmask8((1u << (cx_ - 8u * (N - 1))) - 1u);
    for (size_t idx = abeg; idx < aend; ++idx) {
      if (pref2 && idx + 1u < aend) prefetch_lean_pencil_v24(A, idx + 1u);
      const unsigned row = A.active_rows_yz[idx] * cx_;
      const unsigned nops = A.pencil_op_off[idx + 1] - A.pencil_op_off[idx];
      const auto* ops = A.pencil_ops.data() + A.pencil_op_off[idx];
      __m512d a[3][3]{};
      if constexpr (lean_unmask) {
        const auto* end = ops + nops;
        if constexpr (Share) {
          run_shared_block_v24<N, 0, 0>(ops, end, x, h[0], packed_masks, a);
          run_shared_block_v24<N, 0, 1>(ops, end, x, h[1], packed_masks, a);
          run_shared_block_v24<N, 0, 2>(ops, end, x, h[2], packed_masks, a);
          run_shared_block_v24<N, 1, 1>(ops, end, x, h[3], packed_masks, a);
          run_shared_block_v24<N, 1, 2>(ops, end, x, h[4], packed_masks, a);
          run_shared_block_v24<N, 2, 2>(ops, end, x, h[5], packed_masks, a);
        } else {
          run_unmasked_leaf_v24<N, 0>(ops, end, x[0], block_rows[0], packed_masks, a);
          run_unmasked_leaf_v24<N, 1>(ops, end, x[1], block_rows[1], packed_masks, a);
          run_unmasked_leaf_v24<N, 2>(ops, end, x[2], block_rows[2], packed_masks, a);
        }
      } else {
        run_phase_v24<N, Unmask, Prefetch, Stagger, 0>(ops, nops, x, h, masks, a);
        run_phase_v24<N, Unmask, Prefetch, Stagger, 1>(ops, nops, x, h, masks, a);
        run_phase_v24<N, Unmask, Prefetch, Stagger, 2>(ops, nops, x, h, masks, a);
        if constexpr (Stagger) {
          run_phase_v24<N, Unmask, Prefetch, true, 3>(ops, nops, x, h, masks, a);
          run_phase_v24<N, Unmask, Prefetch, true, 4>(ops, nops, x, h, masks, a);
        }
      }
      store_epilogue_zmm<N>(row, cr0, cr1, cr2, xm_p, xm0, y, y + ncoef_, y + 2u * ncoef_,
                            last_mask, a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2],
                            a[2][0], a[2][1], a[2][2]);
    }
  }

  template <bool Unmask, bool Prefetch, bool Stagger, bool Share = false>
  void dispatch_padded_zmm_v24(const double* const x[3], const double* xm_p, double* y,
                               size_t abeg, size_t aend) const {
    if (cx_ <= 8u) apply_padded_zmm_v24<1, Unmask, Prefetch, Stagger, Share>(x, xm_p, y, abeg, aend);
    else if (cx_ <= 16u) apply_padded_zmm_v24<2, Unmask, Prefetch, Stagger, Share>(x, xm_p, y, abeg, aend);
    else apply_padded_zmm_v24<3, Unmask, Prefetch, Stagger, Share>(x, xm_p, y, abeg, aend);
  }
#endif

  bool try_padded_v24(const double* x0, const double* x1, const double* x2,
                       const double* xm_p, double* y, size_t abeg, size_t aend) const {
#if defined(__AVX512F__)
    if (abeg >= aend) return true;
    if (!octant_v24_enabled() || !cg_kernel_v24_enabled() ||
        !uniform_x_overlap_ || cx_ == 0u || cx_ > 24u) return false;
    // +8 head / +24 tail for x, +8 / +24 for each h component. Even with
    // |dx|=3 and seven lanes beyond cx, a full load consumes <=10 guard doubles.
    // Masked-off arithmetic cannot affect result bits; do not execute it with traps enabled.
    const bool unmask = cg_unmask_v24_enabled() && ((_mm_getcsr() & 0x1f80u) == 0x1f80u);
    const bool prefetch = cg_prefetch_v24_enabled();
    const bool stagger = cg_stagger_v24_enabled();
    if (!unmask && !prefetch && !stagger && !cg_pref2_v24_enabled()) return false;
    const double* const x[3] = {x0, x1, x2};
    if (unmask && !prefetch && !stagger && cg_share_offdiag_v24_enabled()) {
      dispatch_padded_zmm_v24<true, false, false, true>(x, xm_p, y, abeg, aend);
      return true;
    }
    auto dispatch = [&](auto u, auto p) {
      if (stagger) dispatch_padded_zmm_v24<decltype(u)::value, decltype(p)::value, true>(x, xm_p, y, abeg, aend);
      else dispatch_padded_zmm_v24<decltype(u)::value, decltype(p)::value, false>(x, xm_p, y, abeg, aend);
    };
    if (unmask) {
      if (prefetch) dispatch(std::true_type{}, std::true_type{});
      else dispatch(std::true_type{}, std::false_type{});
    } else if (prefetch) dispatch(std::false_type{}, std::true_type{});
    else dispatch(std::false_type{}, std::false_type{});
    return true;
#else
    (void)x0; (void)x1; (void)x2; (void)xm_p; (void)y; (void)abeg; (void)aend;
    return false;
#endif
  }

  template <bool Padded>
  void apply_active_range_impl(const double* x0_in, const double* x1_in, const double* x2_in,
                               const double* xm_p, double* y, size_t abeg, size_t aend) const {
    if (abeg >= aend) return;
    if constexpr (Padded) {
      if (try_padded_v24(x0_in, x1_in, x2_in, xm_p, y, abeg, aend)) return;
    }
    const OctantArena23& A = *arena_;
    const double* x0_raw = Padded ? (x0_in + 8) : x0_in;
    const double* x1_raw = Padded ? (x1_in + 8) : x1_in;
    const double* x2_raw = Padded ? (x2_in + 8) : x2_in;
    double* y0 = y;
    double* y1_p = y + ncoef_;
    double* y2 = y + 2u * ncoef_;

    const double* h00 = A.h00();
    const double* h01 = A.h01();
    const double* h02 = A.h02();
    const double* h11 = A.h11();
    const double* h12 = A.h12();
    const double* h22 = A.h22();
    const double* cr0 = flat_cross1_ ? A.cross1[0].data() : nullptr;
    const double* cr1 = flat_cross1_ ? A.cross1[1].data() : nullptr;
    const double* cr2 = flat_cross1_ ? A.cross1[2].data() : nullptr;
    const double xm0 = (nimap_ > 0) ? xm_p[0] : 0.0;

#if defined(__AVX512F__)
    const int ncoef_i = static_cast<int>(ncoef_);
    auto load_x_m = [ncoef_i](const double* xp_pad, const double* xp_raw, uint32_t c_idx, __mmask8 km) -> __m512d {
      if constexpr (Padded) {
        (void)xp_raw;
        return _mm512_maskz_loadu_pd(km, xp_pad + c_idx);
      } else {
        (void)xp_pad;
        const int idx = static_cast<int>(c_idx) - 8;
        if (__builtin_expect(idx >= 0 && idx + 8 <= ncoef_i, 1)) {
          return _mm512_maskz_loadu_pd(km, xp_raw + idx);
        }
        alignas(64) double tmp[8]{};
        uint32_t m = static_cast<uint32_t>(km);
        while (m) {
          const int l = __builtin_ctz(m);
          m &= m - 1u;
          tmp[l] = xp_raw[idx + l];
        }
        return _mm512_load_pd(tmp);
      }
    };
    auto load_x_full = [](const double* xp_pad, const double* xp_raw, uint32_t c_idx) -> __m512d {
      if constexpr (Padded) {
        (void)xp_raw;
        return _mm512_loadu_pd(xp_pad + c_idx);
      } else {
        (void)xp_pad;
        return _mm512_loadu_pd(xp_raw + (static_cast<int>(c_idx) - 8));
      }
    };
    auto make_xmask = [this](unsigned x0, unsigned w, int dx) -> __mmask8 {
      uint8_t m = 0;
      for (unsigned l = 0; l < w; ++l) {
        const int c = static_cast<int>(x0 + l) + dx;
        if (c >= 0 && c < static_cast<int>(cx_)) m |= static_cast<uint8_t>(1u << l);
      }
      return static_cast<__mmask8>(m);
    };

    if (uniform_x_overlap_ && cx_ >= 1u && cx_ <= 24u) {
      if (cx_ > 16u) {
        // Unified 3-ZMM path (cx_ in [17..24], e.g. FNIRT L4 cx_=21):
        // Compact staggered SoA (+512B mod 4096B), 16B branchless ops, T1 prefetch!
        const unsigned w2 = cx_ - 16u;
        __mmask8 km0[7], km1[7], km2[7];
        for (int dx = -3; dx <= 3; ++dx) {
          km0[dx + 3] = make_xmask(0u, 8u, dx);
          km1[dx + 3] = make_xmask(8u, 8u, dx);
          km2[dx + 3] = make_xmask(16u, w2, dx);
        }
        const __mmask8 fm2 = static_cast<__mmask8>((1u << w2) - 1u);
        const bool c1_full = (cx_ >= 19u);

        for (size_t idx = abeg; idx < aend; ++idx) {
          const unsigned yz = A.active_rows_yz[idx];
          const unsigned z1 = yz / cy_, y1 = yz % cy_;
          const unsigned r_yz = z1 * cxy_ + y1 * cx_;
          const unsigned nops = A.pencil_op_off[idx + 1] - A.pencil_op_off[idx];
          const OctantStencilOp23* ops = A.pencil_ops.data() + A.pencil_op_off[idx];

          __m512d a0_0 = _mm512_setzero_pd(), a1_0 = _mm512_setzero_pd(), a2_0 = _mm512_setzero_pd();
          __m512d a0_1 = _mm512_setzero_pd(), a1_1 = _mm512_setzero_pd(), a2_1 = _mm512_setzero_pd();
          __m512d a0_2 = _mm512_setzero_pd(), a1_2 = _mm512_setzero_pd(), a2_2 = _mm512_setzero_pd();

          // Pass 0: x0 -> (h00, h01, h02)
          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            if ((dxi == 0u || dxi == 3u) && oi + 7u < nops) {
              const int32_t npb = ops[oi + 7u].p_base;
              if (npb >= 0) {
                const size_t pf = static_cast<size_t>(npb);
                _mm_prefetch(reinterpret_cast<const char*>(h00 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(h01 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(h02 + pf), _MM_HINT_T1);
              }
            }
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi], m2 = km2[dxi];
            const __m512d vx0 = load_x_m(x0_in, x0_raw, c_idx, m0);
            const __m512d vx1 = c1_full ? load_x_full(x0_in, x0_raw, c_idx + 8u) : load_x_m(x0_in, x0_raw, c_idx + 8u, m1);
            const __m512d vx2 = load_x_m(x0_in, x0_raw, c_idx + 16u, m2);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(vrs, vx0));
              a0_1 = c1_full ? _mm512_add_pd(a0_1, _mm512_mul_pd(vrs, vx1)) : _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(vrs, vx1));
              a0_2 = _mm512_mask_add_pd(a0_2, m2, a0_2, _mm512_mul_pd(vrs, vx2));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h00 + p), vx0));
              a0_1 = c1_full ? _mm512_add_pd(a0_1, _mm512_mul_pd(_mm512_loadu_pd(h00 + p + 8), vx1))
                             : _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h00 + p + 8), vx1));
              a0_2 = _mm512_mask_add_pd(a0_2, m2, a0_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h00 + p + 16), vx2));

              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx0));
              a1_1 = c1_full ? _mm512_add_pd(a1_1, _mm512_mul_pd(_mm512_loadu_pd(h01 + p + 8), vx1))
                             : _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h01 + p + 8), vx1));
              a1_2 = _mm512_mask_add_pd(a1_2, m2, a1_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h01 + p + 16), vx2));

              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx0));
              a2_1 = c1_full ? _mm512_add_pd(a2_1, _mm512_mul_pd(_mm512_loadu_pd(h02 + p + 8), vx1))
                             : _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h02 + p + 8), vx1));
              a2_2 = _mm512_mask_add_pd(a2_2, m2, a2_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h02 + p + 16), vx2));
            }
          }
          // Pass 1: x1 -> (h01, h11, h12)
          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            if ((dxi == 0u || dxi == 3u) && oi + 7u < nops) {
              const int32_t npb = ops[oi + 7u].p_base;
              if (npb >= 0) {
                const size_t pf = static_cast<size_t>(npb);
                _mm_prefetch(reinterpret_cast<const char*>(h11 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(h12 + pf), _MM_HINT_T1);
              }
            }
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi], m2 = km2[dxi];
            const __m512d vx0 = load_x_m(x1_in, x1_raw, c_idx, m0);
            const __m512d vx1 = c1_full ? load_x_full(x1_in, x1_raw, c_idx + 8u) : load_x_m(x1_in, x1_raw, c_idx + 8u, m1);
            const __m512d vx2 = load_x_m(x1_in, x1_raw, c_idx + 16u, m2);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(vrs, vx0));
              a1_1 = c1_full ? _mm512_add_pd(a1_1, _mm512_mul_pd(vrs, vx1)) : _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(vrs, vx1));
              a1_2 = _mm512_mask_add_pd(a1_2, m2, a1_2, _mm512_mul_pd(vrs, vx2));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx0));
              a0_1 = c1_full ? _mm512_add_pd(a0_1, _mm512_mul_pd(_mm512_loadu_pd(h01 + p + 8), vx1))
                             : _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h01 + p + 8), vx1));
              a0_2 = _mm512_mask_add_pd(a0_2, m2, a0_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h01 + p + 16), vx2));

              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h11 + p), vx0));
              a1_1 = c1_full ? _mm512_add_pd(a1_1, _mm512_mul_pd(_mm512_loadu_pd(h11 + p + 8), vx1))
                             : _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h11 + p + 8), vx1));
              a1_2 = _mm512_mask_add_pd(a1_2, m2, a1_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h11 + p + 16), vx2));

              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx0));
              a2_1 = c1_full ? _mm512_add_pd(a2_1, _mm512_mul_pd(_mm512_loadu_pd(h12 + p + 8), vx1))
                             : _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h12 + p + 8), vx1));
              a2_2 = _mm512_mask_add_pd(a2_2, m2, a2_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h12 + p + 16), vx2));
            }
          }
          // Pass 2: x2 -> (h02, h12, h22)
          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            if ((dxi == 0u || dxi == 3u) && oi + 7u < nops) {
              const int32_t npb = ops[oi + 7u].p_base;
              if (npb >= 0) {
                _mm_prefetch(reinterpret_cast<const char*>(h22 + static_cast<size_t>(npb)), _MM_HINT_T1);
              }
            }
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi], m2 = km2[dxi];
            const __m512d vx0 = load_x_m(x2_in, x2_raw, c_idx, m0);
            const __m512d vx1 = c1_full ? load_x_full(x2_in, x2_raw, c_idx + 8u) : load_x_m(x2_in, x2_raw, c_idx + 8u, m1);
            const __m512d vx2 = load_x_m(x2_in, x2_raw, c_idx + 16u, m2);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(vrs, vx0));
              a2_1 = c1_full ? _mm512_add_pd(a2_1, _mm512_mul_pd(vrs, vx1)) : _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(vrs, vx1));
              a2_2 = _mm512_mask_add_pd(a2_2, m2, a2_2, _mm512_mul_pd(vrs, vx2));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx0));
              a0_1 = c1_full ? _mm512_add_pd(a0_1, _mm512_mul_pd(_mm512_loadu_pd(h02 + p + 8), vx1))
                             : _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h02 + p + 8), vx1));
              a0_2 = _mm512_mask_add_pd(a0_2, m2, a0_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h02 + p + 16), vx2));

              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx0));
              a1_1 = c1_full ? _mm512_add_pd(a1_1, _mm512_mul_pd(_mm512_loadu_pd(h12 + p + 8), vx1))
                             : _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h12 + p + 8), vx1));
              a1_2 = _mm512_mask_add_pd(a1_2, m2, a1_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h12 + p + 16), vx2));

              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h22 + p), vx0));
              a2_1 = c1_full ? _mm512_add_pd(a2_1, _mm512_mul_pd(_mm512_loadu_pd(h22 + p + 8), vx1))
                             : _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h22 + p + 8), vx1));
              a2_2 = _mm512_mask_add_pd(a2_2, m2, a2_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m2, h22 + p + 16), vx2));
            }
          }
          store_epilogue_zmm<3>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm2,
                                a0_0, a0_1, a0_2, a1_0, a1_1, a1_2, a2_0, a2_1, a2_2);
        }
        return;
      }

      if (cx_ > 8u) {
        // Unified 2-ZMM path (9 <= cx_ <= 16, e.g. FNIRT L2/L3 cx_=12): ZERO scalar border rows!
        const unsigned w1 = cx_ - 8u;
        __mmask8 km0[7], km1[7];
        for (int dx = -3; dx <= 3; ++dx) {
          km0[dx + 3] = make_xmask(0u, 8u, dx);
          km1[dx + 3] = make_xmask(8u, w1, dx);
        }
        const __mmask8 fm1 = static_cast<__mmask8>((1u << w1) - 1u);
        const __m512d vzero = _mm512_setzero_pd();

        for (size_t idx = abeg; idx < aend; ++idx) {
          const unsigned yz = A.active_rows_yz[idx];
          const unsigned z1 = yz / cy_, y1 = yz % cy_;
          const unsigned r_yz = z1 * cxy_ + y1 * cx_;
          const unsigned nops = A.pencil_op_off[idx + 1] - A.pencil_op_off[idx];
          const OctantStencilOp23* ops = A.pencil_ops.data() + A.pencil_op_off[idx];

          __m512d a0_0 = vzero, a1_0 = vzero, a2_0 = vzero;
          __m512d a0_1 = vzero, a1_1 = vzero, a2_1 = vzero;

          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi];
            const __m512d vx0 = load_x_m(x0_in, x0_raw, c_idx, m0);
            const __m512d vx1 = load_x_m(x0_in, x0_raw, c_idx + 8u, m1);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(vrs, vx0));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(vrs, vx1));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h00 + p), vx0));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h00 + p + 8), vx1));
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx0));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h01 + p + 8), vx1));
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx0));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h02 + p + 8), vx1));
            }
          }
          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi];
            const __m512d vx0 = load_x_m(x1_in, x1_raw, c_idx, m0);
            const __m512d vx1 = load_x_m(x1_in, x1_raw, c_idx + 8u, m1);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(vrs, vx0));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(vrs, vx1));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx0));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h01 + p + 8), vx1));
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h11 + p), vx0));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h11 + p + 8), vx1));
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx0));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h12 + p + 8), vx1));
            }
          }
          for (unsigned oi = 0; oi < nops; ++oi) {
            const auto& op = ops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi];
            const __m512d vx0 = load_x_m(x2_in, x2_raw, c_idx, m0);
            const __m512d vx1 = load_x_m(x2_in, x2_raw, c_idx + 8u, m1);
            if (op.p_base < 0) {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(vrs, vx0));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(vrs, vx1));
            } else {
              const size_t p = static_cast<size_t>(op.p_base);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx0));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h02 + p + 8), vx1));
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx0));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h12 + p + 8), vx1));
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h22 + p), vx0));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m1, h22 + p + 8), vx1));
            }
          }
          store_epilogue_zmm<2>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm1,
                                a0_0, a0_1, vzero, a1_0, a1_1, vzero, a2_0, a2_1, vzero);
        }
        return;
      }

      // Unified 1-ZMM path (1 <= cx_ <= 8, e.g. FNIRT L1 cx_=7): eliminates L1 Sell4 fallback!
      __mmask8 km0[7];
      for (int dx = -3; dx <= 3; ++dx) km0[dx + 3] = make_xmask(0u, cx_, dx);
      const __mmask8 fm0 = static_cast<__mmask8>((1u << cx_) - 1u);
      const __m512d vzero = _mm512_setzero_pd();

      for (size_t idx = abeg; idx < aend; ++idx) {
        const unsigned yz = A.active_rows_yz[idx];
        const unsigned z1 = yz / cy_, y1 = yz % cy_;
        const unsigned r_yz = z1 * cxy_ + y1 * cx_;
        const unsigned nops = A.pencil_op_off[idx + 1] - A.pencil_op_off[idx];
        const OctantStencilOp23* ops = A.pencil_ops.data() + A.pencil_op_off[idx];

        __m512d a0 = vzero, a1 = vzero, a2 = vzero;
        for (unsigned oi = 0; oi < nops; ++oi) {
          const auto& op = ops[oi];
          const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
          const __mmask8 m0 = km0[(op.c_packed >> 24) & 0xFu];
          const __m512d vx = load_x_m(x0_in, x0_raw, c_idx, m0);
          if (op.p_base < 0) {
            a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(_mm512_set1_pd(op.rs), vx));
          } else {
            const size_t p = static_cast<size_t>(op.p_base);
            a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h00 + p), vx));
            a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx));
            a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx));
          }
        }
        for (unsigned oi = 0; oi < nops; ++oi) {
          const auto& op = ops[oi];
          const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
          const __mmask8 m0 = km0[(op.c_packed >> 24) & 0xFu];
          const __m512d vx = load_x_m(x1_in, x1_raw, c_idx, m0);
          if (op.p_base < 0) {
            a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(_mm512_set1_pd(op.rs), vx));
          } else {
            const size_t p = static_cast<size_t>(op.p_base);
            a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h01 + p), vx));
            a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h11 + p), vx));
            a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx));
          }
        }
        for (unsigned oi = 0; oi < nops; ++oi) {
          const auto& op = ops[oi];
          const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
          const __mmask8 m0 = km0[(op.c_packed >> 24) & 0xFu];
          const __m512d vx = load_x_m(x2_in, x2_raw, c_idx, m0);
          if (op.p_base < 0) {
            a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(_mm512_set1_pd(op.rs), vx));
          } else {
            const size_t p = static_cast<size_t>(op.p_base);
            a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h02 + p), vx));
            a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h12 + p), vx));
            a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(_mm512_maskz_loadu_pd(m0, h22 + p), vx));
          }
        }
        store_epilogue_zmm<1>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm0,
                              a0, vzero, vzero, a1, vzero, vzero, a2, vzero, vzero);
      }
      return;
    }
#endif

    // General fallback for cx_ > 24 or non-uniform Ksp overlap!
    const int32_t* foff = A.fiber_base_off.data();
    for (size_t idx = abeg; idx < aend; ++idx) {
      const unsigned yz = A.active_rows_yz[idx];
      const unsigned z1 = yz / cy_, y1 = yz % cy_;
      const unsigned r_yz = z1 * cxy_ + y1 * cx_;
      const unsigned z_lo = fo_z_[z1], z_hi = lo_z_[z1];
      const unsigned y_lo = fo_y_[y1], y_hi = lo_y_[y1];

      struct YZStep { unsigned c_yz; size_t fid_base; int dz3, dy3; unsigned az, ay; uint8_t syz_b; };
      YZStep steps[49];
      unsigned nsteps = 0;
      for (unsigned cz = z_lo; cz < z_hi; ++cz) {
        const int dz = int(cz) - int(z1);
        const unsigned zm = (cz < z1) ? cz : z1;
        const unsigned az = static_cast<unsigned>(std::abs(dz));
        const uint8_t sz_b = (dz < 0) ? 4u : 0u;
        for (unsigned cy = y_lo; cy < y_hi; ++cy) {
          const int dy = int(cy) - int(y1);
          const unsigned ym = (cy < y1) ? cy : y1;
          const unsigned ay = static_cast<unsigned>(std::abs(dy));
          const uint8_t sy_b = (dy < 0) ? 2u : 0u;
          steps[nsteps++] = {cz * cxy_ + cy * cx_, fiber_id(zm, az, ym, ay, 0), dz + 3, dy + 3, az, ay,
                             static_cast<uint8_t>(sz_b | sy_b)};
        }
      }

      for (unsigned xr = 0; xr < cx_; ++xr) {
        const unsigned r = r_yz + xr;
        const unsigned x_lo = fo_x_[xr], x_hi = lo_x_[xr];
        double o0 = 0.0, o1 = 0.0, o2 = 0.0;
        if (is_zero_spline_[r]) {
          const double d0 = diag_val_[r], d1 = diag_val_[ncoef_ + r], d2 = diag_val_[2u * ncoef_ + r];
          for (unsigned si = 0; si < nsteps; ++si) {
            const auto& st = steps[si];
            const double* lut_row = svlut_.lut_s[st.dz3][st.dy3];
            const bool same_yz = (st.dz3 == 3 && st.dy3 == 3);
            for (unsigned cx = x_lo; cx < x_hi; ++cx) {
              const unsigned c = st.c_yz + cx;
              if (same_yz && cx == xr) {
                o0 += d0 * x0_raw[c]; o1 += d1 * x1_raw[c]; o2 += d2 * x2_raw[c];
              } else {
                const double v = lut_row[int(cx) - int(xr) + 3];
                o0 += v * x0_raw[c]; o1 += v * x1_raw[c]; o2 += v * x2_raw[c];
              }
            }
          }
        } else {
          auto run_pass = [&](int pass, const double* xp) {
            for (unsigned si = 0; si < nsteps; ++si) {
              const auto& st = steps[si];
              const double* lut_row = svlut_.lut_s[st.dz3][st.dy3];
              for (unsigned cx = x_lo; cx < x_hi; ++cx) {
                const int dx = int(cx) - int(xr);
                const unsigned ax = static_cast<unsigned>(std::abs(dx));
                const int32_t boff = (ax < cx_) ? foff[st.fid_base + ax] : -1;
                const double vx = xp[st.c_yz + cx];
                if (boff < 0) {
                  const double v = lut_row[dx + 3];
                  if (pass == 0) o0 += v * vx;
                  else if (pass == 1) o1 += v * vx;
                  else o2 += v * vx;
                } else {
                  const uint8_t vid = svlut_.var_map[st.az][st.ay][ax][st.syz_b | (dx < 0 ? 1u : 0u)];
                  const size_t p = static_cast<size_t>(boff) + static_cast<size_t>(vid) * (cx_ - ax) + (cx < xr ? cx : xr);
                  if (pass == 0) { o0 += h00[p] * vx; o1 += h01[p] * vx; o2 += h02[p] * vx; }
                  else if (pass == 1) { o0 += h01[p] * vx; o1 += h11[p] * vx; o2 += h12[p] * vx; }
                  else { o0 += h02[p] * vx; o1 += h12[p] * vx; o2 += h22[p] * vx; }
                }
              }
            }
          };
          run_pass(0, x0_raw);
          run_pass(1, x1_raw);
          run_pass(2, x2_raw);
        }
        if (flat_cross1_) {
          if (cr0[r] != 0.0) o0 += cr0[r] * xm0;
          if (cr1[r] != 0.0) o1 += cr1[r] * xm0;
          if (cr2[r] != 0.0) o2 += cr2[r] * xm0;
        } else if (nimap_ > 0) {
          for (const auto& kv : cross_rows_[0][r]) o0 += kv.second * xm_p[kv.first];
          for (const auto& kv : cross_rows_[1][r]) o1 += kv.second * xm_p[kv.first];
          for (const auto& kv : cross_rows_[2][r]) o2 += kv.second * xm_p[kv.first];
        }
        y0[r] = o0; y1_p[r] = o1; y2[r] = o2;
      }
    }
  }

  template <bool Padded>
  void apply_zero_range_impl(const double* x0_in, const double* x1_in, const double* x2_in,
                             const double* xm_p, double* y, size_t zbeg, size_t zend) const {
    if (zbeg >= zend) return;
    const OctantArena23& A = *arena_;
    const double* x0_raw = Padded ? (x0_in + 8) : x0_in;
    const double* x1_raw = Padded ? (x1_in + 8) : x1_in;
    const double* x2_raw = Padded ? (x2_in + 8) : x2_in;
    double* y0 = y;
    double* y1_p = y + ncoef_;
    double* y2 = y + 2u * ncoef_;
    const double* cr0 = flat_cross1_ ? A.cross1[0].data() : nullptr;
    const double* cr1 = flat_cross1_ ? A.cross1[1].data() : nullptr;
    const double* cr2 = flat_cross1_ ? A.cross1[2].data() : nullptr;
    const double xm0 = (nimap_ > 0) ? xm_p[0] : 0.0;
    const double* dv0 = diag_val_.data();
    const double* dv1 = dv0 + ncoef_;
    const double* dv2 = dv0 + 2u * ncoef_;

#if defined(__AVX512F__)
    const int ncoef_i = static_cast<int>(ncoef_);
    auto load_x_m = [ncoef_i](const double* xp_pad, const double* xp_raw, uint32_t c_idx, __mmask8 km) -> __m512d {
      if constexpr (Padded) {
        (void)xp_raw;
        return _mm512_maskz_loadu_pd(km, xp_pad + c_idx);
      } else {
        (void)xp_pad;
        const int idx = static_cast<int>(c_idx) - 8;
        if (__builtin_expect(idx >= 0 && idx + 8 <= ncoef_i, 1)) {
          return _mm512_maskz_loadu_pd(km, xp_raw + idx);
        }
        alignas(64) double tmp[8]{};
        uint32_t m = static_cast<uint32_t>(km);
        while (m) {
          const int l = __builtin_ctz(m);
          m &= m - 1u;
          tmp[l] = xp_raw[idx + l];
        }
        return _mm512_load_pd(tmp);
      }
    };
    auto make_xmask = [this](unsigned x0, unsigned w, int dx) -> __mmask8 {
      uint8_t m = 0;
      for (unsigned l = 0; l < w; ++l) {
        const int c = static_cast<int>(x0 + l) + dx;
        if (c >= 0 && c < static_cast<int>(cx_)) m |= static_cast<uint8_t>(1u << l);
      }
      return static_cast<__mmask8>(m);
    };

    if (uniform_x_overlap_ && cx_ >= 1u && cx_ <= 24u) {
      const __m512d vzero = _mm512_setzero_pd();
      if (cx_ > 16u) {
        const unsigned w2 = cx_ - 16u;
        __mmask8 km0[7], km1[7], km2[7];
        for (int dx = -3; dx <= 3; ++dx) {
          km0[dx + 3] = make_xmask(0u, 8u, dx);
          km1[dx + 3] = make_xmask(8u, 8u, dx);
          km2[dx + 3] = make_xmask(16u, w2, dx);
        }
        const __mmask8 fm2 = static_cast<__mmask8>((1u << w2) - 1u);
        for (size_t idx = zbeg; idx < zend; ++idx) {
          const unsigned yz = A.zero_rows_yz[idx];
          const unsigned r_yz = (yz / cy_) * cxy_ + (yz % cy_) * cx_;
          const unsigned nzops = A.zero_op_off[idx + 1] - A.zero_op_off[idx];
          const OctantStencilOp23* zops = A.zero_ops.data() + A.zero_op_off[idx];

          __m512d a0_0 = vzero, a1_0 = vzero, a2_0 = vzero;
          __m512d a0_1 = vzero, a1_1 = vzero, a2_1 = vzero;
          __m512d a0_2 = vzero, a1_2 = vzero, a2_2 = vzero;
          for (unsigned oi = 0; oi < nzops; ++oi) {
            const auto& op = zops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi], m2 = km2[dxi];
            if (__builtin_expect((op.c_packed & (1u << 28)) != 0u, 0)) {
              a0_0 = _mm512_add_pd(a0_0, _mm512_mul_pd(_mm512_loadu_pd(dv0 + r_yz), _mm512_loadu_pd(x0_raw + r_yz)));
              a0_1 = _mm512_add_pd(a0_1, _mm512_mul_pd(_mm512_loadu_pd(dv0 + r_yz + 8), _mm512_loadu_pd(x0_raw + r_yz + 8)));
              a0_2 = _mm512_mask_add_pd(a0_2, fm2, a0_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm2, dv0 + r_yz + 16), _mm512_maskz_loadu_pd(fm2, x0_raw + r_yz + 16)));
              a1_0 = _mm512_add_pd(a1_0, _mm512_mul_pd(_mm512_loadu_pd(dv1 + r_yz), _mm512_loadu_pd(x1_raw + r_yz)));
              a1_1 = _mm512_add_pd(a1_1, _mm512_mul_pd(_mm512_loadu_pd(dv1 + r_yz + 8), _mm512_loadu_pd(x1_raw + r_yz + 8)));
              a1_2 = _mm512_mask_add_pd(a1_2, fm2, a1_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm2, dv1 + r_yz + 16), _mm512_maskz_loadu_pd(fm2, x1_raw + r_yz + 16)));
              a2_0 = _mm512_add_pd(a2_0, _mm512_mul_pd(_mm512_loadu_pd(dv2 + r_yz), _mm512_loadu_pd(x2_raw + r_yz)));
              a2_1 = _mm512_add_pd(a2_1, _mm512_mul_pd(_mm512_loadu_pd(dv2 + r_yz + 8), _mm512_loadu_pd(x2_raw + r_yz + 8)));
              a2_2 = _mm512_mask_add_pd(a2_2, fm2, a2_2, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm2, dv2 + r_yz + 16), _mm512_maskz_loadu_pd(fm2, x2_raw + r_yz + 16)));
            } else {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx, m0)));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx + 8u, m1)));
              a0_2 = _mm512_mask_add_pd(a0_2, m2, a0_2, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx + 16u, m2)));
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx, m0)));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx + 8u, m1)));
              a1_2 = _mm512_mask_add_pd(a1_2, m2, a1_2, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx + 16u, m2)));
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx, m0)));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx + 8u, m1)));
              a2_2 = _mm512_mask_add_pd(a2_2, m2, a2_2, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx + 16u, m2)));
            }
          }
          store_epilogue_zmm<3>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm2,
                                a0_0, a0_1, a0_2, a1_0, a1_1, a1_2, a2_0, a2_1, a2_2);
        }
        return;
      }

      if (cx_ > 8u) {
        const unsigned w1 = cx_ - 8u;
        __mmask8 km0[7], km1[7];
        for (int dx = -3; dx <= 3; ++dx) {
          km0[dx + 3] = make_xmask(0u, 8u, dx);
          km1[dx + 3] = make_xmask(8u, w1, dx);
        }
        const __mmask8 fm1 = static_cast<__mmask8>((1u << w1) - 1u);
        for (size_t idx = zbeg; idx < zend; ++idx) {
          const unsigned yz = A.zero_rows_yz[idx];
          const unsigned r_yz = (yz / cy_) * cxy_ + (yz % cy_) * cx_;
          const unsigned nzops = A.zero_op_off[idx + 1] - A.zero_op_off[idx];
          const OctantStencilOp23* zops = A.zero_ops.data() + A.zero_op_off[idx];

          __m512d a0_0 = vzero, a1_0 = vzero, a2_0 = vzero;
          __m512d a0_1 = vzero, a1_1 = vzero, a2_1 = vzero;
          for (unsigned oi = 0; oi < nzops; ++oi) {
            const auto& op = zops[oi];
            const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
            const uint32_t dxi = (op.c_packed >> 24) & 0xFu;
            const __mmask8 m0 = km0[dxi], m1 = km1[dxi];
            if (__builtin_expect((op.c_packed & (1u << 28)) != 0u, 0)) {
              a0_0 = _mm512_add_pd(a0_0, _mm512_mul_pd(_mm512_loadu_pd(dv0 + r_yz), _mm512_loadu_pd(x0_raw + r_yz)));
              a0_1 = _mm512_mask_add_pd(a0_1, fm1, a0_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm1, dv0 + r_yz + 8), _mm512_maskz_loadu_pd(fm1, x0_raw + r_yz + 8)));
              a1_0 = _mm512_add_pd(a1_0, _mm512_mul_pd(_mm512_loadu_pd(dv1 + r_yz), _mm512_loadu_pd(x1_raw + r_yz)));
              a1_1 = _mm512_mask_add_pd(a1_1, fm1, a1_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm1, dv1 + r_yz + 8), _mm512_maskz_loadu_pd(fm1, x1_raw + r_yz + 8)));
              a2_0 = _mm512_add_pd(a2_0, _mm512_mul_pd(_mm512_loadu_pd(dv2 + r_yz), _mm512_loadu_pd(x2_raw + r_yz)));
              a2_1 = _mm512_mask_add_pd(a2_1, fm1, a2_1, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm1, dv2 + r_yz + 8), _mm512_maskz_loadu_pd(fm1, x2_raw + r_yz + 8)));
            } else {
              const __m512d vrs = _mm512_set1_pd(op.rs);
              a0_0 = _mm512_mask_add_pd(a0_0, m0, a0_0, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx, m0)));
              a0_1 = _mm512_mask_add_pd(a0_1, m1, a0_1, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx + 8u, m1)));
              a1_0 = _mm512_mask_add_pd(a1_0, m0, a1_0, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx, m0)));
              a1_1 = _mm512_mask_add_pd(a1_1, m1, a1_1, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx + 8u, m1)));
              a2_0 = _mm512_mask_add_pd(a2_0, m0, a2_0, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx, m0)));
              a2_1 = _mm512_mask_add_pd(a2_1, m1, a2_1, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx + 8u, m1)));
            }
          }
          store_epilogue_zmm<2>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm1,
                                a0_0, a0_1, vzero, a1_0, a1_1, vzero, a2_0, a2_1, vzero);
        }
        return;
      }

      __mmask8 km0[7];
      for (int dx = -3; dx <= 3; ++dx) km0[dx + 3] = make_xmask(0u, cx_, dx);
      const __mmask8 fm0 = static_cast<__mmask8>((1u << cx_) - 1u);
      for (size_t idx = zbeg; idx < zend; ++idx) {
        const unsigned yz = A.zero_rows_yz[idx];
        const unsigned r_yz = (yz / cy_) * cxy_ + (yz % cy_) * cx_;
        const unsigned nzops = A.zero_op_off[idx + 1] - A.zero_op_off[idx];
        const OctantStencilOp23* zops = A.zero_ops.data() + A.zero_op_off[idx];
        __m512d a0 = vzero, a1 = vzero, a2 = vzero;
        for (unsigned oi = 0; oi < nzops; ++oi) {
          const auto& op = zops[oi];
          const uint32_t c_idx = op.c_packed & 0xFFFFFFu;
          const __mmask8 m0 = km0[(op.c_packed >> 24) & 0xFu];
          if (__builtin_expect((op.c_packed & (1u << 28)) != 0u, 0)) {
            a0 = _mm512_mask_add_pd(a0, fm0, a0, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm0, dv0 + r_yz), _mm512_maskz_loadu_pd(fm0, x0_raw + r_yz)));
            a1 = _mm512_mask_add_pd(a1, fm0, a1, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm0, dv1 + r_yz), _mm512_maskz_loadu_pd(fm0, x1_raw + r_yz)));
            a2 = _mm512_mask_add_pd(a2, fm0, a2, _mm512_mul_pd(_mm512_maskz_loadu_pd(fm0, dv2 + r_yz), _mm512_maskz_loadu_pd(fm0, x2_raw + r_yz)));
          } else {
            const __m512d vrs = _mm512_set1_pd(op.rs);
            a0 = _mm512_mask_add_pd(a0, m0, a0, _mm512_mul_pd(vrs, load_x_m(x0_in, x0_raw, c_idx, m0)));
            a1 = _mm512_mask_add_pd(a1, m0, a1, _mm512_mul_pd(vrs, load_x_m(x1_in, x1_raw, c_idx, m0)));
            a2 = _mm512_mask_add_pd(a2, m0, a2, _mm512_mul_pd(vrs, load_x_m(x2_in, x2_raw, c_idx, m0)));
          }
        }
        store_epilogue_zmm<1>(r_yz, cr0, cr1, cr2, xm_p, xm0, y0, y1_p, y2, fm0,
                              a0, vzero, vzero, a1, vzero, vzero, a2, vzero, vzero);
      }
      return;
    }
#endif

    // General scalar zero-pencil fallback
    for (size_t idx = zbeg; idx < zend; ++idx) {
      const unsigned yz = A.zero_rows_yz[idx];
      const unsigned z1 = yz / cy_, y1 = yz % cy_;
      const unsigned r_yz = z1 * cxy_ + y1 * cx_;
      const unsigned z_lo = fo_z_[z1], z_hi = lo_z_[z1];
      const unsigned y_lo = fo_y_[y1], y_hi = lo_y_[y1];
      for (unsigned x1 = 0; x1 < cx_; ++x1) {
        const unsigned r = r_yz + x1;
        const unsigned x_lo = fo_x_[x1], x_hi = lo_x_[x1];
        const double d0 = dv0[r], d1 = dv1[r], d2 = dv2[r];
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (unsigned cz = z_lo; cz < z_hi; ++cz) {
          const int dz3 = int(cz) - int(z1) + 3;
          for (unsigned cy = y_lo; cy < y_hi; ++cy) {
            const int dy3 = int(cy) - int(y1) + 3;
            const unsigned c_yz = cz * cxy_ + cy * cx_;
            const double* lut_row = svlut_.lut_s[dz3][dy3];
            const bool same_yz = (dz3 == 3 && dy3 == 3);
            for (unsigned cx = x_lo; cx < x_hi; ++cx) {
              const unsigned c = c_yz + cx;
              if (__builtin_expect(same_yz && cx == x1, 0)) {
                a0 += d0 * x0_raw[c]; a1 += d1 * x1_raw[c]; a2 += d2 * x2_raw[c];
              } else {
                const double v = lut_row[int(cx) - int(x1) + 3];
                a0 += v * x0_raw[c]; a1 += v * x1_raw[c]; a2 += v * x2_raw[c];
              }
            }
          }
        }
        if (flat_cross1_) {
          if (cr0[r] != 0.0) a0 += cr0[r] * xm0;
          if (cr1[r] != 0.0) a1 += cr1[r] * xm0;
          if (cr2[r] != 0.0) a2 += cr2[r] * xm0;
        } else if (nimap_ > 0) {
          for (const auto& kv : cross_rows_[0][r]) a0 += kv.second * xm_p[kv.first];
          for (const auto& kv : cross_rows_[1][r]) a1 += kv.second * xm_p[kv.first];
          for (const auto& kv : cross_rows_[2][r]) a2 += kv.second * xm_p[kv.first];
        }
        y0[r] = a0; y1_p[r] = a1; y2[r] = a2;
      }
    }
  }

public:
  uint64_t active_bytes_ = 0;
  uint64_t reg_bytes_ = sizeof(svlut_.lut_s);

  // Constructor 1 (Direct-from-JtJ-S16-V23: staggered h_buf ALREADY populated directly!).
  struct DirectTag {};
  SymBlockOctantSoAV24BFMatrix(DirectTag,
                               unsigned cx, unsigned cy, unsigned cz,
                               size_t total_entries, size_t nfibers,
                               const ToeplitzRegLut& tlut,
                               const SignVariantLut23& svlut,
                               std::vector<uint8_t> is_zero_spline,
                               std::vector<int32_t> diag_off,
                               std::vector<double> diag_val,
                               std::shared_ptr<OctantArena23> arena,
                               const std::array<const MISCMATHS::BFMatrix*, 3>& cross,
                               const MISCMATHS::BFMatrix& imap_h,
                               const double* fused_jte = nullptr, double cross_scale = 1.0)
      : cx_(cx), cy_(cy), cz_(cz), cxy_(cx * cy), ncoef_(cx * cy * cz),
        nimap_(imap_h.Ncols()), n_(static_cast<int>(3u * cx * cy * cz + imap_h.Ncols())),
        svlut_(svlut),
        fo_x_(tlut.fo_x), lo_x_(tlut.lo_x), fo_y_(tlut.fo_y), lo_y_(tlut.lo_y),
        fo_z_(tlut.fo_z), lo_z_(tlut.lo_z),
        is_zero_spline_(std::move(is_zero_spline)),
        diag_off_(std::move(diag_off)),
        diag_val_(std::move(diag_val)),
        arena_(std::move(arena)) {
    init_cross_and_imap(cross, imap_h, fused_jte, cross_scale);
    build_pencil_tables_parallel(total_entries, nfibers);
  }

  // Constructor 2 (From RawJtJUpper: used when FNIRT_JTJ_S16_V23=0 or L1 cx < 8!).
  SymBlockOctantSoAV24BFMatrix(const RawJtJUpper& jtj,
                               const ToeplitzRegLut& tlut,
                               double data_scale, double reg_scale,
                               const std::array<const MISCMATHS::BFMatrix*, 3>& cross,
                               const MISCMATHS::BFMatrix& imap_h)
      : cx_(jtj.csz_cached[0]), cy_(jtj.csz_cached[1]), cz_(jtj.csz_cached[2]),
        cxy_(jtj.csz_cached[0] * jtj.csz_cached[1]), ncoef_(jtj.ncoef),
        nimap_(imap_h.Ncols()), n_(static_cast<int>(3u * jtj.ncoef + imap_h.Ncols())),
        fo_x_(tlut.fo_x), lo_x_(tlut.lo_x), fo_y_(tlut.fo_y), lo_y_(tlut.lo_y),
        fo_z_(tlut.fo_z), lo_z_(tlut.lo_z),
        is_zero_spline_(jtj.is_zero),
        arena_(acquire_octant_arena23()) {
    if (!tlut.valid || !std::isfinite(data_scale) || !std::isfinite(reg_scale) ||
        !fp_env_rn_clean_v23()) {
      throw std::runtime_error("SymBlockOctantSoAV24BFMatrix requires valid Toeplitz LUT, finite scales, RN-even");
    }
    svlut_.init(tlut, reg_scale);
    OctantArena23& A = *arena_;

    auto upper_pos = [&](unsigned ci, unsigned x1, unsigned y1, unsigned z1,
                         unsigned i, unsigned j, unsigned k) -> unsigned {
      const auto& fo = jtj.fo_arr[ci];
      const auto& lo = jtj.lo_arr[ci];
      const unsigned dx_len = lo[0] - fo[0];
      const unsigned dy_len = lo[1] - fo[1];
      const unsigned base = jtj.jcp[ci];
      if (k == z1) {
        if (j == y1) return base + (i - x1);
        return base + (lo[0] - x1) + (j - (y1 + 1)) * dx_len + (i - fo[0]);
      }
      const unsigned c_z_eq = (lo[0] - x1) + (lo[1] - (y1 + 1)) * dx_len;
      return base + c_z_eq + (k - (z1 + 1)) * dy_len * dx_len + (j - fo[1]) * dx_len + (i - fo[0]);
    };

    const size_t nfibers = size_t(cz_) * 4u * cy_ * 4u * 4u;
    A.fiber_base_off.assign(nfibers, -1);
    std::vector<uint8_t> fiber_act(nfibers, 0);

    #pragma omp parallel for collapse(2) schedule(static)
    for (unsigned zm = 0; zm < cz_; ++zm) {
      for (unsigned ym = 0; ym < cy_; ++ym) {
        for (unsigned az = 0; az < 4u && zm + az < lo_z_[zm]; ++az) {
          for (unsigned ay = 0; ay < 4u && ym + ay < lo_y_[ym]; ++ay) {
            for (unsigned ax = 0; ax < 4u && ax < cx_; ++ax) {
              bool any = false;
              const bool is_diag_fiber = (az == 0 && ay == 0 && ax == 0);
              for (unsigned xm = 0; xm + ax < cx_; ++xm) {
                if (xm + ax >= lo_x_[xm]) continue;
                const unsigned ci = zm * cxy_ + ym * cx_ + xm;
                if (is_zero_spline_[ci]) continue;
                if (is_diag_fiber) { any = true; break; }
                const unsigned pos = upper_pos(ci, xm, ym, zm, xm + ax, ym + ay, zm + az);
                const Vec8 v = jtj.valp[pos];
                if (v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 ||
                    v[3] != 0.0 || v[4] != 0.0 || v[5] != 0.0) {
                  any = true; break;
                }
              }
              if (any) fiber_act[fiber_id(zm, az, ym, ay, ax)] = 1;
            }
          }
        }
      }
    }

    size_t total_entries = 8u;
    for (unsigned zm = 0; zm < cz_; ++zm) {
      for (unsigned az = 0; az < 4u; ++az) {
        for (unsigned ym = 0; ym < cy_; ++ym) {
          for (unsigned ay = 0; ay < 4u; ++ay) {
            for (unsigned ax = 0; ax < 4u && ax < cx_; ++ax) {
              const size_t fid = fiber_id(zm, az, ym, ay, ax);
              if (fiber_act[fid]) {
                A.fiber_base_off[fid] = static_cast<int32_t>(total_entries);
                total_entries += static_cast<size_t>(svlut_.var_cnt[az][ay][ax]) * (cx_ - ax);
              }
            }
          }
        }
      }
    }
    if (total_entries > size_t(INT32_MAX - 1024)) {
      throw std::runtime_error("SymBlockOctantSoAV24BFMatrix entry overflow");
    }
    A.ensure_entries(total_entries);
    diag_off_.assign(ncoef_, -1);
    diag_val_.assign(static_cast<size_t>(n_), 0.0);

    double* h00 = A.h00(); double* h01 = A.h01(); double* h02 = A.h02();
    double* h11 = A.h11(); double* h12 = A.h12(); double* h22 = A.h22();

    #pragma omp parallel for collapse(2) schedule(static)
    for (unsigned zm = 0; zm < cz_; ++zm) {
      for (unsigned ym = 0; ym < cy_; ++ym) {
        for (unsigned az = 0; az < 4u && zm + az < lo_z_[zm]; ++az) {
          for (unsigned ay = 0; ay < 4u && ym + ay < lo_y_[ym]; ++ay) {
            for (unsigned ax = 0; ax < 4u && ax < cx_; ++ax) {
              const int32_t boff = A.fiber_base_off[fiber_id(zm, az, ym, ay, ax)];
              if (boff < 0) continue;
              const uint8_t nvar = svlut_.var_cnt[az][ay][ax];
              const bool is_diag_fiber = (az == 0 && ay == 0 && ax == 0);
              const unsigned xlen = cx_ - ax;
              for (uint8_t v = 0; v < nvar; ++v) {
                const double rs = svlut_.distinct_rs[az][ay][ax][v];
                const size_t foff = static_cast<size_t>(boff) + static_cast<size_t>(v) * xlen;
                for (unsigned xm = 0; xm < xlen; ++xm) {
                  const size_t p = foff + xm;
                  const unsigned ci = zm * cxy_ + ym * cx_ + xm;
                  if (xm + ax >= lo_x_[xm] || is_zero_spline_[ci]) {
                    const double d0 = 0.0 + rs;
                    h00[p] = d0; h01[p] = 0.0; h02[p] = 0.0;
                    h11[p] = d0; h12[p] = 0.0; h22[p] = d0;
                    if (is_diag_fiber) {
                      diag_off_[ci] = static_cast<int32_t>(p);
                      diag_val_[ci] = d0; diag_val_[ncoef_ + ci] = d0; diag_val_[2u * ncoef_ + ci] = d0;
                    }
                  } else {
                    const unsigned pos = upper_pos(ci, xm, ym, zm, xm + ax, ym + ay, zm + az);
                    const Vec8 val = jtj.valp[pos];
                    const double d00 = val[0] * data_scale + rs;
                    const double d11 = val[1] * data_scale + rs;
                    const double d22 = val[2] * data_scale + rs;
                    h00[p] = d00; h01[p] = val[3] * data_scale; h02[p] = val[4] * data_scale;
                    h11[p] = d11; h12[p] = val[5] * data_scale; h22[p] = d22;
                    if (is_diag_fiber) {
                      diag_off_[ci] = static_cast<int32_t>(p);
                      diag_val_[ci] = d00; diag_val_[ncoef_ + ci] = d11; diag_val_[2u * ncoef_ + ci] = d22;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    init_cross_and_imap(cross, imap_h);
    build_pencil_tables_parallel(total_entries, nfibers);
  }

  unsigned ncoef_val() const { return ncoef_; }
  size_t num_active_pencils() const { return arena_->active_rows_yz.size(); }
  size_t num_zero_pencils() const { return arena_->zero_rows_yz.size(); }
  const std::vector<uint64_t>& active_work_ps() const { return arena_->active_work_ps; }
  const std::vector<uint64_t>& zero_work_ps() const { return arena_->zero_work_ps; }

  void apply_active_range_padded(const double* x0_pad, const double* x1_pad, const double* x2_pad,
                                 const double* xm_p, double* y, size_t abeg, size_t aend) const {
    apply_active_range_impl<true>(x0_pad, x1_pad, x2_pad, xm_p, y, abeg, aend);
  }

  void apply_zero_range_padded(const double* x0_pad, const double* x1_pad, const double* x2_pad,
                               const double* xm_p, double* y, size_t zbeg, size_t zend) const {
    apply_zero_range_impl<true>(x0_pad, x1_pad, x2_pad, xm_p, y, zbeg, zend);
  }

  void apply_slice_padded(const double* x0_pad, const double* x1_pad, const double* x2_pad,
                          const double* xm_p, double* y, int tid, int nthr) const {
    const OctantArena23& A = *arena_;
    const size_t n_act = A.active_rows_yz.size();
    const uint64_t tot_w = A.active_work_ps.empty() ? 0ULL : A.active_work_ps.back();
    const size_t abeg = (tid == 0) ? 0u : static_cast<size_t>(
        std::lower_bound(A.active_work_ps.begin(), A.active_work_ps.end(), (tot_w * uint64_t(tid)) / uint64_t(nthr)) - A.active_work_ps.begin());
    const size_t aend = (tid + 1 == nthr) ? n_act : static_cast<size_t>(
        std::lower_bound(A.active_work_ps.begin(), A.active_work_ps.end(), (tot_w * uint64_t(tid + 1)) / uint64_t(nthr)) - A.active_work_ps.begin());
    apply_active_range_impl<true>(x0_pad, x1_pad, x2_pad, xm_p, y, abeg, aend);

    const size_t n_z = A.zero_rows_yz.size();
    const uint64_t ztot = A.zero_work_ps.empty() ? 0ULL : A.zero_work_ps.back();
    const size_t zbeg = (tid == 0) ? 0u : static_cast<size_t>(
        std::lower_bound(A.zero_work_ps.begin(), A.zero_work_ps.end(), (ztot * uint64_t(tid)) / uint64_t(nthr)) - A.zero_work_ps.begin());
    const size_t zend = (tid + 1 == nthr) ? n_z : static_cast<size_t>(
        std::lower_bound(A.zero_work_ps.begin(), A.zero_work_ps.end(), (ztot * uint64_t(tid + 1)) / uint64_t(nthr)) - A.zero_work_ps.begin());
    apply_zero_range_impl<true>(x0_pad, x1_pad, x2_pad, xm_p, y, zbeg, zend);
  }

  void apply_slice(const double* x, double* y, int tid, int nthr) const {
    const OctantArena23& A = *arena_;
    const size_t n_act = A.active_rows_yz.size();
    const uint64_t tot_w = A.active_work_ps.empty() ? 0ULL : A.active_work_ps.back();
    const size_t abeg = (tid == 0) ? 0u : static_cast<size_t>(
        std::lower_bound(A.active_work_ps.begin(), A.active_work_ps.end(), (tot_w * uint64_t(tid)) / uint64_t(nthr)) - A.active_work_ps.begin());
    const size_t aend = (tid + 1 == nthr) ? n_act : static_cast<size_t>(
        std::lower_bound(A.active_work_ps.begin(), A.active_work_ps.end(), (tot_w * uint64_t(tid + 1)) / uint64_t(nthr)) - A.active_work_ps.begin());
    apply_active_range_impl<false>(x, x + ncoef_, x + 2u * ncoef_, x + 3u * ncoef_, y, abeg, aend);

    const size_t n_z = A.zero_rows_yz.size();
    const uint64_t ztot = A.zero_work_ps.empty() ? 0ULL : A.zero_work_ps.back();
    const size_t zbeg = (tid == 0) ? 0u : static_cast<size_t>(
        std::lower_bound(A.zero_work_ps.begin(), A.zero_work_ps.end(), (ztot * uint64_t(tid)) / uint64_t(nthr)) - A.zero_work_ps.begin());
    const size_t zend = (tid + 1 == nthr) ? n_z : static_cast<size_t>(
        std::lower_bound(A.zero_work_ps.begin(), A.zero_work_ps.end(), (ztot * uint64_t(tid + 1)) / uint64_t(nthr)) - A.zero_work_ps.begin());
    apply_zero_range_impl<false>(x, x + ncoef_, x + 2u * ncoef_, x + 3u * ncoef_, y, zbeg, zend);
  }

  void apply_imap_tail(const double* x, double* y) const {
    const double* xm = x + 3u * ncoef_;
    for (unsigned m = 0; m < nimap_; ++m) {
      double acc = 0.0;
      for (int a = 0; a < 3; ++a) {
        const double* xa = x + a * ncoef_;
        for (const auto& kv : cross_cols_[a][m]) acc += kv.second * xa[kv.first];
      }
      for (const auto& kv : imap_rows_[m]) {
        const double val = (kv.first == m) ? diag_val_[3u * ncoef_ + m] : kv.second;
        acc += val * xm[kv.first];
      }
      y[3u * ncoef_ + m] = acc;
    }
  }

  void apply_omp(const double* x, double* y) const {
    const size_t bs = static_cast<size_t>(ncoef_) + 32u;
    auto& pt = arena_->pad_tmp;
    if (pt.size() < 3u * bs) pt.assign(3u * bs, 0.0);
    double* p0 = pt.data();
    double* p1 = p0 + bs;
    double* p2 = p0 + 2u * bs;
    std::memset(p0, 0, 8u * sizeof(double)); std::memset(p0 + 8u + ncoef_, 0, 24u * sizeof(double));
    std::memset(p1, 0, 8u * sizeof(double)); std::memset(p1 + 8u + ncoef_, 0, 24u * sizeof(double));
    std::memset(p2, 0, 8u * sizeof(double)); std::memset(p2 + 8u + ncoef_, 0, 24u * sizeof(double));
    std::memcpy(p0 + 8u, x, static_cast<size_t>(ncoef_) * sizeof(double));
    std::memcpy(p1 + 8u, x + ncoef_, static_cast<size_t>(ncoef_) * sizeof(double));
    std::memcpy(p2 + 8u, x + 2u * ncoef_, static_cast<size_t>(ncoef_) * sizeof(double));

    #pragma omp parallel
    {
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
      if (tid == 0) apply_imap_tail(x, y);
      apply_slice_padded(p0, p1, p2, x + 3u * ncoef_, y, tid, nthr);
    }
  }

  void mul_vec_v24(const double* x, double* y) const { apply_omp(x, y); }

  NEWMAT::ReturnMatrix operator*(const NEWMAT::ColumnVector& x) const {
    NEWMAT::ColumnVector y(n_);
    apply_omp(x.Store(), y.Store());
    y.Release();
    return y;
  }

  unsigned int Nrows() const override { return static_cast<unsigned int>(n_); }
  unsigned int Ncols() const override { return static_cast<unsigned int>(n_); }
  unsigned int Nthreads() const override { return 1; }
  void SetNthreads(unsigned int) override {}
  unsigned int NZ() const override { return static_cast<unsigned int>(active_bytes_ / sizeof(double)); }
  void Clear() override { n_ = 0; diag_val_.clear(); }
  double Peek(unsigned int r, unsigned int c) const override {
    if (r == c && r >= 1 && r <= static_cast<unsigned>(n_)) return diag_val_[r - 1];
    throw std::runtime_error("SymBlockOctantSoAV24BFMatrix::Peek off-diagonal unsupported");
  }
  void Set(unsigned int r, unsigned int c, double val) override {
    if (r == c && r >= 1 && r <= static_cast<unsigned>(n_)) {
      const unsigned R = r - 1;
      diag_val_[R] = val;
      if (R < 3u * ncoef_) {
        const unsigned a = R / ncoef_;
        const unsigned sr = R % ncoef_;
        const int32_t pos = diag_off_[sr];
        if (pos >= 0) {
          if (a == 0) arena_->h00()[pos] = val;
          else if (a == 1) arena_->h11()[pos] = val;
          else arena_->h22()[pos] = val;
        }
      } else {
        const unsigned m = R - 3u * ncoef_;
        auto& row = imap_rows_[m];
        auto it = std::lower_bound(row.begin(), row.end(), m,
                                   [](const std::pair<unsigned, double>& kv, unsigned k) { return kv.first < k; });
        if (it != row.end() && it->first == m) it->second = val;
        else row.insert(it, {m, val});
      }
      return;
    }
    throw std::runtime_error("SymBlockOctantSoAV24BFMatrix::Set off-diagonal unsupported");
  }
  void Insert(unsigned int r, unsigned int c, double val) override { Set(r, c, val); }
  void AddTo(unsigned int r, unsigned int c, double val) override {
    if (r == c && r >= 1 && r <= static_cast<unsigned>(n_)) { Set(r, c, diag_val_[r - 1] + val); return; }
    throw std::runtime_error("SymBlockOctantSoAV24BFMatrix::AddTo off-diagonal unsupported");
  }
  NEWMAT::ReturnMatrix MulByVec(const NEWMAT::ColumnVector& v) const override { return (*this) * v; }
  NEWMAT::ReturnMatrix AsMatrix() const override { throw std::runtime_error("unsupported"); }
  void Print(const std::string) const override { throw std::runtime_error("unsupported"); }
  void SetMatrix(const NEWMAT::Matrix&) override { throw std::runtime_error("unsupported"); }
  void Resize(unsigned int, unsigned int) override { throw std::runtime_error("unsupported"); }
  std::shared_ptr<MISCMATHS::BFMatrix> Transpose() const override { throw std::runtime_error("unsupported"); }
  void HorConcat(const MISCMATHS::BFMatrix&, MISCMATHS::BFMatrix&) const override { throw std::runtime_error("unsupported"); }
  void HorConcat(const NEWMAT::Matrix&, MISCMATHS::BFMatrix&) const override { throw std::runtime_error("unsupported"); }
  void VertConcat(const MISCMATHS::BFMatrix&, MISCMATHS::BFMatrix&) const override { throw std::runtime_error("unsupported"); }
  void VertConcat(const NEWMAT::Matrix&, MISCMATHS::BFMatrix&) const override { throw std::runtime_error("unsupported"); }
  void HorConcat2MyRight(const MISCMATHS::BFMatrix&) override { throw std::runtime_error("unsupported"); }
  void HorConcat2MyRight(const NEWMAT::Matrix&) override { throw std::runtime_error("unsupported"); }
  void VertConcatBelowMe(const MISCMATHS::BFMatrix&) override { throw std::runtime_error("unsupported"); }
  void VertConcatBelowMe(const NEWMAT::Matrix&) override { throw std::runtime_error("unsupported"); }
  void MulMeByScalar(double) override { throw std::runtime_error("unsupported"); }
  void AddToMe(const MISCMATHS::BFMatrix&, double) override { throw std::runtime_error("unsupported"); }
  NEWMAT::ReturnMatrix SolveForx(const NEWMAT::ColumnVector&, MISCMATHS::MatrixType, double, int) const override {
    throw std::runtime_error("Use ordered_bf_solve");
  }
};

}  // namespace direct_hessian
