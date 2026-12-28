#pragma once
// Wave 7 Post-FNIRT AsVolume helper (`post_asvol_v24.hpp`), preserving v23 arithmetic:
// 1. Upgrades from 64-tap `direct_hessian::as_volume_3axis` to Wave 5 sparse 4-tap AVX-512
//    `asvol22::guarded_as_volume_3axis_direct_v22` writing DIRECTLY into `defvol.nsfbegin()`
//    (zero intermediate `outv[3]` allocation and zero memcpy!).
// 2. Adds single-read `fast_spline_coef_as_vol4d` directly from `read_orig_volume4D` so
//    `post_vbm_v23` reads `gm_to_template_warp.nii.gz` ONCE instead of 3 times!
//
//
// Env toggle: POST_V23_ASVOL=1 (default ON; set POST_V23_ASVOL=0 to fall back to stock).
#include "direct_sell_hessian.h"
#include "asvol_sparse4_v22.hpp"
#include "warpfns/fnirt_file_reader.h"
#include "newimage/newimageall.h"
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace post24 {

inline bool post_v23_asvol_enabled() {
  const char* env = std::getenv("POST_V23_ASVOL");
  return !(env && env[0] == '0');
}

// Single-read spline coefficient -> displacement volume4D (eliminates 2 redundant reads of warp_path
// inside FnirtFileReader::common_read + read_volume4D!).
// Matches FnirtFileReader::common_read + read_coef_file + FieldAsNewimageVolume4D bit-for-bit.
inline bool fast_spline_coef_as_vol4d(const NEWIMAGE::volume4D<float>& warp_orig,
                                      NEWIMAGE::volume4D<float>& defvol,
                                      NEWMAT::Matrix& affmat) {
  if (!post_v23_asvol_enabled()) return false;
  if (warp_orig.tsize() != 3 || warp_orig.intent_code() != FSL_CUBIC_SPLINE_COEFFICIENTS) {
    return false;
  }
  try {
    const NEWMAT::Matrix qform = warp_orig.qform_mat();
    std::vector<unsigned int> sz(3, 0u);
    std::vector<double> vxs(3, 0.0);
    for (int i = 0; i < 3; ++i) {
      const double qs = qform(i + 1, 4);
      const double vs = static_cast<double>(warp_orig.intent_param(i + 1));
      if (!std::isfinite(qs) || qs < 2.0 || qs > 2048.0 || !std::isfinite(vs) || !(vs > 0.0)) {
        return false;
      }
      sz[static_cast<size_t>(i)] = static_cast<unsigned int>(qs);
      vxs[static_cast<size_t>(i)] = vs;
    }
    const double xd = static_cast<double>(warp_orig.xdim()) + 0.5;
    const double yd = static_cast<double>(warp_orig.ydim()) + 0.5;
    const double zd = static_cast<double>(warp_orig.zdim()) + 0.5;
    if (!std::isfinite(xd) || !std::isfinite(yd) || !std::isfinite(zd) ||
        xd < 1.0 || yd < 1.0 || zd < 1.0 ||
        xd > 2048.0 || yd > 2048.0 || zd > 2048.0) {
      return false;
    }
    std::vector<unsigned int> ksp(3, 0u);
    ksp[0] = static_cast<unsigned int>(xd);
    ksp[1] = static_cast<unsigned int>(yd);
    ksp[2] = static_cast<unsigned int>(zd);

    std::vector<std::shared_ptr<BASISFIELD::basisfield>> fields(3);
    for (int i = 0; i < 3; ++i) {
      fields[static_cast<size_t>(i)] =
          std::make_shared<BASISFIELD::splinefield>(sz, vxs, ksp, 3u);
    }
    const unsigned int cx = fields[0]->CoefSz_x();
    const unsigned int cy = fields[0]->CoefSz_y();
    const unsigned int cz = fields[0]->CoefSz_z();
    if (cx != static_cast<unsigned int>(warp_orig.xsize()) ||
        cy != static_cast<unsigned int>(warp_orig.ysize()) ||
        cz != static_cast<unsigned int>(warp_orig.zsize())) {
      return false;
    }

    const size_t nc = static_cast<size_t>(cx) * static_cast<size_t>(cy) * static_cast<size_t>(cz);
    if (nc == 0u || nc > static_cast<size_t>(INT_MAX)) return false;
    const float* wp = warp_orig.fbegin();
    NEWMAT::ColumnVector subp[3];
    for (int t = 0; t < 3; ++t) {
      subp[t].ReSize(static_cast<int>(nc));
      double* dp = subp[t].Store();
      const float* src_t = wp + static_cast<size_t>(t) * nc;
      for (size_t idx = 0; idx < nc; ++idx) {
        dp[idx] = static_cast<double>(src_t[idx]);
      }
    }

    defvol.reinitialize(static_cast<int>(sz[0]), static_cast<int>(sz[1]), static_cast<int>(sz[2]), 3);
    defvol.setdims(static_cast<float>(vxs[0]), static_cast<float>(vxs[1]), static_cast<float>(vxs[2]), 1.0f);
    affmat = warp_orig.sform_mat();

    if (asvol22::guarded_as_volume_3axis_direct_v22(fields, subp, defvol.nsfbegin())) {
      return true;
    }

    // Fallback 1: 64-tap AVX-512 direct_hessian::as_volume_3axis
    NEWIMAGE::volume<float> outv[3];
    for (int i = 0; i < 3; ++i) {
      outv[i].reinitialize(static_cast<int>(sz[0]), static_cast<int>(sz[1]), static_cast<int>(sz[2]));
      outv[i].setdims(static_cast<float>(vxs[0]), static_cast<float>(vxs[1]), static_cast<float>(vxs[2]));
    }
    if (direct_hessian::as_volume_3axis(fields, subp, outv)) {
      const size_t nv = static_cast<size_t>(sz[0]) * sz[1] * sz[2];
      float* dst = defvol.nsfbegin();
      #pragma omp parallel for schedule(static)
      for (int i = 0; i < 3; ++i) {
        std::memcpy(dst + static_cast<size_t>(i) * nv, outv[i].fbegin(), nv * sizeof(float));
      }
      return true;
    }
  } catch (...) {
  }
  return false;
}

inline NEWIMAGE::volume4D<float> fast_field_as_vol4d(const NEWIMAGE::FnirtFileReader& reader) {
  if (!post_v23_asvol_enabled()) {
    return reader.FieldAsNewimageVolume4D();
  }
  if (reader.Type() == NEWIMAGE::FnirtSplineDispType) {
    try {
      std::vector<std::shared_ptr<BASISFIELD::basisfield>> fields(3);
      NEWMAT::ColumnVector subp[3];
      for (int i = 0; i < 3; ++i) {
        auto sp = std::make_shared<BASISFIELD::splinefield>(
            reader.FieldAsSplinefield(static_cast<unsigned>(i)));
        subp[i] = *(sp->GetCoef());
        fields[static_cast<size_t>(i)] = sp;
      }
      const auto fsz = reader.FieldSize();
      const auto vsz = reader.VoxelSize();
      NEWIMAGE::volume4D<float> vol(
          static_cast<int>(fsz[0]), static_cast<int>(fsz[1]), static_cast<int>(fsz[2]), 3);
      vol.setdims(static_cast<float>(vsz[0]), static_cast<float>(vsz[1]), static_cast<float>(vsz[2]), 1.0f);

      if (asvol22::guarded_as_volume_3axis_direct_v22(fields, subp, vol.nsfbegin())) {
        return vol;
      }

      NEWIMAGE::volume<float> outv[3];
      for (int i = 0; i < 3; ++i) {
        outv[i].reinitialize(static_cast<int>(fsz[0]), static_cast<int>(fsz[1]), static_cast<int>(fsz[2]));
        outv[i].setdims(static_cast<float>(vsz[0]), static_cast<float>(vsz[1]), static_cast<float>(vsz[2]));
      }
      if (direct_hessian::as_volume_3axis(fields, subp, outv)) {
        const size_t nv = static_cast<size_t>(fsz[0]) * fsz[1] * fsz[2];
        float* dst = vol.nsfbegin();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < 3; ++i) {
          std::memcpy(dst + static_cast<size_t>(i) * nv, outv[i].fbegin(), nv * sizeof(float));
        }
        return vol;
      }
    } catch (...) {
    }
  }
  return reader.FieldAsNewimageVolume4D();
}

}  // namespace post24
