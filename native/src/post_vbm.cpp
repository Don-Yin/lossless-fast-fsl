// Wave 7 Post-FNIRT VBM binary (`post_vbm_v24`).
// Preserves the Wave 6 kernels; adds a fused MSF/mask pass (POST_MSF_FUSE_V24=1).
// 1. Direct `/dev/shm` `mmap` raw-float32 NIfTI-1 reader (`POST_MMAP_READ=1`) for `brain_pve_1`,
//    `template_GM`, `gm_JAC_nl` with strict header/orientation validation & parallel OpenMP copy
//    (``).
// 2. Single read of `gm_to_template_warp.nii.gz` (`POST_SINGLE_WARP_READ=1`) + Wave 5 sparse 4-tap
//    AVX-512 `asvol22::guarded_as_volume_3axis_direct_v22` via `post_asvol_v23.hpp`!
// 3. Fixes the 4x serial `invol.backgroundval()` bug (`POST_FAST_BGVAL=1`): OpenMP border-face
//    strict zero-majority check (``), cached once!
// 4. Fuses `smooth_gaussian_exact_avx512` X/Y/Z into ONE `#pragma omp parallel` region with
//    uninitialized scratch buffers and contiguous `[m_first..m_last]` signed-zero exactness
//    (``).
// 5. Sequential 3-file write when `gzip_rw_v23.so` parallel RFC 1952 `libdeflate` (`CPU23_PAR_GZIP=1`)
//    is active so each file gets all 8 cores for 8-chunk compression with 100% stock FSL headers!
//
#include "post_asvol_v24.hpp"
#include "newimage/newimageall.h"
#include "warpfns/fnirt_file_reader.h"
#include "warpfns/warpfns.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace NEWIMAGE;
using namespace NEWMAT;

namespace {

inline uint32_t f32_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

inline bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return v && v[0] != '\0' && v[0] != '0';
}

inline bool env_default_on(const char* name) {
  const char* v = std::getenv(name);
  return !(v && v[0] == '0');
}

// ---------------------------------------------------------------------------
// 1. Direct `/dev/shm` `mmap` Raw-Float32 NIfTI-1 Reader
// ---------------------------------------------------------------------------
struct MmapGuard {
  void* ptr = nullptr;
  size_t len = 0;
  ~MmapGuard() {
    if (ptr && ptr != MAP_FAILED && len > 0) ::munmap(ptr, len);
  }
};

bool read_volume_shm_mmap_v23(volume<float>& target, const std::string& path) {
  if (!env_default_on("POST_MMAP_READ")) return false;
  const char* raw_dir = std::getenv("CPU18_RAW_DIR");
  if (!raw_dir || !*raw_dir) return false;
  std::string valid_path;
  try {
    valid_path = return_validimagefilename(path);
  } catch (...) {
    return false;
  }
  const size_t slash = valid_path.find_last_of('/');
  const std::string base = (slash == std::string::npos) ? valid_path : valid_path.substr(slash + 1);
  if (base.size() < 7 || base.compare(base.size() - 7, 7, ".nii.gz") != 0) return false;
  const std::string mpath = std::string(raw_dir) + "/" + base + ".raw";

  // Open raw first and validate `.meta` against BOTH source identity and opened raw dev:ino.
  struct stat src_st{};
  if (::stat(valid_path.c_str(), &src_st) != 0 || !S_ISREG(src_st.st_mode)) return false;

  const int fd = ::open(mpath.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 352) {
    ::close(fd);
    return false;
  }
  const std::string expected_meta =
      std::to_string(static_cast<uint64_t>(src_st.st_dev)) + ":" +
      std::to_string(static_cast<uint64_t>(src_st.st_ino)) + ":" +
      std::to_string(static_cast<uint64_t>(src_st.st_size)) + ":" +
      std::to_string(static_cast<int64_t>(src_st.st_mtim.tv_sec)) + ":" +
      std::to_string(static_cast<int64_t>(src_st.st_mtim.tv_nsec)) + ":" +
      std::to_string(static_cast<uint64_t>(st.st_dev)) + ":" +
      std::to_string(static_cast<uint64_t>(st.st_ino));
  FILE* mf = std::fopen((mpath + ".meta").c_str(), "rb");
  if (!mf) {
    ::close(fd);
    return false;
  }
  char got_meta[224]{};
  const size_t nmeta = std::fread(got_meta, 1, sizeof(got_meta) - 1, mf);
  std::fclose(mf);
  std::string got_str(got_meta, nmeta);
  while (!got_str.empty() && (got_str.back() == '\n' || got_str.back() == '\r')) got_str.pop_back();
  if (got_str != expected_meta) {
    ::close(fd);
    return false;
  }
  const size_t fsz = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return false;
  MmapGuard guard{mapped, fsz};

  const uint8_t* raw = static_cast<const uint8_t*>(mapped);
  auto rd_i32 = [&](size_t off) -> int32_t {
    int32_t v = 0; std::memcpy(&v, raw + off, 4); return v;
  };
  auto rd_i16 = [&](size_t off) -> int16_t {
    int16_t v = 0; std::memcpy(&v, raw + off, 2); return v;
  };
  auto rd_f32 = [&](size_t off) -> float {
    float v = 0.0f; std::memcpy(&v, raw + off, 4); return v;
  };

  if (rd_i32(0) != 348) return false;
  if (std::memcmp(raw + 344, "n+1\0", 4) != 0) return false;
  // Require zero NIfTI extensions so header properties match NiftiIO::loadHeader 100% identically!
  if (raw[348] != 0 || raw[349] != 0 || raw[350] != 0 || raw[351] != 0) return false;

  const int16_t ndim = rd_i16(40);
  const int16_t nx = rd_i16(42), ny = rd_i16(44), nz = rd_i16(46), nt = rd_i16(48);
  if ((ndim != 3 && !(ndim == 4 && nt <= 1)) || nx <= 0 || ny <= 0 || nz <= 0) return false;
  if (rd_i16(50) > 1 || rd_i16(52) > 1 || rd_i16(54) > 1) return false;
  if (rd_i16(70) != 16 || rd_i16(72) != 32) return false;  // DT_FLOAT, 32-bit

  const float vox_off_f = rd_f32(108);
  const float scl_slope = rd_f32(112);
  const float scl_inter = rd_f32(116);
  if (!std::isfinite(vox_off_f) || vox_off_f != 352.0f) return false;
  if (!std::isfinite(scl_slope) || !std::isfinite(scl_inter)) return false;
  const bool slope_ok = (scl_slope == 0.0f) || (scl_slope == 1.0f && scl_inter == 0.0f);
  if (!slope_ok) return false;

  const size_t nvox = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
  if (352ULL + nvox * sizeof(float) != fsz) return false;

  try {
    NiftiIO::NiftiHeader niihdr = NiftiIO::loadHeader(return_validimagefilename(path));
    if (niihdr.niftiVersion() != 1 || niihdr.wasWrongEndian || niihdr.datatype != NiftiIO::DT_FLOAT) {
      return false;
    }
    if (niihdr.dim[1] != nx || niihdr.dim[2] != ny || niihdr.dim[3] != nz || niihdr.dim[4] > 1) {
      return false;
    }
    const bool hdr_slope_ok =
        (niihdr.sclSlope == 0.0) || (niihdr.sclSlope == 1.0 && niihdr.sclInter == 0.0);
    if (!hdr_slope_ok) return false;

    std::unique_ptr<float[]> buf(new float[nvox]);
    target.reinitialize(nx, ny, nz, 1, buf.get(), true);
    buf.release();
    set_volume_properties(niihdr, target);
    // Delegate non-radiological / FSL_INCONSISTENT / FSL_ZERODET volumes to stock read_volume.
    if (!target.RadiologicalFile) {
      target.destroy();
      return false;
    }

    const float* src = reinterpret_cast<const float*>(raw + 352);
    float* dst = target.nsfbegin();
    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < nz; ++z) {
      const size_t zoff = static_cast<size_t>(z) * plane;
      std::memcpy(dst + zoff, src + zoff, plane * sizeof(float));
    }
    return true;
  } catch (...) {
    return false;
  }
}

// ---------------------------------------------------------------------------
// 2. OpenMP Border Zero-Majority Fast Background Value (computed AT MOST ONCE!)
// ---------------------------------------------------------------------------
float fast_backgroundval_v23(const volume<float>& vol) {
  if (!env_default_on("POST_FAST_BGVAL")) return vol.backgroundval();
  const int nx = vol.xsize(), ny = vol.ysize(), nz = vol.zsize();
  if (nx <= 2 || ny <= 2 || nz <= 2) return vol.backgroundval();

  const float* p = vol.fbegin();
  const int64_t plane = int64_t(nx) * ny;
  int64_t z_shell = 0;
  int64_t z_6face = 0;
  int64_t bad_cnt = 0;

  #pragma omp parallel for reduction(+:z_shell, z_6face, bad_cnt) schedule(static)
  for (int z = 0; z < nz; ++z) {
    const bool z_edge = (z == 0 || z == nz - 1);
    const float* zp = p + int64_t(z) * plane;
    if (z_edge) {
      for (int y = 0; y < ny; ++y) {
        const int y_e = (y == 0 || y == ny - 1) ? 1 : 0;
        const float* row = zp + int64_t(y) * nx;
        for (int x = 0; x < nx; ++x) {
          const int mult = 1 + y_e + ((x == 0 || x == nx - 1) ? 1 : 0);
          const float v = row[x];
          const uint32_t bits = f32_bits(v);
          if (bits == 0u) {
            ++z_shell;
            z_6face += mult;
          } else if (!std::isfinite(v) || v == 0.0f) {
            ++bad_cnt;
          }
        }
      }
    } else {
      // y == 0 and y == ny - 1 rows
      for (int y_side = 0; y_side < 2; ++y_side) {
        const int y = (y_side == 0) ? 0 : (ny - 1);
        const float* row = zp + int64_t(y) * nx;
        for (int x = 0; x < nx; ++x) {
          const int mult = 1 + ((x == 0 || x == nx - 1) ? 1 : 0);
          const float v = row[x];
          const uint32_t bits = f32_bits(v);
          if (bits == 0u) {
            ++z_shell;
            z_6face += mult;
          } else if (!std::isfinite(v) || v == 0.0f) {
            ++bad_cnt;
          }
        }
      }
      // Interior y rows: x == 0 and x == nx - 1
      for (int y = 1; y < ny - 1; ++y) {
        const float* row = zp + int64_t(y) * nx;
        const float v0 = row[0], v1 = row[nx - 1];
        if (f32_bits(v0) == 0u) { ++z_shell; ++z_6face; }
        else if (!std::isfinite(v0) || v0 == 0.0f) { ++bad_cnt; }
        if (f32_bits(v1) == 0u) { ++z_shell; ++z_6face; }
        else if (!std::isfinite(v1) || v1 == 0.0f) { ++bad_cnt; }
      }
    }
  }

  const int64_t total_shell = int64_t(nx) * ny * nz - int64_t(nx - 2) * (ny - 2) * (nz - 2);
  const int64_t total_6face = 2 * int64_t(nx) * ny + 2 * int64_t(nx) * nz + 2 * int64_t(ny) * nz;
  if (bad_cnt == 0 && z_shell * 2 > total_shell && z_6face * 2 > total_6face) {
    return 0.0f;
  }
  return vol.backgroundval();
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Fused Masked ApplyWarp (reuses cached bg_val — ZERO redundant backgroundval()!)
// ---------------------------------------------------------------------------
bool apply_warp_masked_singlepass_v23(volume<float>& invol,
                                      const Matrix& affmat,
                                      const volume4D<float>& defvol,
                                      volume<float>& regvol,
                                      float bg_val) {
  if (!env_default_on("POST_V22_SINGLEPASS") || !env_default_on("POST_V23_SINGLEPASS")) return false;

  const int ox = regvol.xsize(), oy = regvol.ysize(), oz = regvol.zsize();
  const int fx_sz = invol.xsize(), fy_sz = invol.ysize(), fz_sz = invol.zsize();
  if (invol.getinterpolationmethod() != NEWIMAGE::trilinear || invol.tsize() != 1) return false;
  if (fx_sz < 2 || fy_sz < 2 || fz_sz < 2) return false;
  if (defvol.xsize() != ox || defvol.ysize() != oy || defvol.zsize() != oz || defvol.tsize() != 3) return false;

  auto [iT, useiT] = RGT_UTILS::make_iT(defvol, regvol, nullptr);
  (void)iT;
  if (useiT) return false;

  const volume<float>::extrapparams fext_query;
  const NEWIMAGE::extrapolation orig_meth = fext_query.method(invol);
  const bool orig_xv = fext_query.xvalid(invol);
  const bool orig_yv = fext_query.yvalid(invol);
  const bool orig_zv = fext_query.zvalid(invol);
  const volume<float>::extrapparams fext_mask(orig_meth, orig_xv, orig_yv, orig_zv);

  invol.setpadvalue(bg_val);
  invol.setextrapolationmethod(NEWIMAGE::extraslice);
  const volume<float>::extrapparams fext_extra;

  bool invol_nonneg_finite = std::isfinite(bg_val) && (bg_val >= 0.0f) && !std::signbit(bg_val);
  if (invol_nonneg_finite) {
    const size_t inv_nv = static_cast<size_t>(int64_t(fx_sz) * fy_sz * fz_sz);
    const float* ip = invol.fbegin();
    int bad = 0;
    #pragma omp parallel for reduction(|:bad) schedule(static)
    for (size_t idx = 0; idx < inv_nv; ++idx) {
      const float v = ip[idx];
      if (!std::isfinite(v) || v < 0.0f || std::signbit(v)) bad = 1;
    }
    if (bad) invol_nonneg_finite = false;
  }
  const bool ext_invalid_all = (!orig_xv && !orig_yv && !orig_zv && orig_meth != NEWIMAGE::periodic);

  Matrix iA = affmat.i() * defvol[0].sampling_mat();
  Matrix iM = invol.sampling_mat().i();
  const float A11 = static_cast<float>(iA(1, 1)), A12 = static_cast<float>(iA(1, 2)),
              A13 = static_cast<float>(iA(1, 3)), A14 = static_cast<float>(iA(1, 4));
  const float A21 = static_cast<float>(iA(2, 1)), A22 = static_cast<float>(iA(2, 2)),
              A23 = static_cast<float>(iA(2, 3)), A24 = static_cast<float>(iA(2, 4));
  const float A31 = static_cast<float>(iA(3, 1)), A32 = static_cast<float>(iA(3, 2)),
              A33 = static_cast<float>(iA(3, 3)), A34 = static_cast<float>(iA(3, 4));
  const float M11 = static_cast<float>(iM(1, 1)), M12 = static_cast<float>(iM(1, 2)),
              M13 = static_cast<float>(iM(1, 3)), M14 = static_cast<float>(iM(1, 4));
  const float M21 = static_cast<float>(iM(2, 1)), M22 = static_cast<float>(iM(2, 2)),
              M23 = static_cast<float>(iM(2, 3)), M24 = static_cast<float>(iM(2, 4));
  const float M31 = static_cast<float>(iM(3, 1)), M32 = static_cast<float>(iM(3, 2)),
              M33 = static_cast<float>(iM(3, 3)), M34 = static_cast<float>(iM(3, 4));

  const float* fp = invol.fbegin();
  const float* dp = defvol.fbegin();
  float* op = regvol.nsfbegin();

  const int64_t fplane = int64_t(fx_sz) * fy_sz;
  const size_t plane = size_t(ox) * oy;
  const size_t vol3 = plane * oz;
  const float fx_lim = static_cast<float>(fx_sz - 1);
  const float fy_lim = static_cast<float>(fy_sz - 1);
  const float fz_lim = static_cast<float>(fz_sz - 1);
  const float ex_lo = -1e-6f;
  const float ex_hi_x = fx_lim + 1e-6f;
  const float ex_hi_y = fy_lim + 1e-6f;
  const float ex_hi_z = fz_lim + 1e-6f;

  auto scalar_trilinear_int = [&](float xx0, float xx1, float xx2) -> float {
    const float flx = std::floor(xx0), fly = std::floor(xx1), flz = std::floor(xx2);
    const int ix = static_cast<int>(flx), iy = static_cast<int>(fly), iz = static_cast<int>(flz);
    const float dx = xx0 - flx, dy = xx1 - fly, dz = xx2 - flz;
    const float* q0 = fp + int64_t(iz) * fplane + int64_t(iy) * fx_sz + ix;
    const float* q1 = q0 + fplane;
    const float t1 = (q0[1] - q0[0]) * dx + q0[0];
    const float t2 = (q1[1] - q1[0]) * dx + q1[0];
    const float t3 = (q0[fx_sz + 1] - q0[fx_sz]) * dx + q0[fx_sz];
    const float t4 = (q1[fx_sz + 1] - q1[fx_sz]) * dx + q1[fx_sz];
    const float t5 = (t3 - t1) * dy + t1;
    const float t6 = (t4 - t2) * dy + t2;
    return (t6 - t5) * dz + t5;
  };

  #pragma omp parallel
  {
    auto local_fext_mask = fext_mask;
    auto local_fext_extra = fext_extra;

#if defined(__AVX512F__) || defined(__AVX2__)
    const __m256 v_a11 = _mm256_set1_ps(A11), v_a21 = _mm256_set1_ps(A21), v_a31 = _mm256_set1_ps(A31);
    const __m256 v_m11 = _mm256_set1_ps(M11), v_m12 = _mm256_set1_ps(M12), v_m13 = _mm256_set1_ps(M13), v_m14 = _mm256_set1_ps(M14);
    const __m256 v_m21 = _mm256_set1_ps(M21), v_m22 = _mm256_set1_ps(M22), v_m23 = _mm256_set1_ps(M23), v_m24 = _mm256_set1_ps(M24);
    const __m256 v_m31 = _mm256_set1_ps(M31), v_m32 = _mm256_set1_ps(M32), v_m33 = _mm256_set1_ps(M33), v_m34 = _mm256_set1_ps(M34);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_fxlim = _mm256_set1_ps(fx_lim), v_fylim = _mm256_set1_ps(fy_lim), v_fzlim = _mm256_set1_ps(fz_lim);
    const __m256 v_exlo = _mm256_set1_ps(ex_lo);
    const __m256 v_exhix = _mm256_set1_ps(ex_hi_x), v_exhiy = _mm256_set1_ps(ex_hi_y), v_exhiz = _mm256_set1_ps(ex_hi_z);
    const __m256 v_step07 = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
#endif

    #pragma omp for collapse(2) schedule(static)
    for (int k = 0; k < oz; ++k) {
      for (int j = 0; j < oy; ++j) {
        const size_t row_off = size_t(k) * plane + size_t(j) * ox;
        const float* d0 = dp + row_off;
        const float* d1 = dp + vol3 + row_off;
        const float* d2 = dp + 2 * vol3 + row_off;
        float* orow = op + row_off;
        int i = 0;

#if defined(__AVX512F__) || defined(__AVX2__)
        const __m256 v_ja12 = _mm256_set1_ps(j * A12), v_ka13 = _mm256_set1_ps(k * A13), v_a14 = _mm256_set1_ps(A14);
        const __m256 v_ja22 = _mm256_set1_ps(j * A22), v_ka23 = _mm256_set1_ps(k * A23), v_a24 = _mm256_set1_ps(A24);
        const __m256 v_ja32 = _mm256_set1_ps(j * A32), v_ka33 = _mm256_set1_ps(k * A33), v_a34 = _mm256_set1_ps(A34);

        for (; i + 8 <= ox; i += 8) {
          const __m256 vi = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(i)), v_step07);
          __m256 vx0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vi, v_a11), v_ja12), v_ka13), v_a14);
          __m256 vx1 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vi, v_a21), v_ja22), v_ka23), v_a24);
          __m256 vx2 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vi, v_a31), v_ja32), v_ka33), v_a34);
          vx0 = _mm256_add_ps(vx0, _mm256_loadu_ps(d0 + i));
          vx1 = _mm256_add_ps(vx1, _mm256_loadu_ps(d1 + i));
          vx2 = _mm256_add_ps(vx2, _mm256_loadu_ps(d2 + i));
          const __m256 vxx0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vx0, v_m11), _mm256_mul_ps(vx1, v_m12)), _mm256_mul_ps(vx2, v_m13)), v_m14);
          const __m256 vxx1 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vx0, v_m21), _mm256_mul_ps(vx1, v_m22)), _mm256_mul_ps(vx2, v_m23)), v_m24);
          const __m256 vxx2 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vx0, v_m31), _mm256_mul_ps(vx1, v_m32)), _mm256_mul_ps(vx2, v_m33)), v_m34);

          const __m256 in_x = _mm256_and_ps(_mm256_cmp_ps(vxx0, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(vxx0, v_fxlim, _CMP_LT_OQ));
          const __m256 in_y = _mm256_and_ps(_mm256_cmp_ps(vxx1, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(vxx1, v_fylim, _CMP_LT_OQ));
          const __m256 in_z = _mm256_and_ps(_mm256_cmp_ps(vxx2, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(vxx2, v_fzlim, _CMP_LT_OQ));
          const int in_mask = _mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(in_x, in_y), in_z));

          if (in_mask == 0xFF) {
            const __m256 vflx = _mm256_floor_ps(vxx0), vfly = _mm256_floor_ps(vxx1), vflz = _mm256_floor_ps(vxx2);
            const __m256i vix = _mm256_cvttps_epi32(vflx), viy = _mm256_cvttps_epi32(vfly), viz = _mm256_cvttps_epi32(vflz);
            alignas(32) int ixa[8], iya[8], iza[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(ixa), vix);
            _mm256_store_si256(reinterpret_cast<__m256i*>(iya), viy);
            _mm256_store_si256(reinterpret_cast<__m256i*>(iza), viz);
            alignas(32) float a000[8], a001[8], a010[8], a011[8], a100[8], a101[8], a110[8], a111[8];
            for (int l = 0; l < 8; ++l) {
              const float* q0 = fp + int64_t(iza[l]) * fplane + int64_t(iya[l]) * fx_sz + ixa[l];
              const float* q1 = q0 + fplane;
              a000[l] = q0[0];      a100[l] = q0[1];
              a010[l] = q0[fx_sz];  a110[l] = q0[fx_sz + 1];
              a001[l] = q1[0];      a101[l] = q1[1];
              a011[l] = q1[fx_sz];  a111[l] = q1[fx_sz + 1];
            }
            const __m256 vdx = _mm256_sub_ps(vxx0, vflx), vdy = _mm256_sub_ps(vxx1, vfly), vdz = _mm256_sub_ps(vxx2, vflz);
            const __m256 v000 = _mm256_load_ps(a000), v001 = _mm256_load_ps(a001);
            const __m256 v010 = _mm256_load_ps(a010), v011 = _mm256_load_ps(a011);
            const __m256 v100 = _mm256_load_ps(a100), v101 = _mm256_load_ps(a101);
            const __m256 v110 = _mm256_load_ps(a110), v111 = _mm256_load_ps(a111);
            const __m256 t1 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(v100, v000), vdx), v000);
            const __m256 t2 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(v101, v001), vdx), v001);
            const __m256 t3 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(v110, v010), vdx), v010);
            const __m256 t4 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(v111, v011), vdx), v011);
            const __m256 t5 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(t3, t1), vdy), t1);
            const __m256 t6 = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(t4, t2), vdy), t2);
            const __m256 vr = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(t6, t5), vdz), t5);
            _mm256_storeu_ps(orow + i, vr);
            continue;
          }

          int ext_mask = 0;
          if (invol_nonneg_finite && ext_invalid_all) {
            const __m256 ox_m = _mm256_or_ps(_mm256_cmp_ps(vxx0, v_exlo, _CMP_LT_OQ), _mm256_cmp_ps(vxx0, v_exhix, _CMP_GT_OQ));
            const __m256 oy_m = _mm256_or_ps(_mm256_cmp_ps(vxx1, v_exlo, _CMP_LT_OQ), _mm256_cmp_ps(vxx1, v_exhiy, _CMP_GT_OQ));
            const __m256 oz_m = _mm256_or_ps(_mm256_cmp_ps(vxx2, v_exlo, _CMP_LT_OQ), _mm256_cmp_ps(vxx2, v_exhiz, _CMP_GT_OQ));
            ext_mask = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(ox_m, oy_m), oz_m));
            if (ext_mask == 0xFF) {
              _mm256_storeu_ps(orow + i, v_zero);
              continue;
            }
          }

          alignas(32) float xx0a[8], xx1a[8], xx2a[8];
          _mm256_store_ps(xx0a, vxx0);
          _mm256_store_ps(xx1a, vxx1);
          _mm256_store_ps(xx2a, vxx2);
          for (int l = 0; l < 8; ++l) {
            if (in_mask & (1 << l)) {
              orow[i + l] = scalar_trilinear_int(xx0a[l], xx1a[l], xx2a[l]);
            } else if (ext_mask & (1 << l)) {
              orow[i + l] = 0.0f;
            } else {
              const char vflag = static_cast<char>(invol.valid(xx0a[l], xx1a[l], xx2a[l], 1e-8, local_fext_mask));
              if (vflag == 0 && invol_nonneg_finite) {
                orow[i + l] = 0.0f;
              } else {
                const float val = invol.interpolate(xx0a[l], xx1a[l], xx2a[l], local_fext_extra);
                orow[i + l] = val * static_cast<float>(vflag);
              }
            }
          }
        }
#endif

        for (; i < ox; ++i) {
          const float x0 = i * A11 + j * A12 + k * A13 + A14 + d0[i];
          const float x1 = i * A21 + j * A22 + k * A23 + A24 + d1[i];
          const float x2 = i * A31 + j * A32 + k * A33 + A34 + d2[i];
          const float xx0 = x0 * M11 + x1 * M12 + x2 * M13 + M14;
          const float xx1 = x0 * M21 + x1 * M22 + x2 * M23 + M24;
          const float xx2 = x0 * M31 + x1 * M32 + x2 * M33 + M34;
          if (xx0 >= 0.0f && xx0 < fx_lim && xx1 >= 0.0f && xx1 < fy_lim && xx2 >= 0.0f && xx2 < fz_lim) {
            orow[i] = scalar_trilinear_int(xx0, xx1, xx2);
          } else {
            const char vflag = static_cast<char>(invol.valid(xx0, xx1, xx2, 1e-8, local_fext_mask));
            if (vflag == 0 && invol_nonneg_finite) {
              orow[i] = 0.0f;
            } else {
              const float val = invol.interpolate(xx0, xx1, xx2, local_fext_extra);
              orow[i] = val * static_cast<float>(vflag);
            }
          }
        }
      }
    }
  }

  std::vector<int> defdir = {0, 1, 2};
  volume4D<float> empty_deriv;
  RGT_UTILS::set_sqform(invol, defvol, defdir, iA, nullptr, nullptr, regvol, empty_deriv);
  return true;
}

// ---------------------------------------------------------------------------
// 4. Single-OMP-Region Fused AVX-512 8mm Gaussian Smoothing (X -> Y -> Z)
//    with contiguous [m_first .. m_last] signed-zero exactness!
// ---------------------------------------------------------------------------
static inline void build_1d_norms(const double* ker, int klen, int extent,
                                  std::vector<float>& norms, std::vector<uint8_t>& do_div,
                                  bool& kfin_out) {
  const int mid = (klen - 1) / 2;
  norms.assign(static_cast<size_t>(extent), 0.0f);
  do_div.assign(static_cast<size_t>(extent), 0u);
  for (int p = 0; p < extent; ++p) {
    float nrm = 0.0f;
    const int p3 = p - mid;
    for (int m = 0; m < klen; ++m) {
      const int p2 = p3 + m;
      if (p2 >= 0 && p2 < extent) nrm = static_cast<float>(double(nrm) + ker[m]);
    }
    norms[static_cast<size_t>(p)] = nrm;
    do_div[static_cast<size_t>(p)] = (std::fabs(double(nrm)) > 1e-12) ? 1u : 0u;
  }
  kfin_out = true;
  for (int m = 0; m < klen; ++m) {
    if (!std::isfinite(ker[m]) || ker[m] < 0.0 || std::signbit(ker[m])) {
      kfin_out = false;
      break;
    }
  }
}

static inline void run_yz_row_avx512(
    const float* src, float* drow, const double* ker, int klen, int mid,
    int nx, int ny, int nz, bool is_z, int y, int z,
    const std::vector<uint8_t>& in_row_nz, uint8_t* out_row_nz_ptr,
    bool kfin, float nrm, bool use_div,
    std::vector<const float*>& rptrs, std::vector<double>& rks) {
  const int extent = is_z ? nz : ny;
  const int p = is_z ? z : y;
  const int64_t plane = int64_t(nx) * ny;
  const int p3 = p - mid;
  const int m_lo = std::max(0, -p3);
  const int m_hi = std::min(klen, extent - p3);

  int m_first = m_hi, m_last = m_lo - 1;
  if (!kfin) {
    m_first = m_lo;
    m_last = m_hi - 1;
  } else {
    for (int m = m_lo; m < m_hi; ++m) {
      const int p2 = p3 + m;
      const int64_t ridx = is_z ? (int64_t(p2) * ny + y) : (int64_t(z) * ny + p2);
      if (in_row_nz[static_cast<size_t>(ridx)]) {
        if (m_first == m_hi) m_first = m;
        m_last = m;
      }
    }
  }
  if (m_first > m_last) {
    std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
    if (out_row_nz_ptr) *out_row_nz_ptr = 0u;
    return;
  }
  rptrs.clear();
  rks.clear();
  for (int m = m_first; m <= m_last; ++m) {
    const int p2 = p3 + m;
    const int64_t off = is_z ? (int64_t(p2) * plane + int64_t(y) * nx)
                             : (int64_t(z) * plane + int64_t(p2) * nx);
    rptrs.push_back(src + off);
    rks.push_back(ker[m]);
  }
  const bool skipped_any = (m_last + 1 < m_hi);
  const int ntaps = static_cast<int>(rptrs.size());
  const float* const* pp = rptrs.data();
  const double* pk = rks.data();

  int x = 0;
#if defined(__AVX512F__)
  const __m512d v_poszero = _mm512_setzero_pd();
  const __m256 v_nrm = _mm256_set1_ps(nrm);
  for (; x + 8 <= nx; x += 8) {
    __m512d vval = _mm512_setzero_pd();
    for (int t = 0; t < ntaps; ++t) {
      const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(pp[t] + x));
      const __m512d vk = _mm512_set1_pd(pk[t]);
      const __m512d vsum = _mm512_add_pd(vval, _mm512_mul_pd(vs, vk));
      vval = _mm512_cvtps_pd(_mm512_cvtpd_ps(vsum));
    }
    if (skipped_any) vval = _mm512_add_pd(vval, v_poszero);
    __m256 vf = _mm512_cvtpd_ps(vval);
    if (use_div) vf = _mm256_div_ps(vf, v_nrm);
    _mm256_storeu_ps(drow + x, vf);
  }
#endif
  for (; x < nx; ++x) {
    float val = 0.0f;
    for (int t = 0; t < ntaps; ++t) {
      val = static_cast<float>(double(val) + double(pp[t][x]) * pk[t]);
    }
    if (skipped_any) val = static_cast<float>(double(val) + 0.0);
    drow[x] = use_div ? (val / nrm) : val;
  }

  if (out_row_nz_ptr) {
    uint32_t or_out = 0u;
    for (int i = 0; i < nx; ++i) or_out |= f32_bits(drow[i]);
    *out_row_nz_ptr = (or_out != 0u) ? 1u : 0u;
  }
}

volume<float> smooth_gaussian_exact_avx512_v23(const volume<float>& src, double sigma_mm) {
  const int nx = src.xsize(), ny = src.ysize(), nz = src.zsize();
  volume<float> ker3d = gaussian_kernel3D(static_cast<float>(sigma_mm), src.xdim(), src.ydim(), src.zdim());
  const int kx_n = ker3d.xsize(), ky_n = ker3d.ysize(), kz_n = ker3d.zsize();
  std::vector<double> kx(static_cast<size_t>(kx_n));
  std::vector<double> ky(static_cast<size_t>(ky_n));
  std::vector<double> kz(static_cast<size_t>(kz_n));
  for (int n = 0; n < kx_n; ++n) kx[static_cast<size_t>(n)] = ker3d(n, ky_n / 2, kz_n / 2);
  for (int n = 0; n < ky_n; ++n) ky[static_cast<size_t>(n)] = ker3d(kx_n / 2, n, kz_n / 2);
  for (int n = 0; n < kz_n; ++n) kz[static_cast<size_t>(n)] = ker3d(kx_n / 2, ky_n / 2, n);

  std::vector<float> norms_x, norms_y, norms_z;
  std::vector<uint8_t> div_x, div_y, div_z;
  bool kfin_x = false, kfin_y = false, kfin_z = false;
  build_1d_norms(kx.data(), kx_n, nx, norms_x, div_x, kfin_x);
  build_1d_norms(ky.data(), ky_n, ny, norms_y, div_y, kfin_y);
  build_1d_norms(kz.data(), kz_n, nz, norms_z, div_z, kfin_z);

  const int midx = (kx_n - 1) / 2, midy = (ky_n - 1) / 2, midz = (kz_n - 1) / 2;
  const int x_int_lo = std::min(nx, midx);
  const int x_int_hi = std::max(x_int_lo, nx - (kx_n - 1 - midx));
  const int64_t plane = int64_t(nx) * ny;
  const size_t nv = static_cast<size_t>(plane * nz);
  const size_t n_rows = static_cast<size_t>(int64_t(ny) * nz);

  volume<float> dst(nx, ny, nz);
  dst.copyproperties(src);
  // Uninitialized scratch buffers avoid 2x serial zero-fill page-fault overhead!
  std::unique_ptr<float[]> buf_a(new float[nv]);
  std::unique_ptr<float[]> buf_b(new float[nv]);
  std::vector<uint8_t> nz_x(n_rows, 0u);
  std::vector<uint8_t> nz_y(n_rows, 0u);

  const float* src_p = src.fbegin();
  float* a_p = buf_a.get();
  float* b_p = buf_b.get();
  float* dst_p = dst.nsfbegin();
  const int max_k = std::max(ky_n, kz_n);

  // Single fused `#pragma omp parallel` region across X -> Y -> Z!
  #pragma omp parallel
  {
    std::vector<const float*> rptrs;
    std::vector<double> rks;
    rptrs.reserve(static_cast<size_t>(max_k));
    rks.reserve(static_cast<size_t>(max_k));

    // Pass 0: X-axis (src_p -> a_p, nz_x)
    #pragma omp for collapse(2) schedule(dynamic, 8)
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        const int64_t row_idx = int64_t(z) * ny + y;
        const float* srow = src_p + z * plane + int64_t(y) * nx;
        float* drow = a_p + z * plane + int64_t(y) * nx;

        if (kfin_x) {
          uint32_t any_nz = 0u;
          for (int x = 0; x < nx; ++x) any_nz |= f32_bits(srow[x]);
          if (any_nz == 0u) {
            std::memset(drow, 0, static_cast<size_t>(nx) * sizeof(float));
            nz_x[static_cast<size_t>(row_idx)] = 0u;
            continue;
          }
        }

        for (int x = 0; x < x_int_lo; ++x) {
          float val = 0.0f;
          const int x3 = x - midx;
          const int m_lo = std::max(0, -x3);
          const int m_hi = std::min(kx_n, nx - x3);
          for (int m = m_lo; m < m_hi; ++m) {
            val = static_cast<float>(double(val) + double(srow[x3 + m]) * kx[static_cast<size_t>(m)]);
          }
          drow[x] = div_x[static_cast<size_t>(x)] ? (val / norms_x[static_cast<size_t>(x)]) : val;
        }

        int x = x_int_lo;
#if defined(__AVX512F__)
        const float int_norm = (x_int_lo < x_int_hi) ? norms_x[static_cast<size_t>(x_int_lo)] : 1.0f;
        const bool int_div = (x_int_lo < x_int_hi) && (div_x[static_cast<size_t>(x_int_lo)] != 0u);
        const __m256 v_norm = _mm256_set1_ps(int_norm);
        for (; x + 8 <= x_int_hi; x += 8) {
          __m512d vval = _mm512_setzero_pd();
          const float* base = srow + (x - midx);
          for (int m = 0; m < kx_n; ++m) {
            const __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(base + m));
            const __m512d vk = _mm512_set1_pd(kx[static_cast<size_t>(m)]);
            const __m512d vsum = _mm512_add_pd(vval, _mm512_mul_pd(vs, vk));
            vval = _mm512_cvtps_pd(_mm512_cvtpd_ps(vsum));
          }
          __m256 vf = _mm512_cvtpd_ps(vval);
          if (int_div) vf = _mm256_div_ps(vf, v_norm);
          _mm256_storeu_ps(drow + x, vf);
        }
#endif
        for (; x < x_int_hi; ++x) {
          float val = 0.0f;
          const float* base = srow + (x - midx);
          for (int m = 0; m < kx_n; ++m) {
            val = static_cast<float>(double(val) + double(base[m]) * kx[static_cast<size_t>(m)]);
          }
          drow[x] = div_x[static_cast<size_t>(x)] ? (val / norms_x[static_cast<size_t>(x)]) : val;
        }

        for (; x < nx; ++x) {
          float val = 0.0f;
          const int x3 = x - midx;
          const int m_lo = std::max(0, -x3);
          const int m_hi = std::min(kx_n, nx - x3);
          for (int m = m_lo; m < m_hi; ++m) {
            val = static_cast<float>(double(val) + double(srow[x3 + m]) * kx[static_cast<size_t>(m)]);
          }
          drow[x] = div_x[static_cast<size_t>(x)] ? (val / norms_x[static_cast<size_t>(x)]) : val;
        }

        uint32_t or_out = 0u;
        for (int i = 0; i < nx; ++i) or_out |= f32_bits(drow[i]);
        nz_x[static_cast<size_t>(row_idx)] = (or_out != 0u) ? 1u : 0u;
      }
    }

    // Pass 1: Y-axis (a_p -> b_p, nz_y)
    #pragma omp for collapse(2) schedule(dynamic, 8)
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        const size_t row_idx = static_cast<size_t>(int64_t(z) * ny + y);
        float* drow = b_p + z * plane + int64_t(y) * nx;
        run_yz_row_avx512(a_p, drow, ky.data(), ky_n, midy, nx, ny, nz, false, y, z,
                          nz_x, &nz_y[row_idx], kfin_y,
                          norms_y[static_cast<size_t>(y)], div_y[static_cast<size_t>(y)] != 0u,
                          rptrs, rks);
      }
    }

    // Pass 2: Z-axis (b_p -> dst_p)
    #pragma omp for collapse(2) schedule(dynamic, 8)
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        float* drow = dst_p + z * plane + int64_t(y) * nx;
        run_yz_row_avx512(b_p, drow, kz.data(), kz_n, midz, nx, ny, nz, true, y, z,
                          nz_y, nullptr, kfin_z,
                          norms_z[static_cast<size_t>(z)], div_z[static_cast<size_t>(z)] != 0u,
                          rptrs, rks);
      }
    }
  }

  dst.setDisplayMaximumMinimum(0, 0);
  return dst;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 10) {
    std::cerr << "Usage: post_vbm_v24 <gm_pve> <ref> <warp> <jac> <sigma> <out_reg> <out_msf> <out_mod> <out_s8> [profile.json]\n";
    return 2;
  }
  const std::string gm_path = argv[1];
  const std::string ref_path = argv[2];
  const std::string warp_path = argv[3];
  const std::string jac_path = argv[4];
  const double sigma = std::atof(argv[5]);
  const std::string reg_path = argv[6];
  const std::string msf_path = argv[7];
  const std::string mod_path = argv[8];
  const std::string s8_path = argv[9];
  const std::string prof_path = (argc >= 11) ? argv[10] : "";

  const auto t_start = std::chrono::steady_clock::now();

  // 1. Direct /dev/shm mmap parallel reads + single-read warp + sparse-4 AVX-512 AsVolume!
  volume<float> invol, refvol, jacvol;
  volume4D<float> warp_orig, warp4d_rad;
  volume4D<float> defvol;
  Matrix affmat(4, 4);
  const volume4D<float>* warp4d_ptr = nullptr;

  const auto t_read0 = std::chrono::steady_clock::now();
  const bool got_in = read_volume_shm_mmap_v23(invol, gm_path);
  const bool got_ref = read_volume_shm_mmap_v23(refvol, ref_path);
  const bool got_jac = read_volume_shm_mmap_v23(jacvol, jac_path);

  const bool single_warp = env_default_on("POST_SINGLE_WARP_READ");
  if (!got_in || !got_ref || !got_jac) {
    #pragma omp parallel sections
    {
      #pragma omp section
      { if (!got_in) read_volume(invol, gm_path); }
      #pragma omp section
      { if (!got_ref) read_volume(refvol, ref_path); }
      #pragma omp section
      { if (!got_jac) read_volume(jacvol, jac_path); }
      #pragma omp section
      { if (single_warp) read_orig_volume4D(warp_orig, warp_path); }
    }
  } else if (single_warp) {
    read_orig_volume4D(warp_orig, warp_path);
  }

  bool warp_fast_ok = false;
  if (single_warp) {
    warp_fast_ok = post24::fast_spline_coef_as_vol4d(warp_orig, defvol, affmat);
    if (warp_fast_ok) {
      if (warp_orig.RadiologicalFile) {
        warp4d_ptr = &warp_orig;
      } else {
        warp4d_rad = warp_orig;
        warp4d_rad.makeradiological();
        warp4d_ptr = &warp4d_rad;
      }
    }
  }
  if (!warp_fast_ok) {
    FnirtFileReader fnirtfile;
    read_volume4D(warp4d_rad, warp_path);
    fnirtfile.Read(warp_path, UnknownWarps, false);
    defvol = post24::fast_field_as_vol4d(fnirtfile);
    affmat = fnirtfile.AffineMat();
    warp4d_ptr = &warp4d_rad;
  }
  const auto t_read1 = std::chrono::steady_clock::now();

  // 2. Single-pass fused masked applywarp with cached O(1) border-majority bg_val!
  const auto t_aw0 = std::chrono::steady_clock::now();
  const float bg_val = fast_backgroundval_v23(invol);
  invol.setinterpolationmethod(trilinear);
  volume<float> regvol(refvol);
  const size_t nv = static_cast<size_t>(int64_t(regvol.xsize()) * regvol.ysize() * regvol.zsize());
  if (!apply_warp_masked_singlepass_v23(invol, affmat, defvol, regvol, bg_val)) {
    Matrix eye4 = IdentityMatrix(4);
    volume<float> tmpvol(refvol);
    volume<char> charmask(refvol.xsize(), refvol.ysize(), refvol.zsize());
    apply_warp(invol, affmat, defvol, eye4, eye4, tmpvol, charmask);
    invol.setpadvalue(bg_val);
    invol.setextrapolationmethod(extraslice);
    apply_warp(invol, affmat, defvol, eye4, eye4, regvol);
    float* reg_p_fb = regvol.nsfbegin();
    const char* cm_p = charmask.fbegin();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nv; ++i) {
      reg_p_fb[i] *= static_cast<float>(cm_p[i]);
    }
  }
  float* reg_p = regvol.nsfbegin();
  regvol.setDisplayMaximumMinimum(0, 0);
  regvol.settdim(invol.tdim());
  const auto t_aw1 = std::chrono::steady_clock::now();

  // 3. Exact .msf in memory (`fslmaths warp -sqr -Tmean tmp` + `fslstats tmp -M -P 50`).
  const auto t_msf0 = std::chrono::steady_clock::now();
  const volume4D<float>& warp4d = *warp4d_ptr;
  const int wx = warp4d.xsize(), wy = warp4d.ysize(), wz = warp4d.zsize(), wt = warp4d.tsize();
  volume<float> msf_tmp(wx, wy, wz);
  msf_tmp.copyproperties(warp4d[0]);
  const size_t wnv = static_cast<size_t>(int64_t(wx) * wy * wz);
  float* mp = msf_tmp.nsfbegin();
  const float* wp0 = warp4d.fbegin();
  auto mean_sq = [&](size_t i) -> float {
    double s = 0.0;
    for (int t = 0; t < wt; ++t) {
      const float v = wp0[size_t(t) * wnv + i];
      const float sq = v * v;
      s += static_cast<double>(sq);
    }
    return (wt > 0) ? static_cast<float>(s / static_cast<double>(wt)) : 0.0f;
  };
  volume<float> masknz(wx, wy, wz);
  masknz.copyproperties(msf_tmp);
  float* mzp = masknz.nsfbegin();
  if (env_default_on("POST_MSF_FUSE_V24")) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < wnv; ++i) {
      const float ms = mean_sq(i);
      mp[i] = ms;
      mzp[i] = (ms != 0.0f) ? 1.0f : 0.0f;
    }
  } else {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < wnv; ++i) mp[i] = mean_sq(i);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < wnv; ++i) mzp[i] = (mp[i] != 0.0f) ? 1.0f : 0.0f;
  }
  const double msf_M = msf_tmp.mean(masknz);
  const double msf_P50 = msf_tmp.percentile(0.5f, masknz);
  {
    std::ofstream mf(msf_path);
    mf.setf(std::ios::dec);
    mf.setf(std::ios::fixed, std::ios::floatfield);
    mf.setf(std::ios::left, std::ios::adjustfield);
    mf.precision(6);
    mf << msf_M << " " << msf_P50 << " \n";
    mf.flush();
    mf.close();
    if (!mf) {
      std::cerr << "post_vbm_v24: failed to write " << msf_path << "\n";
      return 4;
    }
  }
  const auto t_msf1 = std::chrono::steady_clock::now();

  // 4. Exact in-memory modulation (`fslmaths reg -mul jac mod -odt float`) with strict bounds check.
  const auto t_mod0 = std::chrono::steady_clock::now();
  if (jacvol.xsize() != regvol.xsize() || jacvol.ysize() != regvol.ysize() ||
      jacvol.zsize() != regvol.zsize() || jacvol.tsize() < 1) {
    std::cerr << "post_vbm_v24: Jacobian dimension mismatch\n";
    return 3;
  }
  volume<float> modvol(regvol.xsize(), regvol.ysize(), regvol.zsize());
  modvol.copyproperties(regvol);
  float* mod_p = modvol.nsfbegin();
  const float* jac_p = jacvol.fbegin();
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nv; ++i) {
    mod_p[i] = reg_p[i] * jac_p[i];
  }
  modvol.setDisplayMaximumMinimum(0, 0);
  const auto t_mod1 = std::chrono::steady_clock::now();

  // 5. Single-OMP-region fused AVX-512 8mm Gaussian smoothing (`fslmaths mod -s 3.397287201`).
  const auto t_sm0 = std::chrono::steady_clock::now();
  volume<float> s8vol = smooth_gaussian_exact_avx512_v23(modvol, sigma);
  const auto t_sm1 = std::chrono::steady_clock::now();

  // 6. Parallel RFC 1952 NIfTI-1 write:
  //    When gzip_rw_v23.so parallelizes gzclose across all 8 cores (CPU18_WRITE=1 & CPU23_PAR_GZIP=1),
  //    write the 3 files sequentially so each gets all 8 cores (ZERO nested OMP serialization, 100%
  //    exact stock FSL headers!). Otherwise fall back to 3-way parallel sections.
  const auto t_wr0 = std::chrono::steady_clock::now();
  const bool use_par_gzip = env_on("CPU18_WRITE") &&
                            env_default_on("CPU23_PAR_GZIP") &&
                            env_default_on("POST_PAR_WRITE");
  int save_rc = 0;
  if (use_par_gzip) {
    if (save_volume_dtype(regvol, reg_path, NiftiIO::DT_FLOAT) != 0) save_rc = 5;
    if (save_volume_dtype(modvol, mod_path, NiftiIO::DT_FLOAT) != 0) save_rc = 5;
    if (save_volume_dtype(s8vol, s8_path, NiftiIO::DT_FLOAT) != 0) save_rc = 5;
  } else {
    int rc0 = 0, rc1 = 0, rc2 = 0;
    #pragma omp parallel sections
    {
      #pragma omp section
      { rc0 = save_volume_dtype(regvol, reg_path, NiftiIO::DT_FLOAT); }
      #pragma omp section
      { rc1 = save_volume_dtype(modvol, mod_path, NiftiIO::DT_FLOAT); }
      #pragma omp section
      { rc2 = save_volume_dtype(s8vol, s8_path, NiftiIO::DT_FLOAT); }
    }
    if (rc0 != 0 || rc1 != 0 || rc2 != 0) save_rc = 5;
  }
  if (save_rc != 0) {
    std::cerr << "post_vbm_v24: save_volume_dtype failed\n";
    return save_rc;
  }
  const auto t_wr1 = std::chrono::steady_clock::now();

  if (!prof_path.empty()) {
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::ofstream pf(prof_path);
    pf << "{\n"
       << "  \"read_s\": " << sec(t_read0, t_read1) << ",\n"
       << "  \"applywarp_s\": " << sec(t_aw0, t_aw1) << ",\n"
       << "  \"msf_s\": " << sec(t_msf0, t_msf1) << ",\n"
       << "  \"modulate_s\": " << sec(t_mod0, t_mod1) << ",\n"
       << "  \"smooth_s\": " << sec(t_sm0, t_sm1) << ",\n"
       << "  \"write_s\": " << sec(t_wr0, t_wr1) << ",\n"
       << "  \"total_s\": " << sec(t_start, t_wr1) << "\n}\n";
  }
  return 0;
}
