// Pure C++17 standalone driver for bit-exact FSL 6.0.7.18 FAST segmentation.
// Zero Python / NumPy / NiBabel runtime dependencies.
// Applies libfsl-NewNifti's exact float32 quaternion -> mat44 -> quaternion header round-trip
// so oblique-acquisition scans match original FSL 6.0.7.18 down to every header byte.

#include "fast_driver.hpp"

#include "NewNifti/legacyFunctions.h"
#include "NewNifti/nifti1.h"

#include <zlib.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

extern "C" {
void set_fast_omp_threads(int n);
void reset_rng_v20();
int read_nii_gz_libdeflate(const char* path, uint8_t** out_buf, int64_t* out_len);
void free_libdeflate_buf(uint8_t* ptr);
uint64_t fast_bump_mask_epoch_v22();
void fast_prep_f_pass1_v22(const void* raw_vox, int fx, int fy, int fz, int dtype_code,
                           double slope, double inter, int has_slope, int has_inter,
                           int reverse_x,
                           int32_t* bb6_out, float* max_out, float* shift_out,
                           int32_t* clamp_mode_out, int32_t* has_pos_out, int32_t* ext_poszero_out);
void fast_prep_f_pass2_v22(const void* raw_vox, int fx, int fy, int fz, int dtype_code,
                           double slope, double inter, int has_slope, int has_inter,
                           int reverse_x, int clamp_mode, float shift_val,
                           int x0, int x1, int y0, int y1, int z0, int z1, float upper_excl,
                           float* data_f, uint8_t* mask_f, float* logimg_f,
                           int64_t* fi_out, float* yy_out, int64_t* nb_out,
                           float* orig_f_opt);
int kmeans_v24(const float* yy, const int64_t* fi, int64_t nb, int64_t nvox, int64_t full_nvox,
               float* mu_out, float* var_out, float* post_f_opt, int write_paos);
void kernel(float sigma, int radius, double* out);
void bias_inputs_f_aos_v23(const float* y_f, const float* post_f_opt, const uint8_t* mask_f,
                           int nx, int ny, int nz,
                           const float* mean, const float* variance,
                           float* covariance_f, float* residual_f);
void convolve_bias_pair_f_v23(float* cov_f, float* res_f,
                              const double* kx, int lx,
                              const double* ky, int ly,
                              const double* kz, int lz,
                              const uint8_t* mask_f, const int64_t* active_fi, int64_t m,
                              int nx, int ny, int nz, uint64_t mask_epoch,
                              float* bias_f_out, const float* logimg_f_opt, float* corrected_f_opt,
                              double* sub_timings_out);
void tanaka_dag_v24(const float* image, const uint8_t* mask, const float* mean, const float* variance,
                    float beta, const float* weights, int nx, int ny, int nz, int sweeps,
                    uint64_t mask_epoch, float* post_opt, int64_t* stats_out);
void means_active_aos_v22(const float* y_f, const int64_t* active_fi,
                          int64_t m, int64_t nvox, float* mean, float* variance);
void fast_permute_paos_v22(int64_t nvox, int o1, int o2, int o3);
void fast_seg_argmax_aos_v22(const int64_t* fi, int64_t nb, int64_t nvox, int32_t* seg_f);
void expimage_v22(const float* in, float* out, const uint8_t* mask, int64_t n);
void pvclass_enclosure_v23(const float* image, const uint8_t* mask, int nx, int ny, int nz,
                           const float* mean, const float* variance, float beta, const float* weights,
                           uint64_t mask_epoch, int32_t* hard, int64_t* stats_out);
void pve_envelope_v21(const float* linear_f, const int32_t* hard_flat, const int64_t* fi,
                      int64_t nb, int64_t nvox, const float* mean, const float* variance,
                      int steps, float* values_out, int32_t* pveseg_out);
int fast_pack_write_v22(
    int fx, int fy, int fz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int reverse_x, int ext_is_poszero,
    const float* orig_f_opt, const float* data_f, const float* bias_f,
    const int32_t* seg_crop_f, const int32_t* pveseg_crop_f, const int32_t* hard_crop_f,
    const int64_t* fi, int64_t nfi, const float* values_f,
    const char** paths, const uint8_t** hdrs, const int64_t* hdr_lens,
    const char* raw_pve1_path);
int fast_pack_write_pve1_v23(
    int fx, int fy, int fz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    int reverse_x, int ext_is_poszero,
    const float* orig_f_opt, const float* data_f, const float* bias_f,
    const int32_t* seg_crop_f, const int32_t* pveseg_crop_f, const int32_t* hard_crop_f,
    const int64_t* fi, int64_t nfi, const float* values_f,
    const char** paths, const uint8_t** hdrs, const int64_t* hdr_lens,
    const char* raw_pve1_path);
int fast_pack_write_rest7_v23(int n_bg_threads);
}

namespace lossless_fsl {

using namespace NiftiIO;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// Holds an uncompressed NIfTI-1 file buffer either from libdeflate malloc or std::vector.
struct RawNiftiBuffer {
  uint8_t* libdef_ptr = nullptr;
  int64_t libdef_len = 0;
  std::vector<uint8_t> vec;

  ~RawNiftiBuffer() {
    if (libdef_ptr) free_libdeflate_buf(libdef_ptr);
  }
  RawNiftiBuffer() = default;
  RawNiftiBuffer(const RawNiftiBuffer&) = delete;
  RawNiftiBuffer& operator=(const RawNiftiBuffer&) = delete;

  const uint8_t* data() const { return libdef_ptr ? libdef_ptr : vec.data(); }
  size_t size() const { return libdef_ptr ? static_cast<size_t>(libdef_len) : vec.size(); }
};

void read_nifti_file_bytes(const std::string& path, RawNiftiBuffer& out) {
  if (ends_with(path, ".gz")) {
    uint8_t* ptr = nullptr;
    int64_t len = 0;
    if (read_nii_gz_libdeflate(path.c_str(), &ptr, &len) == 0 && ptr != nullptr && len >= 348) {
      out.libdef_ptr = ptr;
      out.libdef_len = len;
      return;
    }
    if (ptr) free_libdeflate_buf(ptr);
    // Fallback to zlib gzread (handles multi-member gzip or files >512 MiB)
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open gzipped NIfTI input: " + path);
    std::array<uint8_t, 1 << 20> chunk{};
    int nread = 0;
    while ((nread = gzread(gz, chunk.data(), static_cast<unsigned>(chunk.size()))) > 0) {
      out.vec.insert(out.vec.end(), chunk.data(), chunk.data() + nread);
    }
    int errnum = Z_OK;
    const char* errstr = gzerror(gz, &errnum);
    const bool eof = (gzeof(gz) != 0);
    gzclose(gz);
    if (nread < 0 || (!eof && errnum != Z_OK)) {
      throw std::runtime_error(std::string("gzread failed for ") + path + ": " + (errstr ? errstr : ""));
    }
    return;
  }

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Cannot open NIfTI input: " + path);
  const std::streamsize fsz = f.tellg();
  if (fsz < 348) throw std::runtime_error("NIfTI file too small (<348 bytes): " + path);
  f.seekg(0, std::ios::beg);
  out.vec.resize(static_cast<size_t>(fsz));
  if (!f.read(reinterpret_cast<char*>(out.vec.data()), fsz)) {
    throw std::runtime_error("Failed reading NIfTI input: " + path);
  }
}

float det3x3_fsl(const float m[3][3]) {
  const double a = m[0][0], b = m[0][1], c = m[0][2];
  const double d = m[1][0], e = m[1][1], f = m[1][2];
  const double g = m[2][0], h = m[2][1], i = m[2][2];
  return static_cast<float>(a * e * i - a * h * f - d * b * i + d * h * c + g * b * f - g * e * c);
}

bool compute_reverse_x_from_header(const nifti_1_header& hdr) {
  bool has_s = (hdr.sform_code > 0);
  bool has_q = (hdr.qform_code > 0);
  float ds = 0.0f, dq = 0.0f;
  if (has_s) {
    const float ms[3][3] = {
        {hdr.srow_x[0], hdr.srow_x[1], hdr.srow_x[2]},
        {hdr.srow_y[0], hdr.srow_y[1], hdr.srow_y[2]},
        {hdr.srow_z[0], hdr.srow_z[1], hdr.srow_z[2]},
    };
    ds = det3x3_fsl(ms);
  }
  if (has_q) {
    const float qfac = (hdr.pixdim[0] != 0.0f) ? hdr.pixdim[0] : 1.0f;
    const NiftiIO::mat44 qm = NiftiIO::legacy::nifti_quatern_to_mat44(
        hdr.quatern_b, hdr.quatern_c, hdr.quatern_d,
        hdr.qoffset_x, hdr.qoffset_y, hdr.qoffset_z,
        hdr.pixdim[1], hdr.pixdim[2], hdr.pixdim[3], qfac);
    float mq[3][3];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) mq[r][c] = qm.m[r][c];
    }
    dq = det3x3_fsl(mq);
  }
  if (!has_s && !has_q) return false;
  const float chosen = has_s ? ds : dq;
  if (!std::isfinite(chosen) || chosen < 1e-12f) return false;
  if (has_s && has_q) {
    const float prod = static_cast<float>(static_cast<double>(ds) * static_cast<double>(dq));
    return prod >= 1e-12f;
  }
  return true;
}

bool fsl_load_extensions() {
  const char* v = std::getenv("FSL_LOAD_NIFTI_EXTENSIONS");
  return v != nullptr && std::atoi(v) != 0;
}

void publish_raw_mirror_meta(const std::string& raw_path, const std::string& gz_path, size_t expected_raw_size) {
  struct stat rst{}, gst{};
  if (::stat(raw_path.c_str(), &rst) != 0 || !S_ISREG(rst.st_mode) ||
      static_cast<size_t>(rst.st_size) != expected_raw_size) {
    return;
  }
  if (::stat(gz_path.c_str(), &gst) != 0 || !S_ISREG(gst.st_mode)) return;
#if defined(__APPLE__)
  const auto mt = gst.st_mtimespec;
#else
  const auto mt = gst.st_mtim;
#endif
  const std::string meta_path = raw_path + ".meta";
  const std::string tmp_path = meta_path + ".tmp." + std::to_string(::getpid());
  const std::string key =
      std::to_string(static_cast<uint64_t>(gst.st_dev)) + ":" +
      std::to_string(static_cast<uint64_t>(gst.st_ino)) + ":" +
      std::to_string(static_cast<uint64_t>(gst.st_size)) + ":" +
      std::to_string(static_cast<int64_t>(mt.tv_sec)) + ":" +
      std::to_string(static_cast<int64_t>(mt.tv_nsec)) + ":" +
      std::to_string(static_cast<uint64_t>(rst.st_dev)) + ":" +
      std::to_string(static_cast<uint64_t>(rst.st_ino)) + "\n";
  FILE* fp = std::fopen(tmp_path.c_str(), "wb");
  if (!fp) return;
  const bool ok_w = (std::fwrite(key.data(), 1, key.size(), fp) == key.size());
  const bool ok_c = (std::fclose(fp) == 0);
  if (ok_w && ok_c) {
    if (std::rename(tmp_path.c_str(), meta_path.c_str()) != 0) std::remove(tmp_path.c_str());
  } else {
    std::remove(tmp_path.c_str());
  }
}

void apply_newnifti_qform_roundtrip(nifti_1_header& hdr) {
  if (hdr.qform_code <= 0) return;
  const float qfac = (hdr.pixdim[0] != 0.0f) ? hdr.pixdim[0] : 1.0f;
  const NiftiIO::mat44 m = NiftiIO::legacy::nifti_quatern_to_mat44(
      hdr.quatern_b, hdr.quatern_c, hdr.quatern_d,
      hdr.qoffset_x, hdr.qoffset_y, hdr.qoffset_z,
      hdr.pixdim[1], hdr.pixdim[2], hdr.pixdim[3], qfac);
  double qb = 0.0, qc = 0.0, qd = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
  double dx = 0.0, dy = 0.0, dz = 0.0, qf = 1.0;
  NiftiIO::legacy::nifti_mat44_to_quatern(m, qb, qc, qd, qx, qy, qz, dx, dy, dz, qf);
  hdr.quatern_b = static_cast<float>(qb);
  hdr.quatern_c = static_cast<float>(qc);
  hdr.quatern_d = static_cast<float>(qd);
  hdr.qoffset_x = static_cast<float>(qx);
  hdr.qoffset_y = static_cast<float>(qy);
  hdr.qoffset_z = static_cast<float>(qz);
  hdr.pixdim[0] = static_cast<float>(qf);
}

std::array<float, 18> build_stencil_weights(double dx, double dy, double dz) {
  const double wx = 1.0 / dx;
  const double wy = 1.0 / dy;
  const double wz = 1.0 / dz;
  const double wxy = 1.0 / std::sqrt(dx * dx + dy * dy);
  const double wxz = 1.0 / std::sqrt(dx * dx + dz * dz);
  const double wyz = 1.0 / std::sqrt(dy * dy + dz * dz);
  std::array<float, 18> w{};
  int idx = 0;
  for (int z = -1; z <= 1; ++z) {
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        if (x == 0 && y == 0 && z == 0) continue;
        if (x != 0 && y != 0 && z != 0) continue;
        double val = 0.0;
        if (x && y) val = wxy;
        else if (x && z) val = wxz;
        else if (y && z) val = wyz;
        else if (x) val = wx;
        else if (y) val = wy;
        else val = wz;
        w[idx++] = static_cast<float>(val);
      }
    }
  }
  return w;
}

template <typename SrcT>
void convert_to_float_buf(const uint8_t* src_bytes, size_t n,
                          float slope_f, float inter_f, bool do_scale,
                          std::vector<float>& dst) {
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) {
    SrcT raw{};
    std::memcpy(&raw, src_bytes + i * sizeof(SrcT), sizeof(SrcT));
    if constexpr (std::is_same_v<SrcT, double>) {
      double v = raw;
      if (do_scale) {
        const double prod = v * static_cast<double>(slope_f);
        v = prod + static_cast<double>(inter_f);
      }
      dst[i] = static_cast<float>(v);
    } else {
      float v = static_cast<float>(raw);
      if (do_scale) {
        const float prod = v * slope_f;
        v = prod + inter_f;
      }
      dst[i] = v;
    }
  }
}

}  // namespace

FastAsyncHandle::~FastAsyncHandle() {
  if (worker.joinable()) {
    worker.join();
  }
}

double FastAsyncHandle::join() {
  if (!active || !worker.joinable()) return 0.0;
  const auto t0 = Clock::now();
  worker.join();
  active = false;
  const double wait_s = elapsed_s(t0);
  if (err_code != 0) {
    throw std::runtime_error("fast_pack_write_rest7_v23 failed with code " + std::to_string(err_code));
  }
  return wait_s;
}

FastResult run_fast_vbm(const FastOptions& opts) {
  const auto t_total = Clock::now();
  FastResult result;
  FastTimings& tm = result.timings;

#if defined(__linux__)
  // Reconstruct the full pre-OpenMP CPU affinity mask. When OMP_PROC_BIND is set in
  // the environment, libgomp pins thread 0 to place 0 before main(), shrinking
  // sched_getaffinity(0) to a single core; omp_get_place_proc_ids() recovers all places.
  cpu_set_t init_affinity;
  CPU_ZERO(&init_affinity);
  bool have_init_affinity = (::sched_getaffinity(0, sizeof(cpu_set_t), &init_affinity) == 0);
#ifdef _OPENMP
  const int nplaces = omp_get_num_places();
  if (nplaces > 0) {
    cpu_set_t omp_set;
    CPU_ZERO(&omp_set);
    int added = 0;
    for (int p = 0; p < nplaces; ++p) {
      const int np = omp_get_place_num_procs(p);
      if (np <= 0) continue;
      std::vector<int> ids(static_cast<size_t>(np));
      omp_get_place_proc_ids(p, ids.data());
      for (int id : ids) {
        if (id >= 0 && id < CPU_SETSIZE) {
          CPU_SET(id, &omp_set);
          ++added;
        }
      }
    }
    if (added > 0) {
      init_affinity = omp_set;
      have_init_affinity = true;
    }
  }
#endif
#endif

  const int nthreads = std::max(1, opts.nthreads);
  set_fast_omp_threads(nthreads);

  const std::filesystem::path out_prefix_path(opts.out_prefix);
  if (out_prefix_path.has_parent_path()) {
    std::filesystem::create_directories(out_prefix_path.parent_path());
  }

  // 1. Read & Prep (Fortran-direct zero-copy path for float32/int16; universal fallback for other types)
  const auto t_prep0 = Clock::now();
  RawNiftiBuffer raw_file;
  read_nifti_file_bytes(opts.brain_path, raw_file);
  if (raw_file.size() < sizeof(nifti_1_header)) {
    throw std::runtime_error("Input file is smaller than 348-byte NIfTI-1 header: " + opts.brain_path);
  }

  nifti_1_header hdr_src{};
  std::memcpy(&hdr_src, raw_file.data(), sizeof(nifti_1_header));
  if (hdr_src.sizeof_hdr != 348 || hdr_src.dim[0] < 3 || hdr_src.dim[0] > 7) {
    throw std::runtime_error("Unsupported or big-endian NIfTI-1 header in: " + opts.brain_path);
  }
  if (hdr_src.dim[0] > 3) {
    for (int d = 4; d <= hdr_src.dim[0]; ++d) {
      if (hdr_src.dim[d] > 1) {
        throw std::runtime_error("FAST requires a 3D brain volume: " + opts.brain_path);
      }
    }
  }

  // Apply exact FSL 6.0.7.18 NewNifti qform quaternion round-trip
  apply_newnifti_qform_roundtrip(hdr_src);

  const int fx = static_cast<int>(hdr_src.dim[1]);
  const int fy = static_cast<int>(hdr_src.dim[2]);
  const int fz = static_cast<int>(hdr_src.dim[3]);
  if (fx <= 0 || fy <= 0 || fz <= 0) {
    throw std::runtime_error("Invalid NIfTI dimensions in: " + opts.brain_path);
  }
  const int64_t full_nvox = static_cast<int64_t>(fx) * fy * fz;
  const size_t vox_off = (hdr_src.vox_offset >= 348.0f)
                             ? static_cast<size_t>(hdr_src.vox_offset)
                             : sizeof(nifti_1_header);
  if (vox_off > raw_file.size()) {
    throw std::runtime_error("NIfTI vox_offset exceeds file size: " + opts.brain_path);
  }

  // Drop extensions by default unless FSL_LOAD_NIFTI_EXTENSIONS is nonzero (matches FSL NewNifti)
  const bool keep_ext = fsl_load_extensions();
  const size_t out_hdr_len = keep_ext ? std::max<size_t>(352, vox_off) : 352u;
  std::vector<uint8_t> ext_tail(out_hdr_len - sizeof(nifti_1_header), 0);
  if (keep_ext && vox_off > sizeof(nifti_1_header)) {
    std::memcpy(ext_tail.data(),
                raw_file.data() + sizeof(nifti_1_header),
                vox_off - sizeof(nifti_1_header));
  }

  const bool reverse_x = compute_reverse_x_from_header(hdr_src);

  const bool is_f32_src = (hdr_src.datatype == NIFTI_TYPE_FLOAT32);
  float slope_f = hdr_src.scl_slope;
  float inter_f = std::isnan(hdr_src.scl_inter) ? 0.0f : hdr_src.scl_inter;
  bool do_scale = false;
  if (std::isfinite(slope_f) && std::fabs(slope_f) >= 1e-30f) {
    const bool identity_scale =
        (slope_f == 1.0f) && (inter_f == 0.0f || (is_f32_src && std::fabs(inter_f) <= 1e-30f));
    do_scale = !identity_scale;
  }
  double slope = 1.0, inter = 0.0;
  int has_slope = 0, has_inter = 0;

  const uint8_t* raw_vox_bytes = raw_file.data() + vox_off;
  const size_t avail_bytes = raw_file.size() - vox_off;
  std::vector<float> fallback_f32;
  const void* raw_vox_ptr = nullptr;
  int dtype_code = -1;

  if (!do_scale && hdr_src.datatype == NIFTI_TYPE_FLOAT32 && (vox_off % 4 == 0)) {
    if (avail_bytes < static_cast<size_t>(full_nvox) * 4u) {
      throw std::runtime_error("Truncated float32 NIfTI payload: " + opts.brain_path);
    }
    raw_vox_ptr = raw_vox_bytes;
    dtype_code = 0;
  } else if (!do_scale && hdr_src.datatype == NIFTI_TYPE_INT16 && (vox_off % 2 == 0)) {
    if (avail_bytes < static_cast<size_t>(full_nvox) * 2u) {
      throw std::runtime_error("Truncated int16 NIfTI payload: " + opts.brain_path);
    }
    raw_vox_ptr = raw_vox_bytes;
    dtype_code = 1;
  } else {
    // Universal fallback for scaled inputs, other scalar NIfTI-1 types, or unaligned vox_offset
    const size_t n = static_cast<size_t>(full_nvox);
    switch (hdr_src.datatype) {
      case NIFTI_TYPE_FLOAT32:
        if (avail_bytes < n * 4u) throw std::runtime_error("Truncated float32 payload");
        convert_to_float_buf<float>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_INT16:
        if (avail_bytes < n * 2u) throw std::runtime_error("Truncated int16 payload");
        convert_to_float_buf<int16_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_UINT8:
        if (avail_bytes < n) throw std::runtime_error("Truncated uint8 payload");
        convert_to_float_buf<uint8_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_INT32:
        if (avail_bytes < n * 4u) throw std::runtime_error("Truncated int32 payload");
        convert_to_float_buf<int32_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_FLOAT64:
        if (avail_bytes < n * 8u) throw std::runtime_error("Truncated float64 payload");
        convert_to_float_buf<double>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_UINT16:
        if (avail_bytes < n * 2u) throw std::runtime_error("Truncated uint16 payload");
        convert_to_float_buf<uint16_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_INT8:
        if (avail_bytes < n) throw std::runtime_error("Truncated int8 payload");
        convert_to_float_buf<int8_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      case NIFTI_TYPE_UINT32:
        if (avail_bytes < n * 4u) throw std::runtime_error("Truncated uint32 payload");
        convert_to_float_buf<uint32_t>(raw_vox_bytes, n, slope_f, inter_f, do_scale, fallback_f32);
        break;
      default:
        throw std::runtime_error("Unsupported NIfTI datatype code: " + std::to_string(hdr_src.datatype));
    }
    raw_vox_ptr = fallback_f32.data();
    dtype_code = 0;
  }

  int32_t bb6[6] = {0, 0, 0, 0, 0, 0};
  float max_val = 0.0f;
  float shift_val = 0.0f;
  int32_t clamp_mode = 0;
  int32_t has_pos = 0;
  int32_t ext_is_poszero = 1;

  fast_prep_f_pass1_v22(
      raw_vox_ptr, fx, fy, fz, dtype_code,
      slope, inter, has_slope, has_inter,
      reverse_x ? 1 : 0,
      bb6, &max_val, &shift_val, &clamp_mode, &has_pos, &ext_is_poszero);
  if (has_pos == 0) {
    throw std::runtime_error("FAST input has zero positive brain voxels: " + opts.brain_path);
  }

  const int nx = bb6[1] - bb6[0];
  const int ny = bb6[3] - bb6[2];
  const int nz = bb6[5] - bb6[4];
  const int64_t nvox = static_cast<int64_t>(nx) * ny * nz;
  const float upper_excl = static_cast<float>(static_cast<double>(max_val) + 1.0);

  std::vector<float> data_f(static_cast<size_t>(nvox));
  std::vector<uint8_t> mask_f_u8(static_cast<size_t>(nvox));
  std::vector<float> logimg_f(static_cast<size_t>(nvox));
  std::vector<int64_t> fi_buf(static_cast<size_t>(nvox));
  std::vector<float> yy_buf(static_cast<size_t>(nvox));
  int64_t nb_cnt = 0;

  std::vector<float> orig_f_opt;
  float* orig_f_ptr = nullptr;
  if (ext_is_poszero == 0) {
    orig_f_opt.resize(static_cast<size_t>(full_nvox));
    orig_f_ptr = orig_f_opt.data();
  }

  fast_prep_f_pass2_v22(
      raw_vox_ptr, fx, fy, fz, dtype_code,
      slope, inter, has_slope, has_inter,
      reverse_x ? 1 : 0, clamp_mode, shift_val,
      bb6[0], bb6[1], bb6[2], bb6[3], bb6[4], bb6[5],
      upper_excl,
      data_f.data(), mask_f_u8.data(), logimg_f.data(),
      fi_buf.data(), yy_buf.data(), &nb_cnt,
      orig_f_ptr);
  if (nb_cnt <= 0) {
    throw std::runtime_error("FAST input has zero active brain voxels: " + opts.brain_path);
  }
  fi_buf.resize(static_cast<size_t>(nb_cnt));
  yy_buf.resize(static_cast<size_t>(nb_cnt));
  tm.read_and_prep_s = elapsed_s(t_prep0);

  const uint64_t mask_epoch = fast_bump_mask_epoch_v22();
  reset_rng_v20();

  // 2. K-Means Initialization (AoS-resident posterior state)
  const auto t_km0 = Clock::now();
  std::array<float, 4> mu{0.0f, 0.0f, 0.0f, 0.0f};
  std::array<float, 4> var{0.0f, 0.0f, 0.0f, 0.0f};
  const int rc_km = kmeans_v24(
      yy_buf.data(), fi_buf.data(), nb_cnt, nvox, full_nvox,
      mu.data(), var.data(), nullptr, 1);
  if (rc_km != 0) {
    throw std::runtime_error("FAST K-means initialization failed (rc=" + std::to_string(rc_km) + ")");
  }
  tm.kmeans_s = elapsed_s(t_km0);

  // 3. EM Bias-Field + Tanaka Iterations
  const double zoom_x = static_cast<double>(hdr_src.pixdim[1]);
  const double zoom_y = static_cast<double>(hdr_src.pixdim[2]);
  const double zoom_z = static_cast<double>(hdr_src.pixdim[3]);
  const std::array<float, 18> weights = build_stencil_weights(zoom_x, zoom_y, zoom_z);

  std::array<std::vector<double>, 3> kernels;
  const double zooms[3] = {zoom_x, zoom_y, zoom_z};
  for (int ax = 0; ax < 3; ++ax) {
    const float sigma = static_cast<float>((0.51 * 20.0) / zooms[ax]);
    const int rad = 2 * static_cast<int>(sigma);
    kernels[ax].resize(static_cast<size_t>(2 * rad + 1));
    kernel(sigma, rad, kernels[ax].data());
  }

  std::vector<float> cov_buf(static_cast<size_t>(nvox));
  std::vector<float> res_buf(static_cast<size_t>(nvox));
  std::vector<float> bias_f(static_cast<size_t>(nvox));
  std::vector<float> corrected_f(static_cast<size_t>(nvox));
  double sub_t[2] = {0.0, 0.0};

  auto do_bias_and_sub = [&]() {
    const auto tb0 = Clock::now();
    bias_inputs_f_aos_v23(
        logimg_f.data(), nullptr, mask_f_u8.data(), nx, ny, nz,
        mu.data(), var.data(), cov_buf.data(), res_buf.data());
    tm.bias_inputs_s += elapsed_s(tb0);
    convolve_bias_pair_f_v23(
        cov_buf.data(), res_buf.data(),
        kernels[0].data(), static_cast<int>(kernels[0].size()),
        kernels[1].data(), static_cast<int>(kernels[1].size()),
        kernels[2].data(), static_cast<int>(kernels[2].size()),
        mask_f_u8.data(), fi_buf.data(), nb_cnt, nx, ny, nz, mask_epoch,
        bias_f.data(), logimg_f.data(), corrected_f.data(), sub_t);
    tm.convolve_s += sub_t[0];
    tm.bias_finish_s += sub_t[1];
  };

  auto do_tanaka = [&](float beta_v) {
    const auto tt0 = Clock::now();
    int64_t st_arr[2] = {0, 0};
    tanaka_dag_v24(
        corrected_f.data(), mask_f_u8.data(), mu.data(), var.data(),
        beta_v, weights.data(), nx, ny, nz, 5, mask_epoch, nullptr, st_arr);
    tm.tanaka_s += elapsed_s(tt0);
  };

  auto do_means = [&](const std::vector<float>& arr_f) {
    const auto tm0 = Clock::now();
    mu.fill(0.0f);
    var.fill(0.0f);
    means_active_aos_v22(arr_f.data(), fi_buf.data(), nb_cnt, nvox, mu.data(), var.data());
    tm.means_s += elapsed_s(tm0);
  };

  do_bias_and_sub();
  float beta = 0.02f;
  for (int it = 0; it < 4; ++it) {
    do_tanaka(beta);
    do_bias_and_sub();
    do_means(corrected_f);
  }
  for (int it = 0; it < 4; ++it) {
    do_tanaka(beta);
    beta = 0.1f;
    do_means(corrected_f);
  }

  // 4. Channel Sort, Seg Argmax, Linear Means, PVClass & PVE
  std::array<float, 3> sorted_mu{mu[1], mu[2], mu[3]};
  std::sort(sorted_mu.begin(), sorted_mu.end());
  std::array<int, 3> order{1, 2, 3};
  for (int k = 0; k < 3; ++k) {
    int match = 1;
    for (int c = 1; c <= 3; ++c) {
      if (mu[c] == sorted_mu[k]) match = c;
    }
    order[k] = match;
  }
  const std::array<float, 4> mu_sorted{0.0f, mu[order[0]], mu[order[1]], mu[order[2]]};
  const std::array<float, 4> var_sorted{0.0f, var[order[0]], var[order[1]], var[order[2]]};
  mu = mu_sorted;
  var = var_sorted;

  std::vector<int32_t> seg_f(static_cast<size_t>(nvox));
  fast_permute_paos_v22(nvox, order[0], order[1], order[2]);
  fast_seg_argmax_aos_v22(fi_buf.data(), nb_cnt, nvox, seg_f.data());

  std::vector<float> linear_f(static_cast<size_t>(nvox));
  expimage_v22(corrected_f.data(), linear_f.data(), mask_f_u8.data(), nvox);
  do_means(linear_f);

  const auto tpv0 = Clock::now();
  std::vector<int32_t> hard_flat(static_cast<size_t>(nvox));
  int64_t pv_stats[3] = {0, 0, 0};
  pvclass_enclosure_v23(
      linear_f.data(), mask_f_u8.data(), nx, ny, nz,
      mu.data(), var.data(), 0.3f, weights.data(), mask_epoch,
      hard_flat.data(), pv_stats);
  tm.pvclass_s = elapsed_s(tpv0);

  const auto tpe0 = Clock::now();
  std::vector<float> values_f(static_cast<size_t>(4 * nb_cnt));
  std::vector<int32_t> pveseg_f(static_cast<size_t>(nvox), 0);
  pve_envelope_v21(
      linear_f.data(), hard_flat.data(), fi_buf.data(), nb_cnt, nvox,
      mu.data(), var.data(), 100, values_f.data(), pveseg_f.data());
  tm.pve_s = elapsed_s(tpe0);

  // 5. Pack & Write 8 NIfTI-1 outputs (optionally deferring 7 non-pve_1 files to background thread)
  const auto tw0 = Clock::now();
  struct OutSpec {
    const char* name;
    short datatype;
  };
  constexpr OutSpec specs[8] = {
      {"seg", NIFTI_TYPE_INT32},
      {"pveseg", NIFTI_TYPE_INT32},
      {"mixeltype", NIFTI_TYPE_INT32},
      {"restore", NIFTI_TYPE_FLOAT32},
      {"bias", NIFTI_TYPE_FLOAT32},
      {"pve_0", NIFTI_TYPE_FLOAT32},
      {"pve_1", NIFTI_TYPE_FLOAT32},
      {"pve_2", NIFTI_TYPE_FLOAT32},
  };

  std::array<std::string, 8> out_paths;
  std::array<std::vector<uint8_t>, 8> out_hdr_bufs;
  const char* c_paths[8];
  const uint8_t* c_hdrs[8];
  int64_t c_hdr_lens[8];

  for (int i = 0; i < 8; ++i) {
    nifti_1_header h = hdr_src;
    h.sizeof_hdr = 348;
    h.datatype = specs[i].datatype;
    h.bitpix = 32;
    h.xyzt_units = static_cast<char>(NIFTI_UNITS_MM | NIFTI_UNITS_SEC);
    h.dim[0] = 3;
    h.dim[1] = static_cast<short>(fx);
    h.dim[2] = static_cast<short>(fy);
    h.dim[3] = static_cast<short>(fz);
    h.dim[4] = 1;
    h.dim[5] = 1;
    h.dim[6] = 1;
    h.dim[7] = 1;
    h.scl_slope = 1.0f;
    h.scl_inter = 0.0f;
    h.vox_offset = static_cast<float>(out_hdr_len);
    std::memcpy(h.magic, "n+1\0", 4);

    out_hdr_bufs[i].resize(out_hdr_len, 0);
    std::memcpy(out_hdr_bufs[i].data(), &h, sizeof(nifti_1_header));
    if (!ext_tail.empty()) {
      std::memcpy(out_hdr_bufs[i].data() + sizeof(nifti_1_header), ext_tail.data(), ext_tail.size());
    }
    out_paths[i] = opts.out_prefix + "_" + specs[i].name + ".nii.gz";
    c_paths[i] = out_paths[i].c_str();
    c_hdrs[i] = out_hdr_bufs[i].data();
    c_hdr_lens[i] = static_cast<int64_t>(out_hdr_bufs[i].size());
  }

  std::string raw_pve1_path;
  if (!opts.raw_dir.empty()) {
    std::filesystem::create_directories(opts.raw_dir);
    raw_pve1_path = (std::filesystem::path(opts.raw_dir) / "brain_pve_1.nii.gz.raw").string();
    std::remove((raw_pve1_path + ".meta").c_str());
    std::remove(raw_pve1_path.c_str());
  }
  const char* raw_pve1_cstr = raw_pve1_path.empty() ? nullptr : raw_pve1_path.c_str();

  const bool use_async = opts.defer_non_pve1_writes && (nthreads >= 2);
  if (use_async) {
    const int rc = fast_pack_write_pve1_v23(
        fx, fy, fz,
        bb6[0], bb6[1], bb6[2], bb6[3], bb6[4], bb6[5],
        reverse_x ? 1 : 0, ext_is_poszero, orig_f_ptr,
        data_f.data(), bias_f.data(),
        seg_f.data(), pveseg_f.data(), hard_flat.data(),
        fi_buf.data(), nb_cnt, values_f.data(),
        c_paths, c_hdrs, c_hdr_lens, raw_pve1_cstr);
    if (rc != 0) {
      throw std::runtime_error("fast_pack_write_pve1_v23 failed with code " + std::to_string(rc));
    }
    if (!raw_pve1_path.empty()) {
      publish_raw_mirror_meta(
          raw_pve1_path, out_paths[6],
          static_cast<size_t>(c_hdr_lens[6]) + static_cast<size_t>(full_nvox) * 4u);
    }
    auto handle = std::make_unique<FastAsyncHandle>();
    const int n_bg = std::min(2, std::max(1, nthreads));
    handle->active = true;
    FastAsyncHandle* h_raw = handle.get();
#if defined(__linux__)
    handle->worker = std::thread([h_raw, n_bg, have_init_affinity, init_affinity]() {
      if (have_init_affinity) {
        (void)::sched_setaffinity(0, sizeof(cpu_set_t), &init_affinity);
      }
      h_raw->err_code = fast_pack_write_rest7_v23(n_bg);
    });
#else
    handle->worker = std::thread([h_raw, n_bg]() {
      h_raw->err_code = fast_pack_write_rest7_v23(n_bg);
    });
#endif
    result.async_handle = std::move(handle);
  } else {
    const int rc = fast_pack_write_v22(
        fx, fy, fz,
        bb6[0], bb6[1], bb6[2], bb6[3], bb6[4], bb6[5],
        reverse_x ? 1 : 0, ext_is_poszero, orig_f_ptr,
        data_f.data(), bias_f.data(),
        seg_f.data(), pveseg_f.data(), hard_flat.data(),
        fi_buf.data(), nb_cnt, values_f.data(),
        c_paths, c_hdrs, c_hdr_lens, raw_pve1_cstr);
    if (rc != 0) {
      throw std::runtime_error("fast_pack_write_v22 failed with code " + std::to_string(rc));
    }
    if (!raw_pve1_path.empty()) {
      publish_raw_mirror_meta(
          raw_pve1_path, out_paths[6],
          static_cast<size_t>(c_hdr_lens[6]) + static_cast<size_t>(full_nvox) * 4u);
    }
  }

  tm.write_nii_s = elapsed_s(tw0);
  tm.total_s = elapsed_s(t_total);
  return result;
}

}  // namespace lossless_fsl
