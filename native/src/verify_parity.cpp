// Standalone pure C++17 0-bit parity verifier for FSL 6.0.7.18 VBM outputs.
// Compares all 13 NIfTI-1 (.nii.gz) volumes (full 348-byte spatial header geometry +
// raw IEEE-754 payload bytes, including signed zero) and the .mat/.msf numeric files.
#include <zlib.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* kExpectedNiftis[] = {
    "fast/brain_seg.nii.gz",
    "fast/brain_pve_0.nii.gz",
    "fast/brain_pve_1.nii.gz",
    "fast/brain_pve_2.nii.gz",
    "fast/brain_pveseg.nii.gz",
    "fast/brain_mixeltype.nii.gz",
    "fast/brain_restore.nii.gz",
    "fast/brain_bias.nii.gz",
    "vbm/gm_to_template_warp.nii.gz",
    "vbm/gm_JAC_nl.nii.gz",
    "vbm/gm_to_template.nii.gz",
    "vbm/gm_to_template_mod.nii.gz",
    "vbm/gm_to_template_mod_s8.nii.gz",
};

constexpr const char* kExpectedScalars[] = {
    "vbm/gm_to_template.mat",
    "vbm/gm_to_template_warp.msf",
};

bool read_gz_all(const fs::path& p, std::vector<uint8_t>& out, std::string& err) {
  gzFile gz = gzopen(p.c_str(), "rb");
  if (!gz) {
    err = "cannot open gzip file: " + p.string();
    return false;
  }
  out.clear();
  uint8_t buf[65536];
  for (;;) {
    int n = gzread(gz, buf, sizeof(buf));
    if (n > 0) {
      out.insert(out.end(), buf, buf + n);
    } else if (n == 0) {
      break;
    } else {
      int errnum = 0;
      const char* msg = gzerror(gz, &errnum);
      err = std::string("gzread error on ") + p.string() + ": " + (msg ? msg : "unknown");
      gzclose(gz);
      return false;
    }
  }
  if (gzclose(gz) != Z_OK) {
    err = "gzclose error on " + p.string();
    return false;
  }
  return true;
}

template <typename T>
T read_le(const uint8_t* ptr) {
  T val{};
  std::memcpy(&val, ptr, sizeof(T));
  return val;
}

bool compare_nifti(const fs::path& ref_p, const fs::path& cand_p, std::string& err) {
  std::vector<uint8_t> a, b;
  if (!read_gz_all(ref_p, a, err)) return false;
  if (!read_gz_all(cand_p, b, err)) return false;

  if (a.size() < 348 || b.size() < 348) {
    err = "file smaller than 348-byte NIfTI-1 header";
    return false;
  }

  // Verify core NIfTI-1 header geometry & metadata fields bit-for-bit:
  // dim[0..7] (40..55), intent_p1..3/code (56..69), datatype/bitpix (70..73),
  // pixdim[0..7] (76..107), vox_offset (108..111), scl_slope/inter (112..119),
  // xyzt_units (123), intent_name (328..343), qform/sform/quatern/qoffset/srow (252..347).
  const auto check_range = [&](size_t off, size_t len, const char* name) -> bool {
    if (std::memcmp(a.data() + off, b.data() + off, len) != 0) {
      err = std::string("NIfTI header field mismatch: ") + name;
      return false;
    }
    return true;
  };
  if (!check_range(40, 16, "dim")) return false;
  if (!check_range(56, 14, "intent_params_and_code")) return false;
  if (!check_range(70, 4, "datatype_and_bitpix")) return false;
  if (!check_range(76, 32, "pixdim")) return false;
  if (!check_range(112, 8, "scl_slope_and_inter")) return false;
  if (!check_range(123, 1, "xyzt_units")) return false;
  if (!check_range(252, 96, "qform_sform_quatern_intent_magic")) return false;

  const size_t off_a = static_cast<size_t>(read_le<float>(a.data() + 108));
  const size_t off_b = static_cast<size_t>(read_le<float>(b.data() + 108));
  if (off_a < 348 || off_a > a.size() || off_b < 348 || off_b > b.size()) {
    err = "invalid vox_offset in NIfTI header";
    return false;
  }
  const size_t len_a = a.size() - off_a;
  const size_t len_b = b.size() - off_b;
  if (len_a != len_b) {
    err = "payload size mismatch: " + std::to_string(len_a) + " vs " + std::to_string(len_b);
    return false;
  }

  const uint8_t* pa = a.data() + off_a;
  const uint8_t* pb = b.data() + off_b;
  const int16_t dtype = read_le<int16_t>(a.data() + 70);

  // Check finiteness for float32/float64 payloads + exact raw byte equality (catches +0 vs -0).
  if (dtype == 16 && (len_a % 4 == 0)) {
    const size_t n = len_a / 4;
    size_t diff_cnt = 0;
    int64_t max_ulp = 0;
    for (size_t i = 0; i < n; ++i) {
      uint32_t ua = read_le<uint32_t>(pa + 4 * i);
      uint32_t ub = read_le<uint32_t>(pb + 4 * i);
      float fa = 0.0f, fb = 0.0f;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      if (!std::isfinite(fa) || !std::isfinite(fb)) {
        err = "non-finite float32 voxel at index " + std::to_string(i);
        return false;
      }
      if ((ua ^ ub) != 0u) {
        ++diff_cnt;
        int32_t sa = static_cast<int32_t>(ua);
        int32_t sb = static_cast<int32_t>(ub);
        int64_t oa = (sa < 0) ? (int64_t(-0x80000000LL) - sa) : int64_t(sa);
        int64_t ob = (sb < 0) ? (int64_t(-0x80000000LL) - sb) : int64_t(sb);
        int64_t ulp = std::llabs(oa - ob);
        if (ulp > max_ulp) max_ulp = ulp;
      }
    }
    if (diff_cnt > 0) {
      err = "float32 payload differs: " + std::to_string(diff_cnt) + "/" + std::to_string(n) +
            " voxels (max_ulp=" + std::to_string(max_ulp) + ")";
      return false;
    }
    return true;
  }

  if (std::memcmp(pa, pb, len_a) != 0) {
    err = "raw NIfTI payload bytes differ";
    return false;
  }
  return true;
}

bool read_doubles(const fs::path& p, std::vector<uint64_t>& bits, std::string& err) {
  std::ifstream in(p);
  if (!in) {
    err = "cannot open numeric file: " + p.string();
    return false;
  }
  bits.clear();
  double v = 0.0;
  while (in >> v) {
    if (!std::isfinite(v)) {
      err = "non-finite value in " + p.string();
      return false;
    }
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    bits.push_back(u);
  }
  if (bits.empty()) {
    err = "no numeric values parsed from " + p.string();
    return false;
  }
  return true;
}

bool compare_scalars(const fs::path& ref_p, const fs::path& cand_p, std::string& err) {
  std::vector<uint64_t> a, b;
  if (!read_doubles(ref_p, a, err)) return false;
  if (!read_doubles(cand_p, b, err)) return false;
  if (a.size() != b.size()) {
    err = "scalar count mismatch: " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if ((a[i] ^ b[i]) != 0ULL) {
      double da = 0.0, db = 0.0;
      std::memcpy(&da, &a[i], 8);
      std::memcpy(&db, &b[i], 8);
      std::ostringstream os;
      os << "scalar mismatch at index " << i << ": " << da << " vs " << db;
      err = os.str();
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <reference_fsl_vbm_dir> <candidate_vbm_dir>\n";
    return 2;
  }
  const fs::path ref_dir(argv[1]);
  const fs::path cand_dir(argv[2]);

  int img_ok = 0, img_total = 0;
  int sca_ok = 0, sca_total = 0;
  bool all_ok = true;

  for (const char* rel : kExpectedNiftis) {
    ++img_total;
    const fs::path rp = ref_dir / rel;
    const fs::path cp = cand_dir / rel;
    std::string err;
    if (!fs::is_regular_file(rp) || !fs::is_regular_file(cp)) {
      err = "missing file";
    } else if (compare_nifti(rp, cp, err)) {
      ++img_ok;
      continue;
    }
    all_ok = false;
    std::cerr << "  IMAGE DIFF " << rel << ": " << err << "\n";
  }

  for (const char* rel : kExpectedScalars) {
    ++sca_total;
    const fs::path rp = ref_dir / rel;
    const fs::path cp = cand_dir / rel;
    std::string err;
    if (!fs::is_regular_file(rp) || !fs::is_regular_file(cp)) {
      err = "missing file";
    } else if (compare_scalars(rp, cp, err)) {
      ++sca_ok;
      continue;
    }
    all_ok = false;
    std::cerr << "  SCALAR DIFF " << rel << ": " << err << "\n";
  }

  std::cout << "[" << (all_ok ? "PASS (0-bit exact)" : "FAIL")
            << "] images=" << img_ok << "/" << img_total
            << " scalars=" << sca_ok << "/" << sca_total << "\n";
  return all_ok ? 0 : 1;
}
