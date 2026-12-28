#pragma once
// Include after flirt_v23_math.hpp. Compile with -fno-fast-math -ffp-contract=off.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>
#include <zlib.h>

namespace flirt24 {
void run_handoff4(size_t n, int bins, void (*work)(size_t, void*), void* ctx);
void run_persist2(int bins, void (*work)(void*), void* ctx);
bool corr_lockstep(const NEWIMAGE::volume<float>& ref, const NEWIMAGE::volume<float>& test,
                   const int* bins, int nb, float smooth, const NEWMAT::Matrix* affine, int n, float* out);
inline bool rowfifo_on() { static const bool x = flirt23::env_default_off("FLIRT_ROWFIFO_V24"); return x; }
inline bool row16_prologue_on() { static const bool x = flirt23::env_default_off("FLIRT_ROW16_PROLOGUE_V24"); return x; }
inline bool slabtail_on() { static const bool x = flirt23::env_default_on("FLIRT_SLABTAIL_V24"); return x; }
inline bool persist2_on() { static const bool x = flirt23::env_default_on("FLIRT_PERSIST2_V24"); return x; }
inline bool intfold_on() { static const bool x = flirt23::env_default_on("FLIRT_INTFOLD_V24"); return x; }
inline bool handoff4_on() { static const bool x = flirt23::env_default_on("FLIRT_HANDOFF4_V24"); return x; }
inline bool candlock_on() { static const bool x = flirt23::env_default_off("FLIRT_CANDLOCK_V24"); return x; }
inline bool mmap_read_on() { static const bool x = flirt23::env_default_on("FLIRT_MMAP_READ_V24"); return x; }
inline bool spin_on() { static const bool x = flirt23::env_default_on("FLIRT_SPIN_V24"); return x; }

enum class Phase : unsigned { read, prep8, search8, prep4, search4, prep2, search2, none };
inline Phase phase_at(float scale, bool prep) {
  if (std::fabs(scale - 8.f) < .01f) return prep ? Phase::prep8 : Phase::search8;
  if (std::fabs(scale - 4.f) < .01f) return prep ? Phase::prep4 : Phase::search4;
  if (std::fabs(scale - 2.f) < .01f) return prep ? Phase::prep2 : Phase::search2;
  return Phase::none;
}
struct PhaseTrace {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = Clock::now();
  std::atomic<uint64_t> ns[7]{};
  std::atomic<uint64_t> omp_regions{0}, omp_eval2_regions{0};
  std::atomic<uint64_t> handoff4_calls{0}, handoff4_donated_evals{0}, persist2_calls{0}, persist2_evals{0};
  std::atomic<uint64_t> handoff4_batch_sizes[65]{};
  ~PhaseTrace() {
    const double total = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    double ms[7], sum = 0.;
    for (unsigned i = 0; i < 7; ++i) { ms[i] = ns[i].load() * 1.e-6; sum += ms[i]; }
    std::fprintf(stderr, "FLIRT_PHASE_V24 wall_ms=%.3f read=%.3f prep_8mm=%.3f search_8mm=%.3f "
        "prep_4mm=%.3f search_4mm=%.3f prep_2mm=%.3f search_2mm=%.3f other_ms=%.3f "
        "handoff4_calls=%llu handoff4_donated_evals=%llu persist2_calls=%llu persist2_evals=%llu "
        "omp_regions=%llu omp_eval2_regions=%llu handoff4_batch_sizes=",
        total, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], total - sum,
        (unsigned long long)handoff4_calls.load(), (unsigned long long)handoff4_donated_evals.load(),
        (unsigned long long)persist2_calls.load(), (unsigned long long)persist2_evals.load(),
        (unsigned long long)omp_regions.load(), (unsigned long long)omp_eval2_regions.load());
    bool first = true;
    for (unsigned i = 2; i <= 64; ++i) {
      const auto n = handoff4_batch_sizes[i].load();
      if (n) { std::fprintf(stderr, "%s%u:%llu", first ? "" : ",", i, (unsigned long long)n); first = false; }
    }
    std::fprintf(stderr, "%s\n", first ? "none" : "");
  }
};
inline PhaseTrace* phase_trace() {
  static const bool on = flirt23::env_default_off("FLIRT_PHASE_TRACE_V24");
  if (!on) return nullptr;
  static PhaseTrace trace;
  return &trace;
}
inline void trace_omp_region() {
#ifdef _OPENMP
  // Counts explicit teams launched by the generated FLIRT translation units,
  // not transitive library/header regions or worksharing within a team.
  if (auto* t = phase_trace()) t->omp_regions.fetch_add(1, std::memory_order_relaxed);
#endif
}
struct PhaseScope {
  using Clock = PhaseTrace::Clock;
  PhaseTrace* trace;
  Phase phase;
  PhaseScope* parent = nullptr;
  Clock::time_point since{};
  static inline thread_local PhaseScope* active = nullptr;
  explicit PhaseScope(Phase p) : trace(phase_trace()), phase(p) { begin(); }
  PhaseScope(float scale, bool prep) : trace(phase_trace()), phase(trace ? phase_at(scale, prep) : Phase::none) { begin(); }
  void begin() {
    if (!trace) return;
    since = Clock::now();
    parent = active;
    if (parent) parent->charge(since);
    active = this;
  }
  PhaseScope(const PhaseScope&) = delete;
  PhaseScope& operator=(const PhaseScope&) = delete;
  void charge(Clock::time_point now) {
    if (phase != Phase::none) trace->ns[static_cast<unsigned>(phase)].fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - since).count()),
        std::memory_order_relaxed);
  }
  void switch_to(Phase p) {
    if (!trace) return;
    const auto now = Clock::now();
    charge(now);
    phase = p;
    since = now;
  }
  void end() {
    if (!trace) return;
    const auto now = Clock::now();
    charge(now);
    active = parent;
    if (parent) parent->since = now;
    trace = nullptr;
  }
  ~PhaseScope() { end(); }
};

// Exact gzip payload cache, keyed by the opened source's identity and ns
// modification/change times. Private per-UID directory; publish only after a
// successful decompression and a final source-identity check. Never remap an
// input basename or modify CPU18_RAW_DIR (which has its own producer contract).
inline std::string reference_cache_key(const struct stat& st) {
#if defined(__APPLE__)
  const auto mt = st.st_mtimespec, ct = st.st_ctimespec;
#else
  const auto mt = st.st_mtim, ct = st.st_ctim;
#endif
  return std::to_string(st.st_dev) + "-" + std::to_string(st.st_ino) + "-" +
      std::to_string(st.st_size) + "-" + std::to_string(mt.tv_sec) + "-" + std::to_string(mt.tv_nsec) +
      "-" + std::to_string(ct.tv_sec) + "-" + std::to_string(ct.tv_nsec);
}

inline bool is_niigz(const std::string& path) {
  return path.size() >= 7 && path.compare(path.size() - 7, 7, ".nii.gz") == 0;
}

// v23 sanitise() and stock readGeneralVolume disagree on negative pixdims.
// Match stock conversion only on a little-endian, single-file NIfTI-1 header
// whose spatial dimensions do not need either path's sanitization.
inline bool has_positive_finite_pixdims_v24(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return false;
  struct stat st{};
  NiftiIO::nifti_1_header h{};
  const bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
      ::pread(fd, &h, sizeof(h), 0) == sizeof(h);
  ::close(fd);
  if (!ok || h.sizeof_hdr != 348 || std::memcmp(h.magic, "n+1\0", 4)) return false;
  for (unsigned k = 1; k <= 3; ++k)
    if (!std::isfinite(h.pixdim[k]) || !(h.pixdim[k] > 0.f)) return false;
  return true;
}

inline std::string input_mirror_key(const struct stat& st) {
#if defined(__APPLE__)
  const auto mt = st.st_mtimespec;
#else
  const auto mt = st.st_mtim;
#endif
  return std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" +
      std::to_string(st.st_size) + ":" + std::to_string(mt.tv_sec) + ":" + std::to_string(mt.tv_nsec);
}

inline bool fast_read_verified_fd_v24(NEWIMAGE::volume<float>& target,
                                      const std::string& filename, short* out_dtype = nullptr,
                                      bool check_input_mirror = false) {
  if (!flirt23::toggle_prep_v23() || filename.empty()) return false;
  std::string mpath;
  std::string src_key;
  if (check_input_mirror && is_niigz(filename)) {
    const char* dir = std::getenv("CPU18_RAW_DIR");
    struct stat src{};
    if (!dir || !*dir || ::stat(filename.c_str(), &src) || !S_ISREG(src.st_mode)) return false;
    const size_t slash = filename.find_last_of('/');
    const std::string base = (slash == std::string::npos) ? filename : filename.substr(slash + 1);
    mpath = std::string(dir) + "/" + base + ".raw";
    src_key = input_mirror_key(src);
  } else if (!is_niigz(filename) && filename.size() >= 4 &&
             filename.compare(filename.size() - 4, 4, ".nii") == 0) {
    mpath = filename;
  } else {
    return false;
  }

  // Open ONCE and bind fstat(fd) into both .meta validation and mmap — zero TOCTOU reopen.
  const int fd = ::open(mpath.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat rst{};
  if (::fstat(fd, &rst) != 0 || !S_ISREG(rst.st_mode) || rst.st_size < 352) {
    ::close(fd);
    return false;
  }
  if (!src_key.empty()) {
    const std::string key = src_key + ":" +
        std::to_string(static_cast<uint64_t>(rst.st_dev)) + ":" +
        std::to_string(static_cast<uint64_t>(rst.st_ino));
    const int mfd = ::open((mpath + ".meta").c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (mfd < 0) { ::close(fd); return false; }
    struct stat meta{};
    char buf[224];
    const auto n = ::fstat(mfd, &meta) == 0 && S_ISREG(meta.st_mode) &&
                           meta.st_size > 0 && meta.st_size < static_cast<off_t>(sizeof(buf))
        ? ::pread(mfd, buf, sizeof(buf), 0) : -1;
    ::close(mfd);
    if (n != meta.st_size || n < 1) { ::close(fd); return false; }
    const size_t len = static_cast<size_t>(n) - (buf[n - 1] == '\n');
    if (len != key.size() || std::memcmp(buf, key.data(), len) != 0) { ::close(fd); return false; }
  }

  const size_t file_sz = static_cast<size_t>(rst.st_size);
  void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return false;
  struct UnmapGuard {
    void* p; size_t n;
    ~UnmapGuard() { if (p && n > 0) ::munmap(p, n); }
  } unmap_guard{mapped, file_sz};

  const unsigned char* const bytes = static_cast<const unsigned char*>(mapped);
  NiftiIO::nifti_1_header raw_hdr{};
  std::memcpy(&raw_hdr, bytes, sizeof(raw_hdr));
  if (raw_hdr.sizeof_hdr != 348 || std::memcmp(raw_hdr.magic, "n+1\0", 4) != 0 ||
      raw_hdr.dim[0] != 3 || raw_hdr.dim[1] <= 0 || raw_hdr.dim[2] <= 0 || raw_hdr.dim[3] <= 0 ||
      raw_hdr.dim[4] > 1 || raw_hdr.dim[5] > 1 || raw_hdr.dim[6] > 1 || raw_hdr.dim[7] > 1 ||
      raw_hdr.datatype != 16 || raw_hdr.bitpix != 32 ||
      !(raw_hdr.scl_slope == 0.0f || raw_hdr.scl_slope == 1.0f) || raw_hdr.scl_inter != 0.0f ||
      bytes[348] != 0u) return false;
  for (int k = 1; k <= 3; ++k) {
    if (!std::isfinite(raw_hdr.pixdim[k]) || !(raw_hdr.pixdim[k] > 0.0f)) return false;
  }
  const float vo_f = raw_hdr.vox_offset;
  if (!std::isfinite(vo_f) || vo_f < 0.0f || vo_f > 1048576.0f) return false;
  const int64_t vox_off = (vo_f < 352.0f) ? 352 : static_cast<int64_t>(vo_f);
  if ((vo_f >= 352.0f && static_cast<float>(vox_off) != vo_f) || (vox_off & 3) != 0) return false;
  const uint64_t nx = static_cast<uint64_t>(raw_hdr.dim[1]);
  const uint64_t ny = static_cast<uint64_t>(raw_hdr.dim[2]);
  const uint64_t nz = static_cast<uint64_t>(raw_hdr.dim[3]);
  const uint64_t nv = nx * ny * nz;
  if (nv == 0u || nv > (1ULL << 30) ||
      static_cast<uint64_t>(vox_off) + nv * 4ULL > static_cast<uint64_t>(file_sz)) return false;

  NiftiIO::NiftiHeader niihdr;
  niihdr.readAllFieldsFromRaw(raw_hdr);
  niihdr.sanitise();
  if (niihdr.wasWrongEndian) return false;
  auto det3 = [](double a00, double a01, double a02, double a10, double a11, double a12,
                 double a20, double a21, double a22) -> double {
    return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
  };
  double d3 = 0.0;
  if (niihdr.sformCode > 0) {
    d3 = det3(niihdr.sX[0], niihdr.sX[1], niihdr.sX[2], niihdr.sY[0], niihdr.sY[1], niihdr.sY[2],
              niihdr.sZ[0], niihdr.sZ[1], niihdr.sZ[2]);
  } else if (niihdr.qformCode > 0) {
    const NiftiIO::mat44 qm = niihdr.getQForm();
    d3 = det3(qm.m[0][0], qm.m[0][1], qm.m[0][2], qm.m[1][0], qm.m[1][1], qm.m[1][2],
              qm.m[2][0], qm.m[2][1], qm.m[2][2]);
  } else {
    return false;
  }
  if (!(d3 < 0.0)) return false;

  float* tbuffer = new float[nv];
  const char* const src_bytes = reinterpret_cast<const char*>(bytes + vox_off);
  char* const dst_bytes = reinterpret_cast<char*>(tbuffer);
  const size_t total_bytes = static_cast<size_t>(nv) * sizeof(float);
  const bool allow_par =
#ifdef _OPENMP
      (!omp_in_parallel()) && (nv >= 65536u);
#else
      false;
#endif
  if (allow_par) {
    constexpr size_t CHUNK = 65536u;
    const size_t nchunks = (total_bytes + CHUNK - 1u) / CHUNK;
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < nchunks; ++c) {
      const size_t off = c * CHUNK;
      const size_t len = std::min(CHUNK, total_bytes - off);
      std::memcpy(dst_bytes + off, src_bytes + off, len);
    }
  } else {
    std::memcpy(dst_bytes, src_bytes, total_bytes);
  }
  target.destroy();
  target.reinitialize(static_cast<int64_t>(nx), static_cast<int64_t>(ny),
                      static_cast<int64_t>(nz), 1, tbuffer, true);
  NEWIMAGE::set_volume_properties(niihdr, target);
  if (!target.RadiologicalFile) {
    target.destroy();
    return false;
  }
  if (out_dtype) *out_dtype = static_cast<short>(NiftiIO::DT_FLOAT);
  return true;
}

// The preload also has a basename-only mirror. A stock fallback must not
// consult it. FLIRT performs these file reads serially, outside OpenMP teams.
class StockNiftiRead {
  std::string saved;
  bool restore = false;
public:
  StockNiftiRead() {
    const char* e = std::getenv("CPU18_READ");
    if (e && *e) {
      saved = e;
      if (::unsetenv("CPU18_READ") != 0) throw std::runtime_error("FLIRT: cannot disable raw mirror for stock read");
      restore = true;
    }
  }
  StockNiftiRead(const StockNiftiRead&) = delete;
  StockNiftiRead& operator=(const StockNiftiRead&) = delete;
  ~StockNiftiRead() { if (restore) (void)::setenv("CPU18_READ", saved.c_str(), 1); }
};

inline std::string cached_reference_nii(const std::string& filename) {
  constexpr size_t max_bytes = 64u * 1024u * 1024u;
  const char* raw_dir = std::getenv("CPU18_RAW_DIR");
  if (!raw_dir || !*raw_dir || filename.size() < 7 ||
      filename.compare(filename.size()-7, 7, ".nii.gz") != 0) return {};
  const char* override_dir = std::getenv("FLIRT_REF_CACHE_DIR_V24");
  const auto uid = ::geteuid();
  const std::string dir = override_dir && *override_dir ? override_dir :
      "/dev/shm/fsl-flirt-ref-v24-" + std::to_string(uid);
  if (::mkdir(dir.c_str(), 0700) && errno != EEXIST) return {};
  struct stat dst{};
  if (::lstat(dir.c_str(), &dst) || !S_ISDIR(dst.st_mode) || dst.st_uid != uid || (dst.st_mode & 0077)) return {};

  struct Fd { int fd; ~Fd() { if (fd >= 0) ::close(fd); } } src{::open(filename.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
  struct stat before{};
  if (src.fd < 0 || ::fstat(src.fd, &before) || !S_ISREG(before.st_mode) ||
      before.st_size < 18 || static_cast<uint64_t>(before.st_size) > max_bytes) return {};
  const auto key = reference_cache_key(before);
  const auto cache = dir + "/" + key + ".nii";
  if (::lstat(cache.c_str(), &dst) == 0)
    return (S_ISREG(dst.st_mode) && dst.st_uid == uid && dst.st_size >= 352 &&
            static_cast<uint64_t>(dst.st_size) <= max_bytes) ? cache : std::string{};

  unsigned char magic[2];
  if (::pread(src.fd, magic, 2, 0) != 2 || magic[0] != 0x1f || magic[1] != 0x8b) return {};
  std::string tmp = dir + "/.inflate-XXXXXX";
  Fd out{::mkstemp(tmp.data())};
  if (out.fd < 0) return {};
  struct Unlink { const std::string& path; ~Unlink() { ::unlink(path.c_str()); } } unlink{tmp};
  z_stream z{};
  if (::inflateInit2(&z, 16 + MAX_WBITS) != Z_OK) return {};
  struct EndInflate { z_stream& z; ~EndInflate() { ::inflateEnd(&z); } } end_inflate{z};
  unsigned char compressed[64u * 1024u], buf[128u * 1024u];
  size_t bytes = 0;
  bool member_end = false, input_end = false;
  for (;;) {
    if (z.avail_in == 0 && !input_end) {
      ssize_t n;
      do { n = ::read(src.fd, compressed, sizeof(compressed)); } while (n < 0 && errno == EINTR);
      if (n < 0) return {};
      input_end = n == 0;
      z.next_in = compressed;
      z.avail_in = static_cast<unsigned>(n);
    }
    if (member_end) {
      if (input_end) break;
      // Keep unconsumed input when RFC 1952 members share a read block.
      auto* next = z.next_in;
      const unsigned remain = z.avail_in;
      if (::inflateReset(&z) != Z_OK) return {};
      z.next_in = next; z.avail_in = remain;
    }
    z.next_out = buf; z.avail_out = sizeof(buf);
    const int status = ::inflate(&z, Z_NO_FLUSH);
    if (status != Z_OK && status != Z_STREAM_END) return {};
    member_end = status == Z_STREAM_END; // includes gzip trailer CRC and size verification
    const size_t n = sizeof(buf) - z.avail_out;
    bytes += n;
    if (bytes > max_bytes) return {};
    for (size_t w = 0; w < n;) {
      const auto nw = ::write(out.fd, buf + w, n - w);
      if (nw > 0) w += static_cast<size_t>(nw);
      else if (!(nw < 0 && errno == EINTR)) return {};
    }
  }
  if (bytes < 352) return {};
  struct stat after{};
  if (::stat(filename.c_str(), &after) || reference_cache_key(after) != key) return {};
  if (::link(tmp.c_str(), cache.c_str()) && errno != EEXIST) return {};
  return cache;
}

inline void idle_wait(unsigned& spins) noexcept {
  if (spin_on() && (++spins & 1023u) != 0) {
#if defined(__SSE2__)
    _mm_pause();
#endif
  } else {
    std::this_thread::yield();
  }
}

// Guard intermediate coordinate casts, all subsequent repeated adds, and vector
// clipping. Evaluated once per affine; the common FLIRT dimensions are < 256.
inline bool finite_bounded_ray(const float a[3][4], unsigned rx, unsigned ry, unsigned rz) {
  for (int k = 0; k < 3; ++k) {
    const double bound = std::abs(double(a[k][0])) * rx + std::abs(double(a[k][1])) * ry +
                         std::abs(double(a[k][2])) * rz + std::abs(double(a[k][3]));
    if (!(bound <= 1.0e7)) return false;
  }
  return true;
}

#if defined(__AVX512F__)
inline __mmask16 lanes16(unsigned n) { return static_cast<__mmask16>((1u << n) - 1u); }
inline __m512i lanes_i32() { return _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); }

inline bool finite_bounded_samples(const float* p, size_t n) {
  const uint32_t limit = flirt23::float_raw_bits(1.e12f);
  const auto vmax = _mm512_set1_epi32(static_cast<int>(limit));
  const auto signless = _mm512_set1_epi32(0x7fffffff);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const auto bits = _mm512_and_si512(_mm512_loadu_si512(p + i), signless);
    if (_mm512_cmpgt_epu32_mask(bits, vmax)) return false;
  }
  for (; i < n; ++i) if ((flirt23::float_raw_bits(p[i]) & 0x7fffffffu) > limit) return false;
  return true;
}

// RN-even, no FTZ/DAZ; integer conversion is explicit RN-even. Discard ties
// because adding an odd accumulator mantissa changes their parity. All accepted
// ticks are nonnegative, so the final mantissa bound checks EVERY prefix.
inline bool add_int_block(float& acc, __m512 v) {
  const uint32_t b = flirt23::float_raw_bits(acc), E = b >> 23;
  if (E < 24u || E >= 254u) return false;
  const __m512 floor = _mm512_castsi512_ps(_mm512_set1_epi32(int(E << 23)));
  const __m512 scale = _mm512_castsi512_ps(_mm512_set1_epi32(int((277u - E) << 23)));
  if (_mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_NGE_UQ) ||
      _mm512_cmp_ps_mask(v, floor, _CMP_NLE_UQ)) return false;
  // Scaling can underflow only for values far below half a tick; these still round to zero.
  const __m512 x = _mm512_mul_ps(v, scale);
  const __m512 t = _mm512_add_ps(x, x);
  const __m512i ti = _mm512_cvttps_epi32(t);
  if (_mm512_cmp_ps_mask(t, _mm512_cvtepi32_ps(ti), _CMP_EQ_OQ) &
      _mm512_test_epi32_mask(ti, _mm512_set1_epi32(1))) return false;
  const __m512i q = _mm512_cvt_roundps_epi32(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const uint32_t d = static_cast<uint32_t>(_mm512_reduce_add_epi32(q));
  if ((b & 0x7fffffu) + d >= 0x800000u) return false;
  const uint32_t out = b + d;
  std::memcpy(&acc, &out, sizeof(out));
  return true;
}
#endif

inline void replay_unit_block(const float* p, unsigned n, float& sum, float& sq, bool fold) {
  unsigned i = 0;
#if defined(__AVX512F__)
  if (fold) {
    for (; i + 16 <= n; i += 16) {
      const __m512 v = _mm512_loadu_ps(p + i);
      if (!add_int_block(sum, v)) {
        for (unsigned j = i; j < i + 16; ++j) sum += p[j];
      }
      const __m512 v2 = _mm512_mul_ps(v, v);
      if (!add_int_block(sq, v2)) {
        for (unsigned j = i; j < i + 16; ++j) sq += p[j] * p[j];
      }
    }
  }
#else
  (void)fold;
#endif
  for (; i < n; ++i) { const float v = p[i]; sum += v; sq += v * v; }
}

#if defined(__AVX512F__)
// Stage 1: original FP32 range clipping, sixteen independent rows. Nonempty
// lanes still run v23's exact endpoint/recurrence certificate before use.
struct Row16 {
  alignas(64) float o[3][16];
  alignas(64) unsigned xmin[16], xmax[16], xu0[16], xu1[16];
};

static __attribute__((noinline)) void range16(
    Row16& r, unsigned y, unsigned z, unsigned xb1, const float a[3][4], const float b[3]) {
  const __m512 vy = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_set1_epi32(int(y)), lanes_i32()));
  __m512 lo = _mm512_setzero_ps(), hi = _mm512_set1_ps(float(xb1));
  for (int k = 0; k < 3; ++k) {
    const __m512 o = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(vy, _mm512_set1_ps(a[k][1])),
                                                _mm512_set1_ps(float(z) * a[k][2])),
                                    _mm512_set1_ps(a[k][3]));
    _mm512_store_ps(r.o[k], o);
    const __m512 vb = _mm512_set1_ps(b[k]);
    if (std::fabs(double(a[k][0])) < 1e-8) {
      const __mmask16 in = _mm512_cmp_ps_mask(o, _mm512_setzero_ps(), _CMP_GE_OQ) &
                           _mm512_cmp_ps_mask(o, vb, _CMP_LE_OQ);
      hi = _mm512_mask_mov_ps(_mm512_min_ps(_mm512_set1_ps(1.e8f), hi),
                              static_cast<__mmask16>(~in), _mm512_set1_ps(-1.e8f));
    } else {
      // Negation is sign-bit toggle (not 0 - o, which differs on signed zero).
      const __m512 neg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(o), _mm512_set1_epi32(INT32_MIN)));
      const __m512 va = _mm512_set1_ps(a[k][0]);
      const __m512 q0 = _mm512_div_ps(neg, va), q1 = _mm512_div_ps(_mm512_sub_ps(vb, o), va);
      lo = _mm512_max_ps(_mm512_min_ps(q1, q0), lo);
      hi = _mm512_min_ps(_mm512_max_ps(q1, q0), hi);
    }
  }
  const __mmask16 ok = _mm512_cmp_ps_mask(hi, lo, _CMP_GE_OQ);
  const __m512i mn = _mm512_mask_cvtps_epi32(_mm512_set1_epi32(1), ok, _mm512_ceil_ps(lo));
  const __m512i mx = _mm512_maskz_cvtps_epi32(ok, _mm512_floor_ps(hi));
  _mm512_store_si512(r.xmin, mn);
  _mm512_store_si512(r.xmax, mx);
}

// Stage 2: original FP64 proposed unit-slab clip in two eight-lane packets.
// The caller supplies refined xmin/xmax and the scan origin AT xmin.
static __attribute__((noinline)) void slab16(Row16& r, unsigned count, const float a[3][4],
                                              const float b[3], const float sm[3], double max_c) {
  for (unsigned base = 0; base < count; base += 8) {
    const __m256i mn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r.xmin + base));
    const __m256i mx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r.xmax + base));
    const __m512d dmn = _mm512_cvtepi32_pd(mn), dmx = _mm512_cvtepi32_pd(mx);
    const __m512d len = _mm512_sub_pd(dmx, dmn);
    __mmask8 ok = _mm512_cmp_pd_mask(len, _mm512_set1_pd(3.), _CMP_GE_OQ);
    __m512d lo = _mm512_add_pd(dmn, _mm512_set1_pd(1.)), hi = _mm512_sub_pd(dmx, _mm512_set1_pd(1.));
    const __m512d pad = _mm512_add_pd(_mm512_mul_pd(_mm512_mul_pd(len, _mm512_set1_pd(max_c)),
                                                    _mm512_set1_pd(3.0e-7)), _mm512_set1_pd(2.0e-3));
    for (int k = 0; k < 3 && ok; ++k) {
      const __m512d l = _mm512_add_pd(_mm512_set1_pd(std::max(0., double(sm[k]))), pad);
      const __m512d h = _mm512_sub_pd(_mm512_set1_pd(double(b[k]) - std::max(0., double(sm[k]))), pad);
      ok &= _mm512_cmp_pd_mask(l, h, _CMP_LT_OQ);
      const __m512d o = _mm512_cvtps_pd(_mm256_loadu_ps(r.o[k] + base));
      if (std::fabs(double(a[k][0])) < 1.e-12) {
        ok &= _mm512_cmp_pd_mask(o, l, _CMP_GE_OQ) & _mm512_cmp_pd_mask(o, h, _CMP_LE_OQ);
      } else {
        const __m512d va = _mm512_set1_pd(double(a[k][0]));
        const __m512d q0 = _mm512_maskz_div_pd(ok, _mm512_sub_pd(l, o), va);
        const __m512d q1 = _mm512_maskz_div_pd(ok, _mm512_sub_pd(h, o), va);
        lo = _mm512_max_pd(_mm512_add_pd(dmn, _mm512_min_pd(q0, q1)), lo);
        hi = _mm512_min_pd(_mm512_add_pd(dmn, _mm512_max_pd(q0, q1)), hi);
        ok &= _mm512_cmp_pd_mask(lo, hi, _CMP_LE_OQ);
      }
    }
    const __m512d cl = _mm512_ceil_pd(lo), ch = _mm512_floor_pd(hi);
    ok &= _mm512_cmp_pd_mask(cl, ch, _CMP_LE_OQ) & _mm512_cmp_pd_mask(cl, dmn, _CMP_GT_OQ) &
          _mm512_cmp_pd_mask(ch, dmx, _CMP_LT_OQ);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r.xu0 + base), _mm512_mask_cvtpd_epi32(_mm256_set1_epi32(1), ok, cl));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r.xu1 + base), _mm512_maskz_cvtpd_epi32(ok, ch));
  }
}

inline __m512 axis_weight(__m512 w, __m512 o, float b, float s, __mmask16 fractional) {
  const __m512 smooth = _mm512_set1_ps(s), edge = _mm512_sub_ps(_mm512_set1_ps(b), o);
  const __mmask16 left = _mm512_cmp_ps_mask(o, smooth, _CMP_LT_OQ) & fractional;
  const __mmask16 right = _mm512_cmp_ps_mask(edge, smooth, _CMP_LT_OQ) & fractional & ~left;
  const __mmask16 m = left | right;
  const __m512 q = _mm512_maskz_div_ps(m, _mm512_mask_mov_ps(edge, left, o), smooth);
  return _mm512_mask_mul_ps(w, m, w, q);
}

struct FlatInterp {
  const float* tv;
  int tx, ty, tz;
  float b[3], sm[3], pad;
};

inline __m512 interpolate(const FlatInterp& p, __mmask16 live, __mmask16 raw,
                          __m512i off, __m512 x, __m512 y, __m512 z) {
  __mmask16 outside = 0;
  if (raw) {
    const __m512i ix = _mm512_maskz_cvttps_epi32(raw, x), iy = _mm512_maskz_cvttps_epi32(raw, y),
                  iz = _mm512_maskz_cvttps_epi32(raw, z);
    const __mmask16 inside = raw & _mm512_cmplt_epu32_mask(ix, _mm512_set1_epi32(p.tx-1)) &
                             _mm512_cmplt_epu32_mask(iy, _mm512_set1_epi32(p.ty-1)) &
                             _mm512_cmplt_epu32_mask(iz, _mm512_set1_epi32(p.tz-1));
    outside = raw & ~inside;
    live &= ~outside;
    const __m512i cell = _mm512_add_epi32(_mm512_mullo_epi32(
        _mm512_add_epi32(_mm512_mullo_epi32(iz, _mm512_set1_epi32(p.ty)), iy), _mm512_set1_epi32(p.tx)), ix);
    off = _mm512_mask_mov_epi32(off, raw, cell);
    x = _mm512_mask_sub_ps(x, raw, x, _mm512_cvtepi32_ps(ix));
    y = _mm512_mask_sub_ps(y, raw, y, _mm512_cvtepi32_ps(iy));
    z = _mm512_mask_sub_ps(z, raw, z, _mm512_cvtepi32_ps(iz));
  }
  const __m512 v = live ? flirt23::tri_interp_reg16_masked(p.tv, p.tx, int64_t(p.tx)*p.ty, off, x, y, z, live)
                        : _mm512_setzero_ps();
  return _mm512_mask_mov_ps(v, outside, _mm512_set1_ps(p.pad));
}

inline __m512 weights(const FlatInterp& p, __mmask16 frac, __m512 x, __m512 y, __m512 z) {
  __m512 w = _mm512_set1_ps(1.f);
  if (frac) {
    w = axis_weight(w, x, p.b[0], p.sm[0], frac);
    w = axis_weight(w, y, p.b[1], p.sm[1], frac);
    w = axis_weight(w, z, p.b[2], p.sm[2], frac);
    w = _mm512_mask_mov_ps(w, _mm512_cmp_ps_mask(w, _mm512_setzero_ps(), _CMP_LT_OQ), _mm512_setzero_ps());
  }
  return w;
}

// Mixed packet: raw coordinates for short rows/borders, compact offsets for
// occupied SIMD slab cells. Unit counts are recorded eagerly. Fraction events
// carry the preceding count snapshot so deferred commits preserve all bin order.
struct alignas(64) EventFifo {
  int32_t off[32]{}, bin[32]{};
  float x[32]{}, y[32]{}, z[32]{};
  uint32_t preceding[16]{}; // only raw scalar inserts can have a preceding run
  uint16_t raw = 0, frac = 0;
  unsigned n = 0;
};

static __attribute__((noinline)) void eval_fifo_packet(const FlatInterp& p, const EventFifo& f,
                                                        unsigned n, float* val, float* weight) {
  const __m512 x = _mm512_load_ps(f.x), y = _mm512_load_ps(f.y), z = _mm512_load_ps(f.z);
  _mm512_store_ps(weight, weights(p, f.frac, x, y, z));
  _mm512_store_ps(val, interpolate(p, lanes16(n), f.raw, _mm512_load_si512(f.off), x, y, z));
}

// Every vector lane owns its accumulator and sees the original per-bin scan
// order. Finite bounded samples + RN-even preserve zero-skip (including -0).
inline void lockstep_add(__m512& num, __m512& sum, __m512& sq, __m512 w, __m512 v) {
  num = _mm512_add_ps(num, w);
  const __m512 wv = _mm512_mul_ps(w, v);
  sum = _mm512_add_ps(sum, wv);
  sq = _mm512_add_ps(sq, _mm512_mul_ps(wv, v));
}
#endif
} // namespace flirt24
