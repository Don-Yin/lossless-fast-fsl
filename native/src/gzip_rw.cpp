// Wave 7 intentionally retains the Wave 6 compressed, payload-exact RFC 1952 writer.
// Wave 6 Bidirectional Multi-Member RFC 1952 Parallel libdeflate 1.24 LD_PRELOAD adapter
// (`gzip_rw_v23.cpp`) for FSL znzlib:
// 1. Multi-member RFC 1952 parallel OpenMP libdeflate compression inside `gzclose` for write
//    buffers >= 512 KB (when `CPU23_PAR_GZIP=1`, default ON, and `!omp_in_parallel()`), accelerating
//    BOTH `Post.write_s` AND `FNIRT.save_outputs` with 100% bit-identical stock FSL NIfTI headers!
// 2. Supports BOTH single-member AND multi-member RFC 1952 decompression inside `libdeflate`
//    (plus multi-member-aware `CPU18_AUDIT` inflate verification!).
// 3. Preserves all Wave 5 features: `/dev/shm` atomic raw mirror (`brain_pve_1`, `template_GM`,
//    `gm_to_template_warp`, `gm_JAC_nl`), zero-copy `mmap(MAP_PRIVATE)` mirror reads, 4 MB initial
//    `Stream::grow`, and `thread_local` libdeflate compressor/decompressor reuse.
//
#include <libdeflate.h>
#include <zlib.h>
#ifdef gzgetc
#undef gzgetc
#endif
#ifdef gzopen
#undef gzopen
#endif
#ifdef gzseek
#undef gzseek
#endif
#ifdef gztell
#undef gztell
#endif
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Stream {
  gzFile_s handle{};
  bool is_write = false;
  bool is_mmap = false;
  FILE* file = nullptr;
  std::string path;
  unsigned char* buf = nullptr;
  size_t pos = 0;
  size_t len = 0;
  size_t cap = 0;

  ~Stream() {
    if (is_mmap) {
      if (buf && cap > 0) ::munmap(buf, cap);
    } else {
      std::free(buf);
    }
  }

  bool grow(size_t need) {
    if (is_mmap) return false;
    if (need <= cap) return true;
    size_t ncap = cap ? cap : (4ULL << 20);
    while (ncap < need) ncap *= 2;
    auto* p = static_cast<unsigned char*>(std::realloc(buf, ncap));
    if (!p) return false;
    buf = p;
    cap = ncap;
    return true;
  }
};

using Map = std::unordered_map<gzFile, std::unique_ptr<Stream>>;
Map& open_files() {
  static Map files;
  return files;
}
std::mutex& map_mutex() {
  static std::mutex m;
  return m;
}

Stream* lookup(gzFile g) {
  std::lock_guard<std::mutex> lock(map_mutex());
  auto it = open_files().find(g);
  return it == open_files().end() ? nullptr : it->second.get();
}

std::unique_ptr<Stream> detach(gzFile g) {
  std::lock_guard<std::mutex> lock(map_mutex());
  auto it = open_files().find(g);
  if (it == open_files().end()) return nullptr;
  auto s = std::move(it->second);
  open_files().erase(it);
  return s;
}

bool ends_with_niigz(const char* path) {
  if (!path) return false;
  const size_t n = std::strlen(path);
  return n >= 7 && std::strcmp(path + n - 7, ".nii.gz") == 0;
}

const char* base_name(const char* path) {
  const char* slash = std::strrchr(path, '/');
  return slash ? (slash + 1) : path;
}

bool is_pipeline_intermediate(const char* base) {
  return std::strcmp(base, "brain_pve_1.nii.gz") == 0 ||
         std::strcmp(base, "gm_to_template_warp.nii.gz") == 0 ||
         std::strcmp(base, "gm_JAC_nl.nii.gz") == 0 ||
         std::strcmp(base, "template_GM.nii.gz") == 0;
}

std::string mirror_path_for(const char* path) {
  const char* dir = std::getenv("CPU18_RAW_DIR");
  if (!dir || !*dir) return {};
  const char* b = base_name(path);
  if (!is_pipeline_intermediate(b)) return {};
  return std::string(dir) + "/" + b + ".raw";
}

bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return v && v[0] != '\0' && v[0] != '0';
}

bool env_default_on(const char* name) {
  const char* v = std::getenv(name);
  return !(v && v[0] == '0');
}

#define NEXT_FN(f)                                                        \
  ([]() {                                                                 \
    static auto fn = reinterpret_cast<decltype(&f)>(dlsym(RTLD_NEXT, #f)); \
    return fn;                                                            \
  }())

std::string source_identity_key(const char* src_path) {
  if (!src_path || !*src_path) return {};
  struct stat st{};
  if (::stat(src_path, &st) != 0 || !S_ISREG(st.st_mode)) return {};
#if defined(__APPLE__)
  const auto mt = st.st_mtimespec;
#else
  const auto mt = st.st_mtim;
#endif
  return std::to_string(static_cast<uint64_t>(st.st_dev)) + ":" +
         std::to_string(static_cast<uint64_t>(st.st_ino)) + ":" +
         std::to_string(static_cast<uint64_t>(st.st_size)) + ":" +
         std::to_string(static_cast<int64_t>(mt.tv_sec)) + ":" +
         std::to_string(static_cast<int64_t>(mt.tv_nsec));
}

void publish_raw_mirror_atomic(const std::string& mpath, const char* src_path,
                               const unsigned char* data, size_t len) {
  if (mpath.empty() || !src_path || !data || len == 0) return;
  const std::string src_key = source_identity_key(src_path);
  if (src_key.empty()) return;
  static std::atomic<uint64_t> tmp_seq{0};
  const uint64_t seq = tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
  const std::string tmp =
      mpath + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);
  FILE* mf = std::fopen(tmp.c_str(), "wb");
  if (!mf) return;
  const bool wr_ok = (std::fwrite(data, 1, len, mf) == len);
  struct stat raw_st{};
  const bool st_ok = wr_ok && (::fflush(mf) == 0) && (::fstat(::fileno(mf), &raw_st) == 0);
  const bool cl_ok = (std::fclose(mf) == 0);
  if (st_ok && cl_ok) {
    const std::string meta_path = mpath + ".meta";
    const std::string full_key = src_key + ":" +
        std::to_string(static_cast<uint64_t>(raw_st.st_dev)) + ":" +
        std::to_string(static_cast<uint64_t>(raw_st.st_ino)) + "\n";
    std::remove(meta_path.c_str());
    if (std::rename(tmp.c_str(), mpath.c_str()) != 0) {
      std::remove(tmp.c_str());
      return;
    }
    const std::string mtmp = tmp + ".meta";
    FILE* kf = std::fopen(mtmp.c_str(), "wb");
    if (kf) {
      const bool kwr = (std::fwrite(full_key.data(), 1, full_key.size(), kf) == full_key.size());
      const bool kcl = (std::fclose(kf) == 0);
      if (kwr && kcl) {
        if (std::rename(mtmp.c_str(), meta_path.c_str()) != 0) std::remove(mtmp.c_str());
      } else {
        std::remove(mtmp.c_str());
      }
    }
  } else {
    std::remove(tmp.c_str());
  }
}

bool load_raw_mirror(const std::string& mpath, const char* src_path, Stream& s) {
  if (mpath.empty() || !src_path) return false;
  const std::string src_key = source_identity_key(src_path);
  if (src_key.empty()) return false;
  // Open raw first and bind fstat(fd) dev:ino into the expected metadata key so
  // concurrent replacement can never pair an old raw inode with new metadata or vice versa.
  const int fd = ::open(mpath.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    ::close(fd);
    return false;
  }
  const std::string expected = src_key + ":" +
      std::to_string(static_cast<uint64_t>(st.st_dev)) + ":" +
      std::to_string(static_cast<uint64_t>(st.st_ino)) + "\n";
  const std::string meta_path = mpath + ".meta";
  FILE* kf = std::fopen(meta_path.c_str(), "rb");
  if (!kf) {
    ::close(fd);
    return false;
  }
  char got[224]{};
  const size_t nread = std::fread(got, 1, sizeof(got) - 1, kf);
  std::fclose(kf);
  if (nread != expected.size() || std::memcmp(got, expected.data(), nread) != 0) {
    ::close(fd);
    return false;
  }
  const size_t sz = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return false;
  s.buf = static_cast<unsigned char*>(mapped);
  s.len = sz;
  s.cap = sz;
  s.pos = 0;
  s.is_mmap = true;
  return true;
}

bool decompress_with_libdeflate(const char* path, Stream& s) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
  long fsz = std::ftell(f);
  if (fsz < 18 || fsz > (512L << 20) || std::fseek(f, 0, SEEK_SET) != 0) {
    std::fclose(f);
    return false;
  }
  const size_t clen = static_cast<size_t>(fsz);
  std::vector<unsigned char> comp(clen);
  if (std::fread(comp.data(), 1, clen, f) != clen) { std::fclose(f); return false; }
  std::fclose(f);
  if (comp[0] != 0x1f || comp[1] != 0x8b) return false;

  static thread_local struct DecompHolder {
    struct libdeflate_decompressor* d = nullptr;
    ~DecompHolder() { if (d) libdeflate_free_decompressor(d); }
  } dholder;
  if (!dholder.d) dholder.d = libdeflate_alloc_decompressor();
  if (!dholder.d) return false;

  uint32_t isize = static_cast<uint32_t>(comp[clen - 4]) |
                   (static_cast<uint32_t>(comp[clen - 3]) << 8) |
                   (static_cast<uint32_t>(comp[clen - 2]) << 16) |
                   (static_cast<uint32_t>(comp[clen - 1]) << 24);

  // Fast path: single-member gzip (exact pre-sized malloc!)
  if (isize > 0 && isize <= (512U << 20)) {
    auto* out = static_cast<unsigned char*>(std::malloc(isize));
    if (out) {
      size_t actual_in = 0, actual_out = 0;
      const libdeflate_result r = libdeflate_gzip_decompress_ex(
          dholder.d, comp.data(), clen, out, isize, &actual_in, &actual_out);
      if (r == LIBDEFLATE_SUCCESS && actual_in == clen) {
        s.buf = out;
        s.len = actual_out;
        s.cap = isize;
        s.pos = 0;
        s.is_mmap = false;
        return true;
      }
      // Multi-member RFC 1952 stream: keep first member and decode remaining members!
      if (r == LIBDEFLATE_SUCCESS && actual_in > 0 && actual_in < clen) {
        std::vector<unsigned char> acc;
        acc.reserve(std::min<size_t>(512ULL << 20, actual_out * 8ULL));
        acc.insert(acc.end(), out, out + actual_out);
        std::free(out);
        size_t in_pos = actual_in;
        std::vector<unsigned char> tmp(std::max<size_t>(actual_out * 2ULL, 512ULL << 10));
        bool multi_ok = true;
        while (in_pos < clen) {
          if (clen - in_pos < 18 || comp[in_pos] != 0x1f || comp[in_pos + 1] != 0x8b) {
            multi_ok = false;
            break;
          }
          size_t m_in = 0, m_out = 0;
          libdeflate_result mr = libdeflate_gzip_decompress_ex(
              dholder.d, comp.data() + in_pos, clen - in_pos, tmp.data(), tmp.size(), &m_in, &m_out);
          while (mr == LIBDEFLATE_INSUFFICIENT_SPACE && tmp.size() < (256ULL << 20)) {
            tmp.resize(std::min<size_t>(tmp.size() * 2ULL, 256ULL << 20));
            mr = libdeflate_gzip_decompress_ex(
                dholder.d, comp.data() + in_pos, clen - in_pos, tmp.data(), tmp.size(), &m_in, &m_out);
          }
          if (mr != LIBDEFLATE_SUCCESS || m_in == 0 || acc.size() + m_out > (512ULL << 20)) {
            multi_ok = false;
            break;
          }
          acc.insert(acc.end(), tmp.data(), tmp.data() + m_out);
          in_pos += m_in;
        }
        if (multi_ok && in_pos == clen && !acc.empty()) {
          auto* final_buf = static_cast<unsigned char*>(std::malloc(acc.size()));
          if (final_buf) {
            std::memcpy(final_buf, acc.data(), acc.size());
            s.buf = final_buf;
            s.len = acc.size();
            s.cap = acc.size();
            s.pos = 0;
            s.is_mmap = false;
            return true;
          }
        }
        return false;
      }
      std::free(out);
    }
  }
  return false;
}

// Multi-member-safe RFC 1952 zlib inflate audit against original uncompressed buffer
// Streams bounded uInt chunks so >= 4 GiB and empty buffers never truncate or pass nullptr next_out.
bool audit_gzip_members(const std::vector<const unsigned char*>& chunks,
                        const std::vector<size_t>& chunk_lens,
                        const unsigned char* orig, size_t orig_len) {
  size_t total_comp = 0;
  for (size_t l : chunk_lens) total_comp += l;
  std::vector<unsigned char> joined;
  joined.reserve(total_comp);
  for (size_t i = 0; i < chunks.size(); ++i) {
    joined.insert(joined.end(), chunks[i], chunks[i] + chunk_lens[i]);
  }
  z_stream z{};
  if (inflateInit2(&z, 31) != Z_OK) return false;
  constexpr size_t kStep = 1u << 24;  // 16 MiB bounded chunk
  std::vector<unsigned char> outbuf(kStep);
  size_t in_pos = 0;
  size_t out_pos = 0;
  unsigned char dummy_in = 0;
  while (true) {
    if (z.avail_in == 0 && in_pos < joined.size()) {
      const size_t n_in = std::min(kStep, joined.size() - in_pos);
      z.next_in = joined.data() + in_pos;
      z.avail_in = static_cast<uInt>(n_in);
      in_pos += n_in;
    } else if (z.avail_in == 0) {
      z.next_in = &dummy_in;
    }
    z.next_out = outbuf.data();
    z.avail_out = static_cast<uInt>(outbuf.size());
    const int r = inflate(&z, Z_NO_FLUSH);
    const size_t produced = outbuf.size() - static_cast<size_t>(z.avail_out);
    if (produced > 0) {
      if (out_pos + produced > orig_len ||
          std::memcmp(outbuf.data(), orig + out_pos, produced) != 0) {
        inflateEnd(&z);
        return false;
      }
      out_pos += produced;
    }
    if (r == Z_STREAM_END) {
      if (z.avail_in == 0 && in_pos == joined.size()) break;
      if (inflateReset(&z) != Z_OK) { inflateEnd(&z); return false; }
      continue;
    }
    if (r != Z_OK) { inflateEnd(&z); return false; }
  }
  return (inflateEnd(&z) == Z_OK) && (in_pos == joined.size()) && (z.avail_in == 0) && (out_pos == orig_len);
}

}  // namespace

namespace {
gzFile try_open_interposed(const char* path, const char* mode) {
  if (!path || !mode || !ends_with_niigz(path)) return nullptr;
  if (mode[0] == 'w' && env_on("CPU18_WRITE")) {
    auto s = std::make_unique<Stream>();
    s->is_write = true;
    s->path = path;
    s->file = std::fopen(path, "wb");
    if (!s->file) return nullptr;
    gzFile g = &s->handle;
    std::lock_guard<std::mutex> lock(map_mutex());
    open_files()[g] = std::move(s);
    return g;
  }
  if (mode[0] == 'r' && env_on("CPU18_READ")) {
    auto s = std::make_unique<Stream>();
    s->is_write = false;
    s->path = path;
    const std::string mpath = mirror_path_for(path);
    bool ok = load_raw_mirror(mpath, path, *s);
    if (!ok) {
      ok = decompress_with_libdeflate(path, *s);
      if (ok && !mpath.empty()) {
        publish_raw_mirror_atomic(mpath, path, s->buf, s->len);
      }
    }
    if (ok) {
      gzFile g = &s->handle;
      std::lock_guard<std::mutex> lock(map_mutex());
      open_files()[g] = std::move(s);
      return g;
    }
  }
  return nullptr;
}

int64_t seek_interposed(Stream* s, int64_t offset, int whence) {
  int64_t target = 0;
  if (whence == SEEK_SET) target = offset;
  else if (whence == SEEK_CUR) target = static_cast<int64_t>(s->pos) + offset;
  else return -1;
  if (target < 0) return -1;
  if (s->is_write) {
    if (static_cast<size_t>(target) < s->pos || !s->grow(static_cast<size_t>(target))) return -1;
    if (static_cast<size_t>(target) > s->pos) {
      std::memset(s->buf + s->pos, 0, static_cast<size_t>(target) - s->pos);
    }
    s->pos = static_cast<size_t>(target);
    if (s->pos > s->len) s->len = s->pos;
  } else {
    s->pos = (static_cast<size_t>(target) <= s->len) ? static_cast<size_t>(target) : s->len;
  }
  return static_cast<int64_t>(s->pos);
}

int close_interposed(std::unique_ptr<Stream> s);
}  // namespace

extern "C" gzFile gzopen(const char* path, const char* mode) {
  if (gzFile g = try_open_interposed(path, mode)) return g;
  return NEXT_FN(gzopen)(path, mode);
}

extern "C" gzFile gzopen64(const char* path, const char* mode) {
  if (gzFile g = try_open_interposed(path, mode)) return g;
  return NEXT_FN(gzopen64)(path, mode);
}

extern "C" int gzbuffer(gzFile g, unsigned size) {
  return lookup(g) ? 0 : NEXT_FN(gzbuffer)(g, size);
}

extern "C" int gzread(gzFile g, void* buf, unsigned len) {
  auto* s = lookup(g);
  if (!s) return NEXT_FN(gzread)(g, buf, len);
  if (s->is_write || len > static_cast<unsigned>(INT_MAX)) return -1;
  const size_t avail = (s->pos < s->len) ? (s->len - s->pos) : 0;
  const size_t take = (len < avail) ? len : avail;
  if (take > 0) {
    std::memcpy(buf, s->buf + s->pos, take);
    s->pos += take;
  }
  return static_cast<int>(take);
}

extern "C" int gzwrite(gzFile g, const void* data, unsigned len) {
  auto* s = lookup(g);
  if (!s) return NEXT_FN(gzwrite)(g, data, len);
  if (!s->is_write || len > static_cast<unsigned>(INT_MAX)) return 0;
  if (!s->grow(s->pos + len)) return 0;
  std::memcpy(s->buf + s->pos, data, len);
  s->pos += len;
  if (s->pos > s->len) s->len = s->pos;
  return static_cast<int>(len);
}

extern "C" z_off_t gztell(gzFile g) {
  auto* s = lookup(g);
  return s ? static_cast<z_off_t>(s->pos) : NEXT_FN(gztell)(g);
}

extern "C" z_off64_t gztell64(gzFile g) {
  auto* s = lookup(g);
  return s ? static_cast<z_off64_t>(s->pos) : NEXT_FN(gztell64)(g);
}

extern "C" z_off_t gzseek(gzFile g, z_off_t offset, int whence) {
  auto* s = lookup(g);
  return s ? static_cast<z_off_t>(seek_interposed(s, static_cast<int64_t>(offset), whence))
           : NEXT_FN(gzseek)(g, offset, whence);
}

extern "C" z_off64_t gzseek64(gzFile g, z_off64_t offset, int whence) {
  auto* s = lookup(g);
  return s ? static_cast<z_off64_t>(seek_interposed(s, static_cast<int64_t>(offset), whence))
           : NEXT_FN(gzseek64)(g, offset, whence);
}

extern "C" int gzeof(gzFile g) {
  auto* s = lookup(g);
  if (!s) return NEXT_FN(gzeof)(g);
  return (!s->is_write && s->pos >= s->len) ? 1 : 0;
}

extern "C" int gzgetc(gzFile g) {
  auto* s = lookup(g);
  if (!s) return NEXT_FN(gzgetc)(g);
  if (s->is_write || s->pos >= s->len) return -1;
  return static_cast<int>(s->buf[s->pos++]);
}

extern "C" char* gzgets(gzFile g, char* buf, int len) {
  auto* s = lookup(g);
  if (!s) return NEXT_FN(gzgets)(g, buf, len);
  if (s->is_write || !buf || len <= 0 || s->pos >= s->len) return nullptr;
  int i = 0;
  while (i + 1 < len && s->pos < s->len) {
    char c = static_cast<char>(s->buf[s->pos++]);
    buf[i++] = c;
    if (c == '\n') break;
  }
  buf[i] = '\0';
  return buf;
}

extern "C" int gzflush(gzFile g, int flush) {
  return lookup(g) ? Z_OK : NEXT_FN(gzflush)(g, flush);
}

namespace {
int close_interposed(std::unique_ptr<Stream> s) {
  if (!s->is_write) return Z_OK;

  // Parallel RFC 1952 multi-member libdeflate compression for buffers >= 512 KB when not nested!
  int nchunks = 1;
#ifdef _OPENMP
  if (env_default_on("CPU23_PAR_GZIP") && s->len >= (512ULL << 10) && !omp_in_parallel()) {
    const int max_t = omp_get_max_threads();
    if (max_t >= 2) {
      const int max_by_sz = static_cast<int>(s->len / (128ULL << 10));
      nchunks = std::min(std::min(8, max_t), max_by_sz);
      if (nchunks < 2) nchunks = 1;
    }
  }
#endif

  bool ok = true;
  if (nchunks >= 2) {
    std::vector<std::unique_ptr<unsigned char[]>> outs(static_cast<size_t>(nchunks));
    std::vector<size_t> out_lens(static_cast<size_t>(nchunks), 0);
    std::atomic<int> comp_err{0};

    #pragma omp parallel for schedule(static) num_threads(nchunks)
    for (int c = 0; c < nchunks; ++c) {
      static thread_local struct CompHolder23 {
        struct libdeflate_compressor* c = nullptr;
        ~CompHolder23() { if (c) libdeflate_free_compressor(c); }
      } cholder;
      if (!cholder.c) cholder.c = libdeflate_alloc_compressor(1);
      const size_t beg = (s->len * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
      const size_t end = (s->len * static_cast<size_t>(c + 1)) / static_cast<size_t>(nchunks);
      const size_t clen = end - beg;
      if (!cholder.c || clen == 0) {
        if (clen > 0) comp_err.store(1, std::memory_order_relaxed);
        continue;
      }
      const size_t bound = libdeflate_gzip_compress_bound(cholder.c, clen);
      outs[static_cast<size_t>(c)].reset(new unsigned char[bound]);
      const size_t m = libdeflate_gzip_compress(
          cholder.c, s->buf + beg, clen, outs[static_cast<size_t>(c)].get(), bound);
      if (m == 0) comp_err.store(1, std::memory_order_relaxed);
      out_lens[static_cast<size_t>(c)] = m;
    }

    if (comp_err.load(std::memory_order_acquire) != 0) {
      ok = false;
    } else {
      for (int c = 0; c < nchunks; ++c) {
        const size_t m = out_lens[static_cast<size_t>(c)];
        if (m > 0 && std::fwrite(outs[static_cast<size_t>(c)].get(), 1, m, s->file) != m) {
          ok = false;
          break;
        }
      }
    }
    if (std::fclose(s->file) != 0) ok = false;

    if (ok) {
      const std::string mpath = mirror_path_for(s->path.c_str());
      if (!mpath.empty()) publish_raw_mirror_atomic(mpath, s->path.c_str(), s->buf, s->len);
    }
    if (ok && env_on("CPU18_AUDIT")) {
      std::vector<const unsigned char*> ptrs(static_cast<size_t>(nchunks));
      for (int c = 0; c < nchunks; ++c) ptrs[static_cast<size_t>(c)] = outs[static_cast<size_t>(c)].get();
      if (!audit_gzip_members(ptrs, out_lens, s->buf, s->len)) std::abort();
    }
    return ok ? Z_OK : Z_ERRNO;
  }

  // Single-member path (small buffers, nested OMP, or CPU23_PAR_GZIP=0)
  static thread_local struct CompHolder {
    struct libdeflate_compressor* c = nullptr;
    ~CompHolder() { if (c) libdeflate_free_compressor(c); }
  } cholder;
  if (!cholder.c) cholder.c = libdeflate_alloc_compressor(1);

  const size_t bound = cholder.c ? libdeflate_gzip_compress_bound(cholder.c, s->len) : 0;
  std::unique_ptr<unsigned char[]> out(bound ? new unsigned char[bound] : nullptr);
  const size_t m =
      (cholder.c && out) ? libdeflate_gzip_compress(cholder.c, s->buf, s->len, out.get(), bound) : 0;
  ok = (m > 0) && (std::fwrite(out.get(), 1, m, s->file) == m);
  if (std::fclose(s->file) != 0) ok = false;

  if (ok) {
    const std::string mpath = mirror_path_for(s->path.c_str());
    if (!mpath.empty()) {
      publish_raw_mirror_atomic(mpath, s->path.c_str(), s->buf, s->len);
    }
  }
  if (ok && env_on("CPU18_AUDIT")) {
    std::vector<const unsigned char*> ptrs = {out.get()};
    std::vector<size_t> lens = {m};
    if (!audit_gzip_members(ptrs, lens, s->buf, s->len)) std::abort();
  }
  return ok ? Z_OK : Z_ERRNO;
}
}  // namespace

extern "C" int gzclose(gzFile g) {
  auto s = detach(g);
  return s ? close_interposed(std::move(s)) : NEXT_FN(gzclose)(g);
}

extern "C" int gzclose_r(gzFile g) {
  auto s = detach(g);
  return s ? close_interposed(std::move(s)) : NEXT_FN(gzclose_r)(g);
}

extern "C" int gzclose_w(gzFile g) {
  auto s = detach(g);
  return s ? close_interposed(std::move(s)) : NEXT_FN(gzclose_w)(g);
}
