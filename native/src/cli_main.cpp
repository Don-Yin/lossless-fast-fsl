// Standalone C++17 CLI for bit-exact FSL 6.0.7.18 VBM acceleration.
// Subcommands:
//   lossless-fast-fsl vbm  --in <brain.nii.gz> --ref <template_gm.nii.gz> --out <dir> [--threads N]
//   lossless-fast-fsl fast --in <brain.nii.gz> --out-prefix <prefix> [--threads N]
//
// Zero Python or PyTorch runtime dependencies.

#include "fast_driver.hpp"

#include <fcntl.h>
#if defined(__linux__)
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
extern char** environ;
}

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

constexpr const char* kVersion = "1.0.0";
constexpr const char* kDefaultConfig = "GM_2_MNI152GM_2mm.cnf";
constexpr const char* kDefaultSigma = "3.397287201";

double elapsed_s(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

fs::path self_exe_dir() {
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return fs::path(buf).parent_path();
  }
  return fs::current_path();
}

struct ShmGuard {
  fs::path dir;
  ~ShmGuard() {
    if (!dir.empty()) {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  }
};

struct StageEnv {
  std::map<std::string, std::string> kv;

  void init_from_current() {
    for (char** ep = ::environ; ep && *ep; ++ep) {
      const char* eq = std::strchr(*ep, '=');
      if (!eq) continue;
      std::string k(*ep, static_cast<size_t>(eq - *ep));
      // Strip stale tuning/preload flags inherited from parent shell
      if (k == "OMP_PLACES" || k == "OMP_WAIT_POLICY" || k == "GOMP_SPINCOUNT" || k == "LD_PRELOAD") {
        continue;
      }
      kv[std::move(k)] = std::string(eq + 1);
    }
  }

  std::vector<std::string> serialize() const {
    std::vector<std::string> out;
    out.reserve(kv.size());
    for (const auto& [k, v] : kv) out.push_back(k + "=" + v);
    return out;
  }
};

double run_child_logged(const std::vector<std::string>& argv,
                        const StageEnv& env,
                        const fs::path& log_path
#if defined(__linux__)
                        , const cpu_set_t* restore_affinity = nullptr
#endif
                        ) {
  const auto t0 = Clock::now();
  const int log_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (log_fd < 0) {
    throw std::runtime_error("Cannot open stage log file: " + log_path.string());
  }

  std::vector<char*> c_argv;
  c_argv.reserve(argv.size() + 1);
  for (const auto& s : argv) c_argv.push_back(const_cast<char*>(s.c_str()));
  c_argv.push_back(nullptr);

  std::vector<std::string> env_strs = env.serialize();
  std::vector<char*> c_envp;
  c_envp.reserve(env_strs.size() + 1);
  for (auto& s : env_strs) c_envp.push_back(const_cast<char*>(s.c_str()));
  c_envp.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(log_fd);
    throw std::runtime_error("fork() failed launching: " + argv.front());
  }
  if (pid == 0) {
#if defined(__linux__)
    // Restore pre-OpenMP CPU affinity so libgomp's OMP_PROC_BIND=close pinning of
    // thread 0 to a single core does not trap child stages onto 1 CPU core.
    if (restore_affinity != nullptr) {
      (void)::sched_setaffinity(0, sizeof(cpu_set_t), restore_affinity);
    }
#endif
    ::dup2(log_fd, STDOUT_FILENO);
    ::dup2(log_fd, STDERR_FILENO);
    ::close(log_fd);
    ::execve(c_argv[0], c_argv.data(), c_envp.data());
    std::perror("execve");
    ::_exit(127);
  }
  ::close(log_fd);

  int status = 0;
  if (::waitpid(pid, &status, 0) < 0) {
    throw std::runtime_error("waitpid() failed for: " + argv.front());
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    throw std::runtime_error("Stage failed (" + argv.front() + "), see log: " + log_path.string());
  }
  return elapsed_s(t0);
}

void print_usage() {
  std::cout
      << "lossless-fast-fsl " << kVersion
      << " (bit-exact CPU acceleration for FSL 6.0.7.18 VBM)\n\n"
      << "Usage:\n"
      << "  lossless-fast-fsl vbm  --in <brain.nii.gz> --ref <template_gm.nii.gz> --out <out_dir> [options]\n"
      << "  lossless-fast-fsl fast --in <brain.nii.gz> --out-prefix <prefix> [options]\n\n"
      << "Options:\n"
      << "  --threads N          OpenMP thread count per scan (default: 1)\n"
      << "  --config FILE        FNIRT config name/path (default: " << kDefaultConfig << ")\n"
      << "  --sigma FLOAT        Gaussian smoothing sigma in mm (default: " << kDefaultSigma << ")\n"
      << "  --sync-writes        Write all 8 FAST volumes synchronously before FLIRT\n"
      << "  --no-raw-handoff     Disable /dev/shm uncompressed handoff between stages\n"
      << "  --profile            Write stage timings JSON to <out>/timings.json\n"
      << "  --version            Print version and exit\n"
      << "  --help               Print this help and exit\n";
}

int cmd_fast(int argc, char** argv) {
  lossless_fsl::FastOptions opts;
  opts.nthreads = 1;
  opts.defer_non_pve1_writes = false;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
      return argv[++i];
    };
    if (arg == "--in") opts.brain_path = need("--in");
    else if (arg == "--out-prefix") opts.out_prefix = need("--out-prefix");
    else if (arg == "--threads") opts.nthreads = std::stoi(need("--threads"));
    else if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
    else throw std::runtime_error("Unknown argument for fast: " + arg);
  }
  if (opts.brain_path.empty() || opts.out_prefix.empty()) {
    throw std::runtime_error("fast requires --in and --out-prefix");
  }

  auto res = lossless_fsl::run_fast_vbm(opts);
  std::cout << std::fixed << std::setprecision(3)
            << "FAST completed in " << res.timings.total_s << " s (threads=" << opts.nthreads << ")\n";
  return 0;
}

int cmd_vbm(int argc, char** argv) {
  std::string brain_path;
  std::string ref_path;
  std::string out_dir_str;
  std::string config_name = kDefaultConfig;
  std::string sigma_str = kDefaultSigma;
  int nthreads = 1;
  bool sync_writes = false;
  bool use_raw_handoff = true;
  bool write_profile = false;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
      return argv[++i];
    };
    if (arg == "--in") brain_path = need("--in");
    else if (arg == "--ref") ref_path = need("--ref");
    else if (arg == "--out") out_dir_str = need("--out");
    else if (arg == "--threads") nthreads = std::stoi(need("--threads"));
    else if (arg == "--config") config_name = need("--config");
    else if (arg == "--sigma") sigma_str = need("--sigma");
    else if (arg == "--sync-writes") sync_writes = true;
    else if (arg == "--no-raw-handoff") use_raw_handoff = false;
    else if (arg == "--profile") write_profile = true;
    else if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
    else throw std::runtime_error("Unknown argument for vbm: " + arg);
  }
  if (brain_path.empty() || ref_path.empty() || out_dir_str.empty()) {
    throw std::runtime_error("vbm requires --in, --ref, and --out");
  }
  if (nthreads < 1) nthreads = 1;

  const fs::path bin_dir = self_exe_dir();
  const fs::path lib_dir = (bin_dir.parent_path() / "lib");
  const fs::path flirt_bin = bin_dir / "lossless-fast-fsl-flirt";
  const fs::path fnirt_bin = bin_dir / "lossless-fast-fsl-fnirt";
  const fs::path post_bin = bin_dir / "lossless-fast-fsl-post";
  const fs::path gzip_so = lib_dir / "liblossless_gzip_rw.so";
  for (const auto& p : {flirt_bin, fnirt_bin, post_bin, gzip_so}) {
    if (!fs::exists(p)) {
      throw std::runtime_error("Missing built artifact: " + p.string() + " (run `make` first)");
    }
  }

  const fs::path out_dir(out_dir_str);
  const fs::path fast_dir = out_dir / "fast";
  const fs::path vbm_dir = out_dir / "vbm";
  const fs::path log_dir = out_dir / "logs";
  fs::create_directories(fast_dir);
  fs::create_directories(vbm_dir);
  fs::create_directories(log_dir);

  ShmGuard shm_guard;
  if (use_raw_handoff) {
    fs::path shm_base = fs::exists("/dev/shm") ? fs::path("/dev/shm") : fs::temp_directory_path();
    shm_guard.dir = shm_base / ("lossless_fast_fsl_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(shm_guard.dir, ec);
    fs::create_directories(shm_guard.dir);
  }

  const auto t_total = Clock::now();

#if defined(__linux__)
  // Reconstruct the full pre-OpenMP CPU affinity mask (libgomp binds thread 0 to
  // place 0 in its shared-library constructor when OMP_PROC_BIND is set).
  cpu_set_t orig_affinity;
  CPU_ZERO(&orig_affinity);
  bool have_affinity = (::sched_getaffinity(0, sizeof(cpu_set_t), &orig_affinity) == 0);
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
      orig_affinity = omp_set;
      have_affinity = true;
    }
  }
#endif
  const cpu_set_t* affinity_ptr = have_affinity ? &orig_affinity : nullptr;
#endif

  // Stage 1: FAST (overlap 7 auxiliary NIfTI writes with FLIRT when >=2 threads unless --sync-writes)
  lossless_fsl::FastOptions fopts;
  fopts.brain_path = brain_path;
  fopts.out_prefix = (fast_dir / "brain").string();
  fopts.nthreads = nthreads;
  fopts.raw_dir = shm_guard.dir.string();
  fopts.defer_non_pve1_writes = (!sync_writes && nthreads >= 2);

  lossless_fsl::FastResult fast_res = lossless_fsl::run_fast_vbm(fopts);
#if defined(__linux__)
  // Restore main thread affinity immediately after FAST so child stages & any background
  // work can schedule across the full CPU allocation.
  if (have_affinity) {
    (void)::sched_setaffinity(0, sizeof(cpu_set_t), &orig_affinity);
  }
#endif

  const fs::path gm_pve = fast_dir / "brain_pve_1.nii.gz";
  const fs::path aff_mat = vbm_dir / "gm_to_template.mat";
  const fs::path warp_base = vbm_dir / "gm_to_template_warp";
  const fs::path warp_gz = vbm_dir / "gm_to_template_warp.nii.gz";
  const fs::path jac_base = vbm_dir / "gm_JAC_nl";
  const fs::path jac_gz = vbm_dir / "gm_JAC_nl.nii.gz";
  const fs::path reg_gz = vbm_dir / "gm_to_template.nii.gz";
  const fs::path msf_path = vbm_dir / "gm_to_template_warp.msf";
  const fs::path mod_gz = vbm_dir / "gm_to_template_mod.nii.gz";
  const fs::path mod_s8_gz = vbm_dir / "gm_to_template_mod_s8.nii.gz";

  auto make_env = [&](const std::string& spincount) -> StageEnv {
    StageEnv e;
    e.init_from_current();
    e.kv["OMP_NUM_THREADS"] = std::to_string(nthreads);
    e.kv["OMP_PROC_BIND"] = "close";
    e.kv["GOMP_SPINCOUNT"] = spincount;
    e.kv["FSL_NUM_THREADS"] = "1";
    e.kv["OPENBLAS_NUM_THREADS"] = "1";
    e.kv["MKL_NUM_THREADS"] = "1";
    e.kv["FSLOUTPUTTYPE"] = "NIFTI_GZ";
    e.kv["LD_PRELOAD"] = gzip_so.string();
    e.kv["CPU18_WRITE"] = "1";
    e.kv["CPU18_READ"] = "1";
    e.kv["CPU23_PAR_GZIP"] = "1";
    if (!shm_guard.dir.empty()) {
      e.kv["CPU18_RAW_DIR"] = shm_guard.dir.string();
    }
    const std::string prev_ld = e.kv.count("LD_LIBRARY_PATH") ? e.kv["LD_LIBRARY_PATH"] : "";
    e.kv["LD_LIBRARY_PATH"] = prev_ld.empty() ? lib_dir.string() : (lib_dir.string() + ":" + prev_ld);
    return e;
  };

  double flirt_s = 0.0, fnirt_s = 0.0, post_s = 0.0, join_s = 0.0;
  try {
    // Stage 2: FLIRT
    {
      StageEnv e = make_env("200000");
      flirt_s = run_child_logged(
          {flirt_bin.string(), "-ref", ref_path, "-in", gm_pve.string(), "-omat", aff_mat.string()},
          e, log_dir / "flirt.log"
#if defined(__linux__)
          , affinity_ptr
#endif
          );
    }

    // Stage 3: FNIRT
    {
      StageEnv e = make_env("200000");
      if (nthreads >= 2 && !fopts.defer_non_pve1_writes) {
        e.kv["OMP_WAIT_POLICY"] = "ACTIVE";
      }
      e.kv["WARPFNS_OMP_AUTO"] = "1";
      e.kv["FNIRT_DIRECT_SELL"] = "1";
      e.kv["FNIRT_RESEARCH_WIDE_GEOMETRY"] = "1";
      e.kv["FNIRT_RESEARCH_WIDE_FMA"] = "0";
      fnirt_s = run_child_logged(
          {
              fnirt_bin.string(),
              "--in=" + gm_pve.string(),
              "--aff=" + aff_mat.string(),
              "--cout=" + warp_base.string(),
              "--config=" + config_name,
              "--ref=" + ref_path,
              "--jout=" + jac_base.string(),
              "--logout=" + (log_dir / "fnirt.log").string(),
          },
          e, log_dir / "fnirt_stdout.log"
#if defined(__linux__)
          , affinity_ptr
#endif
          );
    }

    // Stage 4: Post-FNIRT (warp + Jacobian modulation + 8 mm smoothing + .msf)
    {
      StageEnv e = make_env("50000");
      e.kv["WARPFNS_OMP_AUTO"] = "1";
      const fs::path post_prof = log_dir / "post_profile.json";
      post_s = run_child_logged(
          {
              post_bin.string(),
              gm_pve.string(), ref_path, warp_gz.string(), jac_gz.string(), sigma_str,
              reg_gz.string(), msf_path.string(), mod_gz.string(), mod_s8_gz.string(),
              post_prof.string(),
          },
          e, log_dir / "post_vbm.log"
#if defined(__linux__)
          , affinity_ptr
#endif
          );
    }
  } catch (...) {
    if (fast_res.async_handle) {
      try { (void)fast_res.async_handle->join(); } catch (...) {}
    }
    throw;
  }

  if (fast_res.async_handle) {
    join_s = fast_res.async_handle->join();
  }
  const double total_s = elapsed_s(t_total);

  std::cout << std::fixed << std::setprecision(3)
            << "VBM completed in " << total_s << " s "
            << "(FAST=" << fast_res.timings.total_s
            << " FLIRT=" << flirt_s
            << " FNIRT=" << fnirt_s
            << " Post=" << post_s
            << " async_join=" << join_s
            << " threads=" << nthreads << ")\n";

  if (write_profile) {
    std::ofstream pf(out_dir / "timings.json");
    pf << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"version\": \"" << kVersion << "\",\n"
       << "  \"nthreads\": " << nthreads << ",\n"
       << "  \"fast_s\": " << fast_res.timings.total_s << ",\n"
       << "  \"flirt_s\": " << flirt_s << ",\n"
       << "  \"fnirt_s\": " << fnirt_s << ",\n"
       << "  \"post_s\": " << post_s << ",\n"
       << "  \"fast_async_join_wait_s\": " << join_s << ",\n"
       << "  \"total_s\": " << total_s << "\n"
       << "}\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      print_usage();
      return 1;
    }
    const std::string sub = argv[1];
    if (sub == "--version" || sub == "-V") {
      std::cout << "lossless-fast-fsl " << kVersion << "\n";
      return 0;
    }
    if (sub == "--help" || sub == "-h") {
      print_usage();
      return 0;
    }
    if (sub == "vbm") return cmd_vbm(argc, argv);
    if (sub == "fast") return cmd_fast(argc, argv);
    std::cerr << "Unknown subcommand: " << sub << "\n";
    print_usage();
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
