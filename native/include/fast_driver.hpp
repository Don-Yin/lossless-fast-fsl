#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace lossless_fsl {

struct FastOptions {
  std::string brain_path;
  std::string out_prefix;
  int nthreads = 1;
  std::string raw_dir;              // Optional /dev/shm dir for zero-gzip brain_pve_1 handoff
  bool defer_non_pve1_writes = false;
};

struct FastTimings {
  double total_s = 0.0;
  double read_and_prep_s = 0.0;
  double kmeans_s = 0.0;
  double bias_inputs_s = 0.0;
  double convolve_s = 0.0;
  double bias_finish_s = 0.0;
  double tanaka_s = 0.0;
  double means_s = 0.0;
  double pvclass_s = 0.0;
  double pve_s = 0.0;
  double write_nii_s = 0.0;
  double async_join_wait_s = 0.0;
};

struct FastAsyncHandle {
  std::thread worker;
  int err_code = 0;
  bool active = false;

  FastAsyncHandle() = default;
  FastAsyncHandle(const FastAsyncHandle&) = delete;
  FastAsyncHandle& operator=(const FastAsyncHandle&) = delete;
  ~FastAsyncHandle();

  // Blocks until deferred non-pve_1 writes complete; throws std::runtime_error on failure.
  double join();
};

struct FastResult {
  FastTimings timings;
  std::unique_ptr<FastAsyncHandle> async_handle;
};

// Runs bit-exact FSL 6.0.7.18 FAST (3-class T1w brain segmentation) in pure C++17 / AVX-512.
// Throws std::runtime_error on I/O, header, or convergence errors.
FastResult run_fast_vbm(const FastOptions& opts);

}  // namespace lossless_fsl
