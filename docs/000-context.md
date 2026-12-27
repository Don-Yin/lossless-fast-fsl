# How lossless-fast-fsl preserves FSL's result

The native C++17 kernels use AVX-512 to evaluate independent samples on the CPU. We changed which work runs concurrently, which empty regions are skipped and how intermediate values move through memory, while keeping the FSL 6.0.7.18 tissue classes, registration objectives, iteration schedules and 8 mm smoothing width fixed. The distinction matters: two grey matter maps can correlate almost perfectly and still disagree at thousands of boundary voxels.

[![Parallel AVX-512 non-FMA execution and ordered replay on IXI scan IXI002 yielding identical MNI modulated grey matter across all 902,629 voxels](assets/mechanism-flow.png)](assets/mechanism-flow.gif)

## Why reduction order matters

We reconstructed one correlation-ratio sum of squares from IXI scan `IXI002-Guys-0828` (1.5 T Philips, Guy's Hospital) using its fitted FLIRT affine matrix and the 1,817 voxels where the 2 mm MNI reference grey matter prior equals intensity 139. Partitioning the volume into contiguous depth chunks allows parallel evaluation without altering individual samples.

Rounding one subtotal per chunk before combining across chunks shifts the sum by **+6 units in the last place (ULP)**, from `0x443B761D` to `0x443B7623`. Replaying the individual contributions in ascending order reproduces the serial sum (`0x443B761D`) bitwise identically. At the end of the full pipeline on the same subject, all **902,629** float32 words in the final modulated and smoothed grey matter map agree with original FSL (`0x3F26DE43`, `XOR = 0x00000000`).

## Where the kernels save time

1. **FAST separates tissue from intensity bias.** In the hidden Markov random field sweep, neighbouring updates depend on earlier values. We grouped updates into tiles and retained the immediate dependencies between active tiles (the Hasse diagram) so independent tiles run concurrently. The bias convolution follows native Fortran storage order and restricts work to locations reachable from nonzero input that can still influence required output. Partial volume classification uses interval bounds to skip dominated candidates and falls back to scalar evaluation on ambiguous ties (0.102% across the 16 IXI scans). The grey matter partial volume estimate passes to FLIRT immediately while the remaining seven images write asynchronously.
2. **FLIRT estimates affine alignment.** Each sampling ray is clipped to an axis-aligned bounding box. A two-level octree indexes 4 × 4 × 4 blocks with one 64-bit occupancy mask per block to reject empty cells without gathering corners. AVX-512 evaluates up to 16 trilinear samples simultaneously while preserving the scalar coordinate-update and rounding sequence. At 2 mm, 24 contiguous depth chunks are sampled in parallel and replayed in original accumulation order.
3. **FNIRT fits a nonlinear deformation.** The B-spline Hessian stencil uses symmetry to store octants in staggered structure-of-arrays buffers written directly from ZMM vector registers. A persistent conjugate-gradient worker team synchronises with sense-reversing atomic barriers while preserving original dot-product and norm reduction order. Real-input fast Fourier transforms enforce the Jacobian topology bounds (14 to 96 iterations across the 16 IXI scans, median 56.5) with table-indexed radix-7 leaves and original rounding order.
4. **Post-processing applies the transformation.** Each reference voxel resamples the grey matter estimate, multiplies by the nonlinear Jacobian determinant and smooths with an 8 mm full width at half maximum Gaussian (`σ ≈ 3.3973 mm`).

All arithmetic uses IEEE 754 round-to-nearest, ties-to-even, compiled with `-fno-fast-math -ffp-contract=off` and verified MXCSR state (flush-to-zero and denormals-are-zero disabled). Instruction audits confirmed zero contracted fused multiply-adds in the numerical kernels, and [paired binary checks](001-validation-plan.md) verify the compiled executable end to end.

## Two 1-ULP edge cases identified on clinical hospital MRI

Expanding validation from axis-aligned 1 mm templates to multi-site clinical IXI scans identified two 1-ULP discrepancies that went undetected across all 24 template runs:

1. **Oblique scanner `qform` quaternion round-trip (`IXI002-Guys-0828`).** Axis-aligned MNI152 and OMM-1 templates have diagonal `qform` matrices, masking the `quatern -> mat44 -> quatern` conversion performed internally by FSL's `NewNifti` library when saving FAST outputs. On oblique clinical scans, copying the input header verbatim differed by **1 ULP** in `quatern_b` (`0xB2A1A1A7` vs original `0xB2A1A1A6`, `XOR = 0x00000001`, `max |Δ qform| = 4.26 × 10⁻¹⁵`) even while all 9,830,400 voxel words matched bitwise identically. Applying FSL's exact `NewNifti` round-trip (10 µs) brought every header across all 16 IXI scans to `0.0` exact parity.
2. **Six-decimal rounding midpoint crossing (`IXI012-HH-1211`).** Original `fslstats` computes the warp-summary mean (`.msf`) in `double` precision (`3.316303570`, formatting as `3.316304`). Narrowing that intermediate to `float32` yielded `3.316303492`: a shift of `7.8 × 10⁻⁸`, sufficient to cross the `3.316303500` rounding midpoint on `IXI012` and output `3.316303` (`Δ = −10⁻⁶`). Preserving `double` precision resolved the discrepancy across all 16 scans.

## Equal-core timing measurements

![Single-core runtime per scan across 16 multi-site IXI scans: 587 s for original FSL versus 40.6 s for lossless-fast-fsl](assets/benchmark-equal-core.png)

All timings ran on the same **eight physical Intel Cascade Lake cores on one socket** (no hardware threads). Our primary cohort comprises **16 adult T1 scans from the public IXI dataset** (CC BY-SA 3.0): six from Guy's Hospital (1.5 T Philips), five from Hammersmith Hospital (3 T Philips) and five from the Institute of Psychiatry (1.5 T GE), chosen by pre-specified deterministic quotas. Both pipelines received identical skull-stripped inputs prepared outside the timer with `fslreorient2std` and `bet -f 0.4 -R`.

Every speedup comparison matches core budgets directly (8 cores against 8 cores, or 1 core against 1 core):

- **Original FSL 6.0.7.18 (`8×1` simultaneous on 8 cores):** `586.66 ± 76.84 s` per scan = **73.33 s/brain** steady-state (`FAST 204.11 s`, `FLIRT 34.89 s`, `FNIRT 346.40 s`, `Post 1.26 s`; two-wave compute makespan `92.27 s/brain`; peak RSS `1,120 MB`).
- **`lossless-fast-fsl` `8×1` (8 simultaneous 1-core workers on 8 cores):** `40.57 ± 3.49 s` per scan = **5.07 s/brain** steady-state, a **14.46× measured equal-core speedup** (Guy's `13.82×`, Hammersmith `15.36×`, IOP `14.30×`; two-wave compute makespan `5.88 s/brain` = `15.69×`; peak RSS `765 MB`).
- **`lossless-fast-fsl` `4×2` (4 simultaneous 2-core workers on 8 cores):** `20.87 ± 2.07 s` per scan = **5.22 s/brain** steady-state, a **14.05× measured equal-core speedup** (four-wave compute makespan `5.81 s/brain` = `15.87×`; peak RSS `852 MB`).
- **`lossless-fast-fsl` `1×8` (1 scan on all 8 cores for low-latency processing):** **5.82 ± 0.47 s** per scan (range `5.22–6.98 s`; `FAST 0.70 s`, `FLIRT 1.49 s`, `FNIRT 3.56 s`, `Post 0.059 s`; peak RSS `856 MB`), a **12.61× measured equal-core speedup** over `8×1` original FSL (`73.33 s/brain`). Dedicating all eight cores to one scan cuts single-scan latency `6.98×` relative to `8×1` (`40.57 s`) for `14.7%` additional core-seconds per brain.
- **Socket contention (`1×1` isolated check, `n = 6`, two per hospital):** isolated single-core accelerated runs averaged `37.35 ± 4.74 s` (`15.76×` vs `8×1` original FSL on those six scans), measuring `+10.4%` socket contention on the matched six scans when filling all eight cores. On `IXI002`, isolated single-core original FSL took `563.56 s` vs `577.73 s` in `8×1` (`+2.5%`), while isolated `1×1` accelerated took `37.05 s` (`15.21×` isolated 1-core vs 1-core).

As a secondary reference on three isotropic 1 mm brains (MNI152, a warped, biased and cropped MNI152 variant, and Oxford-MM-1), single-core time fell from `551.32 s` to `31.07 s` (**17.74×** equal-core), and eight-core latency averaged `4.79 s` (**14.38×** equal-core; synchronous writes `4.83 s`, forced full decompression `4.92 s`).

## Standalone C++17 CLI and build boundary

The packaged `lossless-fast-fsl` command-line executable (`native/src/cli_main.cpp` and `native/src/fast_driver.cpp`) runs all four VBM stages natively in C++17 / AVX-512 without any Python or PyTorch runtime dependency. Both clinical 1-ULP fixes (`libfsl-NewNifti` oblique `qform` round-trip in FAST and double-precision `.msf` summaries in post-processing) are compiled directly into the standalone binaries.

The repository follows a two-track licence boundary (`LICENSE` and verbatim `LICENCE.FSL`): original standalone C++17 code is MIT-licensed, whereas `native/patches/` and any binaries linked against FSL 6.0.7.18 are governed strictly by the University of Oxford non-commercial FSL Licence (zero financial return, no precompiled FSL binaries distributed). Running `make FSLDIR="$FSLDIR"` (or `cmake -B build -DFSLDIR="$FSLDIR" && cmake --build build`) copies unmodified files from the user's local `$FSLDIR/src/` into `build/patched_src/`, applies the four unified patches in `native/patches/` with `--fuzz=0`, compiles with `-fno-fast-math -ffp-contract=off`, and audits all seven built artifacts with `scripts/audit_zero_fma.sh` to enforce zero contracted FMAs. See [the validation report](001-validation-plan.md) for the full parity record and [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) for upstream notices. Version 1.0.0 is archived on Zenodo (DOI `10.5281/zenodo.25696685`; see `CITATION.cff`).
