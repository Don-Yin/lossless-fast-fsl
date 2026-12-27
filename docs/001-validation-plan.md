# Validating lossless-fast-fsl against original FSL 6.0.7.18

All **78 paired runs** passed: **1,014 NIfTI volumes** and **156 numeric files** matched unmodified original FSL 6.0.7.18 bitwise identically (`0` differing bits, `0` sign-bit flips and exact spatial headers). The primary suite verified **54 paired runs across 16 multi-site IXI adult T1 scans** (`702 / 702` human brain NIfTIs and `108 / 108` numeric files) under simultaneous multi-worker execution (`8×1`, `4×2`, `1×8`) and balanced single-core isolation (`1×1`). A secondary stress suite verified **24 paired runs across three isotropic 1 mm brains** (MNI152, warped/biased/cropped MNI152 and OMM-1; `312 / 312` NIfTIs and `48 / 48` numeric files), including controls, synchronous writes and forced full decompression.

![Paired original FSL and lossless-fast-fsl outputs across seven canonical axial planes in native subject space (IXI002) and MNI common space (IXI035), plus two 1-ULP clinical MRI edge cases](assets/bit-exact-parity.png)

The top and middle sections compare paired original and accelerated outputs across all seven canonical axial planes (`z = −34` to `+50` mm) beside their 3D cortical surfaces in native subject space (`IXI002`, Guy's 1.5 T restored T1; 0 / 9.83M voxels differ) and MNI common space (`IXI035`, IOP 1.5 T modulated grey matter; 0 / 903k voxels differ). The bottom section documents the two 1-ULP clinical edge cases identified on hospital scans and resolved before the 54-run IXI sweep.

## Equivalence criteria

Both pipelines receive the same skull-stripped T1 volume with identical reference images and settings: `fast -t 1 -n 3 -B -b`, FLIRT on the grey matter partial volume estimate, FNIRT with `GM_2_MNI152GM_2mm.cnf` targeting FSL's floating-point 2 mm `avg152T1_gray` prior, then warp application, Jacobian modulation and 8 mm full width at half maximum Gaussian smoothing (`σ ≈ 3.3973 mm`).

Each run checks 15 outputs independently:

- **Eight FAST images:** segmentation, three tissue fraction maps, partial volume segmentation, mixel type, restored T1 and bias field.
- **Five registration and post-processing images:** warp coefficients, nonlinear Jacobian determinant, registered grey matter, modulated grey matter and the 8 mm smoothed map.
- **Two numeric files:** the FLIRT affine matrix (`.mat`) and warp summary statistics (`.msf`), comparing every parsed number including its sign bit.

The verifier rejects missing outputs, non-finite values, shape or datatype mismatches and any differing bit in unscaled or scaled arrays. It also checks the affine, voxel dimensions, `qform`, `sform`, units and intent fields. Equality applies to numerical data and spatial metadata rather than gzip container bytes or whitespace. Zero units in the last place (ULP) is necessary but insufficient: a flip from `+0.0` to `-0.0` fails the 32-bit XOR check.

## Completed 16-subject multi-site IXI validation

We selected **16 adult T1 scans** from the public [IXI dataset](https://brain-development.org/ixi-dataset/) (distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)) using pre-specified site quotas before timing:

- **Guy's Hospital (n = 6, 1.5 T Philips Gyroscan Intera):** `IXI002`, `IXI016`, `IXI017`, `IXI019`, `IXI020`, `IXI021`.
- **Hammersmith Hospital (n = 5, 3.0 T Philips Intera):** `IXI012`, `IXI013`, `IXI014`, `IXI015`, `IXI033`.
- **Institute of Psychiatry (n = 5, 1.5 T GE Signa):** `IXI035`, `IXI230`, `IXI231`, `IXI232`, `IXI233`.

All 16 raw volumes underwent shared pre-pipeline preparation (`fslreorient2std` followed by `bet -f 0.4 -R`) outside the timed interval. All runs were pinned to the same **eight physical Intel Cascade Lake cores on one socket** (no hardware threads). Timers cover FAST input through completed post-processing writes; parity verification ran outside the compute timer.

| Layout (8 physical cores) | Runs | Per-scan time (mean ± SD) | Steady-state | Equal-core speedup | Peak RSS | Verified parity |
|:---|---:|---:|---:|---:|---:|:---|
| Original FSL 6.0.7.18 (`8×1`) | 16 | 586.66 ± 76.84 s | 73.33 s/brain | 1.00× | 1,120 MB | Reference |
| `lossless-fast-fsl` (`8×1`) | 16 | 40.57 ± 3.49 s | 5.07 s/brain | **14.46×** | 765 MB | 208/208 NIfTIs, 32/32 files |
| `lossless-fast-fsl` (`4×2`) | 16 | 20.87 ± 2.07 s | 5.22 s/brain | **14.05×** | 852 MB | 208/208 NIfTIs, 32/32 files |
| `lossless-fast-fsl` (`1×8`) | 16 | 5.82 ± 0.47 s | 5.82 s/brain | **12.61×** | 856 MB | 208/208 NIfTIs, 32/32 files |
| `lossless-fast-fsl` (`1×1`, balanced) | 6 | 37.35 ± 4.74 s | 37.35 s/brain | 15.76× (vs `8×1` original on same 6) | 791 MB | 78/78 NIfTIs, 12/12 files |

Across two simultaneous eight-brain waves, compute makespan fell from `92.27 s/brain` in original FSL `8×1` to `5.88 s/brain` in accelerated `8×1` (**15.69×**) and `5.81 s/brain` across four four-brain waves in `4×2` (**15.87×**). Comparing `8×1` against isolated `1×1` (`37.35 s`) on the matched six site-balanced scans shows `+10.4%` socket contention when filling all eight cores. On `IXI002`, isolated single-core original FSL took `563.56 s` vs `577.73 s` in `8×1` (`+2.5%`), while isolated `1×1` accelerated took `37.05 s` (`15.21×` isolated 1-core vs 1-core).

| Hospital site and scanner | n | Original `8×1` (s/brain) | Fast `8×1` | Fast `4×2` | Fast `1×8` |
|:---|---:|---:|---:|---:|---:|
| Guy's Hospital (1.5 T Philips) | 6 | 68.69 | 4.97 s/brain (**13.82×**) | 5.02 s/brain (**13.68×**) | 5.61 s/brain (**12.24×**) |
| Hammersmith Hospital (3.0 T Philips) | 5 | 79.11 | 5.15 s/brain (**15.36×**) | 5.47 s/brain (**14.45×**) | 6.01 s/brain (**13.17×**) |
| Institute of Psychiatry (1.5 T GE) | 5 | 73.13 | 5.11 s/brain (**14.30×**) | 5.20 s/brain (**14.07×**) | 5.87 s/brain (**12.46×**) |

![Single-core runtime per scan across 16 multi-site IXI scans: 587 s for original FSL versus 40.6 s for lossless-fast-fsl](assets/benchmark-equal-core.png)

## Two 1-ULP edge cases identified on clinical scans

Running the bitwise verifier on oblique multi-site IXI acquisitions exposed two 1-ULP boundary cases that never occurred on axis-aligned templates:

1. **Oblique scanner `qform` round-trip (`IXI002-Guys-0828`):** Copying the skull-stripped header verbatim into FAST outputs differed by 1 ULP in `quatern_b` (`0xB2A1A1A7` vs original `0xB2A1A1A6`, `max |Δ qform| = 4.26 × 10⁻¹⁵`) because FSL's `NewNifti` performs a `quatern -> mat44 -> quatern` round-trip on save. Replicating that exact round-trip (10 µs) eliminated the mismatch across all 16 scans.
2. **Six-decimal rounding midpoint (`IXI012-HH-1211` `.msf`):** Narrowing the warp-summary mean from `double` (`3.316303570`, formatting as `3.316304`) to `float32` (`3.316303492`, a `7.8 × 10⁻⁸` shift) crossed the `3.316303500` rounding boundary and formatted as `3.316303` (`Δ = −10⁻⁶`). Preserving `double` precision resolved it across all 16 scans.

## Secondary 1 mm template stress checks

The 24-run suite on three isotropic 1 mm brains (MNI152, a warped, rotated, biased and cropped MNI152 variant with nonzero border signal, and OMM-1) verified `312 / 312` NIfTI volumes and `48 / 48` numeric files bitwise identically at one, two and eight physical cores, including synchronous writes (`4.83 s`) and forced full decompression (`4.92 s`). Mean wall time fell from `551.32 s` to `31.07 s` on one core (**17.74×** equal-core) and `4.79 s` on eight cores (**14.38×** equal-core).

## Packaged standalone C++17 CLI verification

To verify the self-contained repository directly from a clean build against unmodified `$FSLDIR/src/`, we ran `make FSLDIR=/opt/fsl-6.0.7.18` on Cascade Lake, confirmed **0 contracted FMAs** across all seven compiled artifacts (`shared_newimage_conv.o`, `liblossless_gzip_rw.so`, `libfsl-warpfns.so`, `lossless-fast-fsl-flirt`, `lossless-fast-fsl-fnirt`, `lossless-fast-fsl-post` and `lossless-fast-fsl`), passed all native C++17 unit tests, and executed the standalone `lossless-fast-fsl` binary on multi-site IXI scans from all three hospitals:

- **Eight physical cores (single socket, six scans: two Guy's, two Hammersmith, two IOP):** mean `6.08 s` per scan (range `5.42–7.19 s`, `async_join = 0.000 s`), **78 / 78 NIfTIs** and **12 / 12 numeric files** bitwise identical (`lossless-fast-fsl-verify`).
- **One physical core (three scans: one per hospital):** mean `39.05 s` per scan (`IXI002` `36.91 s`, `IXI012` `46.24 s`, `IXI035` `34.00 s`), **39 / 39 NIfTIs** and **6 / 6 numeric files** bitwise identical.
- **Standalone `lossless-fast-fsl fast` subcommand (oblique IOP scan `IXI035`):** **8 / 8 FAST NIfTIs** bitwise identical.

Planned cohort expansion covers 50–100 IXI scans and downstream age-regression VBM group inference under matched masks and covariates. The IXI CC BY-SA 3.0 licence applies to the imaging data and any shared derivatives, separately from FSL and this software.
