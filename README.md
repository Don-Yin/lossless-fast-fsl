<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-fsl

**14.5× equal-core lossless speedup on 16 multi-site IXI brain scans** (587 s to 40.6 s per scan on one core; 73.3 s to 5.07 s/brain across eight physical cores; 702 / 702 human brain NIfTIs and 108 / 108 numeric files bitwise identical to FSL 6.0.7.18).

[![IXI002 subject-space brain split across parallel AVX-512 non-FMA lanes and replayed in original serial order (0 ULP vs +6 ULP with unordered merging), yielding identical MNI modulated grey matter across all 902,629 voxels.](docs/assets/mechanism-flow.gif)](docs/assets/mechanism-flow.png)

## Build and run

Requires a local **FSL 6.0.7.18** installation (`$FSLDIR/src`, `$FSLDIR/lib`) on AVX-512 Linux (`g++`, `make`, `patch`, `objdump`). Standalone C++17 runtime (no Python or PyTorch); `make` audits all binaries for zero contracted FMAs.

```bash
make FSLDIR="$FSLDIR"

./build/bin/lossless-fast-fsl vbm \
  --in brain_bet.nii.gz \
  --ref "$FSLDIR/data/standard/tissuepriors/avg152T1_gray.nii.gz" \
  --out out_vbm --threads 8

./build/bin/lossless-fast-fsl-verify ref_fsl_vbm/ out_vbm/
```

## End-to-end bitwise parity

![Paired original FSL, lossless-fast-fsl and exact zero difference maps across seven canonical axial planes in MNI152 common space](docs/assets/bit-exact-parity.png)

## Time per scan

![Single-core time per scan across 16 multi-site IXI scans: 587 s for original FSL versus 40.6 s for lossless-fast-fsl](docs/assets/benchmark-equal-core.png)

## Equal-core benchmark summary

| Configuration (8 physical cores, N = 16 IXI) | Per-scan time | Steady-state | Speedup | Parity |
|:---|---:|---:|---:|:---|
| Original FSL 6.0.7.18 (`8×1`) | 586.66 ± 76.84 s | 73.33 s/brain | 1.00× | Reference |
| `lossless-fast-fsl` (`8×1`) | 40.57 ± 3.49 s | 5.07 s/brain | **14.46×** | 0 / 208 NIfTIs differ |
| `lossless-fast-fsl` (`4×2`) | 20.87 ± 2.07 s | 5.22 s/brain | **14.05×** | 0 / 208 NIfTIs differ |
| `lossless-fast-fsl` (`1×8`) | 5.82 ± 0.47 s | 5.82 s/brain | **12.61×** | 0 / 208 NIfTIs differ |

| Read more | |
|---|---|
| [How it works](docs/000-context.md) | Ordered replay, AVX-512 kernels and two clinical 1-ULP fixes |
| [Validation](docs/001-validation-plan.md) | Full 78-run parity record (1,014 NIfTIs) and CLI checks |
| [Licences](THIRD_PARTY_LICENSES.md) | MIT (original code) and non-commercial [FSL Licence](LICENCE.FSL) |
| [Citation](CITATION.cff) | How to cite this software (DOI [`10.5281/zenodo.25696685`](https://doi.org/10.5281/zenodo.25696685)) |

Original standalone code is under the [MIT License](LICENSE); FSL 6.0.7.18 patches (`native/patches/`) and FSL-linked builds are strictly non-commercial under the University of Oxford [FSL Licence](LICENCE.FSL).
