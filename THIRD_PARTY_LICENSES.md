# Third-Party Notices and Licensing Boundary

## 1. Upstream FSL 6.0.7.18 (`LICENCE.FSL`, Non-Commercial Only)

The unified patches in `native/patches/` (`fsl-flirt.patch`, `fsl-warpfns.patch`,
`fsl-fnirt.patch`, and `fsl-miscmaths.patch`) modify source files from
**FSL 6.0.7.18** (FMRIB Software Library, Release 6.0, Copyright University of
Oxford). Any modification of FSL, transmission of FSL-derived patches, or
compiled executable linked against `$FSLDIR/lib/` is governed strictly by the
University of Oxford **FSL Licence** (`LICENCE.FSL`, included verbatim in this
repository):

- **Non-commercial use only** (zero financial return).
- **Share-alike non-commercial terms**: recipients are bound by `LICENCE.FSL`.
- **Source-only build**: no precompiled FSL-linked binaries are distributed.
  Building requires a separate, legally obtained local installation of
  FSL 6.0.7.18 (`$FSLDIR/src` and `$FSLDIR/lib`), where `scripts/build.sh`
  stages unmodified upstream files alongside the patched files in
  `build/patched_src/`.
- For commercial use of FSL or FSL derivatives, contact Oxford University
  Innovation at `fsl@innovation.ox.ac.uk` (Reference Project 9564, FSL).

## 2. KissFFT / Armadillo FFT (`native/include/ordered-kissfft.h`)

`native/include/ordered-kissfft.h` adapts the radix-2/3/4/5/7 mixed-radix FFT
routines from Armadillo (`sp_auxlib` / `fft_engine_kissfft`) and Mark Borgerding's
KissFFT, dual-licensed under the Apache License 2.0 and BSD 3-Clause License:

- Copyright 2008-2016 Conrad Sanderson (http://conradsanderson.id.au)
- Copyright 2008-2016 National ICT Australia (NICTA)
- Copyright 2003-2010 Mark Borgerding (KissFFT)
- SPDX-License-Identifier: `Apache-2.0 AND BSD-3-Clause`

See the header of `native/include/ordered-kissfft.h` for the full upstream notice.

## 3. Runtime Compression Libraries

The build links against `libdeflate` (MIT License) and `zlib` (zlib License),
both provided by standard FSL 6.0.7.18 environments.
