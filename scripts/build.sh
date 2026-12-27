#!/usr/bin/env bash
# Standalone build script for lossless-fast-fsl (C++17 / AVX-512, zero contracted FMAs).
# Applies surgical patches to a local copy of the user's FSL 6.0.7.18 sources ($FSLDIR/src),
# compiles all native binaries and shared libraries, and runs an objdump zero-FMA audit.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
FSLDIR="${FSLDIR:-}"
FSL_SRC="${FSL_SRC:-}"
ARCH="${ARCH:-cascadelake}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
SKIP_FMA_AUDIT="${SKIP_FMA_AUDIT:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fsldir) FSLDIR="$2"; shift 2 ;;
    --fsl-src) FSL_SRC="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    --skip-fma-audit) SKIP_FMA_AUDIT=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--fsldir PATH] [--fsl-src PATH] [--build-dir PATH] [--arch cascadelake] [-j N]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$FSLDIR" ]]; then
  echo "Error: FSLDIR is not set. Export FSLDIR or pass --fsldir /path/to/fsl-6.0.7.18" >&2
  exit 1
fi
FSLDIR="$(cd "$FSLDIR" && pwd)"
FSL_SRC="${FSL_SRC:-$FSLDIR/src}"

if [[ -f "$FSLDIR/etc/fslversion" ]]; then
  FSLVER="$(tr -d '[:space:]' < "$FSLDIR/etc/fslversion")"
  if [[ "$FSLVER" != "6.0.7.18" ]]; then
    echo "Warning: tested against FSL 6.0.7.18, detected $FSLVER." >&2
  fi
fi

for comp in fsl-flirt fsl-warpfns fsl-fnirt fsl-miscmaths; do
  if [[ ! -d "$FSL_SRC/$comp" ]]; then
    echo "Error: Missing $FSL_SRC/$comp (expected unmodified FSL 6.0.7.18 source tree)." >&2
    exit 1
  fi
done

CXX="${CXX:-}"
if [[ -z "$CXX" ]]; then
  if [[ -x "$FSLDIR/bin/g++" ]]; then
    CXX="$FSLDIR/bin/g++"
  else
    CXX="$(command -v g++)"
  fi
fi
OBJDUMP="${OBJDUMP:-$(command -v objdump || true)}"

NATIVE_INC="$ROOT_DIR/native/include"
NATIVE_SRC="$ROOT_DIR/native/src"
PATCH_DIR="$ROOT_DIR/native/patches"

OBJ_DIR="$BUILD_DIR/obj"
BIN_DIR="$BUILD_DIR/bin"
LIB_DIR="$BUILD_DIR/lib"
PSRC_DIR="$BUILD_DIR/patched_src"
OVR_INC="$BUILD_DIR/override_inc"

rm -rf "$PSRC_DIR" "$OVR_INC" "$OBJ_DIR"
mkdir -p "$OBJ_DIR" "$BIN_DIR" "$LIB_DIR" "$PSRC_DIR" "$OVR_INC/warpfns"

echo "[1/7] Staging & patching local copy of FSL 6.0.7.18 sources from $FSL_SRC ..."
for comp in fsl-flirt fsl-warpfns fsl-fnirt fsl-miscmaths; do
  cp -a "$FSL_SRC/$comp" "$PSRC_DIR/$comp"
  patch -p1 --fuzz=0 -d "$PSRC_DIR/$comp" -i "$PATCH_DIR/$comp.patch" >/dev/null
done
cp "$PSRC_DIR/fsl-warpfns/warpfns.h" "$OVR_INC/warpfns/warpfns.h"

BASE_FLAGS=(
  -std=c++17 -O3 -fPIC "-march=$ARCH"
  -fno-fast-math -ffp-contract=off -fopenmp
)
FSL_INC=(-I"$FSLDIR/include" -I"$FSLDIR/include/armawrap" -I"$FSLDIR/include/miscmaths")

echo "[2/7] Compiling shared AVX-512 separable convolution & parallel gzip LD_PRELOAD ..."
"$CXX" "${BASE_FLAGS[@]}" -DEXPOSE_TREACHEROUS \
  "${FSL_INC[@]}" -c "$NATIVE_SRC/newimage_conv.cpp" -o "$OBJ_DIR/shared_newimage_conv.o" &
PID_CONV=$!

"$CXX" -std=c++17 -O3 -shared -fPIC -fno-fast-math -ffp-contract=off -fopenmp \
  "$NATIVE_SRC/gzip_rw.cpp" \
  -I"$FSLDIR/include" -L"$FSLDIR/lib" -Wl,--enable-new-dtags -Wl,-rpath,"$FSLDIR/lib" \
  -Wl,--no-as-needed -ldeflate -lz -ldl \
  -o "$LIB_DIR/liblossless_gzip_rw.so" &
PID_GZIP=$!

wait "$PID_CONV" "$PID_GZIP"

echo "[3/7] Compiling libfsl-warpfns.so ..."
WARPFNS_INC=(-I"$OVR_INC" -I"$NATIVE_INC" -DEXPOSE_TREACHEROUS -I"$FSLDIR/include" -I"$FSLDIR/include/armawrap" -I"$PSRC_DIR/fsl-warpfns")
WARPFNS_OBJS=()
PIDS=()
for f in warpfns_stubs.cc fnirt_file_reader.cpp fnirt_file_writer.cpp point_list.cpp; do
  o="$OBJ_DIR/warpfns_${f%.*}.o"
  WARPFNS_OBJS+=("$o")
  "$CXX" "${BASE_FLAGS[@]}" -DFFT_LANES=8 "${WARPFNS_INC[@]}" \
    -c "$PSRC_DIR/fsl-warpfns/$f" -o "$o" &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do wait "$pid"; done

"$CXX" "${BASE_FLAGS[@]}" -DFFT_LANES=8 "${WARPFNS_INC[@]}" -shared \
  "$PSRC_DIR/fsl-warpfns/warpfns.cc" "${WARPFNS_OBJS[@]}" \
  -L"$FSLDIR/lib" -Wl,--enable-new-dtags -Wl,-rpath,"$FSLDIR/lib" \
  -lfsl-basisfield -lfsl-meshclass -lfsl-newimage -lfsl-miscmaths \
  -lfsl-NewNifti -lfsl-utils -lfsl-znz -lopenblas -lz \
  -o "$LIB_DIR/libfsl-warpfns.so"

echo "[4/7] Compiling lossless-fast-fsl-flirt ..."
FLIRT_INC=(-I"$NATIVE_INC" -I"$PSRC_DIR/fsl-flirt" -DEXPOSE_TREACHEROUS -I"$FSLDIR/include" -I"$FSLDIR/include/armawrap")
"$CXX" "${BASE_FLAGS[@]}" "${FLIRT_INC[@]}" -c "$PSRC_DIR/fsl-flirt/flirt.cc" -o "$OBJ_DIR/flirt_main.o" &
P1=$!
"$CXX" "${BASE_FLAGS[@]}" "${FLIRT_INC[@]}" -c "$PSRC_DIR/fsl-flirt/globaloptions.cc" -o "$OBJ_DIR/flirt_globaloptions.o" &
P2=$!
"$CXX" "${BASE_FLAGS[@]}" "${FLIRT_INC[@]}" -c "$NATIVE_SRC/flirt_lossless.cpp" -o "$OBJ_DIR/flirt_lossless.o" &
P3=$!
wait "$P1" && wait "$P2" && wait "$P3"

"$CXX" "${BASE_FLAGS[@]}" -rdynamic \
  "$OBJ_DIR/shared_newimage_conv.o" \
  "$OBJ_DIR/flirt_main.o" "$OBJ_DIR/flirt_globaloptions.o" "$OBJ_DIR/flirt_lossless.o" \
  -L"$FSLDIR/lib" -Wl,--enable-new-dtags -Wl,-rpath,"$FSLDIR/lib" \
  -lfsl-newimage -lfsl-miscmaths -lfsl-NewNifti -lfsl-cprob \
  -lfsl-znz -lfsl-utils -llapack -lblas -lz \
  -o "$BIN_DIR/lossless-fast-fsl-flirt"

echo "[5/7] Compiling lossless-fast-fsl-fnirt & lossless-fast-fsl-post ..."
FNIRT_DEFS=(
  -DLANES=8 -DFUSED=0 -DSORT_SCOPE=128 -DEXPOSE_TREACHEROUS=
  -Dnonlin=ordered_nonlin -Dlevmar=ordered_levmar -DORDERED_HESSIAN_ARM64_MIXED=0
)
FNIRT_INC=(-I"$OVR_INC" -I"$PSRC_DIR/fsl-fnirt" -I"$NATIVE_INC" "${FSL_INC[@]}")
FNIRT_LIBS=(
  -lfsl-warpfns -lfsl-meshclass -lfsl-basisfield -lfsl-newimage
  -lfsl-miscmaths -lfsl-NewNifti -lfsl-cprob -lfsl-znz -lfsl-utils
  -llapack -lopenblas -lz
)

FNIRT_OBJS=()
PIDS=()
for item in \
  "fsl-fnirt/fnirt.cpp" \
  "fsl-fnirt/fnirt_costfunctions.cpp" \
  "fsl-fnirt/intensity_mappers.cpp" \
  "fsl-fnirt/matching_points.cpp" \
  "fsl-fnirt/fnirtfns.cpp" \
  "fsl-miscmaths/nonlin.cpp"; do
  base="$(basename "$item")"
  o="$OBJ_DIR/fnirt_${base%.*}.o"
  FNIRT_OBJS+=("$o")
  "$CXX" "${BASE_FLAGS[@]}" "${FNIRT_DEFS[@]}" "${FNIRT_INC[@]}" \
    -c "$PSRC_DIR/$item" -o "$o" &
  PIDS+=("$!")
done

"$CXX" "${BASE_FLAGS[@]}" -DEXPOSE_TREACHEROUS \
  -I"$OVR_INC" -I"$PSRC_DIR/fsl-fnirt" -I"$NATIVE_INC" "${FSL_INC[@]}" \
  -c "$NATIVE_SRC/post_vbm.cpp" -o "$OBJ_DIR/post_vbm.o" &
PIDS+=("$!")
for pid in "${PIDS[@]}"; do wait "$pid"; done

"$CXX" "${BASE_FLAGS[@]}" -rdynamic \
  "$OBJ_DIR/shared_newimage_conv.o" "${FNIRT_OBJS[@]}" \
  -L"$LIB_DIR" -L"$FSLDIR/lib" \
  -Wl,--enable-new-dtags -Wl,-rpath,'$ORIGIN/../lib':"$FSLDIR/lib" \
  "${FNIRT_LIBS[@]}" \
  -o "$BIN_DIR/lossless-fast-fsl-fnirt" &
P_FN=$!

"$CXX" "${BASE_FLAGS[@]}" -rdynamic \
  "$OBJ_DIR/shared_newimage_conv.o" "$OBJ_DIR/post_vbm.o" \
  -L"$LIB_DIR" -L"$FSLDIR/lib" \
  -Wl,--enable-new-dtags -Wl,-rpath,'$ORIGIN/../lib':"$FSLDIR/lib" \
  "${FNIRT_LIBS[@]}" \
  -o "$BIN_DIR/lossless-fast-fsl-post" &
P_PO=$!
wait "$P_FN" && wait "$P_PO"

echo "[6/7] Compiling standalone C++17 CLI & FAST engine (lossless-fast-fsl) ..."
"$CXX" "${BASE_FLAGS[@]}" -I"$NATIVE_INC" -I"$FSLDIR/include" \
  -c "$NATIVE_SRC/fast_ops.cpp" -o "$OBJ_DIR/fast_ops.o" &
P1=$!
"$CXX" "${BASE_FLAGS[@]}" -I"$NATIVE_INC" -I"$FSLDIR/include" \
  -c "$NATIVE_SRC/fast_driver.cpp" -o "$OBJ_DIR/fast_driver.o" &
P2=$!
"$CXX" "${BASE_FLAGS[@]}" -I"$NATIVE_INC" -I"$FSLDIR/include" \
  -c "$NATIVE_SRC/cli_main.cpp" -o "$OBJ_DIR/cli_main.o" &
P3=$!
wait "$P1" && wait "$P2" && wait "$P3"

"$CXX" "${BASE_FLAGS[@]}" \
  "$OBJ_DIR/fast_ops.o" "$OBJ_DIR/fast_driver.o" "$OBJ_DIR/cli_main.o" \
  -L"$FSLDIR/lib" -Wl,--enable-new-dtags -Wl,-rpath,"$FSLDIR/lib" \
  -lfsl-NewNifti -ldeflate -lz -lmvec -lm -lpthread \
  -o "$BIN_DIR/lossless-fast-fsl"

"$CXX" -std=c++17 -O2 -fno-fast-math -ffp-contract=off \
  "$NATIVE_SRC/verify_parity.cpp" -L"$FSLDIR/lib" -Wl,--enable-new-dtags -Wl,-rpath,"$FSLDIR/lib" -lz \
  -o "$BIN_DIR/lossless-fast-fsl-verify"

echo "[7/7] Auditing all compiled artifacts for ZERO contracted FMA instructions ..."
ARTIFACTS=(
  "$OBJ_DIR/shared_newimage_conv.o"
  "$LIB_DIR/liblossless_gzip_rw.so"
  "$LIB_DIR/libfsl-warpfns.so"
  "$BIN_DIR/lossless-fast-fsl-flirt"
  "$BIN_DIR/lossless-fast-fsl-fnirt"
  "$BIN_DIR/lossless-fast-fsl-post"
  "$BIN_DIR/lossless-fast-fsl"
)
if [[ "$SKIP_FMA_AUDIT" == "0" ]]; then
  if [[ -n "$OBJDUMP" ]]; then
    bash "$ROOT_DIR/scripts/audit_zero_fma.sh" --objdump "$OBJDUMP" "${ARTIFACTS[@]}"
  else
    echo "Warning: objdump unavailable; skipped zero-FMA audit." >&2
  fi
fi

echo "Build complete: $BIN_DIR/lossless-fast-fsl"
