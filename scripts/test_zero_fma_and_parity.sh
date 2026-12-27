#!/usr/bin/env bash
# Pure shell tests for scripts/audit_zero_fma.sh and lossless-fast-fsl-verify.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUDIT="$ROOT_DIR/scripts/audit_zero_fma.sh"
VERIFY_BIN="${1:-$ROOT_DIR/build/bin/lossless-fast-fsl-verify}"

# 1. Clean AVX-512 disassembly must pass
printf '%s\n' \
  '0000000000001000 <ordered_dot>:' \
  '  1000: 62 f1 fd 48 59 c1   vmulpd %zmm1,%zmm0,%zmm0' \
  '  1006: 62 f1 fd 48 58 c2   vaddpd %zmm2,%zmm0,%zmm0' \
  | bash "$AUDIT" --stdin >/dev/null
echo "[PASS] clean AVX-512 disassembly passes"

# 2. Symbol headers containing 'fmadd' must be ignored
printf '%s\n' \
  '0000000000001000 <check_no_fmadd_helper>:' \
  '  1000: c3                   ret' \
  | bash "$AUDIT" --stdin >/dev/null
echo "[PASS] symbol headers ignored"

# 3. x86 contracted FMA must fail
if printf '%s\n' '  1000: 62 f2 fd 48 b8 c1   vfmadd231pd %zmm1,%zmm0,%zmm0' \
  | bash "$AUDIT" --stdin >/dev/null 2>&1; then
  echo "[FAIL] expected x86 vfmadd231pd to fail" >&2
  exit 1
fi
echo "[PASS] x86 contracted FMA detected"

# 4. ARM64 contracted FMA must fail
if printf '%s\n' '  1004: 1f 00 01 1f          fmadd d0, d0, d1, d2' \
  | bash "$AUDIT" --stdin >/dev/null 2>&1; then
  echo "[FAIL] expected ARM64 fmadd to fail" >&2
  exit 1
fi
echo "[PASS] ARM64 contracted FMA detected"

# 5. Parity verifier CLI usage check (missing dir exits non-zero cleanly)
if [[ -x "$VERIFY_BIN" ]]; then
  if "$VERIFY_BIN" /nonexistent_ref /nonexistent_cand >/dev/null 2>&1; then
    echo "[FAIL] expected missing directories to fail" >&2
    exit 1
  fi
  echo "[PASS] lossless-fast-fsl-verify rejects missing directories"
fi

echo "All shell zero-FMA and verifier tests passed."
