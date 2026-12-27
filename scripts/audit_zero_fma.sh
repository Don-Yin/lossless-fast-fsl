#!/usr/bin/env bash
# Audit compiled x86-64/ARM64 ELF or Mach-O binaries for zero contracted FMA instructions.
# Usage: scripts/audit_zero_fma.sh [--objdump PATH] [--stdin] <binary ...>
set -euo pipefail

OBJDUMP="${OBJDUMP:-$(command -v objdump || true)}"
FROM_STDIN=0
TARGETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --objdump) OBJDUMP="$2"; shift 2 ;;
    --stdin) FROM_STDIN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--objdump PATH] [--stdin] <binary ...>"
      exit 0
      ;;
    *) TARGETS+=("$1"); shift ;;
  esac
done

scan_stream() {
  # Match x86 FMA3/AVX-512 (vfmadd*, vfmsub*, vfnmadd*, vfnmsub*, fmadd*...)
  # and AArch64 scalar/vector FMA (fmadd, fmsub, fnmadd, fnmsub, fmla, fmls)
  # ONLY after the instruction address colon (ignoring symbol header lines).
  awk -F':' '
    NF >= 2 {
      code = substr($0, index($0, ":") + 1)
      n = split(code, toks, /[^A-Za-z0-9_]+/)
      for (i = 1; i <= n; i++) {
        t = toks[i]
        if (t ~ /^(v?fn?m(add|sub)[A-Za-z0-9_]*[sp][sd]|fn?m(add|sub)|fml[as])$/) {
          hits[t] = 1
        }
      }
    }
    END {
      for (k in hits) print k
    }
  ' | sort
}

if [[ "$FROM_STDIN" == "1" ]]; then
  HITS="$(scan_stream)"
  if [[ -n "$HITS" ]]; then
    echo "[FAIL] stdin: detected contracted FMA instruction(s): $(echo "$HITS" | tr '\n' ' ')" >&2
    exit 1
  fi
  echo "[PASS] stdin: 0 contracted FMAs"
  exit 0
fi

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  echo "Error: no binary paths supplied." >&2
  exit 2
fi
if [[ -z "$OBJDUMP" ]]; then
  echo "Error: objdump not found on PATH." >&2
  exit 2
fi

FAILURES=0
for target in "${TARGETS[@]}"; do
  if [[ ! -f "$target" ]]; then
    echo "[FAIL] $target: file not found" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi
  HITS="$("$OBJDUMP" -d "$target" | scan_stream)"
  if [[ -n "$HITS" ]]; then
    echo "[FAIL] $target: detected contracted FMA instruction(s): $(echo "$HITS" | tr '\n' ' ')" >&2
    FAILURES=$((FAILURES + 1))
  else
    echo "[PASS] $target: 0 contracted FMAs"
  fi
done

[[ "$FAILURES" == "0" ]]
