#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for m in Minimax Duality Recovery SharpRecovery BankData ExpBounds Bank Certified Histogram; do
  lean +leanprover/lean4:v4.33.1 -DwarningAsError=true -o "$out/$m.olean" "$m.lean"
done | tee "$out/axioms"
grep -q 'ArithScope.Fixed.histogram_minimax' "$out/axioms"
if grep -vE "^'ArithScope\..*' (depends on axioms: \[propext, Classical.choice, Quot.sound\]|does not depend on any axioms)$" "$out/axioms"; then
  exit 1
fi
