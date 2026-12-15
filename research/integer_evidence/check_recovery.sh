#!/bin/bash
# Put the Lean 4.33.1 Mathlib build on LEAN_PATH before running.
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for module in Minimax Duality Recovery SharpRecovery; do
  lean +leanprover/lean4:v4.33.1 -DwarningAsError=true -o "$out/$module.olean" "$module.lean"
done > "$out/axioms"
cat "$out/axioms"
test "$(grep -c 'depends on axioms' "$out/axioms")" = 9
if grep -vE "^'ArithScope\..*' depends on axioms: \[propext, Classical.choice, Quot.sound\]$" "$out/axioms"; then
  exit 1
fi
