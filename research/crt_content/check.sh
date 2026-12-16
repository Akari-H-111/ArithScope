#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for m in Grid Writes Optimal Arithmetic Residues Mixed Variance; do
  src="$m.lean"
  if [[ ! -f "$src" ]]; then src="../grid_memory/$m.lean"; fi
  cp "$src" "$out/$m.lean"
  lean +leanprover/lean4:v4.33.1 -R "$out" -DwarningAsError=true -o "$out/$m.olean" "$out/$m.lean"
done | tee "$out/report"
for thm in Grid.arithmetic_minimum Grid.count_residues Mixed.image_product Mixed.recover Tilt.tilt_error; do
  grep -Fq "'$thm' depends on axioms" "$out/report"
done
if grep -vE "^'.*' depends on axioms: \[propext, Classical.choice, Quot.sound\]$" "$out/report"; then exit 1; fi
