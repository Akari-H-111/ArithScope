#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for m in Grid Writes Optimal Arithmetic Residues CRTCode Coverage PrimeStep Tower Mixed Digit Projection BankData DefaultBand Image TowerImage Tail Exponential; do
  src="$m.lean"
  if [[ "$m" = BankData ]]; then src="../integer_evidence/$m.lean"; fi
  if [[ ! -f "$src" ]]; then src="../crt_content/$m.lean"; fi
  if [[ ! -f "$src" ]]; then src="../grid_memory/$m.lean"; fi
  cp "$src" "$out/$m.lean"
  lean +leanprover/lean4:v4.33.1 -R "$out" -DwarningAsError=true -o "$out/$m.olean" "$out/$m.lean"
done | tee "$out/report"
for thm in Grid.CRTCode.default_minimum Grid.CRTCode.full_bijection Digit.band Digit.full_order Digit.modular_stack Profile.diagonal Profile.tower_count Omit.radius Omit.plan Omit.unavoidable Omit.table_bounds; do
  grep -Fq "'$thm' depends on axioms" "$out/report"
done
if grep -vE "^'.*' depends on axioms: \[propext, Classical.choice, Quot.sound\]$" "$out/report"; then exit 1; fi
