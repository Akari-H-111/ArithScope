#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for module in Online Reservoir Replacement Ratio; do
    lean +leanprover/lean4:v4.33.1 -DwarningAsError=true -o "$out/$module.olean" "$module.lean"
done | tee "$out/log"
for th in Online.page_update_max Online.ratio_shift_invariant Online.page_update_finset Online.fsum_ratio_shift_invariant Online.amortized_payload Online.rows_per_token_le Reservoir.centered_step Reservoir.step_bound Reservoir.accumulate Reservoir.replacement_budget Reservoir.quadratic_ratio Ratio.local_error Ratio.combine; do
    grep -Fq "'FreeDecode.$th' depends on axioms" "$out/log"
done
if grep -vE "^'FreeDecode[.][a-zA-Z_.]*' depends on axioms: \[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]$" "$out/log"; then exit 1; fi
