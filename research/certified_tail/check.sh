#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for module in TailBudget Score Uniform; do
    lean +leanprover/lean4:v4.33.1 -DwarningAsError=true -o "$out/$module.olean" "$module.lean"
done | tee "$out/log"
for th in tail_mass_le truncation_error_le certified_tail_error_le cone alibi_mass geometric_factor uniform_window; do
    grep -Fq "'CertifiedTail.$th' depends on axioms" "$out/log"
done
if grep -vE "^'CertifiedTail[.][a-z_]*' depends on axioms: \[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]$" "$out/log"; then exit 1; fi
