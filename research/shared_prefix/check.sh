#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for module in Reuse Envelope Complete; do
    lean +leanprover/lean4:v4.33.1 -DwarningAsError=true -o "$out/$module.olean" "$module.lean"
done | tee "$out/log"
for th in reuse_error ratio_le_eps reuse_error_extra remainder weighted prefix_certificate uniform_gate; do
    grep -Fq "'SharedPrefix.$th' depends on axioms" "$out/log"
done
if grep -vE "^'SharedPrefix[.][a-z_]*' depends on axioms: \[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]$" "$out/log"; then exit 1; fi
