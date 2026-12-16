#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export LEAN_PATH="$out:${LEAN_PATH:-}"
for m in Grid Writes Optimal Arithmetic Residues CRTCode Coverage PrimeStep Tower Mixed Digit Projection Image TowerImage Assemble Unified Cyclic Complete Index Smith Cores Bands ArithmeticSmith AllRows Canonical ProfileLaw Shifts Flat Ramanujan RankBound; do
    for dir in . ../omission ../crt_content ../grid_memory; do
        if [[ -f "$dir/$m.lean" ]]; then
            cp "$dir/$m.lean" "$out/"
            break
        fi
    done
    lean +leanprover/lean4:v4.33.1 -R "$out" -DwarningAsError=true -o "$out/$m.olean" "$out/$m.lean"
done | tee "$out/axioms"
for theorem in Cyclic.observe_iff Unified.residue_mass Unified.image_decomposition Unified.full_smith Unified.cyclic_smith Unified.grouped Unified.ramanujan Unified.arithmetic_smith Canonical.smith Canonical.rows Canonical.recover Canonical.shifts Canonical.flat_smith Canonical.inversion Canonical.ramanujan_smith RankBound.rank_certificate; do
    grep -Fq "'$theorem' depends on axioms" "$out/axioms"
done
if grep -vE "^'.*' (depends on axioms: \[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]|does not depend on any axioms)$" "$out/axioms"; then exit 1; fi
