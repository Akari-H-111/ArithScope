# A kernel-checked interval for the first sixteen orders

For the target with uniform coefficients and unit gain, the minimax error lies in **[0.062747602425154577, 0.062747602425154578]**. Both endpoints are rational. The statement concerns all nonnegative masses of positive total and values in the unit ball of any nontrivial real normed space.

[Certified.lean](Certified.lean) proves the interval for 240 classes. [Histogram.lean](Histogram.lean) proves it for arbitrary decoders of all residue mass and value sums on the 720,720 sites. The latter matrix uses 16 slots per order, with identically zero rows for out-of-range slots. This padding preserves exactly the same information as the 136 occupied bins per channel.

## What the kernel checks

1. [BankData.lean](BankData.lean) contains the ordered divisors, a rational witness and sixteen signed integers. For order m and offset t, [Bank.lean](Bank.lean) uses the entry indexed by m / gcd(m,t). The table lists 120 times the normalized Ramanujan kernel at a primitive offset, using the classical formula μ(q)/φ(q). The formal problem uses these explicit integers as its definition. The classical identity with the complex character sum remains a separate mathematical input.
2. The exponent is the negative of an integer divided by 1920. The mean formula proves that this equals the mean of the sixteen normalized entries minus one. The positivity and truncation checks occur inside Lean.
3. [ExpBounds.lean](ExpBounds.lean) divides the magnitude by 2^84. For the resulting y it starts from the inequalities 1 − y ≤ exp(−y) ≤ 1/(1 + y), using zero if the lower endpoint would be negative. It squares 84 times at scale 1920 × 2^170. Integer division rounds the lower endpoint down and one additional unit gives a safe upper endpoint. This proof uses no floating-point computation.
4. The primal check uses the high endpoint of the exponential for the lower inequality and the low endpoint for the upper inequality. The eight signed classes annihilate every column. The dual comparison uses lower endpoints for positive terms and upper endpoints for negative terms.
5. The coverage proof checks small divisors and their complements through 849, since 850² exceeds 720720. Each offset projects to its gcd with the period. Conversely, eight explicit representatives cancel in every residue bin and reproduce the active exponents. This gives the lower bound even when a decoder can read every bin separately.

The proof certifies an interval of width 10⁻¹⁸. It does not assert that the rounded rational coefficients are exact optimizers. [The original certificate](minimax.json) and the CUDA measurements use earlier coefficients. Their upper bounds have not been changed. The exact symbolic equality with a specific eight-point optimum, the Smith profile and minimum-write theorem retain their written proofs.

## Reproduction

Use the repository root and put the Lean 4.33.1 Mathlib build and its dependencies on LEAN_PATH. The script uses a temporary build directory. The Python witness generator is optional for proof checking.

    python -BS -m research.integer_evidence.fine | cmp - research/integer_evidence/BankData.lean
    bash research/integer_evidence/check_fixed.sh

The generator adjusts seven pivot coefficients using the midpoints of the earlier rational exponential enclosures, then rounds the full vector to denominator 10^30. Lean checks the emitted data independently. All calculations in this round used the local Apple M2 CPU. Colab was considered for the arithmetic work. Lean kernel reduction and Python rational arithmetic run on the CPU.
