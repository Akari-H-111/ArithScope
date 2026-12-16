# Arithmetic memory with uncertain content

[Lean proof of optimal recovery](Content.lean) · [Grid theorem](Optimal.lean) · [Prime-power diagonalization](Tower.lean) · [Exact computations](results.json)

## A sharp error law for hidden changes in content

Take the [finite recovery problem](../integer_evidence/SharpRecovery.lean) with positive target weights F and a row space containing the constants. Fix the observation matrix A. The decoder sees the two moments Aw and A(wv), with nonnegative masses of positive total and values in the unit ball. Let e be the optimal relative approximation error for F. Suppose the actual target U can change independently at each site within

    (1 − δ) F_i ≤ U_i ≤ (1 + δ) F_i,     0 ≤ δ < 1.

The decoder knows the interval and has no further information about U. If F lies outside the row space, the best worst-case error over all decoders is

    r = (e + δ) / (1 + e δ).

This is theorem `content_recovery` in [Content.lean](Content.lean). It allows any nontrivial real normed value space. The condition on the row space matters. When A is the identity and there is just one site, the target is independent of U and the error stays zero for all δ.

**Upper bound.** Take a best surrogate G for F. Multiplying G by (1 − δ²)/(1 + eδ) puts its ratio to every U between 1 − r and 1 + r. This common scale cancels under normalization. Multiply the resulting mean by 1 − r². The previous scalar inequality and a norming functional give error at most r.

**Lower bound.** Take a signed dual witness l with Al = 0, F·|l| = 1 and F·l = e. Choose U_i = F_i(1 + δ sign(l_i)) on its support. Then U·l = e + δ and U·|l| = 1 + eδ. Dividing l by the latter produces the new dual witness. Two value assignments with opposite signs give the same observations and opposite targets. This argument uses a single admissible U for both histories.

## A checkable tolerance for the default bank

[Exact rational intervals](default.json) follow from the previous 16-order certificate. For a requested error τ at least e and below one, the inequality r ≤ τ is equivalent to δ ≤ (τ − e)/(1 − τe). With the original stored surrogate's error cap and τ = 0.1, a sufficient δ is at most 74504795149689610 / 1987450479514968961, about 0.03749. This is a relative half-width for positive multipliers. A 10% independent uncertainty already raises the ideal worst-case error to about 0.16173. In applications a failed sufficient check can trigger refinement of the class partition or direct evaluation.

## A query-dependent algorithm

[RobustMoments](../../experiments/robust_moments.py) stores one pair of moment tables per class. At each query supply positive lower and upper content multipliers for each class. The implementation uses their midpoints to scale the class masses and takes the largest half-width divided by midpoint as δ. The caller supplies a certified positional approximation bound. No historical key is fetched during this readout.

For example, if key k lies within radius h of class center c, then its exponential dot-product weight lies between exp(q·c − h‖q‖) and exp(q·c + h‖q‖) in Euclidean space. The relative half-width is tanh(h‖q‖). The rational implementation needs enclosing rational endpoints. A wider query norm can make this bound too large to help. Cluster construction and interval calculation remain caller costs. With C fixed classes and D state coordinates, the scalar version keeps 2CD rational entries. Each query sums over those entries plus the positional decoder construction. Rational bit lengths can grow.

The upper bound holds with class-specific intervals. Sharpness for independent perturbations need not hold for scores tied together by a shared query, or when the decoder also sees additional class information. The four exact collision tests use the independent uncertainty model. The seven-key test uses three class centers and base-two exponential scores. It checks all 128 choices of interval endpoints for each of five queries. These are exact finite computations, with no training or timing claim.

## Minimum writes on a product grid

[Grid.lean](Grid.lean) uses a distinguished zero digit. A label x selects the coordinates on which it is nonzero. The coefficient of a function at x is the alternating sum over all subsets of those selected coordinates, setting unselected digits to zero. The sign differs from the usual anchored coefficient by an overall sign for each label. A valid square encoder has no coefficients outside the allowed support family and its coefficient matrix is nonsingular. [Coordinates.lean](Coordinates.lean) proves that vanishing coefficients force a function to vanish. Linearity follows from the finite alternating sum.

[Writes.lean](Writes.lean) chooses a maximal nonzero extension of each matched label. The alternating sum survives every choice of the other coordinates. Each such choice therefore forces at least one nonzero row entry. A nonzero determinant term matches distinct rows to all labels. [Optimal.lean](Optimal.lean) attains the bound with an indicator per label, fixing additional digits to zero. The theorem `optimal_cells` proves existence for any finite downward-closed family. The objective is the total number of nonzero entries. Dividing by the number of positions gives mean writes for uniform positions, for fixed additive updates at minimum linear width.

For the arithmetic application, permute the former default digit p−1 to zero. A support set selects digits up through a highest level for each selected prime. Let d be the product of the corresponding prime powers. A divisor-closed bank allows exactly the supports with d in the bank. There are φ(d) labels at d. The cheapest extension fixes every digit of the largest bank member divisible by d. This gives the [mean-write formula](../integer_evidence/PAPER.md). This CRT identification and the totient count are written deductions. The default implementation was also enumerated over an entire period.

## Integer diagonalization with skipped levels

[PrimeStep.lean](PrimeStep.lean) constructs invertible additive coordinate changes over the integers. [Tower.lean](Tower.lean) applies them recursively for any level mask and any radix p = m + 2. At each node the stored parent mass is the sum of p child masses. The transform records the old outputs on these parent masses and the first p−1 child contrasts, using zeros at skipped levels. The omitted contrast is minus the sum of the others. At selected level a, each new output is p^a times the child mass minus p^(a−1) times its parent.

The theorem `tower_diagonal` proves diagonal equivalence for the whole recursion. The theorem `profile` gives the sum of any natural-valued statistic over the new diagonal. A nonzero old pivot stays in place and contributes p−1 new entries p^a. At an old zero the new entries are one p^(a−1) and p−2 copies of p^a. Missing levels simply add zero slots.

For prime p these contrasts are precisely the prime-power Ramanujan sums. The identification of the recursive indices with cyclic residues, removal of redundant rows, and the splitting of a mixed bank into prime-free cores in [SMITH.md](../integer_evidence/SMITH.md) are still written arguments. An independent integer elimination checks all nonempty subsets of levels 0 through 6, 4, 2 and 2 for primes 2, 3, 5 and 7 respectively.

## Replay

Use Lean and Mathlib 4.33.1 with the Mathlib packages on LEAN_PATH. From the repository root run

    bash research/grid_memory/check.sh
    python -BS -m research.grid_memory.audit | cmp - research/grid_memory/results.json
    python -BS -m research.grid_memory.default_bound | cmp - research/grid_memory/default.json
    python -BS -m unittest tests.test_grid_memory

We chose the local Apple M2 CPU over Colab because this study uses Lean kernel checks and exact integer and rational arithmetic. No cloud allocation was needed.
