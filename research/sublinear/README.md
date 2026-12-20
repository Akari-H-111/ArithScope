# Smith profiles and attention without a prefix scan

Two questions motivated this study on 2026-12-16.

* **Which rows carry independent arithmetic information?** Lean proves an image formula for cyclic histograms at every precision. It also recovers the local Smith multiplicities by finite differences.
* **Can a query skip even the high bits of most keys?** Yes, if we can afford a large index at fixed effective dimension. We tested a smaller index on a Qwen2.5-7B capture. It fetched every key.

Both attention methods are exploratory. We kept the default model and all confirmatory runs unchanged.

## A local Smith formula in Lean

[Ramanujan.lean](Ramanujan.lean) contains the main theorem, `Canonical.ramanujan_smith`. Fix a positive N, a prime p coprime to N and a depth n. Use the period L = N pⁿ and a finite set of orders dividing L. For each d dividing N, select the levels a for which d pᵃ belongs to that set. The code allows empty sets and gaps. It ignores orders outside the period.

The input is an arbitrary integer histogram on ℤ/L. We use CRT coordinates for both the input and the shifts. On the coprime side the coefficient is

    c_d(x,y) = Σ_{r b = d} μ(r) b [x ≡ y mod b].

On the p side a shift t at level a > 0 uses the difference

    pᵃ [j ≡ t mod pᵃ] − p^(a−1) [j ≡ t mod p^(a−1)].

At level zero it uses one. We retain all shifts, including repeats. Let w(d,i) be the integer pivots from [the tower recursion](../grid_memory/Tower.lean). For each precision s ≥ 0, the theorem gives

    |image mod pˢ| = p^E(s)
    E(s) = Σ_{d | N} φ(d) Σ_{i with w(d,i) ≠ 0} max(0, s − log_p w(d,i)).

[ProfileLaw.lean](ProfileLaw.lean) proves that the multiplicity at k equals E(k+1) + E(max(0,k−1)) − 2 E(k). It counts the pivots equal to pᵏ with the same φ(d) weights. In particular, the formula includes unit pivots. Zero pivots never contribute.

| Step | Checked result |
|---|---|
| [Canonical](Canonical.lean) | Construct one digit per prime and place from the factorization of N. For every divisor, prove separation and the product of the selected radices. |
| [Bands](Bands.lean) and [Ramanujan](Ramanujan.lean) | Sum the digit kernels over divisors. Apply Möbius inversion to recover the integer coefficient above. |
| [Cores](Cores.lean) and [ArithmeticSmith](ArithmeticSmith.lean) | Factor the modular map through the digit basis. Count each fibre by its totient and reindex the input by CRT. |
| [Cyclic](Cyclic.lean), [AllRows](AllRows.lean), [Shifts](Shifts.lean) and [Flat](Flat.lean) | Prove that every omitted sibling is redundant. Match each scaled contrast to the complete list of shifts and prove equal image sizes. |
| [Unified](Unified.lean) and [Smith](Smith.lean) | Handle the related case of overlapping digit masks by taking the union of levels at each label. |

The Lean formula works for the specified kernels with any radix p = m+2 coprime to N. Primality gives the classical Ramanujan and p-adic interpretation. For the usual one-coordinate convolution, CRT and multiplicativity identify each pair of shifts with a shift modulo d pᵃ. The input period can be the least common multiple of the orders. This interpretation and the assembly of integer invariant factors across primes use the classical facts in [the written proof](../integer_evidence/SMITH.md). We do not formalize a general matrix Smith normal form algorithm.

## A query index for exact score order

[RankIndex](../../experiments/rank_attention.py) takes keys in dimension d and values of fixed width. Absorb the temperature into the query. All visible keys and values enter the build. A query reads a path in a search tree and one list of summaries. It needs no separate pass over the high bits of the keys.

### Locating a query

For two linear scores, solve their equality for the last query coordinate. The crossing is a linear function of the other coordinates. If the two last coefficients coincide, pass both shorter forms to the next recursion. Recursively partition the shorter queries so that all crossing heights and parallel pairs have fixed order. In one dimension the sign suffices.

For each region, sort the heights at an interior witness. Insert one witness into every gap and both unbounded intervals. If there are no heights, use zero. Each pair of scores has constant order inside a resulting region. A query first locates its shorter prefix. A binary search among the stored heights then finds its region. At ties, the query lies in the closure of the selected region. Continuity preserves the weak order, even if several heights coincide.

### Error from grouping adjacent ranks

Set ε = 1/D for integer D ≥ 2. Sort in decreasing score order. Start at a = 0 and store ranks a+1 through b, where

    b = min(n, a + max(1, floor(a/(D−1)))).

Repeat from b. A record holds both endpoint keys, the count and the sum of its values. Write w for the exponential weights after a common shift. Replace each weight by the last weight of its group to get l, or by the first to get u. Put L = Σ l and U = Σ u. Return the vector Σ lᵢ vᵢ / U.

To prove L ≥ (1−ε)U, first take a unit step ending at rank k. At a boundary the two counts coincide. Inside a group they are a and b. The grouping rule gives (D−1)b ≤ Da. Every decreasing nonnegative sequence is a sum of such steps with coefficients wₖ − wₖ₊₁, taking wₙ₊₁ = 0. The inequality follows by addition.

Each lᵢ/U lies below the exact normalized weight. The sum of the differences is 1−L/U. The vector error is therefore at most (1−L/U) maxᵢ ‖vᵢ‖. [RankBound.lean](RankBound.lean) checks the implication for unit-bounded values given the prefix counts, nonnegative steps and weight bounds. The locator, conversion of exponentials to steps and runtime costs use written arguments. Python orders rational scores exactly after input conversion. Exponentiation and accumulation use FP64. The numerical checks allow 1e−9 slack.

### Read and build costs

Once a ≥ 2(D−1), each untruncated step increases a by at least a/(2(D−1)). Thus one list contains O(D log(n+1)) records. The number of forms at most squares up to a constant in each recursion. Summing binary search depths gives O(2ᵈ log(n+1)) crossing tests. Counts refer to record accesses. They exclude the bit cost of exact arithmetic and the size of each vector.

The construction can require O_d(n^(2ᵈ−2)) regions for fixed d. Each final region requires sorting n scores and building its list. The implementation caps pairs, cells and records and raises an error before an oversized build. Index storage dominates even small examples in [lowrank.json](lowrank.json).

| d | Keys | Regions | Stored records | Most records read | Most crossing tests | Queries |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 65,536 | 2 | 196 | 98 | 0 | 65 |
| 2 | 64 | 3,884 | 124,288 | 32 | 11 | 128 |
| 3 | 7 | 6,160 | 43,120 | 7 | 13 | 65 |

The four maxima in each JSON row are crossing tests, records, radius and observed error. At d = 1 the largest observed error was 0.000195 after rounding, with ε = 0.1.

### Appending tokens

`RankStream` keeps one run per set bit of the prefix length. A carry rebuilds one larger run. Queries share one exponential shift and add all lower and upper masses before division. Since the bound adds across runs, the error allowance stays ε. A query reads O((2ᵈ+D) log²(n+1)) records and cuts. The raw rows remain available for rebuilds. In one dimension rebuilding sorted runs costs O(log²(n+1)) amortized work per append, with a worst case of O(n log n).

[The post-hoc replay](stream.json) checks five queries at each of 14 prefixes. At 16,383 rows the query read 500 records. At 16,384 it read 85, after a carry rebuilt all 16,384 rows. Across that stream 131,072 rows entered builds, including repeated work.

## What happened on the saved Transformer tensors

We used the same private Qwen2.5-7B capture as in [the earlier study](../crt_content/). Each observation concerns one visible prefix. The five layers share a sequence and the prefixes overlap. These trials do not estimate performance on independent prompts.

### A small tree over all 128 coordinates

[BoxIndex](../../experiments/box_attention.py) groups 16 keys per page. Each node stores FP16 coordinate minima and maxima and an FP64 sum of values. Seven heads share the union of requested pages. The planner uses [the earlier integer score bounds](../../experiments/omit_kv.py) and reads a value sum only when at least one head needs it.

A node of size c with score lower bound l gives a witness W = l + log c ≤ log Z. The code rounds this witness down and keeps the largest one seen. A node with upper score at most W − log(4n/ε) can be omitted. These omissions lose at most εZ/4 across all n rows. For a node of width at most ε/4, using its lower weight throughout loses at most ε/4 of its mass. The remaining leaves use individual scores. All substitutions decrease weights. Renormalizing doubles the lost fraction at most, so the vector error is at most ε times the largest value norm in real arithmetic.

The tree has no distribution-free saving. At every expanded node at least one active head exceeds the width threshold. The sum of widths over nodes and heads at that depth, divided by the threshold, bounds the number expanded. Overlapping coordinate ranges can make this bound large.

[The synthetic controls](synthetic.json) used 65,536 rows at the largest size and ε = 0.1.

| Keys | Boxes read | Value sums | Raw keys | Raw values |
|---|---:|---:|---:|---:|
| Monotone | 255 | 224 | 0 | 0 |
| One spike | 25 | 12 | 16 | 1 |
| Alternating | 8,191 | 0 | 65,536 | 65,536 |

On [the capture](boxes.json) both input order and descending key norm gave the following totals per layout. Each row pools 80 decisions. We count 512 bytes per box, 1,024 per sum and 256 per raw key or value. The [previous high-eight-bit method](../omission/summary.json) used the refined norm bound. It still scanned every key prefix.

| ε | Keys | Values | Tree bytes | Dense bytes | Previous method, bytes |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 593,920 | 562,722 | 334,070,272 | 304,087,040 | 162,829,952 |
| 0.01 | 593,920 | 586,679 | 340,203,264 | 304,087,040 | 236,948,224 |

No head skipped a key in either layout. The totals count logical reads. They exclude build costs, temporary arrays and hardware cache effects.

### A one-dimensional index from an earlier query

After the box experiment, we tested the rank index along the direction a from a probe 1,024 tokens earlier. We projected the current scaled query q onto that line as t a. We built an index per head from the scores along a before using q. The first probe has no predecessor. [The replay](rays.json) uses lengths 4,096, 8,192 and 16,384. The layer field indexes the list in [protocol.json](protocol.json).

To reuse this result for q, let ρ be the maximum key distance to the mean key. The residual scores after centering lie between ±h for h = ρ ‖q−t a‖. The ratio of the largest and smallest likelihood ratios is at most exp(2h). For a nonnegative likelihood ratio with mean one in [A,B], the chord bound on absolute deviation gives at most 2(B−1)(1−A)/(B−A). At fixed B/A this is largest when AB = 1. The resulting correction is 2 tanh(h/2), with zero correction for a constant ratio. Add this to the projected radius before accepting an answer. Errors below use the maximum value norm as the unit.

| ε | Checks | Most records read | Largest projected error | Largest error against q | Safe for q |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 420 | 85 | 0.037832 | 0.823265 | 0 |
| 0.01 | 420 | 664 | 0.003505 | 0.824655 | 0 |

All projected checks passed. All original queries required fallback under this sufficient test. The replay computes both dense references for comparison. It does not measure a deployed fallback or a GPU speedup. The open problem is to control both the index size and the residual for changing, full-dimensional queries.

## Reproduction

We chose the local Apple M2 CPU after considering Colab. Lean and exact rational comparisons use the CPU, and the private capture stays offline. We used Python 3.13.16 and NumPy 2.5.4. Run from the repository root with Lean 4.33.1. Put the library directories of Mathlib at commit `0df444a360eaa60ab8c11dca51a86af692955474` and its dependencies on LEAN_PATH.

    bash research/sublinear/check.sh | cmp - research/sublinear/axioms.txt
    python -BS -m research.sublinear.verify | cmp - research/sublinear/summary.json
    python -m pytest tests/test_sublinear.py
    python -W error -m research.sublinear.replay | cmp - research/sublinear/synthetic.json
    python -W error -m research.sublinear.rank_replay | cmp - research/sublinear/lowrank.json
    python -W error -m research.sublinear.stream_replay | cmp - research/sublinear/stream.json

Use a shell with pipefail enabled. The Lean script rebuilds the local imports in a temporary directory and checks the printed axioms. The standard-library [audit](verify.py) checks coverage, read counts, budgets and stored error inequalities. It cannot verify missing raw tensors. To recompute the two private tables, set CAPTURE to the file with the [pinned SHA-256](../crt_content/replay.py).

    python -W error -m research.sublinear.replay "$CAPTURE" | cmp - research/sublinear/boxes.json
    python -W error -m research.sublinear.rank_replay "$CAPTURE" | cmp - research/sublinear/rays.json

Exact file comparisons target the local environment. Floating-point reductions may differ on other backends.
