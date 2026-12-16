# Deciding which key and value rows to fetch

[Reference implementation](../../experiments/omit_kv.py) · [Observed workloads](summary.json) · [Proofs](#lean-coverage)

The planner can skip key suffixes and whole values on the same query. It always scans a fixed-width key prefix for every visible row. This keeps score work linear in the history length. The decision procedure is an exploratory CPU implementation for FP16 snapshots. It does not change the default model.

## Read order

1. Before the query, pack each key into two planes. The high plane holds 8 or 12 bits per component. The low plane holds the remaining bits. The planes together reproduce the original FP16 words. A 16-bit control uses the complete key. The optional variant also stores a one-byte upper bound on each value norm relative to the snapshot maximum M.
2. Use only the high plane and the queries to enclose each scaled score. For each head, discard a prefix of the rows ordered by increasing upper cost. Gather the union of requested key suffixes across the seven heads once.
3. Recompute score intervals for the refined keys. Spend the remaining allowance on skipping values. Gather the union of requested value rows once. No omitted key or value enters the output. The returned IDs, mass bounds and denominator policy permit a separate audit.

Each query receives just the high plane, the two fetch callbacks, its error budget and any supplied norm metadata. The caller must supply matching immutable planes and correct ceilings. Preprocessing examines the complete snapshot. Changing M can require recoding earlier rows. A causal caller builds the snapshot from the visible prefix only.

## Error guarantee

Use one common exponential shift per query. Let Z be the exact positive mass of refined keys and t the remaining mass. Let U be a certified upper bound on t. Let N be the weighted vector sum of values read. For skipped values whose keys were refined, let D be their mass weighted by their true norm divided by M. We may charge an upper bound instead. Take the zero answer for an all-zero value table.

For the exact output y, return the estimate

    yhat = N / (Z + U).

Write B and C for the missing contributions from refined and unrefined keys. Their norms are at most DM and tM. The following identity gives the bound directly.

    (Z + U)(y − yhat) = B + C + (U − t)y
    ‖y − yhat‖ ≤ M (D + U) / (Z + U).

Since the norm of y is at most M, the test with any lower bound L on Z is

    D + (1 − ε)U ≤ ε L.

In the uniform-ball relaxation, omitted vectors of opposite sign at mass U force a worst-case radius of at least M(D+U)/(Z+U) when those endpoint contributions are attainable. Per-row constraints can yield a tighter problem. The aggregate proof makes no assumption of independent observations.

For ε = 1/d, write a and b for the per-row lower and upper mass ticks. A row discarded at the key stage spends a + (d−1)b from the sum of all a. The implementation divides first with outward rounding to avoid int64 overflow. For values it charges b, or ceil(b · code / 255) with norm metadata. Taking unions of reads removes omissions. The planner checks the residual budget after recomputing the common shift. It can revert to the first bounds per head if rounding consumes the margin.

## Arithmetic and scope

Inputs have 128 components, at most 16,384 rows, absolute key entries at most 512 and absolute query entries at most 128. A binary16 coordinate times 2^24 is integral. Splitting this integer at 16 bits keeps all partial dot products within exact binary64 integer range. The code combines the limbs in signed int64 to floor the scaled dot at units of 2^-16. It encloses the coefficient 1/sqrt(32768) between neighboring multiples of 2^-31. Sign-aware endpoint products then enclose the scaled logits in units of 1/4096. The largest absolute pre-product is at most 2^39 + 2, so multiplication by at most 11,863,284 fits int64.

The exponential table rounds outward with 12 guard bits and 44 fractional bits. For indices beyond the table, the lower bound is zero and the upper bound is the last entry. The integer selection stage keeps a positive lower mass or rejects the input. The vector evaluation uses NumPy FP64. Its observed error is checked separately. Lean does not verify the Python program, floating-point hardware or the integrity of external metadata.

## Exploratory replay

The [pilot](protocol.json) used no value metadata. The [refinement](refinement.json) used the same private Qwen2.5-7B capture after seeing those results. Each arm pools five layers, four lengths and four KV groups. Each group has seven query heads. The prefixes overlap. The data are a single dependent workload. All queries and the original tensors stayed local on an Apple M2 CPU. Colab was considered and declined for the private replay.

Modelled payload in decimal MB, with separate 128-byte aligned planes and seven-head sharing, including norm metadata in the second study:

| Budget | Dense K + V | Pilot full K | Pilot high 8 | Pilot high 12 | Refined full K | Refined high 8 | Refined high 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 304.09 | 196.37 | 185.27 | 179.61 | 174.13 | 162.84 | 165.48 |
| 0.01 | 304.09 | 256.64 | 253.80 | 250.90 | 239.53 | 236.96 | 238.55 |

At 0.1 the 8-bit refined arm skipped 100,603 key suffixes and 503,809 value rows among 593,920 rows. It skipped both kinds in 61 of 80 groups. At 0.01 the counts were 29,294 and 249,939, with 58 groups skipping both. The maximum observed normalized errors were 0.068059 and 0.006632 after rounding upward.

Twelve bits gave the smallest logical payload with norm metadata. Two 64-byte suffixes can share a line, so reading one often pays for both. At 0.01 the 12-bit refined arm used more aligned bytes than the full-key control in 51 of 80 groups. The best pooled result cannot be assumed on another workload.

These totals exclude temporary traffic, sorting, setup, and cache behavior. Each head sorts up to n rows twice. The dense control for V omission has less arithmetic. We measured no hardware speedup. A worst-case query can require every row, plus metadata in the refined study.

## Lean coverage

- [CRTCode](CRTCode.lean) instantiates the grid theorem for orders 1 through 16. The minimum total over one period is 4,460,760 nonzero updates for valid square additive encoders. [Coverage](Coverage.lean) proves separation from a chain and lcm cover and gives a bijection on the 720,720 positions.
- [Digit](Digit.lean) constructs explicit dual maps on each digit and proves both contraction identities on a product grid. [DefaultBand](DefaultBand.lean) checks their order products against the scaled Ramanujan lookup for arbitrary natural offsets in the default bank.
- [Projection](Projection.lean) proves the image product for a stack of digit kernels over a coprime modulus. [TowerImage](TowerImage.lean) transports the previous integer tower diagonalization through reduction. [Image](Image.lean) counts the modular diagonal image. The remaining general correspondence from arbitrary cyclic banks to the digit and tower presentation is described below.
- [Tail](Tail.lean) proves the vector bound, budget implication and two-endpoint obstruction. [Exponential](Exponential.lean) checks outward rounding of the exponential table for all natural indices. [Axioms](axioms.txt) records the compiled declarations.

For a general mixed bank fix a prime p and split the period into its p-power and coprime factors by CRT. On the coprime side, give each base-r digit a mode. Unused digits contribute one. For order r^a the first a−1 digits give r times equality and the top digit gives r times equality minus one. Their product is the prime-power Ramanujan sum. A primitive label is nonzero at the top digit, arbitrary below it and zero above. There are φ(u) such labels at core u. After transforming the coprime digits, each such label receives the p-power tower selected by that core. The zero modes and the redundant last sibling contribute no new image coordinates. Apply the image product and the tower count and then take two differences of log image sizes as in [Mixed](../crt_content/Mixed.lean). This last identification for every arbitrary order set, including the bookkeeping of repeated rows and reindexing, remains a written argument. The individual Lean lemmas are checked separately.

## Reproduction

From the repository root, with Lean 4.33.1 and matching Mathlib builds on LEAN_PATH:

    bash research/omission/check.sh
    python -BS -m research.omission.aggregate | cmp - research/omission/summary.json
    python -m pytest tests/test_omit_kv.py

With the matching local capture and Python 3.11 or later:

    python -m research.omission.replay "$CAPTURE"
    python -m research.omission.replay "$CAPTURE" --refine
    python -m research.omission.verify "$CAPTURE"

The final checker reuses the planner and compares actual fetch IDs to the stored digests. It independently computes dense scores and outputs, checks the omitted mass against the certificate, and checks the recorded errors for 6,720 head decisions. The small tests include all in-range FP16 key patterns, exact integer dot references, exponential endpoints and callbacks that reject any extra row.
