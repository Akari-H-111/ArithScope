# Arithmetic codes and a shared query

[Arithmetic minimum](Arithmetic.lean) · [Residue counts](Residues.lean) · [Mixed orders](Mixed.lean) · [Variance bound](Variance.lean) · [Replay](refined.json)

## Value variance can rule out unnecessary shrinkage

Hold keys and values fixed. Replace the full query q by a rounded query q0. The resulting coarse softmax probabilities are p. The exact probabilities are proportional to p times exp(s), where each score change s_i equals the dot product of q−q0 and key i divided by the square root of the head width.

Let B bound the range of s. One inexpensive bound multiplies the norm of the query residual by twice the largest centered key norm and divides by the square root of the width. Translation of the keys adds a common logit and preserves the softmax. The smaller of the centered and uncentered bounds is valid. Computing the actual range from all score changes is a diagnostic that needs the omitted dot products.

Scale exp(s) by a common positive number so that the largest and smallest factors average to one. The factors r_i then lie within δ = tanh(B/2) of one. Let m be their mean under p, let z be the coarse value average, and let y be the exact average. The variance of r under p is at most δ² − (m−1)². Consequently

    (1 − δ²) Var(r) ≤ δ² m².

The gap after substituting the variance upper bound is the square of m − (1 − δ²). Apply Cauchy–Schwarz to the weighted sum of (r_i − m)(v_i − z), which equals m(y − z). This gives

    ‖y − z‖ ≤ σ sinh(B/2),    σ² = Σ p_i ‖v_i − z‖².

Lean proves the squared inequality for normed vectors and supplied relative bounds in [tilt_error](Variance.lean). The translation from score range to relative bounds uses the elementary exponential identity above. For Euclidean values one extra scalar per value, its squared norm, suffices to compute variance from the coarse weights.

For values of norm at most one, the [scaled ratio](../integer_evidence/Minimax.lean) has error at most δ. The scale is 1 − δ². Select the unscaled mean when its variance bound is smaller, and use the scaled mean otherwise. The selected upper bound never exceeds δ. Actual errors can still increase. This gate uses the value information available in a full attention calculation. It does not change the minimax theorem for a decoder that only sees fixed linear observations.

### Local numerical replay

One private Qwen2.5-7B capture supplied five layers, four lengths and 28 query heads. We used all 1,120 combinations after including two rounding levels. The counts below pool dependent measurements. [Pilot](pilot.json) and [post-hoc refinement](refinement.json) use the same inputs. Each error is divided by the largest value norm of its KV head and prefix. The 0.1 test concerns the analytic bound evaluated in FP64.

| Retained fraction bits | Cases | Center bound ≤ 0.1 | Selected bound ≤ 0.1 | Selected unscaled | Scaling lost to unscaled in pilot |
|---:|---:|---:|---:|---:|---:|
| 4 | 560 | 1 | 129 | 559 | 556 |
| 8 | 560 | 545 | 560 | 560 | 399 |

At four bits the unscaled error was already below 0.1 in every observed case. The selected bound still exceeds 0.1 in 431 cases. At eight bits the gate always chose the unscaled mean. It lost to scaling on 161 inputs. The rule optimizes a bound. Neither timing nor generation quality was measured. This experiment reads all keys and values and rounds the query after capture.

Colab was considered. The private tensors stayed on the Apple M2 CPU. Only aggregates and the input digest are retained here. With the matching local capture, use Python 3.11 or later and NumPy. The independent implementation reconstructs the gate and output errors with a second quantizer and direct weighted squared distances.

    python -m research.crt_content.replay "$CAPTURE"
    python -m research.crt_content.replay "$CAPTURE" --refine
    python -m research.crt_content.independent "$CAPTURE"

## From the digit grid to arithmetic orders

Consider a finite divisor-closed bank M. Write L for its least common multiple and use CRT digits with zero as default. Let digits(m) contain the first v_p(m) digits in each prime coordinate. The allowed supports are all subsets of those digit sets. A label has order d equal to the product of prime powers up to its last nonzero digit in each coordinate. Thus its support is inside digits(m) exactly when d divides m. Reduction modulo m is onto and identifies two points exactly when those digits agree.

[Residues.lean](Residues.lean) derives both counts from that coding condition. Exactly m labels lie inside digits(m) and each zero fibre has L/m points. [Arithmetic.lean](Arithmetic.lean) derives the individual multiplicities by strong induction from the totient divisor sum. For each d choose the largest member M(d) divisible by d. The minimum total number of nonzero entries among valid square encoders is

    Σ_{d in M} φ(d) · (L / M(d)).

Divide by L for mean writes. These Lean theorems take digit incidence, downward closure and the residue coding properties as hypotheses. The explicit identification of a natural residue with its prime-power digits above remains a written application of CRT.

## Combining prime-power towers

Fix p. Write L = N p^a with N coprime to p. Each active order has the form u p^b with u dividing N. The following written argument supplies the hypotheses for [Mixed.image_product](Mixed.lean).

Use the integer path encoder Q_u and its decoder P_u on a period of N sites. They have φ(u) intermediate coordinates. The product P_u Q_u is the circulant C_u of unnormalized Ramanujan sums. Its rank is φ(u) by primitive character orthogonality. Hence P_u is injective and Q_u surjective over the rationals. Since C_u C_v equals zero for distinct orders and C_u² = N C_u, cancellation over the rationals gives the integer identities Q_u P_v = 0 for u distinct from v and Q_u P_u = N I. The same proof works at period u for the output side.

After CRT, the map from all inputs to the stack of all requested shifts factors as P D Q. Here Q stacks the encoders at period N. The map D applies the corresponding prime-power tower to each primitive coordinate of each core. The map P decodes each output block at period u. To see the factorization on a single site, the core pairing gives c_u and the tower gives the prime-power sum. Their product is the required Ramanujan sum. Retain all shifts when making this identification. Redundant contrasts can subsequently be dropped by the zero-sum relation in each sibling group.

Modulo p^s the stacked Q has a right inverse from the concatenated P_u divided by N. The blockwise P has a left inverse from the output encoders divided by u. These scalars are units. Lean proves that the image size is then the product of the tower image sizes. It also proves that all multiplicities are recovered by taking two successive differences of log image sizes, given the Smith image formula. The construction of the actual CRT maps and the general Smith image formula remain outside this formalization.

[Exact checks](cross.json) cover 440 ordered projector pairs and 2,899 image-size comparisons on 268 banks. The pair checks use the least common period of each pair. Any larger common period repeats the sum. The image counts compare independent local elimination on the full and separated matrices.

## Verification

With Lean 4.33.1 and matching Mathlib dependencies on LEAN_PATH, run from the repository root

    bash research/crt_content/check.sh
    python -BS -m research.crt_content.cross | cmp - research/crt_content/cross.json
    python -m pytest tests/test_crt_content.py
