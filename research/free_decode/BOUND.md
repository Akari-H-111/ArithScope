# A rolling sample under adaptive queries

The previous [shared-prefix study](../shared_prefix/) required nearby queries. We now keep the first 16 rows and a recent ring exactly. A uniform reservoir of m slots represents the older rows between them. A row displaced from the ring enters the reservoir without any test on its key, value or attention score.

This note bounds local attention error in an ideal stochastic model. It allows the query to depend on the reservoir. It even allows later keys and values to depend on earlier outputs. The price for a bound that holds for all queries is a large factor involving the norm caps. The estimate can be vacuous at the norms of a trained model.

## A predictable stream

Consider one KV group. Let j count the rows that have left its recent ring. Assume that the j-th feature zⱼ in a real Hilbert space is fixed before the j-th replacement draw. It may depend on all earlier draws. Suppose ‖zⱼ‖ ≤ C. Let Rⱼ be the mean of the m slots after j ≥ m displacements and define

    Eⱼ = j Rⱼ − Σᵢ₌₁ʲ zᵢ.

The first m rows fill the slots exactly, so Eₘ = 0. For j > m, each slot has probability 1/j of replacement and all other outcomes leave the reservoir intact. The draw is conditionally uniform. Define Wⱼ = (j/m)(zⱼ−Y) if the displaced slot held Y and Wⱼ = 0 on a miss. Then

    E[Wⱼ | past] = zⱼ − Rⱼ₋₁,
    Eⱼ − Eⱼ₋₁ = Wⱼ − E[Wⱼ | past].

The conditional second moment of Wⱼ is at most (m/j)(2Cj/m)². Centering can only decrease it. The previous error is fixed given the past, so its cross term with the centered jump vanishes. Summing the increments gives

    E ‖Eⱼ‖² ≤ (2C²/m) [j(j+1) − m(m+1)].

The argument also applies if we stop updating the error at the first crossing of a threshold. Each subsequent increment is zero. For j ≤ J, the probability that any ‖Eⱼ‖ exceeds u is at most the displayed bound at J divided by u². For j < m use zero error. This argument avoids assuming an unbiased estimator conditional on a future sequence that the sample helped generate.

## The exponential kernel

Let q include the attention scale. Fix deterministic positive bounds ‖q‖ ≤ Q, ‖k‖ ≤ K and ‖v‖ ≤ M. Use normalized values v/M. Write Φ(x) for the sequence of tensor powers x^⊗r / √(r!) including the scalar 1. The exponential series gives ⟨Φ(x),Φ(y)⟩ = exp(⟨x,y⟩). The squared norm is exp(‖x‖²). Set a = √(Q/K) and

    z = Φ(a k) ⊗ (1, v/M).

Now C² = 2 exp(QK) is sufficient. This is an analysis device. The decoder stores raw sampled pairs and their common weight j/m. It never materializes these tensors.

For a query q, contracting Eⱼ against Φ(q/a) gives the joint error in the denominator and normalized numerator. Its squared norm is at most exp(QK) ‖Eⱼ‖², simultaneously for every such q. Exact rows contribute zero to the difference. Let Z be the true mass of n visible rows, with n ≥ j. Then Z ≥ n exp(−QK). The sampled output has norm at most one. Its difference from the true normalized output is at most the sum of the absolute mass error and the vector error, divided by Z. Consequently

    ‖ŷ−y‖² / M² ≤ 2 exp(3QK) ‖Eⱼ‖² / n².

For a fixed step this implies

    E [‖ŷ−y‖² / M²] ≤ 8 exp(4QK) (1+1/n) / m.

For a uniform statement over all steps with n ≥ n₀ and at most J displacements, the probability of ever exceeding relative tolerance ε is at most

    min(1, 8 exp(4QK) J(J+1) / (m n₀² ε²)).

Here relative means divided by M. For more groups one can sum the failure probabilities. Heads in the same group already share the uniform query bound. These are local bounds on the same evolving input state. They give no guarantee on a long sequence of argmax choices, nor on the quality of a particular pseudorandom seed. We do not use them as an online acceptance rule.

## Cost and limits

For a declared horizon H, set m = 4⌈√H⌉ and use 2⌈√H⌉ recent rows. At fixed width the persistent KV state, attention work and pair reads are O(√H) per step near that horizon. A push changes one ring slot and at most one sample slot. The code rejects an overrun. A new horizon would require a fresh policy. For fixed norm caps the local root mean square bound scales as H^(−1/4) near the horizon. No bound on index size forces the sample to retain an isolated decisive key. A [test](../../tests/test_online_decode.py) makes this failure explicit.

[Reservoir.lean](Reservoir.lean) checks the centered second-moment identity and summation of the recurrence. [Replacement.lean](Replacement.lean) checks the probability-weighted increment budget under its finite hypotheses. [Ratio.lean](Ratio.lean) checks the normalization inequality. The predictable-stream argument, probability model, tensor expansion and their composition are written mathematics.

## Verified proposal blocks

A second decoder uses the sample to propose a block. The full model streams each historical page once across all query positions of that block. It retains the new KV rows only through the accepted input prefix. For a horizon H and a block cap B, the draft reads O(B√H + B²) pairs per round. The verifier reads O(H+B). If B scales as √H and the average number of committed tokens scales as B, the combined amortized cost is O(√H) per token. With one commit per round it can be linear. The finite experiments cap the entire output at 32 tokens and cannot establish a growing acceptance rate.

[Online.lean](Online.lean) checks the shifted softmax merge, ratio invariance and an amortized inequality conditional on the payload and acceptance bounds. In real arithmetic a causal model gives the same next-token prediction under block verification until the first draft mismatch. The verifier emits its own correction and discards later KV rows. The numerical equality of generated tokens in an experiment is a separate check.
