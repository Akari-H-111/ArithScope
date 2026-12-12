# Streaming evidence counts (2026-12-12)

Note on `StreamingEvidence` (`experiments/streaming_evidence.py`; tests in `tests/test_streaming_evidence.py`). It covers only the head with `kernel="arith"`, not general attention. It makes no speed claim.

Revised 2026-12-13. The first version counted operations per token, but the revised code has no token loop. Those counts are replaced below. The formula, storage figures and tolerances still stand.

## Formula

Let c_m(n) = Σ_{d | gcd(m,n)} d·μ(m/d) and κ = Σ_m β_m c_m/φ(m). The dense head returns E_i(v) = Σ_{j ≤ i, valid_j, x_j = v} κ(p_i − p_j).

Since d | (p_i − p_j) exactly when p_i ≡ p_j (mod d), let H_i(d, r, v) count valid j ≤ i with x_j = v and p_j ≡ r (mod d). Then E_i(v) = Σ_d w_d·H_i(d, p_i mod d, v), where w_d = Σ_{m : d | m} β_m·d·μ(m/d)/φ(m). The integer counts H do not depend on β, which enters through w_d at read time.

## How a chunk is computed

A valid token i adds 1 to bin (d, p_i mod d, x_i) for each d, and query i reads after its own update. The code does not loop over tokens. For each retained divisor d it finds H_i for all N queries of a chunk at once:

1. **Stable sort** each sequence by bin. Ties keep their order, so keys inside a bin stay causal. An unstable sort could let a query count a later key.
2. **Scatter** each sorted entry's valid flag (0 or 1) into a zero tensor [B, N+1, V] at its token class. A cumulative sum along the sorted axis counts valid keys so far.
3. **Segmented cumulative sum.** `searchsorted` finds the first entry of each bin. Subtracting the sum before it leaves the chunk count for that bin. A query counts its own key, and a masked key adds 0.
4. **Prefix continuation.** Gather the incoming state's count for each bin, add the chunk count, and scatter the result back to query order. One scatter-add then writes the chunk's valid tokens into a copy of the state.

So each query gets (state count) + (chunk count) = H_i. Splitting a stream anywhere gives the same integers.

## Operation counts

M is the number of orders, K the number of retained divisors (those d with a nonzero weight in some order), S = Σ d over them, B the batch size, V the input vocabulary size and N the chunk length. These count operations and memory entries. They are not measurements.

- **Once per chunk.** Create B·S·V zero int64 bins or clone the incoming state. Project β onto the K divisors, M·K operations.
- **Per divisor.** One stable sort of B sequences of N keys, one `searchsorted`, and a fixed number of passes over B·N·V entries. The histogram update writes B·N integers.
- **All divisors.** K sorts and K·B·N·V entry operations per pass. Comparisons inside the sort are not counted, because they depend on the library.
- **Output projection.** `counts @ w_out.t()` in `forward` is a separate step, not included.

The dense `EvidenceHead.counts` works with the full prefix. By index, n(n+1)/2 query–key pairs are eligible (j ≤ i). The code evaluates κ on whole blocks of query rows against all keys up to the end of the block, then zeroes the masked upper triangle. So the number of evaluated pairs is not exactly n(n+1)/2.

## Chunk temporaries and autograd

The histogram does not grow with the prefix, but temporaries grow with N. For one divisor the code holds a B·(N+1)·V prefix tensor, a gathered copy and `hits` (each B·N·V int64), then two float64 tensors of that shape. These sizes come from reading the code. We did not measure peak memory.

Without gradients, successive divisors can reuse this storage. With a trainable β, the multiplication by the weights saves one float64 `hits` tensor per divisor for the backward pass. That is about 8·K·B·N·V bytes until backward. The integer counts carry no gradient, so β gets its gradient only through the weights. A smaller N lowers the temporaries, but each call then clones the state again.

## Storage

For fixed orders, B and V, the persistent histogram takes 8·B·V·S bytes (int64), whatever the prefix length n. For orders 1…16 and V = 16, S = 136, so it takes 17,408 bytes per sequence.

One sequence's inputs (int64 token, int64 position, bool mask) take 17·n bytes: 2,176 at n = 128, 17,408 at n = 1,024 and 139,264 at n = 8,192. So the histogram is larger below n = 1,024, and the two are equal at n = 1,024. The state clone, the output and the temporaries are not part of the persistent size.

## Tests

- **Dense comparisons.** Counts, logits and parameter gradients match the dense head in float32 and float64, with and without a mask. A resumed run also matches an explicit causal matrix.
- **Tolerances.** Absolute 1e-11 (float64) and 5e-5 (float32). Some float64 tests use 1e-12, and the resumed gradient test uses 1e-10. These belong to named tests, not to a general error guarantee. The results are not bitwise equal to dense.
- **Exact checks.** An integer oracle from closed-form Ramanujan sums matches bit for bit, including extreme positions and masked queries. Each tested split into chunks reproduces the full-chunk output and state exactly.
- **Synthetic comb.** One chunk of 32,769 tokens (2^15 + 1) uses orders 1, 2, 4, 8 and β = (1, 1, 2, 4), so κ(Δ) = 8 when 8 | Δ and 0 otherwise. Each count must equal 8 times the valid keys so far in its residue class mod 8, and the histogram must equal `bincount`, both exactly.
- **Inputs.** Tokens are int64 in [0, V). Positions are int32 or int64 with |p| < 2^62. A True mask entry marks a valid key, and masked queries still get an output. A state must match the batch size, vocabulary and divisor set, and calls leave it unchanged.

## Environment

We compute the exact references locally with PyTorch on the CPU of an M2 Mac. We also ran one finite validation of the vectorized implementation on a Colab NVIDIA L4 GPU with CUDA. The details are in the [CUDA check](../2026-12-13/CUDA.md). We make no speed claim.

## Reproduce

From the repository root (needs torch; the tests skip without it):

```
python -m unittest tests.test_streaming_evidence -v
python -m experiments.streaming_evidence
```
