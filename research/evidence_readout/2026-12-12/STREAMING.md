# Streaming evidence counts (2026-12-12)

Note on `StreamingEvidence` (`experiments/streaming_evidence.py`; tests in `tests/test_streaming_evidence.py`). It covers only the head with `kernel="arith"`, not general attention. It makes no speed claim.

## Formula

Let c_m(n) = Σ_{d | gcd(m,n)} d·μ(m/d) and κ = Σ_m β_m c_m/φ(m). The dense head returns E_i(v) = Σ_{j ≤ i, valid_j, x_j = v} κ(p_i − p_j).

Since d | (p_i − p_j) exactly when p_i ≡ p_j (mod d), let H_i(d, r, v) count valid j ≤ i with x_j = v and p_j ≡ r (mod d). Then E_i(v) = Σ_d w_d·H_i(d, p_i mod d, v), where w_d = Σ_{m : d | m} β_m·d·μ(m/d)/φ(m).

## Induction

A valid token i adds 1 to bin (d, p_i mod d, x_i) for each d, and changes nothing else. So if the state is H_{i−1} before token i, it is H_i after. Query i reads after its own update, so it sees j ≤ i. Chunks, even empty ones, only split this loop. The integer state does not depend on β, which enters through w_d at read time.

## Operation counts

Notation: M is the number of orders, K is the number of retained divisors (those d with a nonzero weight in some order), S = Σ d over the K retained divisors, B is the batch size, and V is the input vocabulary size. These are counts of operations and memory entries, not measurements.

- **Once per chunk.** The code either creates B·S·V zero int64 bins or clones the B·S·V bins of the incoming state. It also projects β onto the K divisors, which costs M·K operations.
- **Per token.** The code adds to B·K bins (one for each retained divisor and sequence) and reads B·K·V entries to form the output row.
- **Output projection.** The map from V input classes to the output vocabulary (`counts @ w_out.t()` in `forward`) is a separate step. It is not included in the counts above.

The dense `EvidenceHead.counts` works with the full prefix. By index, n(n+1)/2 query–key pairs are eligible (j ≤ i). The code evaluates κ on whole blocks of query rows against all keys up to the end of the block, then sets the masked upper-triangle entries to zero. So the number of evaluated pairs is not exactly n(n+1)/2.

## Storage

For fixed orders, B and V, the persistent histogram takes 8·B·V·S bytes (int64). This size does not depend on the prefix length n. For orders 1…16 and V = 16, S = 136, so the histogram takes 17,408 bytes per sequence.

The comparison below keeps the inputs of one sequence: int64 token, int64 position and bool mask, which is 17·n bytes. That is 2,176 at n = 128, 17,408 at n = 1,024 and 139,264 at n = 8,192. So the histogram is larger below n = 1,024 and the two are equal at n = 1,024.

Each call also holds a clone of the state, as described above, and returns an output of B·N·V entries for a chunk of N tokens. Those two, and any other temporary buffers, are not part of the persistent histogram size.

## Caveats

- In the finite cases of `tests/test_streaming_evidence.py`, streaming and dense agree within an absolute tolerance of 1e-11 (float64) and 5e-5 (float32). Some float64 tests use 1e-12. These are tolerances of named tests, not a general error guarantee, and the results are not bitwise equal.
- Tokens are int64 in [0, V). Positions are int32 or int64 with |p| < 2^62. The mask is bool, True marks a valid key, and masked queries still get an output.
- A state must match the batch size, vocabulary and divisor set. Calls leave the input state unchanged.

## Reproduce

From the repository root (needs torch; the tests skip without it):

```
python -m unittest tests.test_streaming_evidence -v
python -m experiments.streaming_evidence
```
