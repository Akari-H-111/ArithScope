# When can all seven Qwen heads skip a shared prefix?

In the [previous replay](../certified_tail/) some individual heads could skip keys. Every group still needed the complete union. This study tests a different setting. A serving system has already seen one branch of an immutable prefix. A new branch changes the suffix. Can the decoder answer the last query in the new branch without reading any old KV row?

We use the original RoPE queries of Qwen2.5-7B. The method requires no distance penalty. It exploits a small change in the query, wherever the keys came from. A group reads its entire prefix once if any head fails. The raw cache remains available for that fallback.

## A certificate for one head

Absorb the score scale into both queries. Write a for a reference query and q for the current one. On the fixed prefix, let p be softmax of the scores a·k. Store the log partition, the means μ = Eₚ k and v̄ = Eₚ v, and the radius R = max ‖k−μ‖. Put x = k−μ and δ = q−a. The prefix mass needs the factor

    S = exp(log Zₐ + δ·μ).

Omitting the shift δ·μ would change the balance between prefix and suffix. The remaining change in each score is u = δ·x. Its p-weighted mean is zero. We use the identity exp(u) = 1 + u + r(u). For |u| ≤ b = R‖δ‖,

    0 ≤ r(u) ≤ φ(b) u²,      φ(b) = (exp(b)−1−b)/b²,      φ(0) = 1/2.

Compare the power series term by term after factoring out u². For small b the code uses the upper bound exp(b)/2, which follows by integrating (1−t)exp(tb) over the unit interval.

Write C = Eₚ[xxᵀ] and J = Eₚ[x(v−v̄)ᵀ]. The first-order approximation has prefix mass S and numerator S(v̄ + Jᵀδ). The true mass has an extra term T = S Eₚ r(u). If U bounds δᵀCδ, then T ≤ B = S φ(b) U. In units of the maximum value norm M over the prefix and suffix, the missing vector has norm at most T. Zero values give zero error.

Let Z be S plus the exact suffix mass. Let Y be the true total numerator. The true output is Y/(Z+T). For an approximate numerator N with ‖Y−N‖ ≤ M(T+P), use N/(Z+B). The error divided by M is at most

    (B+P)/(Z+B).

To see this, split the difference using Y in both denominators. The change of denominator costs at most (B−T)/(Z+B) since ‖Y‖ ≤ M(Z+T). The remaining difference costs at most (T+P)/(Z+B). This argument allows negative linearized weights.

## Compressing the moments

Keep r leading orthonormal eigenvectors of C in a matrix V, their eigenvalues λ and the corresponding rows of VᵀJ. Let d = δ−VVᵀδ and let λ* be the largest discarded eigenvalue, or zero at full rank. Then

    U = Σⱼ λⱼ (Vᵀδ)ⱼ² + λ* ‖d‖².

There are two bounds on the lost linear response. Cauchy–Schwarz gives ‖Jᵀd‖ ≤ √λ* ‖d‖ σᵥ with σᵥ² = Eₚ ‖v−v̄‖². For the discarded response matrix F, the maximum absolute row sum of FFᵀ bounds its largest eigenvalue. Call the square root of that row sum L. The code uses P = S ‖d‖ min(√λ* σᵥ, L)/M. Nested truncations combine the squared operator bounds by addition.

[Envelope.lean](Envelope.lean) proves the positive-radius scalar bound and its weighted version. [Reuse.lean](Reuse.lean) proves the signed numerator inequality and budget test. The eigenvalue and covariance arguments above are written proofs. The implementation uses FP64 for the moments, a small variance allowance and fallback for b above 80. The proof concerns real numbers. A separate FP64 audit checks each actual head with 1e−9 slack.

## What the read count means

For g heads, width d, prefix length n, suffix length m and rank r, the summary uses O(gd(r+1)) numbers. A successful terminal query reads this summary and m pairs. The additional cost for a rejected group is n pairs. For fixed g, d, r and m the successful path has constant reads in n. The bound is independent of key order and separation. At full rank a sufficient condition is exp(b)−1−b ≤ ε/(1−ε) for each head, since the second moment is at most b². The code uses the tighter data-dependent test.

The initial cost matters. Building the moments uses every prefix row and costs O(gnd²+gd³) arithmetic with the dense eigensolver. The study stores a summary for one reference query per head, at one branch point. The summary stays valid for a frozen prefix. New rows enter the exact suffix. The per-query cost grows if that suffix grows. An unrelated query or a different position can force a full read. No assurance of a sublinear worst case follows for arbitrary Qwen inputs.

[Complete.lean](Complete.lean) combines the weighted remainder and the vector estimate under the stated moment and numerator bounds. Its uniform gate proves the sufficient scalar test at positive b. At zero drift the prefix moments give the original prefix mass and mean exactly in real arithmetic.

## Full Qwen evaluation

We ran the 4-bit [MLX checkpoint of Qwen2.5-7B-Instruct](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/tree/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed) on a local Apple M2. The architecture has 28 layers, four KV groups per layer, seven queries per group and width 128. We used Metal for the model and NumPy on the CPU for FP64 attention and summary construction. We considered Colab and kept the existing weights and activations local.

[The capture script](capture.py) prefills prefixes of the math notes in chunks of 256. The reference suffix contains a reference number of 7 and ends in `Answer:`. The edited suffix changes 7 to 8. The difficult control changes that digit and the final colon to a question mark. The token count stays at 28. All texts are fixed. We used the first probe to develop the method. These are dependent exploratory measurements.

[The decoder](decode.py) starts at the embedding of the final token. Each arm uses its branch's first 27 suffix KV rows per group. For every layer the decoder computes a fresh query, key and value, including the original RoPE rotation. It then passes its own approximate hidden state to the next layer. Dense attention on each arm's own inputs checks the error after each group decides. The final vocabulary comparison uses both native MLX logits and a separate decoder with dense FP64 attention. Neither reference enters the approximation. The local bound does not propagate automatically to the output distribution.

### Rank eight at ε = 0.1

Each row counts a single final-token decode, including all 112 groups. One FP16 KV pair costs 512 bytes. An index stores FP64 arrays plus one length and one scale per group. The rank-eight summaries for all heads occupy 15,336,832 logical bytes. The 28 suffix rows per group add 1,605,632 bytes. In every case the gate accepted all 112 groups. In 108 groups at least one actual query differed from the reference.

| Prefix tokens | Charged bytes | Dense bytes | Fraction | Max normalized head error | TV against MLX |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 16,942,464 | 60,325,888 | 28.08% | 0.002781 | 0.000149 |
| 4,096 | 16,942,464 | 236,486,656 | 7.16% | 0.001899 | 0.000141 |
| 8,192 | 16,942,464 | 471,367,680 | 3.59% | 0.006492 | 0.000350 |
| 16,384 | 16,942,464 | 941,129,728 | 1.80% | 0.008070 | 0.0000605 |

TV is half the sum of absolute differences in next-token probabilities. All four top tokens matched both references. The maximum error bound at 16,384 was 0.03884. An observed error under 0.01 in that arm does not certify 0.01.

[An isolated replay](blind.py) took only the model, saved summaries, the last token ID and the 27 rows for the edited suffix. It has no fallback reader. It completed the four rank-eight cases and the 4,096-token rank-32 case at ε = 0.01. [Readback](readback.py) checked the 112 bounds and the final TV against the audited runs in a separate process. The [receipt](isolated.json) records all five cases.

### Where the advantage disappears

At ε = 0.01 with rank 32, the gate accepted 112, 112, 107 and 105 groups across the four lengths. At 16,384 the logical payload was 12.15% of dense. The final punctuation control fell back on all 112 groups at every length. At 16,384 it cost 105.74% of dense. Large summaries can cost more than a short prefix even with no fallback. The full-rank arm at 1,024 used 348.72% of dense.

We then [reused the frozen rank-eight index](stress.py) for seven additional edits at 16,384 with ε = 0.1. These post-hoc probes changed no index parameters. All seven top tokens matched the native decoder.

| Edit | Accepted groups | Fraction of dense payload |
|---|---:|---:|
| 7 → 9 | 112 | 1.80% |
| mathematical → scientific | 72 | 37.45% |
| result → claim | 71 | 38.35% |
| one → two | 57 | 50.82% |
| why → that | 112 | 1.80% |
| Answer → Summary | 4 | 98.06% |
| mathematical result → open question | 51 | 56.17% |

**Accounting boundary.** The payload includes the summary, the exact suffix and every rejected group's complete prefix. The comparison assumes perfect sharing of one logical KV read among seven heads. It excludes model weights, working arrays, setup, the verification pass and physical cache effects. In particular, we densely processed the first 27 tokens of each new suffix. The table cannot be applied to the entire branch or a free-running generation. The field `build_only_break_even` divides one extra raw KV pass by the logical savings per terminal query, rounded up. This optimistic lower estimate excludes index writes, the anchor branch, matrix construction and suffix processing. We measured no latency improvement.

## Loyal 6GB

The [model card](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693) provides a GGUF checkpoint and a patch for llama.cpp. The [official overview](https://loyal.ai/6gb) lists a 6.16 GB download. We checked the first 8,192 bytes of that revision against a pinned digest. [The parsed fields](loyal.json) list 64 main blocks, including 16 full-attention blocks. Each full-attention block has 24 query heads, four KV heads and 256 components per key and value. The rotary dimension is 64. For a batch of one with FP16 caches, these full-attention layers alone need 65,536 bytes per token, or 16 GiB at 262,144 tokens. This calculation excludes weights, recurrent state, the extra prediction block and work buffers.

[The probe](loyal.py) checks the header and tests a synthetic group of six heads at width 256. We ran its numerical part on CPU. A Colab run would test CUDA support for those operations. Running the actual checkpoint would also require the patched runtime and access to its full-attention tensors. We did not load Loyal weights or measure its quality.

## Reproduction

Use commit `92a479b` or its merge for the unchanged math notes. The [protocol](protocol.json) gives the model revision, lengths and arms. The scripts check the weights, tokenizer, configuration and text digests. We used Python 3.14.6 with MLX 0.32.4, mlx-lm 0.32.2, NumPy 2.5.4 and tokenizers 0.23.3. Use a local checkpoint directory QWEN and create an empty scratch directory CACHE outside the repository. Run from the repository root. The scratch files include raw activations.

    export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m research.shared_prefix.capture "$QWEN" "$CACHE"
    python -m research.shared_prefix.decode "$QWEN" "$CACHE" > "$CACHE/results.jsonl"
    python -m research.shared_prefix.freeze "$CACHE" "$CACHE/isolated"
    python -m research.shared_prefix.blind "$QWEN" "$CACHE/isolated" "$CACHE/out" > "$CACHE/blind.jsonl"
    python -m research.shared_prefix.readback "$CACHE" "$CACHE/out" "$CACHE/blind.jsonl"
    python -m research.shared_prefix.stress "$QWEN" "$CACHE" > "$CACHE/stress.jsonl"

Each group entry in [results](results.jsonl) and [stress](stress.jsonl) gives the prefix pairs read, maximum bound, maximum observed error and maximum scaled query displacement. Dense fallback has bound zero relative to FP64 attention. Readback compares with the committed records. Exact numerical reproduction can depend on the backend.

The standard-library audit checks coverage, group counts, stored inequalities, isolation receipts and logical bytes. The Lean check requires Lean 4.33.1 and Mathlib at `0df444a360eaa60ab8c11dca51a86af692955474` with its dependencies on LEAN_PATH.

    set -o pipefail
    python -BS -m research.shared_prefix.verify | cmp - research/shared_prefix/summary.json
    python -m pytest tests/test_shared_prefix.py
    bash research/shared_prefix/check.sh | cmp - research/shared_prefix/axioms.txt
