# How much of the cache must a decoder read?

We tested whether a decoder can decide what to read before scanning the key summaries. We used two different sources of information. BLOOM has a distance penalty in its attention scores. For Qwen we used one earlier query and a schedule of future positions.

[The decoder](../../experiments/certified_tail.py) runs inside all 24 blocks of a pretrained [BLOOM-560m](https://huggingface.co/bigscience/bloom-560m/tree/ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971) model. The [Qwen experiment](qwen.py) replays saved heads from [the earlier capture](../crt_content/). We left the default ArithScope model and all confirmatory runs unchanged.

## When the model already has a distance penalty

[ALiBi](https://arxiv.org/abs/2108.12409) subtracts a positive slope s times the age of a key from its score. BLOOM adds s times its position, which differs by a common shift in exact arithmetic. We use the model's slopes, contiguous token indices and no padding. Our query q includes the usual scale factor. Every error below is a vector norm divided by the largest visible value norm in that head. An all-zero value table gives zero error.

### Index and reads

1. Store a fixed center c and a running maximum R of ‖k−c‖ after the first 16 keys. The initial build chooses the mean of keys 17 through 48 when available. Shorter builds use zero. Appending a row costs one norm and a maximum. Earlier rows need no recoding.
2. Read the first 16 and last 32 rows, without overlap. Let H be the largest centered score seen so far. Center every key, including the first 16. The common offset cancels in softmax.
3. Compute a suffix length w at least 32 when the history allows. Read any additional rows needed to complete the suffix. The intervening rows remain untouched. If the two regions meet, the head reads its full cache.

Each head has a 64-component FP64 center and two 8-byte fields. The extra logical state is 528 bytes per head, or 202,752 bytes across the model. The original K and V arrays remain in memory. The build reads the prefix once. During decode the index and the latest row can stay local through the update. We charge each selected pair of FP32 vectors 512 bytes, including the latest pair, plus one complete index per head. We exclude model weights, working arrays, runtime object overhead, writes and the separate dense verification pass. These are logical payloads. Timing and hardware memory transactions require a different experiment.

### Bound and cost

For each omitted age w+i, the weight relative to the witness is at most exp(A−s(w+i)), where A = ‖q‖R − H in age coordinates. The sum of all omitted weights T satisfies

    T ≤ exp(A−s w) / (1−exp(−s)).

Thus it suffices to choose w at least (A + log(1/ε) − log(1−exp(−s))) / s. The newest key gives H ≥ −‖q‖R, so A ≤ 2‖q‖R. At fixed positive slope, error budget and bounded query and centered key norms, a single window works for every history length. Query reads and index storage are then O(1) in length. The constants can be large for small slopes. At slope zero the finite count remains available and the uniform conclusion no longer follows.

The implementation rounds the geometric factor up using 1/(1−exp(−s)) ≤ 1 + 1/s and the finite count n. It rounds to powers of two using log(2) < 0.694. It allows for the FP32 position product, pads the score comparison and checks the chosen window again. When the maximum increases after the fetch, the previous relative mass ceiling still works. With retained numerator N, mass Z and omitted numerator O, return N/(Z+B) for the resulting ceiling B ≥ T. In units of the maximum value norm the error satisfies

    ‖(N+O)/(Z+T) − N/(Z+B)‖ ≤ B/(Z+B) ≤ ε.

The bound follows from ‖N‖ ≤ Z and ‖O‖ ≤ T. The estimate can shrink the output even when the true tail is negligible. The guarantee concerns attention on that query and its actual cache. The model can amplify or attenuate these changes in later layers.

[Score.lean](Score.lean) proves the exponential mass bound and the geometric factor inequality. [TailBudget.lean](TailBudget.lean) proves the vector estimate. [Uniform.lean](Uniform.lean) gives the length-independent window under the exponential envelope. These theorems use real arithmetic. We checked the numerical implementation against a separate FP64 softmax, including the omitted mass in log space. Neither floating-point rounding nor the final token distribution is covered by the Lean proof.

## Full Transformer experiment

[The replay](bloom.py) prefills the model in chunks of 256. At each probe we freeze the history before the current token. We run the complete decode step twice with different error budgets. Each arm computes its own queries, new keys and values, hidden states and final vocabulary logits. The only cache access during the indexed attention calculation goes through a range reader. A separate audit then compares each head with dense attention on the same inputs. We also compare the final logits with the unmodified Transformers model.

The two texts are this repository's main README and math notes at commit `9472b3b`. [The protocol](protocol.json) pins the files and model. The longer probes test cache access beyond the shorter contexts. The texts overlap in subject and the prefixes overlap in tokens.

[Measurements](bloom.json) pool both texts at each length. The payload includes index reads. The last two columns report the larger error across the texts at ε = 0.01. TV is half the sum of absolute probability differences over the final vocabulary.

| Tokens | Payload at 0.1 | Payload at 0.01 | Full reads at 0.01 out of 768 | Largest head error | Largest TV |
|---:|---:|---:|---:|---:|---:|
| 512 | 68.20% | 69.56% | 396 | 0.005710 | 0.000500 |
| 1,024 | 58.35% | 59.39% | 345 | 0.007023 | 0.000737 |
| 2,048 | 51.88% | 52.63% | 316 | 0.007243 | 0.000803 |
| 4,096 | 46.74% | 47.36% | 279 | 0.006225 | 0.001298 |
| 8,192 | 34.56% | 35.39% | 112 | 0.006024 | 0.000679 |

All 20 comparisons gave the same top token as the library. The decreasing fractions are finite observations. The window theorem supplies the asymptotic argument under its stated hypotheses. Building an index from scratch for one isolated query would still require a linear pass.

### Does the cache drift?

In a [separate experiment](stream.py), we prefilled the first 4,096 tokens of the math notes. Then we supplied the next eight tokens in sequence to each decoder. Each decoder wrote its own new keys and values to its own cache. We used ε = 0.01. The indexed path wrote one pair per head at each step and updated the radius from the new key. Initial allocation and copying into the preallocated buffer are setup costs.

[Across those steps](stream.json), the indexed path read 47.90% of the dense payload. The largest head error was 0.006774. The maximum final TV was 0.0009924 and all eight top tokens agreed. Teacher forcing keeps the inputs fixed. Free generation and accuracy on downstream tasks remain open.

## The original 128-dimensional Qwen heads

The previous [query projection](../sublinear/) failed the residual check on every original query. Here we use a previous direction to order candidates and keep the full new query in the output calculation.

[Schedule](../../experiments/phase_candidates.py) takes the first 1,024 keys, their mean c and the query at the end of that prefix. We rotate this scaled query through the expected change in position for each of 15 preselected future positions. The unrotated control has the same budget. Neither index sees the future query. A poor prediction can force fallback.

For x = k−c, keep the 512 largest scores ⟨a,x⟩ + τ‖x‖ per direction a, with τ = 2. Save an upper bound L on all rejected scores and a radius R for all centered keys. New keys update each pending list. At query time choose t ≥ 0 by projecting q onto a. [The cone inequality](Score.lean) gives every unlisted key the upper score

    t L + max(0, ‖q−ta‖ − t τ) R.

Read the list, the first 16 and the latest 32, counting overlaps once. Multiply the exponential upper bound by the remaining count. If the resulting mass ceiling is too large, fetch the complement once. Otherwise use the same denominator correction as before. The triangle inequality holds for arbitrary directions. The rotations affect acceptance, so a phase prediction error need not enter the returned scores.

### Cost and results

For H scheduled positions, g heads, width d and list size m, the persistent index costs O(Hg(d+m)) words per group. A successful query reads at most m+48 pairs per head. Fixed m gives a conditional constant bound. If m grows as the square root of the horizon, successful reads grow at most at that rate near the horizon. Failed queries still cost a full read. Each incoming key requires a dot product for each pending direction. The implementation merges each chunk of b keys by partitioning m+b scores per pending list. It uses temporary storage proportional to the chunk and lists. Scheduling every token would increase the update cost substantially.

The [Qwen replay](qwen.py) uses one private Qwen2.5-7B capture. We screened the final layer before fixing the candidate rule, so these are post-hoc results. We used every probe after the first at 1,024-token intervals through 16,384. Each setting covered 5 layers × 28 heads × 15 probes. The two budgets accepted the same cases.

| Setting | Short reads out of 2,100 | Groups saving rows out of 300 |
|---|---:|---:|
| Unrotated, either budget | 0 | 0 |
| Rotated, either budget | 20 | 0 |

All 20 successes occurred at layer 27, heads 10 and 13, using zero-based indices. At 16,384 tokens, head 13 read 541 pairs. Every shared group still needed the full union. In fact, the prototype issues separate per-head gathers. The union gives the best possible row count with perfect sharing.

One group used 754,672 logical bytes of index storage and 22,640 bytes of metadata per scheduled query. Building and updating the 15 lists took 967,680 key-direction products per group. The main remaining problem is to make all seven heads in a group agree on enough rows to omit. The successful BLOOM argument uses a positive distance penalty that these Qwen scores lack.

## Reproduction

We ran on an Apple M2 CPU. The Colab alternative would require a separate implementation for hardware timing. Local execution kept the private tensors offline. No checkpoint, prompt capture or private tensor is in this directory.

Use the repository root and enable pipefail. [The public audit](verify.py) checks the coverage, stored inequalities and accounting. Full numerical reproduction requires the model or capture.

    python -BS -m research.certified_tail.verify | cmp - research/certified_tail/summary.json
    python -m pytest tests/test_certified_tail.py
    bash research/certified_tail/check.sh | cmp - research/certified_tail/axioms.txt

The Lean check needs Lean 4.33.1 and Mathlib at `0df444a360eaa60ab8c11dca51a86af692955474`, with built dependencies on LEAN_PATH. For BLOOM we used Python 3.9, PyTorch 2.8.0, Transformers 4.57.6, tokenizers 0.22.2, safetensors 0.7.0 and NumPy 2.0.2. Put the three files in the protocol in one local directory and set BLOOM to its path. For Qwen we used Python 3.13 and NumPy 2.5.4 with the [pinned capture](../crt_content/replay.py).

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
    python -m research.certified_tail.bloom "$BLOOM" > bloom-replay.json
    python -m research.certified_tail.stream "$BLOOM" > stream-replay.json
    python -W error -m research.certified_tail.qwen "$CAPTURE" > qwen-replay.json

Each head entry records fetched pairs, error bound and observed normalized error in that order. For BLOOM the order is layer first and then head. The rows in [the summary](summary.json) come from the stored results. Exact byte comparisons depend on the backend.
