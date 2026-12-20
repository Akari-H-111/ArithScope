# Free generation with a rolling sample and block verification

The [previous experiment](../shared_prefix/) reused a reference query for the last token in a branch. Here the model generates its own continuation. It uses neither a nearby query nor a distance penalty. Every accepted token changes the state used by the next step.

We tested three paths with all 28 layers of the 4-bit [Qwen2.5-7B-Instruct checkpoint](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/tree/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed). We also ran a separate CUDA test of the full Loyal 6GB checkpoint. The Loyal test checks that the model can run on the assigned GPU.

## Three paths through Qwen

| Method in the logs | What the model reads | What determines the output |
|---|---|---|
| sparse | A rolling sample, a fixed front and recent rows | Greedy choices from approximate attention |
| verified | The sample for proposals and a full page scan per verification round | Greedy choices from full attention |
| lookup | A token dictionary for proposals and a full page scan per verification round | The same full verification rule |

[Rolling sample](../../experiments/online_decode.py). Declare the maximum number of positions H at initialization and put s = ⌈√H⌉. Each KV group holds the first 16 pairs, the 2s most recent pairs after that front and 4s samples of older pairs. A new pair enters a circular buffer. On its j-th displacement, keep the outgoing pair with probability min(1,4s/j). Once the sample fills, a successful insertion replaces one uniformly chosen slot. All groups share the same slot choices. A sampled pair represents max(1,j/(4s)) rows. We add the logarithm of this weight to its score. This uses original post-RoPE keys and no learned position bias.

At fixed head width the sample costs O(√H) storage and reads per generated token, with at most one replacement per update. The implementation stops at the declared horizon. We use this as an approximate decoder and separately as a source of proposals. It can miss a decisive key. [The error analysis](BOUND.md) gives a stochastic local bound under deterministic norm caps. It also explains why the bound does not certify the generated text.

[Block verification](qwen.py). For each KV group a verification round processes the current input and a proposed continuation in one causal block. It masks future positions even within the proposal. Each historical page supplies all seven heads and every block position. For each query the decoder merges a running maximum, shifted mass and shifted value sum. It checks that the reader visits the history exactly once. No later query needs a previous branch's anchor. These softmax sums apply to the current block and are rebuilt at the next round.

The verifier accepts the matching draft prefix and emits its own first correction or one bonus prediction. Only the input rows that produced those emitted tokens enter the committed cache. The last emitted token becomes the next input. On a mismatch, discarded rows never enter the sample. A stop token ends generation. The [rolling implementation](rolling.py) keeps proposed rows in a separate temporary tail until verification. [The lookup control](../../experiments/online_decode.py) uses the last occurrence of a suffix of up to eight tokens in the committed history. Its dictionary grows linearly with the history.

The verified paths still need the full cache. If a round proposes O(√H) tokens and commits Ω(√H) tokens on average, its total KV reads per committed token are O(√H). One commit per round can still cost O(H). The experiments compare observed acceptance and logical reads. They cannot establish the asymptotic acceptance condition. In real arithmetic block verification preserves greedy predictions. In finite precision, batched projections and reduction order can change a near tie.

## What we counted

Each test starts with a different length of the same tokenized math notes. We reuse only the causal prefill KV arrays from [the pinned capture](../shared_prefix/capture.py). The prompts in [qwen.py](qwen.py) ask for a repeated pattern, a copy of a supplied sentence or an explanation of the notes. The instruction adds a few positions. All paths start at the last input token. They choose each subsequent token without receiving a target continuation. The native MLX control has its own cache. We stop at a model stop token or 32 emitted tokens.

For one KV group let p be the number of cached positions before the first step. The dense reference for t emitted tokens reads tp+t(t+1)/2 pairs. On each verification round we charge the historical prefix and all proposed input rows, even when the draft fails. For a draft of d steps from a sample of size m we charge dm+d(d+1)/2 pairs. We include one read per update to the sample and one more for each displacement that enters it. Each FP16 pair contains two 128-component vectors. Multiplying by 512 bytes and 112 groups gives the model total.

These are logical KV accesses at the attention boundary. They exclude the token lookup dictionary, weights, temporary score arrays, writes, allocation and hardware cache behavior. A hot verification page may generate many internal memory reads. The ratios do not predict latency. Setup includes dense prefill and reading the initial sample. The paired test harness keeps a full history so it can run the verifier. The separate [turnover test](standalone.py) releases that history before calling its sparse generation loop. Neither setup changes the default model in ArithScope.

## Free-running results

[The lookup trace](lookup.jsonl) and [the rolling trace](rolling.jsonl) contain the generated token IDs and round counts. [The audit](verify.py) reconstructs the following fractions of dense KV reads. For each row, all methods emitted 32 tokens. The last column counts full verification rounds with the sampled draft.

| Source tokens | Request | Sparse | Verified | Lookup | Rounds |
|---:|---|---:|---:|---:|---:|
| 1,024 | Repeat | 20.64% | 30.86% | 24.99% | 4 |
| 1,024 | Copy | 20.53% | 30.76% | 21.98% | 4 |
| 1,024 | Explain | 20.31% | 67.99% | 75.19% | 10 |
| 4,096 | Repeat | 9.84% | 15.64% | 21.89% | 2 |
| 4,096 | Copy | 9.82% | 15.63% | 15.66% | 2 |
| 4,096 | Explain | 9.87% | 67.30% | 100.17% | 10 |
| 16,384 | Repeat | 4.82% | 7.88% | 18.77% | 1 |
| 16,384 | Copy | 4.82% | 7.88% | 12.51% | 1 |
| 16,384 | Explain | 4.82% | 74.77% | 100.07% | 15 |

The sparse method reproduced all 32 native tokens in the six repeat and copy cases. In the explanation cases it matched the first 2, 6 and 5 tokens respectively before diverging. Both verification methods reproduced all native tokens in all nine cases. The longer source lets the verifier try a larger block. It also changes the source content, so this experiment does not isolate length as a cause of better acceptance.

At the longest length the sample has 790 pairs per group, or 45,301,760 bytes across 112 groups. In the explanation case the rolling verifier tried 15 rounds. It needed many more projections than native decoding. A lower logical payload can cost more compute and time. Lookup was cheaper on the two short, predictable tasks. Neither the sparse text nor its quality was scored by a language benchmark.

### Beyond the recent ring

The [post-hoc trace](turnover.jsonl) uses a 1,024-token source, a 128-token output limit and a 70-row ring. We initialized the sample by pushing one position at a time and released the complete history before greedy decoding. We ran the native control separately. Changing the horizon changes the sample size, even for the same seed.

| Prompt | Seed | Emitted | Common initial tokens with native | Generated rows displaced | Inserted into the sample |
|---|---:|---:|---:|---:|---:|
| Repeat | 1051 | 61 | 60 | 0 | 0 |
| Repeat | 1052 | 128 | 114 | 57 | 5 |
| Repeat | 1053 | 91 | 90 | 20 | 0 |
| Explain | 1051 | 128 | 10 | 57 | 5 |
| Explain | 1052 | 128 | 9 | 57 | 7 |
| Explain | 1053 | 128 | 2 | 57 | 4 |

All six sparse continuations differed from native. Native generation emitted 115 tokens on the repeat task and reached the limit on the explanation. The first input to each generation loop is the final prompt token. It does not count as a displaced generated token. The turnover ratios in [the summary](summary.json) compare each sparse path with the dense reads for its own emitted length.

## Reproduction

We used an Apple M2 with MLX on Metal and NumPy on CPU. The [separate Loyal run](LOYAL.md) used Colab CUDA. Use Python 3.14.6, NumPy 2.5.4, MLX 0.32.4, mlx-lm 0.32.2 and tokenizers 0.23.3 for local model replay. Run from the repository root. Set QWEN to the directory of the model revision in [the protocol](protocol.json). Set CACHE to a local scratch directory. Use the [earlier capture command](../shared_prefix/README.md) if you need to create keys.npy and values.npy. The protocol includes their local digests. The generation code does not load the old queries, suffixes or logits.

    export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m research.free_decode.qwen "$QWEN" "$CACHE" > "$CACHE/lookup.jsonl"
    python -m research.free_decode.rolling "$QWEN" "$CACHE" > "$CACHE/rolling.jsonl"
    python -m research.free_decode.standalone "$QWEN" "$CACHE" > "$CACHE/turnover.jsonl"

Each lookup round stores the history length, number of verification inputs and number of commits. Each rolling verification round also records the sample size and draft steps before the last two fields. The recorded seed controls only the reservoir. Reproducing every token may depend on numerical details of the backend.

[The finite check](finite.py) enumerates 2,520 paths of a predictable scalar example. It checks all 436 conditional transitions with rational arithmetic. [The Lean log](axioms.txt) covers the named statements from the four modules in this directory. Use Lean 4.33.1 and Mathlib at `0df444a360eaa60ab8c11dca51a86af692955474` with compiled dependencies on LEAN_PATH.

    set -o pipefail
    bash research/free_decode/check.sh | cmp - research/free_decode/axioms.txt
    python -BS -m research.free_decode.verify | cmp - research/free_decode/summary.json
    python -BS -m research.free_decode.finite | cmp - research/free_decode/finite.json
    python -BS -m research.free_decode.audit_loyal | cmp - research/free_decode/loyal_summary.json
    python -m pytest tests/test_online_decode.py
