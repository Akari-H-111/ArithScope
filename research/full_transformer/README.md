# Full decoder inference on an NVIDIA L4

The [protocol](protocol.json) compares complete forward passes from token IDs to logits. One Colab allocation requested a G4 and received an NVIDIA L4. The run used PyTorch 2.14.1+cu130, CUDA 13.0, batch one, a vocabulary of 16 and consecutive positions. The [raw report](l4.json) contains 980 timed calls. [Summary](summary.json) gives CUDA event and synchronized wall times, memory and paired comparisons.

## Paired measurements

Each cell below is the median GPU time in milliseconds across two seeds and seven rotations of the call order. The 2-layer model has width 64 and 4 heads. The 6-layer model has width 256 and 8 heads. Both use causal SDPA and RoPE. Each model received 32 AdamW updates with the dense evidence head on synthetic period-13 data. The comparison reuses the same weights and input for all arms in a row. Training and setup were outside the timers. We measured full-sequence prefill. Single-token generation remains unmeasured.

| Layers | Tokens | Backbone | Dense evidence | Sorted evidence | Regular scan | Dense target | Dense surrogate | Minimax scan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 128 | 1.798 | 2.668 | 8.080 | 3.926 | 2.641 | 2.629 | 3.756 |
| 2 | 512 | 1.794 | 2.661 | 7.895 | 3.943 | 2.645 | 2.627 | 3.739 |
| 2 | 2048 | 1.801 | 2.778 | 8.562 | 3.956 | 3.355 | 3.356 | 3.792 |
| 2 | 4096 | 2.883 | 6.433 | 14.673 | 5.709 | 8.023 | 8.035 | 5.981 |
| 2 | 8192 | 7.629 | 20.924 | 30.502 | 12.719 | 27.400 | 27.306 | 12.739 |
| 6 | 128 | 4.941 | 5.821 | 11.284 | 7.129 | 5.896 | 5.784 | 6.881 |
| 6 | 512 | 4.801 | 5.741 | 10.920 | 6.943 | 5.649 | 5.659 | 6.758 |
| 6 | 2048 | 6.536 | 7.509 | 14.641 | 8.991 | 9.559 | 9.471 | 8.636 |
| 6 | 4096 | 17.730 | 21.766 | 33.356 | 20.957 | 24.991 | 24.938 | 21.145 |
| 6 | 8192 | 58.974 | 75.116 | 89.169 | 61.198 | 86.916 | 82.556 | 62.487 |

**Evidence comparison.** The three evidence arms keep the entire standard attention stack. The regular scan reshapes the input into rows of length d for each divisor d. Each column contains successive visits to one residue, so a prefix sum preserves token order. The scan keeps 80 counters per symbol at a chunk boundary and restores the divisor counts on resumption. It requires consecutive, unit-stride positions. The sorted baseline also handles irregular layouts. Counts use int64 and the scan weights use FP64, with FP32 output.

Both models favored dense evidence at 128, 512 and 2,048 tokens. The regular scan won all 14 paired calls against dense evidence for each model at 8,192 tokens. Maximum absolute logit deviation from the FP32 dense path was 0.00001145 or less. The 6-layer incremental peak at 8,192 dropped from 389.55 to 88.06 MiB. This measures live PyTorch allocation above the starting level for each forward pass. Persistent model storage, cached tables and allocator reserves are outside this peak.

**Structured attention comparison.** These three arms omit the evidence readout. Only the last head of the final block changes. Its mass is the exponential of the first rotated key coordinate clipped to [-8, 8]. Each value is divided by the larger of one and its Euclidean norm. The dense target uses the exponential of the mean of the first 16 Ramanujan kernels, shifted by minus one. The dense surrogate uses the rational approximation from the [certificate](../integer_evidence/minimax.json) converted to FP64. The minimax scan computes that surrogate from strided sums of mass and weighted value. Both surrogate arms scale the ratio by one minus the squared error bound. The two dense arms cache the offset row and materialize up to 1,024 queries at a time. Both dense and scanned structured heads run their moment calculations in FP64.

The two surrogate implementations gave identical final logits on these inputs. Against the target, the largest per-head vector error was 0.023901 or less and the maximum absolute logit change was below 0.001373. The largest-logit token stayed the same at all 59,904 positions. The [mathematical guarantee](../integer_evidence/SharpRecovery.lean) concerns the normalized vector before later network operations in exact arithmetic. The logit and token comparisons are empirical.

The unmodified backbone without evidence was faster than either new path at every measured length. Replacing an unrestricted attention head changes its function. These results compare costs within each family and give no estimate of language quality, training speed, large-model throughput or arbitrary content attention. The measurements come from one GPU session with two short synthetic training runs per shape.

## Reproduce

From the root, run the following checks with Python 3.10 or later.

    python -BS -m research.full_transformer.verify
    python -m pytest tests/test_regular_scan.py
    python -m research.full_transformer.bundle /tmp/full-transformer.py

The verifier checks the output hash, source bundle, full input grid, rotations, recorded tolerances and timing summaries. The bundle contains the measured source and certificate and requires a fresh Colab GPU with PyTorch. The original notebook ran an independent GPU probe before the job. Use the exported JSON from a fresh run for new timing studies. The raw revision field identifies the base model commit. The source bundle digest also covers the new scan and benchmark.
