# Dense and streaming evidence forward on one GPU, 2026-12-13

**Scope.** This is one session, one NVIDIA L4 GPU, one seed per length and synthetic inputs only.
It compares a dense forward with a streaming forward of the same evidence head.
It is numerical evidence about this head at the lengths below. It says nothing about the throughput of a transformer.
Data: `l4_benchmark.json`. Script: `experiments/bench_stream_cuda.py`.

## Environment choice

Colab was considered and chosen. The comparison needs NVIDIA CUDA events and `torch.cuda` memory counters,
and an Apple M2 cannot reproduce those. The JSON records the device that ran the work:
NVIDIA L4, torch 2.14.1+cu130, CUDA 13.0, FP32, TF32 off, one CPU thread, inference mode, autocast off.
The JSON does not record the driver version, the host CPU or the GPU clocks.
The whole run took 1.559 s of wall time, and the script stops itself after 160 s.

## What was compared

Both arms run one full-sequence forward per call. The streaming arm gets fresh state on every call.
The run used batch size 1, a vocabulary of 16 and orders 1 to 16, with the output matrix set to the identity.
The code came from revision `838d2e5`. The script downloads four source files and checks each against a pinned SHA-256 digest before it runs them.
Inputs at length `n` come from a generator seeded with 13131 + `n`:
random tokens, a random permutation of positions, and a mask that hides about 20% of the tokens.
The same inputs go to both arms.

## Correctness first

Before any timing at each length, the script runs both arms once and requires
`assert_close(stream, dense, atol=1e-5, rtol=1e-5)`. The dense output must also be FP32, finite and not all zero.
The check passed at all five lengths. The dense arm is itself FP32, so the difference mixes the rounding errors of both arms.

| n | largest absolute difference |
|---|---|
| 128 | 1.19e-07 |
| 512 | 4.77e-07 |
| 2048 | 1.91e-06 |
| 4096 | 2.86e-06 |
| 8192 | 5.72e-06 |

The difference grows with `n`. At 8192 it is 57% of the absolute tolerance. The data do not tell us how it behaves at longer lengths.

## Timing and memory

Each arm was timed with CUDA events around one forward call, after a synchronize.
There were 2 untimed warm-up rounds, then 10 timed pairs. The order alternates: dense first in pairs 0, 2, 4, 6 and 8, and streaming first in the others.
Peak memory is the highest `max_memory_allocated` over the 10 calls, minus the allocated bytes just before the call.
The output tensor is included.

| n | dense median (ms) | stream median (ms) | stream / dense time | dense peak (bytes) | stream peak (bytes) | dense / stream memory |
|---|---|---|---|---|---|---|
| 128 | 1.178 | 6.329 | 5.37 | 338,944 | 91,136 | 3.72 |
| 512 | 1.145 | 6.133 | 5.36 | 5,287,936 | 309,248 | 17.10 |
| 2048 | 1.244 | 6.978 | 5.61 | 84,066,304 | 1,181,696 | 71.14 |
| 4096 | 3.942 | 12.063 | 3.06 | 189,235,200 | 2,344,960 | 80.70 |
| 8192 | 13.891 | 22.368 | 1.61 | 399,572,992 | 4,671,488 | 85.53 |

Medians are over the 10 timed calls of each arm. Ratios are computed from the medians. The JSON stores only the maximum peak for each arm, so there is no memory median.

## What the data show

**Streaming was slower in every pair.** The ratio of streaming time to dense time was above 1 in all 50 timed pairs.
The pair ratios ran from 4.86 to 6.07 up to 2048, from 2.90 to 3.14 at 4096, and from 1.57 to 1.62 at 8192.
This is a loss for the streaming arm at all five lengths.

**Streaming used much less peak memory.** The dense peak was 3.7 to 85.5 times larger.
Between 2048 and 8192 both peaks roughly doubled with each doubling of length (dense 2.25 and 2.11, stream 1.98 and 1.99).
At 8192 that is about 48,800 bytes per token for the dense arm and about 570 for the streaming arm.

**The time gap narrowed with length.** The ratio fell from about 5.6 to 1.6 between 2048 and 8192.
The streaming time was nearly flat from 128 to 2048 (6.1 to 7.0 ms), and the dense time was also nearly flat (1.1 to 1.2 ms).
We did not diagnose the source of that flat part. At 8192 the dense time rose by a factor of 3.5 over 4096, and the streaming time by 1.85.
We measured no length above 8192, so these data show no crossover and do not predict one.

## Losses and limits

- Streaming was slower at every length. We make no speedup claim.
- This is one session. The min to max spread is a spread inside that session, not a confidence interval.
  We have no repeat session, no second GPU and no second seed per length.
- The inputs are random tokens with random positions. They are not language and not a trained model.
- The run measures the evidence head alone, at batch size 1, with vocabulary 16. It does not measure a full model, a larger batch or a backward pass.
- The arithmetic coefficients start at 1/16 and the output matrix is the identity. The seed controls the inputs.
- Peak memory counts allocator bytes, not the process total, and it excludes memory that was already allocated before the call.
- The dense reference is FP32, not float64, so the stated difference does not isolate the error of the streaming arm.
- No profile was taken, so we cannot say why the streaming arm is slower.
