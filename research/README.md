# Exploratory research (not part of the claim ledger)

Each directory here is a dated, self-contained development study. Nothing in `research/` changes
[`docs/CLAIM_LEDGER.md`](../docs/CLAIM_LEDGER.md) by itself: a result moves into `docs/` only through a preregistered
experiment or a proof copied into [`docs/MATH.md`](../docs/MATH.md) with its label. Files are kept as delivered;
the two 2026-10-15 studies carry a `MANIFEST.sha256` that still verifies.

| Directory | What it asked | Outcome |
|---|---|---|
| [Free generation on Qwen](free_decode/) | Can summaries update as the model generates? | Rolling KV samples, block verification and a separate full-checkpoint Loyal CUDA test. |
| [Qwen branch reuse](shared_prefix/) | Can every head skip the same prefix without distance decay? | Signed Taylor bounds, compressed moments, isolated final-token decodes and fallback tests. |
| [Certified decoding on pretrained Transformers](certified_tail/) | When can an entire model skip cache rows? | A uniform window with positive distance penalties, full BLOOM decode steps and a Qwen test with shared keys. |
| [Smith profiles and attention without a prefix scan](sublinear/) | Can queries skip key summaries? | Lean proof of the local Smith formula, a rank index for low dimensions and two failed shortcuts on Qwen. |
| [Key and value omission](omission/) | Can a query skip suffixes and values before full reads? | Two-stage fetches, Lean bounds, a Qwen replay and concrete CRT proofs. |
| [Arithmetic orders and shared queries](crt_content/) | Can value variance tighten a bound for a rounded query? | Lean inequalities, a local tensor replay and finite checks of mixed-order projections. |
| [Arithmetic memory with uncertain content](grid_memory/) | How do unknown content weights affect recovery? | Sharp robust error law, optimal writes on a digit grid and integer diagonalization of prime-power towers. |
| [Full Transformer on CUDA](full_transformer/) | How do arithmetic scans affect end-to-end prefill? | Paired L4 measurements for two model sizes and five lengths, with dense and sorted controls. |
| [Integer evidence and optimal recovery](integer_evidence/) | How much arithmetic state is needed, and what can a normalized decoder recover? | Written bounds, finite certificates, selected Lean proofs and an exploratory CPU comparison. |
| [`deltanet_hilbert/2026-10-15/`](deltanet_hilbert/2026-10-15/README.md) | Can exact arithmetic features improve the addressing and evidence handling of a delta-rule memory? | Restoring the constant character turns the T3 simplex comb into orthogonal phase addresses `D_P = 1[P | n]`; an additive count memory on them gives the exact Bayes posterior. Untrained mechanisms only. |
| [`metacognition/2026-10-15/`](metacognition/2026-10-15/README.md) | Does a label-free backward pass add information that a forward evidence state lacks? | No for the uniform-target last-layer gradient (recoverable from forward tensors); counts give the exact posterior under independence and fail under copied observations. |
| [`evidence_readout/2026-10-23/`](evidence_readout/2026-10-23/PROGRAM.md) | Does the count construction of the two studies above become a trainable ArithScope component? | Theory T9 (moved into `docs/MATH.md`), an adversarial audit, development pilots, and the design of E10, which was then preregistered and run ([`docs/PREREGISTRATION.md`](../docs/PREREGISTRATION.md), Section 13). |

The 2026-10-15 studies were written by Codex during the E9 runs; the 2026-10-23 program was run by Claude Sonnet
workers under an orchestrating Claude Opus session. Their own `README.md` and `HANDOFF.md` files give replay commands.
