# CUDA check of streaming evidence, 2026-12-13

**Scope.** This is one finite check on one NVIDIA L4 GPU, with torch 2.14.1+cu130. It used synthetic inputs and one seed. We make no claim about speed.

**Design.** The run loaded source files from revision 838d2e5 and checked each file against a SHA-256 digest. Histogram bins used int64. The numerical comparison used float64 with TF32 off. The logged values were transcribed from the printed output of the session.

**Comparison.** The short test uses 513 tokens with a 16-symbol input. Positions lie near 2^62 and alternate in sign, and some tokens are masked. We streamed the input in two parts and compared the result with one full pass. The tolerances were 1e-10 for the output and 1e-9 for the gradients. The largest output difference was 1.1e-14, and the gradient differences were 7.5e-15 and 3.6e-15. The saved state did not change when the stream continued.

The long exact comb test uses 131,073 tokens with a 7-symbol input and orders 1, 2, 4 and 8. For each position class modulo 8, the output equals 8 times the running vote count, with zero tolerance.

**Note.** The L4 ran the same Python logic. The local copy of the script was formatted afterwards.
