# Sharp recovery of normalized attention from arithmetic moments

[Research draft (PDF)](arithmetic-memory.pdf) · [LaTeX source](arithmetic-memory.tex) · [Exploratory protocol](protocol.json)

For a fixed positive positional kernel, store the mass and the weighted value in each residue class. The best worst-case decoder scales a ratio of linear readouts. The scale is one minus the square of the best relative approximation error. [The general proof](SOFTMAX.md) covers vector values in any finite-dimensional norm. [The ten-key construction](COLLISION.md) gives the matching lower bound for orders 1 through 16, uniform coefficients and gain one.

## Evidence and replay

Use Python 3.10 or later at the repository root. The first two commands use only the standard library. They recompute the certificates, check the recorded medians and test deliberately altered inputs.

```sh
python -BS -m research.integer_evidence.verify
python -BS -m unittest research.integer_evidence.test_minimax
make oracle
make test
make lint
```

| Question | Evidence |
|---|---|
| How well can any decoder recover the normalized target? | [Exact interval certificate](minimax.json). The optimal error lies between 0.062747602425154577 and 0.062747602425154578. The stored rational decoder has upper bound 0.062747602425155195. |
| Which windows first attain this error? | [Symmetric offsets](short.json) reach the bound at radius 1,698. [Nonnegative lags](causal.json) reach it at maximum lag 2,644, including zero. Each verifier checks a strict improvement on the previous window using a difference of residue readouts. The two windows allow arbitrary nonnegative masses with positive total. |
| How small can the state be? | [Width and writes](PAPER.md) for unnormalized sums. The mixed basis is optimal for mean writes among fixed additive encoders of minimum width with linear readout and uniform positions modulo the joint period. [Modular answers](SMITH.md) have a different cost model. |
| What happens with two kinds of error? | Section 6 of the draft derives a rank bound for the stacked matrices with every shift repeated to the full period. [Rank computations](rank.json) use rational bounds. For mod 2 the minimum rank is 49. At mod 32 it is 80. |
| Which parts have formal proofs? | [Factor](Factor.lean) covers digit products and causal summation. [Minimax](Minimax.lean) checks the scalar upper bound and an abstract two-point example. [Collision](Collision.lean) verifies both explicit histogram equalities and an abstract fixed-target lower bound. [Axiom output](axioms.txt) lists the checks. The [sharp recovery theorem](SharpRecovery.lean) now includes minimax optimality. The [fixed-bank Lean proof](FIXED.md) checks the numeric enclosure for all residue observations. The Smith formula and minimum-write theorem have written proofs. |

The rank argument adapts the minor comparison in [Arithmetic tensor geometry, Section 2](https://github.com/openai/math/blob/0a7d702ba75db81ba09de7600adeefcd637588c1/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). It uses the singular values of the stacked convolutions and their Smith invariants. The [formalization scope of family 382](https://github.com/openai/math/blob/0a7d702ba75db81ba09de7600adeefcd637588c1/lean/docs/382.md) separates the Comparator statements from the general tensor bounds. This derivation needs no transcendence assumption.

To rebuild the two LP witnesses, install SciPy and run the following commands. Different optimizer versions can find different witnesses. The saved ones verify independently of the optimizer.

```sh
python -m research.integer_evidence.minimax solve
python -m research.integer_evidence.causal solve
```

## Lean proof of Theorem 1

[Duality](Duality.lean) constructs a best relative approximation and obtains an annihilating functional on the quotient by the scaled row space. [Recovery](Recovery.lean) proves the lower bound for arbitrary decoders of the two observed moments. It also proves the upper bound by applying a norming functional to the vector error. [SharpRecovery](SharpRecovery.lean) combines the results without assuming an optimal approximation or a dual witness.

The sites are finite and nonempty. The real matrix has finitely many rows and their span contains the constant one. Target weights are positive. The values may lie in any nontrivial real normed space. The statement gives a common minimum of achievable uniform errors and relative approximation bounds, and a matching maximum over normalized dual vectors with zero adjoined. This includes the exact recovery case.

Use Lean and Mathlib v4.33.1 with the Mathlib build on LEAN_PATH. From the repository root run the following checks. The script builds dependencies in a fresh temporary directory and prints the [axiom report](recovery_axioms.txt).

    bash research/integer_evidence/check_recovery.sh
    for file in Factor Collision; do
        lean +leanprover/lean4:v4.33.1 -DwarningAsError=true research/integer_evidence/$file.lean || exit 1
    done

## Default bank

[Histogram.lean](Histogram.lean) proves the 18-decimal enclosure for the full residue state. Run `bash research/integer_evidence/check_fixed.sh` with the same Mathlib environment. The [derivation](FIXED.md) distinguishes this certificate from the earlier GPU coefficients.

## Using the CPU implementation

The new paths live under `experiments/`. They leave the model default and the earlier GPU benchmark unchanged. The example needs PyTorch and a C11 compiler called `cc`. The first wrapper compiles a shared library in a temporary directory.

```python
import torch
from arithscope.evidence import EvidenceConfig, EvidenceHead
from experiments.integer_stream import IntegerEvidence

head = EvidenceHead(EvidenceConfig(), 16, 16)
scan = IntegerEvidence(head)
with torch.inference_mode():
    prefix, state = scan.counts(torch.tensor([[4, 1, 4]]), torch.tensor([7, -2, 7]))
    last, state = scan.counts(torch.tensor([[3]]), torch.tensor([2]), state=state)
```

For a divisor-closed bank, the default scan expands the incoming compact state to all divisor histograms once per call and selects the compact bins again at the end. A fresh call starts with zero working bins. The matrix for expansion has D times the total number of divisor bins in int64 entries and is shared across sequences. The native loop takes one pass in token order. Each token updates one bin per divisor and reads a vocabulary vector from each. The projection is separate. The direct mixed mode avoids expansion but can combine many bins per read. Other banks default to signed path coordinates. Autograd saves a channel tensor with shape batch by length by number of terms by vocabulary. Integer counters must fit int64. Conversion to FP64 can round integers above the exact range.

[MomentAttention](../../experiments/moment_attention.py) is a separate rational reference for scalar values. Give it a positive positional mixture and a certified relative bound for the intended target. It can reweight fixed classes on each query. A general Transformer can change every key's score, which may require rebuilding these moments.

## Measurements

```sh
python -m research.integer_evidence.replay
python -m research.integer_evidence.replay --checkpoints
```

The first command produces fresh timings. [Final run](bench.json) and [pilot](bench_pilot.json) record both sessions. The pilot preceded the final device checks and restoration of the hash-pinned baseline. Both used the same design. The second command requires the original local E10 checkpoints. [Readout replay](checkpoints.json) records their hashes and the input digests. These checks cover 32 trained heads on 16 distinct synthetic inputs. They measure numerical agreement of the readout, without scoring a new task.

Both runs used a single Apple M2 CPU thread. The dense and sorted baselines use PyTorch. A native full-state control isolates the benefit of avoiding sorting from the benefit of storing fewer counters. Compilation, setup and repeated timings appear separately. The machine was shared and timing is exploratory. The experiment measures no GPU latency or peak process memory.
