# Evidence readout: the copy counter (2026-12-12)

Development note on `CopyCounter` in `experiments/e10_copy_counter.py`, with tests in `tests/test_e10_copy_counter.py`. It computes the exact Bayes posterior under a copy law. It makes no claim about trained models or learned performance, and it changes nothing in `docs/CLAIM_LEDGER.md`.

## The law

Symbols: period P, copies k, vocabulary V, noise ε, origin s in {0, …, k−1}.

1. Each residue r has a motif symbol m_r, drawn uniformly from V symbols.
2. Visit v of residue r is position t = vP + r. Visits are cut into blocks of k starting at s, so visit v is in block ⌊(v − s)/k⌋. Visits 0 to s−1 form a short first block.
3. Each block has one leader draw y, with P(y | m_r) = (1 − ε)·1[y = m_r] + ε/V. Every visit in the block shows y.

Two experimental laws use this rule. In the **known-alignment** law the origin is fixed (`origin=s`; s = 0 is `CopiedPeriodicDenoising`). In the **random-origin** law s is drawn uniformly and the counter must infer it. They are different laws, not two estimates of one quantity.

## Equations

For 0 < ε, let ρ = (1 − ε + ε/V)/(ε/V). The votes c_a for residue r and origin s count blocks whose first observed token is a. That token counts whether or not it is the leader's own visit. Later observed tokens in the block must equal it, or origin s is impossible.

$$
\pi_{s,r}(a) \propto \rho^{c_a}, \qquad P(y \mid \text{votes}) = \frac{\varepsilon}{V} + (1-\varepsilon)\,\pi(y)
$$

The origin weight w_s is multiplied by this factor at each first observed token of a block. `update(token)` returns

$$
q_t(a) = \sum_s w_s(t)\,\pi_{s,\,t \bmod P}(a) = P(m_{t \bmod P} = a \mid \text{prefix through } t),
$$

a posterior over the motif symbol, not a prediction of the next token. `update(None)` hides a token and advances time.

ε = 0 is handled separately, because ρ is infinite. The first observed token of any block fixes m_r, and a later block that disagrees makes the origin impossible. With ε = 1, ρ = 1 and P(y | m_r) = 1/V for every y, so tokens carry no information about the motif. They can still identify the origin. Every visit in a block shows the same token, so a disagreement between two visits of one residue still marks a block boundary (next section).

## Identifying the origin

Two equal tokens at one residue do not show a new block. When two consecutive visits of one residue disagree, with no hidden visit between them, a block boundary must lie between them. That leaves exactly one origin, which all residues share. If a hidden visit lies between the two tokens, the boundary position is not fixed, and several origins can remain.

## Exact enumeration

`finite.json` stores measured enumeration with ε = 1/2. For (P, k, V) = (2, 2, 2), (2, 3, 2), (1, 2, 3) and (2, 1, 2), it lists the count of possible and impossible prefixes at each length, with hidden tokens allowed. The tests require that the counter matches this enumeration to 12 decimal places in `log_evidence`, the origin posterior and the motif posterior.

The joint law over (prefix, s, a) is enumerated with exact rationals. It is the random-origin law, so s is drawn uniformly. All four predictors are scored on this same joint distribution. The known predictor is given the true s, and the other three do not see s. The expected NLL of the final motif symbol, for P = 2, k = 3, V = 2, ε = 1/2 and six visible tokens, is then summed from floating-point logarithms:

| predictor | definition | NLL (nats) |
|---|---|---|
| known | `CopyCounter(P, k, V, origin=s)`, true s given | 0.496183 |
| unknown | `CopyCounter(P, k, V)`, uniform prior over s | 0.507726 |
| divided | k = 1 log-probabilities divided by k, renormalized | 0.530542 |
| raw | `CopyCounter(P, 1, V)`, every token independent | 0.648502 |

The four numbers hold for this one setting. The E10 training law fixes the origin. It is a separate law, and this table does not score it.

## How to reproduce

Run from the repository root.

```bash
python -m unittest tests.test_e10_copy_counter -v    # 10 tests, all pass; the torch test is skipped without torch
python -c "from tests.test_e10_copy_counter import _finite_risks; print(_finite_risks())"
python -IS research/evidence_readout/2026-12-12/enumerate_prefixes.py
```

The last command prints the contents of `finite.json` to standard output.

`test_aligned_and_iid_match_existing_bayes_nll` (needs torch) matches `periodic_bayes_nll` to 12 places for P = 12 and 13, V = 16, ε = 1/2, 117 tokens and one seed.

## Limits

- Exact copies only, one period per stream, and P, k, V and ε known to the counter.
- Synthetic law, so no statement about natural data follows.
- Cost per token is O(k·V) in pure Python.
- Tokens must be Python `int` or `None`.
