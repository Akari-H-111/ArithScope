# An exact minimax error for weighted averages read from residue histograms

Written proof with exact arithmetic certificates. See [the general recovery theorem](SOFTMAX.md).

## 1. Setting

Fix the bank of orders `M = {1, ..., 16}` and the period `L = lcm(M) = 720720 = 2^4 * 3^2 * 5 * 7 * 11 * 13`.
For an order `m` and an integer `t`, let `c_m(t)` be the Ramanujan sum and `K_m(t) = c_m(t) / phi(m)`.
Then `|K_m| <= 1`, `K_m(0) = 1`, and `K_m(t)` depends only on `gcd(t, m)`. The target weight is

    F(t) = exp( (1/16) * sum_{m in M} K_m(t) - 1 ) > 0.

`F(t)` depends only on the class `gcd(t, L)`. There are 240 such classes, one for each divisor of `L`.

A *history* is a finite list of keys `(t_i, w_i, v_i)`. Here `t_i` is the position of the key relative to the query
at 0, `w_i >= 0` is its mass, and `v_i` is its scalar value with `|v_i| <= 1`. At least one mass is positive.
The *true answer* is

    y = sum_i w_i F(t_i) v_i / sum_i w_i F(t_i).

The *state* of a history is the pair of residue histograms at every order:

    W_m(r) = sum_{i : t_i = r mod m} w_i,      S_m(r) = sum_{i : t_i = r mod m} w_i v_i,

for every `m` in `M` and every residue `r mod m`. This is 136 bins per channel. Any invertible linear recoding of
these bins carries the same information, so the theorem holds for it too. One example is the set of Fourier
coefficients at the 80 reduced fractions `a/m`. The checker reports a width of 80 counters per channel
(`collision.json`, `equal_mixed_counters_per_channel`).

A *decoder* is any function `D` of the state. It may be nonlinear. Its error is
`sup |D(state) - y|` over all histories.

Let `V` be the span of `K_1, ..., K_16`. Let `e` be the best uniform relative error of `V` against `F`:

    e = min_{G in V} max_t |G(t)/F(t) - 1|.

The receipt `minimax.json` encloses `e` in `[0.062747602425154577, 0.062747602425154578]`.

**Theorem.** The minimax error over all decoders equals `e` exactly. The decoder `D* = (1 - e^2) x`, defined in
Section 2, attains it. No decoder has a smaller error.

## 2. Upper bound: the shrunk ratio

Let `G` be in `V` with `|G/F - 1| <= e` everywhere (Section 4 shows that such a `G` exists). Since `e < 1`, `G > 0`.
For each order `m`, `K_m(t)` is a function of `t mod m`. So the sums `sum_i w_i G(t_i)` and `sum_i w_i v_i G(t_i)` are
linear functions of the state. The decoder can therefore compute

    x = sum_i w_i G(t_i) v_i / sum_i w_i G(t_i).

**Lemma 1.** `(x - e)/(1 - e x) <= y <= (x + e)/(1 + e x)`.

*Proof.* Split each key into two keys at the same position. One key has mass `a_i = w_i (1 + v_i)/2` and value `+1`.
The other has mass `b_i = w_i (1 - v_i)/2` and value `-1`. Both masses are nonnegative. This split changes neither
`x` nor `y`. Write `P_F = sum a_i F(t_i)` and `N_F = sum b_i F(t_i)`, and define `P_G` and `N_G` in the same way. If
`N_F = 0`, then `N_G = 0`, so `x = y = 1`. The case `P_F = 0` is symmetric. Otherwise,

    y = tanh( (1/2) log(P_F / N_F) ),      x = tanh( (1/2) log(P_G / N_G) ).

`P_G / P_F` is a weighted mean of `G/F`, so it lies in `[1 - e, 1 + e]`. The same holds for `N_G / N_F`. So the two
arguments of `tanh` differ by at most `(1/2) log((1 + e)/(1 - e)) = artanh(e)`. The addition formula for `tanh`
gives the two bounds. QED.

**Lemma 2.** `|y - (1 - e^2) x| <= e`. If `x != 0`, the inequality is strict.

*Proof.* Let `h_+(x) = (x + e)/(1 + e x)`. Its second derivative is `-2e(1 - e^2)/(1 + e x)^3 < 0` on `[-1, 1]`, so
`h_+` is strictly concave. Its tangent at 0 is `e + (1 - e^2) x`. So `h_+(x) <= e + (1 - e^2) x`, with equality only
at `x = 0`. In the same way, `h_-(x) = (x - e)/(1 - e x)` is strictly convex, and its tangent at 0 is
`-e + (1 - e^2) x`. Lemma 1 finishes the proof. QED.

So `D* = (1 - e^2) x` has error at most `e`. Ordinary normalization has a larger worst-case error. Without it, the error bound from Lemma 1 is
`e (1 - x^2)/(1 - e|x|)`. Its maximum over `x` is `2e / (1 + sqrt(1 - e^2))`, which is about `0.0628094877`. This is
the `normalized_optimum` that `minimax.py` reports through `normalized_interval`. That value is larger than `e`.

## 3. Lower bound: a collision with ten unit keys

Let `lambda` be the integer dual vector in `minimax.json`. It is indexed by gcd classes:

| class `g` | 4 | 6 | 60 | 396 | 1170 | 1232 | 1456 | 720720 |
|---|---|---|---|---|---|---|---|---|
| `lambda_g` | 2 | 1 | -1 | -1 | -1 | -1 | -1 | 2 |

The checker in `minimax.py` proves the following in exact rational arithmetic:

- `sum_g lambda_g K_m(g) = 0` for every `m` in `M`. Call this `K^T lambda = 0`.
- The value `e_lambda = lambda.F / |lambda|.F` lies in the enclosure given above, so it is positive.

Section 4 proves that `e_lambda = e` exactly.

**Lemma 3 (span).** The span `V` equals the span of the indicators `1[d | t]` for `d` in `M`.

*Proof.* Two classical identities hold: `c_q(t) = sum_{d | gcd(q, t)} mu(q/d) d`, and
`sum_{q | m} c_q(t) = m * 1[m | t]`. The first identity writes each `K_q` through indicators `1[d | t]` with `d | q`.
The second identity writes `1[m | t]` through the sums `c_q` with `q | m`. Every divisor of a member of `M` is again in
`M`, so both directions stay inside the bank. QED.

**Lemma 4 (fibres).** Suppose `K^T lambda = 0`. Then for every `m` in `M` and every `d | m`,

    sum_{g : gcd(g, m) = d} lambda_g = 0.

*Proof.* By Möbius inversion over the divisors of `m/d`,
`1[gcd(t, m) = d] = sum_{d | f | m} mu(f/d) 1[f | t]`. Every `f` in this sum is in `M`. By Lemma 3, `lambda` is
orthogonal to every `1[f | t]`, so it is orthogonal to the left-hand side too. QED.

**The CRT lift.** For each class `g`, choose `t_g` in `[0, L)` by the Chinese remainder theorem, so that
`t_g = gcd(g, p^a) mod p^a` for each maximal prime power `p^a` that exactly divides `L`. Then `gcd(t_g, L) = g`, so
`F(t_g) = F(g)`. Now take `m` in `M` and a prime power `p^b` that exactly divides `m`. Then
`t_g mod p^b = gcd(g, p^b) mod p^b`. This is clear when `p^b` divides `gcd(g, p^a)`. Otherwise `gcd(g, p^a)` is a
smaller power of `p`, and it equals `gcd(g, p^b)`. So `t_g mod m` depends only on `gcd(g, m)`.

The positions in `collision.json` are these lifts: `315316, 505506, 379380, 519156, 132210, 453376, 372736, 0`. For
example, `315316 = 4 mod 16`, and `315316 = 1 mod 45045`.

A worked case of Lemma 4 at `m = 16`: the fibre `gcd = 4` is `{4, 60, 396}` with sum `2 - 1 - 1 = 0`; the fibre
`gcd = 2` is `{6, 1170}` with sum `1 - 1 = 0`; the fibre `gcd = 16` is `{1232, 1456, 720720}` with sum
`-1 - 1 + 2 = 0`.

**The two histories.** History A puts `|lambda_g|` unit-mass keys at position `t_g` with value `sign(lambda_g)`.
This gives 10 keys at 8 distinct positions. History B uses the same keys with every value negated.

- Both histories have the same positions and masses, so `W` is the same.
- Fix `m` and a residue `r`. The keys at `r` form a union of gcd fibres `{g : gcd(g, m) = d}`. By Lemma 4, the value
  `+1` and the value `-1` occur equally often in each fibre. So `S_m(r) = 0` in both histories.
- The true answers are `y_A = lambda.F / |lambda|.F = e_lambda` and `y_B = -e_lambda`.

Every decoder returns the same value `z` on both states. Therefore its error is at least `e_lambda`. Section 4 shows
that `e_lambda = e`, and together with Section 2 this proves the theorem. The decoder `D*` returns `z = 0` here, because `x = 0`.

If negative offsets are wanted, use the positions `-t_g`. The kernel is even, and negating every residue keeps the
two histograms equal. Shifting every position by a multiple of `L` also changes nothing.

## 4. Existence of the exact optimum, and the implemented rational decoder

The minimization over `V` is a finite problem over the 240 classes. `minimax.py verify` proves `e = e_lambda` for the
8-point support listed above, with no appeal to strong duality, as follows.

1. **Lower bound.** `K^T lambda = 0` exactly. For every `G` in `V`, `lambda.G = 0`, so
   `lambda.F = sum lambda_t (F - G)(t) <= max|G/F - 1| * |lambda|.F`. Hence `e >= e_lambda`. Taylor enclosures of `exp`
   with 30-digit outward rounding bound `e_lambda`.
2. **Rank.** Seven active rows (all classes except 720720) have rank 7. Their pivots are the orders 1, 3, 4, 5, 7, 9
   and 11. Because `lambda` is in the left kernel, the eight active rows have rank exactly 7.
3. **Correction.** The stored coefficients are rational. Correct the 7 pivot coefficients so that
   `G(t) = F(t)(1 - sign(lambda_t) e_lambda)` holds exactly on the 7 rows. The eighth row then follows, because
   `lambda.G = 0` and, by the definition of `e_lambda`,
   `sum lambda_t F(t)(1 - sign(lambda_t) e_lambda) = lambda.F - e_lambda |lambda|.F = 0`.
   The checker bounds the L1 size of this correction by `2.731e-15`.
4. **Strict slack.** On the other 232 classes, the corrected `G*` has relative error at most `0.062733086176418832`.
   This is below `e_lambda` by at least `1.45e-5`. So `G*` has error exactly `e_lambda`, and `e <= e_lambda`.

Hence `e = e_lambda`, and `G*` reaches error `e` exactly. It has ratio G*/F equal to `1 - e` on the classes `{4, 6, 720720}` (`lambda > 0`) and `1 + e` on the
other five active classes. Elsewhere it stays strictly inside the band.

**The exact optimum and the implemented upper bound are different objects.** `G*` has real coefficients and is defined
through the exact value of `e`. Section 2 uses `G*`. The code stores the uncorrected rational `G~`. Its certified error is
at most `e~ = 0.062747602425155195` (`rational_primal_relative_upper`). With `G~`, the decoder `(1 - e~^2) x~` has
error at most `e~`. This exceeds `e` by less than `6.2e-16`. The collision checker passes `e~` as the decoder's bound.

## 5. Every extremal collision has at least 10 unit keys and 8 positions

Two histories *collide* if they have the same state. A collision is *extremal* if `y_H - y_H' = 2e`. By Section 2,
`2e` is the largest possible separation.

**Proposition.** Let `H` and `H'` be an extremal collision. The position sets of `H` and `H'` may differ. Then:

1. Every key with positive mass has value `+1` or `-1`. In `H`, a `+1` key lies in a class of `{4, 6, 720720}`, and a
   `-1` key lies in a class of `{60, 396, 1170, 1232, 1456}`. In `H'`, the roles are reversed.
2. Let `omega_H(g)` be the total mass of `H` in class `g`. Then `omega_H = omega_H' = (c/2)|lambda|` for some
   `c > 0`.
3. So each history has at least 8 distinct positions. With unit masses, each history has at least 10 keys. Section 3
   attains both bounds.

*Proof.* Apply `D*` with `G*`. The bound `y_H <= D* + e` must hold with equality, so Lemma 2 forces `x = 0`. Then the
`tanh` step of Lemma 1 must also be tight. Since `y_H = e < 1`, both `P_F` and `N_F` are positive, and tightness
forces `P_G / P_F = 1 - e` and `N_G / N_F = 1 + e`. Each ratio is a weighted mean with positive weights. So every key
with `a_i > 0` sits where `G*/F = 1 - e`, and every key with `b_i > 0` sits where `G*/F = 1 + e`. By the strict slack
in Section 4, these are the two groups of active classes named in item 1. A key with `|v_i| < 1` has both `a_i > 0` and
`b_i > 0`, which is impossible. The same argument with `y_H' = -e` covers `H'`. This proves item 1.

Write `nu_H(g)` for the total of `w_i v_i` over the keys of `H` in class `g`. Since `S` agrees, `K^T (nu_H - nu_H') = 0`.
This vector is supported on the 8 active classes, and the left kernel there is one-dimensional. So
`nu_H - nu_H' = c lambda`. By item 1, `nu_H - nu_H'` equals `omega_H + omega_H'` on the classes where `lambda > 0`, and
its negative on the others. So `omega_H + omega_H' = c |lambda|`. If `c = 0`, both histories are empty, which is not
allowed. So `c > 0`.

Since `W` agrees, the same argument gives `omega_H - omega_H' = c' lambda`. Let `alpha` be the sum of
`lambda_g F(g)` over the classes with `lambda > 0`, and `beta` the sum of `|lambda_g| F(g)` over the others. Then
`omega_H = ((c + c')/2) lambda` on the first group and `((c - c')/2) |lambda|` on the second. Since `omega >= 0`,
`|c'| <= c`. Put `p = c + c'` and `q = c - c'`. Then `y_H = (p alpha - q beta)/(p alpha + q beta)` and
`e = (alpha - beta)/(alpha + beta)`. A direct expansion gives
`y_H - e = 4 c' alpha beta / ((alpha + beta)(p alpha + q beta))`, with a positive denominator. So `y_H = e` forces
`c' = 0`. This proves item 2.

For item 3, `omega_H(g) > 0` on all 8 active classes, and different classes need different positions. With unit
masses, `omega_H(g)` counts keys, so `c/2` is a positive integer because `|lambda_g| = 1` for some `g`. Then `H` has
`(c/2) * 10 >= 10` keys. QED.

The class totals are forced to be equal, but the position multisets are not. Here is an example with `u = -1`:

- `H` has `+1` keys at `t_g` for `lambda_g > 0` and `-1` keys at `-t_g` for `lambda_g < 0`.
- `H'` has `-1` keys at `-t_g` for `lambda_g > 0` and `+1` keys at `t_g` for `lambda_g < 0`.
- Each class `g` holds `|lambda_g|` unit keys in both histories.

Then `W_H - W_H' = sum lambda_g (delta_{t_g} - delta_{-t_g})` and `S_H - S_H' = sum lambda_g (delta_{t_g} + delta_{-t_g})`.
Both residues `t_g mod m` and `-t_g mod m` depend only on `gcd(g, m)`. So both differences vanish in every bin by
Lemma 4. The answers are `+e` and `-e`, with 10 unit keys each. For `g = 4`, the positions `315316` and `405404`
differ, so the two position sets are not equal. The construction preserves equality for any unit `u mod L`.

## 6. Divisor-closed banks in general

Only three facts about `M = {1, ..., 16}` were used: `M` is closed under divisors, `F` is positive and depends only on
`gcd(t, L)`, and `1` is in `M`. Section 4 is a certificate for this bank only. For a general bank, Sections 2 and 3
combine with strong LP duality for weighted Chebyshev approximation, which gives
`e(M) = max lambda.F / |lambda|.F` over `K^T lambda = 0`.

**Corollary.** Let `M` be any finite divisor-closed set of orders, with `L = lcm(M)`. Let `F > 0` depend only on
`gcd(t, L)`. Let `e(M)` be the best relative error from Section 1. Then the minimax error over all decoders of the
residue state equals `e(M)`. Here `e(M) < 1`, because `K_1 = 1` makes a nonnegative dual vector impossible. If
`e(M) = 0`, then `F` is in the span, the decoder `x` is exact, and no collision is needed. Otherwise, for any optimal dual
`lambda`, the CRT lift with masses `|lambda_g|` gives a collision with answers `+e(M)` and `-e(M)`. If `lambda` is not
integral, the masses are arbitrary positive reals. Lemma 3 is the step that needs divisor closure. For example, the
bank `{6}` alone does not contain `1[2 | t]` in its span. The minimality count of Section 5 also needs a strict-slack
certificate and a one-dimensional active kernel for the bank in question.

## 7. Reproduce

Run these commands from the repository root. Both use only the Python standard library and exact arithmetic.

    python -BS -m research.integer_evidence.minimax verify
    python -BS -m research.integer_evidence.collision

The first command re-derives the certificate of Section 4 from `minimax.json`. The second command checks the
following, and its output should match `collision.json`:

- the lift of Section 3 puts each key in the right class;
- the residue histograms are equal at every order;
- the two `MomentAttention` snapshots are identical and both read 0;
- the true answer lies inside the certified enclosure of `e`.
