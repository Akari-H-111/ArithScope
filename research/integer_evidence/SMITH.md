# Appendix: the Smith profile of stacked Ramanujan-sum convolutions

Written proof. Independent exact elimination checked 1,876 profiles in [smith_check.json](smith_check.json).

## 1. Setting

Let `M` be a finite set of distinct positive integers (the *orders*), and let `L = lcm(M)`.
For an order `m`, the unnormalized Ramanujan sum is

    c_m(n) = sum over d dividing gcd(n, m) of d * mu(m / d),

which depends only on `n mod m`.
A histogram is a vector `h` in `Z^L`, indexed by `Z/L`.
For each order `m` and each shift `s` in `Z/m`, define

    (T h)_(m, s) = sum over x in Z/L of c_m(s - x) * h(x).

So `T` is an integer matrix with `sum_m m` rows and `L` columns.
Every shift `s` in `Z/m` is queried for every `m`.
Querying a shift `s` in `Z/L` instead only repeats rows, because `c_m` has period `m`, so it does not change the result.

We want the Smith normal form of `T`: the invariant factors `d_1 | d_2 | ... | d_rho`, with `rho = rank T`.
For a prime `p`, the *p-profile* of `T` is the multiset of `v_p(d_i)`.
The Smith form is the same for `T` and its transpose.
It is also determined by the p-profiles, one prime at a time, because `Z` is a principal ideal domain and Smith forms commute with localization at `p`.

## 2. Statement

Fix a prime `p`. Write each order as `m = u * p^a` with `p` not dividing `u`; call `u` the *core* of `m`.
For a core `u`, let `A_u = {a : u * p^a in M}`, and process its elements in increasing order.
For `a` in `A_u`, let `r(a)` be the sum of `phi(p^b)` over the elements `b` of `A_u` with `b < a`.

The local profile `P_p(A_u)` is built level by level:

- Level `a = 0` adds one copy of `0`.
- Level `a > 0` adds `k(a) = p^(a-1) - r(a)` copies of `a - 1` and `phi(p^a) - k(a)` copies of `a`.

**Theorem.** The p-profile of `T` is the multiset union, over all cores `u`, of `phi(u)` copies of `P_p(A_u)`.
The rank of `T` is `sum over m in M of phi(m)`.

Both counts are nonnegative.
The sum `r(a)` is at most `sum over b <= a-1 of phi(p^b) = p^(a-1)`, so `k(a) >= 0`.
Also `phi(p^a) = (p - 1) * p^(a-1) >= p^(a-1) >= k(a)`.
Level `a` contributes `phi(p^a)` entries, so the profile has `sum_m phi(m)` entries, which is the rank.

## 3. Rank

On `Z/m`, convolution by `c_m` multiplies the Fourier coefficient at a character `chi` by `m` if `chi` has exact order `m`, and by `0` otherwise.
Row block `m` of `T` factors through the push-forward `Z^L -> Z^m`, which keeps exactly the Fourier coefficients at the characters whose order divides `m`.
So block `m` sees only the characters of `Z/L` that have exact order `m`.
Different orders give disjoint sets of characters, and there are `phi(m)` characters of exact order `m`.
Therefore `rank T = sum_m phi(m)`.

## 4. Reduction to one prime power (localization and CRT)

Work over `R = Z_(p)`, the integers localized at `p`.
Write `L = L' * p^e` with `p` not dividing `L'`.
By the Chinese remainder theorem, `Z/L = Z/L' x Z/p^e`, and `Z/m = Z/u x Z/p^a` for `m = u * p^a`.
Ramanujan sums are multiplicative in the order: `c_(u p^a)(n) = c_u(n) * c_(p^a)(n)` when `gcd(u, p) = 1`.
So, as an element of the group ring, `c_m = c_u (x) c_(p^a)`.
Block `m` of `T` is therefore the tensor product of two maps:
`(c_u * push-forward to Z/u)` on `R[Z/L']`, and `(c_(p^a) * push-forward to Z/p^a)` on `R[Z/p^e]`.

**Idempotents.** In `Q[Z/u]`, the element `e_u = c_u / u` is the idempotent that keeps the characters of exact order `u`.
Its denominator `u` is a unit in `R`, so `e_u` lies in `R[Z/u]`.
Convolution by `c_u` is multiplication by `u * e_u`, which is a unit times a projection.
In `R[Z/L']`, the analogous idempotent is the function `n -> c_v(n) / L'`. This gives orthogonal idempotents `e_v`, one for each divisor `v` of `L'`.
They sum to `1`, and each `e_v R[Z/L']` is free of rank `phi(v)`.

The push-forward `R[Z/L'] -> R[Z/u]` is a surjective ring map, and it sends `e_u` to `e_u`.
So it maps `e_u R[Z/L']` onto `e_u R[Z/u]`.
Both are free of rank `phi(u)`, and a surjection between free modules of the same finite rank is an isomorphism.
It also sends `e_v` to `0` whenever `v` does not divide `u`, and to an idempotent orthogonal to `e_u` when `v` divides `u` and `v != u`.

**Block decomposition.** The input splits as the direct sum over `v` of `e_v R[Z/L'] (x) R[Z/p^e]`.
A block `m` with core `u` kills every summand with `v != u`.
On the summand `v = u`, the stack of all blocks with that core acts as `(u * iso) (x) T_u`, where

    T_u : R[Z/p^e] -> direct sum over a in A_u of R[Z/p^a],   T_u(h) = (c_(p^a) * push-forward(h))_a.

The image of block `m` lies in `e_u R[Z/u] (x) R[Z/p^a]`, which is a direct summand of the codomain.
Hence, over `R`, `T` is (up to invertible changes of basis) a direct sum over cores `u` of `phi(u)` copies of `T_u`, plus zero columns.
The p-profile of `T` is the union of `phi(u)` copies of the p-profile of `T_u`.

The nonzero invariants of a matrix depend only on its row lattice, inside its saturation.
The rows of `T_u` are functions on `Z/p^e` that have period `p^(max A_u)`.
So the exponent `e` plays no role, and it remains to prove that the p-profile of `T_u` equals `P_p(A_u)`.

## 5. The single prime-power problem

Fix a set of exponents `A`, and drop the core from the notation.
All lattices below are `R`-submodules of the functions on `Z/p^N`, where `N >= max A`.

**Notation.** `P_b` is the module of functions with period `p^b`.
It is a direct summand of the full function module, and it has the basis `chi_(b, j)`, `j in Z/p^b`, of indicators of residue classes mod `p^b`.
We call a class mod `p^(b-1)` a *parent*, and the `p` classes mod `p^b` inside it its *children*.

The row of `T` for order `p^a` and shift `s` is `x -> c_(p^a)(s - x)`.
For `a >= 1`, this row equals

    p^a * chi_(a, s) - p^(a-1) * chi_(a-1, s mod p^(a-1)),

that is, `p^a * child - p^(a-1) * parent`. For `a = 0`, the only row is the constant function `1 = chi_(0, 0)`.

Let `Lambda_(<a)` be the row lattice of the levels in `A` below `a`, and `Lambda_(<=a)` the row lattice including level `a`.

**Invariant (induction hypothesis).** `Lambda_(<a)` lies in `P_(a-1)`.
It has rank `r(a)`, and all its elementary divisors in `P_(a-1)` divide `p^(a-1)`.

Elementary divisors of a lattice are the same in every direct summand that contains it, so `P_(a-1)` can be replaced by any `P_b` with `b >= a - 1`.
This is why gaps in `A` cause no trouble: a lattice in `P_(a')` is viewed in `P_(a-1)` with the same divisors.

**Base.** Before the first level, the lattice is `0` and the invariant holds trivially.
If `0 in A`, level 0 gives the lattice `R * chi_(0,0)` in `P_0`, with one elementary divisor `p^0`.

**Step.** Let `a >= 1` be in `A`, and assume the invariant.

1. *Refine the basis.* Each parent has `p` children, and the parent indicator is the sum of its children.
   So the parents, together with the first `p - 1` children of every parent, form a basis of `P_a`.
   The last child of a parent equals the parent minus the other children.
2. *The last child is redundant.* Over the `p` children of one parent, the sum of the rows `p^a * child - p^(a-1) * parent` is `p^a * parent - p * p^(a-1) * parent = 0`.
   So the row of the last child is minus the sum of the other rows of the same parent, and it can be dropped.
3. *Mirror one parent basis on every child index.* For `t = 1, ..., p-1`, let `phi_t : P_(a-1) -> P_a` send each parent indicator to its `t`-th child.
   The map `v -> p^a * phi_t(v) - p^(a-1) * v` is linear, so the level-`a` rows with child index `t` span its image.
   By the invariant, there is a basis `f_1, ..., f_(p^(a-1))` of `P_(a-1)` such that `Lambda_(<a)` is spanned by `p^(d_i) * f_i` for `i <= r`, with `d_i <= a - 1`.
   Put `f_i^(t) = phi_t(f_i)`. The `f_i` together with the `f_i^(t)` form a basis of `P_a`, because each `phi_t` is injective and their images are independent.
   In this basis, `Lambda_(<=a)` is spanned by

       p^(d_i) * f_i                        (i <= r),
       g_(i,t) = p^a * f_i^(t) - p^(a-1) * f_i    (all i, t = 1, ..., p-1).

   These generators split into independent blocks, one for each index `i`. Block `i` has the coordinates `f_i, f_i^(1), ..., f_i^(p-1)`.
4. *Touched parents* (`i <= r`). Since `d_i <= a - 1`, adding `p^(a-1-d_i)` times `p^(d_i) f_i` to `g_(i,t)` gives `p^a * f_i^(t)`.
   The block is `diag(p^(d_i), p^a, ..., p^a)`. It keeps the old divisor `d_i` and adds `p - 1` copies of `a`.
5. *Untouched parents* (`i > r`). The block has the `p - 1` generators `g_(i,t)`, with the matrix `[-p^(a-1) | p^a * I_(p-1)]`.
   Add `p` times column `f_i` to column `f_i^(1)`. Row 1 becomes `(-p^(a-1), 0, ..., 0)`.
   Row `t >= 2` becomes `-p^(a-1)` at `f_i`, `-p^a` at `f_i^(1)`, and `p^a` at `f_i^(t)`.
   Subtract row 1 from each row `t >= 2`. What remains, besides the pivot `p^(a-1)`, is `p^a * [-1 | I_(p-2)]`.
   That matrix has `p - 2` invariants, all equal to `p^a`.
   So each untouched parent adds one copy of `a - 1` and `p - 2` copies of `a`.

**Count.** There are `k(a) = p^(a-1) - r(a)` untouched parents.
Level `a` adds `k(a)` copies of `a - 1`, and `k(a) * (p - 2) + r(a) * (p - 1) = phi(p^a) - k(a)` copies of `a`.
This is the rule in Section 2.
After the step, `Lambda_(<=a)` lies in `P_a` with all divisors at most `p^a`, so the invariant holds for the next level.
When `p = 2`, untouched parents give only the copy of `a - 1`, and the count still holds because `phi(2^a) = 2^(a-1)`.

This completes the proof of the theorem.

## 6. Image size and exact streaming memory

Let `rho = sum_m phi(m)`, and let `v_1, ..., v_rho` be the p-profile.
Reduce `T` mod `q = p^s`. Unimodular changes of basis stay invertible mod `q`.
So the image of `T` on `(Z/p^s)^L` is isomorphic to the direct sum of `Z/p^(max(0, s - v_i))`, and

    log_p |image of T mod p^s| = sum over i of max(0, s - v_i).

With the theorem, this is a sum over cores `u` of `phi(u)` times a sum over levels of `A_u`:
level 0 gives `s`, and level `a > 0` gives `k(a) * max(0, s - a + 1) + (phi(p^a) - k(a)) * max(0, s - a)`.
For a general modulus `q`, the Chinese remainder theorem gives `|image mod q| = product over p | q of |image mod p^(v_p(q))|`.

**Streaming model.** A stream of arbitrary updates `h(x) += delta` (any `x`, any integer `delta`) has unbounded length.
At any time, a query asks for any coordinate `(T h)_(m, s) mod q`.
An algorithm is deterministic and must answer every query exactly.

**Claim.** The optimal worst-case memory is `ceil(log_2 |image of T mod q|)` bits.

- *Upper bound.* Store `T h mod q` as an element of the finite group `image(T mod q)`, encoded in that many bits.
  An update adds the fixed element `delta * T(e_x)`. A query reads one coordinate.
- *Lower bound.* Every `h mod q` is reachable, so every element of the image is reachable.
  Two histograms with different `T h mod q` differ in some coordinate, and that coordinate is a valid query.
  So they must be in different memory states. This forces at least `|image|` states.

This claim counts states only; it says nothing about time per update.
It assumes that the order set `M`, the modulus `q` and the update alphabet are fixed and known in advance.
Over `Z` itself, with unbounded counts, no finite memory suffices when `rho > 0`.

## 7. Limitations, and where the formula breaks

- **All shifts are required.** With a partial set of shifts, the row lattice can change.
  For `M = {3}` with only the shift `0`, the single row `(2, -1, -1)` has invariant `1`.
  All three shifts give the invariants `1, 3`.
  The same profile follows whenever the selected shifts generate the full row lattice.
- **Unnormalized sums only.** Dividing `c_m` by `m` or by `phi(m)` changes the matrix over `Z`, so the profile does not transfer.
- **Domain.** The histogram must live on `Z/N` with `N` a multiple of every order. Any multiple of `L` gives the same nonzero invariants, because it only adds columns that the push-forward already covers.
- **Distinctness.** A repeated order only repeats rows, so it does not change the profile. Distinctness is a convenience, not a hypothesis of the proof.
- **The profile is per prime.** The global invariant factors come from sorting each prime's profile and aligning the largest entries. The theorem does not give a closed form for the `d_i` without that step.
- **Primes not dividing `L`.** Every order then has `a = 0`, so the profile is all zeros, and `p` divides no invariant.
- **No other kernels.** The argument uses `c_m = c_u (x) c_(p^a)`, the idempotent `c_u / u`, and the parent–child form of `c_(p^a)`. Other bias kernels (for example the cosine kernels in `arithscope/evidence.py`) are not covered.

## 8. Hand checks

Each line gives `M`, the prime, the predicted profile, and the Smith form computed by hand.

| `M` | `p` | predicted | by hand |
|---|---|---|---|
| `{2}` | 2 | level 1: `k = 1` gives `0` | `[[1,-1],[-1,1]]`: invariants `1` |
| `{3}` | 3 | level 1: `k = 1` gives `0`, `1` | invariants `1, 3` |
| `{4}` | 2 | level 2: `k = 2` gives `1, 1` | circulant of `(2, 0, -2, 0)`: invariants `2, 2` |
| `{1, 2}` | 2 | `0`; level 1: `r = 1`, `k = 0` gives `1` | rows `(1,1), (1,-1), (-1,1)`: invariants `1, 2` |
| `{1, 3}` | 3 | `0`; level 1: `r = 1`, `k = 0` gives `1, 1` | determinant `9`, every 2x2 minor divisible by `3`: invariants `1, 3, 3` |
| `{1, 4}` | 2 | gap at level 1. `0`; level 2: `r = 1`, `k = 1` gives `1, 2` | rows `(1,1,1,1), (2,0,-2,0), (0,2,0,-2)`: minor gcds `1, 2, 8`, invariants `1, 2, 4` |
| `{6}` | 2 and 3 | at 2: core 3, `phi(3)` copies of `{0}`, so `0, 0`. At 3: core 2, `{0, 1}` | `c_6 = (2, 1, -1, -2, -1, 1)`; two shifts span, 2x2 minor gcd `3`: invariants `1, 3` |

The `{1, 4}` row mixes touched and untouched parents across a gap. The `{6}` row tests the core reduction of Section 4 at two primes.

## 9. Constructing the packed state

For each order take its first phi(m) consecutive shifts. Take D consecutive columns across the bank. All other rows and columns are integral linear combinations of these. The recurrences use the cyclotomic polynomial for that row block and the product of all active cyclotomic polynomials for columns. Both are monic with constant term a unit, so the recurrences work in both directions. This reduces the computation to a D by D matrix B without allocating an array of length L.

The codec in [modular_evidence.py](../../experiments/modular_evidence.py) computes U B P diagonal modulo p^s, with pivots p^v. For a new column a, each surviving digit is (U a)_i divided by p^v_i modulo p^(s-v_i). For any full query row b restricted to the first D columns, the decoder takes the dot product of b P with the digits. Indeed, write a = B x. The digits equal the coordinates of the inverse of P applied to x modulo their respective radices. Every discarded coordinate of b P vanishes modulo p^s, since b is a row combination of B.

Compilation uses cubic arithmetic and quadratic storage in D. Each update or read uses quadratic arithmetic plus construction of the requested column or row. The packed integer counts persistent image states. Python objects and scratch storage cost extra. Negative updates give modular answers. Lifting to signed ordinary counts requires nonnegative final multiplicities at every position and a valid external length bound.

For comparison, [Mahatab and Sampath](https://arxiv.org/abs/1401.7696) compute elementary divisors for the cyclotomic CRT map. The matrix here stacks unnormalized convolution outputs on selected orders.
