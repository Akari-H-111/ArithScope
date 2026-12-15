# Sharp error of decoding a softmax target from linear evidence

Written proof with [rational certificates](minimax.json) and [numerical spectrum checks](spectrum.json).

## 0. Setting and notation

- Positions are $\mathbb Z/L$. One query sits at position $0$ (Section 4 moves it).
- $F:\mathbb Z/L\to(0,\infty)$ is the desired weight of key $j$ at the query.
- Content masses $w\in[0,\infty)^L$, $w\neq 0$, are arbitrary and unknown.
- Values $v_j\in\mathbb R^D$ satisfy $\|v_j\|\le 1$ for a fixed norm $\|\cdot\|$.
- $A$ is a fixed real $r\times L$ matrix, and the constant vector $\mathbf 1$ lies in its row span.
- The decoder observes, in exact real arithmetic, $Aw\in\mathbb R^r$ and $A(wv)\in\mathbb R^{r\times D}$,
  where $(wv)_j=w_jv_j$.
- The target is $T(w,v)=\sum_j F_jw_jv_j\big/\sum_jF_jw_j$.

A decoder is any function $\Phi$ of the observations, linear or not. Its worst error is
$\sup_{w,v}\|\Phi(Aw,A(wv))-T(w,v)\|$.

Define
$$e=\min_{G\in\operatorname{row}A}\ \max_j\Big|\frac{G_j}{F_j}-1\Big|.$$

## 1. LP duality for $e$

**Lemma 1.** $e=\max\{\,|F\cdot\lambda|/(F\cdot|\lambda|)\ :\ A\lambda=0,\ \lambda\ne0\,\}$.
The maximum is $0$ when $\ker A=\{0\}$. Also $0\le e<1$.

*Proof.* Write $G=A^{\top}y$ and $B=D_F^{-1}A^{\top}$. Then $e=\min_y\|By-\mathbf 1\|_\infty$.
The dual of this $\ell_\infty$ problem is $\max\{\mathbf 1^{\top}\mu:\ B^{\top}\mu=0,\ \|\mu\|_1\le1\}$,
and strong duality holds because both problems are feasible linear programs.
Put $\lambda=D_F^{-1}\mu$. Then $B^{\top}\mu=A\lambda$, $\|\mu\|_1=F\cdot|\lambda|$ and
$\mathbf 1^{\top}\mu=F\cdot\lambda$. If $\ker A=0$ then $G=F$ is feasible and $e=0$.
Because $c\mathbf 1\in\operatorname{row}A$ for every $c$, the choice $c=2(\min F)(\max F)/(\max F+\min F)$ gives
$e\le(\max F-\min F)/(\max F+\min F)<1$. $\square$

Since $\mathbf 1=A^{\top}y_0$, every $\lambda\in\ker A$ has $\sum_j\lambda_j=\mathbf 1\cdot\lambda=y_0^{\top}A\lambda=0$.
So a nonzero $\lambda$ in the kernel has entries of both signs.

## 2. Central theorem

**Theorem 1.** The smallest worst error over all decoders equals $e$. The decoder
$\Phi^\star=(1-e^2)\,z$ attains it, where $z=G^{\star}\!\cdot(wv)\big/G^{\star}\!\cdot w$ and $G^\star$ is any minimizer in the definition of $e$.

$\Phi^\star$ is computable from the observations: if $G^\star=A^{\top}y$, then
$G^\star\cdot w=y^{\top}(Aw)$ and $G^\star\cdot(wv)=y^{\top}A(wv)$.

### 2.1 Lower bound

For $e=0$ the lower bound is immediate. Otherwise let $\lambda\ne0$ attain Lemma 1, with $F\cdot\lambda\ge0$ after a sign change. Put $w=|\lambda|$ and $s=\operatorname{sign}\lambda$.
Fix a unit vector $u$. Consider two instances that share $w$: one has $v_j=s_ju$, and the other has $v_j=-s_ju$.
(Where $\lambda_j=0$ the mass is $0$, so $v_j$ does not matter.)

Both instances give the same $Aw$. They also give $A(wv)=\pm(A\lambda)u^{\top}=0$.
So every decoder returns the same output $z_0$ on both. The two targets are $\pm\,(F\cdot\lambda)/(F\cdot|\lambda|)\,u=\pm e\,u$.
By the triangle inequality, $\max(\|z_0-eu\|,\|z_0+eu\|)\ge e$.
The same argument bounds the expected error of a randomized decoder, because the average of the two errors is already at least $e$.

### 2.2 Upper bound

Since $e<1$, the minimizer satisfies $(1-e)F\le G^\star\le(1+e)F$ entrywise, so $G^\star>0$ and $G^\star\cdot w>0$.

Fix a linear functional $\varphi$ with dual norm at most $1$. Put $a_j=\varphi(v_j)\in[-1,1]$, $x=\varphi(z)$ and $t=\varphi(T)$.
Split each mass into two nonnegative parts, $p_j=w_j(1+a_j)/2$ and $n_j=w_j(1-a_j)/2$. Then
$$x=\frac{G^\star\!\cdot p-G^\star\!\cdot n}{G^\star\!\cdot p+G^\star\!\cdot n},\qquad t=\frac{F\cdot p-F\cdot n}{F\cdot p+F\cdot n}.$$
Let $k=(1-e)/(1+e)$. The ratio bounds on $G^\star/F$ give
$F\cdot p/F\cdot n\in[k,\,k^{-1}]\cdot G^\star\!\cdot p/G^\star\!\cdot n$.
The map $\rho\mapsto(\rho-1)/(\rho+1)$ is increasing, and substituting the two extreme ratios gives
$$\ell(x)=\frac{x-e}{1-ex}\ \le\ t\ \le\ \frac{x+e}{1+ex}=u(x).$$
(If $G^\star\cdot n=0$ then $n=0$, so $t=x=1$, and the same interval holds. The case $G^\star\cdot p=0$ is symmetric.)

On $[-1,1]$, $u''(x)=-2e(1-e^2)/(1+ex)^3\le0$, so $u$ lies below its tangent at $0$: $u(x)\le e+(1-e^2)x$.
In the same way, $\ell$ is convex, so $\ell(x)\ge-e+(1-e^2)x$. Hence $|t-(1-e^2)x|\le e$.

That is, $|\varphi(T-\Phi^\star)|\le e$ for every such $\varphi$. By Hahn–Banach, $\|T-\Phi^\star\|\le e$. This holds for every norm on $\mathbb R^D$. $\square$

### 2.3 Plain normalization is not optimal

Let $G>0$ be any element of the row span. Let $a=\min_jG_j/F_j$ and $b=\max_jG_j/F_j$.

**Proposition 2.** Over unrestricted $w\ge0$ and $\|v_j\|\le1$, the plain normalized output $z=G\cdot(wv)/G\cdot w$ has sharp worst error
$$2\,\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}.$$

*Proof.* If $a=b$ the output is exact. Otherwise rescale $G$ by $2/(a+b)$, preserving the normalized mean. Only $\kappa=b/a$ matters. Put $\varepsilon=(\kappa-1)/(\kappa+1)$. Section 2.2 gives $t\in[\ell_\varepsilon(x),u_\varepsilon(x)]$.
Since $u_\varepsilon(x)-x=\varepsilon(1-x^2)/(1+\varepsilon x)$ and $x-\ell_\varepsilon(x)=u_\varepsilon(-x)-(-x)$, we get $|t-x|\le\max_{|x|\le1}\varepsilon(1-x^2)/(1+\varepsilon x)$. The maximizer is $x^\ast=(\sqrt{1-\varepsilon^2}-1)/\varepsilon$, and the maximum is $2(1-\sqrt{1-\varepsilon^2})/\varepsilon$, which equals the displayed formula.

For sharpness, use two positions: $i$ with $G_i/F_i=a$ and value $-u$, and $j$ with $G_j/F_j=b$ and value $+u$.
Give them $F$-weighted probabilities $\sqrt\kappa/(\sqrt\kappa+1)$ and $1/(\sqrt\kappa+1)$.
Then $t=(1-\sqrt\kappa)/(1+\sqrt\kappa)$ and $z=(\sqrt\kappa-1)/(\sqrt\kappa+1)$, so $\|z-t\|$ equals the formula.
This is the two-point witness that `normalized_extremizer` in `experiments/softmax_spectrum.py` returns. $\square$

This holds for every $G>0$ in the row span. Rescaling $G$ by $2/(a+b)$ gives relative error $(b-a)/(b+a)\ge e$, so $\kappa\ge(1+e)/(1-e)$. The best plain error over all $G$ is therefore attained at $G^\star$.
For $e>0$, with $a=1-e$ and $b=1+e$ the plain error is $2(1-\sqrt{1-e^2})/e$. This is strictly larger than $e$ for $0<e<1$, because $2>1+\sqrt{1-e^2}$.
The two errors agree to second order in $e$. So the factor $1-e^2$ matters only at third order.

The quantity $\log(b/a)$ is Hilbert's projective distance between $G$ and $F$. For the Hilbert-variation viewpoint, see [Cohen and Fausti](https://arxiv.org/abs/2309.02413).

## 3. Banks of shifted Ramanujan sums

Let $M$ be a set of orders with $1\in M$, and let $L$ be a multiple of $P=\operatorname{lcm}M$.
Let the rows of $A$ be all shifts $j\mapsto c_m(j-s)$ for $m\in M$ and $s\in\mathbb Z/L$.
The row span is then the span of the characters $j\mapsto e(aj/m)$ with $m\in M$ and $\gcd(a,m)=1$. It is shift-invariant.
Write $K_m=c_m/\varphi(m)$, as in `arithscope.arith.kernel`.

Assume that $F(j)$ depends only on $\gcd(j,P)$. Every target of the form $\exp(\gamma\sum_m\alpha_m(K_m-1))$ has this property.

**Lemma 3 (one primal variable per order).** Some minimizer has the form $G=\sum_{m\in M}\beta_mc_m$.

*Proof.* A unit $u$ mod $L$ acts by $j\mapsto uj$. This action fixes $F$, permutes the characters of each order $m$, and so preserves the row span.
The objective $\max_j|G_j/F_j-1|$ is convex and invariant. Averaging a minimizer over the unit group therefore gives a minimizer.
A unit-invariant function in the span of the order-$m$ characters is a multiple of their orbit sum, which is $c_m$. $\square$

**Lemma 4 (dual on gcd classes lifts uniformly).** Index classes by $d\mid P$. Let $N_d$ be the number of $j\in\mathbb Z/L$ with $\gcd(j,P)=d$.
Given class totals $\lambda(d)$, define $\lambda_j=\lambda(d)/N_d$ on class $d$. Then $A\lambda=0$ if and only if $\sum_d\lambda(d)K_m(d)=0$ for every $m\in M$.
Moreover, $F\cdot\lambda=\sum_dF(d)\lambda(d)$ and $F\cdot|\lambda|=\sum_dF(d)|\lambda(d)|$.

*Proof.* Units permute each class and reach every unit mod $m$. So $\sum_{\gcd(j,P)=d}e(aj/m)$ is the same for all $a$ prime to $m$.
Averaging over those $a$ shows that it equals $N_dK_m(d)$.
Hence $\sum_j\lambda_jc_m(j-s)=\sum_{a}e(-as/m)\sum_d\lambda(d)K_m(d)=c_m(s)\sum_d\lambda(d)K_m(d)$. This vanishes for every $s$ exactly when the class sum vanishes. $\square$

So Lemmas 3 and 4 reduce the problem to one LP on gcd classes. It has $|M|$ primal variables, and its dual value equals $e$.

## 4. General query and scope

**Translation.** At query $i$, the desired weight is $F(j-i)$. The row span is shift-invariant, so translating by $i$ maps the instance at $0$ to the instance at $i$.
The value $e$, the decoder and both bounds carry over unchanged.

**Masses that change with the query are not free.** Theorem 1 holds for each query with that query's masses $w^{(i)}$.
It needs the observations $Aw^{(i)}$ and $A(w^{(i)}v)$ of that query.
In attention, $w^{(i)}_j$ depends on the query through its logits. If the masses change arbitrarily with the query, one shared set of observations does not serve all queries.
Each query then needs its own observations. The theorem gives no saving there.

**Other limits.** Worst case over all nonnegative masses and all values with $\|v_j\|\le1$; exact reals; no noise; no rounding.
Restricting content (for example, bounding masses away from $0$) can only lower the sharp error. We did not study those restrictions.

## 5. The exponentiated target has full rank $P$

**Theorem 5.** Let $r_m\ge0$, let $\mathcal A=\{m:r_m>0\}$ be nonempty, and let $P=\operatorname{lcm}\mathcal A$.
Then every Fourier coefficient of $F=\exp\big(\sum_mr_m(K_m-1)\big)$ at a frequency in $\tfrac1P\mathbb Z/\mathbb Z$ is strictly positive.
So the circulant of $F$ has rank exactly $P$. The additive kernel $\sum_mr_mK_m$ has rank only $\sum_{m\in\mathcal A}\varphi(m)$.

*Proof (compound Poisson).* We have $K_m(j)-1=\varphi(m)^{-1}\sum_{\gcd(a,m)=1}(e(aj/m)-1)$. Hence
$$F(j)=\prod_{m}\prod_{\gcd(a,m)=1}\exp\!\big(\rho_m(e(aj/m)-1)\big),\qquad \rho_m=r_m/\varphi(m).$$
Each factor equals $\sum_{k\ge0}\Pr[N=k]\,e(kaj/m)$ with $N\sim\mathrm{Poisson}(\rho_m)$.
So the Fourier coefficients of $F$ are the law of $X=\sum_{m,a}N_{m,a}\,a/m \bmod 1$, a sum of independent compound Poisson terms.
If $\rho_m>0$, then every $k\ge0$ has positive probability. Since $\gcd(a,m)=1$, the multiples $ka/m$ cover all of $\tfrac1m\mathbb Z/\mathbb Z$.
A sum of independent variables, each with full support on $\tfrac1m\mathbb Z/\mathbb Z$, has full support on the sum of these subgroups, which is $\tfrac1P\mathbb Z/\mathbb Z$. $\square$

**Gcd-class computation.** The law of $X$ is unit-invariant, so it is determined by its mass on each exact order $m\mid P$.
The mass on the subgroup $\tfrac1m\mathbb Z/\mathbb Z$ is $\frac mP\sum_{t:\,m\mid t\mid P}\varphi(P/t)F(t)$, because $\sum_{\xi\in\frac1m\mathbb Z/\mathbb Z}e(-\xi j)=m\,[m\mid j]$.
Möbius subtraction over proper divisors then gives the mass of exact order $m$. This is what `positive_spectrum` computes, and Theorem 5 says that every such mass is positive.

**Consequence.** If $\mathcal A\subseteq M$ but $P$ has divisors outside $M$, then $F\notin\operatorname{row}A$, so $e>0$.
For $M=\{1,\dots,16\}$ with uniform gains, `spectrum.json` records additive rank 80, exponential rank 720720 and smallest order mass $2.375\times10^{-7}$ (Decimal, numerical).
Theorem 5 gives no size for $e$. The dual certificates in Section 6 do.

## 6. Exact certificates and values

### 6.1 Balanced CRT bank: sharp rational minimax

Let $P=p_1\cdots p_n$ be squarefree, and let $k(t)=\#\{i:p_i\mid t\}$ count the matches. Take the target $F(t)=a^{k(t)}$ with $a>0$.
For $a\ge1$, this is the exponentiated target with $r_p\,p/(p-1)=\log a$ for every $p$, up to a constant factor. The bank of degree $d$ is $M_d=\{m\mid P:\omega(m)\le d\}$.

*Boolean coordinates.* Put $x_p=[p\mid t]$. Then $K_p=(px_p-1)/(p-1)$ and $x_p=(1+(p-1)K_p)/p$.
For squarefree $m$, $K_m=\prod_{p\mid m}K_p$. So $\operatorname{span}\{K_m:m\in M_d\}$ is the space of multilinear polynomials of degree at most $d$ on $\{0,1\}^n$.

*Boolean symmetry.* For $d=0$ the approximants are constants on the whole ambient product. For $d\ge1$ apply Lemma 3. In both cases the primal LP is $\min_G\max_{S\subseteq[n]}|G(S)/a^{|S|}-1|$. The maximum runs over points and carries no class sizes.
Permutations of $[n]$ preserve both the target and the degree-$\le d$ space. Averaging therefore gives $G(S)=Q(|S|)$ with $\deg Q\le d$, by Minsky–Papert symmetrization.
The problem becomes $\min_{\deg Q\le d}\max_{0\le k\le n}|Q(k)/a^k-1|$.

*$d+2$ knots.* At $d=n$ the binomial expansion is exact. For $0\le d<n$ put $\omega_K(x)=\prod_{i\in K}(x-i)$. The reduced dual maximizes $\sum_k\mu_k$ subject to $\sum_k\mu_kk^j/a^k=0$ for $j\le d$ and $\|\mu\|_1\le1$.
A basic optimal solution has at most $d+2$ nonzero entries. On $d+1$ or fewer points only $\mu=0$ is feasible, because the Vandermonde matrix has full column rank.
On $d+2$ knots $K$, the feasible $\mu$ is unique up to scale: $\mu_k\propto a^k/\prod_{i\in K\setminus k}(k-i)$, the weights of the divided difference.
So
$$e=\max_{|K|=d+2}\frac{\big|\sum_{k\in K}a^k/\omega_K'(k)\big|}{\sum_{k\in K}a^k/|\omega_K'(k)|}.$$
The primal interpolates $a^k(1\mp e)$ at $d+1$ active knots, with signs set by the dual.
`BalancedApproximation.verify()` checks the primal error, the dual value and the annihilation over $\mathbb Q$. Weak duality then proves optimality.

*Lifting.* Spread $\mu_k$ uniformly over the $\binom nk$ subsets of size $k$. Each monomial $x^T$ with $|T|=j$ sums to $\binom{n-j}{k-j}$ on that level. The ratio $\binom{n-j}{k-j}/\binom nk=k(k-1)\cdots(k-j+1)\big/n(n-1)\cdots(n-j+1)$ is a polynomial of degree $j$ in $k$.
So the spread dual stays feasible with the same value. Divide the spread weights by $a^k$ to obtain class totals $\lambda(S)=\mu_k/(a^k\binom nk)$. For $d\ge1$ apply Lemma 4. At $d=0$ only the sum of the class totals must vanish.

*Values* (`spectrum.json`, primes $2,3,5,7,11,13$, $a=2$, all 64 classes checked; $e$ exact, the plain error in Decimal):

| degree $d$ | basis width | optimal error $e$ (Theorem 1) | $\kappa=b/a$ | plain normalized error (Prop. 2) |
|---|---|---|---|---|
| 0 | 1 | 63/65 | 64 | 1.5556 |
| 1 | 36 | 19/27 | 23/4 | 0.8228 |
| 2 | 498 | 37/127 | 82/45 | 0.2978 |
| 3 | 3382 | 17/241 | 129/112 | 0.07063 |
| 4 | 12174 | 1/80 | 81/79 | 0.012500 |
| 5 | 24270 | 1/729 | 365/364 | 0.0013717 |
| 6 | 30030 | 0 | 1 | 0 |

For example, at $d=0$ the knots $\{0,6\}$ give $(64-1)/(64+1)=63/65$.

### 6.2 Default bank $M=\{1,\dots,16\}$, uniform $\alpha=1/16$, $\gamma=1$

Here $P=720720$, there are 240 gcd classes, and $F(d)=\exp(\overline{K}(d)-1)$, where $\overline K$ is the mean of $K_1,\dots,K_{16}$.

**Dual certificate** (class totals, as in Lemma 4):
$$\lambda(4)=2,\quad\lambda(6)=1,\quad\lambda(720720)=2,\quad\lambda(60)=\lambda(396)=\lambda(1170)=\lambda(1232)=\lambda(1456)=-1.$$

*Exact check of $K^{\top}\lambda=0$* (done by hand from $K_m(d)=\mu(q)/\varphi(q)$ with $q=m/\gcd(m,d)$, for all 16 orders). For $m=1,2$ every $K_m(d)=1$, and $\sum\lambda=0$.
For every other $m$, the eight classes split into groups that share the same value of $K_m$. The $\lambda$ total of each group is $0$.
For example, at $m=8$: $\{720720,1232,1456\}$ has $K=1$ and total $0$; $\{4,60,396\}$ has $K=-1$ and total $0$; $\{6,1170\}$ has $K=0$.
At $m=15$: $\{720720,60,1170\}$, $\{6,396\}$ and $\{4,1232,1456\}$ each total $0$.

*Exact exponents* $\overline K(d)-1$: $-1967/1920$ ($d=4$), $-473/480$ ($6$), $0$ ($720720$), $-541/960$ ($60$), $-61/96$ ($396$), $-283/480$ ($1170$), $-239/384$ ($1232$), $-399/640$ ($1456$).

[The exact certificate](minimax.json) gives
$$0.062747602425154577 \le e\le 0.062747602425154578.$$
The upper proof corrects seven coefficients on the active rows and bounds the remaining errors by rational intervals. See [the construction and the ten-key witness](COLLISION.md). Ordinary normalization has optimal error in $[0.062809487746120069,0.062809487746120070]$. Truncating the positive spectrum to the original orders gives about $0.11182916$ with ordinary normalization, a Decimal diagnostic.

The exact first symmetric and one-sided windows appear in [short.json](short.json) and [causal.json](causal.json). Their improved readouts for shorter windows use the full shifted row span.
