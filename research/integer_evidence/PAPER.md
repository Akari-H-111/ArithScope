# Exact online evidence counts over Ramanujan banks: how much state, and how sparse

Written proofs. [Factor.lean](Factor.lean) checks the integer path identities and causal accumulation. The width and sparsity lower bounds below have written proofs.

## Abstract

An evidence head adds, for every token class, an unnormalized sum of kernel values over the causal prefix. The kernel is a mixture of Ramanujan kernels over a bank of orders $M$. We study what an online algorithm must store to answer every later query exactly, for any query position and any mixture weights. Let $D=\sum_{m\in M}\varphi(m)$.
First, the state must separate $\binom{N+VD}{VD}$ histories of length $N$ over $V$ classes. This holds even if answers may be off by less than $1/(2D)$, because one choice of weights makes $D$ times every answer an integer.
Second, every bank has an exact linear encoder of width $D$ per class, built from the Chinese remainder theorem and a path code for the top digit. Among encoders that keep orders separate, it writes the fewest coordinates per token.
Third, for a divisor-closed bank we find the exact optimum without that restriction. The smallest mean number of coordinates written per token, over width-$D$ linear encoders and uniform residues, is $\sum_{d\in M}\varphi(d)/M(d)$. Here $M(d)$ is the largest member of $M$ that $d$ divides.

## 0. Setting and notation

- **Orders.** $M$ is a finite set of distinct positive integers. Arithmetic indices are orders; the attention query plays no role here. $L=\mathrm{lcm}(M)$ and $D=\sum_{m\in M}\varphi(m)$.
- **Kernels.** $c_m(n)=\sum_{e\mid\gcd(n,m)}e\,\mu(m/e)$ is the Ramanujan sum, an integer. $K_m=c_m/\varphi(m)$ is the kernel of `docs/MATH.md` (L1). For weights $\beta\in\mathbb R^M$, $\kappa_\beta=\sum_m\beta_mK_m$.
- **Stream.** Token $j$ has a class $x_j\in\lbrace 1,\dots,V\rbrace $, an integer position $t_j$ and a validity bit. Positions are arbitrary: they may repeat and need not increase. Masked tokens (padding) contribute nothing. Causality is by token index, as in `docs/SPEC.md` §4.
- **Evidence.** After the prefix $j\le i$, a query at any integer position $s$ with any weights $\beta$ asks for
  $$E_i(s,\beta,v)=\sum_{j\le i,\ \text{valid},\ x_j=v}\kappa_\beta(s-t_j)\qquad(v=1,\dots,V).$$
- **Horizon.** Positions lie in a window of $H$ consecutive integers. Section 1 needs $H\ge D$. Sections 2 and 3 assume that residues mod $L$ are uniform, which holds when $H$ is a multiple of $L$ and positions are uniform on the window.
- **Characters.** $\Omega=\lbrace a/m \bmod 1: m\in M,\ \gcd(a,m)=1\rbrace $ has exactly $D$ elements, because a reduced fraction determines its denominator. For $\omega\in\Omega$ let $\zeta_\omega=e^{2\pi i\omega}$. Then
  $$K_m(n)=\frac1{\varphi(m)}\sum_{\omega\in\Omega,\ \mathrm{den}\,\omega=m}\zeta_\omega^{\,n}.$$
- **Subspaces of functions on $\mathbb Z/L$.** $U_d$ is the real span of the real and imaginary parts of characters of exact order $d$ (dimension $\varphi(d)$). $V_m$ is the space of functions of $t\bmod m$, so $V_m=\bigoplus_{d\mid m}U_d$. The **evidence space** is $W=\bigoplus_{m\in M}U_m$, of dimension $D$.

## 1. An information lower bound

For a class $v$ put $F_v(\omega)=\sum_{j\le i,\ \text{valid},\ x_j=v}\zeta_\omega^{\,t_j}$. Then
$$E_i(s,\beta,v)=\sum_{\omega\in\Omega}\frac{\beta_{\mathrm{den}\,\omega}}{\varphi(\mathrm{den}\,\omega)}\,\zeta_\omega^{\,s}\,\overline{F_v(\omega)}.\tag{1.1}$$

**Lemma 1 (Vandermonde rank; proved).** Fix $\beta$ with $\beta_m\ne0$ for every $m\in M$, and any $s_0$. The $D$ answers at $s=s_0,\dots,s_0+D-1$ determine the vector $F_v\in\mathbb C^\Omega$.

*Proof.* By (1.1) the answers are $Z\,y$, where $Z=[\zeta_\omega^{\,s-s_0}]$ is a $D\times D$ Vandermonde matrix and $y_\omega=\zeta_\omega^{\,s_0}\beta_{\mathrm{den}\,\omega}\overline{F_v(\omega)}/\varphi(\mathrm{den}\,\omega)$ (after factoring $\zeta_\omega^{s_0}$ out of each column). The $D$ nodes $\zeta_\omega$ are distinct roots of unity, so $Z$ is invertible. Each factor in $y_\omega$ other than $\overline{F_v(\omega)}$ is nonzero. ∎

Conversely, (1.1) shows that $F=(F_v)_v$ determines every answer. So $F$ is exactly the information that an exact state must keep. This is the same rank $D$ as the folded features of T7 in `docs/MATH.md` §5.

**Theorem 1 (distinguishable histories; proved).** Let $N\ge0$ and $H\ge D$. Any online algorithm that answers every query exactly must reach at least $\binom{N+VD}{VD}$ distinct states after streams of length $N$.

*Proof.* Choose $D$ consecutive positions $\tau_1,\dots,\tau_D$ in the window. Their feature vectors $(\zeta_\omega^{\tau_k})_\omega$ are the columns of an invertible Vandermonde matrix, so they are linearly independent. For each $n\in\mathbb Z_{\ge0}^{V\times D}$ with $\sum n\le N$, build a stream that has $n_{v,k}$ valid tokens of class $v$ at position $\tau_k$, followed by masked padding up to length $N$. Repeated positions are allowed, so these streams exist. Its vector is $F_v=\sum_kn_{v,k}(\zeta_\omega^{\tau_k})_\omega$, which determines $n$ by independence. Two different $n$ give different $F$, so by Lemma 1 some later query separates them, and their states must differ. There are $\binom{N+VD}{VD}$ such $n$. ∎

So exact state needs at least $\log_2\binom{N+VD}{VD}\ge VD\log_2\!\big(1+N/(VD)\big)$ bits. The encoder of Section 3 uses $VD$ counters with values in $\lbrace 0,\dots,N\rbrace $, which costs $\lceil VD\log_2(N+1)\rceil$ bits when packed jointly. For $N\gg VD$ the two differ by at most about $VD\log_2(VD)$ bits.

**Corollary 1.1 (approximate answers; proved).** Take $\beta_m=\varphi(m)/D$. Then $\kappa_\beta=\frac1D\sum_mc_m$, so $D\,E_i(s,\beta,v)$ is an integer for every query. Suppose that a state lets a decoder return $\hat E$ with $|\hat E-E|<1/(2D)$ at these weights and at $D$ consecutive query positions. Then rounding $D\hat E$ recovers $D E$ exactly, and Lemma 1 recovers $F$. So Theorem 1 also holds for such approximate states. ∎

The decoder in Corollary 1.1 may be any function; no linearity is assumed in this section.

## 2. Arbitrary banks: a width-$D$ encoder and optimality when orders are kept separate

The encoders below use a fixed additive update. No transition remixes the old state. A token of class $v$ at position $t$ adds the vector $e_v\otimes\mathrm{Enc}(:,t)$ to the state, where $\mathrm{Enc}$ is a real matrix of width $w$ (rows) whose columns depend only on $t\bmod L$. The answer is a linear functional of the state, $E=\langle\mathrm{dec}(s,\beta),S_v\rangle$. The **writes per token** at $t$ are the nonzero entries of $\mathrm{Enc}(:,t)$. The **mean writes** are their average over $t\in\mathbb Z/L$, which equals $\frac1L\sum_k|\mathrm{supp}\,\mathrm{row}_k|$.

**Lemma 2 (width $D$ forces the row space; proved).** An exact linear encoder has width $w\ge D$. If $w=D$, the rows of $\mathrm{Enc}$ form a basis of $W$.

*Proof.* Exactness on all histograms gives $\mathrm{dec}(s,\beta)^{\top}\mathrm{Enc}=\big(\kappa_\beta(s-t)\big)_{t\in\mathbb Z/L}$ for all $s,\beta$. Taking $\beta=e_m$, the right sides span the translates of $K_m$. All Fourier coefficients of $K_m$ at characters of exact order $m$ are nonzero, so these translates span $U_m$. Hence the row space of $\mathrm{Enc}$ contains $W$, which has dimension $D$. ∎

*Caveat (linearity is essential).* With a nonlinear decoder, width says nothing. For $L=2$, the single counter $n_0+\sqrt2\,n_1$ determines both counts.

**Construction (CRT digits and a path code).** First let $m=p^a$ with $a\ge1$. Write $t\bmod p^a$ in base $p$; let $\ell(t)=t\bmod p^{a-1}$ (the low digits) and let $h(t)\in\lbrace 0,\dots,p-1\rbrace $ be digit $a-1$ (the top digit). The divisor formula gives
$$c_{p^a}(s-t)=\mathbf 1[\ell(s)=\ell(t)]\;p^{a-1}\big(p\,\mathbf 1[h(s)=h(t)]-1\big).\tag{2.1}$$
Encode the top digit $j$ by the path vector $\pi(j)=e_j-e_{j-1}\in\mathbb R^{p-1}$, with coordinates $0,\dots,p-2$; vectors $e_{-1}$ and $e_{p-1}$ are out of range and equal $0$. Decode a query digit $l$ by $\delta(l)\in\mathbb R^{p-1}$ with $\delta(l)_j=p\,\mathbf 1[j\ge l]-(j+1)$. Then
$$\langle\delta(l),\pi(j)\rangle=\delta(l)_j-\delta(l)_{j-1}=p\,\mathbf 1[j=l]-1,$$
where $\delta(l)_{-1}=0$ and $\delta(l)_{p-1}=p-p=0$ make the two ends consistent. So the encoder $t\mapsto e_{\ell(t)}\otimes\pi(h(t))$ and the decoder $s\mapsto p^{a-1}e_{\ell(s)}\otimes\delta(h(s))$ reproduce (2.1). The width is $p^{a-1}(p-1)=\varphi(p^a)$.
For general $m=\prod_pp^{a_p}$, Ramanujan sums are multiplicative in the order: $c_m=\prod_pc_{p^{a_p}}$. The tensor product of the prime-power encoders therefore encodes $c_m$ with width $\varphi(m)$. For $m=1$ use the constant $1$. Stacking one block per order gives width $D$, and the decoder $\sum_m(\beta_m/\varphi(m))\,\mathrm{dec}_m(s)$ is linear in $\beta$.

**Proposition 2 (proved).** The path encoder is exact for every bank. Its mean writes are
$$\sum_{m\in M}\ \prod_{p\mid m}\frac{2(p-1)}{p}.$$

*Proof.* Exactness is shown above. The path code writes $1$ coordinate when $j\in\lbrace 0,p-1\rbrace $ and $2$ otherwise, so its mean over a uniform top digit is $\big(2+2(p-2)\big)/p=2(p-1)/p$. The low-digit one-hot writes $1$. Under uniform residues mod $L$ the digits of different primes are independent, so the means multiply. ∎

**Lemma 3 (top-digit fibres have zero sums; proved).** Let $f\in U_m$ and $p\mid m$. Fix every digit of $t\bmod m$ except the top digit of its $p$-part. Then the $p$ values of $f$ on this fibre sum to $0$.

*Proof.* Take $t_0$ with top digit zero. Let $u_p\in\mathbb Z/L$ satisfy $u_p\equiv p^{a_p-1}\pmod{p^{a_p}}$, where $p^{a_p}\Vert m$, and $u_p\equiv0$ modulo every prime power dividing $L$ that is coprime to $p$. The fibre is $\lbrace t_0+ku_p:0\le k<p\rbrace $ with no carries. For a character $\chi$ of exact order $m$, $\chi(u_p)$ is a primitive $p$-th root of unity, so $\sum_k\chi(t_0+ku_p)=0$. ∎

**Theorem 3 (optimality when orders are kept separate; proved).** Call a width-$D$ encoder **order-separated** if every row lies in a single $U_m$. Then its mean writes are at least the value in Proposition 2, so the construction is optimal in this class.

*Proof.* By Lemma 2 the rows form a basis of $W=\bigoplus U_m$; since each row lies in one $U_m$, exactly $\varphi(m)$ rows lie in $U_m$. Let $f\in U_m$ be nonzero and let $k$ be the number of primes dividing $m$. Restrict $f$ to a fibre in which only the $k$ top digits vary and on which $f\not\equiv0$; such a fibre exists. By Lemma 3, this restriction is a nonzero function on $\prod_{p\mid m}\mathbb Z/p$ whose sum along every axis line is $0$. Such a function has at least $2^k$ nonzero values. (By induction on $k$: some slice in the first coordinate is nonzero and has zero line sums, so it has at least $2^{k-1}$ nonzero values. The slices sum to $0$, so a second slice is nonzero.) Fibres are disjoint and $f$ has period $m$, so $|\mathrm{supp}\,f|\ge2^kL/m$. Summing over the $\varphi(m)$ rows in $U_m$ gives $\varphi(m)2^k/m=\prod_{p\mid m}2(p-1)/p$ per order. ∎

Order separation is a real restriction. For $M=\lbrace 1,2,3\rbrace $ the separated optimum is $1+1+\tfrac43=\tfrac{10}3$, while Theorem 4 gives $\tfrac32$. For banks that are not divisor-closed, the optimum without separation is **open** here.

## 3. Divisor-closed banks: the exact optimum

Assume that $M$ is divisor-closed. Then $W=\sum_{m\in M}V_m$, because every divisor of a member is again a member. For $d\in M$ let
$$M(d)=\max\lbrace m\in M: d\mid m\rbrace .$$

**Theorem 4 (central result; proved).** For a divisor-closed bank, the minimum mean writes per token over exact width-$D$ linear encoders, with uniform residues, is
$$\sum_{d\in M}\frac{\varphi(d)}{M(d)}.$$
An optimal encoder has $0/1$ entries, so its state consists of nonnegative integer counters.

The proof has a digit model, an upper bound and a lower bound.

### 3.1 The digit grid

By the Chinese remainder theorem, $\mathbb Z/L=\prod_{p\mid L}\mathbb Z/p^{a_p}$. Write each factor in base $p$, so $t$ becomes a point of the **digit grid** with coordinates $(p,i)$, $0\le i<a_p$, each in $\lbrace 0,\dots,p-1\rbrace $. The residue $t\bmod m$ depends exactly on the **digits of $m$**, which are the coordinates $(p,i)$ with $i<v_p(m)$. A residue class mod $m$ fixes these digits, and it has $L/m$ elements. The value $p-1$ is the **default** digit.

For a set $T$ of coordinates, let $d(T)=\prod_pp^{1+\max\lbrace i:(p,i)\in T\rbrace }$, with the empty maximum giving the factor $1$. So $d(T)$ takes the highest selected level at each prime, and $T$ lies inside the digits of $d(T)$.

### 3.2 Upper bound: stored indicators

**Anchored indicators.** For a coordinate set $T$ and non-default values $c\in\prod_{(p,i)\in T}\lbrace 0,\dots,p-2\rbrace $, let $A_{T,c}=\mathbf 1[t_T=c]$. This function depends on $t\bmod d(T)$, so it lies in $W$ when $d(T)\in M$.

**Lemma 4 (anchored basis; proved).** The anchored indicators with $d(T)\in M$ form a basis of $W$. Exactly $\varphi(d)$ of them have $d(T)=d$.

*Proof.* On one digit, the $p$ functions $1,\mathbf 1[x=0],\dots,\mathbf 1[x=p-2]$ form a basis of $\mathbb R^p$. Tensor products over all coordinates therefore form a basis of $\mathbb R^{\mathbb Z/L}$. An anchored indicator is the tensor product that uses $1$ off $T$, so the anchored indicators are linearly independent. Count those with $d(T)=d$: at each $p\mid d$ the top digit of $d$ must lie in $T$ with $p-1$ possible values, and each of the $v_p(d)-1$ lower digits is either absent or takes one of $p-1$ values. This gives $\prod_{p\mid d}(p-1)p^{v_p(d)-1}=\varphi(d)$. Summing over $d\in M$ gives $D=\dim W$ independent elements of $W$. ∎

**Stored indicators.** For each anchored label $(T,c)$ with $d=d(T)$, let $I_{T,c}$ fix $t_T=c$ and set every other digit of $M(d)$ to its default. Since $d\mid M(d)$, $T$ lies inside the digits of $M(d)$. So $I_{T,c}$ is the indicator of a single residue class mod $M(d)$, and $|\mathrm{supp}\,I_{T,c}|=L/M(d)$.

**Lemma 5 (unit-triangular expansion; proved).** The stored indicators form a basis of $W$.

*Proof.* Let $E$ be the digits of $M(d)$ outside $T$. Use $\mathbf 1[x_e=p-1]=1-\sum_{c'\ne p-1}\mathbf 1[x_e=c']$ for each $e\in E$ and expand the product:
$$I_{T,c}=\sum_{S\subseteq E}(-1)^{|S|}\sum_{c'_S\ \text{non-default}}A_{T\cup S,(c,c'_S)}.$$
Each term is anchored on a superset $T\cup S$ inside the digits of $M(d)$. So $d(T\cup S)$ divides $M(d)$, and it lies in $M$ because $M$ is divisor-closed. The term $S=\emptyset$ is $A_{T,c}$ with coefficient $1$, and every other term has a strictly larger coordinate set. Order the labels by decreasing $|T|$. The matrix from anchored to stored indicators is then unit triangular, with integer entries. ∎

Use the $D$ stored indicators as the rows of $\mathrm{Enc}$. By Lemma 5 the row space is $W$, so a linear decoder exists (Lemma 2 in reverse), and each individual $K_m$ has a rational decoder. Real mixtures use real coefficients. The mean writes are $\frac1L\sum_{d\in M}\varphi(d)\,L/M(d)$, which is the bound of Theorem 4.

*Example.* $M=\lbrace 1,2,3\rbrace $, $L=6$, $D=4$. The rows are $\mathbf 1[t\equiv2\ (3)]$ for $d=1$, $\mathbf 1[t\equiv0\ (2)]$ for $d=2$, and $\mathbf 1[t\equiv0\ (3)]$, $\mathbf 1[t\equiv1\ (3)]$ for $d=3$. Their supports are $2,3,2,2$, so the mean is $9/6=3/2$.

### 3.3 Lower bound

**Lemma 6 (grid support; proved).** Let $X=\prod_{c\in C}X_c$ be a finite grid and $g=\sum_kg_k$, where $g_k$ depends only on the coordinates in $S_k$ and $\prod_{c\in S_k}|X_c|\le A$. If $g\ne0$, then $|\mathrm{supp}\,g|\ge|X|/A$.

*Proof.* Induction on $|C|$. If $C$ is empty, $g$ is a nonzero constant and $A\ge1$. Otherwise pick a coordinate $c$ and write $g_\alpha=g(\alpha,\cdot)$ on $X'=\prod_{c'\ne c}X_{c'}$. Each $g_\alpha$ is a sum of terms on $X'$ of size at most $A$, because fixing $x_c$ only shrinks a term.
- If every $g_\alpha$ is nonzero, induction gives $|\mathrm{supp}\,g_\alpha|\ge|X'|/A$ for each of the $|X_c|$ values, so $|\mathrm{supp}\,g|\ge|X|/A$.
- If some $g_{\alpha_0}=0$, then $g_\beta=g_\beta-g_{\alpha_0}$ for every $\beta$. In this difference the terms that do not involve $c$ cancel. The remaining terms involve $c$, so on $X'$ they have size at most $A/|X_c|$. Since $g\ne0$, some $g_\beta$ is nonzero, and induction gives $|\mathrm{supp}\,g_\beta|\ge|X'||X_c|/A=|X|/A$. ∎

**Lemma 7 (primitive projection forces support; proved).** Let $f\in W$ and $d\in M$. If the orthogonal projection of $f$ onto $U_d$ is nonzero, then $|\mathrm{supp}\,f|\ge L/M(d)$.

*Proof.* Let $\mathcal H_d=\lbrace (p,v_p(d)-1):p\mid d\rbrace $ be the top digits of $d$, and let $Y$ be the grid of all other coordinates, so $|Y|=L/\mathrm{rad}(d)$. For $y\in Y$, the fibre $\lbrace (y,z):z\in\prod_{p\mid d}\mathbb Z/p\rbrace $ varies only the top digits of $d$.

*Step 1: a zero-sum test that sees $U_d$.* Suppose that, for every $y$, the restriction $f(y,\cdot)$ is orthogonal to every tensor product $w=\bigotimes_{p\mid d}w_p$ of zero-sum vectors. The orthogonal complement of these tensors is the sum, over $p\mid d$, of functions that do not depend on $z_p$. So $f=\sum_{p\mid d}F_p$, where $F_p$ does not depend on the digit $(p,v_p(d)-1)$. By the computation in Lemma 3 (with $u_p$ built from $p^{v_p(d)}\Vert d$), every character $\chi$ of exact order $d$ sums to $0$ along that digit, so $\langle F_p,\chi\rangle=0$. Hence $f$ has zero projection onto $U_d$. By contraposition, under our hypothesis there is a zero-sum tensor $w$ for which
$$g(y)=\sum_zw(z)\,f(y,z)$$
is not identically zero.

*Step 2: only multiples of $d$ survive.* Write $f=\sum_{m\in M}f_m$ with $f_m\in V_m$. If $d\nmid m$, some $p\mid d$ has $v_p(m)<v_p(d)$, so $f_m$ does not depend on the digit $(p,v_p(d)-1)$, and the zero sum of $w_p$ removes it from $g$. If $d\mid m$, the contribution of $f_m$ to $g$ depends only on the digits of $m$ outside $\mathcal H_d$, a set of size $m/\mathrm{rad}(d)\le M(d)/\mathrm{rad}(d)$.

*Step 3: count fibres.* Lemma 6 on $Y$ with $A=M(d)/\mathrm{rad}(d)$ gives $|\mathrm{supp}\,g|\ge L/M(d)$. Each $y$ with $g(y)\ne0$ has a fibre that meets $\mathrm{supp}\,f$, and different $y$ give disjoint fibres. ∎

For $d=1$ the set $\mathcal H_1$ is empty, $g=f$, and the bound is $L/\max M$.

**Proof of Theorem 4 (lower bound).** By Lemma 2 the rows $r_1,\dots,r_D$ of $\mathrm{Enc}$ form a basis of $W$. Write them in a basis of $W$ adapted to $\bigoplus_{d\in M}U_d$, with $\varphi(d)$ columns for each $d$. The resulting $D\times D$ matrix is invertible. A nonzero determinant has a nonzero term in its Leibniz expansion, which gives a bijection between rows and columns with nonzero entries. So each $d$ is matched with $\varphi(d)$ rows whose projections onto $U_d$ are nonzero. By Lemma 7, $\sum_k|\mathrm{supp}\,r_k|\ge\sum_{d\in M}\varphi(d)\,L/M(d)$. Dividing by $L$ gives the bound, and Section 3.2 attains it. ∎

### 3.4 Exact mean writes

| Bank $M$ | $D$ | $L$ | Theorem 4 | Proposition 2 (orders separate) |
|---|---|---|---|---|
| $\lbrace 1,2\rbrace $ | 2 | 2 | $1$ | $2$ |
| $\lbrace 1,2,3\rbrace $ | 4 | 6 | $3/2$ | $10/3$ |
| $\lbrace 1,2,3,4\rbrace $ | 6 | 12 | $5/3$ | $13/3$ |
| $\lbrace 1,2,3,4,6\rbrace $ | 8 | 12 | $3/2$ | $17/3$ |
| divisors of $12$ | 12 | 12 | $1$ | $7$ |
| $\lbrace 1,\dots,16\rbrace $ | 80 | 720720 | $12391/2002\approx6.19$ | $68347/3003$ |

When $M$ is the set of all divisors of $L$, $M(d)=L$ for every $d$ and the value is $\sum_{d\mid L}\varphi(d)/L=1$: the one-hot code of $t\bmod L$. Since $\varphi(d)\le M(d)$, the value is at most $|M|$ in general.

## 4. Relation to other parts of the project

- **T7 (`docs/MATH.md` §5).** T7 folds the bias into $D$ real cosine and sine features per position. That is a width-$D$ encoder whose entries are almost all nonzero. Lemma 2 says that width $D$ is the least possible for linear decoding. Theorem 4 says that, at the same width, a divisor-closed bank can use far fewer nonzero entries.
- **T9 (`docs/MATH.md` §4).** T9 studies the same unnormalized readout as a statistical estimator. This note only asks what an exact online state must hold. T9b.1 shows that the comb $D_P$ is expressible exactly when every divisor of $P$ is in the bank; divisor-closure plays a similar role here.
- **Streaming counts (`research/evidence_readout/2026-12-12/STREAMING.md`).** The existing streaming head keeps integer bins $H(d,r,v)$ for each retained divisor, which is width $\sum d$ per class and one write per divisor. Theorem 1 gives the floor that any exact method must meet. The stored indicators of Section 3.2 are also integer bins: classes mod $M(d)$ with default digits. These are counts of state entries and writes, not time measurements.
- **Integer structure (`SMITH.md`, this directory).** `SMITH.md` gives the Smith normal form of the stacked integer map from histograms to all $c_m$ answers, and from it the exact memory for answers mod $q$ with unbounded counts. Its rank $\sum_m\varphi(m)$ is the $D$ of this note. Here the counts are bounded by $N$ and answers are real, so Theorem 1 counts distinguishable histories instead of image size mod $q$. Our optimal encoder also has an integer decoder for the unnormalized answers $c_m$ (Proposition 5).

**Proposition 5 (integer decoding; proved).** For a divisor-closed bank, the stored indicators form a $\mathbb Z$-basis of $W\cap\mathbb Z^L$. Hence every answer $\sum_jc_m(s-t_j)$ is an integer combination of the counters. With $T$ the stacked integer matrix of `SMITH.md`, $T=\mathrm{Dec}\cdot\mathrm{Enc}$ with $\mathrm{Dec}$ integer, and the nonzero Smith invariants of $T$ are those of $\mathrm{Dec}$.

*Proof.* On one digit, $\lbrace 1,\mathbf 1[x=0],\dots,\mathbf 1[x=p-2]\rbrace $ is a basis of $\mathbb Z^p$, because $e_{p-1}=1-\sum_{c<p-1}e_c$. So the tensor products form a $\mathbb Z$-basis of $\mathbb Z^L$. An integer vector of $W$ has integer coordinates in this basis, and they vanish outside the anchored indicators with $d(T)\in M$, since those already span $W$. So the anchored indicators are a $\mathbb Z$-basis of $W\cap\mathbb Z^L$. Lemma 5 is unit triangular over $\mathbb Z$, so the stored indicators are one too. Each row $c_m(s-\cdot)$ of $T$ is an integer vector in $W$, which gives an integer $\mathrm{Dec}$. Finally, the rows of $\mathrm{Enc}$ are a basis of a saturated lattice, so $\mathrm{Enc}$ extends to a unimodular matrix $U$, and $T=[\mathrm{Dec}\ 0]\,U$. ∎

The normalized answers use $K_m=c_m/\varphi(m)$, so their decoder has the denominators $\varphi(m)$.
- **Normalized attention.** Softmax divides by the total weight. By T8a in `docs/MATH.md`, the normalized average cannot see the total count. Theorem 1 relies on that count: histories that differ only in multiplicity must be separated. So these bounds are about unnormalized evidence sums. They say nothing about the state that a softmax head needs.

## 5. Caveats and open questions

1. **Linear decoding.** Lemma 2 and Theorems 3 and 4 assume a linear decoder. Theorem 1 and Corollary 1.1 do not.
2. **Exact width $D$.** Wider encoders can write less. The one-hot code of $t\bmod L$ has width $L$ and one write for every bank. Theorem 4 compares encoders of width exactly $D$ only.
3. **Uniform residues.** The mean is taken over $t$ uniform in $\mathbb Z/L$. For other position distributions, the optimal choice of default digits can change. The worst case over positions is not studied.
4. **Repeated positions.** Theorem 1 uses many tokens at the same $D$ positions. With strictly increasing positions $t_j=j$, the set of reachable histories is smaller, and the bound is not proved for that case.
5. **Divisor-closure is needed.** Take $M=\lbrace 2,3\rbrace $, $L=6$, $D=3$, so $W=U_2\oplus U_3$. Write $f=a(-1)^t+g(t\bmod3)$ with $\sum g=0$. The values at $t$ and $t+3$ are $g_r\pm a$, so if $a\ne0$ each of the three pairs has a nonzero value. Support exactly $3$ would need $g_r=\pm a$ for all three $r$, and three terms $\pm a$ cannot sum to $0$. If $a=0$, $f$ has support at least $2\cdot2=4$. So every nonzero $f\in W$ has support at least $4$, and the mean writes are at least $2$. The rows $(1,-1,0)$ and $(0,1,-1)$ (as functions of $t\bmod3$) and $(-1)^t+(1,-1,0)$, which is $(2,-2,1,0,0,-1)$ on $t=0,\dots,5$, attain $2$. The formula of Theorem 4 would give $\tfrac12+\tfrac23=\tfrac76<2$, so it fails here. Proposition 2 gives $1+\tfrac43=\tfrac73>2$, so order separation is not optimal for this bank. The optimum for general banks that are not divisor-closed is **open**.
