# What can two aggregation horizons identify?

**A conditional identification exercise, not a new model-free cointegration test.** Symbols below refer to population moments unless marked with a hat. [Computations](core.py) use log price indices and sessions, not portfolio returns. The scope of the literature comparison is in the [independent audit](../audit/).

## 1. Three questions with different answers

Let $x_t\in\mathbb R^p$ denote log prices and $r_t=\Delta x_t$. Write $e=\mathbf 1/\sqrt p$, $P=I-ee^\top$, and assume positive finite total variance at the horizons considered.

$$
C_h=h^{-1}\operatorname{Var}(x_t-x_{t-h}),\quad
\Psi_h=1-\frac{\lambda_1(C_h)}{\operatorname{tr}C_h},\quad
Q_h=\frac{\operatorname{tr}(P C_h)}{\operatorname{tr}C_h}.
$$

Eigenvalues are in descending order. These are **variance shares**. They are invariant to rebasing individual index levels by positive constants and to deterministic linear drift in logs. They are not invariant to arbitrary changes in relative volatility. We do not standardize each index separately.

**Shape.** For any unit direction $v$, the variance lost projecting on $v$ is $\operatorname{tr}C_h-v^\top C_hv$. Maximizing the captured variance gives the largest eigenvalue. Therefore $0\le\Psi_h\le Q_h\le1$, where $\Psi$ permits any one direction and $Q$ forces equal loadings. With orthonormal eigenvectors $v_i$ and trace $T$,

$$
Q_h-\Psi_h=\sum_{i\ge2}\frac{\lambda_1-\lambda_i}{T}(v_i^\top e)^2.
$$

The gap can widen even while one direction explains more. For zero-mean normalized increments $z$, $\sum_{i<j}(z_i-z_j)^2=p z^\top P z$. Thus the mean across unordered pairs of variance per session of the $h$-session log spread change is $2TQ_h/(p-1)$. A smaller *share* does not ensure smaller *absolute* spread variance, and dividing by $h$ matters.

**Permanence.** For weakly stationary $r$ with absolutely summable autocovariances $\Gamma_k=\operatorname{Cov}(r_t,r_{t-k})$, summing all same- and cross-time terms gives

$$
C_h=\Gamma_0+\sum_{k=1}^{h-1}(1-k/h)(\Gamma_k+\Gamma_k^\top)
\longrightarrow \Omega=\sum_{k=-\infty}^{\infty}\Gamma_k .
$$

The limit follows by dominated convergence. It is a long-run covariance, not by itself a proof of an integrated process. For instance differenced stationary series can have $\Omega=0$. The signed combination $2C_{2h}-C_h$ weights lags through $h$ by one, and lags between $h$ and $2h$ by $2-k/h$. This is the familiar flat-top / zero-bias lugsail Bartlett construction at the population level. Our separately centered overlapping-window estimates differ at the boundaries from a lag-window estimator. The combination can be indefinite, so **never** interpret its unconstrained negative eigenvalues as negative risk or truncate them to manufacture a rank estimate. See [Vats & Flegal](https://arxiv.org/abs/1809.04541).

**Stochastic trends and relative prices.** Specialize to

$$
x_t=c+\mu t+W_t+u_t,\qquad
W_t=\sum_{j=1}^t \eta_j,\quad \operatorname{Var}(\eta_j)=B\succeq0.
$$

Innovations are centered iid; $u_t$ is covariance-stationary with finite second moments, independent of the entire innovation sequence. For a stationary process with nondecaying but bounded autocovariances the following still holds:

$$
C_h=B+\frac{2K_0-K_h-K_h^\top}{h}\longrightarrow B,\qquad K_h=\operatorname{Cov}(u_t,u_{t-h}).
$$

Indeed the extra variance matrix is PSD and its operator norm at most $4\|K_0\|/h$ by scalar Cauchy–Schwarz on every unit direction. In this model, the number of linearly independent permanent covariance directions is $\operatorname{rank} B$. For a contrast $a$, $\operatorname{Var}(a^\top x_t)=t a^\top Ba + a^\top K_0 a$. Thus the detrended contrast is stationary exactly for $a\in\ker B$: in the zero-variance case $a^\top\eta_t=0$ almost surely. Remove the qualification “detrended” only when $a^\top\mu=0$.

For $B\ne0$, $\Psi_h\to0$ iff $B$ has rank one; $Q_h\to0$ iff $B=\alpha ee^\top$ for some $\alpha>0$ (PSD implies that zero projected trace annihilates all orthogonal directions). Equal drifts are additionally necessary for stationarity of every raw log price ratio. Even stationary log spreads need not converge to zero. If $B=bb^\top$ and $b$ has unequal positive coordinates, there is one permanent direction but a unit spread between different loadings has unbounded variance. Conversely $B=\mathbf1\mathbf1^\top+\epsilon I$ has $p$ permanent directions for any $\epsilon>0$ although each pair has innovation correlation $1/(1+\epsilon)$.

This separates aggregate co-movement, cointegration, and equal-loading relative stability in the tradition of [Stock & Watson](https://swh.princeton.edu/~mwatson/papers/Stock_Watson_JASA_1988.pdf) and [Johansen](https://www.sciencedirect.com/science/article/pii/0165188988900413). A finite horizon is not the infinite-horizon limit; below, even **exact** moments may leave rank unresolved.

## 2. Sharp two-moment identification under restricted transitory dynamics

**Maintained class.** In addition to the preceding model, $u_t$ is a finite sum of independent stationary vector AR(1) layers. Each layer has a scalar autoregression coefficient $\rho$ common to all its coordinates, $0\le\rho\le R<1$ with $R>0$, and can have any contemporaneous PSD covariance. The number of layers is unrestricted. Let $A_\rho=\operatorname{Var}(\Delta u_{\rho,t})=2(1-\rho)K_{\rho,0}$. For $h\ge2$,

$$
C_1=B+\sum_\rho A_\rho,\quad C_h=B+\sum_\rho g_h(\rho)A_\rho,\qquad
g_h(\rho)=\frac{1+\rho+\cdots+\rho^{h-1}}{h}.
$$

This follows by using $K_{\rho,h}=\rho^h K_{\rho,0}$. This assumption rules out negative persistence, nonscalar dynamics inside a layer, serial correlation of permanent shocks, correlated permanent and transitory shocks and breaks. The class is falsifiable; it is not a default description of the data.

### Proposition 1. Sharp set, including singular moments

Let $a=1/h$, $b=g_h(R)$, $D=C_1-C_h$, $L=C_1-D/(1-b)$ and $U=C_1-D/(1-a)$. Under this class the identified set given **only** $C_1,C_h$ is

$$
\mathcal B=\{B:\ B\succeq0,\ L\preceq B\preceq U\}.
$$

It is nonempty iff $D\succeq0$ and $U\succeq0$.

**Proof.** Since $g_h$ increases from $a$ to $b$ on the closed interval, we require $a(C_1-B)\preceq C_h-B\preceq b(C_1-B)$, which rearranges to the displayed inequalities. Conversely, for any such $B$, put

$$
A_0=\frac{b(C_1-B)-(C_h-B)}{b-a},\qquad
A_R=\frac{(C_h-B)-a(C_1-B)}{b-a}.
$$

Both are PSD; they reconstruct both moments exactly. Each can be implemented using stationary initialization and iid Gaussian innovations of covariance $(1+\rho)A_\rho/2$ because the resulting stationary variance is $A_\rho/[2(1-\rho)]$. Choose independent Gaussian walk innovations of covariance $B$. Finally $U-L$ is a positive scalar times $D$; when both feasibility conditions hold, $B=U$ works. No simultaneous diagonalization assumption is needed. □

This is a first-order matricial Hausdorff moment constraint, not a new moment cone. See [Fritzsche, Kirstein & Mädler](https://arxiv.org/abs/1701.04246). The two endpoints reproduce the specified *two* covariances; they need not reproduce a third, let alone all lags.

### Proposition 2. Least permanent dimension and fixed-direction feasibility

When feasible, $\min_{B\in\mathcal B}\operatorname{rank} B=n_+(L)$, the number of strictly positive eigenvalues of $L$, and the maximum is $\operatorname{rank} U$.

**Proof.** Every feasible $B$ is strictly positive on the positive spectral subspace of $L$, giving the lower bound. For positive definite $U$, set $Z=U^{-1/2}LU^{-1/2}\preceq I$ and $B=U^{1/2}Z_+U^{1/2}$, where $Z_+$ retains just the positive part in its own eigenbasis. Then $Z\preceq Z_+\preceq I$, and congruence preserves inertia. For singular $U$, apply the construction using $U+\epsilon I$ and unchanged $L$. For $\epsilon\downarrow0$, compactness gives a converging subsequence; PSD and the two order conditions pass to the limit, as does rank at most $n_+(L)$ since the relevant minors vanish. The lower bound then forces equality. Finally $0\preceq B\preceq U$ implies $\ker U\subseteq\ker B$ and $U$ is itself feasible. □

For a **fixed** unit $e$, a positive $B=\alpha ee^\top$ is feasible iff $e\in\operatorname{range}U$ and

$$
\alpha_* ee^\top\succeq L,\qquad \alpha_*=(e^\top U^\dagger e)^{-1}.
$$

Indeed, on the range of $U$, whitening turns $\alpha ee^\top\preceq U$ into $\alpha\|U^{\dagger/2}e\|^2\le1$; outside the range no positive $\alpha$ works. The largest permissible $\alpha$ is the easiest to satisfy the lower inequality. The shorting coefficient is known, e.g. [Busch & Gudder, Theorem 4](https://arxiv.org/pdf/1303.6589#page=6). **Minimum rank zero is not evidence for one trend.**

**Exact ambiguity example.** Let $h=2$, $R=0.8$, $C_1=I_p$, $C_2=0.8I_p$ with $p\ge2$. Then $L=-I_p$ and $U=0.6I_p$. Zero, a positive equal-loading rank-one matrix $0.5ee^\top$, and $0.5I_p$ all fit exactly. Thus even an oracle for the two moments need not identify the number of trends. In contrast if $C_h=C_1\ne0$, the only possibility in this class is $B=C_1$. The mechanism is doing real identifying work.

### Proposition 3. Necessary sample-repair budgets

Suppose coherent population matrices lie within **operator** distance $\delta$ of each sample matrix. Define $\kappa(c)=(1+c)/(1-c)$. The triangle inequality gives $\|\widehat D-D\|\le2\delta$, $\|\widehat U-U\|\le\kappa(a)\delta$, $\|\widehat L-L\|\le\kappa(b)\delta$. By the eigenvalue perturbation bound, feasibility therefore requires

$$
\delta\ge d_0=\max\{0,-\lambda_{\min}(\widehat D)/2,-\lambda_{\min}(\widehat U)/\kappa(a)\}.
$$

For permanent rank at most one a further necessary lower bound is $d_1=\max\{d_0,\lambda_2(\widehat L)/\kappa(b)\}$. For the fixed equal direction require $d_e=\max\{d_1,\lambda_{\max}(P\widehat L P)/\kappa(b)\}$, since $P B P=0$ forces $P L P\preceq0$. More generally any feasible rank is at least the number of eigenvalues of $\widehat L$ strictly exceeding $\kappa(b)\delta$.

These are **necessary, not claimed sharp**, deterministic lower bounds, reported divided by $\operatorname{tr}\widehat C_1$. No stochastic calibration is implied. A negative minimum eigenvalue in a sample does not amount to statistical model rejection. As $R\uparrow1$, $b\uparrow1$ and $\kappa(b)$ diverges, warning against extrapolating from weak mean reversion. In code, feasibility and inertia use tolerance $10^{-10}\operatorname{tr}\widehat C_1$; the range test uses $10^{-8}$ in Euclidean norm. The exact proofs do not rely on these tolerances.

## 3. An exactly additive diagnostic for the common denominator

At the same $n$ endpoints construct $X_j$ as the matrix of daily returns at offset $j=0,\ldots,h-1$ from each window start, centered separately by column and offset. Let $\widehat C_1=X_{h-1}^\top X_{h-1}/n$. The within-window sum at each endpoint is centered because the offsets are centered. Define

$$
A_0=\frac1{hn}\sum_j X_j^\top X_j-\widehat C_1,\quad
A_k=\frac1{hn}\sum_{j=0}^{h-1-k}(X_j^\top X_{j+k}+X_{j+k}^\top X_j).
$$

Here $A_k$ are accounting terms, not the AR layers above. Expanding the centered outer product yields $\widehat C_h-\widehat C_1=\sum_{k=0}^{h-1} A_k$. Subtracting the two trace ratios exactly,

$$
\widehat Q_h-\widehat Q_1=
\sum_{k=0}^{h-1}\frac{\operatorname{tr}(P A_k)-\widehat Q_1\operatorname{tr}A_k}
{\operatorname{tr}\widehat C_h}.
$$

Term zero captures offset reweighting and centering; the rest capture sample cross-time covariance terms. Sign and magnitude can be driven by changes in the denominator. Individual terms are neither causal effects nor signals. No lag was selected or separately tested.
