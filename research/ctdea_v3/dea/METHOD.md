# Quantifying exposure support at a fixed peer budget

Let $D_{tj}=\widehat\beta_{tj}-\widehat\beta_{t0}$ be estimated relative daily beta to the selected external anchor, and $W_B$ be the V1 simplex paths whose successive half-L1 benchmark-identity motion is at most $B$. The retrospective image $K_B=\{(\sum_jD_{tj}w_{tj})_{t=1}^T:w\in W_B\}$ is compact and convex. It is **not** a tradable rule: computing it for a whole episode uses a sequence of exposures estimated at successive dates. Prospective results in this study use separate fixed-origin allocations.

## Reporting rule

First test $0\in K_B$. If it is not, exact exposure match is infeasible and radius/margin are missing for this target and episode. When feasible, report the signed directional gap $M_B$ as a descriptive outcome and the estimated centered sup-ball radius

$$
r_B=\max\{r\ge0:[-r,r]^T\subseteq K_B\}.
$$

Zero is a legitimate boundary radius, not missingness. For each signed corner $s\in\{-1,1\}^T$, maximize $\alpha\ge0$ subject to $\alpha s\in K_B$. The minimum of these radial programs equals $r_B$: convexity gives the whole box once it contains every corner, and origin feasibility gives every smaller radial point. This needs $2^T$ LPs; at $T=3$ only eight. Bank-style unit-invariance does not make $\epsilon=0.005$ a representation-free threshold. This scale is explicitly **daily multiplicative beta** to a named anchor. Each dataset is compared at fixed definition and units.

If exact paths exist for both the 126-day and 63-day estimates, write $d=\max_{tj}|D_{tj}-D'_{tj}|$, $a=\max_{tj}|G_{tj}|$ for this same observed episode and $r=\min(r_B,r_B')$. Where $r>0$, V2's sharp bound $c=2ad/(r+d)$ certainly covers the **observed** gain change at this alternative exposure estimate. If $r_B>d$, the one-image bound $2ad/r_B$ also applies; use either verified certificate, not an extrapolated statistical interval. If $|M_B|\le c$ the sign is not certified by this bound (the literal lagged estimate's sign may nevertheless persist). If $|M_B|>c$ the sign is certified for this perturbation and the stated interior radius. Counts do not imply confidence levels. Certifying all latent exposures would require a validated confidence/uncertainty set, not just comparing two fitted lookbacks.

## Faster exact check with precisely two peers

At date $t$, let $c_t=D_{t1}-D_{t2}$, and let $x_t$ denote the benchmark weight on the first peer. For $c_t\ne0$, the weight needed to attain an exposure $\eta_t$ is uniquely $x_t=(\eta_t-D_{t2})/c_t$. Thus at given trial radius $r$, admissible weights over the candidate exposure box vary independently over two-ended intervals
$$
x_t^0\;-\;\frac r{|c_t|}\ \le x_t\le\ x_t^0\;+\;\frac r{|c_t|},
\qquad x_t^0=-D_{t2}/c_t.
$$
(The center here is zero exposure.) First cap $r$ by the smallest distance to either endpoint of the datewise exposure hull. The box passes iff the maximum of $\sum_{t\ge2}|x_t-x_{t-1}|$ over these weight intervals is no larger than $B$. It is a convex function maximized over a box, hence some vertex attains its maximum. At each date label the low/high interval endpoint $x_t^-$ or $x_t^+$. The maximal cost conditional on the current endpoint obeys
$$
v_t^b=\max_{p\in\{-,+\}} \left\{v_{t-1}^p+|x_{t-1}^p-x_t^b|\right\},
\qquad v_1^b=0.
$$
One transition costs constant work, so checking a radius costs $O(T)$, and monotone bisection brackets the desired radius to tolerance $\tau$ in $O(T\log(1+r_{\rm box}/\tau))$. This relies on **two peers only**, not two optimizer-selected active peers in a larger universe. It uses standard path dynamic programming, not a claim of new computation. If $c_t=0$, any nonzero constant exposure makes the center infeasible; an identically zero coordinate rules out positive radius. For origin feasibility, unset weight coordinates on zero-exposure dates can be interpolated between the forced coordinates without adding movement. The independent check computes these cases separately from the LP. Agreement of separate solvers is a software check, not evidence for accurate betas.

**Sparse cohort warning.** If $B=0$, the same weights must be used for all dates. The image's affine dimension is at most $n_{\rm peers}-1$, so with two peers and $T=3$ a positive radius is mathematically impossible. This is a design limitation, not a market finding. Even for $B>0$, each date's matching convex hull being nonempty does not imply a globally feasible path. Report unconditional episode counts and not just favorable interior episodes.

## Forward comparison

The five rule variants read only the trailing 126 rows to choose weights. Each uses its own previous weights and decrements its remaining fixed episode allowance. Before the first allocation previous weights are equal across peers. A failed constrained allocation does not spend budget; it abstains and leaves its previous benchmark state. Next-block observed gaps compare the target's compounded 21-session market-price move with the weighted peer moves (no artificial intra-block rebalancing). For the realized beta comparison, derive the daily return of this drifted peer buy-and-hold mix and compare its 21-point fitted beta with the target's. Realized absolute beta gaps can be noisy due to short estimation windows; they are not latent exposures. Neither uncertainty in latent loadings nor stable 21-day tracking error is implied by fitting twice. The reported comparison is descriptive across overlapping *training* windows and correlated funds, without iid p-values.

Lagged conditional fund evaluation has a literature antecedent ([Ferson and Schadt, 1996](https://doi.org/10.1111/j.1540-6261.1996.tb02690.x)); using an observable proxy does not identify a true market factor ([Roll, 1977](https://doi.org/10.1016/0304-405X(77)90009-5)). See V2 prior art for robust benchmarks, quantitative optimization stability and optimal recovery. This stage tests support restrictions and methodology on a limited named panel; it establishes neither a new statistical estimator nor fund-manager skill.
