# V2: What can a stable dynamic fund benchmark identify?

**Status: deterministic theory and synthetic stress tests only.** This is a methodological follow-up to the V1 path diagnostic, not a new fund ranking, a forecast, a test on the six V1 ETFs, or evidence that a permanent A-share trend exists. The same data can encode several different latent performance margins. We first separate those interpretations, then quantify their unavoidable disagreement. Priority for the worked finite-family formulas is unresolved; the general tools of optimal recovery, adjustable robust optimization and Lipschitz extension are established.

## 1. Domain, timing and reporting axioms

Let $t=1,\ldots,T$, $j=1,\ldots,n$ index dates and *other* peers. The evaluated fund is excluded. All returns are same-horizon simple gains in the same units, with a common input normalized to one. The feasible paths are $W_B=\{w_t\in\Delta_n : \sum_{t>1}\frac12\|w_t-w_{t-1}\|_1\le B\}$. Fix the common peer set, allowable $B\ge0$, exposures and uncertainty design without using the evaluated outcomes if the application is prospective. The weights optimizing a realized path can use all realized dates. An information condition on estimated loadings is not a nonanticipativity condition on the path. The TV constraint measures benchmark identity motion, not cash rebalancing after drift.

The following are separate modeling and reporting commitments, not axioms of revealed investor preference:

1. **Convex peers and uniform improvement.** In a latent return-gap panel $G$, use $U_B(G)=\max_{w\in W_B}\min_t G_tw_t$. A signed basis-point floor is not a ratio; zero is not an NA. VRS and full investment follow from the simplex. Adding cash, leverage, nonlinear risk or fund-specific fee terms changes the problem. This is a descriptive benchmark, not alpha or realized investment utility.
2. **Coherent factor information.** Observed gap panel $Y$ obeys $Y_{tj}=G_{tj}+D_{tj}^\top f_t$, where $D_{tj}$ is peer minus target exposure and $f=(f_1,\ldots,f_T)$ lies in a supplied nonempty compact set $\mathcal F$. Do not replace a joint temporal restriction with separate bands unless intended; no claim that an arbitrary supplied set covers real shocks. We assume convexity when needed and flag it. Observing $f$ itself collapses the decomposition ambiguity. Exposures and return gaps must be in compatible units and horizons.
3. **Representation neutrality.** Nonsingular basis changes for $D$ must transform $f$ and $\mathcal F$ contragrediently; only $D_{tj}^\top f_t$ matters. Likewise $(Y,\mathcal F)$ and $(Y+Dh,\mathcal F+h)$ describe the same latent panels and must get the same answer. Altering $Y$ while keeping a restricted $\mathcal F$ fixed need not be representation-equivalent. This distinction is essential: the latter change is a genuine perturbation, not automatically a symmetry. If all $D$ vanish with no other noise, recover $U_B(Y)$.
4. **Honest recovery.** Report all latent margins consistent with the observations and design; if one number is necessary it minimizes the worst absolute error. Neither point nor interval is a probability statement.
5. **Declared stability.** If the evaluator promises limits on changing its reported point across exposure-error or bounded-shock perturbations, express them as explicit constraints. A smooth point may cost additional recovery accuracy. Do not claim both exact finite neutrality and continuity merely because the LP is solved to numerical tolerance.

For each known $D$, write $(Df)_{tj}=D_{tj}^{\top}f_t$. Nonnegative weights summing to one imply that $U_B$ is monotone in every entry and 1-Lipschitz in the maximum absolute entry distance, for any fixed $B$. Date-specific shifts common to all peers and the target cancel before constructing $Y$ or $G$. Return-unit scaling multiplies the scores and any recovery tolerances by the same factor. Heterogeneous period scaling changes the chosen direction.

## 2. Point and interval optimality, with exposure errors

Let $\ell=\min_{f\in\mathcal F}U_B(Y-Df)$ and $u=\max_{f\in\mathcal F}U_B(Y-Df)$. Continuity and compactness attain both endpoints. With connected $\mathcal F$ the complete identified set is $[\ell,u]$ by the intermediate value property; otherwise the interval is the sharp hull and can contain unattainable points. The unique absolute-error minimax point is $(u+\ell)/2$ with radius $(u-\ell)/2$: the adversary uses one of the two attained endpoints. In fact the loss of any point $z$ is exactly $\frac{u-\ell}{2}+|z-\frac{u+\ell}{2}|$. This is ordinary scalar optimal recovery, used on a specific latent finance functional. A strict positive conclusion is justified uniformly only when $\ell>0$.

A simple separately auditable measurement model is $Y=G+\widehat Df+Ef+e$, with $|e_{tj}|\le\sigma$ and $\|E_{tj}\|_\infty\le\epsilon$, componentwise errors allowed independently across $(t,j)$ given $f$. Then the **sharp** endpoints are

$$
\ell=\min_{f\in\mathcal F} U_B(Y-\widehat D f-\rho(f)\mathbf1^\top),\quad
u=\max_{f\in\mathcal F} U_B(Y-\widehat D f+\rho(f)\mathbf1^\top),\qquad
\rho_t(f)=\sigma+\epsilon\|f_t\|_1 .
$$

The row offsets yield coordinatewise bounds; monotonicity transfers them through $U_B$. For each fixed $f$ attain either whole panel bound by taking the corresponding signs of $e$ and $E_{tj}$ along $\operatorname{sign}(f_t)$. The resulting uncertainty is one coupled factor path plus rowwise error, not an arbitrary uniform shock radius. If errors share fund/time structure, this need only be an outer bound. If $\sigma$ alone increases by $c$, the endpoints shift by exactly $\mp c$ and the radius increases by $c$. Norm bounds here are stated in a fixed factor coordinate system; rebase the whole error set, not just an entrywise radius.

**No-go for a different estimand: recovering the hard exact-match score under noisy loadings.** Define $M_B(Y,D)=\max_{w\in W_B,\ D_t^\top w_t=0\ \forall t}\min_tY_tw_t$, the V1 score. For any finite $B\ge0$, gain bound $a>0$ and arbitrarily small $\epsilon>0$, even when every true design has a feasible static benchmark, the uniform minimax absolute recovery error for $M_B$ is **$a$** over the class $|Y_{tj}|\le a$, $\|D-\widehat D\|_{\max}\le\epsilon$ (scalar loadings, at least two peers). At the *same* observation take $Y_t=(a,-a)$, $\widehat D_t=0$ in every period and no shock. The choice $D_t=0$ gives $M_B=a$; $D_t=(\epsilon,0)$ forces the second peer and gives $M_B=-a$. The zero report attains the trivial upper bound $a$. If one wants the target strictly interior for every nonzero scalar design, use $(\epsilon,-\eta\epsilon)$, $\eta\downarrow0$; then the bound is sharp as a supremum. Extra peer identities can duplicate the second peer. If zero rank is excluded even for the high score, compare $D_t=(\eta\epsilon,-\epsilon)$ with $(\epsilon,-\eta\epsilon)$ instead. This is a worst-case over a class without a *quantitative* interior margin. It does not imply every fund design is uninformative. It also does not apply to the different latent unmatched target $U_B$, whose finite recovery interval is above.


### Where the hard-match score is continuous: a quantitative condition

For scalar exposure differences define $A_D(w)=(\sum_jD_{tj}w_{tj})_{t=1}^T$. Require both attainable images $A_D(W_B)$ and $A_{D'}(W_B)$ to contain the centered radius-$r$ cube in $\mathbb R^T$, $r>0$. This is an interior condition on *whole paths*, not just positive and negative exposure peers at each date. Assume $|Y_{tj}|\le a$ and $\|D-D'\|_{\max}\le\epsilon$.

**Sharp bound.** Under these conditions,
$$
|M_B(Y,D)-M_B(Y,D')|\le \frac{2a\epsilon}{r+\epsilon}.
$$
If only the first image is certified to contain the radius-$r$ cube, and $\epsilon<r$, then the second contains the radius-$(r-\epsilon)$ cube, giving the (possibly larger) bound $2a\epsilon/r$. Add $\|Y-Y'\|_{\max}$ for simultaneous outcome perturbations at fixed comparability of panels, since gain stability at fixed $D'$ is 1-Lipschitz.

*Proof.* Take an exact maximizing path $w$ for $D$. Its new imbalance $u=A_{D'}(w)$ satisfies $v=\|u\|_\infty\le\epsilon$. If $v=0$, nothing needs repair. Otherwise the radius-$r$ certificate supplies a path in the **same budget set** whose image is $-r u/v$. Mix that path with $w$ using weight $v/(r+v)$ on the compensator. Convexity keeps the combined path within the motion limit; exposure now exactly vanishes. In any period the move sacrifices at most $2a$ times the mixing weight. Reverse the roles for the absolute bound. For the one-image version, translating the linear map by at most $\epsilon$ in every coordinate changes its support in any direction $z$ by at most $\epsilon\|z\|_1$; the support of the new compact convex image therefore dominates that of the radius-$(r-\epsilon)$ cube. Separation implies containment. Apply the two-image bound with this common smaller radius. $\square$

*Attainment.* Use one peer with gains $a$ at every date and a peer for each of the $2^T$ corners of the radius-$r$ cube, all paying $-a$. The high peer's loading path changes from zero to $(\epsilon,\ldots,\epsilon)$; the low peers' loading paths are unchanged. Constant unit paths on the corner peers certify the cube for either design, at any $B$. Initially the high peer alone matches, giving $a$. After perturbation any exact benchmark gives the high peer weight at most $r/(r+\epsilon)$ in every period; mix it at this weight with the all-negative corner to attain the bound at zero motion. This is a worst-case sharp bound over a class allowing sufficiently many peers; it does not require such corners to exist in an actual ETF panel. The support hypothesis is checkable using $2^T$ corner feasibility LPs, not claimed tractable at long horizons.

## 3. Why precommitted robustness changes the estimand

A benchmark **fixed before** knowing which latent panel is compatible yields lower floor

$$
\ell_{\rm fixed}=\max_{w\in W_B}\min_{f\in\mathcal F}\min_t(Y_t-D_t f_t)^\top w_t .
$$

By contrast $\ell$ first computes the best hindsight benchmark for a given latent panel, and then takes the worst compatible panel. This is a worst-case *score*, not a claim that benchmark selection can actually react to unknown future shocks. Always $\ell_{\rm fixed}\le\ell$. The fixed lower depends only on the datewise projections of $\mathcal F$: Nature needs only one binding date for a given path. Thus using a robust LP in place of the identified lower endpoint can conflate two distinct counterfactuals.

**Proposition 1 (exact convexification criterion).** Assume $\mathcal F$ compact and convex. For $q\in\Delta_T$, put $z_t=q_tf_t$ and let $V$ be all such $(q,z)$ with $f\in\mathcal F$. Set

$$
H(q,z) = \max_{w\in W_B}\sum_t (q_tY_t-D_t z_t)^\top w_t .
$$

Then $\ell=\min_{(q,z)\in V} H(q,z)$ while $\ell_{\rm fixed}=\min_{(q,z)\in\operatorname{conv} V}H(q,z)$. Moreover

$$
\operatorname{conv}V=\{(q,z):q\in\Delta_T,\ z_t\in q_t\,\operatorname{pr}_t\mathcal F\ \forall t\}.
$$

Equality holds iff a convexified minimizer belongs to $V$. In particular it holds for product uncertainty, but product uncertainty is sufficient, not necessary.

*Proof.* Fix $f$. Replacing the worst date by a minimum over $q$ gives a bilinear game on compact convex $W_B$ and $\Delta_T$; exchange max/min. Minimizing over $f$ gives the first expression. For precommitment, combine $q,f$ before the minimization: at fixed $w$ a linear functional has the same minimum on $V$ as on its convex hull. Now exchange max/min over the compact convex sets. For the hull identity, each convex combination of $(q,z)$ gives a weighted average in each convex projection, weighted by the corresponding $q_t$. Conversely each ordinate $(q,z)$ of the displayed set is a convex combination with coefficients $q_t$ of points with date mass $e_t$ and arbitrary separately attainable projection $f_t=z_t/q_t$ when $q_t>0$. Compactness gives the equality criterion; when $\mathcal F$ is a product, all the required positive-mass projections can hold jointly. $\square$

This is a path-specific lift of existing static/adjustable robust optimization, not an assertion of general priority. For nonconvex $\mathcal F$, replace each projection in the hull identity by its convex hull; $\ell$ can still depend on which paths are attainable. A support-function gap is expected under temporal coupling but is not automatic.

## 4. Main worked result: a complete budget–identification frontier

This constructed family has **no empirical calibration**. It shows both a sharp worst case and an attainable remedy in a tractable model, with no sorting after outcomes. Use $T\ge2$, $T$ distinct peer identities; an optional slack identity has no date-specific advantage. At date $t$ only peer $t$ yields a gain premium $a>0$, giving $G_t w_t = a w_{tt}+s_t$. Here $s_t$ is a scalar factor-adjustment term common to the peers' gaps against the target (not common to the target as well). Let $0\le B\le T-1$, $R\ge0$, and impose the coherent shock set

$$
\mathcal S=\{s\in[-R,R]^T:\sum_{t} s_t=0\}.
$$

These are equally scaled, centered shocks in a stylized horizon; no financial argument here says real common factors obey this zero-sum law. This example does not require the V1 hard match to be feasible. To embed exact feasibility as well, add a zero-exposure peer whose payoff is a fixed $-K<-R$ at each date, with zero exposure relative to the target. Reassigning its weights to an ordinary peer by a fixed mass-preserving map cannot increase TV, and weakly raises every payoff for every scenario. Thus the additional peer does not alter any $U_B$ or $\ell_{\rm fixed}$ in this example.

**Lemma (attained feasibility formula).** For given $s$, threshold $h$ is feasible iff
$$
h\le a+\min_t s_t,\qquad\sum_t(h-s_t)_+\le a(1+B).
$$
The minimum required motion, if each demand is individually feasible, is $\max(0,\sum_t (h-s_t)_+/a-1)$.

*Proof.* Let $l_t=(h-s_t)_+/a$. If a designated date weight exceeds one it is impossible. Otherwise $w_{tt}\ge l_t$. Sum these *distinct coordinate demands*, which can use at most one unit of initial mass plus all positive coordinate increments. This proves necessity. If the sum is at most one, allocate the demands at the start, with unused mass arbitrary. If the sum is above one, pre-fund earliest deadlines greedily with one unit, leaving later shortfalls. After the first shortfall, mass not needed at the current date is on previously serviced identities and is available for transfer; since every current requirement is at most one, transfer exactly that shortfall, respecting previously achieved dates. Total transfer is the sum of shortfalls, attaining the lower bound. The case $B=0$ is included. $\square$

**Proposition 2 (explicit identified and robust floors).** Put $x=a(1+B)/T$ and $m=\lfloor T/2\rfloor$. The optimistic upper endpoint is $u=x$ and the precommitted lower is $\ell_{\rm fixed}=x-R$. The exact lower is
$$
\begin{aligned}
T=2m:\quad &\ell = \min(a-R,\ x,\ 2x-R),\\
T=2m+1:\quad &\ell = \min\!\left(a-R,\ x,\ \frac{Tx-mR}{m+1},\ \frac{Tx-mR}{m}\right).
\end{aligned}
$$

*Proof.* For all $s$, $\sum_t(h-s_t)_+\ge Th$, so $h\le x$. At $s=0$, the lemma attains $x$. For the fixed benchmark, each $s_t$ can separately be $-R$ in the minimum over periods, so its objective is the $s=0$ floor minus $R$. For the lower, $U_B$ is concave in $s$: the hypograph is the projection of linear inequalities in $(s,w,h)$. A minimum over the zero-sum box is attained at a vertex. For $R>0$, at most one coordinate of a vertex can be strictly between $-R$ and $R$ (otherwise perturb two interior coordinates oppositely). Thus all vertices have $m$ coordinates at each extreme, with the lone extra coordinate zero for odd $T$. They are permutations with identical feasibility formulas. For $T=2m$, the positive-part sum at such a point is $\max(0,\,m(h+R),\,Th)$. For odd $T=2m+1$ it is $\max(0,\,m(h+R),\,(m+1)h+mR,\,Th)$. Impose both lemma inequalities and solve the upper bounds on $h$. For $R=0$ use the single zero vertex or either formula. $\square$

**Optimality certificate and failure of monotone intuition.** For even $T$ the radius is exactly
$$
r_{\rm rec}(B)=\tfrac12\max(0,\ R-x,\ x+R-a),
$$
and the gap from precommitment is $\ell-\ell_{\rm fixed}=\min(R,x,a-x)$. One can attain the sharp radius by reporting the midpoint, and cannot shrink it because $s=0$ and a balanced extreme describe the same $Y$ under two latent panels. For even $T$, choosing $B$ as a *design parameter* can make the radius zero iff $R\le a/2$; the zero-radius region is $R\le x\le a-R$ intersected with $a/T\le x\le a$. For $R>a/2$, the least radius is $(R-a/2)/2$ at $x=a/2$, i.e. $B=T/2-1$. This calculation compares different estimands indexed by $B$; it does not improve identification at any one preselected $B$. In the even four-period example $a=1,R=0.6$, the radii at $B=0,1,3$ are $0.175,0.05,0.30$. More switching can help, then hurt, precision about the benchmark score as the target changes. Under $T=2,B=0,R=a/4$, the exact interval is the singleton $\{a/2\}$, but precommitment delivers $a/4$. Same marginal bands, different information.

## 5. Exact accuracy–stability–neutrality frontier on a finite design

This section constructs a sharp reporting bound, not a claimed new extension theorem. It gives meaning to a *local declared* promise of continuity and limited sensitivity, distinct from representation neutrality in §1.

At admissible documentable observations $i$ let $[\ell_i,u_i]$ be their sharp recovery hulls. Use a finite graph: connect vertices differing by a permitted factor-shock step with an edge bound $\delta$ on change in reported score (zero for exact neutrality); for permitted measurement perturbations add edges of cost $L$ times the measured distance (e.g. loading sup norm). A pair with multiple requirements uses the tightest. Only connect actually admissible scenarios. Let $d(i,j)$ be shortest-path distance (infinite if disconnected). Such a score $z$ is precisely 1-Lipschitz for this extended pseudometric; zero-cost components require equality. For all observations and possible truths use worst absolute error.

**Proposition 3 (sharp constrained recovery).** The least worst absolute error is
$$
r^*(L,\delta) = \tfrac12\max_{i,j}\{u_i-\ell_j-d(i,j)\}.
$$
Disconnected pairs do not contribute. A minimax score is the midpoint of the two envelopes
$$
z_i^-=\max_j(u_j-r^*-d(i,j)),\qquad
z_i^+=\min_j(\ell_j+r^*+d(i,j)).
$$

*Proof.* Error at most $r$ requires $u_i-r\le z_i\le\ell_i+r$. Necessity follows by subtracting the upper permitted $z_j$ from the lower permitted $z_i$ and applying the shortest-path constraint; a maximizing ordered pair is a lower-bound certificate. At $r=r^*$ the interval constraints plus triangle inequality imply $z_i^-\le z_i^+$ everywhere. Both envelopes are 1-Lipschitz on each component by the triangle inequality. Each obeys the permitted point interval by its diagonal term and envelope ordering. Their midpoint is therefore a feasible minimizer. This is a McShane–Whitney-type envelope argument with interval observations. $\square$

The distance is shortest over graph-valid paths, not an arbitrary interpolation outside the gain box. A one-step $\delta$ bound is not a global linear-in-shock-norm Lipschitz bound. If gradually decreasing the shock edges to zero collapses node pairs with different identified values, $r^*$ quantifies the exact cost of enforcing that promise. If full information makes every $\ell_i=u_i$, this reduces to scalar uniform Lipschitz approximation. In degenerate cases the minimizer is not unique, unlike the unconstrained one-observation interval midpoint. There is no continuity claim for unseen observations unless one establishes additional coverage and extension assumptions.

## 6. Consequences and falsification gate

- Separate failure to identify the target's realized factor adjustment, failure to recover the **hard matched** score from noisy loadings, and the price of insisting on observational continuity. These are different mathematical objects. A numerical penalty parameter cannot repair nonidentification.
- Proposition 2 is conditional on a constructed shock law and distinct designated peers; a real factor covariance estimate, unequal premiums, shared demand or dated funding constraints may invalidate the closed form. Check joint shock coverage and loading uncertainty on restricted prospective/in-sample protocols before making an empirical claim. The invariant or worst-case decision rule is not necessarily the one that predicts future returns.
- No claim of priority for max-min DEA, interval midpoint, robust max/min ordering, rectangularization, or extension envelopes. For the specific exact dynamic radius and its attainable minimum, see [the collision audit](PRIOR_ART.md), [the computation](recovery.py) and [independent audit](../audit/).
