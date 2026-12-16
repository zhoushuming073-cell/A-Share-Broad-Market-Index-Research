# Dynamic benchmark consistency, not a skill estimator

This note asks a **finite-panel counterfactual**: can one use a comparable convex peer benchmark at every date, improve the target's outcome in every period, and limit how much the benchmark identities change? The data example in [README](README.md) is retrospective. Results below are deterministic; there is no fitted population frontier, causal estimand, signal, risk-adjusted alpha, or return forecast. See [prior art](RELATED.md) before interpreting any mathematical contribution.

## 1. Information, domain and axioms

For a target fund indexed by 0, let $t=1,\ldots,T$ and let $j=1,\ldots,n$ index a common universe of **other** funds. Use the same holding-period length, currency, reinvestment convention and return units within a study. The target is never a peer. Mandate, eligibility, basis, window, direction and the loading map must be fixed using information available *before* the period, $\mathcal F_{t-1}$, in any prospective version. The observed returns $Y_{tj}$ are measurable at $\mathcal F_t$. A retrospective survivor panel is not a prospective universe; dated observations from a later data vintage do not by themselves verify point-in-time availability.

The index branch has to justify any economic interpretation of exposures independently. For example, with a validated common innovation $f_s$ one can estimate a lagged loading from a dated trailing regression of a mandate return on $f_s$. Use only training data to extract factors and choose rank at a given date; otherwise label it an ex-post sensitivity. A leading component of returns does **not** identify a permanent trend. Nonstationary price levels do not enter this cross-sectional LP. The example uses a predetermined common-return proxy and a mandate map, not a conclusion that a permanent factor exists. If no anchor is justified, the no-balance comparator remains a description, not a trend-aware score.

Define return gaps $G_{tj}=Y_{tj}-Y_{t0}$ and the rows $D_{tj}=b_{tj}-b_{t0}$ of a matrix $D_t\in\mathbb R^{n\times k}$ of lagged exposure differences. No positivity restriction on $Y$ or $G$ is required. The framework chooses:

1. **Peer convexity and full investment.** $w_t\in\Delta_n$, the nonnegative unit simplex. This is a VRS envelope with a normalized unit input, economically a fully invested comparison. CRS without that budget changes the question: the zero portfolio can beat negative returns, and an unbounded profitable exposure-neutral ray can make an output problem infinite. With an explicit unit budget the conic formulation restricted to that slice simply returns this simplex.
2. **Exact comparability.** $D_t^\top w_t=0$: balance a non-discretionary attribute by equality, not free disposal. A tolerance relaxation is stated separately. Unavailable peers would require time-specific zero-weight constraints after aligning identities; the implementation instead requires a balanced panel, rejects missing values and does not impute.
3. **Output free disposal and equal direction.** A path supports any improvement up to its weakest period gap. One unit of common improvement is one basis point in every year in the application. This is not a ratio or a normalized [0,1] efficiency.
4. **Benchmark continuity.** Limit identity-weight motion $C(w)=\frac12\sum_{t=2}^T\|w_t-w_{t-1}\|_1$. Constant *weights* are free; their actual portfolio might trade to undo drift. A self-financing portfolio instead starts from drifted weights proportional to $w_{t-1,j}(1+Y_{t-1,j})$ in decimal units. No implementation costs or wealth accounting are claimed here.

The designer fixes the rules; the maximizing benchmark may use **all** outcomes and future exposure constraints. It is a favorable hindsight envelope, never an admissible strategy. Its motion cap does not remove look-ahead. The annual outputs are simple returns on a fresh normalized unit, not compounded across years. No volatility or tail-risk input is claimed; adding one requires computing portfolio risk from joint returns, not averaging standalone volatilities.

## 2. Inverse problems and boundary behavior

Put $K_t=\{w\in\Delta_n:D_t^\top w=0\}$, $K_t(h)=K_t\cap\{w:G_t w\ge h\}$ where $G_t$ is the row of gaps. Consider

$$
M_B(G,D)=\max_{w_t\in K_t,\ C(w)\le B}\ \min_t G_t w_t,\qquad
L(h)=\min_{w_t\in K_t(h)} C(w).
$$

Treat the empty maximum as **NA** (formally $-\infty$ for comparisons only), the empty minimum as $+\infty$. Feasibility is part of the output. $M_B>0$ certifies strict uniform improvement, $M_B=0$ allows a weak tie, and $M_B<0$ denies weak uniform domination. A negative margin does **not** say the target beats every peer in each period. Including the target forces a constant self-path with gap zero, erasing the distinction between negative and zero. At an exposed hull vertex a single matching clone may be the only feasible peer; report this, not a skill interpretation.

**Proposition 1 (inverse and shape).** With finite data and $n\ge1$, $K_t$ is nonempty exactly when the target loading lies in the convex hull of the peers' loadings. Datewise feasibility alone suffices for $B\ge T-1$; at $B=0$ one needs a common point of all the sets. For any $B\ge0$, $M_B\ge h$ iff $L(h)\le B$. On finite feasible domains $M$ is nondecreasing concave piecewise linear in $B$, and $L$ is nondecreasing convex piecewise linear in $h$. For $T=1$ there is no coupling; unrestricted $M$ is the minimum of single-period maxima.

*Proof.* The hull criterion is the definition of convex combination; the distance between two simplex elements is at most one in half-L1. Compactness attains both optima whenever feasible. The same witness proves both directions of the inverse. Mixtures of paths retain each period's affine constraints, motion is convex, and the minimum of linear payoffs is concave. This proves the shape by mixing optimal witnesses. Since simplex mass is constant, the half-L1 distance equals the sum of coordinate increases. Introduce $u_{tj}\ge0$, $u_{tj}\ge w_{tj}-w_{t-1,j}$ for $t\ge2$, and a **free signed** margin below each payoff. Both problems are LPs; projecting the polyhedra onto budget and margin gives finitely many linear pieces. For unrestricted motion choose each date's best point independently. $\square$

**Diagnostic 1 (reductions).** The LP is a directional VRS peer frontier on a lifted path set; minimizing motion at a fixed threshold is offline convex-set chasing with half-L1 distance. Even the usual fixed initial point at the origin adds only the constant $1/2$ here. No new optimization class follows. A useful decomposition, when both quantities are finite, is the *exposure floor* $C_0=\min_{w_t\in K_t}C(w)$ and incremental requirement $L(h)-C_0\ge0$. This is a difference of optimized costs, not two independent flows or an additive attribution to individual managers.

**Diagnostic 2 (units and identification).** For a fixed design, replacing $Y_{tj}$ by $aY_{tj}+c_t$, with $a>0$ and the same $c_t$ for all funds including target, multiplies $M_B$ by $a$ and preserves $L(ah)$ relative to the old $L(h)$. Unequal annual rescaling changes the common direction unless the direction is transformed too. Shifting all exposures by a common date-specific vector, or changing coordinates by any nonsingular matrix at each date, preserves $K_t$; exact matching needs only its linear constraint span. A singular map dropping a nonredundant direction may enlarge it. Coordinatewise bands in the code allow a fraction of the range across all peers **and** target, per date and coordinate. They are invariant to nonzero axis scaling/permutation and common shifts, not general rotations. For example with peers $(1,1),(1,-1),(0,0)$, target zero and a 50% band, the first two peers at weights $1/2,1/2$ violate the first axis; after the basis change $(x,y)\mapsto(x+y,x-y)$ both constraints bind and are feasible. Dividing that map by $\sqrt2$ gives an orthogonal change.

For any common shock vector $f_t$, replacing $G_t$ by $G_t-(D_t f_t)^\top$ leaves every **matched** payoff unchanged. Residualization *after retaining* balance is therefore redundant, while residualization *instead of* balance changes the problem. For one date $G=(2,0)$, $D=(1,0)^\top$, $f=1$, exact score is 0, unconstrained residual score 1, and raw unconstrained score 2. With a 10% band the raw and residual scores are 0.2 and 0.1. If there are only two distinct mandate exposures at each date and target is at either endpoint, all exact-matching mass must be in the target group: the outsider mass times a nonzero difference must equal zero. Thus the worked example's strict match is **identical to mandate grouping**, even when loadings swap order. If the two exposures coincide at a date this implication fails there. Invariance holds conditionally on the supplied loadings; re-estimating loadings after a data transformation is a different operation.

## 3. Temporal obstruction with a closed-form witness

All pairwise matches can be perfect, even across distant dates, while the simultaneous zero-motion benchmark is impossible. The following is a constructive stress test, not evidence that funds exhibit this geometry.

**Proposition 2 (disjoint exposure requirements).** Use $T+1$ peers with a slack identity. In period $t$, peer $t$ has loading one and all other peers zero, target loading $a_t\in[0,1]$. Set all return gaps zero and require $h=0$. With a scalar loading band $\eta\ge0$ (the cross-sectional range is one),

$$
L(0)=\left(\sum_{t=1}^T (a_t-\eta)_+-1\right)_+.
$$

*Proof.* Write $\ell_t=(a_t-\eta)_+$. For each peer $t$, $w_{tt}\ge\ell_t$ cannot exceed its initial mass plus all its positive increments. Summing over the distinct designated peers gives $\sum_t\ell_t\le1+C(w)$. If the sum is at most one, store each $\ell_t$ initially and put the remainder in slack. Otherwise allocate one unit of initial mass greedily to the earliest $\ell_t$ until exhausted. Leave each allocation in place through its designated period. For each unmet demand move the shortfall to that peer from previously served peers just in time. From the first shortfall onward there is no prefunding for strictly later dates, so the other mass is available from already served peers. Each arriving coordinate equals its lower bound when tested and therefore respects the upper band. Total positive increments are exactly the shortfalls, $\sum_t\ell_t-1$. $\square$

For $T\ge3$ and all $a_t=1/(T-1)$, exact matching on **every proper time subpanel** permits a constant benchmark; the full panel costs $1/(T-1)$. Each individual hull test and every pair of dates misses the obstruction. This has the geometry of intersecting simplex slices, not a general new Helly theorem. The varying exposure constraints alone force motion even with no changing performance.

**Independent two-peer check.** For a given $h$ and two eligible peers, feasible first-peer weights at each date form an interval $I_t$ cut out of $[0,1]$ by one affine inequality. An empty interval gives $+\infty$. Otherwise start with $J=[0,1]$ and cost zero. Replace $J$ with its intersection with $I_t$ if nonempty; if disjoint add the gap and set $J$ to the endpoint of $I_t$ nearest the old $J$. Proof by induction: the least cost of reaching any next scalar coordinate $x$ after serving prior intervals equals accumulated cost plus distance to $J$. Minimizing this expression plus $|x-y|$ for $x\in I_t$ gives the updated identity at $y$, by the triangle inequality with equality along the interval. End with the accumulated cost. Bisection gives a solver-independent check on the margin. This algorithm is one-dimensional and not a claimed algorithmic discovery.

## 4. Can a continuous score remove all common shocks?

This **post-design theoretical diagnostic**, not an additional fitted model, addresses nearly identical exposures. It strengthens a counterexample into a worst-case statement. International priority is unresolved.

Fix the same $B\ge0$, any finite $T\ge1$, $n\ge2$, scalar loadings and constants $A,F>0$. Let $U_B(G)$ be the no-balance VRS margin. A score $S$ is real-valued for panels with a feasible exact path. Require calibration $S(G,0)=U_B(G)$ and continuity in $D$ at zero for each fixed $G$. Put $(D f)_{tj}=D_{tj}f_t$. Define the worst sensitivity

$$
\Delta_S(\varepsilon)=
\sup |S(G+D f,D)-S(G,D)|
$$

over $\|D\|_{\max}\le\varepsilon$, $\max_t|f_t|\le F$, feasible exact paths, and **both** $G$ and $G+D f$ entrywise in $[-A,A]$. Here $\|\cdot\|_{\max}$ is largest absolute entry. This is adversarial sensitivity at fixed loadings, not a sampling distribution. The box includes arbitrarily chosen return differences, not only those attained by a particular ETF panel.

**Proposition 3 (sharp first-order obstruction).**

$$
\liminf_{\varepsilon\downarrow0}
\frac{\Delta_S(\varepsilon)}{F\varepsilon}\ \ge\ 1.
$$

The constant is attained by $S=U_B$ for every sufficiently small $\varepsilon$. No score with both properties is exactly shock-neutral throughout this class, even if each allowed shock is bounded.

*Proof.* Let $V$ have row $(1,-1,0,\ldots,0)$ at every date. A constant half-half path on peers one and two exactly matches any scalar multiple of $V$, even for $B=0$, with zero strictly inside the scalar convex hull for positive multiples. Put $q=\lceil A/(F\varepsilon)\rceil$, $D=A V/(qF)$. The $q$ successive changes from $G_i=iA V/q$ to $G_{i+1}$ are each an allowed shock with $f_t=F$, at the **same** $D$. Telescoping gives

$$
q\Delta_S(\varepsilon)\ge |S(A V,D)-S(0,D)|=A+o(1),
$$

since the two unbalanced margins at zero dispersion are $A$ and 0. As $qF\varepsilon\to A$ the result follows. For sharpness, any simplex payoff changes by at most $F\varepsilon$; taking minima and maxima preserves this bound on $U_B$. Take $G=0,D=\varepsilon V,f_t=F$ for equality when $F\varepsilon\le A$. $\square$

Only endpoint continuity and calibration are needed. Exact balance evades the bound by a discontinuity: $M_B(A V,cV)=0$ for every $c>0$ but $M_B(A V,0)=A$. More generally any score invariant under $D\mapsto cD$ alone for $c>0$ and continuous at zero cannot depend on $D$ at all: send $c$ to zero. Exact balance is scale-free; even a fractional-range band may jump. These are worst-case deterministic results, not evidence that market factors are weak, nor that adjusted scores have no average benefit. Economic restrictions on attainable $G,D$ or an externally supplied risk scale can change the problem.

### A deliberately non-neutral, continuous alternative

Price residual mismatch using an externally specified shock magnitude $R\ge0$ in return units per loading unit:

$$
P_{B,R}=\max_{w_t\in\Delta_n,\,C(w)\le B}
\min_t\{G_t w_t - R|D_t^\top w_t|\}.
$$

The absolute value is the worst-case linear shock on $[-R,R]$, implemented by two linear inequalities per period. Holding $R$ fixed, the score changes by at most $\|\delta G\|_{\max}+R\|\delta D\|_{\max}$ (bound each payoff and pass through min/max), so it is calibrated and continuous. It attains the same first-order sensitivity bound, **not** exact neutrality. For the witness above $P_{B,R}(AV,cV)=(A-R|c|)_+$. Rescale $R$ inversely under loading-unit changes; keeping the price fixed numerically under an arbitrary change in factor units is not invariant.

At $R=0$ this is $U_B$. As $R$ grows the score decreases weakly to the exact margin if matching is feasible. Indeed an exact path bounds it below; bounded returns then force every optimal path's maximum mismatch to approach zero. A compactness subsequence has an exactly matched limit and the limiting value cannot exceed that path's unpenalized minimum. If no exact path exists the compact motion-budget set has a strictly positive minimum maximum mismatch, so the priced score tends to $-\infty$. There is no uniform convergence across collapsing designs, as the witness shows. This is a robust-optimization comparator, not a calibrated uncertainty estimator; $R$ was **not** selected on ETF outcomes or used in the ETF table.

## 5. Remaining research gate

The credible question is whether continuity and approximate neutralization can both improve under **economically restricted** admissible panels with separately measured fund exposures. A follow-up needs an independently validated anchor, an ex-ante cohort with exits and classes, synchronized total returns, out-of-sample exposure uncertainty and a precommitted penalty scale. Compare fixed mandate, unbalanced, hard and finite-price envelopes on matched opportunity sets including deficient and nearly singular windows. Distinguish average stability from the worst-case lower bound. Do not call a new DEA estimator established unless these reductions and the closest full mathematical texts have been independently checked.
