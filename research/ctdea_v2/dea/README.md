# V2 DEA: identification before ranking

**Takeaway.** Under coherent temporal factor uncertainty, a precommitted worst-case benchmark can give a strictly lower floor than the lowest *identified hindsight score*. The difference is real, not an LP bug. In a fully solved synthetic panel, both the lowest and highest scores can be calculated exactly. The point report with least worst-case error is their midpoint; the error is half the interval width. There is no universally best tighter or looser switching budget.

| Four-stage example, payoff scale $a=1$, coherent shock bound $R=.6$ | Fixed peer lower | Actual identified interval | Least worst error |
|---|---:|---:|---:|
| $B=0$ | −.35 | [−.10, .25] | .175 |
| $B=1$ | −.10 | [.40, .50] | .050 |
| $B=3$ | .40 | [.40, 1.00] | .300 |

Here $B$ is total half-L1 movement of benchmark weights, not execution turnover. The three rows evaluate different descriptive estimands. The intervals are deterministic identified ranges, not confidence intervals. Do not interpret negative hypothetical examples as investors' losses. For $T=2$, $a=1$, $R=.25$, $B=0$, the exact score is .5 for every coherent shock but the fixed comparator is only .25.

**Separate impossibility.** For the original hard-exposure-matching score, arbitrarily small uncertainty in loadings can force the maximum possible error in a bounded gain class. An exact, apparently harmless loading equality can change its geometry abruptly. Do not transfer this claim to all fund universes; a quantitative interior condition, an explicit target change, or independent measurement can avoid that worst case. With a certified radius-$r$ interior of attainable whole-path exposures in both models, the sharp effect of a loading perturbation of size $\epsilon$ falls to $2a\epsilon/(r+\epsilon)$, where $a$ bounds the absolute per-period gain. The proof constructs a repair at the *same* switching budget.

**Continuity label.** When a point report must obey local bounds on change after specified factor shocks and loading perturbations, a shortest-path envelope yields the exact minimum of the worst-case error. It distinguishes actual representation equivalence (change coordinates with the uncertainty set) from moving data under a fixed uncertainty set. It is a classical extension-based tool, not a claim of new general theory.

## Evidence and replay

- [Proofs, attainment certificates and scope](THEORY.md), [targeted priority audit](PRIOR_ART.md), [experiment design](PROTOCOL.md), [results](demo.json).
- Run from this directory with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17 (HiGHS); no external data, account or internet needed.

    python -B -m unittest -v test_recovery
    python -B demo.py

The six test methods compare 940 lattice LPs against the analytic zero-sum formula, check 120 constructive path witnesses, exercise 30 interior coupled shocks cross-check 60 graph recovery problems against explicit LPs, and verify 150 stability-witness LPs. Lattice includes duplicate scenarios at $R=0$; counts are solver calls, not independent samples. Seven displayed values are simple formula examples rather than fitted outputs. Model validity and empirical novelty were not inferred from numerical agreement. This is a synthetic counterexample and a closed-form candidate theoretical result, not an ETF backtest; V1 results remain unchanged.

Do not move to a publishable rating claim without measured exposures separate from mandates, point-in-time fund cohort and returns, and credible joint shock and measurement-error coverage. Check the exact formula against the closest international mathematical special cases before claiming priority.
