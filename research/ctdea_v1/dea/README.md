# What does a moving peer benchmark add?

**Research finding.** In six retrospectively selected Shanghai ETFs over 2023–2025, imposing the estimated mandate loading duplicates the simpler rule “use only ETFs following the same index.” No incremental trend information reaches the strict benchmark here. Allowing the benchmark to change identity alters two signed margins but **none of the six classifications**. The informative contribution to investigate further is a limit on continuous shock adjustment, not a claim of an original or predictive fund rating.

- [Working design frozen before ETF extraction](PROTOCOL.md) · [definitions, proofs and counterexamples](THEORY.md) · [international collision register](RELATED.md)
- [Report links, pages and hashes](reports.csv) · [solver](peer_path.py) · [extraction and analysis](study.py) · [full derived results](study.json) · [tests](test_peer_path.py) · [independent audit](../audit/)

## How to read the number

For one target, exclude it, choose a convex mixture of other funds for each year and cap the total half-L1 change in those identity weights. Require the mixture to match the target's lagged estimated mandate loading each year. Maximize the **minimum** over years of mixture minus target NAV growth. The signed result is in basis points per year. Positive means that one such path was strictly better in every evaluated year. Negative means there is no path that even ties in all years; it does not establish skill. A zero is a boundary, not missing data. Infeasibility is reported separately. One basis point is 0.01 percentage point.

This is an output-direction, VRS-style benchmark consistency diagnostic with hindsight, not a trading backtest. It does not model investor fees, portfolio drawdown, covariance risk, or wealth carried forward. The movement budget measures the change in benchmark weights, **not** realizable turnover after drift. A cap of 0.5 allows half a unit of weight to switch identities across the two annual transitions combined. B=2 is unconstrained over three dates.

## All locked comparisons

Amounts are signed uniform gaps, in bp. The last five columns use B=0.5. “Residual” removes each mandate coefficient times the calendar-year common price proxy return before scoring. “10%” permits 10% of annual cross-sectional loading **range**, not ten percentage points of annual return. These diagnostics are not competing trading strategies.

| Target | Exact B=0 | **Exact B=0.5** | Exact B=2 | Same mandate only | 10% band | Unmatched | Residual unmatched | Residual exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 510300 | 6 | **6** | 6 | 6 | 39 | 39 | 39 | 6 |
| 510310 | −37 | **−37** | −37 | −37 | −37 | −37 | −37 | −37 |
| 510330 | 6 | **6** | 6 | 6 | 37 | 37 | 37 | 6 |
| 510500 | 9.4 | **13** | 16 | 13 | 13 | 13 | 13 | 13 |
| 510510 | −34.2414 | **−33** | −33 | −33 | −19 | −19 | −19 | −33 |
| 512500 | −9 | **−9** | −9 | −9 | −9 | −9 | −9 | −9 |

**Inverse checks.** For 510300, 510330 and 510500, minimum B for both weak domination and a 2 bp margin was zero. For the other three, both thresholds were impossible at any B (JSON null in the minimum-cost fields). Across all eight margin specifications and two thresholds per target, 54 LPs were feasible and 6 inverse problems infeasible as independently cross-checked. Largest absolute solver primal violation was below 8×10⁻¹⁵ and the largest absolute primal–dual gap below 1.3×10⁻¹⁴. Solver tolerances are not economic precision.

**Rounding.** Filings display two decimal places in percent. If rounded to the nearest bp, each underlying entry is within half a bp. At fixed loadings and weights, any peer-minus-target gap moves by at most 1 bp; min and max preserve this bound. Therefore all six primary signs survive this rounding scenario. This is a deterministic sensitivity bound, not a confidence interval. An estimated decimal such as 9.4 comes from optimized mixtures, not finer reported NAV precision.

**What collapsed, and what did not.** The exact match, same-mandate and matched residual columns coincide for mathematical reasons. With only two distinct annual coefficients, matching one endpoint forces zero weight on the other group. A relative 10% band simply allows up to 10% outside the target group. The band and unmatched columns coincide here by **sample outcome**, not by theorem. The unmatched residual and raw columns also happen to coincide; [a one-period counterexample](THEORY.md) explains why this is not guaranteed. Thus neither the strict comparison nor the numerical coincidence justifies a claim about the value of a permanent factor.

### Post-outcome checks on the entire exact budget curve

These are algebraic audits of the observed gaps, not extra fitted specifications. At any B the other four targets' curves are constant: endpoint equality plus monotonicity suffices. For the two changing cases, the reference group contains only two eligible peers, so half-L1 motion reduces to absolute changes of a scalar weight.

- **510500.** Let $x_t$ weight 510510, the remainder 512500. Annual gaps are $-17+36x_1, 12+33x_2, 16-9x_3$. Weighting the first and last gaps by 0.2 and 0.8 bounds the minimum above by $9.4+7.2B$; the last gap caps it at 16. Put $b=\min(B,11/12)$, $x_1=x_2=(33+9b)/45$, $x_3=x_1-b$ to attain the smaller bound. At B=0.5 this gives $(5/6,5/6,1/3)$ and margin 13 bp. The independent audit supplied this certificate.
- **510510.** Let $x_t$ weight 510500, the remainder 512500. Gaps are $-36+17x_1, -33-12x_2, 9-16x_3$. Weights $12/29,17/29$ on the first two imply upper bound $(-993+204B)/29$, also capped at −33 by the second gap. Set $b=\min(B,3/17)$, $x_2=x_3=(3-17b)/29$, $x_1=x_2+b$; the first two tie at the smaller bound, the third exceeds it.

The budget changes magnitudes but does not create an instance where switching is needed merely to obtain a positive sign. Calling this successful identification of a dynamic selection mechanism would overstate the pilot.

## Data and timing ledger

1. **Fixed design.** Six continuing passive funds, three per mandate: 510300 / 510310 / 510330 (CSI 300); 510500 / 510510 / 512500 (CSI 500). No replacements, no automated survivor correction, no assertion this universe was known in 2023. Each target has five potential peers and two under the exact match. This small, nonrandom panel is a worked falsification, not an estimate of the prevalence of fund inefficiency.
2. **Public disclosures.** The [manifest](reports.csv) identifies six original 2025 annual reports posted in March 2026 by the Shanghai exchange (five) or the issuer GF Fund (one). Each report's stated benchmark was checked against the assignment. Extract §3.1.1 本期基金份额净值增长率, reversing the displayed 2025, 2024, 2023 order. Do **not** use 本期加权平均净值利润率, cumulative growth, raw NAV levels, secondary-market closes or a three-year aggregate. The figure is reported per-share NAV growth, not an investor-specific net realized return. The annual reports are ex-post disclosures, not point-in-time tradable signals. Historical revisions between reports are not examined.
3. **Verification and rights.** Inputs are public filings, not a redistribution license for PDFs. Only source pointers, file digests, extraction logic and derived research comparisons are supplied; use filings under applicable access terms. 510510 initially timed out twice; only the complete 2,737,638-byte document matching the recorded digest was used. The extractor checks all SHA-256 hashes, fund codes, headings, page and ordering, and stops on changed files or ambiguous precision. A separate audit checked the annual rows. Original observation date for retrieval: 2026-12-16. No live price API is used.
4. **Exposure proxy.** Use archived [CSI 300](../../../data/raw_index/eastmoney_index_000300_2015-01-01_2026-11-17_20261117T235504.csv) and [CSI 500](../../../data/raw_index/sina_index_000905_2015-01-01_2026-11-17_20261122T192056.csv) close histories, pinned by hash in the script. Their common daily simple returns give an equal-weight proxy $f=(r_{300}+r_{500})/2$. Regress each mandate return on an intercept and this proxy using 252 common return dates strictly before each evaluation year. The fitted coefficients sum to two by construction; their distinction, **not their estimated magnitude**, drives the exact comparison. Historical files were archived in November 2026; no independent unrevised vintages are claimed. The auxiliary annual price return is the product of one plus each day's proxy return, minus one. It omits distributed income and is not a total-return benchmark. Applying a daily coefficient to an annual compounded price proxy is deliberately a rough residualization check, not a valid fitted annual alpha.
5. **Relation to the index branch.** These simple-return loadings are not the horizon-specific log-price covariance eigenvectors studied [there](../trend/THEORY.md). A low dispersion measure alone cannot justify a fund-level permanent trend exposure. This negative control tests what can be inferred **even if** one grants the mandate anchor. An affirmative application still needs independent evidence of fund exposures and their measurement error.

| Year | Lagged 252 return dates | CSI 300 loading | CSI 500 loading | Evaluation days |
|---|---|---:|---:|---:|
| 2023 | 2021-12-20 to 2022-12-30 | 0.96324 | 1.03676 | 242 |
| 2024 | 2022-12-19 to 2023-12-29 | 1.00906 | 0.99094 | 242 |
| 2025 | 2023-12-18 to 2024-12-31 | 0.84100 | 1.15900 | 243 |

## Reproduce

In this directory use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 (HiGHS), pandas 2.2.3, curl and Poppler pdftotext 25.03.0 as the reference environment. The tests need no downloads. The second command fetches exactly the six HTTPS reports into an external cache **only when requested**. Omit `--fetch` to use already acquired PDFs named by six-digit code. Preserve originals if the byte hashes change; investigate revisions instead of using replacements silently.

```sh
python -B -m unittest -v test_peer_path
python -B study.py --pdf-dir "$HOME/.cache/ctdea_etf_2025" --fetch > /tmp/ctdea-study-replay.json
```

Compare against [study.json](study.json), allowing 1e−6 absolute numeric tolerance for cross-platform solvers, with the same IDs and null pattern. The script also checks the primary LP and its fixed/unrestricted endpoints against a distinct interval recursion and recomputes both inverse thresholds without an LP. The nine test methods include synthetic negative returns, degenerate and empty hulls, exact/band behavior, affine invariances, all-proper-subpanel obstruction, finite shock prices and randomized two-peer cross-checks. [Proposition 3](THEORY.md) and the finite-price comparator were developed as post-design theory, **not** fitted on the ETF data. No p-values, multiple-search significance or investment advice follow from these calculations.
