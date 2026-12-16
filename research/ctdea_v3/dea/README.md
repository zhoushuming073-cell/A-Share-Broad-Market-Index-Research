# V3 DEA: does exact exposure matching survive on actual ETF prices?

**Finding: this six-ETF study does not support a robust hard-match ranking.** With each fund compared only against the two other ETFs tracking the same index, just 15 of 90 target episodes had a feasible exact path under the primary motion cap. In the forward holdout, none passed exact path feasibility under *both* lagged exposure lookbacks. Hard matching also abstained often when benchmark weights were genuinely chosen using only history. The factor-proxy comparison did not repair that limitation.

- [Frozen design and subsequent disclosed data-quality corrections](PROTOCOL.md)
- [Identification radius, LP and independent two-peer method](METHOD.md)
- [Verified corpus, unit actions, compact uncorrected comparison and rights](PRICE_QUALITY.md)
- [CSI 300 mandate](CSI300_mandate_unit_normalized_aggregate.json) / [common anchor](CSI300_common_unit_normalized_aggregate.json); [CSI 500 mandate](CSI500_mandate_unit_normalized_aggregate.json) / [common anchor](CSI500_common_unit_normalized_aggregate.json)

The initial diagnostic episodes cover **2022-01-04–2024-01-29** (8 episodes per group, 24 target episodes). The locked forward-evaluation segment covers **2024-01-30–2025-11-27** (7 episodes per group, 21 target episodes), excluding the last incomplete 63-session episode. Assignment is by episode start, so the final diagnostic episode extends past Jan. 1, 2024; the periods do not overlap in evaluated outcomes. The 126-session training windows can cross adjacent episode boundaries as they should for rolling history. All dates are local exchange sessions.

## 1. Geometry of retrospective benchmark paths

B is total half-L1 motion of benchmark *identity weights*; the three-date paths here use no initial repositioning cost. The first number below is feasibility **at every separate date**, then actual joint feasibility under B=.5, then the median beta radius among feasible paths. Unavailable support is not reported as efficiency. Post-block betas are estimated on much shorter data and are only a noisy comparison.

| Group and proxy | Segment | Datewise feasible | Joint B=.5 | Joint B=2 | Radius median at B=.5 | Median 126→63 relative beta perturbation | Joint using post-block betas at B=.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| CSI 300, own mandate | Reference | 4/24 | 3/24 | 4/24 | .00379 | .02268 | 0/24 |
| CSI 300, own mandate | Holdout | 4/21 | 4/21 | 4/21 | .00496 | .05704 | 1/21 |
| CSI 500, own mandate | Reference | 5/24 | 3/24 | 5/24 | .00152 | .02116 | 1/24 |
| CSI 500, own mandate | Holdout | 5/21 | 5/21 | 5/21 | .00204 | .03309 | 1/21 |
| CSI 300, common proxy | Reference | 3/24 | 3/24 | 3/24 | .00131 | .02223 | 1/24 |
| CSI 300, common proxy | Holdout | 4/21 | 4/21 | 4/21 | .00404 | .04637 | 0/21 |
| CSI 500, common proxy | Reference | 5/24 | 3/24 | 5/24 | .00349 | .02019 | 1/24 |
| CSI 500, common proxy | Holdout | 5/21 | 5/21 | 5/21 | .00104 | .04120 | 1/21 |

**Structural check.** B=0 has no joint feasible target episode in either proxy; even if one were feasible, a two-peer constant-weight image cannot contain a positive three-dimensional cube. Relaxing B from .5 to 2 raises mandate feasibility from 15/90 to 18/90. Common-proxy totals are 15/90 and 17/90; these are the same funds and periods, not independent observations. Among paired 126/63-day matrices at B=.5, 2/90 mandate cases and 2/90 common cases attain both interior certificates, all in the reference segment, and none of the V2 bounds certifies the sign. At held-out B=.5 only 2/42 mandate cases and 1/42 common cases have radius strictly above .005, and none above .02. Sensitivity therefore comes from thin or empty support, not demonstrable skill separation. Even the radius counts are properties of noisy fitted exposures.

**Within-mandate heterogeneity.** The estimated spreads are real features of the observed price panels but do not establish variation in underlying beta or manager skill. The holdout medians across target episodes of largest within-group fitted beta spread are .0564 (CSI 300) and .0420 (CSI 500) under own anchors. Median *changes* in relative beta when shortening the lag window to 63 sessions are of a comparable or greater order. Moreover, without the verified 510310 unit correction, the CSI 300 holdout median spread was .1011. This is exactly why a conditional hard-match score requires an exposure-stability screen before interpretation.

## 2. Forward benchmark coverage and next-block exposure

These rules fix their weights before the evaluated period. At each episode start the prior allocation is equal weight, and the first move is charged to B=.5. The “raw” rule does not constrain beta; “band” permits up to .01 fitted beta mismatch; “soft” prices a five-percentage-point anchor shock; “equal” has no aim to optimize performance. Report both all-available and paired metrics; only the latter uses the same realized cases for every rule.

| Holdout, each 63 target blocks | Exact forecasts | Band forecasts | Paired all five | Paired median later absolute beta gap: equal / raw / exact / band / soft |
|---|---:|---:|---:|---|
| CSI 300, own mandate | 21 | 28 | 19 | .01547 / .01199 / .01157 / .00964 / .01199 |
| CSI 500, own mandate | 16 | 38 | 16 | .01380 / .01605 / .01065 / .01093 / .00976 |
| CSI 300, common proxy | 19 | 34 | 18 | .01420 / .01192 / .01559 / .01881 / .01426 |
| CSI 500, common proxy | 15 | 36 | 14 | .01842 / .02296 / .01819 / .01305 / .01439 |

Exact=37/126 holdout benchmark allocations with own-index anchors; 34/126 under the same dates and common proxy. Equal, soft and raw published on every block, but the soft rule was not a universal alignment improvement: in the common-proxy CSI 300 paired sample its later mismatch increased rather than fell versus raw, and in the full CSI 300 common holdout median realized mismatch was .01345 versus raw .01229. No ranking, significance test, or outperformance claim follows. Paired support conditions on surviving the precommitted feasibility checks and does not establish general superiority.

**Recommendation for further research:** test with total-return NAVs, more peers per mandate, independent and date-stamped measurements of holdings or exposures, and validated shock/error sets. Keep the support/radius report and explicit abstention. Do not promote the matched LP to a reportable rank whenever the estimated radius is thin. The available price data justify overlap diagnostics, not separate estimation of a permanent common trend or detection of which passive manager adds skill.

## Replay from permitted inputs

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3 were used. From this directory, after constructing the canonical authorized private price panel with [inputs.py](../inputs.py), whose source and canonical hashes are in [SOURCES.json](../SOURCES.json), run:

    python -B -m unittest -v test_geometry
    python -B assemble.py /path/to/funds_price.csv /external/private/unit_panels --unit-normalized
    for g in CSI300 CSI500; do
      for a in mandate common; do
        python -B study.py /external/private/unit_panels/${g}_${a}.csv "$g" --label price-diagnostic --no-within-fund > "/tmp/${g}_${a}_unit_normalized_aggregate.json"
      done
    done

The published JSON reports segment/sample metadata, coverage and aggregate moments/quantiles only, no daily price, return or weight rows. Verify hashes but allow small floating-point deviations with other solver versions. For contamination control, omit `--unit-normalized` and use a separate *private* destination. Do not read a raw-unit outcome as performance. Automated tests include 100 randomized comparisons against separate formula and DP calculations, degenerate center cases, a sequential motion test, and fixed-weight timing tests; LP/DP agreement is checked again on every empirical image. An independent validation is in [audit](../audit/).
