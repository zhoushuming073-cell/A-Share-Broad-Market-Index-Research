# Price data quality and source limits

**Do not interpret raw per-unit jumps as investment returns.** Daily Eastmoney exchange closes are documented in [the provenance manifest](../SOURCES.json) with the exact query, byte digests, canonical panel hash and aligned dates. The canonical private input has 1,213 price observations, all eight series aligned on every observed date, from 2020-12-31 to 2025-12-31. The two comparison indices are repository-archived price series; neither is an independent current vendor cross-check of the ETF tape. Same-mandate membership was verified in the original issuer annual reports documented in [V1](../../ctdea_v1/dea/reports.csv).

## Verified fund-unit events

| Fund | Issuer statement, via exchange | Conversion in private analysis |
|---|---|---|
| 510310 | [Consolidation result filed 2024-09-23](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-09-23/510310_20240923_G18B.pdf): 0.49977589 new units per old unit; Sept. 20 record date, new units from next trading date. | Multiply raw levels from 2024-09-23 inclusive by 0.49977589. |
| 510500 | [Split notice filed 2022-08-23](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-08-23/510500_20220823_1_aMMa3ZNB.pdf): 1.14539 new units per old unit; Aug. 26 split record date and Aug. 29 effective next-session implementation; [result notice](https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf). | Multiply raw levels from 2022-08-29 inclusive by 1.14539. |

The first was visible in the predeclared >20% absolute daily-return flag. The second was below that threshold; independent research identified it with a >10% daily index-spread check and confirmed the official split ratio. Both repairs are documented additions after reading the raw quality checks, not a claim of an untouched data-construction pipeline. Apply only the documented unit conversion on or after its market-effective date, using the issuer's rounding conventions for the ratio and without changing information in earlier price observations. This rescaling changes economically interpretable returns only across the actual unit conversion boundary, up to floating-point rounding. It does not delete hard-to-fit dates. An unusual spread without confirmed unit action is not silently erased.

### Compact contamination control, own-index anchor, B = 0.5

| Sample | Diagnostic from uncorrected units | After confirmed unit repair |
|---|---:|---:|
| CSI 300 holdout: median across fund episodes of maximum cross-fund fitted beta spread | 0.10110 | 0.05641 |
| CSI 300 holdout: median 126- vs 63-day change in target-relative beta, maximum per episode | 0.07163 | 0.05704 |
| CSI 500 initial segment: maximum feasible signed 21-day margin across the cases | −3.21 bp | +1.20 bp |

These comparisons retain the failure lesson without releasing original per-unit prices or full contaminated outputs. The corrected variants are still **exchange-price diagnostics, not total shareholder return**. No cash dividend adjustment, individual unit fractions in holdings, net asset value/premium decomposition, fee/pre-trade computation, or exhaustive ex-date census is supplied. Distributions and contemporaneous pricing gaps can therefore alter the signal used in the model. Reproduction should show that no anomalous individual absolute raw-to-repaired *daily move over 20%* remains; note from the 510500 example that this does not validate the absence of smaller unit events.

## Redistribution and reconstruction

The [Eastmoney terms](https://about.eastmoney.com/home/disclaimer) and [SSE legal notice](https://www.sse.com.cn/home/legal/) reserve rights in raw quotes. Public V3 files provide method, exact source pointers/file hashes, official split ratios and aggregate counts/statistics only. They do not bundle vendor responses, historical prices, per-date return panels or benchmark weight paths. Recompute locally with price input you are authorized to access; no request is made to republish source data. The sample is a fixed named survivor panel and a historical vintage available at acquisition, not an exchange-verified point-in-time universe.
