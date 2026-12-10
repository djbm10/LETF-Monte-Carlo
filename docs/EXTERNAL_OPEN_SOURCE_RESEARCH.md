# External open-source research and adoption decisions (2026-12-09)

This is a bounded comparison of relevant public alternatives, not an exhaustive
internet inventory. Do not import private advice, restricted data, or unsupported
performance claims. PR43 remains a draft; no canonical fund return or forecast
accuracy improvement has been established. Preserve all current acceptance gates.

## Adopted: independent tax reference and comparison tool

PSLmodels Tax-Calculator is public domain/CC0:
https://github.com/PSLmodels/Tax-Calculator/blob/master/LICENSE .
Its current-law policy JSON (blob ae57e4afed1fa2c45605b7082ae9ebaf368371ef)
was independently read and compared to letf/tax/years.py
(blob 758cff6623c0290f2665eed0fd116fa7574520ca).
All 216 explicitly compared 2021–26 ordinary bracket, preferential bracket
and basic deduction values matched, across four filing statuses.
The new frozen regression fixture also checks the ordinary/preferential
rates and NIIT rate/threshold. It is a cross-check, not a replacement for IRS
authorities. No evidence supports changing the existing tables.

The optional comparator exercises 192 fictional filing units and compares
regular federal income tax (taxbc) and NIIT separately; additionally exposes
AMT and overall tax as outside-scope diagnostics. It never auto-promotes,
changes tax lots, or modifies account state. Signed gains are already net of
incoming carryovers; annual carryover roll-forward is not compared. No
state, special-rate gains, Section 199A, Section 1256, wash sales, Roth,
or return-filing validation is claimed. Use an isolated environment with a
pinned compatible Tax-Calculator release; the dependency is not added to
requirements-audit.lock. The external package is not available in the chat
runtime, so its executable results have not been reproduced.

    python -m pytest -q tests/test_external_tax_benchmark.py
    python -m letf.tax.external_benchmark --taxcalc-version EXACT_INSTALLED_VERSION \
      --output audit-output/new-taxcalc-comparison.json

## Candidate matrix

| Candidate | Relevant capability | Decision and evidence gap |
|---|---|---|
| https://github.com/PSLmodels/Tax-Calculator | Federal income tax including AMT/credits | Added reference and optional comparator; no production replacement without numerical cases and expanded rule scope. |
| https://github.com/PolicyEngine/policyengine-us | Household federal and state tax | Independent MA/state benchmark; different tax/benefit scope and dependency stack; no verified superiority or state model replacement. |
| https://taxsim.nber.org/taxsim35/ | Historical federal/state tax | Compare older years using fictional cases only; check actual supported years and output definitions. |
| https://github.com/Acelogic/Testfol-MarginStresser | FIFO tax, margin, Section 1256, LETF proxies | Very close overlap; verified GPLv2 license, do not copy into this repository without license compatibility review. Compare outputs separately. |
| https://github.com/garroshub/taxrebalance | Tax-aware rebalancing | Simplified wash-sale screens, not a replacement for forward matching and cross-account lot ledger. |
| https://github.com/prismlfx/sma200-bt | Daily-reset financing | Same net borrowing formula as existing reconstruction/PR43; reported +5% terminal wealth gap for 2015–24 TQQQ not a CAGR gap. No replacement demonstrated. |
| https://github.com/ravelab/l-etf | Daily LETFs, SMA, futures rolls, historical borrowing | Investigate swap-rate stitching and documented provenance; no confirmed license/code parity or real-fill evidence. |
| https://testfol.io/leveraged-etf-tools/ | Historical leverage and slippage | External comparison; no confirmed reusable source license, same-date output test needed. |
| https://github.com/QuantConnect/Lean | Futures/options/execution | Apache 2.0 platform; useful for independent contract replay, not a substitute for actual tapes, legal tax treatment or dated broker permissions. |
| https://www.quantlib.org/ | Options/swaps pricing | BSD theoretical pricing benchmark; no historical bid/ask evidence. |
| https://vollib.org/ | European option prices/IV/Greeks | Useful simple European comparator, not a replacement for American exercise or quote-driven backtests. |
| https://github.com/bashtage/arch | GARCH and stationary bootstrap | Existing code already uses optional arch and has joint lineage-aware stationary models. Optimal-block-length is a candidate sensitivity check; not a reason to alter registered forecasts. |
| https://github.com/cvxgrp/cvxportfolio | Portfolio optimization and cost models | Separate strategy/turnover comparison, not audited taxable ledger. |
| https://github.com/polakowo/vectorbt | Strategy backtesting and parameter sweeps | Compare same signals and execution lags; fast optimization is not proof of out-of-sample skill. |
| https://edgartools.readthedocs.io/en/stable/guides/nport-data-object-guide/ | SEC N-PORT derivatives holdings parser | High priority source-discovery candidate: fund series, swap pay/receive legs, notional and dates. Public reporting snapshots do not establish daily swap resets, exact financing or full coverage. No fabricated daily inputs. |

## Next scientific comparisons

1. Export exact source-backed matched NAV/total-return, rate and canonical
   model series for the PR43 five funds. Separate same-date 2020–25 inspected
   diagnostic from new prospective observations; use same return definition.
   Preserve failed gate and source lineage; investigate swap notionals, fees,
   collateral and benchmark conventions instead of fitting the terminal curve.
2. Execute Tax-Calculator comparison in the isolated pinned environment.
   Explain discrepancies (including statutory scope and rounding) before
   considering any production tax changes. Extend independently to
   PolicyEngine Massachusetts or historical TAXSIM cases. Do not extrapolate
   earlier or later tax law from table availability.
3. Compare QuantLib pricing with theoretical options, LEAN with identical
   sourced trades, and arch/bootstrap calibration with predeclared out-of-sample
   tests. Keep these as challengers until superiority is demonstrated.

No external price data, personal financial information, secrets or meeting
notes were committed. New dependency execution and full real-data comparison
remain blocked in the chat runtime; GitHub CI must be checked separately.
