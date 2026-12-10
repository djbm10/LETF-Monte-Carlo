# Public matched-data reconstruction diagnostic — 2026-12-10

Executed arithmetic independently in JavaScript against retrieved third-party public Git blobs, using 1,508 identical daily price dates (2020-01-02–2025-12-31) for four post-inception funds. Reproduction Python script in scripts/validate_public_fund_challengers.py invokes the canonical daily_reset_returns and optional SMA200-BT library. The Python reproduction is not yet verified in this session.

Source: https://github.com/bumbeishvili/tqqq.networthcast.com/blob/main/data/README.md describes post-launch dividend-adjusted Yahoo market price data and DFF-based short-rate proxy. Use strictly post-launch rows only. Git blob IDs: TQQQ 37d631b466875cc0f49aa56e6d14af87372c6fa4, QQQ 368c054c25213a56dfcda533f0308b8d47c233bb, QLD 9ebccc9d320d22034dd79141534518f9c27aab25, SPY aec528b4fa180e62a9ed78d2b31edcbc579b9a72, SSO e33e32f8ddf02f4e61dfb3afa4d4ecddd494b12e, SPXL 7dc6e4492bc505c190c6e11a35cb47a124abda54, rate 5be680aa22e71bce5955802a8f43a8b69034a133. No raw prices republished.

Comparison: L*r minus fees and interest. Both methods use the PR43 fixed fees (SPXL illustrative), 40bp spread and DFF-based decimal rate lagged two trading sessions (not upstream IRX), QQQ or SPY adjusted close proxy. External method charges /252; canonical calendar method charges fee ACT/365 and financing ACT/360. CAGR annualizes at 252/n. Daily errors use all matched dates. TQQQ old-parameter sensitivity uses 0.86% fee and 0.0191252628% spread from previous fixed-parameter diagnostic, applied to the *same new proxy inputs*, not the original NAV dataset.

| Fund | Actual market CAGR % | External CAGR % | External bias pp | Canonical CAGR % | Canonical bias pp | External daily RMSE | Canonical daily RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| TQQQ | 31.265024 | 32.533404 | 1.268380 | 32.364823 | 1.099799 | .002209098 | .002225144 |
| QLD | 29.397951 | 29.807440 | .409489 | 29.722550 | .324600 | .001115353 | .001122299 |
| SSO | 21.211410 | 21.657486 | .446076 | 21.577238 | .365828 | .001151929 | .001160042 |
| SPXL | 23.074115 | 24.054868 | .980754 | 23.894720 | .820605 | .001687129 | .001709823 |

TQQQ old fee/spread sensitivity CAGR 33.515193%, bias +2.250169pp, daily RMSE .002224110, annual tracking error 3.528334%, terminal relative error +10.706423%. Canonical external assumptions terminal relative error +5.119635%, external +5.923345%; respective annual tracking errors 3.531985%, 3.506247%.

Canonical calendar accrual has lower CAGR bias on all four here but slightly worse daily RMSE. Changing fee and spread improves terminal bias on inspected data, not evidence of correct dated economics. UPRO not tested (no file in this source). This is not independent issuer-NAV provenance nor untouched holdout, and does not reproduce or invalidate the original +2.427082pp issuer-NAV diagnostic. No default promotion, gate changes or investment certification. Private source snapshots unavailable to this runtime.

Hosted exploratory workflow installs each library in isolated Python 3.12 jobs, records resolved dependencies, executes bounded cases, and retains aggregate output. Several top-level versions fixed, remaining versions discovery-only (logged). Does not upload private/raw vendor data. No proof of package installation or execution until completed receipts. Five export-only tools need independent executions and normalized inputs; no credentials, paid data, tax filings, trades, or GPL copying.


## Hosted execution receipts and concrete fixes

Run https://github.com/djbm10/LETF-Monte-Carlo/actions/runs/48576824746
at workflow commit 318d04bd03fe9178f97a8f54094d301ee733f4ba.
- QuantLib 1.44 + vollib 1.0.11: 36 European BSM cases, max absolute difference 2.1316282072803006e-14.
- SMA200-BT 0.1.0: actual package matches /252 formula on all four historical funds; Python canonical arithmetic reproduces the independent JS table.
- ARCH 9.0.0: packaged S&P 500 daily sample ending 2018-12-31 stationary block 9.08523876, circular 10.40000221.
- EdgarTools 6.6.0: upstream public K2 N-PORT sample series S000042023, 1285 swap rows; not TQQQ contracts.
- PolicyEngine US 2.191.1: fictional 2025 single age-40 MA worker earning $100,000, federal $13,449, state $4,680.
- VectorBT 1.2.2: eight fictional next-open sessions, path difference exactly zero, terminal $1,082.551020408.
- Cvxportfolio 1.5.1 and TaxRebalance 0.2.0 initially failed due to incorrect API argument and covariance type. Fixed in commit 57daf7606c86fa360c0f10ea3caeb9e14436d7f5; follow-up run https://github.com/djbm10/LETF-Monte-Carlo/actions/runs/48577092920 confirmed both pass. CVX terminal $1,030.178912224, independent error 2.2737367544323206e-13. TaxRebalance returned feasible fictional solution with 5.262287% tracking error and no constraint violations. No trade executed.
- Tax-Calculator installed; 192-case computation in progress at last check. No result asserted.
- LEAN, NBER TAXSIM, Testfolio, Testfol Margin Stresser and L-ETF remain export-only. No independent execution or installation asserted.

## Adopted core MA tax improvement

The previous canonical MA model omitted the eligible employee payroll deduction (the illustrative wage case returned $4,780). The official rule permits $2,000 per person, separately for joint filers:
https://www.mass.gov/info-details/social-security-fica-and-medicare-deduction .
Added optional actual eligible contributions to canonical massachusetts_tax,
PortfolioLedger.annual_tax (same inputs for baseline and total) and
run_account_backtest, as well as the single-fund compare CLI. This reproduces
the independent $4,680 wage-case result in the specified scope, without inferring
payroll amounts from total wages or retroactively changing frozen reports.
New tests include the federal/MA PolicyEngine example, cap by person, invalid
inputs, existing no-input behavior, and incremental liability. Updated CI is
pending until verified. This is a bounded statutory deduction, not full MA
household tax coverage; no-tax status, low-income credit and excess exemption
remain outside existing model scope.

Example optional JSON file (fictional eligible contributions):
    {"2025":{"payroll_contributions_primary":7650.0}}

Use account CLI compare with --state MA --ma-payroll-contributions FILE
or pass an int-year-keyed ma_payroll_contributions_by_year mapping inside
the account replay tax_inputs. Omission retains prior zero-deduction
assumption; no changes to archived reports, existing strategies, forecasts,
or original reconstruction gates. Taxpayer-specific amounts must be verified.

## Final execution status and upstream discrepancy (2026-12-10)

The Tax-Calculator 6.8.5 job in run 48576824746 completed: 191/192 regular federal tax cases within $1; 192/192 NIIT cases exactly matched. Aggregate artifact 16419682994 was downloaded and inspected. Only regular tax discrepancy: 2023 MFS, wages 600000, ST gains 20000, LT gains 150000, nonqualified dividends 1000, qualified dividends 10000, interest 2000. Canonical regular tax 222342.50, external 217717.50; both NIIT 6954.00. IRS Rev. Proc. 2022-38 (https://www.irs.gov/irb/2022-45_IRB) sets the 37% MFS threshold at 346875. Tax-Calculator 6.8.5 policy_current_law.json blob bd178eb51951d5d29192174e1cf3fbb9829899d6 incorrectly uses 578125; the 4625 difference is exactly 0.02*(578125-346875). Tax-Calculator 6.9.1 released policy blob c8bf40c4ecb1618c30cbb18054a61b30edcbd396 has corrected threshold 346875, but its complete runtime comparison was queued at last inspection. Existing canonical bracket retained and IRS-verified regression added. Shared regular tax subtotal and NIIT only, not full federal liability (AMT, credits, etc. excluded).

All ten directly callable packages have now been installed and executed in hosted CI across the first two runs; five export-only tools remain unexecuted. The corrected MA payroll deduction is in canonical code on this draft branch, conditional on user-supplied eligible contributions. PR46 is a parallel historical sensitivity experiment, not a merged default. PR47 is the execution/MA-fix branch. Neither is a validated replacement for original private issuer NAV reconstruction, which remains unavailable. No production merge or promotion, no paid data, trades or private uploads. Latest full regression and 6.9.1 workflow were queued at this observation.


## Additional independent UPRO evidence

Separate public repository xjcarter/data, UPRO.csv blob
9fa94e877c68947d87dcf19ec95803ae875194dc and SPY.csv blob
5a17de0b52ed8941aacc2ba16bdc96d7c1073cff; same DFF rate blob as above.
Executed independent arithmetic on 728 exact matched daily returns
2020-01-02–2022-11-18. UPRO's public history ends November 2022, so it is
not a same-period comparison with the four 2020–25 funds.

| Method | Annualized return | Bias pp | Daily RMSE |
|---|---:|---:|---:|
| Reported adjusted market prices | 2.027832% | — | — |
| External /252, fee .92%, spread .40% | 2.546788% | +.518956 | .001929910 |
| Canonical ACT/365 fee, ACT/360 financing | 2.525605% | +.497773 | .001927121 |

The canonical method improves both metrics in this sample. No inference about
issuer NAV, actual dated swap economics or future returns. Source provenance
still uncertified. Reproducible script scripts/validate_public_upro.py.
All five fund symbols have now been compared, but on different source windows.

## Independent engine follow-up

Tax-Calculator 6.8.5 second run 48577092920 also succeeded (nine of nine
matrix jobs overall). Downloaded its artifact 16420207758 and independently
inspected all 192 rows: 191 exact regular-tax matches, all 192 NIIT exact.
The only mismatch is the documented upstream 2023 MFS threshold bug;
IRS rule and canonical result agree. The 6.9.1 corrected release and full
canonical suite are still subject to hosted receipts.

Added standalone-engine-validation.yml to execute pinned public TAXSIM
binary with verified SHA-256 and three fictional federal tax records,
the separate GPL Margin Stresser checkout's synthetic financing/lot tests,
and the Python UPRO reconstruction. No private source files exposed to
standalone engines. Execution success must be read from actual job logs.
LEAN, Testfolio, and L-ETF remain unexecuted; no source license or access
circumvention. No production merge or forecast promotion.


## Full-life replication and historical-tax expansion (2026-12-10)

Original author commit f9a7bd15140abfceb4dbc6ed376253c363bcc15e,
scripts/common.py blob 509e10f67b5f2e11dcbb3da5fff857631c237dd8,
task1b_sim_extension.py blob 1c4ca4419800ee293a0123b3175ce3c8ad2d5968,
results/task1b_sim_extension.md blob 4ac77f5814921e2fd6f05f3a124d8fb4182bbd5d.
Original data files deliberately uncommitted because of redistribution rights.
Cutoff July 24, 2026. Original method uses Yahoo ^IRX adjusted close /100/252,
40bp fixed spread, expense /252, calendar CAGR with 365.25-day year and the
first simulated observation as the initial anchor. Four funds in the actual
script; SPXL published separately, exact fee in original calculation unverified.
The original code starts actual CAGR at the second price, corresponding to the
first simulated close. A full inception anchor is a different metric, not
proof of a bug in the published comparison.

Executed independent JS math using the seven already identified public Git
blobs, extending price coverage to fund inception. Same-date DFF substituted
for ^IRX; current-vintage adjusted market-price observations. Same-date DFF is
not point-in-time and this is retrospective attribution only.

| Fund | Returns | Legacy actual CAGR % | Legacy fixed formula bias pp | Canonical calendar bias pp (full anchor) |
|---|---:|---:|---:|---:|
| TQQQ | 4136 | 41.746966 | +0.225229 | +0.138982 |
| QLD | 5053 | 24.861087 | +0.161154 | +0.096084 |
| SSO | 5053 | 15.545120 | +0.170536 | +0.131268 |
| SPXL | 4454 | 29.238858 | +0.500948 | +0.288723 |

Full-anchor fixed-252 biases respectively +0.242516, +0.147817,
+0.179613, +0.380716 pp. The legacy actual market CAGRs closely match
published rounded CAGRs, but same vintage is not proven. UPRO full life not
available in this proxy source. No conclusion of cross-source superiority.
Shorter 2020–25 TQQQ bias +1.099799 pp demonstrates that errors can cancel
over long windows. Current Yahoo ^IRX method replication script and workflow
added; original vendor bytes unavailable. Run 48582385666 queued at check.

### Variable financing challenger

Source https://l-etf.com/faq observed December 10, 2026.
Published calibration slopes/intercepts TQQQ .8192/.00059, QLD .7092/.00073,
SSO .7351/.00172, UPRO .7347/.00364. Spread floor 0, cap rate .06,
above-cap slope .4286. Formula charges rate + spread /360 per trading session;
our comparison uses fixed annual fee /252, DFF lagged two price sessions,
and QQQ/SPY adjusted market returns. Not execution of L-ETF's entire native
application or its SOFR/LIBOR historical inputs. Parameters are calibrated
using fund histories and are retrospective, not untouched holdout.

| Fund | Full-life static bias pp | Full-life variable bias pp | 2020–25 static bias pp | 2020–25 variable bias pp |
|---|---:|---:|---:|---:|
| TQQQ | +.125114 | +.087792 | +1.099799 | +.235361 |
| QLD | +.108537 | +.175341 | +.324600 | +.163154 |
| SSO | +.121501 | +.067486 | +.365828 | +.070682 |

Full-life lagged comparison starts with second return (first lagged rate
unavailable), uses 252/n annualization, n=4135/5052/5052. Short window all
1508 returns. Dynamic TQQQ daily RMSE .002209232 vs static .002225144 on
2020–25. Dynamic QLD is worse in full-life CAGR error, so not universal.
Added rate_sensitive_financing.py, explicit spread assumptions accepted as a
Series by existing canonical daily_reset_returns; published /360 replay
separate. Added validation and regression tests. Never silently promote
this retrospective model or adjust frozen source/forecast gates.

### Historical and derivative receipts

Standalone run 48579386517 passed all three jobs:
- UPRO public-source Python diagnostic success.
- TAXSIM verified build cd2026120313, SHA256
  7e9b52f0f43d4f53ee706bfa3c293551591582503b3dec5e002ca85d5380b44d,
  fictional federal tax liabilities $13449 (2025 single), $14260.50
  (2023 single), $44925.75 (1970 married), all $100000 nominal primary wages.
- Separate GPL Margin Stresser upstream checkout 65a3abfefb6f696ed3c5638fd1d108f473dd231b:
  five selected tests passed, 101 deselected. Not same-scenario parity with
  canonical ledger or permission to copy GPL source.

Full canonical regression run 48579386259: 413 tests passed, four warnings;
software-fixture demo independent account audits passed. This predates new
historical TAXSIM and rate-sensitive code in this continuation.
Added letf/tax/historical_taxsim.py: explicit hash-pinned local federal
estimator for 1960–2025, independent single/joint adult households, wages,
interest, dividends and signed capital gains; no inference of carryovers,
wash sales, historical Roth or complex household tax features. Native run
established three examples; new wrapper validation (3 anchors + 132 cases)
is queued, not asserted. No pre-2021 whole-ledger historical law certification.
Added separate LEAN .NET 10 upstream futures/option buying-power test job,
pinned commit 58c3d0e53eae4e39b51afab36c58bba6a5fdd680. It is fixture
testing only, not historical derivative tape verification. Testfolio MCP
requires Max account OAuth (https://testfol.io/mcp/); no permission to purchase
or bypass access. L-ETF repository connector returns 404; tested its public
formula instead of claiming native execution. Original private NAV bytes
remain inaccessible. No main merge, no historic source/threshold changes.

## Fresh issuer diagnostic continuation

Added scripts/validate_fresh_issuer_nav_2026.py at 73d75c88dde66e5322ed9607780f96ac8774cf0b and hosted job at fc65b81746e4126c9ce5009c74f4e18b821b72c1. It compares fixed-old parameters, 40bp scenario, and rate-sensitive published assumptions on 226 January–November 2026 NAV returns, using current ProShares NAV/cash and Nasdaq/FRED data. The November 2025 2:1 split precedes this interval; the issuer's November 3, 2026 split announcement does not list TQQQ. Cash sources are not final tax classification. Sources https://www.proshares.com/press-releases/proshares-announces-etf-share-splits5 and https://www.proshares.com/press-releases/proshares-announces-share-splits . No original private hashes replaced, no raw data artifact, no historical or prospective certification. Runtime receipts pending. Prior standalone three jobs and 413-test canonical regression succeeded; later code requires separate test receipt. The full original Yahoo reproduction run was in progress. No new default financing promotion or main merge.

## Original methodology reproduced; chronological robustness check

Run 48582385666 job 149279377342 completed successfully: current Yahoo adjusted prices and ^IRX through 2026-07-24, original first simulated-close CAGR convention. TQQQ 0.346288pp vs published 0.35, UPRO 0.566455 vs 0.57, QLD 0.297957 vs 0.30, SSO 0.297242 vs 0.30. All reproduce rounded published errors, not original raw hashes. Full-anchor fixed /252 biases 0.363607,0.544890,0.284477,0.306289 respectively; full-anchor calendar biases 0.268248,0.456685,0.238166,0.262972. SPXL original calculation not in upstream script. TaxCalc6.9.1 run 48578242577 job 149264489195: 192 cases, zero maximum absolute regular tax and NIIT differences; all nine jobs successful. Historical native adapter separate, extended 135-case execution not verified at this check.

Executed independent JS chronological study on current-vintage public price blobs TQQQ 1e2c8fe5d83ae6b15a434abc1c6b45c71cbc60e5, QQQ 24ce5c1eb9ddc049ce974c17080913577d6f02a2, QLD d3992da6fec72bffb99259d60496fec25ab66ef8, SPY 6fa4567e17d0444b00dbd3aa77c3d15b8b6c5f18, SSO 758ef6a93520613b66bef8df2c4a2dbacabfc8f2, DFF 5be680aa22e71bce5955802a8f43a8b69034a133. Rates lagged two trading sessions, 252/n annualization. Segments fixed before analysis; published coefficients remain full-history fitted. Earlier-only OLS residual model clips slope [0,2], intercept >=0, 504-observation minimum; not actual issuer financing or a truly prospective holdout. No current/future returns used in each expanding training window.

| TQQQ window | Returns | Fixed calendar bias pp | Published dynamic bias pp | Fixed trading /360 bias pp | Dynamic same calendar accrual bias pp | Prior-only fitted bias pp |
|---|---:|---:|---:|---:|---:|---:|
|2010–14|1229|-.847|+.204|-.326|-.079|NA|
|2015–19|1258|-.404|-.167|+.936|-1.991|+.752|
|2020–21|505|+1.546|+2.765|+2.340|+2.144|+1.971|
|2022–23|501|+.931|+.159|+2.846|-2.854|-.515|
|2024–25|502|+.796|-1.560|+5.685|-9.325|-1.252|
|2026 through Jul24|140|+1.328|-.227|+5.129|-6.229|+.014|

QLD fixed/dynamic biases in same six windows (-.368,.086),(-.256,-.049),(.417,.956),(.342,.121),(.192,-.428),(.312,-.043). SSO (-.261,.076),(.013,.098),(.652,.993),(.270,-.078),(.205,-.612),(.687,.187). Same-basis calendar dynamic materially worse at high rates, e.g. TQQQ 2024–25 -9.325pp. Both timing convention and spread contribute; don't attribute improvement to spread alone. Prior-only TQQQ wins two of five against fixed calendar on absolute CAGR bias. Published dynamic wins four of six TQQQ, four of six QLD, three of six SSO; unacceptable regime inconsistency. No replacement of default. Reproduction script scripts/validate_financing_regimes.py at 96b323031487f38868c71cfb27df135c0bf7054f and extended workflow at e103a4e71adbfb37b8dfe83238b9100addf9eaec. Separate native/issuer receipts remain pending or unavailable at check. No private data export or main merge.
