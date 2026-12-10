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
