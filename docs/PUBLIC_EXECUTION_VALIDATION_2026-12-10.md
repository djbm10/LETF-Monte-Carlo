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
