# Public tool validation: December 10, 2026

## Executed historical diagnostic

In this session the daily price and short-rate series were read from
bumbeishvili/tqqq.networthcast.com, data/README.md and seven exact Git blobs
listed in scripts/run_public_tool_validation.py. Its author describes the
post-inception portion as Yahoo Finance split/dividend-adjusted closes and
short-rates.tsv as FRED DFF (percent per year; TB3MS before DFF). No
pre-inception synthetic observations were used. No raw data redistributed.
These are independently acquired, not the original private issuer NAV series.
The source assertions and full session completeness have not been certified.

The actual daily reconstruction math was executed in a JS runtime using
matched fund and underlying dates, a 2-calendar-day lag on rates, and at most
7 further calendar days of backward rate lookup. All three methods include
the starting price anchor; each return compounds multiplicatively. Baseline
TQQQ uses old fixed fee 0.86%, spread 0.0191253%, ACT/365 fee and ACT/360
financing. Other baseline proxy funds use the same fees/spread as the 40bp
challenger and differ in accrual convention only. These other baselines
are not independently frozen fund-specific existing-engine calibrations.
The 40bp method uses /252, 0.95% TQQQ/QLD/SPXL fee, 0.90% SSO fee.
SPXL fee is illustrative. The alternative source's 65bp TQQQ method uses
0.88% fee and /252. Its spread was calibrated on historical overlap by the
source author, so none of these comparisons proves unseen performance.

Signed annualized CAGR error (percentage points):

| Fund | Window | Returns | Baseline proxy | 40bp | 65bp |
|---|---|---:|---:|---:|---:|
| TQQQ | 2015–19 | 1257 | +0.83536 | -0.30080 | -0.89945 |
| TQQQ | 2020–25 | 1507 | +2.22128 | +1.24868 | +0.68633 |
| TQQQ | 2026 to Nov 24 | 225 | +1.49017 | +0.79692 | +0.41737 |
| QLD | 2015–19 | 1257 | -0.20463 | -0.16982 | n/a |
| QLD | 2020–25 | 1507 | +0.31395 | +0.39693 | n/a |
| QLD | 2026 to Nov 24 | 225 | +0.22352 | +0.26725 | n/a |
| SSO | 2015–19 | 1257 | +0.01054 | +0.04285 | n/a |
| SSO | 2020–25 | 1507 | +0.35292 | +0.43157 | n/a |
| SSO | 2026 to Nov 24 | 225 | +0.43344 | +0.48652 | n/a |
| SPXL | 2015–19 | 1257 | +0.21582 | +0.28324 | n/a |
| SPXL | 2020–25 | 1507 | +0.81419 | +0.97113 | n/a |
| SPXL | 2026 to Nov 24 | 225 | +0.64859 | +0.74644 | n/a |

Actual TQQQ market-price CAGR was 30.14069% in 2020–25, baseline
32.36198%, 40bp 31.38937%, 65bp 30.82702%. RMSE respectively
0.0022248221, 0.0022098108, 0.0022093390 for baseline/40bp/65bp.
The 65bp reduces absolute CAGR error 69% relative to the baseline proxy
in that window but is worse than baseline in 2015–19. For 2026, 40bp
RMSE 0.00180410 is worse than baseline 0.00180312, and 65bp drawdown
error magnitude 0.57484pp is worse than baseline 0.26819pp. Neither
challenger dominates across all windows/metrics. UPRO is absent from this
public data source. TQQQ official inspected 2020–25 issuer NAV +2.427082pp
error and original 504-session gate remain unchanged. The 2026 period has
only 225 public return sessions; original official diagnostic had 226.
These are distinct studies. No core/default model promotion.

## Hosted independent execution

New optional diagnostic runner and read-only-permission GitHub workflow
attempt isolated installs of ten pinned Python packages, execute public
historical formula and SMA200/ARCH input studies, 192 synthetic Tax-Calculator
cases, and synthetic or public-source smoke checks for other libraries.
The N-PORT example checks parsing a known series; it has no swap positions
and does not validate actual TQQQ financing. Transitive versions are logged,
not prelocked. See workflow receipts for actual install/execution status.
No private snapshots uploaded, no paid data or live trades. None of the
synthetic comparisons is an end-to-end tax, derivative, or forecasting
validation. A smoke success is not proof of superiority.

LEAN, NBER TAXSIM, Testfolio, Testfol Margin Stresser and L-ETF remain
separate-engine exchange interfaces requiring independent execution and
legitimate source inputs. No claim they were installed. Local environment
in this session lacked all ten optional dependencies and could not resolve
GitHub or retrieve packages. Exact private archives and original model
source snapshots remain on the user's machine; see REPRODUCE.md for recovery.
The frozen data and validated financial rules are not altered.

## Required local follow-through before a default change

Run the same candidate on original issuer NAV total returns and dated
benchmark/funding/fee inputs with immutable hashes, including UPRO. Use
the existing source-certified reconstruction and prospective protocol,
not a retrospectively optimized spread. Run existing frozen regression
suite and compare actual daily errors, drawdowns and terminal wealth,
then require genuinely new eligible outcomes and all original gates.
For tax and derivatives compare shared supported definitions and verify
extended legal/data scopes before adopting changes. No winner is asserted.
