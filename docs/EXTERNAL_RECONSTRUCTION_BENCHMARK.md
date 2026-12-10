# Independent external LETF reconstruction benchmark

Research-only companion to the canonical laboratory. No existing calculation,
strategy, source snapshot, tax rule, forecast, or acceptance gate is changed.
Base: source-integrity branch (PR42), preserving the PR41 research laboratory.
No ranking, certification or production promotion is authorized by this study.

## Source and scope

- Muhammad Indra Adha, [leveraged-etf-research](https://github.com/amindraa05/leveraged-etf-research).
- [Original reconstruction](https://github.com/amindraa05/leveraged-etf-research/blob/main/scripts/task1b_sim_extension.py),
  blob 1c4ca4419800ee293a0123b3175ce3c8ad2d5968.
- [MIT license](licenses/leveraged-etf-research-MIT.txt).
- [Published audit](https://amindraa05.github.io/leveraged-etf-research/audit.html):
  reported absolute annualized CAGR gaps QLD 0.30pp, SSO 0.30pp, TQQQ
  0.35pp, UPRO 0.57pp, SPXL 0.66pp. These are author-reported full-life
  adjusted-market-price results, not verified results of this branch.
- The inspected original script validates four funds; SPXL is reported on
  the audit page, but its exact fee assumption has not been independently verified.

The upstream formula is L * daily adjusted-close proxy return - ER/252 -
(L-1) * (T-bill annual decimal yield + 0.004)/252. The 40 bp spread is a
hypothesis, not observed historical swap financing. Adjusted proxy returns
already include distributions and proxy fees; do not add dividends twice.
The separate upstream_simulate function preserves original zero-fill and
first-return anchor behavior for reproduction only. The matched-date challenger
adds the initial anchor, requires finite pre-return-known rates, reports
extinction, and refuses invalid inputs. It does not claim to improve results.

## Run locally against authorized existing data

Create a NEW CSV per fund from the existing laboratory's fixed model output
and authorized source snapshots. Keep raw vendor data local. Required columns:

    date,underlying_total_return_level,actual_total_return_level,existing_total_return_level,annual_rate_known_before_return

Date = exchange session close date, ascending and unique. All three level
series must use the same exact session dates and economically comparable
total-return convention, e.g. compare actual NAV total return (including
cash distributions) and modeled total return, not NAV price versus adjusted
market price. Rate is annual decimal (0.05 = 5%) known BEFORE the close-to-close
return interval begins, aligned by the caller with a documented publication
lag; no same-day future quote and no zero-fill. The first row is an anchor.
Check exchange calendar completeness and data rights separately. Record
the source catalog IDs, model commit and all fee/funding conventions alongside
the report. The CSV loader does not certify those facts or automate extraction
from private source bundles.

    python -m letf.external_reconstruction \
      --input TQQQ=private/TQQQ.csv --input UPRO=private/UPRO.csv \
      --input QLD=private/QLD.csv --input SSO=private/SSO.csv \
      --input SPXL=private/SPXL.csv \
      --output audit-output/new-external-reconstruction.json

Output parent must already exist; existing output files are not overwritten.
Optional --expense-ratio SPXL=DECIMAL (repeatable) and --spread DECIMAL are
explicit assumptions; do not tune on evaluation dates. Default SPXL fee
0.95% is illustrative only. Other fixed defaults reproduce the upstream
four-fund assumptions, not historical fee schedules. A dated fee schedule
is a distinct later challenger, not a silent replacement.

Optional --evaluation-start YYYY-MM-DD compares subsequent returns with the
previous session's common anchor. This is a retrospective evaluation window,
not a certified holdout. 2020–25 TQQQ and the inspected 2026 diagnostic remain
inspected. Freeze model/source/fee assumptions before genuinely new data
become available; never relabel previously inspected periods as unseen.

## Evaluate

The JSON reports each model's same-window actual/model CAGR, signed and
absolute CAGR error in percentage points, maximum drawdown, daily RMSE,
annualized tracking error, 252-session rolling CAGR error, and extinction.
A source hash identifies the input bytes. Daily RMSE is in return units
(0.01 = 1%); tracking error is percent annualized. The rolling statistic is
descriptive and its overlapping windows are not independent.

First run the exact known 2020–25 TQQQ diagnostic dates on both engines;
reconcile proxy definitions, dated fees and borrowing assumptions before
interpreting any gap. Also compare all five funds over identical overlap
windows per fund and document cross-fund differences. Test prospective
periods using the existing preregistration and acceptance process; a small
terminal CAGR error alone is insufficient. No approval or automatic selection.

## Tests and limitations

    python -m pytest -q tests/test_external_reconstruction.py

No data download, backtest run, private input export, or change to canonical
reconstruction is implied by this implementation. Existing model levels
must be supplied from the existing engine; automatic source-bundle adapter
and real-data comparisons remain follow-up engineering/evidence work. The
upstream other strategies, Indonesian tax, and derivative cost approximations
are intentionally not imported into the US account ledger.
