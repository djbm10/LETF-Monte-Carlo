"""Independent research-only LETF reconstruction benchmark.

Adapted from Muhammad Indra Adha, leveraged-etf-research,
scripts/task1b_sim_extension.py (blob 1c4ca4419800ee293a0123b3175ce3c8ad2d5968).
MIT notice: docs/licenses/leveraged-etf-research-MIT.txt.
No existing model, strategy, source catalog or acceptance gate is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252
SPREAD = 0.004
# The first four fees are the upstream study's assumptions, not dated issuer fees.
# SPXL is an explicit approximate assumption, not verified upstream configuration.
FUNDS = {
    "TQQQ": ("QQQ", 3, 0.0095),
    "UPRO": ("SPY", 3, 0.0092),
    "QLD": ("QQQ", 2, 0.0095),
    "SSO": ("SPY", 2, 0.0090),
    "SPXL": ("SPY", 3, 0.0095),
}
SOURCE_URL = (
    "https://github.com/amindraa05/leveraged-etf-research/"
    "blob/main/scripts/task1b_sim_extension.py"
)
REQUIRED = (
    "underlying_total_return_level", "actual_total_return_level",
    "existing_total_return_level", "annual_rate_known_before_return",
)


def upstream_simulate(idx: pd.Series, annual_rate: pd.Series, leverage: float,
                      expense_ratio: float, div_yield: float = 0.0) -> pd.Series:
    """Original upstream math, including its zero-rate fallback and omitted anchor.

    annual_rate is a decimal annual yield (e.g. 0.05); upstream loads IRX / 100.
    This function is only for reproducing the published methodology, not a
    point-in-time or source-certified calculation.
    """
    r = idx.pct_change(fill_method=None).dropna()
    rf_al = (annual_rate / TRADING_DAYS).reindex(r.index).ffill().fillna(0.0)
    rl = (leverage * (r + div_yield / TRADING_DAYS)
          - expense_ratio / TRADING_DAYS
          - (leverage - 1) * (rf_al + SPREAD / TRADING_DAYS))
    return (1 + rl.clip(lower=-1.0)).cumprod()


def _check(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Use a DatetimeIndex of exchange session closes.")
    if (frame.index.hasnans or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing or len(frame) < 3):
        raise ValueError("Need at least three distinct, ascending, nonmissing dates.")
    if frame.index.tz is not None or not frame.index.equals(frame.index.normalize()):
        raise ValueError("Use timezone-naive exchange session dates, not timestamps.")
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    values = frame.loc[:, list(REQUIRED)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Inputs must be finite; missing rates are never set to zero.")
    if (values[:, :2] <= 0).any():
        raise ValueError("Underlying and actual observed levels must be positive.")
    if (values[:, 2] < 0).any() or values[0, 2] <= 0:
        raise ValueError("Existing model must begin positive and never be negative.")
    zero = np.flatnonzero(values[:, 2] == 0)
    if len(zero) and (values[zero[0]:, 2] != 0).any():
        raise ValueError("Existing model must not revive after extinction.")


def reconstruct(frame: pd.DataFrame, leverage: float, expense_ratio: float,
                spread: float = SPREAD) -> pd.Series:
    """Matched-date challenger, using only caller-supplied pre-return known rates.

    No extra dividend assumption on a total-return proxy. Fees and financing
    follow the upstream /252 convention. A return at or below -100% is explicit
    modeled extinction, not evidence of a real fund closure.
    """
    _check(frame)
    if (not np.isfinite([leverage, expense_ratio, spread]).all()
            or leverage < 1 or expense_ratio < 0 or spread < 0):
        raise ValueError("Invalid model parameters.")
    r = frame["underlying_total_return_level"].astype(float).pct_change(
        fill_method=None).iloc[1:]
    rf = frame["annual_rate_known_before_return"].astype(float).iloc[1:]
    daily = (leverage * r - expense_ratio / TRADING_DAYS
             - (leverage - 1) * (rf + spread) / TRADING_DAYS)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        path = np.concatenate(([1.0], np.cumprod(np.maximum(1 + daily.to_numpy(), 0))))
    if not np.isfinite(path).all():
        raise ValueError("Nonfinite simulated level.")
    if (path[1:] == 0).any() and not (daily <= -1).any():
        raise ValueError("Numerical underflow is not economic extinction.")
    return pd.Series(path, index=frame.index, name="challenger")


def _metrics(actual: pd.Series, model: pd.Series, rolling: int = 252) -> dict:
    if not actual.index.equals(model.index) or len(actual) < 2:
        raise ValueError("Metrics require identical dated anchors.")
    actual = actual.astype(float) / float(actual.iloc[0])
    model = model.astype(float) / float(model.iloc[0])
    years = (actual.index[-1] - actual.index[0]).days / 365.25
    if years <= 0:
        raise ValueError("Nonpositive elapsed time.")
    ac = float(actual.iloc[-1] ** (1 / years) - 1)
    mc = float(model.iloc[-1] ** (1 / years) - 1)
    ad = float((actual / actual.cummax() - 1).min())
    md = float((model / model.cummax() - 1).min())
    ar = actual.pct_change(fill_method=None).iloc[1:]
    mr = model.pct_change(fill_method=None).iloc[1:]
    # After extinction there is no defined subsequent fund return.
    valid = (model.shift(1).iloc[1:] > 0)
    errors = (mr[valid] - ar[valid]).to_numpy(dtype=float)
    rolling_bias = None
    if len(actual) > rolling:
        dates = actual.index
        elapsed = np.array(
            [(dates[i] - dates[i - rolling]).days / 365.25
             for i in range(rolling, len(dates))]
        )
        a = actual.to_numpy()
        m = model.to_numpy()
        valid_window = m[:-rolling] > 0
        if valid_window.any():
            a_ratio = a[rolling:][valid_window] / a[:-rolling][valid_window]
            m_ratio = m[rolling:][valid_window] / m[:-rolling][valid_window]
            y = elapsed[valid_window]
            bias = 100 * (m_ratio ** (1 / y) - a_ratio ** (1 / y))
            rolling_bias = {
                "count": int(len(bias)), "median_pp": float(np.median(bias)),
                "max_absolute_pp": float(np.max(np.abs(bias))),
            }
    return {
        "start": actual.index[0].date().isoformat(),
        "end": actual.index[-1].date().isoformat(),
        "return_sessions": len(actual) - 1,
        "actual_cagr_pct": 100 * ac, "model_cagr_pct": 100 * mc,
        "signed_cagr_error_pp": 100 * (mc - ac),
        "absolute_cagr_error_pp": 100 * abs(mc - ac),
        "actual_max_drawdown_pct": 100 * ad,
        "model_max_drawdown_pct": 100 * md,
        "drawdown_error_pp": 100 * (md - ad),
        "daily_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "annualized_tracking_error_pct": (
            float(100 * errors.std(ddof=1) * np.sqrt(TRADING_DAYS))
            if len(errors) >= 2 else None
        ),
        "defined_return_sessions": int(len(errors)),
        "modeled_extinction": bool((model == 0).any()),
        "rolling_252_session_cagr_error": rolling_bias,
    }


def compare(frame: pd.DataFrame, ticker: str, *, expense_ratio: float | None = None,
            spread: float = SPREAD, evaluation_start: str | None = None) -> dict:
    """Compare the challenger and existing model on precisely the same dates.

    Existing model levels must be exported from a fixed run on the same input
    convention. No fitting or promotion is performed. A date split alone is
    NOT proof of unseen holdout evidence.
    """
    underlying, leverage, default_fee = FUNDS[ticker]
    fee = default_fee if expense_ratio is None else expense_ratio
    model = reconstruct(frame, leverage, fee, spread)
    actual = frame["actual_total_return_level"]
    existing = frame["existing_total_return_level"]
    report = {
        "ticker": ticker, "underlying_proxy": underlying,
        "leverage": leverage, "expense_ratio_assumption": fee,
        "financing_spread_assumption": spread,
        "status": "RESEARCH_ONLY_UNVALIDATED", "source": SOURCE_URL,
        "full_overlap": {"challenger": _metrics(actual, model),
                         "existing": _metrics(actual, existing)},
    }
    if evaluation_start is not None:
        start = pd.Timestamp(evaluation_start)
        pos = frame.index.searchsorted(start)
        if pos < 1 or pos >= len(frame):
            raise ValueError("Evaluation start must follow anchor and precede last return.")
        sl = slice(pos - 1, None)
        if model.iloc[pos - 1] <= 0 or existing.iloc[pos - 1] <= 0:
            raise ValueError("Cannot restart an extinguished path for evaluation.")
        report["evaluation_window_not_certified_holdout"] = {
            "challenger": _metrics(actual.iloc[sl], model.iloc[sl]),
            "existing": _metrics(actual.iloc[sl], existing.iloc[sl]),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, metavar="TICKER=CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-start", help="First return in retrospective window")
    parser.add_argument("--expense-ratio", action="append", default=[], metavar="TICKER=DECIMAL")
    parser.add_argument("--spread", type=float, default=SPREAD)
    args = parser.parse_args()
    fees = dict(item.split("=", 1) for item in args.expense_ratio)
    results = []
    seen = set()
    for item in args.input:
        ticker, filename = item.split("=", 1)
        if ticker not in FUNDS or ticker in seen:
            parser.error(f"Unsupported or duplicate ticker: {ticker}")
        seen.add(ticker)
        path = Path(filename)
        raw = path.read_bytes()
        from io import BytesIO
        frame = pd.read_csv(BytesIO(raw), parse_dates=["date"]).set_index("date")
        result = compare(frame, ticker, spread=args.spread,
                         expense_ratio=float(fees[ticker]) if ticker in fees else None,
                         evaluation_start=args.evaluation_start)
        result["input_sha256"] = hashlib.sha256(raw).hexdigest()
        results.append(result)
    if set(fees) - seen:
        parser.error("Expense override supplied for a fund without input.")
    report = {
        "status": "RESEARCH_ONLY_UNVALIDATED",
        "limitations": [
            "No source certification, no automatic gate changes, no forecast approval.",
            "Caller must verify session completeness, same return conventions, dated inputs, "
            "rate publication times, model version and legal source rights.",
            "SPXL default fee is illustrative; all default fees are fixed assumptions.",
        ],
        "funds": results,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as output:
        output.write(encoded)
    print(args.output)


if __name__ == "__main__":
    main()
