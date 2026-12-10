"""Opt-in research adapters for external public finance libraries.

Never used by the canonical simulator. All data are caller-supplied; no
downloads, installation, orders, credentials or model promotion here.
Pin the installed distribution version explicitly for each run.
"""
from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from math import exp, isfinite, sqrt
from pathlib import Path
from hashlib import sha256
import tempfile

import numpy as np
import pandas as pd


def dependency(distribution, module, expected_version):
    if not expected_version or version(distribution) != expected_version:
        raise ValueError(f"Exact installed version of {distribution} must match pin")
    return import_module(module)


def _dated(frame, minimum=3):
    idx = frame.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.hasnans
            or not idx.is_unique or not idx.is_monotonic_increasing
            or len(idx) < minimum):
        raise ValueError("Need unique, increasing, nonmissing dates")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Missing/nonfinite inputs are unsupported")


def _report(tool, pin, **payload):
    return {"tool": tool, "version": pin, "status": "RESEARCH_ONLY_UNVALIDATED",
            **payload}


def option_prices(*, spot, strike, years, rate, dividend_yield, volatility,
                  flag, quantlib_version, vollib_version):
    """Independent European BSM values, not executable American LEAPS prices."""
    numbers = (spot, strike, years, rate, dividend_yield, volatility)
    if not all(isfinite(x) for x in numbers) or min(spot, strike, years, volatility) <= 0:
        raise ValueError("Positive S, K, T, volatility and finite rates required")
    if flag not in ("c", "p"):
        raise ValueError("flag must be c or p")
    ql = dependency("QuantLib", "QuantLib", quantlib_version)
    vb = dependency("vollib", "vollib.black_scholes_merton", vollib_version)
    typ = ql.Option.Call if flag == "c" else ql.Option.Put
    discount = exp(-rate * years)
    forward = spot * exp((rate - dividend_yield) * years)
    qprice = float(ql.blackFormula(typ, strike, forward,
                                   volatility * sqrt(years), discount))
    vprice = float(vb.black_scholes_merton(flag, spot, strike, years,
                                           rate, volatility, dividend_yield))
    if not all(isfinite(x) and x >= 0 for x in (qprice, vprice)):
        raise ValueError("Invalid theoretical option price")
    return _report("QuantLib+vollib", {"QuantLib": quantlib_version, "vollib": vollib_version},
                   quantlib_price=qprice, vollib_price=vprice,
                   absolute_difference=abs(qprice-vprice),
                   scope="European, constant rates/volatility/yield; no quote/exercise validation")


def bootstrap_diagnostic(training, *, training_end, expected_version):
    """ARCH optimal block lengths on explicitly bounded complete training rows."""
    _dated(training, minimum=30)
    if training.index[-1] > pd.Timestamp(training_end):
        raise ValueError("Training data beyond declared cutoff")
    if (training.std() <= 0).any():
        raise ValueError("Constant series cannot identify block length")
    arch = dependency("arch", "arch.bootstrap", expected_version)
    result = arch.optimal_block_length(training)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Unidentified block length")
    return _report("arch", expected_version, training_end=str(training_end),
                   rows=len(training), optimal_block_lengths=result.to_dict(orient="index"),
                   scope="Marginal block-length sensitivity, no forecast promotion")


def sma200_returns(frame, *, leverage, expense_ratio, spread, expected_version):
    """Third-party reconstruction on the exact PR43 input convention."""
    from letf.external_reconstruction import reconstruct, _metrics
    local = reconstruct(frame, leverage, expense_ratio, spread)
    pkg = dependency("sma200-bt", "sma200_bt", expected_version)
    underlying = frame["underlying_total_return_level"].pct_change(fill_method=None).iloc[1:]
    rates = frame["annual_rate_known_before_return"].iloc[1:]
    result = pkg.synthetic_letf_returns(
        underlying, leverage=leverage, expense_ratio=expense_ratio,
        borrow_rate=rates, borrow_spread=spread)
    if not isinstance(result, pd.Series) or not result.index.equals(underlying.index):
        raise ValueError("External return dates mismatch")
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("External returns nonfinite")
    external = pd.Series(np.r_[1., np.cumprod(np.maximum(1+result.to_numpy(), 0))],
                         index=frame.index)
    if not np.isfinite(external.to_numpy()).all():
        raise ValueError("Invalid external path")
    actual = frame["actual_total_return_level"]
    return _report("sma200-bt", expected_version,
                   external=_metrics(actual, external), local=_metrics(actual, local))


def vectorbt_replay(open_prices, close_prices, prior_close_targets, *,
                    initial_cash, fees, expected_version):
    """Pretax long/cash, one asset; shift targets by one row for next-open fills.

    Inputs are hypothetical split-consistent levels; dividends, tax, settlement
    and cash interest are deliberately excluded from this independent check.
    """
    _dated(open_prices)
    _dated(close_prices)
    _dated(prior_close_targets)
    if not open_prices.index.equals(close_prices.index) or not open_prices.index.equals(prior_close_targets.index):
        raise ValueError("Exact shared sessions required")
    if ((open_prices <= 0).any() or (close_prices <= 0).any()
            or not prior_close_targets.between(0, 1).all()
            or not isfinite(initial_cash) or initial_cash <= 0
            or not isfinite(fees) or not 0 <= fees < 1):
        raise ValueError("Invalid long/cash replay assumptions")
    vbt = dependency("vectorbt", "vectorbt", expected_version)
    pf = vbt.Portfolio.from_orders(
        close_prices, size=prior_close_targets.shift(1),
        size_type="targetpercent", price=open_prices, val_price=open_prices,
        direction="longonly", init_cash=initial_cash, fees=fees)
    path = pf.value()
    if not path.index.equals(close_prices.index) or not np.isfinite(path.to_numpy()).all():
        raise ValueError("Unexpected vectorbt path")
    return path


def cvx_fixed_weights(forward_returns, targets, *, initial_cash, expected_version):
    """Zero-cost fixed-weight comparison with explicit forward period returns.

    Last row is a finite dummy return used only as terminal valuation timestamp.
    No downloaded market data, forecasts, taxes, or transaction costs.
    """
    _dated(forward_returns)
    if (forward_returns <= -1).any().any() or forward_returns.columns[-1] != "USDOLLAR":
        raise ValueError("Returns > -100%, USDOLLAR last column required")
    if (not targets.index.equals(forward_returns.columns)
            or not np.isfinite(targets.to_numpy()).all()
            or (targets < 0).any() or not np.isclose(targets.sum(), 1)
            or not isfinite(initial_cash) or initial_cash <= 0):
        raise ValueError("Fully funded aligned long/cash weights required")
    cvx = dependency("cvxportfolio", "cvxportfolio", expected_version)
    with tempfile.TemporaryDirectory() as temp:
        simulator = cvx.MarketSimulator(
            returns=forward_returns, costs=(), min_history=pd.Timedelta(0),
            base_location=Path(temp), cash_key="USDOLLAR")
        result = simulator.backtest(cvx.FixedWeights(targets),
            start_time=forward_returns.index[0], end_time=forward_returns.index[-1],
            initial_value=initial_cash)
    path = result.v
    if not np.isfinite(path.to_numpy()).all():
        raise ValueError("Unexpected CVX path")
    return path


def taxrebalance_proposal(lots_csv, prices, targets, covariance, *, cash,
                           max_tracking_error, max_turnover_fraction,
                           trading_cost_bps, expected_version):
    """Independent hypothetical rebalance suggestion, never sent to ledger/broker."""
    pkg = dependency("taxrebalance", "taxrebalance", expected_version)
    portfolio = pkg.Portfolio.from_tax_lots(str(lots_csv), prices=prices, cash=cash)
    # The public solver expects a numeric matrix in its portfolio ticker order.
    # A labeled frame or nested mapping is safer than implicit caller ordering.
    if isinstance(covariance, (pd.DataFrame, dict)):
        cov = pd.DataFrame(covariance)
        tickers = list(portfolio.prices)
        if set(cov.index) != set(tickers) or set(cov.columns) != set(tickers):
            raise ValueError("Covariance labels must match portfolio tickers")
        covariance = cov.loc[tickers, tickers].to_numpy(dtype=float)
    result = pkg.rebalance(portfolio, target_weights=targets, covariance=covariance,
        tax_policy=pkg.UnitedStatesLots(), config=pkg.RebalanceConfig(
            max_tracking_error=max_tracking_error,
            max_turnover_fraction=max_turnover_fraction,
            trading_cost_bps=trading_cost_bps))
    return result  # caller may inspect summary or export proposed trades


def policyengine_tax(situation, *, year, expected_version):
    """Caller-authored fictional household; not a full LETF ledger comparison."""
    pkg = dependency("policyengine-us", "policyengine_us", expected_version)
    sim = pkg.Simulation(situation=situation)
    output = {}
    for field in ("income_tax", "state_income_tax"):
        value = np.asarray(sim.calculate(field, year), dtype=float)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {field}")
        output[field] = value.tolist()
    return _report("PolicyEngine US", expected_version, year=year, **output,
                   scope="Household tax model; inspect credits and entity scope separately")


def nport_swaps(xml_path, *, expected_series_id, expected_version):
    """Parse locally saved SEC N-PORT XML; preserve raw filing hash.

    Snapshot evidence only: no assumption of daily swap exposure or rates.
    """
    pkg = dependency("edgartools", "edgar.funds.reports", expected_version)
    raw = Path(xml_path).read_bytes()
    parsed = pkg.FundReport.parse_fund_xml(raw.decode("utf-8-sig"))
    report = pkg.FundReport(**parsed)
    if report.series_id != expected_series_id:
        raise ValueError("SEC fund series mismatch")
    return _report("EdgarTools", expected_version, series_id=report.series_id,
                   reporting_period=str(report.reporting_period),
                   source_sha256=sha256(raw).hexdigest(),
                   swaps=report.swaps_data().to_json(orient="records", date_format="iso"),
                   scope="Reported holdings snapshot; verify SEC accession and publication time separately")
