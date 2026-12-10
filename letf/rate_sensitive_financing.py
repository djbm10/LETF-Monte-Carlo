"""Explicit research-only rate-sensitive financing challenger.

Formula documented at https://l-etf.com/faq (observed 2026-12-10).
Parameters from its retrospective fit, not actual issuer contract terms.
Do not use these as a default or label this an independent holdout.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RateSensitiveSpread:
    slope: float
    intercept: float
    rate_cap: float = .06
    above_cap_slope: float = .4286

    def __post_init__(self):
        values=(self.slope,self.intercept,self.rate_cap,self.above_cap_slope)
        if not np.isfinite(values).all() or min(self.slope,self.rate_cap,self.above_cap_slope)<0:
            raise ValueError("Invalid spread assumptions")

    def annual_spread(self, rates):
        """Annual decimal APR; supply rate known before the modeled return."""
        if not isinstance(rates,pd.Series) or not rates.index.is_unique or not rates.index.is_monotonic_increasing:
            raise ValueError("Ordered unique dated rate Series required")
        if not np.isfinite(rates.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite rates")
        return (self.slope*rates.clip(upper=self.rate_cap)+self.intercept+
                self.above_cap_slope*(rates-self.rate_cap).clip(lower=0)).clip(lower=0)


# Snapshot of published coefficients; not prospective parameters.
PUBLIC_INSPECTED_COEFFICIENTS = {
    "TQQQ": RateSensitiveSpread(.8192,.00059),
    "QLD": RateSensitiveSpread(.7092,.00073),
    "SSO": RateSensitiveSpread(.7351,.00172),
    "UPRO": RateSensitiveSpread(.7347,.00364),
}


def replay_published_style(benchmark_returns, rates, *, leverage, annual_fee, spread):
    """Published daily /360 borrowing /252 fee style, with absorbing NAV zero.

    Uses caller-supplied benchmark and lagged rates, NOT L-ETF proprietary data
    or the exact fitted engine. No actual fund, signal or fee inference.
    For calendar-day economic stress, callers may instead pass annual_spread
    to canonical daily_reset_returns along with elapsed_calendar_days.
    """
    from letf.reconstruction import daily_series
    daily_series(benchmark_returns,"benchmark",allow_total_loss=False)
    if not benchmark_returns.index.equals(rates.index):
        raise ValueError("Exact aligned benchmark and funding rate dates required")
    if not np.isfinite([leverage,annual_fee]).all() or leverage<1 or annual_fee<0:
        raise ValueError("Long leverage >=1 and nonnegative fee required")
    annual_spread=spread.annual_spread(rates)
    result=leverage*benchmark_returns-annual_fee/252-(leverage-1)*(rates+annual_spread)/360
    failed=np.flatnonzero(result.to_numpy()<=-1)
    if len(failed):
        i=failed[0]
        result.iloc[i]=-1.
        result.iloc[i+1:]=0.
    return result
