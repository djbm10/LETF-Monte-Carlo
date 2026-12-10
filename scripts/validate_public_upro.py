"""UPRO matched-market-price diagnostic on a separate, shorter public history.

No raw data exported. Inputs are immutable public Git blobs; not issuer NAV.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validate_public_fund_challengers import get_blob, REPO, BLOBS
from letf.reconstruction import SourceRecord, daily_reset_returns, reconstruction_errors
from hashlib import sha256


def run():
    provider = "xjcarter/data"
    hashes = {"UPRO": "9fa94e877c68947d87dcf19ec95803ae875194dc",
              "SPY": "5a17de0b52ed8941aacc2ba16bdc96d7c1073cff"}
    levels = {}
    raw_hashes = {}
    for name, digest in hashes.items():
        raw = get_blob(provider, digest)
        raw_hashes[name] = sha256(raw).hexdigest()
        df = pd.read_csv(BytesIO(raw))
        series = pd.Series(df["Adj Close"].to_numpy(float),
                           index=pd.DatetimeIndex(pd.to_datetime(df.Date)))
        if (not series.index.is_unique or not series.index.is_monotonic_increasing
                or not np.isfinite(series).all() or (series <= 0).any()):
            raise ValueError("Invalid market price source")
        levels[name] = series.loc["2019-12-27":"2022-11-18"]
    a,b = levels["UPRO"], levels["SPY"]
    if not a.index.equals(b.index):
        raise ValueError("Price sessions must match exactly")
    raw = get_blob(REPO, BLOBS["RATE"])
    raw_hashes["RATE"] = sha256(raw).hexdigest()
    rates = pd.read_csv(BytesIO(raw), sep="\t")
    rate_index = pd.to_datetime(rates["Date"], format="%m/%d/%Y %H:%M:%S").dt.normalize()
    rate_series = pd.Series(rates.Rate.to_numpy(float)/100, index=pd.DatetimeIndex(rate_index))
    actual = a.pct_change(fill_method=None).loc["2020-01-02":]
    benchmark = b.pct_change(fill_method=None).loc[actual.index]
    lagged = rate_series.reindex(a.index).shift(2).loc[actual.index]
    elapsed = a.index.to_series().diff().dt.days.loc[actual.index]
    if len(actual)!=728 or lagged.isna().any():
        raise ValueError("Unexpected price/rate coverage")
    source = SourceRecord(provider="Third-party public adjusted-price history",
        url=f"https://github.com/{provider}", retrieved_at="runtime",
        publication_vintage=hashes["SPY"], sha256=raw_hashes["SPY"],
        first_observation="2019-12-27", currency="USD",
        convention="Adjusted market price, not independently verified total return NAV",
        frequency="daily",fees_embedded=True)
    kwargs = dict(annual_fee=.0092, funding_rate_at_previous_close=lagged,
                  borrowing_spread=.004, source=source)
    fixed = daily_reset_returns(benchmark,3,**kwargs)["return"]
    calendar = daily_reset_returns(benchmark,3,elapsed_calendar_days=elapsed,**kwargs)["return"]
    return {"status":"INSPECTED_PUBLIC_PROXY_NOT_CERTIFIED","fund":"UPRO",
            "period":"2020-01-02 through 2022-11-18","data_blobs":dict(hashes,RATE=BLOBS["RATE"]),
            "data_sha256":raw_hashes,"fixed":reconstruction_errors(actual,fixed),
            "calendar":reconstruction_errors(actual,calendar),
            "promotion":"BLOCKED: proxy price source, no untouched evaluation or exact issuer benchmark"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report=run()
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))
