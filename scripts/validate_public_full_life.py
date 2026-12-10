"""Reproduce the full-life public proxy and rate-sensitive diagnostics.

No raw prices exported. This is a retrospective use of current-vintage market
prices, not issuer NAV or exact upstream ^IRX. SPXL expense is illustrative.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from validate_public_fund_challengers import load_all, BLOBS
from reproduce_upstream_2026_07 import comparison, FUNDS, CUTOFF
from letf.rate_sensitive_financing import PUBLIC_INSPECTED_COEFFICIENTS, replay_published_style
from letf.reconstruction import daily_reset_returns, reconstruction_errors, SourceRecord


def run():
    data, hashes=load_all()
    out={}
    funds={**FUNDS,"SPXL":("SPY",3,.0095,"2008-11-05",.66)}
    for ticker,(base,lev,fee,start,published) in funds.items():
        if ticker not in data:
            continue  # UPRO separate shorter dataset in validate_public_upro.py
        rates=data["RATE"]/100
        actual=data[ticker].loc[start:CUTOFF]
        benchmark=data[base].loc[start:CUTOFF]
        if not actual.index.equals(benchmark.index):
            raise ValueError("Price sessions differ")
        row=comparison(actual,benchmark,rates,lev,fee,start)
        row["reported_other_author_bias_pp"]=published
        row["rate_reference"]="same-date DFF proxy; hindsight attribution only"
        if ticker in PUBLIC_INSPECTED_COEFFICIENTS:
            aligned=rates.reindex(actual.index).shift(2)
            rr=benchmark.pct_change(fill_method=None).iloc[2:]
            ar=actual.pct_change(fill_method=None).iloc[2:]
            elapsed=actual.index.to_series().diff().dt.days.iloc[2:]
            rate=aligned.iloc[2:]
            source=SourceRecord(provider="Third-party public adjusted market price history",
                url="https://github.com/bumbeishvili/tqqq.networthcast.com",
                retrieved_at="runtime",publication_vintage=BLOBS[base],
                sha256=hashes[base],first_observation=start,currency="USD",
                convention="Adjusted price proxy, not issuer NAV",frequency="daily",
                fees_embedded=True)
            static=daily_reset_returns(rr,lev,annual_fee=fee,
                funding_rate_at_previous_close=rate,borrowing_spread=.004,
                elapsed_calendar_days=elapsed,source=source)["return"]
            dynamic=replay_published_style(rr,rate,leverage=lev,annual_fee=fee,
                spread=PUBLIC_INSPECTED_COEFFICIENTS[ticker])
            row["lagged_rate_comparisons"]={}
            for name,lo,hi in [("full",start,"2026-07-24"),("2020_25","2020-01-02","2025-12-31")]:
                row["lagged_rate_comparisons"][name]={
                    "canonical":reconstruction_errors(ar.loc[lo:hi],static.loc[lo:hi]),
                    "dynamic":reconstruction_errors(ar.loc[lo:hi],dynamic.loc[lo:hi])}
        out[ticker]=row
    return {"status":"INSPECTED_RETROSPECTIVE_ONLY","source_blobs":BLOBS,
            "source_sha256":hashes,"funds":out,
            "promotion":"BLOCKED: no original vendor vintage or independent holdout"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=run()
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))
