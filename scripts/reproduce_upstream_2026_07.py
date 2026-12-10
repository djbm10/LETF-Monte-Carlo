"""Reproduce upstream July 24 2026 validation on local upstream-format files.

Original source: Muhammad Indra Adha, MIT, f9a7bd15140abfceb4dbc6ed376253c363bcc15e.
Uses the original calendar CAGR and its first-return anchor convention.
The anchor-consistent comparison is reported separately. Raw market data
must remain local; a newly downloaded vintage is NOT the original vintage.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2026-07-24")
FUNDS = {
    "TQQQ": ("QQQ",3,.0095,"2010-02-11",.35),
    "UPRO": ("SPY",3,.0092,"2009-06-25",.57),
    "QLD": ("QQQ",2,.0095,"2006-06-21",.30),
    "SSO": ("SPY",2,.0090,"2006-06-21",.30),
}
# SPXL is reported by audit.html but absent from the original four-fund loop.
# Its fee and exact start convention must be confirmed separately.


def read_level(data, ticker):
    p = data / (ticker.replace("^","_") + ".csv")
    raw = p.read_bytes()
    frame = pd.read_csv(p, parse_dates=["date"], index_col="date")
    series = frame.adjclose.astype(float).dropna().loc[:CUTOFF]
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Invalid observation dates")
    if not np.isfinite(series).all():
        raise ValueError("Nonfinite price/rate")
    return series, hashlib.sha256(raw).hexdigest()


def cagr(level):
    years = (level.index[-1]-level.index[0]).days/365.25
    if years<=0 or level.iloc[0]<=0 or level.iloc[-1]<0:
        raise ValueError("Invalid CAGR inputs")
    return float((level.iloc[-1]/level.iloc[0])**(1/years)-1)


def comparison(actual, base, annual_rates, leverage, fee, start):
    dates = actual.index.intersection(base.index)
    dates = dates[(dates >= pd.Timestamp(start)) & (dates<=CUTOFF)]
    if len(dates)<504 or dates[0]!=pd.Timestamp(start) or dates[-1]!=CUTOFF:
        raise ValueError("Incomplete inception-to-cutoff coverage")
    a,b = actual.loc[dates],base.loc[dates]
    if (a<=0).any() or (b<=0).any():
        raise ValueError("Nonpositive adjusted prices")
    underlying=b.pct_change(fill_method=None).iloc[1:]
    r=annual_rates.reindex(underlying.index).ffill()
    # Original source fills missing initial rates with zero. Keep exact
    # reproduction separate and count affected observations explicitly.
    original=leverage*underlying-fee/252-(leverage-1)*(r.fillna(0)+.004)/252
    simulated=(1+original.clip(lower=-1)).cumprod()
    legacy_a=cagr(a.iloc[1:]);legacy_s=cagr(simulated)
    anchored=pd.concat([pd.Series([1.],index=dates[:1]),simulated])
    fixed_a=cagr(a);fixed_s=cagr(anchored)
    result={"n_returns":len(underlying),"start":str(dates[0].date()),
            "end":str(dates[-1].date()),"legacy_actual_cagr":legacy_a,
            "legacy_simulated_cagr":legacy_s,"legacy_bias_pp":100*(legacy_s-legacy_a),
            "anchor_consistent_actual_cagr":fixed_a,"anchor_consistent_simulated_cagr":fixed_s,
            "anchor_consistent_bias_pp":100*(fixed_s-fixed_a),
            "raw_rate_missing_sessions":int(annual_rates.reindex(underlying.index).isna().sum()),
            "zero_fallback_sessions":int(r.isna().sum())}
    # Compare alternative calendar-day financing with no selection on result.
    # Use the same rate observations for attribution; this is not PIT.
    elapsed=b.index.to_series().diff().dt.days.iloc[1:]
    calendar=leverage*underlying-fee*elapsed/365-(leverage-1)*(r.fillna(0)+.004)*elapsed/360
    path=pd.concat([pd.Series([1.],index=dates[:1]),(1+calendar.clip(lower=-1)).cumprod()])
    result["calendar_anchor_consistent_bias_pp"]=100*(cagr(path)-fixed_a)
    return result


def run(data, vintage):
    rates,rate_hash=read_level(data,"^IRX")
    rates=rates/100
    hashes={"^IRX":rate_hash}; out={}
    for ticker,(base,lev,fee,start,published) in FUNDS.items():
        a,hashes[ticker]=read_level(data,ticker)
        b,hashes[base]=read_level(data,base)
        row=comparison(a,b,rates,lev,fee,start)
        row["published_rounded_bias_pp"]=published
        row["difference_from_published_pp"]=row["legacy_bias_pp"]-published
        out[ticker]=row
    return {"status":"REPLICATION_CURRENT_OR_CALLER_VINTAGE_NOT_CERTIFIED",
            "input_vintage":vintage,"cutoff":str(CUTOFF.date()),"input_sha256":hashes,
            "original_data_vintage_verified":False,"funds":out,
            "SPXL":"Published 0.66pp only; original script does not compute SPXL",
            "promotion":"BLOCKED: original vendor bytes and prospective evidence not available"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--vintage",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=run(a.data,a.vintage)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))
