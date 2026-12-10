"""Fresh, current-vintage issuer NAV diagnostic; never overwrites original studies.

2026 only: published November 2025 split precedes this interval, November 2026
split announcement does not include TQQQ. No inference of tax classification.
Run only on authorized public inputs; do not redistribute raw responses.
"""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
from letf.fund_nav import issuer_nav_returns
from letf.reconstruction import SourceRecord,daily_reset_returns,reconstruction_errors
from letf.rate_sensitive_financing import PUBLIC_INSPECTED_COEFFICIENTS,replay_published_style

URLS={
 "nav":"https://accounts.profunds.com/etfdata/ByFund/TQQQ-historical_nav.csv",
 "cash":"https://www.proshares.com/api/distributionsummary/?fund=TQQQ&year=2026",
 "index":"https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQXNDX&cosd=2025-12-20&coed=2026-11-24",
 "rate":"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF&cosd=2025-12-20&coed=2026-11-24",
}
START,END="2026-01-01","2026-11-24"


def fetch():
    raw={}
    for name,url in URLS.items():
        req=Request(url,headers={"User-Agent":"Mozilla/5.0"})
        with urlopen(req,timeout=30) as r:
            raw[name]=r.read()
    return raw


def fred(raw):
    df=pd.read_csv(BytesIO(raw))
    s=pd.Series(pd.to_numeric(df.iloc[:,1],errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df.iloc[:,0])))
    if not s.index.is_unique or not s.index.is_monotonic_increasing:
        raise ValueError("Invalid FRED observation dates")
    return s


def run(raw):
    hashes={k:sha256(v).hexdigest() for k,v in raw.items()}
    nav=pd.read_csv(BytesIO(raw["nav"]))
    nav.index=pd.to_datetime(nav.pop("Date"),format="%m/%d/%Y")
    nav=nav.sort_index().loc["2025-12-20":END]
    events=[e for e in json.loads(raw["cash"]) if pd.Timestamp(START)<=pd.Timestamp(e["ExDate"])<=pd.Timestamp(END)]
    if len(events)!=3:
        raise ValueError("Expected three previously reviewed 2026 cash events; investigate revised source")
    actual,_=issuer_nav_returns(nav,events,start=START,end=END)
    if len(actual)!=226 or actual.index[-1]!=pd.Timestamp(END):
        raise ValueError("Unexpected issuer coverage")
    benchmark=fred(raw["index"]).dropna().pct_change(fill_method=None).reindex(actual.index)
    rate=fred(raw["rate"])/100
    rate=pd.Series(rate.reindex(actual.index-pd.Timedelta(days=2)).to_numpy(),index=actual.index)
    elapsed=nav.index.to_series().diff().dt.days.reindex(actual.index)
    if any(s.isna().any() for s in (benchmark,rate,elapsed)):
        raise ValueError("Missing exact aligned official observations")
    source=SourceRecord("Nasdaq via FRED",URLS["index"],datetime.now(timezone.utc).isoformat(),
        "Current revision, not original frozen source",hashes["index"],"2025-12-20","USD",
        "Nasdaq-origin total return index","daily",False)
    old=daily_reset_returns(benchmark,3,annual_fee=.0086,
        funding_rate_at_previous_close=rate,borrowing_spread=.00019125262816430588,
        elapsed_calendar_days=elapsed,source=source)["return"]
    fixed=daily_reset_returns(benchmark,3,annual_fee=.0095,
        funding_rate_at_previous_close=rate,borrowing_spread=.004,
        elapsed_calendar_days=elapsed,source=source)["return"]
    dynamic=replay_published_style(benchmark,rate,leverage=3,annual_fee=.0095,
        spread=PUBLIC_INSPECTED_COEFFICIENTS["TQQQ"])
    return {"status":"FRESH_ISSUER_RETROSPECTIVE_NOT_CERTIFIED","start":START,"end":END,
        "n":len(actual),"sources":URLS,"source_sha256":hashes,
        "metrics":{"old_assumptions":reconstruction_errors(actual,old),
                   "fixed_40bp":reconstruction_errors(actual,fixed),
                   "published_dynamic":reconstruction_errors(actual,dynamic)},
        "promotion":"BLOCKED: current vintage, incomplete actual funding evidence, only 226 sessions",
        "limitations":["Three reported cash events, no final 2026 tax classifications",
                       "Annual fee scenarios not verified actual dated expenses",
                       "Dynamic coefficients fitted on prior inspected histories",
                       "Original private source hashes not replaced"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=run(fetch())
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))
