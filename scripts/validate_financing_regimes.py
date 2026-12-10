"""Chronological rate-spread challenger diagnostics, never forecast certification.

The published fit used fund histories, so segmented tests are not untouched.
The expanding fit estimates only from earlier observations, with fixed
two-session rate lag and predefined windows. Model-selection hindsight and
current-vintage input revisions remain. Compare same accrual convention to
isolate the effect of the spread, and separately the existing calendar model.
"""
import argparse
import json
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import numpy as np
import pandas as pd
from validate_public_fund_challengers import get_blob, REPO
from letf.rate_sensitive_financing import PUBLIC_INSPECTED_COEFFICIENTS

BLOBS={
 "TQQQ":"1e2c8fe5d83ae6b15a434abc1c6b45c71cbc60e5",
 "QQQ":"24ce5c1eb9ddc049ce974c17080913577d6f02a2",
 "QLD":"d3992da6fec72bffb99259d60496fec25ab66ef8",
 "SPY":"6fa4567e17d0444b00dbd3aa77c3d15b8b6c5f18",
 "SSO":"758ef6a93520613b66bef8df2c4a2dbacabfc8f2",
 "RATE":"5be680aa22e71bce5955802a8f43a8b69034a133",
}
WINDOWS=[("2010","2015"),("2015","2020"),("2020","2022"),
         ("2022","2024"),("2024","2026"),("2026","2027")]
FUNDS={"TQQQ":("QQQ",3,.0095,"2010-02-11"),
       "QLD":("QQQ",2,.0095,"2006-06-21"),
       "SSO":("SPY",2,.009,"2006-06-21")}

def metrics(a,p):
    if len(a)==0 or not np.isfinite(p).all() or (p<=-1).any():
        raise ValueError("Invalid/empty prediction")
    return {"n":len(a),"bias_pp":float(100*(np.prod(1+p)**(252/len(a))-np.prod(1+a)**(252/len(a)))),
            "daily_rmse_pp":float(100*np.sqrt(np.mean((p-a)**2)))}

def expanding_fit(train,lev,fee):
    """OLS on earlier daily implied spread, clip slope to [0,2], intercept >=0.

    Not a claim that the implied residual is actual swap spread.
    """
    x=train.rate.to_numpy()
    y=(lev*train.b-fee/252-train.a)*360/(lev-1)-train.rate
    if len(x)<504 or np.var(x)==0:
        return None
    slope=float(np.clip(np.cov(x,y,ddof=0)[0,1]/np.var(x),0,2))
    intercept=max(0.,float(np.mean(y-slope*x)))
    return slope,intercept

def run():
    series={}; hashes={}
    for name,blob in BLOBS.items():
        raw=get_blob(REPO,blob);hashes[name]=sha256(raw).hexdigest()
        df=pd.read_csv(BytesIO(raw),sep="\t")
        dates=pd.DatetimeIndex(pd.to_datetime(df.Date,format="%m/%d/%Y %H:%M:%S")).normalize()
        if not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("Invalid dates")
        series[name]=pd.Series(df["Rate" if name=="RATE" else "Close"].to_numpy(float),index=dates)
    out={}
    for name,(base,lev,fee,start) in FUNDS.items():
        a=series[name].loc[start:"2026-07-24"];b=series[base].loc[a.index]
        if a.index[0]!=pd.Timestamp(start) or a.index[-1]!=pd.Timestamp("2026-07-24") or (a<=0).any() or (b<=0).any():
            raise ValueError("Unexpected inception coverage")
        frame=pd.DataFrame({"a":a.pct_change(fill_method=None),
                            "b":b.pct_change(fill_method=None),
                            "rate":series["RATE"].reindex(a.index).shift(2)/100,
                            "days":a.index.to_series().diff().dt.days}).iloc[2:]
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Missing/nonfinite inputs")
        rows=[]
        for lo,hi in WINDOWS:
            test=frame[(frame.index>=pd.Timestamp(lo))&(frame.index<pd.Timestamp(hi))]
            train=frame[frame.index<pd.Timestamp(lo)]
            if not len(test):continue
            r=test.rate; d=test.days; underlying=lev*test.b
            variable=PUBLIC_INSPECTED_COEFFICIENTS[name].annual_spread(r)
            variants={
                "fixed_calendar":underlying-fee*d/365-(lev-1)*(r+.004)*d/360,
                "published_dynamic":underlying-fee/252-(lev-1)*(r+variable)/360,
                "dynamic_calendar":underlying-fee*d/365-(lev-1)*(r+variable)*d/360,
                "fixed_trading360":underlying-fee/252-(lev-1)*(r+.004)/360,
            }
            fit=expanding_fit(train,lev,fee)
            record={"start":lo,"end_exclusive":hi,
                    "metrics":{k:metrics(test.a,v) for k,v in variants.items()}}
            if fit:
                m,c=fit
                p=underlying-fee/252-(lev-1)*(r+(m*r+c).clip(lower=0))/360
                record["earlier_only_fit"]={"slope":m,"intercept":c,
                    "train_n":len(train),"train_last":str(train.index[-1].date()),
                    "metrics":metrics(test.a,p)}
            rows.append(record)
        out[name]=rows
    return {"status":"RETROSPECTIVE_CHRONOLOGICAL_DIAGNOSTIC_NOT_HOLDOUT_CERTIFIED",
            "source_blobs":BLOBS,"source_sha256":hashes,"funds":out,
            "promotion":"BLOCKED: regime instability; no genuinely prospective test"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    report=run()
    with args.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report))
