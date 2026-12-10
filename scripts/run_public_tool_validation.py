"""Run actual external packages on isolated synthetic/public research inputs.

No private data or production changes. Each tool runs in a separate pinned
environment. Output is diagnostic, not a model acceptance decision.
"""
from __future__ import annotations
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import tempfile
import sys
import urllib.request
import hashlib
import base64

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from letf import public_integrations as p

PINS = {
    "taxcalc": "6.9.1", "policyengine-us": "2.191.1",
    "QuantLib": "1.44", "vollib": "1.0.8", "arch": "9.0.0",
    "vectorbt": "1.2.2", "cvxportfolio": "1.5.1",
    "edgartools": "6.5.0", "sma200-bt": "0.1.0", "taxrebalance": "0.2.0",
}
BLOBS = {
    "TQQQ": "37d631b466875cc0f49aa56e6d14af87372c6fa4",
    "QQQ": "368c054c25213a56dfcda533f0308b8d47c233bb",
    "DFF": "5be680aa22e71bce5955802a8f43a8b69034a133",
    "QLD": "9ebccc9d320d22034dd79141534518f9c27aab25",
    "SSO": "e33e32f8ddf02f4e61dfb3afa4d4ecddd494b12e",
    "SPXL": "7dc6e4492bc505c190c6e11a35cb47a124abda54",
    "SPY": "aec528b4fa180e62a9ed78d2b31edcbc579b9a72",
}
REPO = "bumbeishvili/tqqq.networthcast.com"


def fetch_blob(repo, sha):
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/git/blobs/{sha}",
        headers={"User-Agent": "LETF-independent-research", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        body = json.load(response)
    raw = base64.b64decode(body["content"])
    if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != sha:
        raise ValueError("Public source blob mismatch")
    return raw


def levels(name):
    from io import BytesIO
    df = pd.read_csv(BytesIO(fetch_blob(REPO, BLOBS[name])), sep="\t")
    dates = pd.to_datetime(df["Date"], format="%m/%d/%Y %H:%M:%S").dt.normalize()
    series = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="raise").to_numpy(),
                       index=pd.DatetimeIndex(dates))
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Invalid source dates")
    return series


def historical():
    """Newly inspected market-price comparison; not the private NAV study."""
    from letf.external_reconstruction import _metrics, reconstruct
    rate = levels("DFF") / 100
    results = []
    for ticker, underlying, L, fee in (
        ("TQQQ", "QQQ", 3, .0095), ("QLD", "QQQ", 2, .0095),
        ("SSO", "SPY", 2, .009), ("SPXL", "SPY", 3, .0095),
    ):
        actual, base = levels(ticker), levels(underlying)
        for start, end in (("2015-01-01", "2019-12-31"),
                           ("2020-01-01", "2025-12-31"),
                           ("2026-01-01", "2026-11-24")):
            a = actual.loc[start:end]
            b = base.reindex(a.index)
            lag = a.index - pd.Timedelta(days=2)
            rf = pd.Series(rate.reindex(lag, method="ffill",
                                       tolerance=pd.Timedelta(days=7)).to_numpy(), index=a.index)
            if b.isna().any() or rf.isna().any():
                raise ValueError("Missing matched price or known rate")
            dr = b.pct_change(fill_method=None).iloc[1:]
            days = a.index.to_series().diff().dt.days.iloc[1:]
            prior_fee = .0086 if ticker == "TQQQ" else fee
            prior_spread = .00019125262816430588 if ticker == "TQQQ" else .004
            old = dr*L-prior_fee*days/365-(L-1)*(rf.iloc[1:]+prior_spread)*days/360
            baseline = pd.Series(np.r_[1., np.cumprod(np.maximum(1+old.to_numpy(),0))], index=a.index)
            frame = pd.DataFrame({"underlying_total_return_level":b,
                  "actual_total_return_level":a, "existing_total_return_level":baseline,
                  "annual_rate_known_before_return":rf})
            row = {"ticker":ticker, "start":str(a.index[0].date()), "end":str(a.index[-1].date()),
                   "baseline_proxy":_metrics(a,baseline),
                   "40bp":_metrics(a,reconstruct(frame,L,fee,.004))}
            if ticker == "TQQQ":
                row["65bp_inspected"] = _metrics(a,reconstruct(frame,L,.0088,.0065))
            results.append(row)
    return {"status":"RETROSPECTIVE_MARKET_PRICE_DIAGNOSTIC", "sources":BLOBS,
            "results":results, "promotion":False,
            "limitations":"Vendor-adjusted prices; not issuer NAV or original private inputs; 65bp source fitted on history; UPRO absent."}


def smoke(tool, nport_xml=None, series_id=None):
    if tool == "taxcalc":
        from letf.tax.external_benchmark import compare, synthetic_cases
        cases = [compare(c,PINS[tool]) for c in synthetic_cases()]
        return {"cases":cases,"n":len(cases)}
    if tool == "policyengine-us":
        y = "2025"
        situation = {"people":{"person":{"age":{y:40},"employment_income":{y:100000}}},
                     "tax_units":{"unit":{"members":["person"]}},
                     "households":{"household":{"members":["person"],"state_code":{y:"MA"}}}}
        return p.policyengine_tax(situation,year=2025,expected_version=PINS[tool])
    if tool == "options":
        return p.option_prices(spot=100,strike=100,years=2,rate=.04,
                 dividend_yield=.01,volatility=.25,flag="c",
                 quantlib_version=PINS["QuantLib"],vollib_version=PINS["vollib"])
    if tool == "arch":
        prices=levels("QQQ").loc["2015":"2019"]
        return p.bootstrap_diagnostic(prices.pct_change(fill_method=None).dropna().to_frame("QQQ"),
                 training_end="2019-12-31",expected_version=PINS[tool])
    if tool == "sma200-bt":
        a=levels("TQQQ").loc["2020":"2025"]
        b=levels("QQQ").reindex(a.index)
        rf=levels("DFF")/100
        rate=pd.Series(rf.reindex(a.index-pd.Timedelta(days=2),method="ffill",
                 tolerance=pd.Timedelta(days=7)).to_numpy(),index=a.index)
        frame=pd.DataFrame({"underlying_total_return_level":b,"actual_total_return_level":a,
                  "existing_total_return_level":a,"annual_rate_known_before_return":rate})
        result=p.sma200_returns(frame,leverage=3,expense_ratio=.0095,spread=.004,expected_version=PINS[tool])
        return result
    if tool == "vectorbt":
        dates=pd.bdate_range("2025-01-02",periods=5)
        opens=pd.Series([100.,101.,104.,103.,105.],index=dates)
        closes=pd.Series([101.,103.,103.,104.,106.],index=dates)
        targets=pd.Series([1.,1.,0.,0.,0.],index=dates)
        value=p.vectorbt_replay(opens,closes,targets,initial_cash=1000,fees=0.,expected_version=PINS[tool])
        return {"values":value.tolist(),"expected_terminal":1000*103/101,
                "terminal_error":float(value.iloc[-1]-1000*103/101)}
    if tool == "cvxportfolio":
        dates=pd.bdate_range("2025-01-02",periods=5,tz="UTC")
        returns=pd.DataFrame({"A":[.01,-.01,.02,.01,0.],"USDOLLAR":[0.]*5},index=dates)
        weights=pd.Series({"A":.5,"USDOLLAR":.5})
        v=p.cvx_fixed_weights(returns,weights,initial_cash=1000,expected_version=PINS[tool])
        expected=1000*np.prod(1+.5*returns.A.iloc[:-1])
        return {"values":v.tolist(),"expected_terminal":float(expected),
                "terminal_error":float(v.iloc[-1]-expected)}
    if tool == "taxrebalance":
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"lots.csv"
            path.write_text("lot_id,ticker,shares,basis_per_share,days_held,prior_30d_replacement\nL1,A,40,80,500,False\nL2,B,20,100,500,False\n")
            result=p.taxrebalance_proposal(path,{"A":100,"B":100},
                {"A":.5,"B":.5},pd.DataFrame([[.04,.01],[.01,.04]],index=["A","B"],columns=["A","B"]),
                cash=1000,max_tracking_error=.1,max_turnover_fraction=.5,
                trading_cost_bps=10,expected_version=PINS[tool])
            return {"summary":str(result.summary()),"scope":"synthetic proposal"}
    if tool == "edgartools":
        if nport_xml is None or not series_id:
            raise ValueError("Provide authorized public N-PORT XML and expected series ID; no invented evidence")
        return p.nport_swaps(nport_xml,expected_series_id=series_id,expected_version=PINS[tool])
    raise ValueError(tool)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool",choices=["historical","options",*PINS.keys()])
    parser.add_argument("--nport-xml",type=Path)
    parser.add_argument("--series-id")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.tool in ("QuantLib","vollib"):
        parser.error("Use options for the paired pricing comparison")
    result=historical() if args.tool=="historical" else smoke(args.tool,args.nport_xml,args.series_id)
    report={"tool":args.tool,"status":"DIAGNOSTIC_EXECUTED_NOT_APPROVED","result":result}
    text=json.dumps(report,indent=2,allow_nan=False)
    with args.output.open("x") as out:
        out.write(text+"\n")
    print(text)


if __name__=="__main__":
    main()
