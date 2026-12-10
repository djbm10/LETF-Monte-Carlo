"""Execute installed optional libraries in independent hosted jobs.

Each run is exploratory; the exact resolved versions are reported by CI.
Only fictional cases and public sample data. No actual account data.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from letf import public_integrations as p


def run(name):
    if name == "taxcalc":
        from letf.tax.external_benchmark import synthetic_cases, compare_many
        rows = compare_many(synthetic_cases(), version("taxcalc"))
        return {"cases": len(rows), "max_regular_tax_abs_difference": max(
            abs(r["regular_tax_difference_local_minus_external"]) for r in rows),
            "max_niit_abs_difference": max(abs(r["niit_difference_local_minus_external"]) for r in rows),
            "regular_tax_mismatches_over_one_dollar": sum(
            abs(r["regular_tax_difference_local_minus_external"]) > 1 for r in rows),
            "rows": rows}
    if name == "pricing":
        results = [p.option_prices(spot=100., strike=k, years=t, rate=.04,
            dividend_yield=.01, volatility=v, flag=f,
            quantlib_version=version("QuantLib"), vollib_version=version("vollib"))
            for k in (80.,100.,120.) for t in (.25,1.,2.) for v in (.15,.4) for f in ("c","p")]
        return {"cases":len(results), "max_difference":max(r["absolute_difference"] for r in results)}
    if name == "arch":
        from arch.data import sp500
        frame = sp500.load()[["Adj Close"]].pct_change(fill_method=None).dropna()
        return p.bootstrap_diagnostic(frame, training_end=str(frame.index[-1]),
            expected_version=version("arch"))
    if name == "sma200-bt":
        from validate_public_fund_challengers import run as fund_run
        return fund_run(external_version=version("sma200-bt"))
    if name == "vectorbt":
        idx = pd.bdate_range("2020-01-01", periods=8)
        op = pd.Series([100.,100.,102.,103.,99.,98.,100.,103.], index=idx)
        cl = op.copy()
        target = pd.Series([1.,1.,0.,0.,1.,1.,0.,0.], index=idx)
        path = p.vectorbt_replay(op, cl, target, initial_cash=1000., fees=0.,
                                  expected_version=version("vectorbt"))
        # Independent cash/position identity on same next-open target.
        cash, shares = 1000., 0.
        expected=[]
        for i, price in enumerate(op):
            if i:
                equity = cash + shares * price
                shares = equity * target.iloc[i-1] / price
                cash = equity - shares*price
            expected.append(cash + shares*cl.iloc[i])
        return {"max_abs_path_difference":float(np.max(np.abs(path.to_numpy()-expected))),
                "terminal":float(path.iloc[-1]),"scope":"fictional pretax next-open replay"}
    if name == "cvxportfolio":
        frame = pd.DataFrame({"QQQ":[.02,-.01,.03,.01,0.],"USDOLLAR":[0.]*5},
                             index=pd.bdate_range("2020-01-01", periods=5, tz="UTC"))
        weights = pd.Series({"QQQ":.6,"USDOLLAR":.4})
        path = p.cvx_fixed_weights(frame, weights, initial_cash=1000.,
                                   expected_version=version("cvxportfolio"))
        expected = 1000.*np.prod(1+.6*frame.QQQ.iloc[:-1])
        return {"terminal":float(path.iloc[-1]),"expected":float(expected),
                "absolute_difference":float(abs(path.iloc[-1]-expected))}
    if name == "taxrebalance":
        with tempfile.TemporaryDirectory() as tmp:
            lots = Path(tmp)/"lots.csv"
            lots.write_text("lot_id,ticker,shares,basis_per_share,days_held,prior_30d_replacement\n"
                            "A1,AAA,60,90,400,false\nB1,BBB,40,110,100,false\n")
            result = p.taxrebalance_proposal(lots, {"AAA":100.,"BBB":100.},
                {"AAA":.5,"BBB":.5}, {"AAA":{"AAA":.04,"BBB":.01},"BBB":{"AAA":.01,"BBB":.04}},
                cash=1000.,max_tracking_error=.10,max_turnover_fraction=.5,
                trading_cost_bps=5,expected_version=version("taxrebalance"))
            return {"summary":str(result.summary()),"scope":"fictional proposals only"}
    if name == "policyengine-us":
        situation = {
            "people":{"adult":{"age":{"2025":40},"employment_income":{"2025":100000}}},
            "tax_units":{"unit":{"members":["adult"]}},
            "families":{"family":{"members":["adult"]}},
            "spm_units":{"spm":{"members":["adult"]}},
            "households":{"household":{"members":["adult"],"state_name":{"2025":"MA"}}},
            "marital_units":{"marital":{"members":["adult"]}}
        }
        from letf.tax.marginal import calculate_comprehensive_tax_v6
        report = p.policyengine_tax(situation, year=2025, expected_version=version("policyengine-us"))
        local = calculate_comprehensive_tax_v6(0.,0.,0.,ordinary_income=100000.,
            state_code="MA",tax_year=2025,state_inputs={"payroll_contributions_primary":7650.})
        report["canonical_federal_tax"] = local["federal_total"]
        report["canonical_state_tax"] = local["state_tax"]
        report["state_tax_difference"] = local["state_tax"]-sum(report["state_income_tax"])
        return report
    if name == "edgartools":
        from validate_public_fund_challengers import get_blob
        raw = get_blob("dgunning/edgartools","0af23cbf45e3aa86e08c2c2a5e9a7178e4f226a2")
        with tempfile.TemporaryDirectory() as tmp:
            xml=Path(tmp)/"sample.xml"
            xml.write_bytes(raw)
            result = p.nport_swaps(xml, expected_series_id="S000042023",
                                  expected_version=version("edgartools"))
            return {"series_id":result["series_id"],"source_sha256":result["source_sha256"],
                    "swap_rows":len(json.loads(result["swaps"])),
                    "scope":"upstream K2 sample, not TQQQ financing"}
    raise ValueError("Unknown validation target")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    result=run(args.target)
    with args.output.open("x") as f:
        json.dump({"status":"EXPLORATORY_EXECUTED_NOT_APPROVED","result":result},
                  f,indent=2,allow_nan=False)
    # Aggregate report, never vendor raw rows. Tax scenarios are fictional.
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows",)},default=str))
