"""Exercise the new pinned historical estimator against real native output."""
import argparse
import json
from pathlib import Path

from letf.tax.historical_taxsim import HistoricalTaxCase, calculate


def main(exe):
    cases=[
        HistoricalTaxCase(2025,"single",100000.),
        HistoricalTaxCase(2023,"single",100000.),
        HistoricalTaxCase(1970,"married",100000.),
    ]
    rows=calculate(cases,exe)
    expected=[13449.,14260.50,44925.75]
    for row,value in zip(rows,expected):
        if abs(row["federal_income_tax"]-value)>.01:
            raise AssertionError("Known native tax example did not reproduce")
    # Fixed nominal fictional wages; never equate $100k in 1960 and 2025 purchasing power.
    historical=[HistoricalTaxCase(y,status,40000.,interest=200.,ordinary_dividends=500.,
                                  short_gain_net=1000.,long_gain_net=10000.)
                for y in range(1960,2026) for status in ("single","married")]
    extra=calculate(historical,exe)
    return {"known_case_count":len(rows),"historical_cases":len(extra),
            "status":"HISTORICAL_EXTERNAL_ESTIMATES_ONLY",
            "known":rows,"examples":[extra[0],extra[-1]],"results":extra}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=main(a.binary)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="results"}))
