"""Fetch the published upstream ticker inputs without silently changing data vendor.

Yahoo's current historical vintage is not the original July 2026 snapshot.
If the service refuses access or any adjusted close is unavailable, fail closed.
Do not publish price data; run only where licensed/authorized.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import time
from urllib.request import Request,urlopen
from urllib.parse import quote
import csv

TICKERS=("TQQQ","QLD","UPRO","SSO","QQQ","SPY","^IRX")
CUTOFF=int(datetime(2026,7,25,tzinfo=timezone.utc).timestamp())


def fetch(ticker, directory):
    url=f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker,safe='')}?period1=0&period2={CUTOFF}&interval=1d&events=div%2Csplit"
    req=Request(url,headers={"User-Agent":"Mozilla/5.0"})
    with urlopen(req,timeout=30) as response:
        obj=json.load(response)["chart"]["result"][0]
    adjusted=obj["indicators"]["adjclose"][0]["adjclose"]
    timestamps=obj["timestamp"]
    if len(timestamps)!=len(adjusted):
        raise ValueError("Mismatched timestamps and adjusted close")
    path=directory/(ticker.replace("^","_")+".csv")
    with path.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["date","adjclose"])
        for ts,value in zip(timestamps,adjusted):
            if value is not None:
                writer.writerow([datetime.fromtimestamp(ts,timezone.utc).date().isoformat(),value])
    print(f"{ticker}: retrieved current vintage to private workspace")
    time.sleep(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    a=p.parse_args()
    a.data.mkdir(parents=True,exist_ok=False)
    for ticker in TICKERS:
        fetch(ticker,a.data)
