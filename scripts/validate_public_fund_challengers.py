"""Reproduce the public four-fund matched-data diagnostic; not issuer NAV validation.

Downloads only explicitly identified public Git blobs, checks exact git blob hashes,
does not write or redistribute market-price data. Results are aggregate diagnostics.
"""
import argparse
import base64
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from letf.reconstruction import SourceRecord, daily_reset_returns, reconstruction_errors
from letf.external_reconstruction import FUNDS

REPO = "bumbeishvili/tqqq.networthcast.com"
BLOBS = {
    "TQQQ": "37d631b466875cc0f49aa56e6d14af87372c6fa4",
    "QQQ": "368c054c25213a56dfcda533f0308b8d47c233bb",
    "QLD": "9ebccc9d320d22034dd79141534518f9c27aab25",
    "SPY": "aec528b4fa180e62a9ed78d2b31edcbc579b9a72",
    "SSO": "e33e32f8ddf02f4e61dfb3afa4d4ecddd494b12e",
    "SPXL": "7dc6e4492bc505c190c6e11a35cb47a124abda54",
    "RATE": "5be680aa22e71bce5955802a8f43a8b69034a133",
}


def get_blob(repo, digest):
    req = Request(f"https://api.github.com/repos/{repo}/git/blobs/{digest}",
                  headers={"User-Agent": "LETF-public-benchmark", "Accept": "application/vnd.github+json"})
    with urlopen(req, timeout=45) as response:
        payload = json.load(response)
    raw = base64.b64decode(payload["content"])
    if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != digest:
        raise ValueError("Git blob hash mismatch")
    return raw


def load_all():
    from hashlib import sha256
    series, hashes = {}, {}
    for key, blob in BLOBS.items():
        raw = get_blob(REPO, blob)
        hashes[key] = sha256(raw).hexdigest()
        df = pd.read_csv(BytesIO(raw), sep="\t")
        idx = pd.to_datetime(df["Date"], format="%m/%d/%Y %H:%M:%S").dt.normalize()
        val = pd.Series(df["Rate" if key == "RATE" else "Close"].to_numpy(float),
                        index=pd.DatetimeIndex(idx))
        if not val.index.is_unique or not val.index.is_monotonic_increasing:
            raise ValueError("Invalid dates")
        if not np.isfinite(val).all():
            raise ValueError("Nonfinite observations")
        series[key] = val
    return series, hashes


def run(*, external_version=None):
    data, hashes = load_all()
    out = {}
    for ticker in ("TQQQ", "QLD", "SSO", "SPXL"):
        base, leverage, fee = FUNDS[ticker]
        a = data[ticker].loc["2019-12-27":"2025-12-31"]
        b = data[base].loc["2019-12-27":"2025-12-31"]
        if not a.index.equals(b.index) or (a <= 0).any() or (b <= 0).any():
            raise ValueError("Exact positive price rows required")
        rates = (data["RATE"].reindex(a.index).shift(2) / 100)
        actual = a.pct_change(fill_method=None).loc["2020-01-02":]
        returns = b.pct_change(fill_method=None).loc[actual.index]
        elapsed = a.index.to_series().diff().dt.days.loc[actual.index]
        rate = rates.loc[actual.index]
        if len(actual) != 1508 or rate.isna().any():
            raise ValueError("Unexpected coverage")
        source = SourceRecord(
            provider="Third-party Yahoo adjusted close proxy",
            url=f"https://github.com/{REPO}/blob/main/data/",
            retrieved_at="runtime", publication_vintage=BLOBS[base],
            sha256=hashes[base], first_observation=str(b.index[0].date()),
            currency="USD", convention="Adjusted market-price proxy, not verified issuer NAV",
            frequency="daily", fees_embedded=True)
        fixed = daily_reset_returns(returns, leverage, annual_fee=fee,
            funding_rate_at_previous_close=rate, borrowing_spread=.004, source=source)["return"]
        dated = daily_reset_returns(returns, leverage, annual_fee=fee,
            funding_rate_at_previous_close=rate, borrowing_spread=.004,
            elapsed_calendar_days=elapsed, source=source)["return"]
        report = {"external_formula_252": reconstruction_errors(actual, fixed),
                  "canonical_calendar_same_inputs": reconstruction_errors(actual, dated)}
        if ticker == "TQQQ":
            older = daily_reset_returns(returns, leverage, annual_fee=.0086,
                funding_rate_at_previous_close=rate, borrowing_spread=.00019125262816430588,
                elapsed_calendar_days=elapsed, source=source)["return"]
            report["old_fee_spread_proxy_sensitivity"] = reconstruction_errors(actual, older)
        if external_version:
            from letf.public_integrations import dependency
            sma = dependency("sma200-bt", "sma200_bt", external_version)
            independent = sma.synthetic_letf_returns(returns, leverage=leverage,
                expense_ratio=fee, borrow_rate=rate, borrow_spread=.004)
            report["sma200_bt_package"] = reconstruction_errors(actual, independent)
        out[ticker] = report
    return {"status": "INSPECTED_PUBLIC_PROXY_NOT_CERTIFIED",
            "data_blobs": BLOBS, "data_sha256": hashes,
            "period": "2020-01-02 through 2025-12-31",
            "rate": "DFF proxy lagged two price sessions; not IRX or original frozen NAV source",
            "sma200_bt_version": external_version, "funds": out,
            "promotion": "BLOCKED: no untouched evaluation, original NAV sources unavailable"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sma-version")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(run(external_version=args.sma_version), f, indent=2, allow_nan=False)
