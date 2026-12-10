"""Import separately executed external research results without copying their code.

Use for LEAN, Testfolio, Testfol-MarginStresser (GPLv2), L-ETF, TAXSIM,
and any separately run comparator. No external executable or web request is
launched. This is a common normalized exchange format, not a native API adapter.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from letf.external_reconstruction import _metrics

TOOLS = {
    "lean": "https://github.com/QuantConnect/Lean",
    "testfolio": "https://testfol.io/",
    "testfol-marginstresser": "https://github.com/Acelogic/Testfol-MarginStresser",
    "l-etf": "https://github.com/ravelab/l-etf",
    "taxsim": "https://taxsim.nber.org/",
    "taxcalculator": "https://github.com/PSLmodels/Tax-Calculator",
    "policyengine": "https://github.com/PolicyEngine/policyengine-us",
    "vectorbt": "https://github.com/polakowo/vectorbt",
    "cvxportfolio": "https://github.com/cvxgrp/cvxportfolio",
    "taxrebalance": "https://github.com/garroshub/taxrebalance",
    "sma200-bt": "https://github.com/prismlfx/sma200-bt",
}


def compare_exports(manifest_path):
    """Compare aligned normalized CSVs; never infer matching inputs or units.

    Manifest must declare identical scenario, dates, units and methodology
    scope for both runs. Hashes verify exported bytes, not truth of assertions.
    """
    path = Path(manifest_path)
    m = json.loads(path.read_text())
    if m["tool"] not in TOOLS or m["kind"] not in ("wealth", "tax"):
        raise ValueError("Unregistered tool or result type")
    for key in ("external_version", "local_commit", "scenario_id", "convention",
                "input_sha256", "limitations"):
        if not isinstance(m[key], str) or not m[key].strip():
            raise ValueError(f"Missing manifest metadata: {key}")
    for k in ("input_sha256", "local_sha256", "external_sha256"):
        if len(m[k]) != 64 or any(c not in "0123456789abcdef" for c in m[k]):
            raise ValueError(f"Invalid SHA256: {k}")
    def load(side):
        raw = (path.parent / m[f"{side}_csv"]).read_bytes()
        if sha256(raw).hexdigest() != m[f"{side}_sha256"]:
            raise ValueError(f"{side} CSV hash mismatch")
        df = pd.read_csv(BytesIO(raw), dtype={"key": str})
        if list(df.columns) != ["key", "value"] or df.key.isna().any() or df.key.duplicated().any():
            raise ValueError("Expected unique key,value rows")
        v = pd.to_numeric(df.value, errors="raise")
        if not np.isfinite(v).all() or len(v) < 1:
            raise ValueError("Invalid numerical observations")
        return pd.Series(v.to_numpy(float), index=df.key)
    a, b = load("local"), load("external")
    if not a.index.equals(b.index):
        raise ValueError("Exact same ordered keys required, no silent intersection")
    report = {"status": "RESEARCH_ONLY_UNVALIDATED", "tool": m["tool"],
              "source": TOOLS[m["tool"]], "manifest": m, "n": len(a)}
    if m["kind"] == "wealth":
        dates = pd.DatetimeIndex(pd.to_datetime(a.index, format="%Y-%m-%d"))
        if len(dates) < 3 or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("At least three increasing distinct dates required")
        if m["convention"] != "no_cash_flows_same_currency_total_return":
            raise ValueError("Wealth CAGR only supported without cash flows")
        for v in (a, b):
            if v.iloc[0] <= 0 or (v < 0).any():
                raise ValueError("Invalid wealth path")
            zero = np.flatnonzero(v.to_numpy() == 0)
            if len(zero) and (v.iloc[zero[0]:] != 0).any():
                raise ValueError("Extinguished wealth cannot revive")
            v.index = dates
        # Local is a comparator, not observed fund truth; do not use _metrics
        # when its zero wealth makes local subsequent returns undefined.
        if (a <= 0).any():
            raise ValueError("Local baseline must be positive for relative comparison")
        report["comparison_external_vs_local_not_actual"] = _metrics(a, b)
    else:
        diff = b-a
        report["tax_difference_external_minus_local"] = {
            "mean": float(diff.mean()), "max_absolute": float(diff.abs().max()),
            "rows": [{"key": k, "local": float(a[k]), "external": float(b[k]),
                      "difference": float(diff[k])} for k in a.index]}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = compare_exports(args.manifest)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
