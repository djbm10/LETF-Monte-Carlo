"""Offline tests for adapter boundaries; mock dependency calls are not vendor validation."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from letf import public_integrations as p
from letf.public_exchange import compare_exports


def test_option_adapter_agrees_on_mock_outputs(monkeypatch):
    ql = SimpleNamespace(Option=SimpleNamespace(Call=1, Put=-1),
                         blackFormula=lambda *args: 12.)
    vb = SimpleNamespace(black_scholes_merton=lambda *args: 12.)
    monkeypatch.setattr(p, "dependency", lambda dist, mod, pin: ql if dist == "QuantLib" else vb)
    result = p.option_prices(spot=100., strike=100., years=1., rate=.04,
        dividend_yield=.01, volatility=.2, flag="c",
        quantlib_version="fixture", vollib_version="fixture")
    assert result["absolute_difference"] == 0
    assert result["status"] == "RESEARCH_ONLY_UNVALIDATED"


def test_arch_cutoff_blocks_future_rows():
    frame = pd.DataFrame({"r": np.arange(40.)}, index=pd.date_range("2020-01-01", periods=40))
    with pytest.raises(ValueError, match="cutoff"):
        p.bootstrap_diagnostic(frame, training_end="2020-01-20", expected_version="fixture")


def test_vectorbt_signal_shift(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=3)
    close = pd.Series([100., 101., 102.], index=dates)
    target = pd.Series([0., 1., 0.], index=dates)
    def from_orders(prices, **kwargs):
        assert np.isnan(kwargs["size"].iloc[0])
        assert kwargs["size"].iloc[1:].tolist() == [0., 1.]
        assert kwargs["price"].equals(close)
        return SimpleNamespace(value=lambda: close)
    monkeypatch.setattr(p, "dependency", lambda *args: SimpleNamespace(
        Portfolio=SimpleNamespace(from_orders=from_orders)))
    assert p.vectorbt_replay(close, close, target, initial_cash=100.,
                             fees=0., expected_version="fixture").equals(close)


def fixture_manifest(tmp_path, kind="wealth"):
    manifest = {"tool": "lean", "kind": kind, "external_version": "fixture",
                "local_commit": "fixture", "scenario_id": "fixture",
                "convention": "no_cash_flows_same_currency_total_return",
                "input_sha256": "a"*64, "limitations": "Synthetic software fixture"}
    for side, values in (("local", [100, 101, 102]), ("external", [100, 102, 103])):
        csv = tmp_path / f"{side}.csv"
        pd.DataFrame({"key": ["2020-01-01", "2020-01-02", "2020-01-03"],
                      "value": values}).to_csv(csv, index=False)
        manifest[f"{side}_csv"] = csv.name
        manifest[f"{side}_sha256"] = hashlib.sha256(csv.read_bytes()).hexdigest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_exchange_wealth(tmp_path):
    r = compare_exports(fixture_manifest(tmp_path))
    assert r["n"] == 3
    assert r["status"] == "RESEARCH_ONLY_UNVALIDATED"
    assert r["comparison_external_vs_local_not_actual"]["signed_cagr_error_pp"] > 0


def test_exchange_tax(tmp_path):
    r = compare_exports(fixture_manifest(tmp_path, "tax"))
    assert r["tax_difference_external_minus_local"]["max_absolute"] == 1


def test_exchange_tamper_blocks(tmp_path):
    path = fixture_manifest(tmp_path)
    (tmp_path / "local.csv").write_text("key,value\n2020-01-01,1\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        compare_exports(path)


def test_exchange_dates_must_match(tmp_path):
    path = fixture_manifest(tmp_path)
    m = json.loads(path.read_text())
    csv = tmp_path / "external.csv"
    csv.write_text(csv.read_text().replace("2020-01-03", "2020-01-04"))
    m["external_sha256"] = hashlib.sha256(csv.read_bytes()).hexdigest()
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="ordered keys"):
        compare_exports(path)
