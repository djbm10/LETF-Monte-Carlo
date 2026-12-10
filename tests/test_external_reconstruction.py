"""Offline, deterministic tests of the independent reconstruction challenger."""
import numpy as np
import pandas as pd
import pytest

from letf.external_reconstruction import (
    FUNDS, compare, reconstruct, upstream_simulate,
)


def fixture():
    dates = pd.bdate_range("2024-01-01", periods=300)
    base = 100 * np.cumprod(np.r_[1.0, np.tile([1.002, 0.999, 1.003], 100)[:299]])
    return pd.DataFrame({
        "underlying_total_return_level": base,
        "actual_total_return_level": base,
        "existing_total_return_level": base,
        "annual_rate_known_before_return": 0.04,
    }, index=dates)


def test_daily_formula_and_anchor():
    frame = fixture()
    model = reconstruct(frame, 3, 0.0095)
    r = frame.iloc[1, 0] / frame.iloc[0, 0] - 1
    expected = 1 + 3 * r - 0.0095 / 252 - 2 * (0.04 + 0.004) / 252
    assert model.iloc[0] == 1
    assert model.iloc[1] == pytest.approx(expected)


def test_upstream_equivalence_on_complete_fixed_rate_data():
    frame = fixture()
    idx = frame["underlying_total_return_level"]
    rates = frame["annual_rate_known_before_return"]
    upstream = upstream_simulate(idx, rates, 3, 0.0095)
    strict = reconstruct(frame, 3, 0.0095)
    np.testing.assert_allclose(upstream, strict.iloc[1:])


def test_no_leverage_no_cost_reproduces_underlying():
    frame = fixture()
    np.testing.assert_allclose(
        reconstruct(frame, 1, 0),
        frame.iloc[:, 0] / frame.iloc[0, 0],
    )


def test_missing_rate_fails_closed():
    frame = fixture()
    frame.iloc[5, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        reconstruct(frame, 3, 0.0095)


def test_negative_rate_is_allowed():
    frame = fixture()
    frame.iloc[:, 3] = -0.01
    assert reconstruct(frame, 2, 0.009).notna().all()


def test_duplicate_dates_rejected():
    frame = fixture()
    frame.index = frame.index.where(np.arange(len(frame)) != 1, frame.index[0])
    with pytest.raises(ValueError, match="distinct"):
        reconstruct(frame, 3, 0.0095)


def test_extinction_is_absorbing():
    frame = fixture()
    frame.iloc[1:, 0] *= 0.5
    model = reconstruct(frame, 3, 0.0095)
    assert (model.iloc[1:] == 0).all()
    report = compare(frame, "TQQQ")
    assert report["full_overlap"]["challenger"]["modeled_extinction"]
    assert report["full_overlap"]["challenger"]["model_max_drawdown_pct"] == -100
    assert report["full_overlap"]["challenger"]["defined_return_sessions"] == 1


def test_existing_model_cannot_revive():
    frame = fixture()
    frame.iloc[10, 2] = 0
    with pytest.raises(ValueError, match="revive"):
        reconstruct(frame, 3, 0.0095)


@pytest.mark.parametrize("ticker", FUNDS)
def test_comparison_uses_identical_windows_and_does_not_promote(ticker):
    frame = fixture()
    report = compare(frame, ticker, evaluation_start=frame.index[150].isoformat())
    assert report["status"] == "RESEARCH_ONLY_UNVALIDATED"
    both = report["full_overlap"]
    for key in ("start", "end", "return_sessions", "actual_cagr_pct"):
        assert both["challenger"][key] == both["existing"][key]
    assert both["existing"]["absolute_cagr_error_pp"] == pytest.approx(0)
    assert both["challenger"]["rolling_252_session_cagr_error"]["count"] == 48
    window = report["evaluation_window_not_certified_holdout"]
    assert window["challenger"]["return_sessions"] == 150
    assert window["challenger"]["start"] == frame.index[149].date().isoformat()


def test_cli_hash_and_no_overwrite(tmp_path, monkeypatch):
    import json
    import sys
    from letf.external_reconstruction import main
    frame = fixture()
    source = tmp_path / "input.csv"
    frame.to_csv(source, index_label="date")
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--input", f"TQQQ={source}",
                                    "--output", str(output)])
    main()
    payload = json.loads(output.read_text())
    assert len(payload["funds"][0]["input_sha256"]) == 64
    with pytest.raises(FileExistsError):
        main()
