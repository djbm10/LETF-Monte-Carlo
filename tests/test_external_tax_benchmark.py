"""Frozen public Tax-Calculator policy table and adapter mapping checks."""
import json
from pathlib import Path

import pytest

from letf.tax.years import federal_parameters
from letf.tax.brackets import NIIT_RATE
from letf.tax.external_benchmark import TaxCase, local_result, synthetic_cases


def test_independent_federal_parameter_snapshot():
    path = Path(__file__).parent / "fixtures" / "external_taxcalc_policy_2021_2026.json"
    fixture = json.loads(path.read_text())
    assert len(fixture["rows"]) == 24
    assert fixture["source_blob"] == "ae57e4afed1fa2c45605b7082ae9ebaf368371ef"
    for row in fixture["rows"]:
        ordinary, preferred, standard, threshold = federal_parameters(
            row["year"], row["filing_status"])
        assert [x[0] for x in ordinary[:-1]] == row["ordinary_upper"]
        assert [x[1] for x in ordinary] == row["ordinary_rates"]
        assert [x[0] for x in preferred[:-1]] == row["preferential_upper"]
        assert [x[1] for x in preferred] == row["preferential_rates"]
        assert standard == row["standard_deduction"]
        assert threshold == row["niit_threshold"]
        assert NIIT_RATE == row["niit_rate"]


def test_dividends_and_signed_gains_mapping():
    c = TaxCase(2025, "married", 100000, -10000, 25000, 1000, 3000, 500)
    r = c.records()
    assert r["MARS"] == 2
    assert r["e00200"] == r["e00200p"] + r["e00200s"]
    assert r["e00600"] == 4000
    assert r["e00650"] == 3000
    assert r["p22250"] == -10000 and r["p23250"] == 25000
    assert r["e00300"] == 500


def test_synthetic_cases_cover_supported_years_and_statuses():
    cases = synthetic_cases()
    assert len(cases) == 192
    assert {c.year for c in cases} == set(range(2021, 2027))
    for c in cases:
        result = local_result(c)
        assert result["federal_total"] >= 0
        assert result["niit_tax"] >= 0
        assert result["state_tax"] == 0


@pytest.mark.parametrize("kwargs", [{"year": 2020}, {"wages": -1},
                                      {"qualified_dividends": float("nan")}])
def test_unsupported_input_fails_closed(kwargs):
    fields = {"year": 2025, "filing_status": "single", "wages": 100000}
    fields.update(kwargs)
    with pytest.raises(ValueError):
        TaxCase(**fields)
