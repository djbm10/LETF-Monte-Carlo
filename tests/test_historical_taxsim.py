"""Regression tests for historical TAXSIM mapping and strict result parsing."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from letf.tax.historical_taxsim import HistoricalTaxCase, calculate, PIN


def test_dividends_use_law_year_classification():
    old=HistoricalTaxCase(1970,"single",100000.,ordinary_dividends=200.)
    new=HistoricalTaxCase(2025,"single",100000.,ordinary_dividends=200.,
                          qualified_dividends=300.,interest=10.)
    assert old.row(1)[9:11]==(200.,0.)
    assert new.row(1)[9:11]==(300.,210.)
    with pytest.raises(ValueError,match="before 2003"):
        HistoricalTaxCase(2002,"single",100000.,qualified_dividends=100.)


def test_case_scope():
    with pytest.raises(ValueError,match="1960"):
        HistoricalTaxCase(1959,"single",1.)
    with pytest.raises(ValueError,match="1960"):
        HistoricalTaxCase(2026,"single",1.)
    with pytest.raises(ValueError,match="joint"):
        HistoricalTaxCase(2025,"single",1.,spouse_wages=1.)
    with pytest.raises(ValueError,match="single or joint"):
        HistoricalTaxCase(2025,"head_of_household",1.)


def test_tampered_binary_fails_before_execute(tmp_path):
    exe=tmp_path/"fake"
    exe.write_text("invalid")
    with pytest.raises(ValueError,match="hash"):
        calculate([HistoricalTaxCase(2025,"single",100000.)],exe)


def test_parse_verified_output(tmp_path):
    exe=tmp_path/"fake"
    exe.write_bytes(b"fixture")
    case=HistoricalTaxCase(2025,"single",100000.)
    from letf.tax import historical_taxsim as h
    from hashlib import sha256
    with patch.object(h,"PIN",sha256(b"fixture").hexdigest()), patch.object(
        h.subprocess,"run",return_value=SimpleNamespace(
            stdout='taxsimid,year,state,fiitax,siitax,"cd2026120313"\n1.,2025,0,13449.00,.00,0\n')) as call:
        result=calculate([case],exe)
        assert result[0]["federal_income_tax"]==13449.
        assert call.call_args.kwargs["input"].startswith("taxsimid,year,state")
        assert "100000" in call.call_args.kwargs["input"]
