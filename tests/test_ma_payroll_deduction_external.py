"""Independent MA DOR payroll deduction and PolicyEngine fixture."""
import pytest
from letf.tax.massachusetts import massachusetts_tax
from letf.tax.marginal import calculate_comprehensive_tax_v6
from letf.accounts import PortfolioLedger, TAXABLE_CASH
from letf.accuracy import UnsupportedModelError


def test_policyengine_wage_case_and_unchanged_legacy():
    # PolicyEngine US 2.191.1 hosted run 48576824746 job 149259489074:
    # 2025 single age 40 MA, $100k W-2 wages, no other income.
    old = massachusetts_tax(2025, 100000.)
    new = massachusetts_tax(2025, 100000., payroll_contributions_primary=7650.)
    assert old["total_tax"] == pytest.approx(4780.)
    assert "eligible_payroll_deduction" not in old
    assert new["eligible_payroll_deduction"] == 2000.
    assert new["total_tax"] == pytest.approx(4680.)
    combined = calculate_comprehensive_tax_v6(0.,0.,0.,ordinary_income=100000.,
        state_code="MA",tax_year=2025,state_inputs={"payroll_contributions_primary":7650.})
    assert combined["federal_total"] == pytest.approx(13449.)
    assert combined["state_tax"] == pytest.approx(4680.)


def test_joint_individual_caps_and_no_spouse_inference():
    x=massachusetts_tax(2025,200000.,filing_status="married",
        payroll_contributions_primary=5000.,payroll_contributions_spouse=500.)
    assert x["eligible_payroll_deduction"] == 2500.
    x=massachusetts_tax(2025,200000.,filing_status="married",
        payroll_contributions_primary=5000.)
    assert x["eligible_payroll_deduction"] == 2000.
    with pytest.raises(ValueError,match="joint"):
        massachusetts_tax(2025,100000.,payroll_contributions_spouse=500.)


@pytest.mark.parametrize("invalid",[-1.,float("nan"),True])
def test_invalid_payroll_amount(invalid):
    with pytest.raises(ValueError,match="payroll"):
        massachusetts_tax(2025,100000.,payroll_contributions_primary=invalid)


def test_excess_exemption_scope_still_blocks():
    with pytest.raises(UnsupportedModelError):
        massachusetts_tax(2025,5000.,payroll_contributions_primary=2000.)


def test_ledger_applies_same_deduction_to_baseline_and_total():
    ledger=PortfolioLedger()
    ledger.add_account("a",TAXABLE_CASH)
    ledger.accounts["a"].income[2025]={"ordinary_dividend":1000.}
    out=ledger.annual_tax("a",2025,100000.,state_code="MA",
        as_of="2026-02-01",ma_payroll_contributions={"payroll_contributions_primary":7650.})
    assert out["baseline"]["state_tax"] == pytest.approx(4680.)
    assert out["calculation"]["state_tax"] == pytest.approx(4730.)
    assert out["tax"] == pytest.approx(270.)
