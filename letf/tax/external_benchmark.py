"""Optional independent PSLmodels Tax-Calculator cross-check.

No production tax logic is changed. Uses public Tax-Calculator API in an
isolated caller-installed environment; does not download data or file taxes.
Synthetic scenarios only. https://taxcalc.pslmodels.org/api/public-api/
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path

import pandas as pd

from letf.tax.engine import TaxpayerElections, compute_capital_gains
from letf.tax.marginal import calculate_comprehensive_tax_v6


STATUS = {"single": 1, "married": 2, "married_filing_separately": 3,
          "head_of_household": 4}


@dataclass(frozen=True)
class TaxCase:
    year: int
    filing_status: str
    wages: float
    short_term_net: float = 0.
    long_term_net: float = 0.
    nonqualified_dividends: float = 0.
    qualified_dividends: float = 0.
    taxable_interest: float = 0.

    def __post_init__(self):
        if type(self.year) is not int or self.year not in range(2021, 2027):
            raise ValueError("Only current supported LETF years 2021–2026.")
        if self.filing_status not in STATUS:
            raise ValueError("Unsupported filing status.")
        vals = (self.wages, self.short_term_net, self.long_term_net,
                self.nonqualified_dividends, self.qualified_dividends,
                self.taxable_interest)
        if any(type(v) is bool or not isfinite(v) for v in vals):
            raise ValueError("Finite numeric inputs required.")
        if min(self.wages, self.nonqualified_dividends,
               self.qualified_dividends, self.taxable_interest) < 0:
            raise ValueError("Nonnegative wages, dividends and interest required.")

    def records(self):
        """Signed Schedule D gains, including any carryovers already applied.

        e00600 is ALL ordinary dividends including qualified dividends;
        the LETF ordinary_dividends input is nonqualified only.
        Assumes an independent taxpayer age 40, no itemization/other income.
        """
        joint = self.filing_status == "married"
        return {
            "RECID": 1, "MARS": STATUS[self.filing_status],
            "age_head": 40, "age_spouse": 40 if joint else 0,
            "e00200": self.wages, "e00200p": self.wages, "e00200s": 0.,
            "e00300": self.taxable_interest,
            "e00600": self.nonqualified_dividends + self.qualified_dividends,
            "e00650": self.qualified_dividends,
            "p22250": self.short_term_net, "p23250": self.long_term_net,
        }


def local_result(case):
    """Existing supported engine, without modifying its policy or thresholds."""
    net = compute_capital_gains(
        max(0., case.short_term_net), max(0., -case.short_term_net),
        max(0., case.long_term_net), max(0., -case.long_term_net),
        0., 0., TaxpayerElections(), filing_status=case.filing_status,
    )
    return calculate_comprehensive_tax_v6(
        net.taxable_st, net.taxable_lt, net.capital_loss_deduction,
        ordinary_income=case.wages, include_state=False, include_niit=True,
        filing_status=case.filing_status, tax_year=case.year,
        qualified_dividends=case.qualified_dividends,
        ordinary_dividends=case.nonqualified_dividends,
        interest_income=case.taxable_interest,
    )


def compare(case, expected_version):
    """Compare shared regular federal income tax and NIIT, separately.

    The independent engine also exposes AMT and overall income-tax liability.
    These are diagnostic only, not comparable to the LETF bounded subtotal.
    No discrepancy threshold constitutes an approval or legal certification.
    """
    import taxcalc
    installed = version("taxcalc")
    if installed != expected_version:
        raise ValueError(f"Tax-Calculator version {installed} != pinned {expected_version}")
    records = taxcalc.Records(
        data=pd.DataFrame([case.records()]), start_year=case.year,
        gfactors=None, weights=None, exact_calculations=True,
    )
    policy = taxcalc.Policy()
    policy.set_year(case.year)
    calc = taxcalc.Calculator(policy=policy, records=records)
    if calc.current_year != case.year:
        raise ValueError("Unexpected tax year.")
    calc.calc_all()
    def value(name):
        x = float(calc.array(name)[0])
        if not isfinite(x):
            raise ValueError(f"Nonfinite Tax-Calculator output: {name}")
        return x

    local = local_result(case)
    federal, niit = value("taxbc"), value("niit")
    return {
        "case": asdict(case), "taxcalc_version": installed,
        "status": "RESEARCH_ONLY_DIAGNOSTIC",
        "local_regular_tax": local["federal_total"],
        "external_regular_tax": federal,
        "regular_tax_difference_local_minus_external": local["federal_total"] - federal,
        "local_niit": local["niit_tax"], "external_niit": niit,
        "niit_difference_local_minus_external": local["niit_tax"] - niit,
        "external_amt_not_in_local_scope": value("c09600"),
        "external_income_tax_including_other_modeled_rules": value("iitax"),
    }


def synthetic_cases():
    """Boundary-focused fictional filing units, not customer information."""
    inputs = (
        (0, 0, 10000, 0, 0, 0),
        (40000, 0, 50000, 0, 0, 0),
        (100000, 25000, 40000, 2000, 3000, 1000),
        (190000, 10000, 50000, 2000, 10000, 1000),
        (600000, 20000, 150000, 1000, 10000, 2000),
        (100000, -10000, 25000, 1000, 3000, 0),
        (100000, -10000, -5000, 1000, 3000, 0),
        (5000, -5000, 0, 0, 20000, 0),
    )
    return [TaxCase(y, s, *v) for y in range(2021, 2027)
            for s in STATUS for v in inputs]



def compare_many(cases, expected_version):
    """Batch same-year independent tax cases to avoid 192 repeated model setups."""
    import taxcalc
    installed = version("taxcalc")
    if installed != expected_version:
        raise ValueError("Tax-Calculator version mismatch")
    cases = list(cases)
    rows = []
    for year in sorted({c.year for c in cases}):
        group = [c for c in cases if c.year == year]
        records = taxcalc.Records(
            data=pd.DataFrame([dict(c.records(), RECID=i+1) for i,c in enumerate(group)]),
            start_year=year, gfactors=None, weights=None, exact_calculations=True)
        policy = taxcalc.Policy()
        policy.set_year(year)
        calc = taxcalc.Calculator(policy=policy, records=records)
        if calc.current_year != year:
            raise ValueError("Unexpected tax year")
        calc.calc_all()
        for i, c in enumerate(group):
            def value(name):
                x = float(calc.array(name)[i])
                if not isfinite(x):
                    raise ValueError(f"Nonfinite Tax-Calculator output: {name}")
                return x
            local = local_result(c)
            federal, niit = value("taxbc"), value("niit")
            rows.append({
                "case": asdict(c), "taxcalc_version": installed,
                "status": "RESEARCH_ONLY_DIAGNOSTIC",
                "local_regular_tax": local["federal_total"], "external_regular_tax": federal,
                "regular_tax_difference_local_minus_external": local["federal_total"] - federal,
                "local_niit": local["niit_tax"], "external_niit": niit,
                "niit_difference_local_minus_external": local["niit_tax"] - niit,
                "external_amt_not_in_local_scope": value("c09600"),
                "external_income_tax_including_other_modeled_rules": value("iitax")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxcalc-version", required=True,
                        help="Exact installed version, recorded in output")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = {
        "status": "RESEARCH_ONLY_DIAGNOSTIC",
        "limitations": ["Synthetic cases only; no tax return or approval.",
                        "Regular tax and NIIT compared separately from AMT/credits.",
                        "No state tax, Section 1256, wash sales, carryover roll-forward, "
                        "special-rate gains, Section 199A, or Roth validation."],
        "cases": compare_many(synthetic_cases(), args.taxcalc_version),
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
