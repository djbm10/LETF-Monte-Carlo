"""Optional local TAXSIM historical federal tax estimator.

Pinned native executable must be obtained separately and hash-verified.
No network, private-data export, auto-install, or tax filing. Federal-only
fictional/explicit household scenarios; not a pre-2021 account ledger.
TAXSIMTEST field reference: https://taxsim.nber.org/taxsimtest/
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from hashlib import sha256
from io import StringIO
import math
from pathlib import Path
import subprocess

PIN = "7e9b52f0f43d4f53ee706bfa3c293551591582503b3dec5e002ca85d5380b44d"
BUILD = "cd2026120313"
SOURCE = "https://github.com/PolicyEngine/taxsim/releases/tag/v2026.12.08"
STATUS = {"single":1, "married":2}
FIELDS = ("taxsimid","year","state","mstat","page","sage","depx",
          "pwages","swages","dividends","intrec","stcg","ltcg","idtl")


@dataclass(frozen=True)
class HistoricalTaxCase:
    year: int
    filing_status: str
    wages: float
    spouse_wages: float = 0.
    interest: float = 0.
    ordinary_dividends: float = 0.
    qualified_dividends: float = 0.
    short_gain_net: float = 0.
    long_gain_net: float = 0.
    age: int = 40
    spouse_age: int = 40

    def __post_init__(self):
        if type(self.year) is not int or not 1960<=self.year<=2025:
            raise ValueError("Pinned TAXSIM build supports 1960–2025 federal law")
        if self.filing_status not in STATUS:
            raise ValueError("Independent single or joint household only")
        if type(self.age) is not int or type(self.spouse_age) is not int or not 18<=self.age<=64 or not 18<=self.spouse_age<=64:
            raise ValueError("Independent adults age 18–64 only")
        if any(isinstance(x,bool) or not math.isfinite(x) for x in
               (self.wages,self.spouse_wages,self.interest,self.ordinary_dividends,
                self.qualified_dividends,self.short_gain_net,self.long_gain_net)):
            raise ValueError("Finite income amounts required")
        if min(self.wages,self.spouse_wages,self.interest,self.ordinary_dividends,self.qualified_dividends)<0:
            raise ValueError("Wages, interest and dividends cannot be negative")
        if self.filing_status=="single" and self.spouse_wages:
            raise ValueError("Spouse earnings require joint filing")
        if self.year<2003 and self.qualified_dividends:
            raise ValueError("Qualified-dividend classification not applicable before 2003")

    def row(self, idx):
        # Pre-2003 ordinary dividends must remain dividends (historical
        # exclusions may apply), after 2002 unqualified dividends are mapped
        # to taxable interest per TAXSIM documentation for this limited scope.
        div=self.ordinary_dividends if self.year<2003 else self.qualified_dividends
        interest=self.interest+(self.ordinary_dividends if self.year>=2003 else 0.)
        return (idx,self.year,0,STATUS[self.filing_status],self.age,
                self.spouse_age if self.filing_status=="married" else 0,0,
                self.wages,self.spouse_wages,div,interest,self.short_gain_net,self.long_gain_net,2)


def calculate(cases, executable):
    """Returns federal liability as modeled by TAXSIM, not regular tax alone.

    Signed gains must already reflect applicable wash-sale and carryover
    adjustments. No dependent credits, itemization, special-rate property,
    or individual investment tax histories are inferred by this wrapper.
    """
    cases=list(cases)
    if not cases or len(cases)>10000 or not all(isinstance(c,HistoricalTaxCase) for c in cases):
        raise ValueError("1–10,000 explicit HistoricalTaxCase inputs required")
    path=Path(executable).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError("Unverified TAXSIM executable hash")
    buf=StringIO()
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(c.row(i) for i,c in enumerate(cases,1))
    # No shell, secrets, network request or filesystem output.
    process=subprocess.run([str(path)],input=buf.getvalue(),text=True,
                           capture_output=True,check=True,timeout=90)
    reader=csv.DictReader(StringIO(process.stdout))
    if not reader.fieldnames or BUILD not in reader.fieldnames:
        raise ValueError("Unrecognized TAXSIM output build")
    out={}
    for row in reader:
        try:
            case_id=int(float(row["taxsimid"]))
            year=int(row["year"])
            liability=float(row["fiitax"])
            state=float(row["siitax"])
        except (ValueError,KeyError,TypeError) as exc:
            raise ValueError("Invalid TAXSIM result row") from exc
        if not 1<=case_id<=len(cases) or case_id in out or year!=cases[case_id-1].year:
            raise ValueError("Tax case coverage mismatch")
        if not math.isfinite(liability) or state!=0:
            raise ValueError("Nonfinite or nonfederal result")
        out[case_id]={"case":asdict(cases[case_id-1]),"federal_income_tax":liability,
                      "build":BUILD,"binary_sha256":PIN,"source":SOURCE,
                      "status":"EXTERNAL_TAX_ESTIMATE_NOT_FULL_LEDGER"}
    if len(out)!=len(cases):
        raise ValueError("Missing TAXSIM rows")
    return [out[i] for i in range(1,len(cases)+1)]
