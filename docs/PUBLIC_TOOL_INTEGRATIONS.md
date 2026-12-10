# Public library integrations (opt-in research)

This branch adds optional Python integrations and a common result-exchange
format on top of PR43/44. No automatic dependency installation, no vendor data
redistribution, no production overrides, no external orders, no changed gates.
The adapters were written against published APIs; external runtimes have not
been executed in this session. Mock tests establish wiring only.

| Tool | Integration |
|---|---|
| Tax-Calculator | Existing PR44: letf.tax.external_benchmark, frozen policy fixture |
| PolicyEngine US | public_integrations.policyengine_tax (caller-supplied fictional situation) |
| NBER TAXSIM | public_exchange: normalized offline tax outputs |
| Testfol Margin Stresser | public_exchange: offline results, GPLv2 source not copied |
| TaxRebalance | public_integrations.taxrebalance_proposal (proposal only) |
| QuantConnect LEAN | public_exchange: normalize independently run replay, no native engine adapter |
| QuantLib | public_integrations.option_prices |
| Vollib | public_integrations.option_prices |
| L-ETF | public_exchange: independently run export; license/runtime not verified |
| SMA200-BT | public_integrations.sma200_returns |
| ARCH | public_integrations.bootstrap_diagnostic |
| VectorBT | public_integrations.vectorbt_replay |
| Cvxportfolio | public_integrations.cvx_fixed_weights |
| EdgarTools | public_integrations.nport_swaps (local XML, series check and SHA256) |
| Testfolio | public_exchange: normalized export, not website automation |

## Usage

Install only the specific library in a separate environment compatible with
the project and record its exact installed version. Do not update
requirements-audit.lock or import these modules into production run().
Examples (replace VERSION with actual pinned version; no package downloads
or data access are triggered by these examples except explicit user install):

    from letf.public_integrations import option_prices
    result = option_prices(spot=100, strike=100, years=2, rate=.04,
        dividend_yield=.01, volatility=.25, flag="c",
        quantlib_version="VERSION", vollib_version="VERSION")

Other functions are documented in their docstrings. ARCH receives a complete
dated training DataFrame and cutoff. VectorBT uses one asset and next-open
fills from prior-close targets, with no taxes or cash yield. CVX uses forward
period returns and fixed fully funded weights, no transaction costs. These
are comparison subsets only, not replacements for account mechanics.
TaxRebalance accepts caller-supplied tax lots and covariance; proposed trades
are not routed to a broker or ledger. PolicyEngine requires a fictional
household structure compatible with the pinned release. EdgarTools parses
local N-PORT XML and verifies the intended fund series; independently verify
the SEC accession and publication date and check raw contract fields before
using the result. A snapshot cannot determine daily borrowing costs.

## Separate engines and websites

Run them independently using identical dated inputs, costs, cash-flow
conventions and scope. Convert their outputs and the LETF outputs to
key,value CSV files (date for wealth, case ID for tax). Create JSON manifest:

    {
      "tool": "lean", "kind": "wealth", "external_version": "PIN",
      "local_commit": "COMMIT", "scenario_id": "PREDECLARED_ID",
      "convention": "no_cash_flows_same_currency_total_return",
      "input_sha256": "64 lowercase hex characters",
      "local_csv": "local.csv", "local_sha256": "HASH",
      "external_csv": "external.csv", "external_sha256": "HASH",
      "limitations": "Known scope differences and source IDs"
    }

    python -m letf.public_exchange --manifest private/manifest.json \
      --output audit-output/new-external-comparison.json

For tax use kind=tax and state matched units, filing assumptions and tax
definition in convention. The common format does not extract tool-specific
native results automatically. Output must be new. Wealth metrics are external
vs local, not actual fund accuracy. Hashes prove byte identity only.

## Evidence boundaries and references

Prior PR43 reconstruction and PR44 tax code remain untouched. An external
engine may be more comprehensive without being more accurate for a particular
historical input. No TQQQ CAGR improvement is established, no forecast is
approved. Run actual paired validation, reconcile every discrepancy and retain
frozen gates before considering core engine adoption.

API references:
- https://quantlib-python-docs.readthedocs.io/en/latest/pricing_engines.html
- https://vollib.org/
- https://arch.readthedocs.io/en/stable/bootstrap/generated/arch.bootstrap.optimal_block_length.html
- https://vectorbt.dev/api/portfolio/base/
- https://www.cvxportfolio.com/en/stable/simulator.html
- https://github.com/garroshub/taxrebalance
- https://github.com/prismlfx/sma200-bt
- https://github.com/PolicyEngine/policyengine-us
- https://edgartools.readthedocs.io/en/stable/guides/nport-data-object-guide/
- docs/EXTERNAL_OPEN_SOURCE_RESEARCH.md for scope and licensing decisions.

    python -m pytest -q tests/test_public_integrations.py

Offline fixtures/mocks do not certify optional package execution.
