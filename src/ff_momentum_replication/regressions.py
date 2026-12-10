"""Time-series factor regressions of momentum returns."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ff_momentum_replication.momentum import load_momentum
from ff_momentum_replication.paths import DATA_PROCESSED, ROOT, TABLES

NW_LAGS = 6
FF5_START = "1963-07"

FACTORS = {
    "ff3": ["mkt_rf", "smb", "hml"],
    "ff5": ["mkt_rf", "smb", "hml", "rmw", "cma"],
}
SPECS = {
    "FF3": ("ff3", None),
    "FF3 1963+": ("ff3", FF5_START),
    "FF5 1963+": ("ff5", FF5_START),
}
TERMS = ["Intercept", *FACTORS["ff5"]]

Results = dict[tuple[str, str], RegressionResultsWrapper]


def factor_regression(
    data: pd.DataFrame, y: str, factors: list[str], lags: int = NW_LAGS
) -> RegressionResultsWrapper:
    """OLS of y on factors with Newey-West standard errors."""
    formula = f"{y} ~ {' + '.join(factors)}"
    return smf.ols(formula, data=data).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )


def run_regressions() -> Results:
    """Regress WML and UMD on FF3 and FF5 factors over full and post-1963 samples."""
    returns = load_momentum()
    factor_data = {
        name: pd.read_parquet(DATA_PROCESSED / f"{name}.parquet") for name in FACTORS
    }

    results = {}
    for y in returns.columns:
        for spec, (model, start) in SPECS.items():
            data = returns[[y]].join(factor_data[model], how="inner")
            if start is not None:
                data = data.loc[start:]
            results[(y, spec)] = factor_regression(data, y, FACTORS[model])
    return results


def tidy(results: Results) -> pd.DataFrame:
    """Coefficients, Newey-West standard errors, and t-statistics in long format."""
    frames = [
        pd.DataFrame(
            {
                "dep": y,
                "spec": spec,
                "term": res.params.index,
                "coef": res.params.values,
                "se_nw": res.bse.values,
                "t_nw": res.tvalues.values,
                "p_nw": res.pvalues.values,
                "r2": res.rsquared,
                "n": int(res.nobs),
            }
        )
        for (y, spec), res in results.items()
    ]
    return pd.concat(frames, ignore_index=True)


def paper_table(results: Results) -> pd.DataFrame:
    """Coefficients with Newey-West t-statistics below; alpha in percent per month."""
    columns = {}
    for key, res in results.items():
        cells = {}
        for term in TERMS:
            if term in res.params.index:
                scale = 100 if term == "Intercept" else 1
                cells[(term, "coef")] = f"{res.params[term] * scale:.2f}"
                cells[(term, "t")] = f"({res.tvalues[term]:.2f})"
        cells[("R2", "coef")] = f"{res.rsquared:.2f}"
        cells[("N", "coef")] = str(int(res.nobs))
        columns[key] = cells

    rows = [(t, s) for t in TERMS for s in ("coef", "t")] + [
        ("R2", "coef"),
        ("N", "coef"),
    ]
    table = pd.DataFrame(columns).reindex(rows).fillna("")
    table.index = [
        ("alpha (%/mo)" if t == "Intercept" else t) if s == "coef" else ""
        for t, s in rows
    ]
    return table


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    results = run_regressions()

    tidy(results).to_csv(
        TABLES / "factor_regressions_long.csv", index=False, float_format="%.6f"
    )
    table = paper_table(results)
    table.to_csv(TABLES / "factor_regressions.csv")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table)
    for name in ("factor_regressions.csv", "factor_regressions_long.csv"):
        print("wrote", (TABLES / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
