"""Stock-level panel regressions of monthly returns on momentum signals."""

import pandas as pd
import pyfixest as pf
from linearmodels.panel import PanelOLS

from ff_momentum_replication.paths import ROOT, TABLES
from ff_momentum_replication.stocks import PANEL

SPECS = {
    "(1)": ("mom", "date", "ticker+date"),
    "(2)": ("mom", "ticker + date", "ticker+date"),
    "(3)": ("mom", "ticker + date", "ticker"),
    "(4)": ("mom_rank", "date", "ticker+date"),
    "(5)": ("mom_rank", "ticker + date", "ticker+date"),
}
FE_LABELS = {"date": "Month", "ticker + date": "Firm, Month"}
CLUSTER_LABELS = {"ticker": "Firm", "ticker+date": "Firm, Month"}
TERMS = ["mom", "mom_rank", "rev"]


def load_panel() -> pd.DataFrame:
    """Stock-month panel with the within-month percentile rank of momentum."""
    panel = pd.read_parquet(PANEL)
    panel["mom_rank"] = panel.groupby("date")["mom"].rank(pct=True)
    return panel


def run_panel_regressions(panel: pd.DataFrame) -> dict:
    """Estimate each specification in SPECS with pyfixest."""
    return {
        name: pf.feols(
            f"ret ~ {signal} + rev | {fe}", data=panel, vcov={"CRV1": cluster}
        )
        for name, (signal, fe, cluster) in SPECS.items()
    }


def check_against_linearmodels(panel: pd.DataFrame, tol: float = 1e-8) -> None:
    """Raise if pyfixest and linearmodels disagree under matched small-sample settings."""
    pf_fit = pf.feols(
        "ret ~ mom + rev | ticker + date",
        data=panel,
        vcov={"CRV1": "ticker+date"},
        ssc=pf.ssc(k_fixef="full", G_df="conventional"),
    )
    lm_fit = PanelOLS.from_formula(
        "ret ~ mom + rev + EntityEffects + TimeEffects",
        data=panel.set_index(["ticker", "date"]),
    ).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True, group_debias=True
    )

    for ours, theirs, label in [
        (pf_fit.coef(), lm_fit.params, "coefficients"),
        (pf_fit.se(), lm_fit.std_errors, "standard errors"),
    ]:
        gap = ((ours - theirs[ours.index]) / theirs[ours.index]).abs().max()
        if gap > tol:
            raise AssertionError(f"pyfixest and linearmodels {label} differ: {gap:.2e}")


def paper_table(fits: dict, n_obs: int) -> pd.DataFrame:
    """Coefficients with clustered t-statistics below each estimate."""
    columns = {}
    for name, fit in fits.items():
        _, fe, cluster = SPECS[name]
        coef, tstat = fit.coef(), fit.tstat()
        cells = {}
        for term in TERMS:
            if term in coef.index:
                cells[(term, "coef")] = f"{coef[term]:.4f}"
                cells[(term, "t")] = f"({tstat[term]:.2f})"
        cells[("Fixed effects", "coef")] = FE_LABELS[fe]
        cells[("Clustering", "coef")] = CLUSTER_LABELS[cluster]
        cells[("N", "coef")] = f"{n_obs:,}"
        columns[name] = cells

    rows = [(t, s) for t in TERMS for s in ("coef", "t")] + [
        ("Fixed effects", "coef"),
        ("Clustering", "coef"),
        ("N", "coef"),
    ]
    table = pd.DataFrame(columns).reindex(rows).fillna("")
    table.index = [t if s == "coef" else "" for t, s in rows]
    return table


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    check_against_linearmodels(panel)

    table = paper_table(run_panel_regressions(panel), len(panel))
    path = TABLES / "panel_regressions.csv"
    table.to_csv(path)

    with pd.option_context("display.width", 200):
        print(table)
    print("pyfixest and linearmodels agree; wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
