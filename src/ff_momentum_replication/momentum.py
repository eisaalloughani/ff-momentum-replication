"""Replicate the momentum factor from decile portfolios and compare with UMD."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ff_momentum_replication.paths import DATA_PROCESSED, FIGURES, ROOT, TABLES

COLORS = {"wml": "#257de0", "umd": "#f47230"}
LABELS = {"wml": "WML (decile 10 − decile 1)", "umd": "UMD (Fama-French)"}


def load_momentum(weighting: str = "vw") -> pd.DataFrame:
    """Return monthly WML built from momentum deciles alongside French's UMD."""
    deciles = pd.read_parquet(DATA_PROCESSED / f"mom10_{weighting}.parquet")
    umd = pd.read_parquet(DATA_PROCESSED / "umd.parquet")
    wml = (deciles["p10"] - deciles["p1"]).rename("wml")
    return pd.concat([wml, umd["umd"]], axis=1, join="inner")


def summary_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualized summary statistics for monthly return series."""
    mean, std, n = returns.mean(), returns.std(), returns.count()
    return pd.DataFrame(
        {
            "mean_ann": mean * 12,
            "vol_ann": std * np.sqrt(12),
            "sharpe_ann": mean / std * np.sqrt(12),
            "t_mean": mean / (std / np.sqrt(n)),
            "min": returns.min(),
            "max": returns.max(),
            "corr_umd": returns.corrwith(returns["umd"]),
            "n_months": n,
        }
    )


def plot_cumulative(returns: pd.DataFrame) -> plt.Figure:
    """Plot growth of $1 for each return series on a log scale."""
    cum = (1 + returns).cumprod()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for col in cum.columns:
        ax.plot(cum.index, cum[col], color=COLORS[col], lw=1.5, label=LABELS[col])
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title(
        f"Cumulative returns, {cum.index[0]:%b %Y} to {cum.index[-1]:%b %Y}",
        loc="left",
    )
    ax.grid(axis="y", color="0.9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    returns = load_momentum()
    stats = summary_stats(returns)
    stats.round(4).to_csv(TABLES / "wml_vs_umd_summary.csv")
    returns.nsmallest(10, "wml").round(4).to_csv(TABLES / "wml_worst_months.csv")

    fig = plot_cumulative(returns)
    fig.savefig(FIGURES / "cumulative_wml_umd.png", dpi=200)

    print(stats.round(3).to_string())
    for path in sorted(TABLES.glob("wml_*.csv")) + [FIGURES / "cumulative_wml_umd.png"]:
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
