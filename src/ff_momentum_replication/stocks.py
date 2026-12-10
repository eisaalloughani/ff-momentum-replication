"""Stock-level prices from Yahoo Finance and momentum signals."""

import pandas as pd
import yfinance as yf

from ff_momentum_replication.paths import DATA_PROCESSED, DATA_RAW, ROOT

TICKERS = [
    # Technology
    "AAPL",
    "MSFT",
    "IBM",
    "INTC",
    "CSCO",
    "ORCL",
    "TXN",
    "QCOM",
    "ADBE",
    "AMZN",
    # Financials
    "JPM",
    "BAC",
    "WFC",
    "C",
    "AXP",
    "GS",
    "MS",
    "USB",
    # Health care
    "JNJ",
    "PFE",
    "MRK",
    "ABT",
    "LLY",
    "BMY",
    "AMGN",
    "MDT",
    "UNH",
    # Energy
    "XOM",
    "CVX",
    "COP",
    "SLB",
    # Consumer
    "PG",
    "KO",
    "PEP",
    "WMT",
    "HD",
    "MCD",
    "NKE",
    "COST",
    "LOW",
    "TGT",
    # Industrials
    "GE",
    "MMM",
    "CAT",
    "BA",
    "HON",
    "LMT",
    "UPS",
    "DE",
    # Communication
    "T",
    "VZ",
    "DIS",
    "CMCSA",
    # Utilities
    "NEE",
    "DUK",
    "SO",
]
START = "1999-01-01"
PRICES_RAW = DATA_RAW / "yf_daily_close.parquet"
PANEL = DATA_PROCESSED / "stock_panel.parquet"


def download_prices(
    tickers: list[str] = TICKERS, start: str = START, overwrite: bool = False
) -> pd.DataFrame:
    """Return daily split- and dividend-adjusted closes, cached in data/raw."""
    if PRICES_RAW.exists() and not overwrite:
        return pd.read_parquet(PRICES_RAW)

    px = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    close = px["Close"].dropna(how="all")
    missing = sorted(set(tickers) - set(close.columns[close.notna().any()]))
    if missing:
        raise ValueError(f"no price data for: {', '.join(missing)}")

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    close.to_parquet(PRICES_RAW)
    return close


def monthly_prices(close: pd.DataFrame) -> pd.DataFrame:
    """Month-end adjusted closes, dropping an incomplete final month."""
    monthly = close.resample("ME").last()
    last_day = close.index[-1]
    if last_day < last_day + pd.offsets.BMonthEnd(0):
        monthly = monthly.iloc[:-1]
    return monthly


def build_panel(close: pd.DataFrame) -> pd.DataFrame:
    """Stock-month panel of returns, 12-2 momentum, and prior-month return."""
    px = monthly_prices(close)
    ret = px / px.shift(1) - 1
    signals = {
        "ret": ret,
        "mom": px.shift(2) / px.shift(13) - 1,
        "rev": ret.shift(1),
    }
    panel = pd.concat(signals, axis=1).stack(level=1)
    panel.index.names = ["date", "ticker"]
    return panel.dropna().reset_index()


def save_panel() -> pd.DataFrame:
    """Build the stock-month panel from cached prices and write it to data/processed."""
    panel = build_panel(download_prices())
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL, index=False)
    return panel


if __name__ == "__main__":
    panel = save_panel()
    print(f"wrote {PANEL.relative_to(ROOT)}: {len(panel):,} stock-months")
    print(
        f"{panel['ticker'].nunique()} tickers, "
        f"{panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m}"
    )
