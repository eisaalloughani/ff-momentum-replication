# Momentum: Factor Replication and Stock-Level Panel Evidence

Replication of the U.S. momentum factor from Kenneth French's Data Library, time-series factor regressions of momentum returns, and stock-level panel regressions with fixed effects and clustered standard errors.

## Questions

1. Does a long-short portfolio built from the top and bottom momentum deciles reproduce French's momentum factor (UMD)?
2. Is momentum explained by the Fama-French three- and five-factor models?
3. Does past-year return predict next-month returns at the stock level, and how sensitive is that inference to fixed effects and clustering choices?

## Data

| Source | Series | Sample |
|---|---|---|
| Kenneth French Data Library | FF3 factors, FF5 factors (2x3), momentum factor (Mom), 10 portfolios formed on prior 12-2 returns | Monthly, 1926-07 to 2026-10 (CRSP 202610 vintage) |
| Yahoo Finance (`yfinance`) | Split- and dividend-adjusted daily closes for 56 large-cap U.S. stocks | Monthly panel, 2000-02 to 2026-11 |

Raw files are downloaded at run time and stored outside version control. `data/raw/manifest.json` records the download time and SHA-256 hash of each French file.

## Method

- **WML**: value-weighted top decile minus bottom decile of the momentum-sorted portfolios. UMD is French's 2x3 size-momentum factor, so the two should be highly correlated but not identical.
- **Factor regressions**: WML and UMD regressed on FF3 (full sample and post-1963) and FF5 (post-1963) factors, with Newey-West standard errors (6 lags, small-sample corrected). The post-1963 FF3 specification holds the sample fixed so that the FF3 to FF5 comparison isolates the added factors.
- **Stock-level panel**: next-month return on the 12-2 momentum signal (return from month t-12 to t-2) and the prior-month return, with month and firm fixed effects and firm or two-way (firm and month) clustered standard errors. A within-month percentile rank of momentum is used as an outlier-robust alternative. Estimates from `pyfixest` are verified against `linearmodels` under matched small-sample corrections on every run.

## Results

### WML versus UMD

![Cumulative returns of WML and UMD](results/figures/cumulative_wml_umd.png)

| | Mean (ann.) | Volatility (ann.) | Sharpe | t(mean) | Worst month | Corr. with UMD |
|---|---|---|---|---|---|---|
| WML | 13.6% | 27.7% | 0.49 | 4.91 | -77.7% | 0.91 |
| UMD | 7.3% | 16.3% | 0.45 | 4.49 | -52.6% | 1.00 |

The decile spread is a more concentrated bet than UMD, roughly doubling both mean and volatility with a similar Sharpe ratio. The worst months (July and August 1932, September 1939, April 2009, January 2001) all follow sharp market rebounds after declines, consistent with the momentum crashes documented by Daniel and Moskowitz (2016).

### Factor regressions

Monthly alpha in percent, Newey-West t-statistics in parentheses.

| | WML FF3 | WML FF3 1963+ | WML FF5 1963+ | UMD FF3 | UMD FF3 1963+ | UMD FF5 1963+ |
|---|---|---|---|---|---|---|
| Alpha (%/mo) | 1.70 (9.11) | 1.61 (7.07) | 1.51 (5.22) | 0.93 (8.23) | 0.81 (5.90) | 0.74 (4.36) |
| Mkt-RF | -0.37 (-4.18) | -0.37 (-3.58) | -0.32 (-3.19) | -0.22 (-3.56) | -0.19 (-3.21) | -0.16 (-2.66) |
| SMB | -0.27 (-2.14) | -0.19 (-1.09) | -0.17 (-1.01) | -0.06 (-0.69) | -0.03 (-0.28) | -0.01 (-0.13) |
| HML | -0.75 (-4.70) | -0.65 (-3.45) | -0.82 (-3.99) | -0.46 (-3.79) | -0.34 (-3.06) | -0.47 (-3.81) |
| RMW | | | 0.08 (0.27) | | | 0.07 (0.36) |
| CMA | | | 0.43 (1.39) | | | 0.28 (1.52) |
| R² | 0.24 | 0.10 | 0.11 | 0.23 | 0.08 | 0.09 |
| N | 1198 | 760 | 760 | 1198 | 760 | 760 |

Neither model explains momentum. Alphas exceed raw average returns because momentum loads negatively on the market, size, and especially value. Holding the sample fixed, adding RMW and CMA lowers the WML alpha by only 0.10% per month.

### Stock-level panel

Dependent variable: monthly return. t-statistics in parentheses.

| | (1) | (2) | (3) | (4) | (5) |
|---|---|---|---|---|---|
| Momentum (12-2) | -0.0013 (-0.27) | -0.0033 (-0.65) | -0.0033 (-2.43) | | |
| Momentum rank | | | | -0.0018 (-0.46) | -0.0042 (-1.06) |
| Prior-month return | -0.0148 (-0.88) | -0.0182 (-1.09) | -0.0182 (-2.03) | -0.0148 (-0.87) | -0.0181 (-1.08) |
| Fixed effects | Month | Firm, Month | Firm, Month | Month | Firm, Month |
| Clustering | Firm, Month | Firm, Month | Firm | Firm, Month | Firm, Month |
| N | 18,018 | 18,018 | 18,018 | 18,018 | 18,018 |

There is no detectable momentum in this sample. Adding firm fixed effects pushes the estimate further negative, consistent with the mechanical bias that arises when a signal built from a stock's own past returns is demeaned within firm (Nickell, 1981). Clustering by firm alone (column 3) overstates precision relative to two-way clustering (column 2), because returns and momentum are correlated across stocks within a month.

## Limitations

The stock-level analysis is a methods exercise and its point estimates should not be read as evidence on momentum:

- **Survivorship bias**: the universe consists of large firms that exist today, which omits failed and delisted firms, disproportionately past losers.
- **Small, non-representative universe**: 56 large caps, versus all NYSE, AMEX, and NASDAQ common stocks in the portfolio-level data.
- **Adjusted prices**: Yahoo Finance adjusts history for splits and dividends and revises it over time, so a fresh download may differ slightly from the results reported here.
- **No historical market capitalization**, so returns cannot be value-weighted or size-controlled.

The natural extension is to rebuild the panel from CRSP monthly stock files via WRDS (common shares, delisting-adjusted returns, NYSE breakpoints), which the pipeline is structured to accommodate.

## Reproducing the results

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python version and all dependencies from `uv.lock`.

```bash
git clone https://github.com/eisaalloughani/ff-momentum-replication.git
cd ff-momentum-replication
uv sync
uv run ff-momentum
```

This downloads the data, rebuilds `data/processed/`, and regenerates every table and figure in `results/`.

## Repository structure

```
src/ff_momentum_replication/
    paths.py         project paths
    download.py      Ken French Data Library downloads
    clean.py         parsing of French files into monthly tables
    momentum.py      WML construction, summary statistics, cumulative return figure
    regressions.py   time-series factor regressions
    stocks.py        Yahoo Finance prices and stock-level momentum signals
    panel.py         fixed-effects panel regressions
    pipeline.py      end-to-end pipeline (ff-momentum)
results/
    figures/         generated figures
    tables/          generated tables (CSV)
```

## References

- Asness, C. S., T. J. Moskowitz, and L. H. Pedersen (2013). Value and momentum everywhere. *Journal of Finance* 68(3), 929-985.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1), 57-82.
- Daniel, K., and T. J. Moskowitz (2016). Momentum crashes. *Journal of Financial Economics* 122(2), 221-247.
- Fama, E. F., and K. R. French (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics* 33(1), 3-56.
- Fama, E. F., and K. R. French (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1-22.
- Jegadeesh, N., and S. Titman (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. *Journal of Finance* 48(1), 65-91.
- Nickell, S. (1981). Biases in dynamic models with fixed effects. *Econometrica* 49(6), 1417-1426.