# Growth + Value with a valuation switch

Streamlit app for the group assignment of **2270 Financial Modelling (Nova SBE, 2026/27), Moodle group BV**.
It backtests the same strategy as our Colab notebook, using the same code, and lets you change
the assumptions and see the effect on performance against the benchmarks.

- **Live app:** https://fm-group-bv-strategy.streamlit.app
- **Group members:** TODO

## The strategy
A long-only ETF portfolio for young US retail investors, rebalanced on the first trading day of each January:

| Regime | VTI | IWF | IWD | EEM | AGG | GLD |
|---|---|---|---|---|---|---|
| Base | 40% | 10% | 10% | 10% | 20% | 10% |
| Defensive | 35% | 5% | 15% | 10% | 25% | 10% |

The portfolio is **defensive** when the market value of US corporate equity divided by GDP (FRED
NCBEILQ027S / GDP), taken from Q2 of the previous year, is above its median over the previous 10 years.
Benchmarks: 70% SPY / 30% AGG (rebalanced annually) and 100% SPY. Transaction costs apply to all portfolios.

## What the app shows
| Page | Content |
|---|---|
| Overview | Key measures vs 70/30, interactive growth of an investment (zoom, log/linear, any amount), current positioning, scorecard, plain-language conclusions |
| Performance | Full performance table with explanations, calendar-year and monthly returns, rolling 1/3/5-year return, volatility and Sharpe, return distribution, risk-vs-return map |
| Risk | Underwater chart, five deepest drawdowns, rolling volatility and beta, crisis test, Value-at-Risk and expected shortfall |
| Benchmark & attribution | Relative wealth vs 70/30, rolling alpha, return contribution by ETF, exposure vs the benchmark |
| Valuation signal | How the switch works, valuation ratio vs threshold, decision log, what the signal added year by year |
| Portfolio | Target weights, weight drift, statistics and correlations of the six ETFs, full trade log |
| Scenario lab | Transaction-cost sensitivity, signal-design grid (threshold window x data lag), sub-period check |
| Method & integrity | Live model checks, pipeline, formulas, limitations |

## What you can change
- Valuation signal on or off
- Transaction costs (0-100 basis points)
- Which quarter of valuation data is used in January (Q2 or Q3 of the previous year)
- Length of the window for the "expensive" threshold (5, 10 or 15 years)
- Backtest period (any range of at least three calendar years between 2005 and 2025)

With the default settings the app reproduces the prospectus base case (a green badge confirms it).

## Files
| File | Content |
|---|---|
| `strategy.py` | All calculations: data download, signal, backtest, performance measures. Identical to the `%%writefile strategy.py` cell in our notebook. |
| `app.py` | The user interface only (no financial calculations). |
| `.streamlit/config.toml`, `assets/logo.svg` | Theme and logo. |
| `requirements.txt` | Exact package versions the app was tested with. |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push these files to a **public** GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub → **Create app** → choose this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 or newer, then **Deploy**.

## Data
Downloaded live through APIs, no data files in the repository: Yahoo Finance via `yfinance` (daily
adjusted close prices, i.e. total returns, 3 Jan 2005 to 31 Dec 2025) and FRED's public CSV endpoint
(DTB3, NCBEILQ027S, GDP). Data are cached for 24 hours.

## Disclaimer
Educational project. Past performance does not predict future results. Not investment advice.
