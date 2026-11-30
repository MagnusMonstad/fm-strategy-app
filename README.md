# Growth + Value with a valuation switch

Streamlit app and Colab notebook for the group assignment of **2270 Financial Modelling (Nova SBE, 2026/27), Moodle group BV**.
The app and the notebook use the same engine (`strategy.py`), so they produce the same numbers.

- **Live app:** https://fm-group-bv-strategy.streamlit.app
- **Notebook in Colab:** https://colab.research.google.com/github/MagnusMonstad/fm-strategy-app/blob/main/FM_group_BV_notebook.ipynb
- **Group members:** TODO

## The strategy
A long-only ETF portfolio for young US retail investors, rebalanced on the first trading day of each January:

| Regime | VTI | IWF | IWD | EEM | AGG | GLD |
|---|---|---|---|---|---|---|
| Base | 40% | 10% | 10% | 10% | 20% | 10% |
| Defensive | 35% | 5% | 15% | 10% | 25% | 10% |

**Valuation signal.** For the January decision of year Y, take the market value of US corporate equity divided by
GDP (FRED NCBEILQ027S / 1000 / GDP) in **Q3 of Y-1**, the latest quarter the Fed had published (its Z.1 release
comes out in the second week of December). The portfolio is **defensive** when this value is strictly above the
**75th percentile of the last 80 quarterly values (20 years)**, the current one included.

Benchmarks: 70% SPY / 30% AGG (rebalanced annually) and 100% SPY. Transaction costs of 10 bps of traded value apply
to all portfolios, including the initial purchase.

## Two views
| View | For | Pages |
|---|---|---|
| **Simple** (default) | Young, new investors | **Start here**: the strategy in plain words, what $10,000 became, worst fall, honest verdict · **Your money**: savings-plan simulator (starting amount + monthly saving), how long to stay invested, good and bad years · **How it works**: the six funds, the yearly check explained, risks, glossary |
| **Analyst** (toggle in the sidebar) | Analysts, examiners | Analyst dashboard · Performance (all measures, calendar, monthly, rolling, distribution, risk-return map) · Risk (drawdowns, rolling risk, crises, VaR/CVaR) · Benchmark & attribution · Valuation signal (decision log) · Portfolio (weights, drift, ETF statistics, correlations, trades) · Scenario lab (costs, signal-design grid, sub-periods) · Method & integrity (live checks, formulas, limitations) |

The simple view always shows the prospectus base case. In the analyst view you can change:
- valuation signal on or off
- transaction costs (0-100 basis points)
- valuation data used in January (Q3 of the previous year = base case, or Q2 = extra-safe)
- "expensive" threshold (50th, 75th or 90th percentile) and the history it uses (10, 20 or 30 years)
- backtest period (any range of at least three calendar years between 2005 and 2025)

A green badge confirms when the settings equal the prospectus base case.

## Files
| File | Content |
|---|---|
| `FM_group_BV_notebook.ipynb` | The full analysis for the prospectus (runs in a fresh Colab session, 12 verification checks). |
| `strategy.py` | All calculations: data download, signal, backtest, performance measures. Identical to the `%%writefile strategy.py` cell in the notebook. |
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
