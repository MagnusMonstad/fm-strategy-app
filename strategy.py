"""
strategy.py -- the ENGINE of the "Growth + Value with a valuation switch" strategy
2270 Financial Modelling, Nova SBE, Group BV

This one file is used by BOTH the Colab notebook (created there with %%writefile) and the
Streamlit app (imported from GitHub). Same code -> the app's numbers are, by construction,
the notebook's numbers.

Conventions used everywhere (also stated in the prospectus)
- Daily data, SIMPLE returns (simple returns aggregate across assets in a portfolio).
- Annualisation: mean x 252, volatility x sqrt(252). Beta is not annualised.
- Timing: a rebalance on day t is decided with information available before day t and is
  traded at the CLOSE of day t, so it earns returns from day t+1 (Lecture 4 convention).
- Weights drift with prices between rebalances (buy-and-hold within the year).
- Transaction costs: tc_bps basis points of the value traded (buys + sells), charged to
  every portfolio including benchmarks, including the initial purchase.
"""

import time

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# =============================================================================
# 1. DATA
# =============================================================================

def download_prices(tickers, start, end, retries=3, wait=10):
    """Daily adjusted close prices from Yahoo Finance (yfinance).

    auto_adjust=True: prices are adjusted for splits AND dividends, so their percentage
    change is the total return. Fund expense ratios are already inside the price.
    NB: yfinance's `end` is EXCLUSIVE ('2026-01-01' -> last day is 31 Dec 2025).
    Yahoo occasionally rate-limits cloud servers (Colab, Streamlit), hence the retries.
    """
    import yfinance as yf

    tickers = list(tickers)
    for attempt in range(1, retries + 1):
        try:
            data = yf.download(tickers, start=start, end=end, interval="1d",
                               auto_adjust=True, progress=False)
            prices = data["Close"].reindex(columns=tickers)
            if not prices.empty and prices.notna().any().all():
                break
        except Exception as err:                       # network hiccup -> retry
            print(f"Attempt {attempt}: {err}")
        print(f"Yahoo download attempt {attempt} incomplete, retrying in {wait} s ...")
        time.sleep(wait)
    else:
        raise RuntimeError("Yahoo Finance download failed. Wait a minute and rerun.")

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.dropna(how="all")
    # an isolated missing quote (rare) is filled with the previous close = zero return
    prices = prices.ffill(limit=3)
    if prices.isna().any().any():
        raise ValueError(f"Missing prices remain:\n{prices.isna().sum()}")
    return prices


def download_fred(series_id, retries=3, wait=5):
    """One FRED series via its public CSV endpoint (as in Lectures 3 and 5; no API key).

    Returns a float Series indexed by date; empty or '.' entries become NaN.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_csv(url, index_col=0, parse_dates=True)
            if df.shape[1] == 1 and df.columns[0] == series_id:
                return pd.to_numeric(df.iloc[:, 0], errors="coerce").rename(series_id)
        except Exception as err:
            print(f"Attempt {attempt}: {err}")
        time.sleep(wait)
    raise RuntimeError(f"FRED download of {series_id} failed. Wait a minute and rerun.")


# =============================================================================
# 2. VALUATION SIGNAL
# =============================================================================

def valuation_ratio(equity_musd, gdp_busd):
    """Buffett-style indicator: market value of US corporate equity / GDP.

    equity_musd : FRED NCBEILQ027S, Nonfinancial corporate business; corporate equities;
                  liability, level -- MILLIONS of USD, quarterly, end of period.
    gdp_busd    : FRED GDP -- BILLIONS of USD, seasonally adjusted annual rate, quarterly.
    Both are dated by the FIRST day of the quarter on FRED (Q2 2014 -> 2014-04-01).
    """
    ratio = (equity_musd / 1_000) / gdp_busd          # millions -> billions, then divide
    ratio = ratio.dropna().rename("ratio")
    # smell test: the ratio is of order 1; 1000 would mean a units mistake
    assert ratio.between(0.1, 5).all(), "valuation ratio out of range: check units"
    return ratio


def latest_usable_quarter(year, pub_lag_quarters):
    """Date (FRED label) of the latest quarter usable for the January rebalance of `year`.

    pub_lag_quarters = 2 -> Q2 of year-1 (FRED date (year-1)-04-01), published ~mid-Sept.
    pub_lag_quarters = 1 -> Q3 of year-1 (FRED date (year-1)-07-01), published ~mid-Dec
                            (or later: Q3 2025 was only released on 9 Jan 2026).
    """
    return pd.Timestamp(year - 1, 1, 1) + pd.DateOffset(months=3 * (3 - pub_lag_quarters))


def annual_regimes(ratio, years, pub_lag_quarters=2, window_quarters=40):
    """Base or defensive regime for each year's January rebalance.

    For year Y: take the ratio in the latest usable quarter; 'expensive' if it is above the
    median of the last `window_quarters` usable quarterly values (the current one included).
    Returns one row per year: the table that documents there is no look-ahead.
    """
    rows = []
    for year in years:
        q_date = latest_usable_quarter(year, pub_lag_quarters)
        if q_date not in ratio.index:
            raise KeyError(f"No valuation data for {q_date.date()} (needed for {year})")
        usable = ratio.loc[:q_date]                  # nothing after the usable quarter
        window = usable.iloc[-window_quarters:]
        current, threshold = usable.iloc[-1], window.median()
        rows.append({
            "year": year,
            "quarter_used": f"Q{q_date.quarter} {q_date.year}",
            "ratio": current,
            "threshold": threshold,
            "regime": "defensive" if current > threshold else "base",
        })
    return pd.DataFrame(rows).set_index("year")


# =============================================================================
# 3. PORTFOLIO CONSTRUCTION
# =============================================================================

def rebalance_dates(index):
    """First trading day of each calendar year in a DatetimeIndex.

    The first one is the initial investment (it pays transaction costs too).
    """
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.year).min().values)


def target_weights(reb_dates, regime_by_year, base_w, defensive_w):
    """DataFrame of target weights: one row per rebalance date, one column per ticker."""
    rows = [base_w if regime_by_year[d.year] == "base" else defensive_w for d in reb_dates]
    w = pd.DataFrame(rows, index=reb_dates).fillna(0.0)
    assert np.allclose(w.sum(axis=1), 1.0), "target weights must sum to 1"
    assert (w >= 0).all().all(), "long-only: no negative weights"
    return w


# =============================================================================
# 4. BACKTEST ENGINE
# =============================================================================

def run_backtest(prices, weights, tc_bps):
    """Annually rebalanced, buy-and-hold-in-between portfolio with transaction costs.

    prices  : daily adjusted prices (DataFrame, columns = tickers)
    weights : target weights on rebalance dates (rows) for the same tickers (columns);
              the first row is the initial investment
    tc_bps  : cost in basis points of the value traded (10 = 0.10%)

    Returns
      results : DataFrame indexed by every trading day AFTER the initial investment with
                ret_gross (before costs), ret (net), turnover, cost, value (growth of 1)
      held    : DataFrame of end-of-day portfolio weights (after any trade that day)

    Why a loop and not `returns @ weights`? Fixed weights every day would mean rebalancing
    every day at zero cost (Lecture 4.3). Here weights drift with prices during the year.
    """
    weights = weights.reindex(columns=prices.columns).fillna(0.0)
    prices = prices.loc[weights.index[0]:]           # start on the investment date
    asset_ret = prices.pct_change().to_numpy()
    dates = prices.index
    reb = {d: weights.loc[d].to_numpy() for d in weights.index}
    tc = tc_bps / 10_000

    w = reb[dates[0]]                                # buy target weights at close of day 0
    turnover0 = np.abs(w).sum()                      # = 1.0: everything is bought
    pending_cost = tc * turnover0                    # paid at close of day 0

    n = len(dates) - 1
    gross, net, turn, cost = (np.zeros(n) for _ in range(4))
    held = np.zeros((n, len(w)))
    for i in range(1, len(dates)):
        k = i - 1
        growth = w * (1 + asset_ret[i])              # value of each holding per 1 of wealth
        g = growth.sum() - 1                          # portfolio return over day i
        w = growth / growth.sum()                     # drifted weights at close of day i
        c, to = 0.0, 0.0
        if dates[i] in reb:                           # rebalance at the close of day i
            target = reb[dates[i]]
            to = np.abs(target - w).sum()             # buys + sells, as share of wealth
            c = tc * to
            w = target
        if k == 0:                                    # attach initial purchase cost
            c, to = c + pending_cost, to + turnover0
        gross[k], turn[k], cost[k] = g, to, c
        net[k] = (1 + g) * (1 - c) - 1                # costs paid out of end-of-day wealth
        held[k] = w

    results = pd.DataFrame({"ret_gross": gross, "ret": net, "turnover": turn, "cost": cost},
                           index=dates[1:])
    results["value"] = (1 + results["ret"]).cumprod()
    results.attrs["start_date"] = dates[0]
    held = pd.DataFrame(held, index=dates[1:], columns=prices.columns)
    return results, held


def growth_of_1(results):
    """Value of 1 invested at the close of the start date: a series that starts at exactly 1."""
    start = pd.Series([1.0], index=[results.attrs["start_date"]])
    return pd.concat([start, results["value"]])


# =============================================================================
# 5. ONE-CALL WRAPPERS (used identically by the notebook and the app)
# =============================================================================

def run_strategy(prices, ratio, start_year, end_year, base_w, defensive_w,
                 tc_bps=10, use_signal=True, pub_lag_quarters=2, window_quarters=40):
    """Full strategy for a sample of calendar years. Returns (results, held, regime_table)."""
    p = prices.loc[str(start_year):str(end_year), list(base_w)]
    years = range(start_year, end_year + 1)
    if use_signal:
        table = annual_regimes(ratio, years, pub_lag_quarters, window_quarters)
        regime = table["regime"]
    else:
        table = None
        regime = pd.Series("base", index=list(years))
    w = target_weights(rebalance_dates(p.index), regime, base_w, defensive_w)
    results, held = run_backtest(p, w, tc_bps)
    return results, held, table


def run_fixed_mix(prices, mix, start_year, end_year, tc_bps=10):
    """Benchmark with constant target weights, rebalanced every January (same costs)."""
    p = prices.loc[str(start_year):str(end_year), list(mix)]
    regime = pd.Series("base", index=range(start_year, end_year + 1))
    w = target_weights(rebalance_dates(p.index), regime, mix, mix)
    results, _ = run_backtest(p, w, tc_bps)
    return results


# =============================================================================
# 6. PERFORMANCE MEASURES (formula-sheet notation)
# =============================================================================

def daily_rf(dtb3, index):
    """FRED DTB3 (3-month T-bill, annual %) -> daily decimal rate on the given trading days.

    Convention: DTB3/100/252. The rate earned over day t is the one known at the close of
    day t-1 (shift by one day); US bond-market holidays are forward-filled.
    """
    rf = dtb3.dropna() / 100 / TRADING_DAYS
    rf = rf.reindex(rf.index.union(index)).ffill().shift(1)
    return rf.reindex(index).rename("rf")


def ols_alpha_beta(y, x):
    """OLS of y on x with a constant: returns (alpha, beta, t-stat of alpha).

    beta = cov(y, x)/var(x)  and  alpha = mean(y) - beta*mean(x)  (Lecture 3 formulas);
    se(alpha) = sqrt( s^2 * (1/n + mean(x)^2 / sum((x - mean(x))^2) ) ), s^2 = SSR/(n-2).
    """
    y, x = y.align(x, join="inner")
    n = len(y)
    beta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    resid = y - alpha - beta * x
    s2 = (resid ** 2).sum() / (n - 2)
    se_alpha = np.sqrt(s2 * (1 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    t_alpha = alpha / se_alpha if se_alpha > 1e-15 else np.nan   # undefined vs itself
    return alpha, beta, t_alpha


def max_drawdown(value):
    """Largest peak-to-trough loss: max_t (HWM_t - P_t)/HWM_t with HWM_t = max_{s<=t} P_s."""
    hwm = value.cummax()
    return ((hwm - value) / hwm).max()


def drawdown_series(value):
    """DD_t = (HWM_t - P_t)/HWM_t for every day (positive numbers, as on the formula sheet)."""
    hwm = value.cummax()
    return (hwm - value) / hwm


def performance_table(results, rf, market_ret, bench_ret):
    """Every measure the brief asks for, for ONE portfolio.

    results    : output of run_backtest (uses net returns `ret`)
    rf         : daily risk-free rate on the same dates
    market_ret : daily return of the market proxy (100% SPY)       -> CAPM beta and alpha
    bench_ret  : daily return of the primary benchmark (70/30)     -> beta, alpha, IR
    """
    r = results["ret"]
    ex = r - rf
    a_m, b_m, t_m = ols_alpha_beta(ex, market_ret - rf)
    a_b, b_b, t_b = ols_alpha_beta(ex, bench_ret - rf)
    active = r - bench_ret
    te = active.std() * np.sqrt(TRADING_DAYS)
    value = growth_of_1(results)
    years = (value.index[-1] - value.index[0]).days / 365.25
    turnover = results["turnover"].iloc[1:]            # exclude the initial purchase

    return pd.Series({
        "Annualised average return": TRADING_DAYS * r.mean(),
        "Annualised volatility": np.sqrt(TRADING_DAYS) * r.std(),
        "Sharpe ratio": TRADING_DAYS * ex.mean() / (np.sqrt(TRADING_DAYS) * ex.std()),
        "Beta vs SPY (market)": b_m,
        "Alpha vs SPY (annualised)": TRADING_DAYS * a_m,
        "  t-stat of alpha vs SPY": t_m,
        "Beta vs 70/30 benchmark": b_b,
        "Alpha vs 70/30 (annualised)": TRADING_DAYS * a_b,
        "  t-stat of alpha vs 70/30": t_b,
        "Tracking error vs 70/30": te,
        "Information ratio vs 70/30": (TRADING_DAYS * active.mean() / te) if te > 1e-12 else np.nan,
        "Compound annual growth rate": value.iloc[-1] ** (1 / years) - 1,
        "Maximum drawdown": max_drawdown(value),
        "Average annual turnover": turnover.sum() / years,
        "Cost drag per year": results["cost"].sum() / years,
        "Final value of 1": value.iloc[-1],
    })


# S&P 500 peak-to-trough dates of the three big sell-offs in the sample
STRESS_EPISODES = {
    "Global financial crisis (9 Oct 2007 - 9 Mar 2009)": ("2007-10-09", "2009-03-09"),
    "COVID crash (19 Feb - 23 Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 rate shock (3 Jan - 12 Oct 2022)": ("2022-01-03", "2022-10-12"),
}


def period_return(value, start, end):
    """Return between two dates from a growth-of-1 series (last available value on each date)."""
    return value.asof(pd.Timestamp(end)) / value.asof(pd.Timestamp(start)) - 1


def stress_table(growth, episodes=STRESS_EPISODES):
    """Return of each portfolio (columns of `growth`) during each stress episode inside the sample."""
    first, last = growth.index[0], growth.index[-1]
    rows = {name: {p: period_return(growth[p], a, b) for p in growth}
            for name, (a, b) in episodes.items()
            if pd.Timestamp(a) >= first and pd.Timestamp(b) <= last}
    return pd.DataFrame(rows).T


def trailing_threshold(ratio, window_quarters=40):
    """The 'expensive' threshold through time: median of the last `window_quarters` values."""
    return ratio.rolling(window_quarters, min_periods=window_quarters).median().rename("threshold")


def calendar_year_returns(results):
    """Return in each calendar year, from the growth-of-1 series."""
    value = growth_of_1(results)
    year_end = value.groupby(value.index.year).last()
    prev = year_end.shift(1).fillna(1.0)               # first year starts from 1
    return year_end / prev - 1


PERCENT_ROWS = {"Annualised average return", "Annualised volatility",
                "Alpha vs SPY (annualised)", "Alpha vs 70/30 (annualised)",
                "Tracking error vs 70/30", "Compound annual growth rate",
                "Maximum drawdown", "Average annual turnover", "Cost drag per year"}


def format_table(table):
    """Display version of a performance table: percentages as %, ratios with 2 decimals."""
    out = table.astype(object).copy()
    for row in table.index:
        for col in table.columns:
            v = table.loc[row, col]
            if not pd.isna(v) and abs(v) < 5e-7:
                v = 0.0                                   # avoid printing "-0.00%"
            if pd.isna(v):
                out.loc[row, col] = "–"
            elif row == "Cost drag per year":
                out.loc[row, col] = f"{v:.3%}"
            elif row in PERCENT_ROWS:
                out.loc[row, col] = f"{v:.2%}"
            else:
                out.loc[row, col] = f"{v:.2f}"
    return out


def key_stats(results, rf, market_ret, bench_ret):
    """Short summary row for robustness tables."""
    t = performance_table(results, rf, market_ret, bench_ret)
    return t[["Annualised average return", "Annualised volatility", "Sharpe ratio",
              "Alpha vs 70/30 (annualised)", "  t-stat of alpha vs 70/30",
              "Information ratio vs 70/30", "Maximum drawdown"]]
