"""
app.py -- Streamlit user interface for the Group BV strategy (2270 Financial Modelling, Nova SBE)

Structure follows the Lecture 1 "Modelling overview" slide:
    variable assumptions (sidebar)  ->  engine (strategy.py)  ->  output (charts and tables)
This file contains NO financial calculations: everything is computed by strategy.py, the
same file the Colab notebook uses, so the app reproduces the notebook's numbers.

Run locally:  pip install -r requirements.txt  then  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import strategy as s

# -----------------------------------------------------------------------------
# FIXED ASSUMPTIONS (identical to Section 1 of the notebook)
# -----------------------------------------------------------------------------
BASE_W = {"VTI": .40, "IWF": .10, "IWD": .10, "EEM": .10, "AGG": .20, "GLD": .10}
DEFENSIVE_W = {"VTI": .35, "IWF": .05, "IWD": .15, "EEM": .10, "AGG": .25, "GLD": .10}
BENCH_W = {"SPY": .70, "AGG": .30}
START, END = "2005-01-03", "2026-01-01"           # yfinance end date is exclusive
FIRST_YEAR, LAST_YEAR = 2005, 2025
DEFAULTS = dict(tc_bps=10, use_signal=True, pub_lag=2, window_years=10)

st.set_page_config(page_title="Growth + Value with a valuation switch", layout="wide")

# one colour per portfolio / ETF, used in every chart (readable in light and dark mode)
PORT_NAMES = ["Strategy", "70/30 SPY/AGG", "100% SPY"]
PORT_COLORS = alt.Scale(domain=PORT_NAMES, range=["#4C9BE8", "#E07B39", "#A0A0A0"])
ETF_COLORS = alt.Scale(domain=list(BASE_W),
                       range=["#1F4E79", "#4C9BE8", "#9DC3E6", "#70AD47", "#E07B39", "#D4AF37"])


# -----------------------------------------------------------------------------
# DATA (downloaded once per day and cached; not re-downloaded when a slider moves)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices (Yahoo Finance) and FRED data ...")
def load_data():
    tickers = list(dict.fromkeys(list(BASE_W) + list(BENCH_W)))
    prices = s.download_prices(tickers, START, END)
    ratio = s.valuation_ratio(s.download_fred("NCBEILQ027S"), s.download_fred("GDP"))
    dtb3 = s.download_fred("DTB3")
    return prices, ratio, dtb3


@st.cache_data(show_spinner=False)
def compute(tc_bps, use_signal, pub_lag, window_years, first, last):
    prices, ratio, dtb3 = load_data()
    strat, held, regimes = s.run_strategy(prices, ratio, first, last, BASE_W, DEFENSIVE_W,
                                          tc_bps, use_signal, pub_lag, 4 * window_years)
    bench = s.run_fixed_mix(prices, BENCH_W, first, last, tc_bps)
    spy = s.run_fixed_mix(prices, {"SPY": 1.0}, first, last, tc_bps)
    rf = s.daily_rf(dtb3, strat.index)
    table = pd.DataFrame({
        "Strategy": s.performance_table(strat, rf, spy["ret"], bench["ret"]),
        "70/30 SPY/AGG": s.performance_table(bench, rf, spy["ret"], bench["ret"]),
        "100% SPY": s.performance_table(spy, rf, spy["ret"], bench["ret"]),
    })
    growth = pd.DataFrame({"Strategy": s.growth_of_1(strat),
                           "70/30 SPY/AGG": s.growth_of_1(bench),
                           "100% SPY": s.growth_of_1(spy)})
    years = pd.DataFrame({"Strategy": s.calendar_year_returns(strat),
                          "70/30 SPY/AGG": s.calendar_year_returns(bench),
                          "100% SPY": s.calendar_year_returns(spy)})
    return table, growth, years, regimes, held


# -----------------------------------------------------------------------------
# SIDEBAR: the assumptions a user can change
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Your assumptions")
    use_signal = st.toggle(
        "Use the valuation signal", value=DEFAULTS["use_signal"],
        help="Off = hold the base weights every year. Compare on/off to see what the signal adds.")
    tc_bps = st.slider("Transaction cost (basis points of traded value)", 0, 100,
                       DEFAULTS["tc_bps"], step=5,
                       help="Charged on every buy and sell, for the strategy AND the benchmarks.")
    pub_lag = st.radio(
        "Valuation data used in January", [2, 1], index=0, disabled=not use_signal,
        format_func=lambda q: {2: "Q2 of previous year (safely published)",
                               1: "Q3 of previous year (published ~mid-Dec, risky)"}[q])
    window_years = st.select_slider(
        "'Expensive' = above the median of the last ... years", [5, 10, 15],
        value=DEFAULTS["window_years"], disabled=not use_signal)
    first, last = st.slider("Sample period (calendar years)", FIRST_YEAR, LAST_YEAR,
                            (FIRST_YEAR, LAST_YEAR))
    if last - first < 2:
        st.error("Choose at least three calendar years.")
        st.stop()
    is_default = (use_signal, tc_bps, pub_lag, window_years, first, last) == (
        True, 10, 2, 10, FIRST_YEAR, LAST_YEAR)
    st.caption("Defaults = the prospectus base case." if is_default
               else "You changed an assumption: numbers differ from the prospectus base case.")

# -----------------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------------
st.title("Growth + Value with a valuation switch")
st.markdown(
    "A rules-based ETF portfolio for young, long-horizon US investors: **70% equities "
    "(US core, growth, value, emerging markets), 20% bonds, 10% gold**, rebalanced every "
    "January. When US equities look expensive versus the last decade (market value of "
    "corporate equity / GDP above its trailing median), the portfolio tilts from growth to "
    "value and moves 5 points from equities to bonds.")

try:
    table, growth, years, regimes, held = compute(tc_bps, use_signal, pub_lag, window_years,
                                                  first, last)
except Exception as err:                                  # data source temporarily down
    st.error(f"Could not load or compute the data ({err}). Please reload in a minute.")
    st.stop()

# -----------------------------------------------------------------------------
# KEY NUMBERS
# -----------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
t = table
c1.metric("Annualised return", f"{t.loc['Annualised average return', 'Strategy']:.1%}",
          f"{t.loc['Annualised average return', 'Strategy'] - t.loc['Annualised average return', '70/30 SPY/AGG']:+.1%} vs 70/30")
c2.metric("Volatility", f"{t.loc['Annualised volatility', 'Strategy']:.1%}",
          f"{t.loc['Annualised volatility', 'Strategy'] - t.loc['Annualised volatility', '70/30 SPY/AGG']:+.1%} vs 70/30",
          delta_color="inverse")
c3.metric("Sharpe ratio", f"{t.loc['Sharpe ratio', 'Strategy']:.2f}",
          f"{t.loc['Sharpe ratio', 'Strategy'] - t.loc['Sharpe ratio', '70/30 SPY/AGG']:+.2f} vs 70/30")
c4.metric("Maximum drawdown", f"{t.loc['Maximum drawdown', 'Strategy']:.1%}",
          f"{t.loc['Maximum drawdown', 'Strategy'] - t.loc['Maximum drawdown', '70/30 SPY/AGG']:+.1%} vs 70/30",
          delta_color="inverse")

# -----------------------------------------------------------------------------
# GROWTH OF 1 (log scale: equal % moves look equally large over 21 years)
# -----------------------------------------------------------------------------
st.subheader("Growth of $1 (log scale)")
g = growth.reset_index(names="Date").melt("Date", var_name="Portfolio", value_name="Value of $1")
lo, hi = growth.min().min(), growth.max().max()
chart = alt.Chart(g).mark_line(strokeWidth=1.6).encode(
    x=alt.X("Date:T", title=None),
    y=alt.Y("Value of $1:Q", scale=alt.Scale(type="log", domain=[lo * 0.95, hi * 1.05], nice=False)),
    color=alt.Color("Portfolio:N", scale=PORT_COLORS, legend=alt.Legend(orient="top-left", title=None)),
    tooltip=["Date:T", "Portfolio:N", alt.Tooltip("Value of $1:Q", format=".2f")],
).properties(height=380)
st.altair_chart(chart, width="stretch")

# -----------------------------------------------------------------------------
# PERFORMANCE TABLE
# -----------------------------------------------------------------------------
st.subheader("Performance measures")
shown = s.format_table(table)
shown.index = shown.index.str.strip()
st.dataframe(shown.rename_axis("Measure").reset_index(), hide_index=True, width="stretch", height=600,
             column_config={"Measure": st.column_config.TextColumn(width="large")})
st.caption(
    "Daily returns, net of transaction costs. Average return x252, volatility x√252; Sharpe "
    "ratio uses the 3-month T-bill (FRED DTB3). Beta is not annualised. Alphas from regressions "
    "of daily excess returns on SPY (market) and on the 70/30 benchmark; |t-stat| < 2 means "
    "the alpha cannot be distinguished from luck. Information ratio = annualised mean / "
    "volatility of the return difference to 70/30.")

st.subheader("Calendar-year returns")
y = years.reset_index(names="Year").melt("Year", var_name="Portfolio", value_name="Return")
bars = alt.Chart(y).mark_bar().encode(
    x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Portfolio:N", sort=PORT_NAMES),
    y=alt.Y("Return:Q", axis=alt.Axis(format="%")),
    color=alt.Color("Portfolio:N", scale=PORT_COLORS, legend=alt.Legend(orient="top-left", title=None)),
    tooltip=["Year:O", "Portfolio:N", alt.Tooltip("Return:Q", format=".1%")],
).properties(height=320)
st.altair_chart(bars, width="stretch")

st.subheader("Portfolio weights over time")
w = held.resample("ME").last().reset_index(names="Date").melt(
    "Date", var_name="ETF", value_name="Weight")
w["order"] = w["ETF"].map({e: i for i, e in enumerate(BASE_W)})      # stack in a fixed order
area = alt.Chart(w).mark_area().encode(
    x=alt.X("Date:T", title=None),
    y=alt.Y("Weight:Q", stack="normalize", axis=alt.Axis(format="%")),
    color=alt.Color("ETF:N", scale=ETF_COLORS, sort=list(BASE_W)),
    order=alt.Order("order:Q"),
    tooltip=["Date:T", "ETF:N", alt.Tooltip("Weight:Q", format=".1%")],
).properties(height=320)
st.altair_chart(area, width="stretch")
st.caption("Month-end weights. They drift with prices during the year and are reset every January.")

if use_signal:
    st.subheader("Valuation regime each year (no look-ahead)")
    reg = regimes.copy()
    reg["ratio"] = reg["ratio"].map("{:.2f}".format)
    reg["threshold"] = reg["threshold"].map("{:.2f}".format)
    reg.columns = ["Valuation data used", "Ratio", "Threshold (10-yr median)" if window_years == 10
                   else f"Threshold ({window_years}-yr median)", "Regime"]
    st.dataframe(reg, width="content", height=35 * len(reg) + 38)
    st.caption("Each January decision uses only valuation data published before that date.")

st.divider()
st.caption(
    "Data: Yahoo Finance via yfinance (daily adjusted close: total return incl. dividends), "
    "FRED (NCBEILQ027S, GDP, DTB3). Backtest from the close of the first trading day of the "
    "first year to 31 Dec of the last year. Past performance does not predict future results. "
    "Educational project for 2270 Financial Modelling, Nova SBE. Not investment advice.")
