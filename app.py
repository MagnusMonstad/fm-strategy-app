"""
app.py -- "Growth + Value Strategy Console": interactive dashboard for the Group BV strategy
2270 Financial Modelling, Nova SBE

Structure (Lecture 1, "Modelling overview": complex calculations, simple user interface):
    variable assumptions (sidebar)  ->  engine (strategy.py)  ->  output (dashboard pages)
Two views: SIMPLE (default) explains the strategy to young, new investors in plain language and
always shows the prospectus base case; ANALYST adds every metric, chart and assumption.
Every number is computed by strategy.py, the same file the Colab notebook runs, so the app
reproduces the notebook. This file only orchestrates engine calls, draws charts and explains.

Run locally:  pip install -r requirements.txt  then  streamlit run app.py
"""

import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import strategy as s

# =============================================================================
# FIXED ASSUMPTIONS (identical to Section 1 of the notebook)
# =============================================================================
BASE_W = {"VTI": .40, "IWF": .10, "IWD": .10, "EEM": .10, "AGG": .20, "GLD": .10}
DEFENSIVE_W = {"VTI": .35, "IWF": .05, "IWD": .15, "EEM": .10, "AGG": .25, "GLD": .10}
BENCH_W = {"SPY": .70, "AGG": .30}
START, END = "2005-01-03", "2026-01-01"           # yfinance end date is exclusive
FIRST_YEAR, LAST_YEAR = 2005, 2025
# prospectus base case: Q3 data of the previous year, defensive when the ratio is in the top quartile
# (above the 75th percentile) of its last 20 years, 10 bps costs, 2005-2025
DEFAULTS = {"sig": True, "tc": 10, "lag": 1, "pctl": 75, "win": 20, "period": (FIRST_YEAR, LAST_YEAR)}
GITHUB_URL = "https://github.com/MagnusMonstad/fm-strategy-app"

ETF_INFO = {  # ticker: (fund, role, expense ratio)
    "VTI": ("Vanguard Total Stock Market ETF", "US equity core", "0.03%"),
    "IWF": ("iShares Russell 1000 Growth ETF", "US large-cap growth", "0.18%"),
    "IWD": ("iShares Russell 1000 Value ETF", "US large-cap value", "0.18%"),
    "EEM": ("iShares MSCI Emerging Markets ETF", "Emerging-market equity", "0.70%"),
    "AGG": ("iShares Core US Aggregate Bond ETF", "US investment-grade bonds", "0.03%"),
    "GLD": ("SPDR Gold Shares", "Gold", "0.40%"),
    "SPY": ("SPDR S&P 500 ETF Trust", "Benchmark: US large caps", "0.09%"),
}

# Plain-language description for new investors: (what it is, why it is in the portfolio)
PLAIN = {
    "VTI": ("The whole US stock market", "The core: about 3,600 US companies in one fund, at a 0.03% fee."),
    "IWF": ("US growth companies", "Fast-growing, tech-heavy firms (e.g. Apple, Microsoft, Nvidia): the growth story."),
    "IWD": ("US value companies", "Cheaper, established firms (banks, health care, energy): protection against overpaying."),
    "EEM": ("Emerging markets", "Companies in China, India, Taiwan, Brazil and others: growth outside the US."),
    "AGG": ("US bonds", "Loans to the US government and solid companies: usually calm when stocks fall."),
    "GLD": ("Gold", "Physical gold: has often held up in crises and against inflation."),
}

# Colours: one per portfolio and per ETF, used consistently in every chart
P_STRAT, P_OFF, P_BENCH, P_SPY = "Strategy", "Signal off", "70/30 SPY/AGG", "100% SPY"
PORTS = [P_STRAT, P_OFF, P_BENCH, P_SPY]
PORT_COLOR = {P_STRAT: "#4F46E5", P_OFF: "#A5B4FC", P_BENCH: "#F59E0B", P_SPY: "#64748B"}
ETF_COLOR = {"VTI": "#1E3A8A", "IWF": "#6366F1", "IWD": "#A5B4FC", "EEM": "#0EA5A4",
             "AGG": "#F59E0B", "GLD": "#EAB308", "SPY": "#64748B"}
CLASS_COLOR = {"US equity": "#4F46E5", "Emerging-market equity": "#0EA5A4", "US bonds": "#F59E0B",
               "Gold": "#EAB308"}
GOOD, BAD, NEUTRAL = "#059669", "#DC2626", "#64748B"

st.set_page_config(page_title="Growth + Value · Strategy Console", page_icon=":material/monitoring:",
                   layout="wide")

# =============================================================================
# STYLE
# =============================================================================
st.markdown("""
<style>
.block-container {padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1440px;}
[class*="st-key-card"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px;
    padding: 1.15rem 1.3rem 1.2rem 1.3rem; box-shadow: 0 1px 3px rgba(15,23,42,.04);}
.card-title {font-size: 1.02rem; font-weight: 750; color: #0B1220; margin: 0 0 .12rem 0;}
.card-sub {font-size: .84rem; color: #64748B; margin: 0 0 .75rem 0; line-height: 1.45;}
.page-eyebrow {font-size: .72rem; font-weight: 800; letter-spacing: .12em; color: #4F46E5;}
.page-title {font-size: 1.9rem; font-weight: 800; color: #0B1220; margin: .1rem 0 0 0; line-height: 1.15;}
.page-sub {font-size: .92rem; color: #64748B; margin: .35rem 0 .55rem 0;}
.chips {display: flex; flex-wrap: wrap; gap: .35rem;}
.ctx {display: inline-flex; align-items: center; gap: .3rem; padding: .18rem .6rem; border-radius: 999px;
    font-size: .74rem; font-weight: 650; background: #EEF2FF; color: #3730A3; border: 1px solid #E0E7FF;}
.ctx.off {background: #F1F5F9; color: #475569; border-color: #E2E8F0;}
.status {display: inline-block; padding: .3rem .8rem; border-radius: 999px; font-size: .74rem; font-weight: 800;
    letter-spacing: .04em;}
.status.base {background: #DCFCE7; color: #166534;}
.status.custom {background: #FEF3C7; color: #92400E;}
.kpi {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: .95rem 1.05rem;
    box-shadow: 0 1px 3px rgba(15,23,42,.04); height: 100%;}
.kpi-label {font-size: .78rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: .05em;}
.kpi-value {font-size: 1.75rem; font-weight: 800; color: #0B1220; margin: .3rem 0 .35rem 0;
    font-variant-numeric: tabular-nums;}
.kpi-foot {display: flex; align-items: center; gap: .4rem; flex-wrap: wrap;}
.kpi-note {font-size: .74rem; color: #94A3B8;}
.chip {display: inline-block; padding: .1rem .45rem; border-radius: 6px; font-size: .74rem; font-weight: 750;
    font-variant-numeric: tabular-nums;}
.chip.good {background: #D1FAE5; color: #065F46;}
.chip.bad {background: #FEE2E2; color: #991B1B;}
.chip.neutral {background: #F1F5F9; color: #475569;}
.ptable {width: 100%; border-collapse: collapse; font-size: .85rem;}
.ptable th {text-align: left; color: #64748B; font-weight: 650; font-size: .76rem; padding: .55rem .6rem;
    border-bottom: 1px solid #E2E8F0; background: #F8FAFC;}
.ptable td {padding: .48rem .6rem; border-bottom: 1px solid #F1F5F9; color: #0B1220; vertical-align: top;}
.ptable td.num, .ptable th.num {text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums;}
.ptable td.strat {font-weight: 750; background: #EEF2FF;}
.ptable td.mean {color: #64748B; font-size: .79rem; min-width: 240px;}
.ptable tr.grp td {color: #4F46E5; font-weight: 800; font-size: .7rem; letter-spacing: .08em;
    padding-top: .95rem; border-bottom: 1px solid #E2E8F0; background: #FFFFFF;}
.take {font-size: .9rem; color: #334155; margin: .45rem 0; line-height: 1.5; padding-left: .8rem;
    border-left: 3px solid #E0E7FF;}
.step {display: flex; gap: .7rem; margin: .5rem 0; font-size: .87rem; color: #334155; line-height: 1.45;}
.step-num {flex: 0 0 24px; height: 24px; border-radius: 99px; background: #4F46E5; color: #FFF;
    font-weight: 800; font-size: .76rem; display: flex; align-items: center; justify-content: center;}
.row {display: flex; justify-content: space-between; align-items: center; padding: .42rem 0;
    border-bottom: 1px solid #F1F5F9; font-size: .87rem; color: #334155;}
.row:last-child {border-bottom: none;}
.row b {color: #0B1220; font-variant-numeric: tabular-nums;}
.check {display: flex; gap: .6rem; align-items: flex-start; padding: .45rem 0; font-size: .88rem;
    border-bottom: 1px solid #F1F5F9;}
.check .ok {color: #059669; font-weight: 900;} .check .no {color: #DC2626; font-weight: 900;}
.big-money {font-size: 1.6rem; font-weight: 800; color: #0B1220;}
.hint {font-size: .76rem; color: #94A3B8; margin-top: .3rem;}
/* ---------- simple (beginner) view ---------- */
.hero {background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 55%, #ECFEFF 100%); border: 1px solid #E0E7FF;
    border-radius: 20px; padding: 1.5rem 1.7rem 1.35rem 1.7rem; margin-bottom: .2rem;}
.hero-eyebrow {font-size: .72rem; font-weight: 800; letter-spacing: .12em; color: #4F46E5;}
.hero-title {font-size: 2.05rem; font-weight: 850; color: #0B1220; line-height: 1.15; margin: .25rem 0 .5rem 0;}
.hero-sub {font-size: 1rem; color: #334155; line-height: 1.55; max-width: 980px;}
.hero-sub b {color: #0B1220;}
.big {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 1rem 1.15rem; height: 100%;
    box-shadow: 0 1px 3px rgba(15,23,42,.04);}
.big-label {font-size: .86rem; font-weight: 650; color: #475569;}
.big-value {font-size: 2.05rem; font-weight: 850; color: #0B1220; margin: .2rem 0 .25rem 0;
    font-variant-numeric: tabular-nums; line-height: 1.1;}
.big-foot {font-size: .8rem; color: #64748B; line-height: 1.45;}
.big-foot b {color: #334155;}
.verdict {display: flex; gap: .65rem; align-items: flex-start; margin: .55rem 0; font-size: .92rem; color: #334155;
    line-height: 1.5;}
.verdict .ic {flex: 0 0 26px; height: 26px; border-radius: 99px; display: flex; align-items: center;
    justify-content: center; font-weight: 900; font-size: .85rem;}
.verdict .ic.good {background: #D1FAE5; color: #065F46;} .verdict .ic.warn {background: #FEF3C7; color: #92400E;}
.verdict .ic.info {background: #E0E7FF; color: #3730A3;}
.etf {display: flex; gap: .75rem; align-items: flex-start; padding: .6rem 0; border-bottom: 1px solid #F1F5F9;}
.etf:last-child {border-bottom: none;}
.etf .sw {flex: 0 0 12px; height: 12px; border-radius: 4px; margin-top: .3rem;}
.etf .nm {font-weight: 750; color: #0B1220; font-size: .92rem;}
.etf .tk {font-size: .72rem; color: #64748B; font-weight: 700; margin-left: .3rem;}
.etf .ds {font-size: .82rem; color: #64748B; line-height: 1.4;}
.etf .wt {margin-left: auto; text-align: right; font-weight: 800; color: #0B1220; white-space: nowrap;
    font-variant-numeric: tabular-nums;}
.etf .wt span {display: block; font-size: .7rem; color: #94A3B8; font-weight: 650;}
.gloss {padding: .55rem 0; border-bottom: 1px solid #F1F5F9; font-size: .87rem; color: #334155; line-height: 1.45;}
.gloss:last-child {border-bottom: none;}
.gloss b {color: #0B1220;}
.callout {background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 12px; padding: .75rem .9rem;
    font-size: .86rem; color: #334155; line-height: 1.5;}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SMALL UI HELPERS
# =============================================================================
def card(key):
    return st.container(key=f"card_{key}")


def head(title, sub=""):
    st.markdown(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def html(x):
    st.markdown(x, unsafe_allow_html=True)


def pct(x, d=1):
    if pd.isna(x):
        return "–"
    return f"{0.0 if abs(x) < 5e-7 else x:.{d}%}"


def pp(x, d=1):
    return f"{x * 100:+.{d}f} pp"


def money(x):
    return f"${x:,.0f}"


def chip(diff, fmt, higher_is_better=True, suffix=""):
    shown = fmt(diff) if not pd.isna(diff) else "0"
    if pd.isna(diff) or float(re.sub(r"[^0-9.]", "", shown) or 0) == 0:   # rounds to zero -> neutral
        kind = "neutral"
    else:
        kind = "good" if (diff > 0) == higher_is_better else "bad"
    return f'<span class="chip {kind}">{fmt(diff)}{suffix}</span>'


def kpi(label, value, foot="", note="", tip=""):
    html(f'<div class="kpi" title="{tip}"><div class="kpi-label">{label}</div>'
         f'<div class="kpi-value">{value}</div><div class="kpi-foot">{foot}'
         f'<span class="kpi-note">{note}</span></div></div>')


def white(chart):
    """Charts sit in white cards: white background, no outer frame, consistent fonts."""
    return (chart.configure(background="#FFFFFF")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#64748B", titleColor="#64748B", gridColor="#EEF2F7",
                            domainColor="#CBD5E1", labelFontSize=11, titleFontSize=11)
            .configure_legend(labelColor="#334155", labelFontSize=12, symbolStrokeWidth=3))


def thin(df, max_points=1100):
    """Keep charts fast: show at most ~1,100 points per series (first and last always kept)."""
    step = max(1, len(df) // max_points)
    keep = df.iloc[::step]
    return pd.concat([keep, df.iloc[[-1]]]) if keep.index[-1] != df.index[-1] else keep


def regime_shading(regimes, y_field=None):
    """Light amber rectangles behind a time chart for every defensive year."""
    if regimes is None:
        return None
    r = regimes.reset_index()
    r = r[r["regime"] == "defensive"]
    if r.empty:
        return None
    r = r.assign(start=pd.to_datetime(r["year"].astype(str) + "-01-01"),
                 end=pd.to_datetime((r["year"] + 1).astype(str) + "-01-01"))
    return alt.Chart(r).mark_rect(color="#F59E0B", opacity=.09).encode(
        x="start:T", x2="end:T", tooltip=[alt.Tooltip("year:O", title="Defensive year")])


def time_chart(df, y_title, fmt=".2f", log=False, height=360, colors=None, dashed=(), shade=None,
               zero_line=False, brush=False, area=False):
    """Interactive multi-series time chart.

    - click a legend entry to highlight that series (shift-click for several)
    - hover anywhere: a vertical rule shows every series' value on that date
    - optional zoom (brush=True): scroll to zoom the time axis, drag to pan, double-click to reset
    """
    colors = colors or PORT_COLOR
    data = thin(df).reset_index(names="Date").melt("Date", var_name="Series", value_name="v").dropna()
    data.attrs = {}
    names = list(df.columns)
    color = alt.Color("Series:N", scale=alt.Scale(domain=names, range=[colors[n] for n in names]),
                      legend=alt.Legend(orient="top", title=None, values=names))
    pick = alt.selection_point(fields=["Series"], bind="legend")
    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    zoom = alt.selection_interval(encodings=["x"], bind="scales")
    y_scale = (alt.Scale(type="log", domain=[df.min().min() * .96, df.max().max() * 1.04], nice=False)
               if log else alt.Scale(zero=False))
    x = alt.X("Date:T", title=None)
    base = alt.Chart(data).encode(x=x)
    mark = (base.mark_area(opacity=.35, line=True) if area else base.mark_line(strokeWidth=1.9, interpolate="monotone"))
    y_enc = alt.Y("v:Q", title=y_title, scale=y_scale, axis=alt.Axis(format=fmt), stack=None)
    lines = mark.encode(
        y=y_enc,
        color=color,
        strokeDash=alt.condition(alt.FieldOneOfPredicate("Series", list(dashed)), alt.value([5, 4]), alt.value([1, 0])),
        opacity=alt.condition(pick, alt.value(1), alt.value(.12)),
    ).add_params(*([pick, zoom] if brush else [pick]))
    tooltip = [alt.Tooltip("Date:T", format="%d %b %Y")] + [alt.Tooltip(f"{n}:Q", format=fmt) for n in names]
    rule = base.transform_pivot("Series", value="v", groupby=["Date"]).mark_rule(color="#94A3B8").encode(
        opacity=alt.condition(hover, alt.value(.8), alt.value(0)), tooltip=tooltip).add_params(hover)
    # separate layer (not derived from `lines`) so the legend selection is registered only once
    dots = base.mark_point(filled=True, size=45).encode(
        y=y_enc, color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[colors[n] for n in names]), legend=None),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    layers = [lines, dots, rule]
    if zero_line:
        layers.insert(0, alt.Chart(pd.DataFrame({"y": [1.0 if log else 0.0]})).mark_rule(
            color="#CBD5E1", strokeDash=[3, 3]).encode(y="y:Q"))
    if shade is not None:
        layers.insert(0, shade)
    return white(alt.layer(*layers).properties(height=height))


def bar_years(df, colors, height=320, fmt=".0%", title="Return"):
    data = df.reset_index(names="Year").melt("Year", var_name="Series", value_name="v")
    data.attrs = {}
    names = list(df.columns)
    pick = alt.selection_point(fields=["Series"], bind="legend")
    return white(alt.Chart(data).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0), sort=list(df.index)),
        xOffset=alt.XOffset("Series:N", sort=names),
        y=alt.Y("v:Q", title=title, axis=alt.Axis(format=fmt)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[colors[n] for n in names]),
                        legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition(pick, alt.value(1), alt.value(.15)),
        tooltip=["Year:O", "Series:N", alt.Tooltip("v:Q", title=title, format=".2%")],
    ).add_params(pick).properties(height=height))


def heatmap(df, fmt=".1%", scheme="redyellowgreen", domain_mid=0.0, height=None, x_title=None, y_title=None,
            sort_y=None, reverse=False):
    data = df.reset_index(names="row").melt("row", var_name="col", value_name="v").dropna()
    dev = np.abs(df.values.astype(float) - domain_mid)
    lim = float(np.nanpercentile(dev, 95)) or float(np.nanmax(dev)) or 1.0   # robust colour range
    color = alt.Color("v:Q", legend=None, scale=alt.Scale(scheme=scheme, domainMid=domain_mid, reverse=reverse,
                                                          domain=[domain_mid - lim, domain_mid + lim], clamp=True))
    base = alt.Chart(data).encode(
        x=alt.X("col:O", title=x_title, sort=list(df.columns), axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("row:O", title=y_title, sort=sort_y or list(df.index)))
    rect = base.mark_rect(cornerRadius=3).encode(color=color, tooltip=[
        alt.Tooltip("row:O", title=y_title or ""), alt.Tooltip("col:O", title=x_title or ""),
        alt.Tooltip("v:Q", format=fmt)])
    text = base.mark_text(fontSize=10.5).encode(
        text=alt.Text("v:Q", format=fmt),
        color=alt.condition(f"abs(datum.v - {domain_mid}) > {0.62 * lim}", alt.value("#FFFFFF"), alt.value("#0B1220")))
    return white((rect + text).properties(height=height or 24 * len(df) + 30))


# =============================================================================
# DATA AND ENGINE (cached: data downloaded once a day, results recomputed only when inputs change)
# =============================================================================
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices (Yahoo Finance) and FRED data ...")
def load_data():
    tickers = list(dict.fromkeys(list(BASE_W) + list(BENCH_W)))
    prices = s.download_prices(tickers, START, END)
    ratio = s.valuation_ratio(s.download_fred("NCBEILQ027S"), s.download_fred("GDP"))
    dtb3 = s.download_fred("DTB3")
    return prices, ratio, dtb3


@st.cache_data(show_spinner="Running the backtest ...")
def compute(tc_bps, use_signal, pub_lag, pctl, window_years, first, last):
    prices, ratio, dtb3 = load_data()
    strat, held, regimes = s.run_strategy(prices, ratio, first, last, BASE_W, DEFENSIVE_W,
                                          tc_bps, use_signal, pub_lag, 4 * window_years, pctl / 100)
    static, _, _ = s.run_strategy(prices, ratio, first, last, BASE_W, DEFENSIVE_W, tc_bps, False)
    bench = s.run_fixed_mix(prices, BENCH_W, first, last, tc_bps)
    spy = s.run_fixed_mix(prices, {"SPY": 1.0}, first, last, tc_bps)
    rf = s.daily_rf(dtb3, strat.index)
    res = {P_STRAT: strat, P_OFF: static, P_BENCH: bench, P_SPY: spy}
    growth = pd.DataFrame({n: s.growth_of_1(r) for n, r in res.items()})
    window_prices = prices.loc[str(first):str(last)]
    rolling = {w: {n: s.rolling_metrics(res[n]["ret"], rf, spy["ret"], bench["ret"], window=252 * w)
                   for n in [P_STRAT, P_BENCH, P_SPY]} for w in (1, 3, 5)}
    return dict(
        table=pd.DataFrame({n: s.performance_table(r, rf, spy["ret"], bench["ret"]) for n, r in res.items()}),
        growth=growth,
        years=pd.DataFrame({n: s.calendar_year_returns(r) for n, r in res.items()}),
        months={n: s.monthly_table(r) for n, r in res.items()},
        monthly={n: s.monthly_returns(r) for n, r in res.items()},
        dist=pd.DataFrame({n: s.distribution_stats(r) for n, r in res.items()}),
        dd=pd.DataFrame({n: s.drawdown_series(growth[n]) for n in PORTS}),
        episodes=s.drawdown_episodes(growth[P_STRAT]),
        stress=s.stress_table(growth[[P_STRAT, P_OFF, P_BENCH, P_SPY]]),
        rolling=rolling,
        held=held, regimes=regimes,
        trades=strat.loc[strat["turnover"] > 0, ["turnover", "cost"]],
        initial=(strat.attrs["initial_turnover"], strat.attrs["initial_cost"]),
        contrib=s.yearly_contributions(strat),
        classes=s.class_weights(held),
        assets=s.asset_stats(window_prices, rf, spy["ret"]),
        corr=s.correlation_matrix(window_prices),
        daily={n: r["ret"] for n, r in res.items()},
        ratio=ratio, threshold=s.trailing_threshold(ratio, 4 * window_years, pctl / 100),
        results=res,
        holding={n: s.holding_periods(growth[n]) for n in [P_STRAT, P_BENCH, P_SPY]},
        recovery={n: s.recovery_time(growth[n]) for n in [P_STRAT, P_BENCH, P_SPY]},
        checks=s.integrity_checks(strat, held, bench, rf, regimes, tc_bps, pub_lag),
        start=growth.index[0], end=growth.index[-1],
    )


@st.cache_data(show_spinner="Running the scenario grid ...")
def scenario_lab(tc_bps, use_signal, pub_lag, pctl, window_years, first, last):
    """Re-runs the engine across many assumptions (only computed when this page is opened)."""
    prices, ratio, dtb3 = load_data()

    def stats(r, b, m):
        return s.key_stats(r, s.daily_rf(dtb3, r.index), m["ret"], b["ret"])

    def run(bps=tc_bps, sig=use_signal, lag=pub_lag, pc=pctl, win=window_years, a=first, b_=last):
        return s.run_strategy(prices, ratio, a, b_, BASE_W, DEFENSIVE_W, bps, sig, lag, 4 * win, pc / 100)

    cost_rows = []
    for bps in range(0, 101, 10):
        r, _, _ = run(bps=bps)
        b = s.run_fixed_mix(prices, BENCH_W, first, last, bps)
        cost_rows.append({"bps": bps, P_STRAT: s.growth_of_1(r).iloc[-1], P_BENCH: s.growth_of_1(b).iloc[-1]})
    bench = s.run_fixed_mix(prices, BENCH_W, first, last, tc_bps)
    spy = s.run_fixed_mix(prices, {"SPY": 1.0}, first, last, tc_bps)
    off, _, _ = run(sig=False)
    off_stats = stats(off, bench, spy)
    grid = []
    for lag in (1, 2):
        for pc in (50, 75, 90):
            for win in (10, 20, 30):
                r, _, tab = run(sig=True, lag=lag, pc=pc, win=win)
                st_ = stats(r, bench, spy)
                grid.append({"Data used": LAG_NAME[lag], "Threshold": f"{pc}th percentile",
                             "Window": f"{win} years",
                             "Sharpe ratio": st_["Sharpe ratio"],
                             "Return vs signal off": st_["Annualised average return"] - off_stats["Annualised average return"],
                             "Volatility vs signal off": st_["Annualised volatility"] - off_stats["Annualised volatility"],
                             "Max drawdown vs signal off": st_["Maximum drawdown"] - off_stats["Maximum drawdown"],
                             "Defensive years": int((tab["regime"] == "defensive").sum())})
    periods = {}
    mid = first + (last - first + 1) // 2 - 1          # 2005-2025 -> 2005-2014 and 2015-2025, as in the notebook
    for a, b_ in [(first, mid), (mid + 1, last)]:
        if b_ - a < 1:
            continue
        r, _, _ = run(a=a, b_=b_)
        bb = s.run_fixed_mix(prices, BENCH_W, a, b_, tc_bps)
        mm = s.run_fixed_mix(prices, {"SPY": 1.0}, a, b_, tc_bps)
        periods[f"{a}-{b_}"] = {"Strategy": stats(r, bb, mm), "70/30": stats(bb, bb, mm)}
    return pd.DataFrame(cost_rows).set_index("bps"), pd.DataFrame(grid), periods


@st.cache_data(show_spinner=False)
def money_paths(initial, monthly, tc_bps, use_signal, pub_lag, pctl, window_years, first, last):
    """Savings-plan balances (initial + monthly) for the strategy and the two benchmarks."""
    res = compute(tc_bps, use_signal, pub_lag, pctl, window_years, first, last)["results"]
    out = {n: s.savings_plan(res[n], initial, monthly, tc_bps) for n in [P_STRAT, P_BENCH, P_SPY]}
    paid = out[P_STRAT]["paid_in"].rename("Money paid in")
    return pd.DataFrame({n: v["balance"] for n, v in out.items()}).join(paid)


# =============================================================================
# SIDEBAR: view switch + scenario controls (analyst view only)
# =============================================================================
LAG_NAME = {1: "Q3 of previous year", 2: "Q2 of previous year"}
st.session_state.setdefault("pro", False)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_assumptions():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def open_analyst():
    st.session_state["pro"] = True


try:
    st.logo("assets/logo.svg", size="large")
except Exception:                                         # the logo is decoration only
    pass

with st.sidebar:
    pro = st.toggle("Analyst view", key="pro",
                    help="Off: plain-language pages for new investors, always the prospectus base case. "
                         "On: every metric, chart and assumption, and you can change the assumptions.")
    if not pro:
        st.caption("You are in the **simple view**: the strategy explained in plain words, with the settings "
                   "used in our prospectus. Switch on **Analyst view** to see every number and to test other "
                   "assumptions.")
        use_signal, tc_bps, pub_lag = DEFAULTS["sig"], DEFAULTS["tc"], DEFAULTS["lag"]
        pctl, window_years, (first, last) = DEFAULTS["pctl"], DEFAULTS["win"], DEFAULTS["period"]
        is_default = True
    else:
        st.markdown("**SCENARIO**")
        use_signal = st.toggle("Valuation signal", key="sig",
                               help="On: defensive weights when US equities look expensive. Off: base weights "
                                    "every year.")
        tc_bps = st.slider("Transaction cost (bps)", 0, 100, step=5, key="tc",
                           help="Basis points of traded value, charged on every buy and sell, for the strategy AND "
                                "the benchmarks. 10 bps = 0.10%.")
        pub_lag = st.radio("Valuation data used in January", [1, 2], key="lag", disabled=not use_signal,
                           format_func=lambda q: {1: "Q3 of previous year · base case",
                                                  2: "Q2 of previous year · extra-safe"}[q],
                           help="The Fed publishes Q3 data in the second week of December, so Q3 was available "
                                "before every January decision in 2005-2025 (base case). Q2 (published in "
                                "September) is an extra-safe variant that would also survive a late release.")
        pctl = st.select_slider("'Expensive' when above this percentile", [50, 75, 90], key="pctl",
                                disabled=not use_signal,
                                format_func=lambda q: {50: "50th (median)", 75: "75th (top quartile)",
                                                       90: "90th (top decile)"}[q],
                                help="Percentile of the ratio's own recent history. 75th = the market is in the "
                                     "most expensive quarter of its recent range.")
        window_years = st.select_slider("Recent history used for the threshold", [10, 20, 30], key="win",
                                        disabled=not use_signal, format_func=lambda w: f"{w} years")
        first, last = st.slider("Backtest period", FIRST_YEAR, LAST_YEAR, key="period")
        is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())
        st.button("Reset to prospectus base case", on_click=reset_assumptions, disabled=is_default,
                  width="stretch", icon=":material/restart_alt:")
    st.caption("Data: Yahoo Finance & FRED, downloaded live, refreshed daily. Educational project, not "
               "investment advice.")

if last - first < 2:
    st.error("Please choose a backtest period of at least three calendar years.")
    st.stop()

try:
    R = compute(tc_bps, use_signal, pub_lag, pctl, window_years, first, last)
except Exception as err:                                  # data source temporarily down
    st.error(f"Could not load or compute the data ({err}). Please reload in a minute.")
    st.stop()

T = R["table"]
SHOWN = [P_STRAT, P_OFF, P_BENCH, P_SPY] if use_signal else [P_STRAT, P_BENCH, P_SPY]
SAMPLE = f"{R['start']:%-d %b %Y} – {R['end']:%-d %b %Y}"
REG = R["regimes"]
RULE = f"{'Q3' if pub_lag == 1 else 'Q2'} data · {pctl}th pct of {window_years} yrs"


def page_header(eyebrow, title, subtitle):
    chips = [("Signal " + ("on" if use_signal else "off"), use_signal), (f"{tc_bps} bps costs", True),
             (RULE, use_signal), (f"{first}–{last}", True)]
    chip_html = "".join(f'<span class="ctx{"" if on else " off"}">{t}</span>' for t, on in chips)
    status = ('<span class="status base">PROSPECTUS BASE CASE</span>' if is_default
              else '<span class="status custom">CUSTOM SCENARIO</span>')
    left, right = st.columns([3, 1.2], vertical_alignment="bottom")
    left.markdown(f'<div class="page-eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
                  f'<div class="page-sub">{subtitle}</div><div class="chips">{chip_html}</div>',
                  unsafe_allow_html=True)
    right.markdown(f'<div style="text-align:right">{status}</div>', unsafe_allow_html=True)
    st.write("")


def diff(m, a=P_STRAT, b=P_BENCH):
    return T.loc[m, a] - T.loc[m, b]


# =============================================================================
# SIMPLE VIEW (for young, new investors): plain language, base case, three pages
# =============================================================================
def simple_header(eyebrow, title, subtitle):
    html(f'<div class="page-eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
         f'<div class="page-sub">{subtitle}</div>')
    if not is_default:
        html('<span class="status custom">CUSTOM SCENARIO FROM THE ANALYST VIEW</span>')
    st.write("")


def big(label, value, foot):
    html(f'<div class="big"><div class="big-label">{label}</div><div class="big-value">{value}</div>'
         f'<div class="big-foot">{foot}</div></div>')


def verdict(kind, text):
    icon = {"good": "✓", "warn": "!", "info": "i"}[kind]
    return f'<div class="verdict"><span class="ic {kind}">{icon}</span><span>{text}</span></div>'


def signed(x, d=0):
    """+12% / −23% with a real minus sign."""
    return f"{x:+.{d}%}".replace("-", "−")


def money_short(x):
    return f"${x / 1e6:,.2f}m" if abs(x) >= 1e6 else money(x)


def page_start():
    yrs = R["years"][P_STRAT]
    rec = R["recovery"][P_STRAT]
    hp = R["holding"][P_STRAT]
    cagr = {n: T.loc["Compound annual growth rate", n] for n in PORTS}
    mdd = {n: T.loc["Maximum drawdown", n] for n in PORTS}
    vol = {n: T.loc["Annualised volatility", n] for n in PORTS}
    end_val = {n: 10_000 * T.loc["Final value of 1", n] for n in PORTS}
    html(f"""<div class="hero"><div class="hero-eyebrow">START HERE · FOR NEW INVESTORS</div>
        <div class="hero-title">A simple ETF portfolio for young people who want to grow their money over 15+ years</div>
        <div class="hero-sub">Six low-cost funds, one check-up a year. Below is what it would have done with
        <b>real market data from {R['start']:%B %Y} to {R['end']:%B %Y}</b>, after all trading costs. It is a
        test on the past, not a promise about the future.</div></div>""")
    st.write("")
    c = st.columns(4, gap="small")
    with c[0]:
        big(f"$10,000 invested in {R['start']:%Y} became", money(end_val[P_STRAT]),
            f"<b>{money(end_val[P_BENCH])}</b> in a simple 70% stocks / 30% bonds mix · "
            f"<b>{money(end_val[P_SPY])}</b> in US stocks only")
    with c[1]:
        big("Average growth per year", pct(cagr[P_STRAT]),
            f"After costs, with interest on interest. US stocks only: <b>{pct(cagr[P_SPY])}</b> · 70/30 mix: "
            f"<b>{pct(cagr[P_BENCH])}</b>")
    with c[2]:
        back = ("" if rec is None or pd.isna(rec["months_peak_to_recovery"]) else
                f" Back above the old high after <b>{rec['months_peak_to_recovery']:.0f} months</b>.")
        big("Worst fall along the way", f"−{pct(mdd[P_STRAT], 0)}",
            f"From {rec['peak']:%b %Y} to {rec['trough']:%b %Y}.{back} US stocks only fell "
            f"<b>{pct(mdd[P_SPY], 0)}</b>." if rec else "")
    with c[3]:
        big("Calendar years with a gain", f"{int((yrs > 0).sum())} of {len(yrs)}",
            f"Worst year <b>{signed(yrs.min())}</b> ({yrs.idxmin()}) · best year <b>{signed(yrs.max())}</b> "
            f"({yrs.idxmax()})")
    st.write("")

    left, right = st.columns([2.15, 1], gap="medium")
    with left, card("s_growth"):
        a, b, cc = st.columns([2.3, 1, .8], vertical_alignment="bottom")
        with a:
            head("What your money would have done", "Hover the chart to see the value on any day. Scroll to zoom, "
                 "double-click to reset. Shaded years = the more careful mix.")
        amount = b.number_input("Amount invested ($)", 1_000, 10_000_000, 10_000, step=1_000, key="s_amount")
        log = cc.toggle("Log scale", value=False, key="s_log",
                        help="On a log scale, a 10% move looks equally big in 2005 and in 2025.")
        names = [P_STRAT, P_BENCH, P_SPY]
        g = R["growth"][names] * amount
        st.altair_chart(time_chart(g, "Value ($)", fmt="$,.0f", log=log, shade=regime_shading(REG), brush=True),
                        width="stretch")
        html('<div class="hint"><b>Strategy</b> = our portfolio · <b>70/30 SPY/AGG</b> = 70% in the 500 largest '
             'US companies and 30% in US bonds, a common simple choice · <b>100% SPY</b> = only US stocks.</div>')
    with right, card("s_how"):
        head("How it works, in 3 steps")
        steps = ["<b>Buy six low-cost funds (ETFs)</b>: about 70% stocks, 20% bonds and 10% gold.",
                 "<b>Once a year, in January, check one number</b>: is the US stock market unusually expensive "
                 "compared with the size of the economy?",
                 "<b>Rebalance and relax</b>: if it is expensive, switch to a slightly more careful mix (a bit more "
                 "bonds and cheaper 'value' companies); if not, use the normal mix. Then leave it alone for a year."]
        html("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                     for i, x in enumerate(steps, 1)))
        html(f'<div class="callout" style="margin-top:.7rem">⏱ About <b>10 minutes a year</b>. Trading costs '
             f'about <b>{pct(T.loc["Cost drag per year", P_STRAT], 2)}</b> a year, plus the funds\' own fees '
             f'(already included in the results).</div>')
    st.write("")

    left, right = st.columns([1, 1.15], gap="medium")
    with left, card("s_own"):
        regime = REG.loc[last, "regime"] if use_signal else "base"
        head("What you own", f"Normal mix and careful mix. In {last} the portfolio held the "
             f"<b>{'careful' if regime == 'defensive' else 'normal'}</b> mix.")
        rows = ""
        for tk in BASE_W:
            name, why = PLAIN[tk]
            rows += (f'<div class="etf"><span class="sw" style="background:{ETF_COLOR[tk]}"></span><div>'
                     f'<span class="nm">{name}</span><span class="tk">{tk}</span><div class="ds">{why}</div></div>'
                     f'<div class="wt">{BASE_W[tk]:.0%} · {DEFENSIVE_W[tk]:.0%}<span>normal · careful</span></div></div>')
        html(rows)
    with right, card("s_verdict"):
        head("The honest verdict", "What the test on 2005–2025 does and does not show.")
        share1 = hp.loc["1 year", "Share of periods with a gain"] if "1 year" in hp.index else np.nan
        share5 = hp.loc["5 years", "Share of periods with a gain"] if "5 years" in hp.index else np.nan
        sig_d = diff("Annualised average return", P_STRAT, P_OFF)
        items = [
            verdict("good", f"<b>A smoother ride than owning only stocks.</b> Worst fall {pct(mdd[P_STRAT], 0)} versus "
                            f"{pct(mdd[P_SPY], 0)} for US stocks only, and smaller yearly swings "
                            f"({pct(vol[P_STRAT], 0)} versus {pct(vol[P_SPY], 0)})."),
            verdict("info", f"<b>About as good as a simple 70/30 mix.</b> {pct(cagr[P_STRAT])} versus "
                            f"{pct(cagr[P_BENCH])} a year. The gap is too small to call it better: it could be luck."),
            verdict("warn", f"<b>Slower than owning only US stocks</b> ({pct(cagr[P_STRAT])} versus {pct(cagr[P_SPY])} a "
                            "year) in a period when US stocks did exceptionally well. That is the price of the "
                            "bonds and gold that soften the falls."),
        ]
        if not pd.isna(share1):
            five = ("" if pd.isna(share5) else
                    (" Held for any 5 years, it <b>never</b> ended with a loss." if share5 >= 1 else
                     f" Held for 5 years, it ended with a loss {1 - share5:.0%} of the time."))
            items.append(verdict("warn", f"<b>It needs patience.</b> Over any single year it lost money "
                                         f"{1 - share1:.0%} of the time.{five} Money you need within a few "
                                         "years does not belong here."))
        if use_signal:
            effect = (f"but cost about {abs(sig_d) * 100:.1f} percentage points of growth a year, because expensive "
                      "US stocks kept rising after 2014" if sig_d < 0 else
                      f"and added about {sig_d * 100:.1f} percentage points of growth a year")
            items.append(verdict("info", "<b>The yearly check is a seatbelt, not a turbo.</b> It made the ride a "
                                         f"little calmer {effect}."))
        html("".join(items))
    st.write("")
    with card("s_more"):
        head("Want to go deeper?", "Everything here comes from the same engine and data as our Colab notebook.")
        c1, c2, c3 = st.columns(3, gap="small")
        c1.page_link(PG_MONEY, label="Your money: try your own monthly savings", icon=":material/savings:")
        c2.page_link(PG_HOW, label="How it works: the funds, the yearly check, the risks", icon=":material/lightbulb:")
        if pro:
            c3.page_link(PG_DASH, label="Analyst dashboard: every metric", icon=":material/space_dashboard:")
        else:
            c3.button("Open the analyst view (all metrics and settings)", on_click=open_analyst,
                      icon=":material/query_stats:", width="stretch")


def page_money():
    simple_header("START HERE", "Your money",
                  "Try your own numbers: a starting amount plus a fixed amount every month, invested in the "
                  f"strategy from {R['start']:%B %Y} to {R['end']:%B %Y}. Real prices, after costs.")
    with card("m_inputs"):
        a, b, cc = st.columns([1, 1, 2], vertical_alignment="bottom")
        initial = a.number_input("Start with ($)", 0, 10_000_000, 10_000, step=1_000, key="m_init")
        monthly = b.number_input("Add every month ($)", 0, 1_000_000, 200, step=50, key="m_month")
        cc.markdown('<div class="callout">Each monthly amount is invested on the first trading day of the month, '
                    'in the same mix the portfolio holds, and pays the same 0.10% trading cost. Saving every '
                    'month means you automatically buy more fund units when prices are low.</div>',
                    unsafe_allow_html=True)
    if initial == 0 and monthly == 0:
        st.info("Enter a starting amount or a monthly amount.")
        return
    paths = money_paths(float(initial), float(monthly), tc_bps, use_signal, pub_lag, pctl, window_years, first, last)
    end = paths.iloc[-1]
    paid = end["Money paid in"]
    bal = paths[P_STRAT]
    dd = 1 - bal / bal.cummax()
    trough = dd.idxmax()
    peak = bal.loc[:trough].idxmax()
    st.write("")
    c = st.columns(4, gap="small")
    with c[0]:
        big("You paid in", money_short(paid), f"{money(initial)} at the start + {money(monthly)} × "
            f"{int(round((paid - initial) / monthly)) if monthly else 0} months")
    with c[1]:
        big("Your balance at the end", money_short(end[P_STRAT]),
            f"70/30 mix: <b>{money_short(end[P_BENCH])}</b> · US stocks only: <b>{money_short(end[P_SPY])}</b>")
    with c[2]:
        big("Your gain", money_short(end[P_STRAT] - paid),
            f"Every $1 you paid in became <b>${end[P_STRAT] / paid:,.2f}</b>")
    with c[3]:
        big("Biggest drop on the way", f"−{money_short(bal[peak] - bal[trough])}",
            f"−{dd.max():.0%} from {peak:%b %Y} to {trough:%b %Y}. Selling then would have locked in the loss.")
    st.write("")
    with card("m_chart"):
        head("Your savings over time", "Dashed line = the money you paid in. The gap above it is what the market "
             "added. Click a legend entry to highlight it.")
        colors = dict(PORT_COLOR, **{"Money paid in": "#94A3B8"})
        st.altair_chart(time_chart(paths[[P_STRAT, P_BENCH, P_SPY, "Money paid in"]], "Balance ($)", fmt="$,.0f",
                                   colors=colors, dashed=["Money paid in"], shade=regime_shading(REG), brush=True),
                        width="stretch")
    st.write("")
    left, right = st.columns([1.25, 1], gap="medium")
    with left, card("m_hold"):
        head("How long should you stay invested?",
             "Imagine buying on any day in the sample and holding for 1, 3, 5 or 10 years. How often did you end "
             "with a gain?")
        hold = pd.concat({n: R["holding"][n]["Share of periods with a gain"] for n in [P_STRAT, P_BENCH, P_SPY]},
                         axis=1)
        data = hold.reset_index(names="Held for").melt("Held for", var_name="Series", value_name="v")
        names = [P_STRAT, P_BENCH, P_SPY]
        ch = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Held for:O", sort=list(hold.index), title="Held for", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Series:N", sort=names),
            y=alt.Y("v:Q", title="Share of start days that ended with a gain", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[PORT_COLOR[n] for n in names]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Held for:N", "Series:N", alt.Tooltip("v:Q", title="Ended with a gain", format=".0%")])
        st.altair_chart(white(ch.properties(height=290)), width="stretch")
        h = R["holding"][P_STRAT]
        html('<div class="hint">' + " · ".join(
            f"<b>{k}</b>: worst {signed(v['Worst (per year)'], 1)} a year, typical {signed(v['Median (per year)'], 1)}"
            for k, v in h.iterrows()) + "</div>")
    with right, card("m_years"):
        yrs = R["years"][P_STRAT]
        head("Good years and bad years", f"The strategy's return in each calendar year: {int((yrs > 0).sum())} of "
             f"{len(yrs)} were positive. Expect a losing year every four to five years.")
        yd = yrs.rename("r").to_frame().reset_index(names="Year")
        ch = alt.Chart(yd).mark_bar(cornerRadius=2).encode(
            x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=-90 if len(yd) > 12 else 0)),
            y=alt.Y("r:Q", title="Return", axis=alt.Axis(format=".0%")),
            color=alt.condition(alt.datum.r > 0, alt.value(GOOD), alt.value(BAD)),
            tooltip=["Year:O", alt.Tooltip("r:Q", title="Return", format="+.1%")])
        st.altair_chart(white(ch.properties(height=290)), width="stretch")


GLOSSARY = [
    ("ETF", "Exchange-traded fund: one fund you buy like a share, holding hundreds or thousands of companies or "
            "bonds. Cheap and easy diversification."),
    ("Rebalancing", "Resetting the mix to its target once a year: selling some of what grew most and buying "
                    "what lagged."),
    ("Bonds", "Loans to governments or companies that pay interest. Usually calmer than stocks."),
    ("Volatility", "How much the value typically swings in a year. Lower = smoother ride."),
    ("Drawdown", "A fall from a previous high. The 'worst fall' is the maximum drawdown."),
    ("CAGR", "Compound annual growth rate: the steady yearly growth that turns the start value into the end value."),
    ("Sharpe ratio", "Return above a safe savings rate, per unit of risk. Higher = more reward for the risk taken."),
    ("Benchmark", "A simple alternative to compare with. Ours: 70% US stocks / 30% US bonds."),
    ("Alpha", "Return beyond what the benchmark's risk explains. Ours is too small to rule out luck."),
    ("Basis point (bp)", "One hundredth of a percent: 10 bps = 0.10%."),
]


def page_how():
    simple_header("START HERE", "How it works",
                  "What you own, the one number checked each January, and the risks, in plain words.")
    regime = REG.loc[last, "regime"] if use_signal else "base"
    w = DEFENSIVE_W if regime == "defensive" else BASE_W
    left, right = st.columns([1.5, 1], gap="medium")
    with left, card("h_table"):
        head("The six funds", "Fees are the funds' own yearly costs (already in all results).")
        tab = pd.DataFrame({"Fund": [f"{PLAIN[t][0]} ({t})" for t in BASE_W],
                            "Why it is there": [PLAIN[t][1] for t in BASE_W],
                            "Normal": [BASE_W[t] for t in BASE_W], "Careful": [DEFENSIVE_W[t] for t in BASE_W],
                            "Fee": [ETF_INFO[t][2] for t in BASE_W]})
        st.dataframe(tab, hide_index=True, width="stretch",
                     column_config={"Fund": st.column_config.TextColumn(width="medium"),
                                    "Why it is there": st.column_config.TextColumn(width="large"),
                                    "Normal": st.column_config.NumberColumn(format="percent", width="small"),
                                    "Careful": st.column_config.NumberColumn(format="percent", width="small"),
                                    "Fee": st.column_config.TextColumn(width="small")})
        st.caption("Careful mix: 5 points move from stocks to bonds, and 5 points from growth to value companies. "
                   "Gold always stays at 10%.")
    with right, card("h_donut"):
        head(f"The mix for {last}", f"The {'careful' if regime == 'defensive' else 'normal'} mix, set in January.")
        donut = pd.DataFrame({"Fund": [PLAIN[t][0] for t in w], "Weight": list(w.values()), "ETF": list(w)})
        arc = alt.Chart(donut).mark_arc(innerRadius=62, outerRadius=105, cornerRadius=3, padAngle=.015).encode(
            theta="Weight:Q",
            color=alt.Color("Fund:N", scale=alt.Scale(domain=[PLAIN[t][0] for t in w], range=[ETF_COLOR[t] for t in w]),
                            legend=alt.Legend(orient="bottom", title=None, columns=2)),
            tooltip=["Fund:N", "ETF:N", alt.Tooltip("Weight:Q", format=".0%")])
        eq = sum(w[t] for t in ["VTI", "IWF", "IWD", "EEM"])
        label = alt.Chart(pd.DataFrame({"t": [f"{eq:.0%} stocks"]})).mark_text(
            fontSize=14, fontWeight="bold", color="#0B1220").encode(text="t:N")
        st.altair_chart(white((arc + label).properties(height=300)), width="stretch")
    st.write("")
    left, right = st.columns([1, 1.5], gap="medium")
    with left, card("h_check"):
        head("The yearly check, explained")
        steps = ["Think of it as a <b>price tag for the whole US stock market</b>: the total value of US companies "
                 "divided by the size of the US economy (GDP). Warren Buffett popularised this measure.",
                 "Each January we look at the <b>latest published figure</b> (the Federal Reserve publishes it in "
                 "December), so we only use information that really existed at the time.",
                 "If the price tag is in the <b>most expensive quarter of its last 20 years</b>, we use the careful "
                 "mix for that year. Otherwise the normal mix."]
        html("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                     for i, x in enumerate(steps, 1)))
        if use_signal:
            r = REG.loc[last]
            html(f'<div class="callout" style="margin-top:.6rem">In January {last} the price tag was '
                 f'<b>{r["ratio"]:.2f}</b>, above the \'expensive\' line of <b>{r["threshold"]:.2f}</b>: '
                 f'US stocks looked <b>{"expensive" if r["regime"] == "defensive" else "not expensive"}</b>, '
                 f'so the portfolio used the <b>{"careful" if r["regime"] == "defensive" else "normal"}</b> mix. '
                 f'Careful years in 2005–{last}: <b>{int((REG["regime"] == "defensive").sum())} of {len(REG)}</b>.'
                 '</div>' if r["regime"] == "defensive" else
                 f'<div class="callout" style="margin-top:.6rem">In January {last} the price tag was '
                 f'<b>{r["ratio"]:.2f}</b>, below the \'expensive\' line of <b>{r["threshold"]:.2f}</b>: the normal '
                 'mix was used.</div>')
    with right, card("h_chart"):
        head("The price tag over time", "Blue = stock market value ÷ GDP. Dashed = the 'expensive' line (top 25% of "
             "the last 20 years). Shaded years = careful mix.")
        if use_signal:
            lines = pd.concat([R["ratio"].rename("Market price tag"), R["threshold"].rename("Expensive line")],
                              axis=1).loc[f"{first - 10}":f"{last}-10-01"]
            st.altair_chart(time_chart(lines, "Stock market value ÷ GDP", fmt=".2f",
                                       colors={"Market price tag": "#1E3A8A", "Expensive line": "#F59E0B"},
                                       dashed=["Expensive line"], shade=regime_shading(REG), height=320),
                            width="stretch")
        else:
            st.info("The yearly check is switched off in the analyst view.")
    st.write("")
    a, b = st.columns(2, gap="medium")
    with a, card("h_risks"):
        head("Risks in plain words")
        yrs = R["years"][P_STRAT]
        y22 = yrs.get(2022, np.nan)
        items = [
            verdict("warn", f"<b>You can lose money</b>, especially over short periods: {signed(yrs.min())} in "
                            f"{yrs.idxmin()}."),
            verdict("warn", "<b>Stocks and bonds can fall together</b>" + (f", as in 2022 ({signed(y22)}) when "
                            "inflation and interest rates jumped." if not pd.isna(y22) else ".")),
            verdict("warn", "<b>The past is no promise.</b> 2005–2025 was an unusually strong period for US "
                            "stocks; the next 20 years may look different."),
            verdict("warn", "<b>The yearly check is not a crystal ball.</b> It kept the portfolio careful from "
                            "2014 while prices kept rising, which cost some growth."),
            verdict("info", "<b>Mostly US companies.</b> The total-market and growth funds overlap, so the largest "
                            "US tech companies matter a lot. Gold and emerging markets can have long weak spells."),
        ]
        html("".join(items))
    with b, card("h_gloss"):
        head("Words you will see")
        html("".join(f'<div class="gloss"><b>{k}.</b> {v}</div>' for k, v in GLOSSARY))


# =============================================================================
# PAGE: OVERVIEW
# =============================================================================
def page_overview():
    page_header("ANALYST VIEW", "Analyst dashboard",
                f"A rules-based ETF portfolio for young, long-horizon US investors · backtest {SAMPLE} · "
                "all figures net of transaction costs")
    c = st.columns(6)
    with c[0]:
        kpi("CAGR", pct(T.loc["Compound annual growth rate", P_STRAT]),
            chip(diff("Compound annual growth rate"), pp, suffix=" vs 70/30"),
            tip="Compound annual growth rate: the rate the money actually grew at.")
    with c[1]:
        kpi("Volatility", pct(T.loc["Annualised volatility", P_STRAT]),
            chip(diff("Annualised volatility"), pp, False, " vs 70/30"),
            tip="Annualised standard deviation of daily returns. Lower = smoother ride.")
    with c[2]:
        kpi("Sharpe ratio", f"{T.loc['Sharpe ratio', P_STRAT]:.2f}",
            chip(diff("Sharpe ratio"), lambda d: f"{d:+.2f}", suffix=" vs 70/30"),
            tip="Return above the T-bill rate per unit of risk.")
    with c[3]:
        kpi("Max drawdown", f"−{pct(T.loc['Maximum drawdown', P_STRAT])}",
            chip(diff("Maximum drawdown"), pp, False, " vs 70/30"),
            tip="Largest fall from a previous peak.")
    with c[4]:
        t = T.loc["  t-stat of alpha vs 70/30", P_STRAT]
        kpi("Alpha vs 70/30", pct(T.loc["Alpha vs 70/30 (annualised)", P_STRAT], 2),
            f'<span class="chip {"good" if abs(t) >= 2 else "neutral"}">t = {t:.2f}</span>',
            "significant" if abs(t) >= 2 else "not significant",
            tip="Annualised alpha from regressing excess returns on the 70/30 benchmark. |t| < 2: not "
                "distinguishable from luck.")
    with c[5]:
        kpi("Calmar ratio", f"{T.loc['Calmar ratio', P_STRAT]:.2f}",
            chip(diff("Calmar ratio"), lambda d: f"{d:+.2f}", suffix=" vs 70/30"),
            tip="CAGR divided by maximum drawdown: growth per unit of worst-case loss.")
    st.write("")

    left, right = st.columns([2.2, 1], gap="medium")
    with left, card("growth"):
        a, b, cc = st.columns([2.2, 1, 1], vertical_alignment="bottom")
        with a:
            head("Growth of an investment", "Click a legend entry to highlight it · hover for values · scroll to "
                 "zoom, drag to pan, double-click to reset. Shaded = defensive years.")
        amount = b.number_input("Amount invested ($)", 1_000, 10_000_000, 10_000, step=1_000, key="amount")
        log = cc.toggle("Log scale", value=True, key="log_growth",
                        help="On a log scale, equal percentage moves look equally large.")
        g = R["growth"][SHOWN] * amount
        st.altair_chart(time_chart(g, "Value ($)", fmt="$,.0f", log=log, dashed=[P_OFF],
                                   shade=regime_shading(REG), brush=True), width="stretch")
        end = g.iloc[-1]
        html('<div class="chips" style="margin-top:.3rem">' + "".join(
            f'<span class="ctx" style="background:#fff;border-color:{PORT_COLOR[n]};color:#0B1220">'
            f'<span style="color:{PORT_COLOR[n]}">●</span>{n}: <b>{money(end[n])}</b></span>' for n in SHOWN) + "</div>")
    with right:
        with card("position"):
            regime = REG.loc[last, "regime"] if use_signal else "base"
            w = DEFENSIVE_W if regime == "defensive" else BASE_W
            head(f"Positioning for {last}", "Target weights set on the first trading day of January.")
            badge = ("background:#FEF3C7;color:#92400E" if regime == "defensive" else "background:#E0E7FF;color:#3730A3")
            html(f'<span class="status" style="{badge}">{regime.upper()} REGIME</span>')
            if use_signal:
                r = REG.loc[last]
                html(f'<div class="card-sub" style="margin-top:.55rem">Valuation in {r["quarter_used"]}: '
                     f'<b>{r["ratio"]:.2f}</b> vs threshold <b>{r["threshold"]:.2f}</b> → US equities looked '
                     f'<b>{"expensive" if regime == "defensive" else "not expensive"}</b>.</div>')
            donut = pd.DataFrame({"ETF": list(w), "Weight": list(w.values()),
                                  "Role": [ETF_INFO[t][1] for t in w]})
            arc = alt.Chart(donut).mark_arc(innerRadius=58, outerRadius=95, cornerRadius=3, padAngle=.015).encode(
                theta="Weight:Q",
                color=alt.Color("ETF:N", scale=alt.Scale(domain=list(w), range=[ETF_COLOR[t] for t in w]),
                                legend=alt.Legend(orient="right", title=None)),
                tooltip=["ETF:N", "Role:N", alt.Tooltip("Weight:Q", format=".0%")])
            label = alt.Chart(pd.DataFrame({"t": [f"{sum(w[t] for t in ['VTI', 'IWF', 'IWD', 'EEM']):.0%} equity"]})
                              ).mark_text(fontSize=13, fontWeight="bold", color="#0B1220").encode(text="t:N")
            st.altair_chart(white((arc + label).properties(height=210)), width="stretch")
        st.write("")
        with card("scorecard"):
            head("Scorecard vs 70/30")
            yrs = R["years"]
            ahead = int((yrs[P_STRAT] > yrs[P_BENCH]).sum())
            m = R["monthly"]
            rows = [("Years ahead of 70/30", f"{ahead} of {len(yrs)}"),
                    ("Best year", f"{yrs[P_STRAT].max():.1%} ({yrs[P_STRAT].idxmax()})"),
                    ("Worst year", f"{yrs[P_STRAT].min():.1%} ({yrs[P_STRAT].idxmin()})"),
                    ("Positive months", pct((m[P_STRAT] > 0).mean(), 0)),
                    ("Beta vs US stock market", f"{T.loc['Beta vs SPY (market)', P_STRAT]:.2f}")]
            html("".join(f'<div class="row"><span>{a_}</span><b>{b_}</b></div>' for a_, b_ in rows))

    with left:
        st.write("")
        with card("takeaways"):
            head("What the evidence says", "Plain-language reading of the numbers, updated for the chosen scenario.")
            a = T.loc["Alpha vs 70/30 (annualised)", P_STRAT]
            t = T.loc["  t-stat of alpha vs 70/30", P_STRAT]
            lines = [
                f"<b>Growth.</b> {money(10_000)} invested on {R['start']:%-d %b %Y} became "
                f"<b>{money(10_000 * T.loc['Final value of 1', P_STRAT])}</b> "
                f"({pct(T.loc['Compound annual growth rate', P_STRAT])} a year), against "
                f"{money(10_000 * T.loc['Final value of 1', P_BENCH])} for a simple 70/30 portfolio and "
                f"{money(10_000 * T.loc['Final value of 1', P_SPY])} for 100% US stocks.",
                f"<b>Risk.</b> Volatility of {pct(T.loc['Annualised volatility', P_STRAT])} and a worst fall of "
                f"{pct(T.loc['Maximum drawdown', P_STRAT], 0)}, versus {pct(T.loc['Maximum drawdown', P_BENCH], 0)} for "
                f"70/30 and {pct(T.loc['Maximum drawdown', P_SPY], 0)} for US stocks. Sharpe ratio "
                f"{T.loc['Sharpe ratio', P_STRAT]:.2f} vs {T.loc['Sharpe ratio', P_BENCH]:.2f}.",
                f"<b>Skill or luck?</b> Alpha versus 70/30 is {a:+.2%} a year with t = {t:.2f}: "
                + ("statistically distinguishable from zero." if abs(t) >= 2 else
                   "not distinguishable from luck. The honest claim is a similar risk-adjusted return with a "
                   "smoother ride, not outperformance."),
            ]
            if use_signal:
                n_def = int((REG["regime"] == "defensive").sum())
                lines.append(f"<b>The valuation switch</b> was defensive in {n_def} of {len(REG)} years. Versus always "
                             f"holding the base weights it changed return by {pp(diff('Annualised average return', P_STRAT, P_OFF))} "
                             f"and volatility by {pp(diff('Annualised volatility', P_STRAT, P_OFF))} a year.")
            html("".join(f'<div class="take">{x}</div>' for x in lines))


# =============================================================================
# PAGE: PERFORMANCE
# =============================================================================
MEANING = {
    "Annualised average return": "Mean daily return × 252.",
    "Compound annual growth rate": "The rate the money actually compounded at.",
    "Final value of 1": "What 1 invested at the start was worth at the end.",
    "Annualised volatility": "Daily standard deviation × √252. About 2 years in 3 fall within ± this.",
    "Maximum drawdown": "Worst fall from a previous peak: the loss an investor actually lives through.",
    "Sharpe ratio": "Return above T-bills per unit of total risk.",
    "Calmar ratio": "CAGR ÷ maximum drawdown: growth per unit of worst-case loss.",
    "Beta vs SPY (market)": "If US stocks move 10%, the portfolio tends to move beta × 10%. Not annualised.",
    "Alpha vs SPY (annualised)": "Return not explained by US stock-market exposure.",
    "t-stat of alpha vs SPY": "|t| below 2: alpha cannot be told apart from luck.",
    "Beta vs 70/30 benchmark": "Close to 1: about the same market risk as the 70/30 portfolio.",
    "Alpha vs 70/30 (annualised)": "Return beyond what the 70/30 exposure explains.",
    "t-stat of alpha vs 70/30": "|t| below 2: alpha cannot be told apart from luck.",
    "Tracking error vs 70/30": "Typical yearly deviation from the 70/30 return.",
    "Information ratio vs 70/30": "Average outperformance of 70/30 per unit of tracking error.",
    "Average annual turnover": "Share of the portfolio traded per year at the January rebalances.",
    "Cost drag per year": "Rebalancing costs per year (= turnover × cost rate).",
    "Initial purchase cost (one-off)": "Cost of buying the portfolio on day one (100% turnover).",
}
GROUPS = {
    "Return": ["Annualised average return", "Compound annual growth rate", "Final value of 1"],
    "Risk": ["Annualised volatility", "Maximum drawdown"],
    "Risk-adjusted return": ["Sharpe ratio", "Calmar ratio"],
    "Versus the US stock market (SPY)": ["Beta vs SPY (market)", "Alpha vs SPY (annualised)", "t-stat of alpha vs SPY"],
    "Versus the 70/30 benchmark": ["Beta vs 70/30 benchmark", "Alpha vs 70/30 (annualised)", "t-stat of alpha vs 70/30",
                                   "Tracking error vs 70/30", "Information ratio vs 70/30"],
    "Implementation": ["Average annual turnover", "Cost drag per year", "Initial purchase cost (one-off)"],
}


def performance_html(cols):
    shown = s.format_table(T)
    shown.index = shown.index.str.strip()
    out = ('<table class="ptable"><tr><th>Measure</th>' + "".join(f'<th class="num">{c}</th>' for c in cols)
           + '<th>What it means</th></tr>')
    for group, measures in GROUPS.items():
        out += f'<tr class="grp"><td colspan="{len(cols) + 2}">{group.upper()}</td></tr>'
        for m in measures:
            out += f"<tr><td>{m}</td>" + "".join(
                f'<td class="num{" strat" if c == P_STRAT else ""}">{shown.loc[m, c]}</td>' for c in cols)
            out += f'<td class="mean">{MEANING[m]}</td></tr>'
    return out + "</table>"


def page_performance():
    page_header("ANALYSIS", "Performance", f"Every measure in the prospectus, plus calendar, rolling and "
                f"distribution views · {SAMPLE}")
    tabs = st.tabs([":material/table: Summary table", ":material/calendar_month: Calendar & monthly",
                    ":material/show_chart: Rolling", ":material/bar_chart: Distribution",
                    ":material/scatter_plot: Risk vs return"])
    with tabs[0], card("perf_table"):
        head("Performance measures", "Daily returns net of costs. Risk-free rate: 3-month T-bill (FRED DTB3). "
             "Alphas and betas from OLS regressions of daily excess returns; beta is not annualised.")
        html(performance_html(SHOWN))
    with tabs[1]:
        with card("years"):
            head("Calendar-year returns", "Click a legend entry to highlight one portfolio. A long-term investor "
                 "must accept years in which the strategy lags a simple portfolio.")
            st.altair_chart(bar_years(R["years"][[n for n in [P_STRAT, P_BENCH, P_SPY]]], PORT_COLOR), width="stretch")
        st.write("")
        with card("monthly"):
            head("Monthly returns", "Every month of the backtest. Green = gain, red = loss; the last column is the "
                 "calendar-year return.")
            who = st.segmented_control("Portfolio", SHOWN, default=P_STRAT, key="heat_port",
                                       label_visibility="collapsed") or P_STRAT
            mt = R["months"][who].copy()
            mt.index = mt.index.astype(str)
            st.altair_chart(heatmap(mt, fmt=".1%", height=24 * len(mt) + 40), width="stretch")
    with tabs[2], card("rolling"):
        head("Rolling performance", "Each point uses only the trailing window ending on that date: how a "
             "client entering at different times would have experienced the strategy.")
        a, b = st.columns(2)
        win = a.segmented_control("Window", [1, 3, 5], default=3, key="roll_win",
                                  format_func=lambda w: f"{w}-year") or 3
        metric = b.segmented_control("Metric", ["return", "volatility", "sharpe"], default="return", key="roll_metric",
                                     format_func=lambda m: {"return": "Annualised return", "volatility": "Volatility",
                                                            "sharpe": "Sharpe ratio"}[m]) or "return"
        df = pd.DataFrame({n: R["rolling"][win][n][metric] for n in [P_STRAT, P_BENCH, P_SPY]}).dropna()
        if df.empty:
            st.info("The chosen period is shorter than the rolling window.")
        else:
            st.altair_chart(time_chart(df, {"return": "Trailing return (p.a.)", "volatility": "Trailing volatility",
                                            "sharpe": "Trailing Sharpe ratio"}[metric],
                                       fmt=".2f" if metric == "sharpe" else ".0%", zero_line=True,
                                       shade=regime_shading(REG)), width="stretch")
            ahead = (df[P_STRAT] > df[P_BENCH]).mean()
            st.caption(f"The strategy's trailing {win}-year {metric if metric != 'return' else 'return'} was above "
                       f"70/30's on {ahead:.0%} of days.")
    with tabs[3]:
        left, right = st.columns([1.6, 1], gap="medium")
        with left, card("hist"):
            head("Distribution of monthly returns", "How often each size of monthly gain or loss occurred.")
            data = pd.DataFrame({n: R["monthly"][n].values for n in [P_STRAT, P_BENCH]}).melt(
                var_name="Series", value_name="r")
            pick = alt.selection_point(fields=["Series"], bind="legend")
            hist = alt.Chart(data).mark_bar(opacity=.55, binSpacing=1).encode(
                x=alt.X("r:Q", bin=alt.Bin(step=.01), title="Monthly return", axis=alt.Axis(format=".0%")),
                y=alt.Y("count():Q", stack=None, title="Number of months"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=[P_STRAT, P_BENCH],
                                                            range=[PORT_COLOR[P_STRAT], PORT_COLOR[P_BENCH]]),
                                legend=alt.Legend(orient="top", title=None)),
                opacity=alt.condition(pick, alt.value(.6), alt.value(.08)),
                tooltip=[alt.Tooltip("r:Q", bin=alt.Bin(step=.01), format=".0%", title="Return bin"),
                         "Series:N", alt.Tooltip("count():Q", title="Months")]).add_params(pick)
            st.altair_chart(white(hist.properties(height=330)), width="stretch")
        with right, card("diststats"):
            head("Shape and tails", "Negative skew and positive excess kurtosis = fatter left tail than a normal "
                 "distribution.")
            d = R["dist"]
            rows = [("Best month", "Best month", pct), ("Worst month", "Worst month", pct),
                    ("Positive months", "Share of positive months", lambda x: pct(x, 0)),
                    ("Skewness", "Skewness (monthly)", lambda x: f"{x:.2f}"),
                    ("Excess kurtosis", "Excess kurtosis (monthly)", lambda x: f"{x:.2f}"),
                    ("Monthly VaR 95%", "Monthly VaR 95%", pct), ("Monthly CVaR 95%", "Monthly CVaR 95%", pct)]
            html('<div class="row"><span></span><span style="font-size:.75rem;color:#64748B">Strategy · 70/30</span></div>'
                 + "".join(f'<div class="row"><span>{lbl}</span><b>{f(d.loc[k, P_STRAT])} · '
                           f'<span style="color:#64748B">{f(d.loc[k, P_BENCH])}</span></b></div>' for lbl, k, f in rows))
    with tabs[4], card("riskreturn"):
        head("Risk vs return map", "Every ETF and portfolio over the chosen period. Up and to the left is better: "
             "more growth per unit of risk. Hover for details.")
        a_ = R["assets"].copy()
        etfs = pd.DataFrame({"Name": a_.index, "Vol": a_["Volatility"].values, "CAGR": a_["CAGR"].values,
                             "Kind": "ETF", "Sharpe": a_["Sharpe ratio"].values})
        ports = [P_STRAT, P_BENCH] + ([P_OFF] if use_signal else [])   # 100% SPY = the SPY dot
        pf = pd.DataFrame({"Name": ports, "Vol": [T.loc["Annualised volatility", n] for n in ports],
                           "CAGR": [T.loc["Compound annual growth rate", n] for n in ports], "Kind": "Portfolio",
                           "Sharpe": [T.loc["Sharpe ratio", n] for n in ports]})
        pts = pd.concat([etfs, pf], ignore_index=True)
        color_map = {**ETF_COLOR, **PORT_COLOR}
        names = list(pts["Name"])
        base = alt.Chart(pts).encode(
            x=alt.X("Vol:Q", title="Volatility (annualised)", axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=True)),
            y=alt.Y("CAGR:Q", title="Compound annual growth rate", axis=alt.Axis(format=".0%")),
            tooltip=["Name:N", alt.Tooltip("CAGR:Q", format=".2%"), alt.Tooltip("Vol:Q", title="Volatility", format=".2%"),
                     alt.Tooltip("Sharpe:Q", format=".2f")])
        etf_dots = base.transform_filter(alt.datum.Kind == "ETF").mark_circle(size=120, opacity=.9).encode(
            color=alt.Color("Name:N", scale=alt.Scale(domain=list(etfs["Name"]),
                                                      range=[color_map[n] for n in etfs["Name"]]), legend=None))
        port_dots = base.transform_filter(alt.datum.Kind == "Portfolio").mark_point(
            shape="diamond", filled=True, size=320, opacity=1, stroke="#FFFFFF", strokeWidth=1.5).encode(
            color=alt.Color("Name:N", scale=alt.Scale(domain=ports, range=[PORT_COLOR[n] for n in ports]),
                            legend=alt.Legend(orient="top", title="Portfolios (diamonds)")))
        right_lab = base.transform_filter((alt.datum.Kind == "ETF") & (alt.datum.Name != "SPY")).mark_text(
            dx=10, align="left", fontSize=12, fontWeight="bold", color="#334155").encode(text="Name:N")
        left_lab = base.transform_filter(alt.datum.Name == "SPY").mark_text(
            dx=-10, align="right", fontSize=12, fontWeight="bold", color="#334155").encode(text="Name:N")
        chart = alt.layer(etf_dots, port_dots, right_lab, left_lab).resolve_scale(color="independent")
        st.altair_chart(white(chart.properties(height=420)), width="stretch")
        st.caption("Circles = single ETFs (SPY = the 100% SPY benchmark); diamonds = portfolios. Combining assets with "
                   "low correlation (bonds, gold) gives the portfolios a lower volatility than any equity ETF on its "
                   "own: diversification.")


# =============================================================================
# PAGE: RISK
# =============================================================================
def page_risk():
    page_header("ANALYSIS", "Risk", "How deep, how long and how often the losses were")
    d = R["dist"]
    c = st.columns(5)
    with c[0]:
        kpi("Max drawdown", f"−{pct(T.loc['Maximum drawdown', P_STRAT])}",
            chip(diff("Maximum drawdown"), pp, False, " vs 70/30"), tip="Largest fall from a previous peak.")
    with c[1]:
        kpi("Monthly VaR 95%", f"−{pct(d.loc['Monthly VaR 95%', P_STRAT])}",
            chip(d.loc["Monthly VaR 95%", P_STRAT] - d.loc["Monthly VaR 95%", P_BENCH], pp, False, " vs 70/30"),
            tip="Historical Value-at-Risk: in 1 month out of 20 the loss was at least this large.")
    with c[2]:
        kpi("Monthly CVaR 95%", f"−{pct(d.loc['Monthly CVaR 95%', P_STRAT])}",
            chip(d.loc["Monthly CVaR 95%", P_STRAT] - d.loc["Monthly CVaR 95%", P_BENCH], pp, False, " vs 70/30"),
            tip="Expected shortfall: the average loss in the worst 5% of months.")
    with c[3]:
        kpi("Worst month", pct(d.loc["Worst month", P_STRAT]),
            chip(d.loc["Worst month", P_STRAT] - d.loc["Worst month", P_BENCH], pp, True, " vs 70/30"))
    with c[4]:
        kpi("Beta vs SPY", f"{T.loc['Beta vs SPY (market)', P_STRAT]:.2f}",
            f'<span class="chip neutral">70/30: {T.loc["Beta vs SPY (market)", P_BENCH]:.2f}</span>',
            tip="Sensitivity to the US stock market. Not annualised.")
    st.write("")
    tabs = st.tabs([":material/waterfall_chart: Drawdowns", ":material/ssid_chart: Volatility & beta",
                    ":material/crisis_alert: Crisis test", ":material/warning: Tail risk"])
    with tabs[0]:
        with card("dd"):
            head("Underwater chart", "Distance below the previous peak (HWM). 0% = at a new high; the deeper and "
                 "wider a dip, the harder it was to hold on.")
            dd = -R["dd"][[n for n in SHOWN]]
            st.altair_chart(time_chart(dd, "Below previous peak", fmt=".0%", dashed=[P_OFF], area=False),
                            width="stretch")
        st.write("")
        with card("episodes"):
            head("Five deepest drawdowns of the strategy", "Peak = last high before the fall; recovery = first day "
                 "back at that high. Durations in trading days (≈ 21 a month).")
            ep = R["episodes"].copy()
            if ep.empty:
                st.info("No drawdown in this period.")
            else:
                for col in ["Peak", "Trough", "Recovery"]:
                    ep[col] = ep[col].map(lambda x: "not yet" if pd.isna(x) else f"{x:%d %b %Y}")
                ep["Depth"] = 100 * ep["Depth"]
                st.dataframe(ep, hide_index=True, width="stretch", column_config={
                    "Depth": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=60),
                    "Trough to recovery (trading days)": st.column_config.NumberColumn(format="%d")})
    with tabs[1]:
        win = st.segmented_control("Window", [1, 3], default=1, key="risk_win", format_func=lambda w: f"{w}-year") or 1
        a, b = st.columns(2, gap="medium")
        roll = R["rolling"][win]
        with a, card("rvol"):
            head("Rolling volatility", "Trailing annualised volatility. Spikes show crises.")
            df = pd.DataFrame({n: roll[n]["volatility"] for n in [P_STRAT, P_BENCH, P_SPY]}).dropna()
            if not df.empty:
                st.altair_chart(time_chart(df, "Volatility", fmt=".0%", height=300), width="stretch")
        with b, card("rbeta"):
            head("Rolling beta vs US stock market (SPY)", "How much market risk the portfolios carried over time "
                 "(Lecture 3: rolling regressions).")
            df = pd.DataFrame({n: roll[n]["beta_spy"] for n in [P_STRAT, P_BENCH]}).dropna()
            if not df.empty:
                st.altair_chart(time_chart(df, "Beta", fmt=".2f", height=300, shade=regime_shading(REG)),
                                width="stretch")
    with tabs[2], card("stress"):
        head("Crisis test", "Return from the US market's peak to its trough in the three big sell-offs inside "
             "the chosen period.")
        stress = R["stress"]
        if stress.empty:
            st.info("No stress episode falls inside the chosen period.")
        else:
            cols = [n for n in SHOWN if n in stress.columns]
            st.altair_chart(bar_years(stress[cols].rename(index=lambda x: x.split(" (")[0]), PORT_COLOR,
                                      height=300, title="Return in the episode"), width="stretch")
            st.dataframe(stress[cols].map(lambda v: f"{v:.1%}").rename_axis("Episode").reset_index(),
                         hide_index=True, width="stretch")
            st.caption("Bonds and gold cushioned 2008 and 2020. In 2022 stocks and bonds fell together as "
                       "inflation pushed rates up, so diversification helped much less.")
    with tabs[3]:
        left, right = st.columns([1.35, 1], gap="medium")
        with left, card("var_hist"):
            head("Daily returns and Value-at-Risk", "Histogram of the strategy's daily returns. Dashed line: 95% "
                 "daily VaR (5% of days were worse).")
            r = R["daily"][P_STRAT]
            var = d.loc["Daily VaR 95%", P_STRAT]
            hist = alt.Chart(pd.DataFrame({"r": r.values})).mark_bar(color=PORT_COLOR[P_STRAT], opacity=.75).encode(
                x=alt.X("r:Q", bin=alt.Bin(step=.0025, extent=[-.08, .08]), title="Daily return",
                        axis=alt.Axis(format=".0%")),
                y=alt.Y("count():Q", title="Number of days", scale=alt.Scale(type="sqrt")),
                tooltip=[alt.Tooltip("r:Q", bin=alt.Bin(step=.0025, extent=[-.08, .08]), format=".2%", title="Bin"),
                         alt.Tooltip("count():Q", title="Days")])
            line = alt.Chart(pd.DataFrame({"x": [-var]})).mark_rule(color=BAD, strokeDash=[5, 4], size=2).encode(x="x:Q")
            st.altair_chart(white((hist + line).properties(height=320)), width="stretch")
            st.caption("Square-root scale on the vertical axis, so the rare extreme days remain visible.")
        with right, card("var_table"):
            head("Tail-risk table", "Historical estimates, as losses.")
            rows = ["Daily VaR 95%", "Daily CVaR 95%", "Monthly VaR 95%", "Monthly CVaR 95%", "Worst month"]
            tab = d.loc[rows, [P_STRAT, P_BENCH, P_SPY]].map(lambda v: f"{v:.2%}").rename(
                columns={P_BENCH: "70/30", P_SPY: "SPY"})
            st.dataframe(tab.rename_axis("Measure").reset_index(), hide_index=True, width="stretch")


# =============================================================================
# PAGE: BENCHMARK & ATTRIBUTION
# =============================================================================
def page_benchmark():
    page_header("ANALYSIS", "Benchmark & attribution",
                "Where the strategy differs from a simple 70/30 portfolio, and where its returns came from")
    c = st.columns(5)
    yrs = R["years"]
    with c[0]:
        kpi("Tracking error", pct(T.loc["Tracking error vs 70/30", P_STRAT]),
            tip="Annualised volatility of the daily return difference to 70/30.")
    with c[1]:
        kpi("Information ratio", f"{T.loc['Information ratio vs 70/30', P_STRAT]:.2f}",
            tip="Annualised mean of (strategy − 70/30) ÷ tracking error.")
    with c[2]:
        kpi("Alpha vs 70/30", pct(T.loc["Alpha vs 70/30 (annualised)", P_STRAT], 2),
            f'<span class="chip neutral">t = {T.loc["  t-stat of alpha vs 70/30", P_STRAT]:.2f}</span>')
    with c[3]:
        kpi("Beta vs 70/30", f"{T.loc['Beta vs 70/30 benchmark', P_STRAT]:.2f}",
            tip="Close to 1: about the same market risk as the benchmark.")
    with c[4]:
        kpi("Years ahead", f"{int((yrs[P_STRAT] > yrs[P_BENCH]).sum())} / {len(yrs)}",
            tip="Calendar years in which the strategy beat 70/30.")
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, card("relative"):
        head("Relative wealth: strategy ÷ 70/30", "Rising line = strategy pulling ahead; falling = lagging. "
             "Shaded = defensive years.")
        rel = pd.DataFrame({"Strategy ÷ 70/30": R["growth"][P_STRAT] / R["growth"][P_BENCH]})
        if use_signal:
            rel["Signal off ÷ 70/30"] = R["growth"][P_OFF] / R["growth"][P_BENCH]
        st.altair_chart(time_chart(rel, "Relative value", fmt=".2f", height=300, zero_line=False,
                                   colors={"Strategy ÷ 70/30": PORT_COLOR[P_STRAT], "Signal off ÷ 70/30": PORT_COLOR[P_OFF]},
                                   dashed=["Signal off ÷ 70/30"], shade=regime_shading(REG)), width="stretch")
    with right, card("ralpha"):
        head("Rolling 3-year alpha vs 70/30", "Annualised alpha from a trailing 3-year regression on the benchmark "
             "(Lecture 3: rolling alpha). It wanders around zero rather than staying positive.")
        df = pd.DataFrame({"Alpha vs 70/30": R["rolling"][3][P_STRAT]["alpha_bench"]}).dropna()
        if not df.empty:
            st.altair_chart(time_chart(df, "Alpha (p.a.)", fmt=".1%", height=300, zero_line=True,
                                       colors={"Alpha vs 70/30": PORT_COLOR[P_STRAT]}, area=True), width="stretch")
    st.write("")
    left, right = st.columns([1.7, 1], gap="medium")
    with left, card("contrib"):
        head("Return attribution by ETF", "Each ETF's contribution to the yearly gross return (start-of-day weight × "
             "ETF return, summed over the year). Click a legend entry to isolate one ETF.")
        con = R["contrib"].reset_index(names="Year").melt("Year", var_name="ETF", value_name="c")
        con.attrs = {}
        pick = alt.selection_point(fields=["ETF"], bind="legend")
        tick = list(BASE_W)
        bars = alt.Chart(con).mark_bar().encode(
            x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("c:Q", title="Contribution to return", axis=alt.Axis(format=".0%")),
            color=alt.Color("ETF:N", scale=alt.Scale(domain=tick, range=[ETF_COLOR[t] for t in tick]),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("c:Q"), opacity=alt.condition(pick, alt.value(1), alt.value(.12)),
            tooltip=["Year:O", "ETF:N", alt.Tooltip("c:Q", title="Contribution", format=".2%")]).add_params(pick)
        st.altair_chart(white(bars.properties(height=330)), width="stretch")
        st.caption("Contributions add up exactly to the daily gross return; summing them over a year ignores "
                   "compounding, so the yearly total differs slightly from the compounded yearly return.")
    with right, card("active"):
        head("Exposure vs the benchmark", "Average weights over the period. The holdings 70/30 does not have, gold "
             "and emerging markets, are the main sources of tracking error.")
        bench_cls = pd.Series({"US equity": .70, "US bonds": .30, "Emerging-market equity": 0.0, "Gold": 0.0})
        cls = R["classes"].reindex(bench_cls.index).fillna(0)
        ex = pd.DataFrame({"Strategy": cls, "70/30": bench_cls}).reset_index(names="Class").melt(
            "Class", var_name="Portfolio", value_name="w")
        ch = alt.Chart(ex).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Class:N", title=None, sort=list(bench_cls.index), axis=alt.Axis(labelLimit=220)),
            yOffset=alt.YOffset("Portfolio:N"),
            x=alt.X("w:Q", title="Average weight", axis=alt.Axis(format=".0%")),
            color=alt.Color("Portfolio:N", scale=alt.Scale(domain=["Strategy", "70/30"],
                                                           range=[PORT_COLOR[P_STRAT], PORT_COLOR[P_BENCH]]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Class:N", "Portfolio:N", alt.Tooltip("w:Q", format=".1%")])
        st.altair_chart(white(ch.properties(height=260)), width="stretch")
        tot = R["contrib"].sum()
        html("".join(f'<div class="row"><span>{t} · total contribution</span><b>{pp(tot[t])}</b></div>' for t in tick))


# =============================================================================
# PAGE: VALUATION SIGNAL
# =============================================================================
def page_signal():
    page_header("ANALYSIS", "Valuation signal", "When the portfolio turns defensive, and whether it helped")
    left, right = st.columns([1, 2.2], gap="medium")
    with left, card("how"):
        head("How the switch works")
        steps = ["Each January, take the market value of US corporate equity ÷ GDP (FRED NCBEILQ027S / GDP): a "
                 "'Buffett indicator'.",
                 f"Use the value from <b>{LAG_NAME[pub_lag]}</b>: the newest data that had actually been "
                 "published by then (the Fed releases Q3 in the second week of December).",
                 f"Compare it with the <b>{pctl}th percentile of its last {window_years} years</b>. The ratio trends "
                 "up for structural reasons, so a trailing window asks: unusually expensive compared with recent "
                 "history?",
                 "Strictly above the threshold → <b>defensive</b>: 5 points from stocks to bonds and from growth to "
                 "value. Otherwise → <b>base</b> weights."]
        html("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                     for i, x in enumerate(steps, 1)))
    with right, card("val_chart"):
        head("Valuation ratio vs 'expensive' threshold", "Shaded years = defensive. Dots = value used for each "
             "January decision (hover for the decision).")
        if not use_signal:
            st.info("The valuation signal is switched off in the sidebar: the strategy holds the base weights "
                    "every year.")
        else:
            lines = pd.concat([R["ratio"].rename("Valuation ratio"), R["threshold"].rename("Threshold")], axis=1)
            lines = lines.loc[f"{first - 10}":f"{last}-10-01"]
            data = lines.reset_index(names="Date").melt("Date", var_name="Series", value_name="v").dropna()
            reg = REG.reset_index().assign(Date=lambda x: pd.to_datetime(x["year"].astype(str) + "-01-01"))
            ln = alt.Chart(data).mark_line(strokeWidth=2).encode(
                x=alt.X("Date:T", title=None), y=alt.Y("v:Q", title="Equity value ÷ GDP", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Valuation ratio", "Threshold"],
                                                            range=["#1E3A8A", "#F59E0B"]),
                                legend=alt.Legend(orient="top", title=None)),
                strokeDash=alt.condition(alt.datum.Series == "Threshold", alt.value([5, 4]), alt.value([1, 0])),
                tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Series:N", alt.Tooltip("v:Q", format=".2f")])
            dots = alt.Chart(reg).mark_point(filled=True, size=70, stroke="#FFFFFF", strokeWidth=1).encode(
                x="Date:T", y="ratio:Q",
                color=alt.Color("regime:N", scale=alt.Scale(domain=["defensive", "base"], range=["#D97706", "#4F46E5"]),
                                legend=alt.Legend(orient="top", title="Decision")),
                tooltip=[alt.Tooltip("year:O", title="Decision for"), alt.Tooltip("quarter_used:N", title="Data used"),
                         alt.Tooltip("ratio:Q", format=".2f"), alt.Tooltip("threshold:Q", format=".2f"), "regime:N"])
            layers = [x for x in [regime_shading(REG), ln, dots] if x is not None]
            st.altair_chart(white(alt.layer(*layers).resolve_scale(color="independent").properties(height=340)),
                            width="stretch")
    if not use_signal:
        return
    st.write("")
    left, mid, right = st.columns([1, 1.2, 1.3], gap="medium")
    with left, card("effect"):
        head("What did the signal add?", "Strategy minus the same portfolio with the signal off.")
        rows = [("Return per year", diff("Annualised average return", P_STRAT, P_OFF), pp, True),
                ("Volatility", diff("Annualised volatility", P_STRAT, P_OFF), pp, False),
                ("Sharpe ratio", diff("Sharpe ratio", P_STRAT, P_OFF), lambda x: f"{x:+.3f}", True),
                ("Max drawdown", diff("Maximum drawdown", P_STRAT, P_OFF), pp, False),
                ("Turnover per year", diff("Average annual turnover", P_STRAT, P_OFF), pp, False)]
        html("".join(f'<div class="row"><span>{a}</span>{chip(v, f, h)}</div>' for a, v, f, h in rows))
        n_def = int((REG["regime"] == "defensive").sum())
        st.caption(f"Defensive in {n_def} of {len(REG)} years. Valuation predicts long-run returns only weakly "
                   "and is a poor one-year timing tool.")
    with mid, card("yeardiff"):
        head("Year by year: signal on − off", "Close to zero in base years (same weights; only the first trading "
             "day and switching costs differ).")
        yd = (R["years"][P_STRAT] - R["years"][P_OFF]).rename("d").to_frame().reset_index(names="Year")
        yd["regime"] = yd["Year"].map(REG["regime"])
        ch = alt.Chart(yd).mark_bar(cornerRadius=2).encode(
            x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=-90 if len(yd) > 12 else 0)),
            y=alt.Y("d:Q", title="Return difference", axis=alt.Axis(format=".1%")),
            color=alt.condition(alt.datum.d > 0, alt.value(GOOD), alt.value(BAD)),
            tooltip=["Year:O", "regime:N", alt.Tooltip("d:Q", title="On − off", format=".2%")])
        st.altair_chart(white(ch.properties(height=250)), width="stretch")
    with right, card("decisions"):
        head("Decision log", "Every January decision with the data available at the time.")
        reg = REG.copy()
        reg.columns = ["Data used", "Ratio", "Threshold", "Regime"]
        st.dataframe(reg.rename_axis("Year").reset_index(), hide_index=True, width="stretch", height=250,
                     column_config={"Year": st.column_config.NumberColumn(format="%d", width="small"),
                                    "Data used": st.column_config.TextColumn("Data", width="small"),
                                    "Ratio": st.column_config.NumberColumn(format="%.2f", width="small"),
                                    "Threshold": st.column_config.NumberColumn("Thresh.", format="%.2f", width="small"),
                                    "Regime": st.column_config.TextColumn(width="small")})


# =============================================================================
# PAGE: PORTFOLIO
# =============================================================================
def page_portfolio():
    page_header("ANALYSIS", "Portfolio", "What the portfolio holds, how the holdings behave, and every trade made")
    left, right = st.columns([1, 1.7], gap="medium")
    with left, card("targets"):
        head("Target weights by regime", "Reset on the first trading day of each January. Hover for details.")
        tw = pd.DataFrame({"Base": BASE_W, "Defensive": DEFENSIVE_W}).reset_index(names="ETF").melt(
            "ETF", var_name="Regime", value_name="w")
        tw["Role"] = tw["ETF"].map(lambda t: ETF_INFO[t][1])
        ch = alt.Chart(tw).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("ETF:N", title=None, sort=list(BASE_W)), yOffset=alt.YOffset("Regime:N"),
            x=alt.X("w:Q", title="Target weight", axis=alt.Axis(format=".0%")),
            color=alt.Color("Regime:N", scale=alt.Scale(domain=["Base", "Defensive"], range=["#4F46E5", "#F59E0B"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["ETF:N", "Role:N", "Regime:N", alt.Tooltip("w:Q", title="Weight", format=".0%")])
        st.altair_chart(white(ch.properties(height=300)), width="stretch")
        st.caption("Base 70 / 20 / 10 (equity / bonds / gold) with equal growth and value sleeves; defensive "
                   "65 / 25 / 10, tilted from growth to value.")
    with right, card("drift"):
        head("Actual weights over time", "Month-end weights: they drift with prices during the year and snap back "
             "each January. Click a legend entry to isolate an ETF.")
        w = R["held"].resample("ME").last().reset_index(names="Date").melt("Date", var_name="ETF", value_name="Weight")
        w["order"] = w["ETF"].map({e: i for i, e in enumerate(BASE_W)})
        pick = alt.selection_point(fields=["ETF"], bind="legend")
        area = alt.Chart(w).mark_area().encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Weight:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("ETF:N", scale=alt.Scale(domain=list(BASE_W), range=[ETF_COLOR[t] for t in BASE_W]),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("order:Q"), opacity=alt.condition(pick, alt.value(1), alt.value(.15)),
            tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "ETF:N", alt.Tooltip("Weight:Q", format=".1%")],
        ).add_params(pick)
        st.altair_chart(white(area.properties(height=330)), width="stretch")
    st.write("")
    left, right = st.columns([1.35, 1], gap="medium")
    with left, card("universe"):
        head("The building blocks", f"Each ETF on its own over {first}–{last} (total returns, daily data).")
        a = R["assets"].loc[[t for t in ETF_INFO if t in R["assets"].index]].copy()
        a[["CAGR", "Volatility", "Max drawdown"]] *= 100
        a.insert(0, "Role", [ETF_INFO[t][1] for t in a.index])
        a.insert(1, "Fee", [ETF_INFO[t][2] for t in a.index])
        st.dataframe(a.rename_axis("ETF").reset_index(), hide_index=True, width="stretch", column_config={
            "CAGR": st.column_config.NumberColumn(format="%.1f%%"),
            "Volatility": st.column_config.NumberColumn(format="%.1f%%"),
            "Max drawdown": st.column_config.NumberColumn(format="%.1f%%"),
            "Sharpe ratio": st.column_config.NumberColumn(format="%.2f"),
            "Beta vs SPY": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Fee = annual expense ratio, already deducted in the adjusted prices.")
    with right, card("corr"):
        head("Correlation of monthly returns", "Low correlation (bonds, gold) is what makes diversification work.")
        st.altair_chart(heatmap(R["corr"], fmt=".2f", scheme="blueorange", domain_mid=0.0, height=260), width="stretch")
    st.write("")
    with card("trades"):
        head("Trade log", f"Turnover = share of the portfolio bought and sold. Cost = turnover × {tc_bps} bps.")
        tr = R["trades"]
        regime_of = (lambda y: REG.loc[y, "regime"]) if use_signal else (lambda y: "base")
        t0, c0 = R["initial"]
        log = pd.DataFrame({
            "Date": [f"{R['start']:%Y-%m-%d} · initial purchase"] + [f"{d:%Y-%m-%d}" for d in tr.index],
            "Regime": [regime_of(R["start"].year)] + [regime_of(d.year) for d in tr.index],
            "Turnover": [100 * t0] + list(100 * tr["turnover"]), "Cost": [100 * c0] + list(100 * tr["cost"])})
        st.dataframe(log, hide_index=True, width="stretch", height=min(35 * len(log) + 38, 400), column_config={
            "Turnover": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "Cost": st.column_config.NumberColumn("Cost (% of portfolio)", format="%.3f%%")})
        st.caption(f"Average turnover at the January rebalances: {pct(T.loc['Average annual turnover', P_STRAT])} "
                   f"a year → rebalancing costs {T.loc['Cost drag per year', P_STRAT]:.3%} a year, plus a one-off "
                   f"{c0:.2%} for the initial purchase.")


# =============================================================================
# PAGE: SCENARIO LAB
# =============================================================================
def page_lab():
    page_header("ROBUSTNESS", "Scenario lab",
                "Do the conclusions survive other costs, other signal designs and other periods?")
    costs, grid, periods = scenario_lab(tc_bps, use_signal, pub_lag, pctl, window_years, first, last)
    left, right = st.columns([1.3, 1], gap="medium")
    with left, card("costcurve"):
        head("Transaction-cost sensitivity", "Final value of 1 for costs from 0 to 100 bps. The marker shows the "
             "current setting.")
        data = costs.reset_index().melt("bps", var_name="Series", value_name="v")
        names = [P_STRAT, P_BENCH]
        ln = alt.Chart(data).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("bps:Q", title="Transaction cost (bps)"), y=alt.Y("v:Q", title="Final value of 1",
                                                                       scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[PORT_COLOR[n] for n in names]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["bps:Q", "Series:N", alt.Tooltip("v:Q", format=".3f", title="Final value")])
        rule = alt.Chart(pd.DataFrame({"x": [tc_bps]})).mark_rule(color="#94A3B8", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(white((rule + ln).properties(height=300)), width="stretch")
        loss = 1 - costs[P_STRAT].iloc[-1] / costs[P_STRAT].iloc[0]
        st.caption(f"Going from 0 to 100 bps lowers the strategy's final value by only {loss:.1%}: one trade a "
                   "year makes the strategy robust to costs.")
    with right, card("grid"):
        head("Signal design sensitivity", "Each cell re-runs the backtest with another threshold and window. "
             "Pick the valuation data and the measure to display.")
        lag_pick = st.segmented_control("Valuation data", list(LAG_NAME.values()), default=LAG_NAME[pub_lag],
                                        key="grid_lag", label_visibility="collapsed") or LAG_NAME[pub_lag]
        metric = st.segmented_control("Measure", ["Return vs signal off", "Volatility vs signal off", "Sharpe ratio",
                                                  "Max drawdown vs signal off", "Defensive years"],
                                      default="Return vs signal off", key="grid_metric",
                                      label_visibility="collapsed") or "Return vs signal off"
        sub = grid[grid["Data used"] == lag_pick]
        tab = sub.pivot(index="Threshold", columns="Window", values=metric).reindex(
            index=["50th percentile", "75th percentile", "90th percentile"], columns=["10 years", "20 years", "30 years"])
        fmt = {"Sharpe ratio": ".3f", "Defensive years": ".0f"}.get(metric, "+.2%")
        mid = float(tab.values.mean()) if metric in ("Sharpe ratio", "Defensive years") else 0.0
        chart = heatmap(tab.astype(float), fmt=fmt, domain_mid=mid, height=170, x_title="History used",
                        y_title="'Expensive' above", scheme="blues" if metric == "Defensive years" else "redyellowgreen",
                        reverse=metric in ("Max drawdown vs signal off", "Volatility vs signal off"))
        st.altair_chart(chart, width="stretch")
        st.caption("Base case: Q3 data, 75th percentile, 20 years. Green = better (for volatility and drawdown, "
                   "green = lower). If the signal's effect has the same sign in every cell, the conclusion does "
                   "not depend on the design choices.")
    st.write("")
    with card("periods"):
        head("Sub-period check", "The backtest split into two halves, each started fresh. Does one decade drive "
             "the result?")
        cols = st.columns(max(len(periods), 1), gap="medium")
        for col, (name, d) in zip(cols, periods.items()):
            with col:
                html(f'<div class="card-title" style="margin-bottom:.4rem">{name}</div>')
                tab = pd.DataFrame(d)
                tab.index = tab.index.str.strip()
                rows = [("Annualised average return", pct), ("Annualised volatility", pct),
                        ("Sharpe ratio", lambda x: f"{x:.2f}"), ("Maximum drawdown", pct),
                        ("Alpha vs 70/30 (annualised)", lambda x: pct(x, 2)),
                        ("t-stat of alpha vs 70/30", lambda x: "–" if pd.isna(x) else f"{x:.2f}")]
                html('<div class="row"><span></span><span style="font-size:.75rem;color:#64748B">Strategy · 70/30</span></div>'
                     + "".join(f'<div class="row"><span>{m}</span><b>{f(tab.loc[m, "Strategy"])} · '
                               f'<span style="color:#64748B">{f(tab.loc[m, "70/30"])}</span></b></div>' for m, f in rows))


# =============================================================================
# PAGE: METHOD & INTEGRITY
# =============================================================================
def page_method():
    page_header("DOCUMENTATION", "Method & integrity", "How every number is produced, and live checks that it is right")
    left, right = st.columns([1, 1.25], gap="medium")
    with left, card("checks"):
        n_ok = sum(R["checks"].values())
        head(f"Model integrity: {n_ok} of {len(R['checks'])} checks passed",
             "Re-run on every change of assumptions.")
        html("".join(f'<div class="check"><span class="{"ok" if v else "no"}">{"✓" if v else "✗"}</span>'
                     f'<span>{k}</span></div>' for k, v in R["checks"].items()))
        st.caption("The Colab notebook runs further checks, including a hand calculation of one year's return and "
                   "a comparison of SPY with published S&P 500 total returns.")
    with right, card("pipeline"):
        head("Model pipeline")
        steps = ["<b>Data</b>: daily adjusted ETF prices (Yahoo Finance; total returns incl. dividends) and FRED "
                 "series DTB3, NCBEILQ027S, GDP, all downloaded live through APIs.",
                 "<b>Signal</b>: each January, equity value ÷ GDP from the latest published quarter (Q3) vs the 75th "
                 "percentile of its last 20 years → "
                 "base or defensive.",
                 "<b>Portfolio</b>: buy target weights at the close of the first January trading day; weights drift "
                 "in between; costs charged on every trade.",
                 "<b>Measures</b>: daily simple returns; means × 252, volatility × √252; OLS alpha and beta "
                 "(beta not annualised); historical VaR.",
                 "<b>Same engine</b>: everything comes from strategy.py, identical to the notebook's engine."]
        html("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                     for i, x in enumerate(steps, 1)))
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, card("formulas"):
        head("Formulas (course formula sheet)")
        st.latex(r"SR=\frac{E(R-R_f)}{\sigma(R-R_f)}\qquad IR=\frac{E(R-R_b)}{\sigma(R-R_b)}")
        st.latex(r"\beta=\frac{cov(R^{ex}_t,R^{b,ex}_t)}{var(R^{b,ex}_t)}\qquad \alpha=E(R^{ex})-\beta\,E(R^{b,ex})")
        st.latex(r"DD_t=\frac{HWM_t-P_t}{HWM_t},\quad HWM_t=\max_{s\le t}P_s\qquad Calmar=\frac{CAGR}{\max_t DD_t}")
    with right, card("limits"):
        head("Limitations")
        html("".join(f'<div class="take">{x}</div>' for x in [
            "One 21-year history: past performance does not predict future results.",
            "FRED provides today's revised macro data, not the first-release figures investors saw.",
            "All ETFs still exist and were chosen today (survivorship and selection bias).",
            "Decisions are annual: the portfolio cannot react to a crash during the year (e.g. March 2020).",
            "Alpha t-statistics are below 2: no statistical proof of outperformance."]))
    st.write("")
    with card("about"):
        head("About")
        st.markdown(f"Source code: [{GITHUB_URL}]({GITHUB_URL}) · Educational project for 2270 Financial "
                    "Modelling, Nova SBE (Group BV) · Not investment advice.")


# =============================================================================
# NAVIGATION: the simple pages always; the analyst pages only in the analyst view
# =============================================================================
PG_START = st.Page(page_start, title="Start here", icon=":material/waving_hand:", url_path="start", default=True)
PG_MONEY = st.Page(page_money, title="Your money", icon=":material/savings:", url_path="money")
PG_HOW = st.Page(page_how, title="How it works", icon=":material/lightbulb:", url_path="how")
PG_DASH = st.Page(page_overview, title="Analyst dashboard", icon=":material/space_dashboard:", url_path="dashboard")
pages = {"Start here": [PG_START, PG_MONEY, PG_HOW]}
if pro:
    pages["Analyst view"] = [
        PG_DASH,
        st.Page(page_performance, title="Performance", icon=":material/monitoring:", url_path="performance"),
        st.Page(page_risk, title="Risk", icon=":material/shield:", url_path="risk"),
        st.Page(page_benchmark, title="Benchmark & attribution", icon=":material/compare_arrows:", url_path="benchmark"),
        st.Page(page_signal, title="Valuation signal", icon=":material/speed:", url_path="signal"),
        st.Page(page_portfolio, title="Portfolio", icon=":material/donut_large:", url_path="portfolio"),
        st.Page(page_lab, title="Scenario lab", icon=":material/science:", url_path="lab"),
        st.Page(page_method, title="Method & integrity", icon=":material/verified:", url_path="method"),
    ]
st.navigation(pages).run()
