"""
app.py -- Streamlit dashboard for the Group BV strategy (2270 Financial Modelling, Nova SBE)

Structure follows the Lecture 1 "Modelling overview" slide:
    variable assumptions (sidebar)  ->  engine (strategy.py)  ->  output (dashboard pages)
This file contains NO financial calculations: every number comes from strategy.py, the same
file the Colab notebook uses, so the app reproduces the notebook's numbers. This file only
arranges and explains them.

Run locally:  pip install -r requirements.txt  then  streamlit run app.py
"""

import altair as alt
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
DEFAULTS = {"sig": True, "tc": 10, "lag": 2, "win": 10, "period": (FIRST_YEAR, LAST_YEAR)}
GITHUB_URL = "https://github.com/MagnusMonstad/fm-strategy-app"

ETF_INFO = {
    "VTI": ("Vanguard Total Stock Market", "US equity core"),
    "IWF": ("iShares Russell 1000 Growth", "US large-cap growth"),
    "IWD": ("iShares Russell 1000 Value", "US large-cap value"),
    "EEM": ("iShares MSCI Emerging Markets", "Emerging-market equity"),
    "AGG": ("iShares Core US Aggregate Bond", "US investment-grade bonds"),
    "GLD": ("SPDR Gold Shares", "Gold"),
}

# one colour per portfolio and per ETF, used in every chart
P_STRAT, P_OFF, P_BENCH, P_SPY = "Strategy", "Signal off", "70/30 SPY/AGG", "100% SPY"
PORT_SCALE = alt.Scale(domain=[P_STRAT, P_OFF, P_BENCH, P_SPY],
                       range=["#2563EB", "#93C5FD", "#F59E0B", "#94A3B8"])
ETF_SCALE = alt.Scale(domain=list(BASE_W),
                      range=["#1E3A8A", "#3B82F6", "#93C5FD", "#10B981", "#F59E0B", "#EAB308"])

st.set_page_config(page_title="Group BV · Strategy dashboard", page_icon=":material/insights:",
                   layout="wide")

# =============================================================================
# STYLE: white cards on a light grey canvas (as in a fund-reporting dashboard)
# =============================================================================
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
[class*="st-key-card"] {background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 14px;
    padding: 1.1rem 1.25rem 1.2rem 1.25rem; box-shadow: 0 1px 2px rgba(16,24,40,.05);}
.card-title {font-size: 1.05rem; font-weight: 700; color: #0F172A; margin: 0 0 .15rem 0;}
.card-sub {font-size: .85rem; color: #64748B; margin: 0 0 .7rem 0; line-height: 1.4;}
.page-title {font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 0; line-height: 1.2;}
.page-sub {font-size: .92rem; color: #64748B; margin: .3rem 0 0 0;}
.ptable {width: 100%; border-collapse: collapse; font-size: .86rem;}
.ptable th {text-align: left; color: #64748B; font-weight: 600; font-size: .78rem; padding: .55rem .6rem;
    border-bottom: 1px solid #E3E8EF; background: #F8FAFC;}
.ptable td {padding: .5rem .6rem; border-bottom: 1px solid #F1F5F9; color: #0F172A; vertical-align: top;}
.ptable td.num {text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums;}
.ptable th.num {text-align: right;}
.ptable td.strat {font-weight: 700; background: #EFF6FF;}
.ptable td.mean {color: #64748B; font-size: .8rem; min-width: 260px;}
.ptable tr.grp td {background: #FFFFFF; color: #2563EB; font-weight: 800; font-size: .72rem;
    letter-spacing: .06em; padding-top: .9rem; border-bottom: 1px solid #E3E8EF;}
.effect {display: flex; justify-content: space-between; align-items: center; margin: .45rem 0;
    font-size: .9rem; color: #334155;}
.badge {display: inline-block; padding: .25rem .7rem; border-radius: 999px; font-size: .78rem;
    font-weight: 700; letter-spacing: .02em;}
.badge-green {background: #DCFCE7; color: #166534;}
.badge-amber {background: #FEF3C7; color: #92400E;}
.badge-blue {background: #DBEAFE; color: #1E40AF;}
.badge-grey {background: #F1F5F9; color: #475569;}
.kpi {background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 14px; padding: 1rem 1.1rem;
    box-shadow: 0 1px 2px rgba(16,24,40,.05); height: 100%;}
.kpi-top {display: flex; justify-content: space-between; align-items: flex-start;}
.kpi-label {font-size: .86rem; font-weight: 600; color: #334155;}
.kpi-icon {width: 34px; height: 34px; border-radius: 9px; background: #EFF6FF; display: flex;
    align-items: center; justify-content: center;}
.kpi-value {font-size: 1.9rem; font-weight: 800; color: #0F172A; margin: .35rem 0 .2rem 0;}
.kpi-note {font-size: .78rem; color: #64748B; margin-top: .45rem; line-height: 1.3;}
.chip {display: inline-block; padding: .12rem .5rem; border-radius: 6px; font-size: .76rem;
    font-weight: 700;}
.chip-good {background: #DCFCE7; color: #166534;}
.chip-bad {background: #FEE2E2; color: #991B1B;}
.chip-neutral {background: #F1F5F9; color: #475569;}
.alloc-row {margin: .55rem 0;}
.alloc-head {display: flex; justify-content: space-between; font-size: .85rem; color: #0F172A;}
.alloc-head span:first-child {font-weight: 600;}
.alloc-desc {font-size: .74rem; color: #64748B;}
.alloc-bar {height: 7px; background: #EEF2F7; border-radius: 99px; margin-top: .25rem;}
.alloc-fill {height: 7px; border-radius: 99px;}
.step {display: flex; gap: .7rem; margin: .45rem 0; font-size: .88rem; color: #334155;}
.step-num {flex: 0 0 24px; height: 24px; border-radius: 99px; background: #2563EB; color: #FFF;
    font-weight: 700; font-size: .78rem; display: flex; align-items: center; justify-content: center;}
.takeaway {font-size: .9rem; color: #334155; margin: .35rem 0; line-height: 1.45;}
</style>
""", unsafe_allow_html=True)

ICONS = {  # small inline SVG icons for the KPI cards
    "trend": '<path d="M3 17l6-6 4 4 8-8M15 7h6v6"/>',
    "wave": '<path d="M2 12c2-6 4-6 6 0s4 6 6 0 4-6 6 0"/>',
    "scale": '<path d="M12 3v18M5 7h14M5 7l-3 6a3 3 0 006 0zM19 7l-3 6a3 3 0 006 0z"/>',
    "down": '<path d="M3 7l6 6 4-4 8 8M21 11v6h-6"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>',
    "gauge": '<path d="M4 15a8 8 0 1116 0M12 15l4-5"/>',
    "calendar": '<path d="M4 6h16v14H4zM4 10h16M9 3v4M15 3v4"/>',
    "coins": '<path d="M12 6c4 0 7-1 7-2s-3-2-7-2-7 1-7 2 3 2 7 2zM5 4v6c0 1 3 2 7 2s7-1 7-2V4M5 10v6c0 1 3 2 7 2s7-1 7-2v-6"/>',
}


def icon(name):
    return (f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def kpi(label, value, chip=None, chip_kind="neutral", note="", icon_name="trend"):
    chip_html = f'<span class="chip chip-{chip_kind}">{chip}</span>' if chip else ""
    st.markdown(f"""
    <div class="kpi"><div class="kpi-top"><div class="kpi-label">{label}</div>
    <div class="kpi-icon">{icon(icon_name)}</div></div>
    <div class="kpi-value">{value}</div>{chip_html}<div class="kpi-note">{note}</div></div>""",
                unsafe_allow_html=True)


def card(key):
    return st.container(key=f"card_{key}")


def card_head(title, sub=""):
    st.markdown(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def compare_chip(diff, fmt, higher_is_better=True, suffix=" vs 70/30"):
    """Coloured chip comparing the strategy with the 70/30 benchmark."""
    if abs(diff) < 1e-9:
        return fmt(diff) + suffix, "neutral"
    good = (diff > 0) == higher_is_better
    return fmt(diff) + suffix, "good" if good else "bad"


def pp(x):
    return f"{x * 100:+.1f} pp"


# =============================================================================
# DATA AND ENGINE (cached: downloaded once a day; recomputed only when inputs change)
# =============================================================================
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices (Yahoo Finance) and FRED data ...")
def load_data():
    tickers = list(dict.fromkeys(list(BASE_W) + list(BENCH_W)))
    prices = s.download_prices(tickers, START, END)
    ratio = s.valuation_ratio(s.download_fred("NCBEILQ027S"), s.download_fred("GDP"))
    dtb3 = s.download_fred("DTB3")
    return prices, ratio, dtb3


@st.cache_data(show_spinner="Running the backtest ...")
def compute(tc_bps, use_signal, pub_lag, window_years, first, last):
    prices, ratio, dtb3 = load_data()
    strat, held, regimes = s.run_strategy(prices, ratio, first, last, BASE_W, DEFENSIVE_W,
                                          tc_bps, use_signal, pub_lag, 4 * window_years)
    static, _, _ = s.run_strategy(prices, ratio, first, last, BASE_W, DEFENSIVE_W, tc_bps, False)
    bench = s.run_fixed_mix(prices, BENCH_W, first, last, tc_bps)
    spy = s.run_fixed_mix(prices, {"SPY": 1.0}, first, last, tc_bps)
    rf = s.daily_rf(dtb3, strat.index)
    ports = {P_STRAT: strat, P_OFF: static, P_BENCH: bench, P_SPY: spy}
    table = pd.DataFrame({n: s.performance_table(r, rf, spy["ret"], bench["ret"])
                          for n, r in ports.items()})
    growth = pd.DataFrame({n: s.growth_of_1(r) for n, r in ports.items()})
    years = pd.DataFrame({n: s.calendar_year_returns(r) for n, r in ports.items()})
    dd = pd.DataFrame({n: s.drawdown_series(growth[n]) for n in [P_STRAT, P_BENCH, P_SPY]})
    stress = s.stress_table(growth[[P_STRAT, P_BENCH, P_SPY]])
    trades = strat.loc[strat["turnover"] > 0, ["turnover", "cost"]]
    threshold = s.trailing_threshold(ratio, 4 * window_years)
    return dict(table=table, growth=growth, years=years, dd=dd, stress=stress, held=held,
                regimes=regimes, trades=trades, ratio=ratio, threshold=threshold,
                start=growth.index[0], end=growth.index[-1])


# =============================================================================
# SIDEBAR: navigation + the assumptions the user can change
# =============================================================================
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_assumptions():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


try:
    st.logo("assets/logo.svg", size="large")
except Exception:                                         # logo is decoration only
    pass

with st.sidebar:
    st.markdown("**ASSUMPTIONS**")
    use_signal = st.toggle("Use the valuation signal", key="sig",
                           help="Off = hold the base weights every year. Compare on/off to see "
                                "what the signal itself adds.")
    tc_bps = st.slider("Transaction cost (bps of traded value)", 0, 100, step=5, key="tc",
                       help="Charged on every buy and sell, for the strategy AND the benchmarks. "
                            "10 bps = 0.10%.")
    pub_lag = st.radio("Valuation data used in January", [2, 1], key="lag",
                       disabled=not use_signal,
                       format_func=lambda q: {2: "Q2 of previous year (safely published)",
                                              1: "Q3 of previous year (risky: may not be out yet)"}[q])
    window_years = st.select_slider("'Expensive' = above the median of the last … years",
                                    [5, 10, 15], key="win", disabled=not use_signal)
    first, last = st.slider("Sample period (calendar years)", FIRST_YEAR, LAST_YEAR, key="period")
    is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())
    st.button("Reset to prospectus base case", on_click=reset_assumptions,
              disabled=is_default, width="stretch", icon=":material/restart_alt:")

if last - first < 2:
    st.error("Please choose a sample of at least three calendar years.")
    st.stop()

try:
    R = compute(tc_bps, use_signal, pub_lag, window_years, first, last)
except Exception as err:                                  # data source temporarily down
    st.error(f"Could not load or compute the data ({err}). Please reload in a minute.")
    st.stop()

T = R["table"]
SAMPLE = f"{R['start']:%-d %b %Y} – {R['end']:%-d %b %Y}"


def page_header(title, subtitle):
    badge = ('<span class="badge badge-green">PROSPECTUS BASE CASE</span>' if is_default
             else '<span class="badge badge-amber">CUSTOM SCENARIO – differs from prospectus</span>')
    left, right = st.columns([3, 1.3], vertical_alignment="center")
    left.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
                  unsafe_allow_html=True)
    right.markdown(f'<div style="text-align:right">{badge}</div>', unsafe_allow_html=True)
    st.write("")


def white(chart):
    """Charts sit inside white cards: give them a white background and no outer frame."""
    return chart.configure(background="#FFFFFF").configure_view(strokeWidth=0)


def portfolio_line_chart(df, cols, log=False, fmt=".2f", height=340, y_title="Value of $1"):
    data = df[cols].reset_index(names="Date").melt("Date", var_name="Portfolio", value_name="v")
    scale = alt.Scale(type="log", domain=[df[cols].min().min() * .95, df[cols].max().max() * 1.05],
                      nice=False) if log else alt.Scale()
    dash = alt.condition(alt.datum.Portfolio == P_OFF, alt.value([5, 4]), alt.value([1, 0]))
    return alt.Chart(data).mark_line(strokeWidth=1.8).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("v:Q", title=y_title, scale=scale, axis=alt.Axis(format=fmt)),
        color=alt.Color("Portfolio:N", scale=PORT_SCALE,
                        legend=alt.Legend(orient="top", title=None, values=list(cols))),
        strokeDash=dash,
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Portfolio:N",
                 alt.Tooltip("v:Q", title=y_title, format=fmt)],
    ).properties(height=height)


# =============================================================================
# PAGE 1: OVERVIEW
# =============================================================================
def page_overview():
    page_header("Strategy overview",
                f"Growth + Value ETF portfolio with a valuation switch · backtest {SAMPLE} · "
                f"all figures net of {tc_bps} bps transaction costs")

    c = st.columns(4)
    with c[0]:
        chip = compare_chip(T.loc["Annualised average return", P_STRAT] - T.loc["Annualised average return", P_BENCH], pp)
        kpi("Annualised return", f"{T.loc['Annualised average return', P_STRAT]:.1%}", *chip,
            note="Average yearly return of the strategy.", icon_name="trend")
    with c[1]:
        chip = compare_chip(T.loc["Annualised volatility", P_STRAT] - T.loc["Annualised volatility", P_BENCH], pp, False)
        kpi("Volatility", f"{T.loc['Annualised volatility', P_STRAT]:.1%}", *chip,
            note="Typical size of yearly ups and downs. Lower = smoother ride.", icon_name="wave")
    with c[2]:
        chip = compare_chip(T.loc["Sharpe ratio", P_STRAT] - T.loc["Sharpe ratio", P_BENCH], lambda d: f"{d:+.2f}")
        kpi("Sharpe ratio", f"{T.loc['Sharpe ratio', P_STRAT]:.2f}", *chip,
            note="Return above T-bills per unit of risk. Higher = better.", icon_name="scale")
    with c[3]:
        chip = compare_chip(T.loc["Maximum drawdown", P_STRAT] - T.loc["Maximum drawdown", P_BENCH], pp, False)
        kpi("Worst fall (max drawdown)", f"−{T.loc['Maximum drawdown', P_STRAT]:.1%}", *chip,
            note="Largest drop from a previous peak. Smaller = less painful.", icon_name="down")
    st.write("")

    left, right = st.columns([2.15, 1], gap="medium")
    with left:
        overview_left()
    with right:
        overview_right()


def overview_left():
    with card("growth"):
        card_head("Growth of $1",
                  f"What $1 invested on {R['start']:%-d %b %Y} would be worth over time, after costs. "
                  "Log scale: equal percentage moves look equally large.")
        st.altair_chart(white(portfolio_line_chart(R["growth"], [P_STRAT, P_BENCH, P_SPY], log=True)),
                        width="stretch")
        g = R["growth"].iloc[-1]
        st.caption(f"Final value of $1: **Strategy {g[P_STRAT]:.2f}** · 70/30 {g[P_BENCH]:.2f} · "
                   f"100% SPY {g[P_SPY]:.2f}")
    st.write("")
    with card("takeaways"):
        overview_takeaways()


def overview_right():
    with card("alloc"):
        regime = R["regimes"].loc[last, "regime"] if use_signal else "base"
        weights = DEFENSIVE_W if regime == "defensive" else BASE_W
        badge = "badge-amber" if regime == "defensive" else "badge-blue"
        card_head(f"Allocation in {last}",
                  "Target weights set on the first trading day of January.")
        st.markdown(f'<span class="badge {badge}">{regime.upper()} REGIME</span>', unsafe_allow_html=True)
        if use_signal:
            r = R["regimes"].loc[last]
            st.markdown(f'<div class="card-sub" style="margin-top:.6rem">Valuation ({r["quarter_used"]}) '
                        f'was <b>{r["ratio"]:.2f}</b> vs a threshold of <b>{r["threshold"]:.2f}</b> '
                        f'→ US equities looked {"expensive" if regime == "defensive" else "not expensive"}.</div>',
                        unsafe_allow_html=True)
        rows = ""
        for t, w in weights.items():
            color = ETF_SCALE.range[list(BASE_W).index(t)]
            rows += (f'<div class="alloc-row"><div class="alloc-head"><span>{t}</span><span>{w:.0%}</span></div>'
                     f'<div class="alloc-desc">{ETF_INFO[t][1]}</div><div class="alloc-bar">'
                     f'<div class="alloc-fill" style="width:{w * 250:.0f}%;background:{color}"></div></div></div>')
        st.markdown(rows, unsafe_allow_html=True)
    st.write("")
    with card("howto"):
        overview_howto()


def overview_takeaways():
    card_head("Key takeaways", "What the backtest says, in plain words.")
    a = T.loc["Alpha vs 70/30 (annualised)", P_STRAT]
    t = T.loc["  t-stat of alpha vs 70/30", P_STRAT]
    lines = [
        f"<b>Growth:</b> $1 grew to <b>${T.loc['Final value of 1', P_STRAT]:.2f}</b> "
        f"({T.loc['Compound annual growth rate', P_STRAT]:.1%} a year), compared with "
        f"${T.loc['Final value of 1', P_BENCH]:.2f} for a simple 70/30 portfolio and "
        f"${T.loc['Final value of 1', P_SPY]:.2f} for 100% US stocks.",
        f"<b>Risk:</b> the worst fall was {T.loc['Maximum drawdown', P_STRAT]:.0%}, against "
        f"{T.loc['Maximum drawdown', P_BENCH]:.0%} for 70/30 and {T.loc['Maximum drawdown', P_SPY]:.0%} "
        f"for US stocks. Risk-adjusted (Sharpe) it scores {T.loc['Sharpe ratio', P_STRAT]:.2f} vs "
        f"{T.loc['Sharpe ratio', P_BENCH]:.2f}.",
        f"<b>Skill or luck?</b> Alpha versus 70/30 is {a:+.2%} a year with a t-statistic of {t:.2f}: "
        + ("strong enough to be distinguishable from luck." if abs(t) >= 2 else
           "too small to be distinguished from luck over this period. The fair claim is a "
           "similar risk-adjusted return with a smoother ride, not outperformance."),
    ]
    if use_signal:
        n_def = (R["regimes"]["regime"] == "defensive").sum()
        d_ret = T.loc["Annualised average return", P_STRAT] - T.loc["Annualised average return", P_OFF]
        d_vol = T.loc["Annualised volatility", P_STRAT] - T.loc["Annualised volatility", P_OFF]
        lines.append(f"<b>The valuation switch</b> was defensive in {n_def} of {len(R['regimes'])} "
                     f"years. Compared with always holding the base weights it changed return by "
                     f"{pp(d_ret)} and volatility by {pp(d_vol)} a year.")
    st.markdown("".join(f'<p class="takeaway">• {x}</p>' for x in lines), unsafe_allow_html=True)


def overview_howto():
    card_head("How to use this dashboard")
    steps = ["Change an assumption in the left panel: costs, the signal, or the period.",
             "Every page updates instantly. The badge at the top shows whether you are "
             "looking at the prospectus base case.",
             "Use the pages on the left to dig into performance, risk, the valuation "
             "signal and the holdings."]
    st.markdown("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                        for i, x in enumerate(steps, 1)), unsafe_allow_html=True)


# =============================================================================
# PAGE 2: PERFORMANCE
# =============================================================================
MEANING = {
    "Annualised average return": "Average yearly return (mean daily return × 252).",
    "Annualised volatility": "Typical yearly swing (daily st. dev. × √252). About 2 years in 3 land within ± this.",
    "Sharpe ratio": "Return above T-bills per unit of total risk. Higher = better reward for the risk.",
    "Beta vs SPY (market)": "If US stocks move 10%, the portfolio tends to move beta × 10%. Not annualised.",
    "Alpha vs SPY (annualised)": "Return not explained by exposure to the US stock market.",
    "t-stat of alpha vs SPY": "Below 2 (in absolute value): alpha cannot be told apart from luck.",
    "Beta vs 70/30 benchmark": "Close to 1 = about the same market risk as the simple 70/30 portfolio.",
    "Alpha vs 70/30 (annualised)": "Return beyond what the 70/30 exposure explains.",
    "t-stat of alpha vs 70/30": "Below 2 (in absolute value): alpha cannot be told apart from luck.",
    "Tracking error vs 70/30": "How much yearly returns typically differ from 70/30.",
    "Information ratio vs 70/30": "Average outperformance of 70/30 per unit of tracking error.",
    "Compound annual growth rate": "The rate the money actually compounded at, year after year.",
    "Maximum drawdown": "Worst fall from a previous peak: the loss an investor actually lives through.",
    "Average annual turnover": "Share of the portfolio traded per year at rebalancing (excl. initial purchase).",
    "Cost drag per year": "Transaction costs per year as % of the portfolio (incl. initial purchase).",
    "Final value of 1": "What $1 invested at the start was worth at the end.",
}


GROUPS = {
    "Return": ["Annualised average return", "Compound annual growth rate", "Final value of 1"],
    "Risk": ["Annualised volatility", "Maximum drawdown"],
    "Risk-adjusted return": ["Sharpe ratio"],
    "Versus the US stock market (SPY)": ["Beta vs SPY (market)", "Alpha vs SPY (annualised)",
                                         "t-stat of alpha vs SPY"],
    "Versus the 70/30 benchmark": ["Beta vs 70/30 benchmark", "Alpha vs 70/30 (annualised)",
                                   "t-stat of alpha vs 70/30", "Tracking error vs 70/30",
                                   "Information ratio vs 70/30"],
    "Implementation": ["Average annual turnover", "Cost drag per year"],
}


def page_performance():
    page_header("Performance", f"All measures the prospectus reports · {SAMPLE} · net of costs")
    with card("perf_table"):
        card_head("Performance measures",
                  "Strategy compared with the same portfolio without the signal, the 70/30 benchmark "
                  "and 100% US stocks. The last column explains each measure.")
        shown = s.format_table(T)
        shown.index = shown.index.str.strip()
        cols = [P_STRAT, P_OFF, P_BENCH, P_SPY]
        html = ('<table class="ptable"><tr><th>Measure</th>' + "".join(f'<th class="num">{c}</th>' for c in cols)
                + '<th>What it means</th></tr>')
        for group, measures in GROUPS.items():
            html += f'<tr class="grp"><td colspan="{len(cols) + 2}">{group.upper()}</td></tr>'
            for m in measures:
                html += f"<tr><td>{m}</td>" + "".join(
                    f'<td class="num{" strat" if c == P_STRAT else ""}">{shown.loc[m, c]}</td>' for c in cols)
                html += f'<td class="mean">{MEANING[m]}</td></tr>'
        st.markdown(html + "</table>", unsafe_allow_html=True)
        st.caption("Daily returns 2005-2025. Risk-free rate: 3-month T-bill (FRED DTB3). Alphas and "
                   "betas from regressions of daily excess returns. Information ratio = annualised "
                   "mean ÷ volatility of the return difference to 70/30.")
    st.write("")
    with card("years"):
        card_head("Calendar-year returns",
                  "How each year went. A long-term investor must accept years in which the strategy "
                  "lags a simple portfolio.")
        y = R["years"][[P_STRAT, P_BENCH, P_SPY]].reset_index(names="Year").melt(
            "Year", var_name="Portfolio", value_name="Return")
        bars = alt.Chart(y).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Portfolio:N", sort=[P_STRAT, P_BENCH, P_SPY]),
            y=alt.Y("Return:Q", axis=alt.Axis(format="%"), title="Return in the year"),
            color=alt.Color("Portfolio:N", scale=PORT_SCALE,
                            legend=alt.Legend(orient="top", title=None, values=[P_STRAT, P_BENCH, P_SPY])),
            tooltip=["Year:O", "Portfolio:N", alt.Tooltip("Return:Q", format=".1%")],
        ).properties(height=330)
        st.altair_chart(white(bars), width="stretch")
        beat = (R["years"][P_STRAT] > R["years"][P_BENCH]).sum()
        st.caption(f"The strategy beat 70/30 in {beat} of {len(R['years'])} calendar years.")


# =============================================================================
# PAGE 3: RISK
# =============================================================================
def page_risk():
    page_header("Risk", "How deep and how long the losses were, and how the portfolio behaved in crises")
    c = st.columns(3)
    worst_year = R["years"][P_STRAT].idxmin()
    with c[0]:
        kpi("Worst fall from a peak", f"−{T.loc['Maximum drawdown', P_STRAT]:.1%}",
            f"70/30: −{T.loc['Maximum drawdown', P_BENCH]:.1%} · SPY: −{T.loc['Maximum drawdown', P_SPY]:.1%}",
            note="Largest peak-to-trough loss over the whole period.", icon_name="down")
    with c[1]:
        kpi("Worst calendar year", f"{R['years'].loc[worst_year, P_STRAT]:.1%}",
            f"in {worst_year} · 70/30: {R['years'].loc[worst_year, P_BENCH]:.1%}",
            note="The single worst January-to-December result.", icon_name="calendar")
    with c[2]:
        kpi("Beta vs US stock market", f"{T.loc['Beta vs SPY (market)', P_STRAT]:.2f}",
            f"70/30: {T.loc['Beta vs SPY (market)', P_BENCH]:.2f}",
            note="If US stocks fall 10%, the strategy tends to fall about "
                 f"{10 * T.loc['Beta vs SPY (market)', P_STRAT]:.1f}%.", icon_name="shield")
    st.write("")
    with card("dd"):
        card_head("Drawdown: distance below the previous peak",
                  "0% = at a new high. The deeper and wider a dip, the more painful it was to hold on.")
        dd = -R["dd"]
        st.altair_chart(white(portfolio_line_chart(dd, list(dd.columns), fmt=".0%", height=300,
                                             y_title="Below previous peak")), width="stretch")
    st.write("")
    with card("stress"):
        card_head("Crisis test", "Return from the US market's peak to its trough in the three big "
                  "sell-offs of the sample (only episodes inside the chosen period are shown).")
        if R["stress"].empty:
            st.info("No stress episode falls inside the chosen sample period.")
        else:
            st.dataframe(R["stress"].map(lambda v: f"{v:.1%}").rename_axis("Episode").reset_index(),
                         hide_index=True, width="stretch")
            st.caption("Bonds and gold cushioned 2008 and 2020. In 2022 stocks and bonds fell together "
                       "because of rising inflation, so diversification helped much less.")


# =============================================================================
# PAGE 4: VALUATION SIGNAL
# =============================================================================
def page_signal():
    page_header("Valuation signal", "When does the portfolio turn defensive, and did it help?")
    left, right = st.columns([1, 2.1], gap="medium")
    with left, card("how"):
        card_head("How the switch works")
        steps = ["Every January, take the market value of US corporate equity divided by GDP "
                 "(a 'Buffett indicator').",
                 f"Use the value from <b>{'Q2' if pub_lag == 2 else 'Q3'} of the previous year</b>, "
                 "data that had actually been published by then. No look-ahead.",
                 f"Compare it with its median over the last <b>{window_years} years</b>.",
                 "Above the median → <b>defensive</b>: 5 points from stocks to bonds and from growth "
                 "to value. Otherwise → <b>base</b> weights."]
        st.markdown("".join(f'<div class="step"><div class="step-num">{i}</div><div>{x}</div></div>'
                            for i, x in enumerate(steps, 1)), unsafe_allow_html=True)
    with right, card("val_chart"):
        card_head("Valuation ratio and the 'expensive' threshold",
                  "Shaded years = defensive regime. Dots = the value used for each January decision.")
        if not use_signal:
            st.info("The valuation signal is switched off in the left panel: the strategy holds the "
                    "base weights every year.")
        else:
            ratio = R["ratio"].loc["1995":f"{last}-10-01"].rename("Valuation ratio")
            thr = R["threshold"].loc["1995":f"{last}-10-01"].rename("Threshold")
            lines = pd.concat([ratio, thr], axis=1).reset_index(names="Date").melt(
                "Date", var_name="Series", value_name="v")
            reg = R["regimes"].reset_index()
            reg["from"] = pd.to_datetime(reg["year"].astype(str) + "-01-01")
            reg["to"] = pd.to_datetime((reg["year"] + 1).astype(str) + "-01-01")
            shade = alt.Chart(reg[reg.regime == "defensive"]).mark_rect(opacity=.13, color="#F59E0B").encode(
                x="from:T", x2="to:T")
            line = alt.Chart(lines).mark_line(strokeWidth=1.8).encode(
                x=alt.X("Date:T", title=None), y=alt.Y("v:Q", title="Equity value / GDP", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Valuation ratio", "Threshold"],
                                                            range=["#1E3A8A", "#F59E0B"]),
                                legend=alt.Legend(orient="top", title=None)),
                strokeDash=alt.condition(alt.datum.Series == "Threshold", alt.value([5, 4]), alt.value([1, 0])))
            dots = alt.Chart(reg).mark_circle(size=40, color="#0F172A").encode(
                x="from:T", y="ratio:Q",
                tooltip=[alt.Tooltip("year:O", title="Decision for"), alt.Tooltip("quarter_used:N", title="Data used"),
                         alt.Tooltip("ratio:Q", format=".2f"), alt.Tooltip("threshold:Q", format=".2f"),
                         "regime:N"])
            st.altair_chart(white((shade + line + dots).properties(height=330)), width="stretch")
    if not use_signal:
        return
    st.write("")
    left, right = st.columns([1, 2.1], gap="medium")
    with left, card("effect"):
        card_head("What did the signal add?", "Strategy minus the same portfolio with the signal off.")
        d = lambda m: T.loc[m, P_STRAT] - T.loc[m, P_OFF]
        rows = [("Return per year", d("Annualised average return"), pp, True),
                ("Volatility", d("Annualised volatility"), pp, False),
                ("Sharpe ratio", d("Sharpe ratio"), lambda x: f"{x:+.3f}", True),
                ("Worst fall (max drawdown)", d("Maximum drawdown"), pp, False)]
        html = ""
        for label, diff, fmt, higher_better in rows:
            text, kind = compare_chip(diff, fmt, higher_better, suffix="")
            html += f'<div class="effect"><span>{label}</span><span class="chip chip-{kind}">{text}</span></div>'
        st.markdown(html, unsafe_allow_html=True)
        n_def = (R["regimes"]["regime"] == "defensive").sum()
        st.caption(f"Defensive in {n_def} of {len(R['regimes'])} years. Valuation predicts long-run "
                   "returns only weakly and is a poor one-year timing tool: markets kept rising for "
                   "years while they looked expensive.")
    with right, card("regime_table"):
        card_head("Decision log", "Every January decision with the data available at the time.")
        reg = R["regimes"].copy()
        reg.columns = ["Data used", "Ratio", f"Threshold ({window_years}-yr median)", "Regime"]
        st.dataframe(reg.rename_axis("Year").reset_index(), hide_index=True, width="stretch",
                     height=min(35 * len(reg) + 38, 420),
                     column_config={"Ratio": st.column_config.NumberColumn(format="%.2f"),
                                    f"Threshold ({window_years}-yr median)": st.column_config.NumberColumn(format="%.2f")})


# =============================================================================
# PAGE 5: PORTFOLIO
# =============================================================================
def page_portfolio():
    page_header("Portfolio", "What the portfolio holds, how weights drift, and every trade made")
    left, right = st.columns([1, 1.6], gap="medium")
    with left, card("targets"):
        card_head("Target weights per regime", "Reset on the first trading day of each January.")
        html = ""
        for t, (fund, role) in ETF_INFO.items():
            color = ETF_SCALE.range[list(BASE_W).index(t)]
            html += (f'<div class="alloc-row"><div class="alloc-head"><span>{t} · {role}</span>'
                     f'<span>{BASE_W[t]:.0%} → {DEFENSIVE_W[t]:.0%}</span></div>'
                     f'<div class="alloc-desc">{fund}</div>'
                     f'<div class="alloc-bar" title="Base"><div class="alloc-fill" style="width:{BASE_W[t] * 250:.0f}%;'
                     f'background:{color}"></div></div>'
                     f'<div class="alloc-bar" title="Defensive"><div class="alloc-fill" style="width:'
                     f'{DEFENSIVE_W[t] * 250:.0f}%;background:{color};opacity:.45"></div></div></div>')
        st.markdown('<div class="card-sub">Upper bar = <b>base</b>, lower (lighter) bar = <b>defensive</b>.</div>'
                    + html, unsafe_allow_html=True)
        st.caption("Base: 70% equity / 20% bonds / 10% gold, with equal growth and value sleeves. "
                   "Defensive: 65 / 25 / 10, tilted from growth to value.")
    with right, card("weights"):
        card_head("Weights over time", "Month-end weights: they drift with prices during the year and "
                  "are reset every January.")
        w = R["held"].resample("ME").last().reset_index(names="Date").melt(
            "Date", var_name="ETF", value_name="Weight")
        w["order"] = w["ETF"].map({e: i for i, e in enumerate(BASE_W)})
        area = alt.Chart(w).mark_area().encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Weight:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("ETF:N", scale=ETF_SCALE, legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("order:Q"),
            tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "ETF:N", alt.Tooltip("Weight:Q", format=".1%")],
        ).properties(height=300)
        st.altair_chart(white(area), width="stretch")
    st.write("")
    with card("trades"):
        card_head("Every trade the strategy made",
                  f"Turnover = share of the portfolio bought and sold. Cost = turnover × {tc_bps} bps.")
        tr = R["trades"].copy()
        regime_of = (lambda y: R["regimes"].loc[y, "regime"]) if use_signal else (lambda y: "base")
        log = pd.DataFrame({
            "Date": [f"{d:%Y-%m-%d}" for d in tr.index],
            "Regime": [regime_of(d.year) for d in tr.index],
            "Turnover (% of portfolio)": 100 * tr["turnover"].values,
            "Cost (% of portfolio)": 100 * tr["cost"].values,
        })
        log.loc[0, "Date"] = f"{R['start']:%Y-%m-%d} · initial purchase"
        log.loc[0, "Regime"] = regime_of(R["start"].year)
        st.dataframe(log, hide_index=True, width="stretch", height=min(35 * len(log) + 38, 420),
                     column_config={"Turnover (% of portfolio)": st.column_config.NumberColumn(format="%.1f%%"),
                                    "Cost (% of portfolio)": st.column_config.NumberColumn(format="%.3f%%")})
        st.caption(f"Average yearly turnover {T.loc['Average annual turnover', P_STRAT]:.1%} → costs barely "
                   f"matter ({T.loc['Cost drag per year', P_STRAT]:.3%} a year). One trade per year keeps the "
                   "strategy cheap and simple for a retail investor.")


# =============================================================================
# PAGE 6: METHOD AND DATA
# =============================================================================
def page_method():
    page_header("Method & data", "How every number on this dashboard is calculated")
    left, right = st.columns(2, gap="medium")
    with left, card("data"):
        card_head("Data (downloaded live through APIs)")
        st.markdown(
            "- **ETF prices:** Yahoo Finance (`yfinance`), daily adjusted close, so returns include "
            "dividends (total return). Expense ratios are already in the prices.\n"
            "- **Risk-free rate:** FRED `DTB3`, 3-month T-bill, as DTB3/100/252 per day.\n"
            "- **Valuation:** FRED `NCBEILQ027S` (market value of US corporate equity, $ millions) "
            "÷ FRED `GDP` ($ billions), quarterly.\n"
            f"- **Sample:** {SAMPLE} (prospectus: 3 Jan 2005 – 31 Dec 2025).")
    with right, card("conv"):
        card_head("Conventions")
        st.markdown(
            "- Daily simple returns. Means × 252, volatility × √252. **Beta is not annualised.**\n"
            "- Rebalancing on the first trading day of January at the close. Weights drift in between.\n"
            "- Costs on every buy and sell, for the strategy and the benchmarks, including the first purchase.\n"
            "- Benchmarks: 70% SPY / 30% AGG rebalanced every January, and 100% SPY.")
    st.write("")
    left, right = st.columns(2, gap="medium")
    with left, card("formulas"):
        card_head("Formulas (course formula sheet)")
        st.latex(r"SR=\frac{E(R-R_f)}{\sigma(R-R_f)}\qquad IR=\frac{E(R-R_b)}{\sigma(R-R_b)}")
        st.latex(r"\beta=\frac{cov(R^{ex}_t,R^{b,ex}_t)}{var(R^{b,ex}_t)}\qquad "
                 r"\alpha=E(R^{ex})-\beta\,E(R^{b,ex})")
        st.latex(r"DD_t=\frac{HWM_t-P_t}{HWM_t},\quad HWM_t=\max_{s\le t}P_s")
    with right, card("limits"):
        card_head("Limitations")
        st.markdown(
            "- Past performance does not predict future results. One 21-year sample.\n"
            "- FRED provides today's revised macro data, not the first-release figures.\n"
            "- All ETFs still exist and were chosen today (survivorship and selection bias).\n"
            "- Annual decisions cannot react to crashes during the year (e.g. March 2020).\n"
            "- Alpha t-statistics are below 2: no proof of outperformance.")
    st.write("")
    with card("links"):
        card_head("Source code and project")
        st.markdown(f"Source code: [{GITHUB_URL}]({GITHUB_URL}). All calculations are in `strategy.py`, "
                    "the same file the Colab notebook runs, so the app reproduces the notebook's numbers. "
                    "Educational project for 2270 Financial Modelling, Nova SBE (Group BV). "
                    "Not investment advice.")


# =============================================================================
# NAVIGATION
# =============================================================================
pages = {
    "Dashboard": [
        st.Page(page_overview, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
        st.Page(page_performance, title="Performance", icon=":material/monitoring:", url_path="performance"),
        st.Page(page_risk, title="Risk", icon=":material/shield:", url_path="risk"),
        st.Page(page_signal, title="Valuation signal", icon=":material/speed:", url_path="signal"),
        st.Page(page_portfolio, title="Portfolio", icon=":material/pie_chart:", url_path="portfolio"),
    ],
    "About": [
        st.Page(page_method, title="Method & data", icon=":material/description:", url_path="method"),
    ],
}
st.navigation(pages).run()
