"""Streamlit app: trend-filtered five-ETF portfolio against its two benchmarks.

All calculations come from strategy.py, whose functions are copied verbatim
from the course notebook FM_trend_filtered_backtest.ipynb.
Run locally with:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as s

st.set_page_config(page_title="Trend-filtered 5-ETF portfolio", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
COLORS = {s.STRAT: "#1f4e79", s.BENCH1: "#c0504d", s.BENCH2: "#9b9b9b"}
NOTEBOOK_DEFAULTS = (s.SMA_MONTHS, s.COST_BPS)   # 10 months, 10 bp


# ---------------------------------------------------------------- data
@st.cache_data(ttl="12h", show_spinner="Downloading prices from Yahoo Finance and T-bill rates from FRED...")
def load_data():
    """Live download first (with the notebook's retries); snapshot only if it fails."""
    source, notes = "live", []
    try:
        prices = s.download_prices(s.TICKERS, s.DATA_START, s.EVAL_END)
        window = prices.loc[s.EVAL_START:s.EVAL_END]
        if window.isna().any().any() or prices.index[-1] < pd.Timestamp("2026-10-30"):
            raise RuntimeError("the download is incomplete (missing prices)")
    except Exception as e:
        notes.append(f"Yahoo Finance download failed ({e}).")
        prices = pd.read_csv(DATA_DIR / "prices_snapshot.csv", index_col=0, parse_dates=True)[s.TICKERS]
        source = "snapshot"
    try:
        tb3ms = s.download_fred("TB3MS")
    except Exception as e:
        notes.append(f"FRED download failed ({e}).")
        tb3ms = pd.read_csv(DATA_DIR / "tb3ms_snapshot.csv", index_col=0, parse_dates=True)["TB3MS"]
        source = "snapshot"
    return prices, tb3ms, source, notes


@st.cache_data(show_spinner="Running the backtest...")
def backtest(sma_months, cost_bps, _prices, _tb3ms, data_source):
    # data_source is part of the cache key, so live and snapshot results never mix
    return s.run_all(_prices, _tb3ms, sma_months, cost_bps)


# ---------------------------------------------------------------- inputs
st.title("Trend-filtered five-ETF portfolio")
st.caption("2270 Financial Modeling, Nova SBE: group assignment app. "
           "SPY, EFA, IEF, GLD and VNQ at 20% each; at each month-end close, an ETF at or below its "
           "moving average has its 20% slice moved to T-bills (BIL). Trades execute at the next "
           "trading day's close. June 2007 to October 2026.")

st.session_state.setdefault("sma", s.SMA_MONTHS)
st.session_state.setdefault("cost", s.COST_BPS)


def reset_defaults():
    st.session_state["sma"] = s.SMA_MONTHS
    st.session_state["cost"] = s.COST_BPS


with st.sidebar:
    st.header("Assumptions")
    sma_months = st.slider("Moving-average length (months)", min_value=6, max_value=12, step=1, key="sma",
                           help="Number of month-end closes in the simple moving average, "
                                "including the current one. Notebook default: 10.")
    cost_bps = st.select_slider("Trading cost (bp per dollar bought or sold)",
                                options=[0, 5, 10, 15, 20, 25, 30, 40, 50], key="cost",
                                help="Charged on every dollar traded, BIL included, measured from "
                                     "the drifted weights. Applied equally to both benchmarks. "
                                     "Notebook default: 10 bp.")
    st.button("Reset to notebook defaults", on_click=reset_defaults)
    st.markdown("---")
    st.markdown("Everything else (ETFs, dates, timing, start in cash, monthly rebalancing) is fixed "
                "as in the notebook. These are the same two assumptions as notebook Table 7.")

prices, tb3ms, source, notes = load_data()
if source == "snapshot":
    st.warning("**Using the stored data snapshot** (data/ folder of the repository, downloaded "
               "1 December 2026), because the live download failed. " + " ".join(notes) +
               " Results may differ from a live download by small Yahoo price revisions.")

res = backtest(sma_months, cost_bps, prices, tb3ms, source)
R, perf, rel, values = res["returns"], res["perf"], res["rel"], res["values"]

is_default = (sma_months, cost_bps) == NOTEBOOK_DEFAULTS
st.info(f"**Current settings:** {sma_months}-month moving average, {cost_bps} bp trading cost. "
        + ("These are the notebook defaults, so the results below reproduce notebook Tables 1 and 3 "
           "(prospectus Table 3)." if is_default else
           "The notebook defaults are 10 months and 10 bp, which reproduce notebook Tables 1 and 3; "
           "this setting can be checked against notebook Table 7.")
        + f" Data: {'live download' if source == 'live' else 'stored snapshot'}, "
          f"{R.index[0]:%b %Y} to {R.index[-1]:%b %Y} ({len(R)} months).")

# ---------------------------------------------------------------- headline numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Strategy CAGR", f"{perf.loc['CAGR', s.STRAT]:.2%}",
          f"{perf.loc['CAGR', s.STRAT] - perf.loc['CAGR', s.BENCH1]:+.2%} vs unfiltered", delta_color="off", delta_arrow="off")
c2.metric("Strategy max drawdown", f"{perf.loc['Maximum drawdown', s.STRAT]:.2%}",
          f"unfiltered {perf.loc['Maximum drawdown', s.BENCH1]:.2%}", delta_color="off", delta_arrow="off")
c3.metric("Strategy Sharpe ratio", f"{perf.loc['Sharpe ratio', s.STRAT]:.2f}",
          f"60/40 {perf.loc['Sharpe ratio', s.BENCH2]:.2f}", delta_color="off", delta_arrow="off")
c4.metric("Growth of $1 (strategy)", f"{perf.loc['Growth of $1', s.STRAT]:.2f}",
          f"unfiltered {perf.loc['Growth of $1', s.BENCH1]:.2f}", delta_color="off", delta_arrow="off")

# ---------------------------------------------------------------- charts
cum = (1 + R).cumprod()
cum = pd.concat([pd.DataFrame({n: [1.0] for n in s.NAMES}, index=[res["first_signal_day"]]), cum])

left, right = st.columns(2)
with left:
    fig = go.Figure()
    for n in s.NAMES:
        fig.add_trace(go.Scatter(x=cum.index, y=cum[n], name=s.SHORT[n],
                                 line=dict(color=COLORS[n], width=2.4 if n == s.STRAT else 1.5),
                                 hovertemplate="%{x|%b %Y}: %{y:.2f}"))
    st.markdown(f"**Growth of \\$1 after {cost_bps} bp costs** (month-end values, all start at 1)")
    fig.update_layout(yaxis_title="Value of $1", height=420, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch")
with right:
    fig = go.Figure()
    for n in s.NAMES:
        dd = s.drawdown_stats(values[n])["dd_series"] * 100
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=s.SHORT[n],
                                 line=dict(color=COLORS[n], width=1.8 if n == s.STRAT else 1.1),
                                 hovertemplate="%{x|%d %b %Y}: %{y:.1f}%"))
    st.markdown("**Drawdown from previous peak** (%, daily values)")
    fig.update_layout(yaxis_title="Drawdown (%)", height=420, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- table (layout of prospectus Table 3)
cols = [s.STRAT, s.BENCH1, s.BENCH2]
hdr = ["Trend strategy", "Unfiltered 5-ETF", "60/40 SPY/IEF"]
r1, r2 = rel.columns
rows = [
    ("Annualised average return", [f"{perf.loc['Annualised average return', c]:.2%}" for c in cols]),
    ("Annualised volatility", [f"{perf.loc['Annualised volatility', c]:.2%}" for c in cols]),
    ("Sharpe ratio", [f"{perf.loc['Sharpe ratio', c]:.2f}" for c in cols]),
    ("CAGR", [f"{perf.loc['CAGR', c]:.2%}" for c in cols]),
    ("Growth of $1", [f"{perf.loc['Growth of $1', c]:.2f}" for c in cols]),
    ("Maximum drawdown (daily values)", [f"{perf.loc['Maximum drawdown', c]:.2%}" for c in cols]),
    ("Longest time below previous peak (months)", [f"{perf.loc['Longest drawdown (months)', c]:.0f}" for c in cols]),
    ("Strategy measured against the benchmark in each column (not applicable to the strategy itself)", ["", "", ""]),
    ("Alpha, annualised (t-statistic)", ["–",
        f"{rel.loc['Alpha (annualised)', r1]:.2%} ({rel.loc['Alpha t-stat', r1]:.2f})",
        f"{rel.loc['Alpha (annualised)', r2]:.2%} ({rel.loc['Alpha t-stat', r2]:.2f})"]),
    ("Beta, not annualised", ["–", f"{rel.loc['Beta (not annualised)', r1]:.2f}", f"{rel.loc['Beta (not annualised)', r2]:.2f}"]),
    ("Active return, annualised", ["–", f"{rel.loc['Active return (annualised)', r1]:.2%}", f"{rel.loc['Active return (annualised)', r2]:.2%}"]),
    ("Tracking error, annualised", ["–", f"{rel.loc['Tracking error (annualised)', r1]:.2%}", f"{rel.loc['Tracking error (annualised)', r2]:.2%}"]),
    ("Information ratio", ["–", f"{rel.loc['Information ratio', r1]:.2f}", f"{rel.loc['Information ratio', r2]:.2f}"]),
]
table = pd.DataFrame([v for _, v in rows], index=[k for k, _ in rows], columns=hdr)
st.subheader(f"Performance after {cost_bps} bp trading costs, {R.index[0]:%B %Y} to {R.index[-1]:%B %Y}")
st.table(table)
st.caption("Return-based rows use monthly returns; drawdown rows use daily values. Sharpe ratio, alpha and "
           "beta use excess returns over 3-month T-bills (FRED TB3MS). Alpha and beta come from an OLS "
           "regression of the strategy's excess returns on each benchmark's. Information ratio = active "
           "return / tracking error.")
st.markdown("**These are historical backtest results, not forecasts, and are before investor taxes.** "
            "This app is a course exercise, not investment advice.")

with st.expander("Full notebook Tables 1 and 3 at the current settings (for checking)"):
    t1 = perf.copy().astype(object)
    for row in t1.index:
        for col in t1.columns:
            v = perf.loc[row, col]
            t1.loc[row, col] = (f"{v:.2f}" if row in ("Sharpe ratio", "Growth of $1")
                                else f"{v:.0f}" if row == "Longest drawdown (months)" else f"{v:.2%}")
    t1.columns = hdr
    st.markdown("Notebook Table 1 layout")
    st.table(t1)
    t3 = rel.copy().astype(object)
    for row in t3.index:
        for col in t3.columns:
            v = rel.loc[row, col]
            t3.loc[row, col] = (f"{v:.2%}" if row in ("Alpha (annualised)", "Active return (annualised)",
                                                      "Tracking error (annualised)") else f"{v:.2f}")
    st.markdown("Notebook Table 3 layout")
    st.table(t3)

with st.expander("Method and data"):
    st.markdown(f"""
* **Portfolio:** SPY, EFA, IEF, GLD, VNQ at 20% each. At each month-end close, an ETF whose close is at or
  below its {sma_months}-month simple moving average of month-end closes (including the current one) has
  its 20% slice moved to BIL.
* **Timing:** signal at the month-end close; trade at the next trading day's close. Holdings drift with
  prices between monthly rebalancing dates.
* **Costs:** {cost_bps} bp per dollar bought or sold (BIL included), measured from the drifted weights.
* **Start:** each portfolio starts with $1 in cash on 31 May 2007 and buys on 1 June 2007. Price history
  from 1 January 2006 feeds the first signals.
* **Benchmarks:** the unfiltered five ETFs at 20% each (primary) and 60% SPY / 40% IEF (secondary), run
  through the same engine, dates and cost rule.
* **Data:** daily closes from Yahoo Finance (`yfinance`, `auto_adjust=True`, total-return prices);
  risk-free rate FRED TB3MS, converted as TB3MS / 100 / 12.
* **Code:** the calculation functions are copied verbatim from the group's notebook.
""")
