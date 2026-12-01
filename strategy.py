"""Strategy engine for the Streamlit app.

The functions below are copied VERBATIM from the course notebook
FM_trend_filtered_backtest.ipynb (sections 1-6), so the app's numbers are
calculated exactly as in the notebook:

    download_prices, download_fred           (notebook section 2)
    make_signals, strategy_targets,
    fixed_targets                            (notebook section 3)
    run_backtest                             (notebook section 4)
    monthly_returns                          (notebook section 5)
    drawdown_stats, perf_table,
    ols_alpha_beta, relative_table           (notebook section 6)

Only the glue code at the bottom of this file (set_calendar, run_all) is new.
It repeats the notebook's own set-up steps (cells in sections 3, 4 and 5) in
function form, so the app can re-run them for a different moving-average
length or trading cost.
"""
import time
import numpy as np
import pandas as pd
import yfinance as yf

# =====================================================================
# Notebook section 1: parameters (verbatim). The app only changes
# SMA_MONTHS and COST_BPS, passed as arguments to run_all().
# =====================================================================
# ---- Sample dates (explicit, as required by the brief) ----
DATA_START = "2006-01-01"   # price history for the moving averages
EVAL_START = "2007-06-01"   # first month of performance evaluation
EVAL_END   = "2026-10-31"   # last month of performance evaluation

# ---- Strategy parameters (fixed before seeing results) ----
SMA_MONTHS = 10             # moving-average length in month-end closes
COST_BPS   = 10             # cost per dollar bought or sold, in basis points
RISKY      = ["SPY", "EFA", "IEF", "GLD", "VNQ"]   # 20% each
CASH       = "BIL"                                  # T-bill ETF used when a signal is off
TICKERS    = RISKY + [CASH]
SLICE      = 1 / len(RISKY)                         # 0.20


# Filled in by set_calendar(); used by make_signals() exactly as the
# notebook's global variable of the same name.
month_end_days = None

# =====================================================================
# Notebook section 2: data download (verbatim)
# =====================================================================
def download_prices(tickers, start, end, retries=3):
    # yfinance's `end` is exclusive, so add one day to include EVAL_END
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(tickers, start=start, end=end_excl, auto_adjust=True,
                              progress=False, threads=False)
            px = raw["Close"][tickers]
            if px.dropna(how="all").shape[0] > 100:
                px.index = pd.to_datetime(px.index).tz_localize(None)
                return px
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
        time.sleep(5 * attempt)
    raise RuntimeError("Could not download prices from Yahoo Finance. Please re-run the cell.")

def download_fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url)
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("date")[series_id]


# =====================================================================
# Notebook section 3: signals and target weights (verbatim)
# =====================================================================
def make_signals(px, sma_months):
    me_close = px.loc[month_end_days, RISKY]
    sma = me_close.rolling(sma_months, min_periods=sma_months).mean()
    signal = (me_close > sma).where(sma.notna())       # NaN until enough history
    return me_close, sma, signal

def strategy_targets(signal):
    # target weights decided at each month-end signal date
    w = signal.astype(float) * SLICE
    w[CASH] = 1 - w.sum(axis=1)
    return w[TICKERS]

def fixed_targets(weights_dict, index):
    w = pd.DataFrame(0.0, index=index, columns=TICKERS)
    for k, v in weights_dict.items():
        w[k] = v
    return w


# =====================================================================
# Notebook section 4: backtest engine (verbatim)
# =====================================================================
def run_backtest(px, target_w, cost_bps, first_signal_day, last_day):
    # Daily simulation. Returns daily portfolio values, weights, and a trade log.
    c = cost_bps / 1e4
    days = px.loc[first_signal_day:last_day].index
    P = px.loc[days, TICKERS].to_numpy()
    # map execution day -> signal day (next trading day after each signal date)
    exec_map = {}
    for s in target_w.loc[first_signal_day:].index:
        pos = days.searchsorted(s, side="right")
        if pos < len(days):
            exec_map[days[pos]] = s
    W = target_w.to_numpy(); widx = {d: i for i, d in enumerate(target_w.index)}

    h = np.zeros(len(TICKERS)); cash = 1.0
    vals, wts, log = [], [], []
    for k, d in enumerate(days):
        if k > 0:
            growth = np.where(h != 0, P[k] / P[k - 1], 1.0)
            h = h * growth
        V = h.sum() + cash
        if d in exec_map:
            s = exec_map[d]
            w_new = W[widx[s]]
            traded = np.abs(w_new * V - h).sum()          # dollars bought + sold
            cost = c * traded
            V_after = V - cost
            log.append({"signal_date": s, "exec_date": d, "turnover": traded / V,
                        "cost_frac": cost / V, "cash_weight": w_new[-1]})
            h = w_new * V_after; cash = 0.0; V = V_after
        vals.append(V); wts.append(h / V if V else h)
    values = pd.Series(vals, index=days)
    weights = pd.DataFrame(wts, index=days, columns=TICKERS)
    trades = pd.DataFrame(log).set_index("exec_date")
    assert (trades.index > trades["signal_date"]).all()   # trades strictly after signals
    return values, weights, trades


# =====================================================================
# Notebook section 5: monthly returns (verbatim)
# =====================================================================
def monthly_returns(values):
    m = values.resample("ME").last()
    m.iloc[0] = values.iloc[0]          # value at first signal date = $1
    return m.pct_change().dropna()


# =====================================================================
# Notebook section 6: performance measures (verbatim)
# =====================================================================
def drawdown_stats(values):
    peak = values.cummax()
    dd = values / peak - 1
    mdd = dd.min(); trough = dd.idxmin(); peak_date = values.loc[:trough].idxmax()
    rec = values.loc[trough:][values.loc[trough:] >= values.loc[peak_date]]
    recovery = rec.index[0] if len(rec) else pd.NaT
    # longest spell below a previous peak
    under = dd < 0
    longest, start, spells = 0, None, []
    for d, u in under.items():
        if u and start is None: start = d
        if not u and start is not None:
            spells.append((start, d)); start = None
    if start is not None: spells.append((start, values.index[-1]))
    lengths = [((e - s).days / 30.44, s, e) for s, e in spells]
    longest = max(lengths) if lengths else (0, pd.NaT, pd.NaT)
    return {"mdd": mdd, "peak": peak_date, "trough": trough, "recovery": recovery,
            "longest_months": longest[0], "longest_start": longest[1], "longest_end": longest[2],
            "dd_series": dd}

def perf_table(R, rf_m, values_dict, label):
    rows = {}
    for n in R.columns:
        r = R[n]; ex = r - rf_m; v = values_dict[n]
        years = len(r) / 12
        dd = drawdown_stats(v)
        rows[n] = {
            "Annualised average return": r.mean() * 12,
            "Annualised volatility": r.std() * np.sqrt(12),
            "Sharpe ratio": ex.mean() * 12 / (ex.std() * np.sqrt(12)),
            "CAGR": (1 + r).prod() ** (1 / years) - 1,
            "Growth of $1": (1 + r).prod(),
            "Maximum drawdown": dd["mdd"],
            "Longest drawdown (months)": dd["longest_months"],
            "Worst month": r.min(),
        }
    return pd.DataFrame(rows)

def ols_alpha_beta(y, x):
    # OLS of y = a + b*x + e with classical standard errors (numpy only)
    X = np.column_stack([np.ones(len(x)), x]); y = np.asarray(y)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return coef, coef / se, r2

def relative_table(R, rf_m, port, bench):
    coef, tstat, r2 = ols_alpha_beta(R[port] - rf_m, R[bench] - rf_m)
    active = R[port] - R[bench]
    te = active.std() * np.sqrt(12)
    return pd.Series({
        "Alpha (annualised)": coef[0] * 12,
        "Alpha t-stat": tstat[0],
        "Beta (not annualised)": coef[1],
        "Beta t-stat": tstat[1],
        "R-squared": r2,
        "Active return (annualised)": active.mean() * 12,
        "Tracking error (annualised)": te,
        "Information ratio": active.mean() * 12 / te,
    }, name=f"{port} vs {bench}")


# =====================================================================
# Glue code (new): the notebook's set-up steps as functions
# =====================================================================
STRAT = "Trend-filtered strategy"
BENCH1 = "Unfiltered 5-ETF (primary benchmark)"
BENCH2 = "60/40 SPY/IEF (secondary benchmark)"
NAMES = [STRAT, BENCH1, BENCH2]
SHORT = {STRAT: "Trend-filtered strategy", BENCH1: "Unfiltered 5-ETF", BENCH2: "60/40 SPY/IEF"}


def set_calendar(px):
    """Notebook section 3, first lines: month-end trading days (sets the global)."""
    global month_end_days
    # Month-end trading days = last available trading day of each calendar month
    month_end_days = px.index.to_series().groupby(px.index.to_period("M")).max()
    month_end_days = pd.DatetimeIndex(month_end_days.values)
    # drop the final month if the data stop before its true last trading day
    if px.index[-1] < (px.index[-1] + pd.offsets.BMonthEnd(0)):
        month_end_days = month_end_days[month_end_days < px.index[-1].to_period("M").start_time]
    return month_end_days


def run_all(prices_raw, tb3ms, sma_months=SMA_MONTHS, cost_bps=COST_BPS):
    """Run the strategy and both benchmarks as in notebook sections 3-6."""
    px = prices_raw.copy()
    set_calendar(px)
    me_close, sma, signal = make_signals(px, sma_months)
    first_signal_day = month_end_days[month_end_days < pd.Timestamp(EVAL_START)][-1]
    last_day = px.loc[:EVAL_END].index[-1]
    assert signal.loc[first_signal_day:].notna().all().all(), "Signal undefined at/after first signal date"

    targets = {
        STRAT: strategy_targets(signal),
        BENCH1: fixed_targets({t: SLICE for t in RISKY}, month_end_days),
        BENCH2: fixed_targets({"SPY": 0.6, "IEF": 0.4}, month_end_days),
    }
    results = {n: run_backtest(px, tw, cost_bps, first_signal_day, last_day) for n, tw in targets.items()}
    values = {n: results[n][0] for n in NAMES}
    R = pd.DataFrame({n: monthly_returns(values[n]) for n in NAMES})

    rf = (tb3ms / 100 / 12)
    rf.index = rf.index.to_period("M")
    rf_m = rf.reindex(R.index.to_period("M"))
    rf_m.index = R.index
    assert rf_m.notna().all(), "Risk-free rate missing for some months"

    perf = perf_table(R, rf_m, values, "net")
    rel = pd.concat([relative_table(R, rf_m, STRAT, BENCH1),
                     relative_table(R, rf_m, STRAT, BENCH2)], axis=1)
    rel.columns = ["vs Unfiltered 5-ETF (primary)", "vs 60/40 (secondary)"]
    return {"values": values, "returns": R, "rf_m": rf_m, "perf": perf, "rel": rel,
            "signal": signal.loc[first_signal_day:], "trades": results[STRAT][2],
            "first_signal_day": first_signal_day, "last_day": last_day}
