# Trend-filtered five-ETF portfolio: Streamlit app

Optional app for the 2270 Financial Modeling (Nova SBE) group assignment. It runs the group's
backtest of a trend-filtered multi-asset portfolio and compares it with two benchmarks.

## What the app does

The strategy holds SPY, EFA, IEF, GLD and VNQ at 20% each. At each month-end close, an ETF whose
close is at or below its moving average of month-end closes has its 20% slice moved to T-bills
(BIL). The signal is calculated at the month-end close and the trade executes at the next trading
day's close. Holdings drift with prices between the monthly rebalancing dates.

The app shows, for June 2007 to October 2026:

* growth of $1 for the strategy and both benchmarks (all start at 1);
* drawdowns from the previous peak (daily values);
* a performance table: annualised average return, volatility, Sharpe ratio, CAGR, growth of $1,
  maximum drawdown, longest time below a previous peak, and the strategy's alpha, beta, active
  return, tracking error and information ratio against each benchmark.

Benchmarks: the unfiltered five ETFs at 20% each (primary) and 60% SPY / 40% IEF (secondary). Both
run through the same engine, with the same dates, timing and cost rule.

## Assumptions you can change

| Input | Range | Default |
|---|---|---|
| Moving-average length | 6 to 12 months | 10 months |
| Trading cost per dollar bought or sold | 0 to 50 basis points | 10 bp |

Everything else (ETFs, dates, timing, start in cash, monthly rebalancing) is fixed. These are the
same two assumptions as the sensitivity check (Table 7) in the group's notebook.

## Consistency with the notebook

The calculation functions in `strategy.py` (`make_signals`, `strategy_targets`, `fixed_targets`,
`run_backtest`, `monthly_returns`, `drawdown_stats`, `perf_table`, `ols_alpha_beta`,
`relative_table` and the two download functions) are copied verbatim from the group's notebook.
**At the default settings (10 months, 10 bp) the app reproduces notebook Tables 1 and 3**, and the
other settings reproduce notebook Table 7.

`tests/test_consistency.py` checks this: every row of notebook Tables 1 and 3, and all 28 cells
(CAGR, Sharpe ratio, maximum drawdown) of Table 7, within one unit of the last printed digit.

```bash
pytest -v tests/test_consistency.py
```

The tests download live data. If the download fails they are reported as skipped (unverified), not
as passed. `USE_SNAPSHOT=1 pytest -v tests/` runs them on the stored snapshot instead. Setting
`NOTEBOOK_PATH=/path/to/notebook.ipynb` also checks that the copied functions are identical to the
notebook's.

## Run it locally

Python 3.11 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first run downloads the data (about 10 to 30 seconds).

## Data sources

* **Prices:** daily closes from Yahoo Finance through the `yfinance` package, with
  `auto_adjust=True` (adjusted for splits and dividends, so returns are total returns),
  1 January 2006 to 31 October 2026. The history before June 2007 feeds the first moving averages.
* **Risk-free rate:** FRED series TB3MS (3-month Treasury bill, secondary market), from the public
  CSV endpoint, converted to a monthly rate as TB3MS / 100 / 12.

**Fallback snapshot.** `data/prices_snapshot.csv` and `data/tb3ms_snapshot.csv` hold the same data,
downloaded on 1 December 2026. The app uses them **only if the live download fails** (Yahoo Finance
sometimes rate-limits cloud servers), and then shows a clear warning at the top of the page. The
notebook itself always downloads live data.

## Disclaimer

These are historical backtest results, not forecasts, and are before investor taxes. Past
performance does not predict future results. This app is a university course exercise, not
investment advice.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `strategy.py` | Strategy engine, copied from the notebook |
| `tests/test_consistency.py` | Checks the app against the notebook's printed tables |
| `data/` | Fallback data snapshot (used only if the live download fails) |
| `requirements.txt` | Pinned dependencies |
