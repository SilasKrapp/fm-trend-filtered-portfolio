"""Consistency checks: the app's engine against the printed notebook tables.

Run with:  pytest -v tests/test_consistency.py

The numerical tests download live data (Yahoo Finance and FRED), exactly as
the notebook does. If the download fails, they are reported as SKIPPED
("unverified"), never as passed. Set USE_SNAPSHOT=1 to run them on the stored
snapshot in data/ instead (this checks the code, not today's live data).

Each value is compared at the precision printed in the notebook. A difference
of at most one unit in the last printed digit is accepted, to allow for small
Yahoo price revisions between runs.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import strategy as s  # noqa: E402

# ------------------------------------------------------------ expected values
# Notebook Table 1 (after 10 bp costs): Strategy, Unfiltered 5-ETF, 60/40
TABLE1 = {
    "Annualised average return": (["4.92%", "7.79%", "8.20%"], "pct"),
    "Annualised volatility": (["7.06%", "11.58%", "9.51%"], "pct"),
    "Sharpe ratio": (["0.48", "0.54", "0.70"], "num"),
    "CAGR": (["4.77%", "7.35%", "8.03%"], "pct"),
    "Growth of $1": (["2.47", "3.96", "4.48"], "num"),
    "Maximum drawdown": (["-15.15%", "-37.50%", "-32.20%"], "pct"),
    "Longest drawdown (months)": (["35", "26", "34"], "int"),
    "Worst month": (["-6.78%", "-17.29%", "-10.27%"], "pct"),
}
# Notebook Table 3: strategy against Unfiltered 5-ETF, against 60/40
TABLE3 = {
    "Alpha (annualised)": (["0.63%", "0.31%"], "pct"),
    "Alpha t-stat": (["0.57", "0.24"], "num"),
    "Beta (not annualised)": (["0.44", "0.46"], "num"),
    "Beta t-stat": (["16.04", "12.18"], "num"),
    "R-squared": (["0.53", "0.39"], "num"),
    "Active return (annualised)": (["-2.87%", "-3.28%"], "pct"),
    "Tracking error (annualised)": (["8.08%", "7.51%"], "pct"),
    "Information ratio": (["-0.36", "-0.44"], "num"),
}
# Notebook Table 7 (strategy only): (SMA months, cost bp) -> (CAGR, Sharpe, Max drawdown)
TABLE7 = {
    (6, 0): ("5.68%", "0.63", "-11.24%"), (6, 10): ("5.15%", "0.56", "-11.77%"),
    (6, 25): ("4.38%", "0.45", "-12.74%"), (6, 50): ("3.09%", "0.26", "-14.90%"),
    (7, 0): ("6.49%", "0.72", "-11.28%"), (7, 10): ("6.05%", "0.66", "-12.06%"),
    (7, 25): ("5.38%", "0.57", "-13.22%"), (7, 50): ("4.28%", "0.42", "-15.11%"),
    (8, 0): ("5.55%", "0.59", "-18.29%"), (8, 10): ("5.14%", "0.53", "-18.62%"),
    (8, 25): ("4.52%", "0.45", "-19.12%"), (8, 50): ("3.49%", "0.31", "-19.94%"),
    (9, 0): ("5.62%", "0.59", "-15.67%"), (9, 10): ("5.23%", "0.54", "-15.95%"),
    (9, 25): ("4.65%", "0.46", "-16.36%"), (9, 50): ("3.69%", "0.33", "-17.05%"),
    (10, 0): ("5.15%", "0.54", "-15.04%"), (10, 10): ("4.77%", "0.48", "-15.15%"),
    (10, 25): ("4.20%", "0.41", "-15.32%"), (10, 50): ("3.25%", "0.27", "-16.33%"),
    (11, 0): ("4.76%", "0.49", "-14.43%"), (11, 10): ("4.37%", "0.43", "-14.57%"),
    (11, 25): ("3.79%", "0.35", "-14.79%"), (11, 50): ("2.82%", "0.22", "-15.57%"),
    (12, 0): ("5.37%", "0.58", "-13.25%"), (12, 10): ("5.01%", "0.53", "-13.73%"),
    (12, 25): ("4.46%", "0.45", "-14.53%"), (12, 50): ("3.57%", "0.33", "-16.50%"),
}


def close_to_printed(value, printed, kind):
    """True if value matches the printed number within one unit of its last digit."""
    if kind == "int":
        return abs(round(value) - int(printed)) <= 1
    target = float(printed.rstrip("%")) / (100 if printed.endswith("%") else 1)
    decimals = len(printed.rstrip("%").split(".")[1])
    unit = 10 ** -decimals / (100 if printed.endswith("%") else 1)
    return abs(value - target) <= unit + 1e-12


# ------------------------------------------------------------ data fixture
@pytest.fixture(scope="session")
def data():
    if os.environ.get("USE_SNAPSHOT") == "1":
        px = pd.read_csv(ROOT / "data" / "prices_snapshot.csv", index_col=0, parse_dates=True)[s.TICKERS]
        tb = pd.read_csv(ROOT / "data" / "tb3ms_snapshot.csv", index_col=0, parse_dates=True)["TB3MS"]
        return px, tb
    try:
        px = s.download_prices(s.TICKERS, s.DATA_START, s.EVAL_END)
        tb = s.download_fred("TB3MS")
    except Exception as e:  # report as unverified, never as passed
        pytest.skip(f"UNVERIFIED: live data download failed ({e})")
    return px, tb


@pytest.fixture(scope="session")
def default_run(data):
    return s.run_all(*data, sma_months=10, cost_bps=10)


# ------------------------------------------------------------ tests
@pytest.mark.parametrize("row", list(TABLE1))
def test_table1(default_run, row):
    printed, kind = TABLE1[row]
    got = default_run["perf"].loc[row, s.NAMES].tolist()
    for g, p, col in zip(got, printed, s.NAMES):
        assert close_to_printed(g, p, kind), f"{row} / {col}: app {g:.6f}, notebook {p}"


@pytest.mark.parametrize("row", list(TABLE3))
def test_table3(default_run, row):
    printed, kind = TABLE3[row]
    got = default_run["rel"].loc[row].tolist()
    for g, p, col in zip(got, printed, default_run["rel"].columns):
        assert close_to_printed(g, p, kind), f"{row} / {col}: app {g:.6f}, notebook {p}"


def test_sample_period(default_run):
    R = default_run["returns"]
    assert len(R) == 233
    assert (R.index[0].strftime("%Y-%m"), R.index[-1].strftime("%Y-%m")) == ("2007-06", "2026-10")
    assert default_run["first_signal_day"] == pd.Timestamp("2007-05-31")


@pytest.mark.parametrize("cell", list(TABLE7), ids=[f"{m}m-{c}bp" for m, c in TABLE7])
def test_table7(data, cell):
    m, c = cell
    res = s.run_all(*data, sma_months=m, cost_bps=c)
    perf = res["perf"][s.STRAT]
    cagr, sharpe, mdd = TABLE7[cell]
    assert close_to_printed(perf["CAGR"], cagr, "pct"), f"CAGR {perf['CAGR']:.6f} vs {cagr}"
    assert close_to_printed(perf["Sharpe ratio"], sharpe, "num"), f"Sharpe {perf['Sharpe ratio']:.4f} vs {sharpe}"
    assert close_to_printed(perf["Maximum drawdown"], mdd, "pct"), f"MDD {perf['Maximum drawdown']:.6f} vs {mdd}"


# ------------------------------------------------------------ code check (optional)
NOTEBOOK = os.environ.get("NOTEBOOK_PATH")
COPIED = ["download_prices", "download_fred", "make_signals", "strategy_targets", "fixed_targets",
          "run_backtest", "monthly_returns", "drawdown_stats", "perf_table", "ols_alpha_beta",
          "relative_table"]


@pytest.mark.skipif(not NOTEBOOK, reason="set NOTEBOOK_PATH to the .ipynb to compare the copied functions")
@pytest.mark.parametrize("fname", COPIED)
def test_functions_copied_verbatim(fname):
    import ast
    nb = json.loads(Path(NOTEBOOK).read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith(("%", "!")))
    nb_funcs = {n.name: ast.unparse(n) for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)}
    app_funcs = {n.name: ast.unparse(n) for n in ast.walk(ast.parse((ROOT / "strategy.py").read_text()))
                 if isinstance(n, ast.FunctionDef)}
    assert app_funcs[fname] == nb_funcs[fname]
