"""
Writes the example notebooks (PLT-11) from the cells below, so they stay reviewable as plain Python.
Run: python sdk/python/examples/build_notebooks.py   (then execute them with a key to fill in the outputs:
ALGOVEX_API_KEY=avx_... jupyter nbconvert --to notebook --execute --inplace sdk/python/examples/*.ipynb)
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = '''# pip install algovex matplotlib
import algovex
import matplotlib.pyplot as plt
import pandas as pd

av = algovex.Client()  # reads ALGOVEX_API_KEY (create one at https://algovex.ai/data-api)'''

NOTEBOOKS = {
    '01_point_in_time_in_one_call.ipynb': [
        ('md', '''# What was known on any date, in one call

Economic data gets revised. A backtest that uses today's revised numbers "knows" things nobody knew on the day:
that is look-ahead bias, and it flatters most macro strategies.

Algovex keeps every vintage, so you can ask for the data **as it stood on any date**. This notebook:
1. compares payrolls as first published with today's revised numbers,
2. rebuilds what was known on every Friday since 2019 for three indicators **in one request** (Pro + Data).'''),
        ('code', SETUP),
        ('md', '## 1. Payrolls then and now'),
        ('code', '''then = av.series("us-nonfarm-payrolls", as_of="2024-06-01", start="2023-06-01")
now = av.series("us-nonfarm-payrolls", start="2023-06-01", end="2024-05-01")
compare = pd.DataFrame({"as of 2024-06-01": then, "today": now}).dropna()
compare["revision"] = compare["today"] - compare["as of 2024-06-01"]
compare'''),
        ('code', '''bars = compare[["as of 2024-06-01", "today"]].set_axis(compare.index.strftime("%b %y"))
ax = bars.plot.bar(figsize=(11, 4), width=0.8, rot=0)
ax.set_title("US payrolls (k): what was known on 1 June 2024 vs today")
plt.tight_layout()'''),
        ('code', '''print(f"Mean absolute revision: {compare['revision'].abs().mean():.0f}k jobs a month")'''),
        ('md', '''## 2. The whole point-in-time panel in one request

`freq="weekly"` gives one row per indicator per Friday: the latest period known that day and its value, plus
the last first print (actual, consensus, market-implied, surprise) and how many days ago it came out.
Without this you would make one `as_of` call per date (thousands of calls).'''),
        ('code', '''panel = av.panel(["us-cpi-mom", "us-nonfarm-payrolls", "us-initial-claims"],
                 start="2019-01-01", freq="weekly")
print(len(panel), "rows")
panel.tail()'''),
        ('code', '''# One column per indicator: the value known each Friday, ready to join with your prices or signals
known = panel.pivot(index="date", columns="indicator", values="value")
known.tail(10)'''),
        ('code', '''# Check: never a period from the future
assert (panel["period"] <= panel["date"]).all()
panel.groupby("indicator")["days_since_release"].describe()[["mean", "max"]]'''),
    ],
    '02_cpi_surprise_and_usdjpy.ipynb': [
        ('md', '''# CPI surprises and USD/JPY

How does USD/JPY move when US CPI comes in hotter or cooler than expected? One `panel` call returns every CPI
release with its surprise, the daily moves of the symbols you ask for, and our measured intraday reactions
(5, 30, 60 minutes and to the US close) on each release row. Needs Pro + Data.'''),
        ('code', SETUP),
        ('code', '''cpi = av.panel(["us-cpi-mom", "us-core-cpi-mom"], start="2019-01-01",
               prices=["USDJPY", "SPY"], reactions=True)
cpi = cpi.dropna(subset=["surprise"])
cols = ["date", "indicator", "actual", "consensus", "market_implied", "surprise",
        "rx_usdjpy_5m", "rx_usdjpy_60m", "usdjpy_ret_1d", "usdjpy_fwd_5d", "spy_ret_1d"]
cpi[cols].tail(8)'''),
        ('code', '''core = cpi[cpi["indicator"] == "us-core-cpi-mom"].dropna(subset=["rx_usdjpy_60m"])
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(core["surprise"], core["rx_usdjpy_60m"], s=24)
ax.axhline(0, color="grey", lw=0.8); ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Core CPI surprise (pp, vs market-implied or consensus)")
ax.set_ylabel("USD/JPY first hour (%)")
ax.set_title("Core CPI surprise vs USD/JPY in the first hour")
plt.tight_layout()'''),
        ('code', '''# Average move by surprise direction, from the first 5 minutes to a week later
core = core.assign(group=pd.cut(core["surprise"], [-1, -0.05, 0.05, 1], labels=["cooler", "in line", "hotter"]))
core.groupby("group", observed=True)[["rx_usdjpy_5m", "rx_usdjpy_60m", "usdjpy_ret_1d", "usdjpy_fwd_5d"]].agg(["mean", "count"]).round(3)'''),
        ('code', '''# Does the first hour continue or fade over the following week?
core[["rx_usdjpy_60m", "usdjpy_fwd_5d"]].corr().iloc[0, 1]'''),
        ('md', '''`usdjpy_fwd_5d` is an outcome (the move over the next five closes), not something known on the release day:
use it as a label, never as a feature. Turn a pattern you find here into a strategy and backtest it with
notebook 04.'''),
    ],
    '03_prediction_market_odds_vs_outcomes.ipynb': [
        ('md', '''# Prediction-market odds vs outcomes

Kalshi and Polymarket price US releases before they come out. Are they better than the economist consensus,
and are their probabilities calibrated? This notebook uses the release history (market-implied value and
consensus next to the actual) and the odds snapshots before each release.'''),
        ('code', SETUP),
        ('code', '''codes = ["us-cpi-mom", "us-core-cpi-mom", "us-nonfarm-payrolls", "us-initial-claims"]
rel = av.releases(codes, start="2022-01-01")
rel = rel[rel["status"] == "released"].dropna(subset=["actual", "market_implied", "consensus"])
rel[["release_date", "indicator", "actual", "consensus", "market_implied"]].tail()'''),
        ('code', '''# Who was closer: the market or the consensus? (mean absolute error, and how often each was closer)
rel = rel.assign(market_err=(rel["actual"] - rel["market_implied"]).abs(),
                 consensus_err=(rel["actual"] - rel["consensus"]).abs())
rel = rel.assign(market_closer=rel["market_err"] < rel["consensus_err"],
                 tie=rel["market_err"] == rel["consensus_err"],
                 consensus_closer=rel["market_err"] > rel["consensus_err"])
rel.groupby("indicator")[["market_err", "consensus_err", "market_closer", "tie", "consensus_closer"]].mean().round(3)'''),
        ('md', '''## Calibration

From the last snapshot before each CPI release: the probability the market gave to the bucket that actually
printed. If the market is calibrated, outcomes it priced at 30% should happen about 30% of the time.'''),
        ('code', '''odds = av.odds_history("us-cpi-mom", start="2022-01-01")
last = odds.sort_values("at").groupby(["release_id", "venue"]).tail(1)

def prob_of_actual(row):
    for b in row["outcomes"]:
        lo = b["lo"] if b["lo"] is not None else float("-inf")
        hi = b["hi"] if b["hi"] is not None else float("inf")
        if lo <= row["actual"] <= hi:
            return b["prob"]
    return None

def calibration_rows(snapshots):
    out = []
    for _, row in snapshots.dropna(subset=["actual"]).iterrows():
        for b in row["outcomes"]:
            lo = b["lo"] if b["lo"] is not None else float("-inf")
            hi = b["hi"] if b["hi"] is not None else float("inf")
            out.append({"prob": b["prob"], "hit": lo <= row["actual"] <= hi})
    return pd.DataFrame(out)

last = last.assign(p_actual=last.apply(prob_of_actual, axis=1))
print("Average probability on the outcome that printed:", round(last["p_actual"].mean(), 3))'''),
        ('code', '''cal = calibration_rows(last).dropna()
cal["bin"] = pd.cut(cal["prob"], [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
table = cal.groupby("bin", observed=True).agg(priced=("prob", "mean"), happened=("hit", "mean"), n=("hit", "size"))
ax = table.plot(x="priced", y="happened", marker="o", legend=False, figsize=(5, 5))
ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
ax.set_xlabel("Probability priced"); ax.set_ylabel("Share that happened")
ax.set_title("US CPI m/m: prediction-market calibration")
plt.tight_layout()
table.round(3)'''),
    ],
    '04_backtest_by_api.ipynb': [
        ('md', '''# Backtest a payrolls strategy by API

Run backtests from your own code: pick a strategy (yours or the public library), run it, and get the stats,
equity curve and trades as DataFrames. Then check that the result survives higher costs and another market.
Pro: 10 API backtests a day, one at a time. Pro + Data: 100 a day, two at a time.'''),
        ('code', SETUP),
        ('code', '''library = av.strategies(defaults=True)
payrolls = library[library["name"].str.contains("payrolls", case=False)]
payrolls[["id", "name"]]'''),
        ('md', '''Each run of 5-minute bars since 2019 (~560k bars) takes about 5 minutes; `wait=False` returns at once and `bt.wait()` picks it up later.'''),
        ('code', '''strategy = payrolls.iloc[0]
print(strategy["name"])
base = av.backtest(strategy, "XAUUSD", asset_type="fx", interval="5m", start="2019-01-01")
base'''),
        ('code', '''pd.Series(base.stats)[["return_pct", "annual_return", "sharpe_ratio", "max_drawdown_pct",
                        "total_trades", "won_trades", "lost_trades", "benchmark_return_pct"]]'''),
        ('code', '''eq = base.equity()
ax = eq.plot(figsize=(10, 4), title=f"{strategy['name']}: equity vs buy and hold")
ax.set_ylabel("Account value")
plt.tight_layout()'''),
        ('code', '''base.trades().tail(10)'''),
        ('md', '''## Robustness: higher costs, another market

A result that disappears when costs double, or only works on one market, is probably noise.'''),
        ('code', '''runs = {
    "gold, base costs": base,
    "gold, 3x slippage": av.backtest(strategy, "XAUUSD", asset_type="fx", interval="5m", start="2019-01-01",
                                     slippage_perc=0.3),
    "EUR/USD": av.backtest(strategy, "EURUSD", asset_type="fx", interval="5m", start="2019-01-01"),
}
pd.DataFrame({name: {k: bt.stats.get(k) for k in ("return_pct", "sharpe_ratio", "max_drawdown_pct", "total_trades")}
              for name, bt in runs.items()}).T'''),
        ('code', '''for name, bt in runs.items():
    print(f"{name:20s} {bt.url}")'''),
        ('md', '''## Reading the result

This library strategy loses money since 2019, loses more with higher costs, and doesn't work on EUR/USD either:
a clear "don't trade it". That is what this check is for. Change the rules in the strategy builder (or post your own
graph with `av.create_strategy`), rerun these three cells, and keep only what survives all three.'''),
    ],
}


def cell(kind, source):
    lines = source.strip('\n').splitlines(keepends=True)
    if kind == 'md':
        return {'cell_type': 'markdown', 'metadata': {}, 'source': lines}
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines}


def build():
    for name, cells in NOTEBOOKS.items():
        nb = {'cells': [cell(k, s) for k, s in cells], 'nbformat': 4, 'nbformat_minor': 5,
              'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                           'language_info': {'name': 'python'}}}
        (HERE / name).write_text(json.dumps(nb, indent=1) + '\n')
        print('wrote', name)


if __name__ == '__main__':
    build()
