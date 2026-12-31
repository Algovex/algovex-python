"""
Writes the example notebooks (PLT-11) from the cells below, so they stay reviewable as plain Python.
Run: python sdk/python/examples/build_notebooks.py [names...]   (all by default; then execute them with a key to fill in the outputs:
ALGOVEX_API_KEY=avx_... jupyter nbconvert --to notebook --execute --inplace sdk/python/examples/*.ipynb)
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = '''%pip install -q algovex matplotlib
import os
from getpass import getpass

import algovex
import matplotlib.pyplot as plt
import pandas as pd

if not os.environ.get("ALGOVEX_API_KEY"):  # create one at https://algovex.ai/data-api (never save it in the notebook)
    os.environ["ALGOVEX_API_KEY"] = getpass("Algovex API key: ")
av = algovex.Client()'''
OLD_SETUP_START = '# pip install algovex matplotlib'  # patch_setup() replaces this cell in executed notebooks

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
ax.axhline(0, color="gray", lw=0.8); ax.axvline(0, color="gray", lw=0.8)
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
ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls="--")
ax.set_xlabel("Probability priced"); ax.set_ylabel("Share that happened")
ax.set_title("US CPI m/m: prediction-market calibration")
plt.tight_layout()
table.round(3)'''),
    ],
    '04_backtest_by_api.ipynb': [
        ('md', '''# From event study to backtest: UK CPI and GBP/USD

A research loop you can run from your own code:

1. **Look at the event study first**: when UK CPI surprises, where does GBP/USD move, and when?
2. **Turn it into a strategy** (and its opposite) with `create_strategy`, and **backtest both** by API.
3. **Split the history**: does it work in 2019–2022 *and* 2023–2026, or only in one?
4. **Stress it**: wider spreads, another market.

Needs Pro + Data for the panel; the backtests run on Pro too (10 a day, one at a time; Pro + Data: 100, two at a time).'''),
        ('code', SETUP),
        ('md', '''## 1. The event study

`reactions=True` adds our measured GBP/USD moves (from the minute before 07:00 UK time) to every CPI release.
We flip the sign when CPI came in below consensus, so a positive number means "moved the way the surprise
points" (hotter CPI, stronger pound). In-line prints are left out.'''),
        ('code', '''cpi = av.panel(["gb-cpi-yoy"], start="2019-01-01", reactions=True)
cpi = cpi.dropna(subset=["surprise", "rx_gbpusd_5m", "rx_gbpusd_60m"])
cpi = cpi[cpi["surprise"].abs() >= 0.05]  # reported to 0.1pp: skip in-line prints
side = cpi["surprise"].apply(lambda s: 1 if s > 0 else -1)
cpi = cpi.assign(
    first_5m=side * cpi["rx_gbpusd_5m"],                          # before a 5-minute-bar strategy can act
    next_55m=side * (cpi["rx_gbpusd_60m"] - cpi["rx_gbpusd_5m"]),  # what it can still catch
    period=cpi["date"].dt.year.map(lambda y: "2019-2022" if y <= 2022 else "2023-2026"),
)
study = cpi.groupby("period").agg(releases=("date", "size"), first_5m=("first_5m", "mean"),
                                  next_55m=("next_55m", "mean"),
                                  next_55m_same_way=("next_55m", lambda x: (x > 0).mean()))
study.round(3)'''),
        ('code', '''ax = study[["first_5m", "next_55m"]].plot.bar(figsize=(7, 4), rot=0, width=0.7)
ax.set_ylabel("Avg GBP/USD move in the surprise direction (%)")
ax.set_xlabel("")
ax.set_title("UK CPI surprises: GBP/USD in the first 5 minutes and the 55 after")
ax.legend(["first 5 minutes", "next 55 minutes"])
plt.tight_layout()'''),
        ('md', '''Most of the move is in the first 5 minutes, which a strategy on 5-minute bars can't catch: it enters on the
next bar's open. But the pound kept drifting the same way over the following 55 minutes, weakly in 2019–2022
and more clearly since 2023. That is the idea to test: **follow the surprise for an hour**, against its mirror
image, **fade it**.

## 2. Two strategies, built in code

A strategy is a graph of blocks, the same as in the builder. This one: on the first bar after a UK CPI release,
buy GBP/USD if CPI beat the consensus, short it if it missed; close after 12 bars (an hour). The fade version swaps
buy and short.'''),
        ('code', '''def release_strategy(indicator, on_beat, on_miss, hold_bars=12, threshold=0.05):
    # On the first bar after `indicator` is released: `on_beat` ("buy"/"short") when actual - consensus >
    # threshold, `on_miss` when below -threshold; close after `hold_bars` bars.
    n = lambda i, t, d: {"id": i, "type": t, "position": {"x": 0, "y": 0}, "data": d}
    e = lambda a, b, h: {"id": f"{a}-{b}-{h}", "source": a, "target": b, "sourceHandle": "output", "targetHandle": h}
    nodes = [n("released", "macro", {"mode": "just_released", "indicator": indicator}),
             n("one", "value", {"value": 1}), n("is_release", "condition", {"operator": "equals"}),
             n("surprise", "macro", {"mode": "surprise_market", "indicator": indicator}),
             n("age", "position_age", {"unit": "bars"}), n("hold", "value", {"value": hold_bars - 1}),
             n("time_up", "condition", {"operator": "greater_than"}),
             n("exit", "action", {"action": "close", "size_pct": 100})]
    edges = [e("released", "is_release", "left"), e("one", "is_release", "right"),
             e("age", "time_up", "left"), e("hold", "time_up", "right"), e("time_up", "exit", "input")]
    for side, action, level, op in (("beat", on_beat, threshold, "greater_than"),
                                    ("miss", on_miss, -threshold, "less_than")):
        nodes += [n(f"{side}_level", "value", {"value": level}), n(side, "condition", {"operator": op}),
                  n(f"{side}_and", "logic", {"operator": "and"}),
                  n(f"{side}_act", "action", {"action": action, "size_pct": 100})]
        edges += [e("surprise", side, "left"), e(f"{side}_level", side, "right"),
                  e("is_release", f"{side}_and", "input"), e(side, f"{side}_and", "input"),
                  e(f"{side}_and", f"{side}_act", "input")]
    return {"nodes": nodes, "edges": edges}


def get_or_create(name, graph):
    mine = av.strategies()
    found = mine[mine["name"] == name] if len(mine) else mine
    return found.iloc[0]["id"] if len(found) else av.create_strategy(name, graph)["id"]


follow = get_or_create("UK CPI: follow the surprise on GBP/USD for 1 hour", release_strategy("gb-cpi-yoy", "buy", "short"))
fade = get_or_create("UK CPI: fade the surprise on GBP/USD for 1 hour", release_strategy("gb-cpi-yoy", "short", "buy"))'''),
        ('md', '''## 3. Backtest both, in two periods

FX runs are commission-free by default; the cost is the spread. Two pips is a conservative GBP/USD spread for the
minutes after a release (it's under one pip most of the day). Each run of 5-minute bars takes a few minutes.'''),
        ('code', '''def run(strategy, start, end=None, symbol="GBPUSD", spread_pips=2):
    return av.backtest(strategy, symbol, asset_type="fx", interval="5m", start=start, end=end,
                       options={"spread_pips": spread_pips})


def summary(bt):
    s, trades = bt.stats, pd.DataFrame(bt.stats["closed_trades"])
    return {"trades": s["total_trades"], "won": s["won_trades"],
            "win_rate": round(s["won_trades"] / s["total_trades"], 2),
            "avg_trade_pct": round(trades["pnl_pct"].mean(), 3), "return_pct": s["return_pct"],
            "max_drawdown_pct": round(s["max_drawdown_pct"], 2)}


PERIODS = {"2019-2022": ("2019-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", None)}
runs = {(name, period): run(sid, *dates)
        for name, sid in (("follow", follow), ("fade", fade)) for period, dates in PERIODS.items()}
pd.DataFrame({k: summary(bt) for k, bt in runs.items()}).T'''),
        ('code', '''# Every trade after the spread, added up: follow vs fade across both periods
fig, ax = plt.subplots(figsize=(10, 4))
for name, color in (("follow", "tab:blue"), ("fade", "tab:orange")):
    trades = pd.concat([pd.DataFrame(runs[(name, p)].stats["closed_trades"]) for p in PERIODS])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])
    ax.step(trades["exit_date"], trades["pnl_pct"].cumsum(), where="post", color=color, label=name)
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(pd.Timestamp("2023-01-01"), color="gray", ls="--", lw=0.8)
ax.set_ylabel("Sum of trade returns (%)")
ax.set_title("UK CPI on GBP/USD, 1-hour hold, 2-pip spread: follow vs fade")
ax.legend()
plt.tight_layout()'''),
        ('md', '''## 4. Stress the better one

A result that disappears when costs triple, or only works on one market, is probably noise. Three times the
spread (6 pips), and GBP/JPY: a pound move after UK CPI should show up there too.'''),
        ('code', '''checks = {
    "GBP/USD, 2 pips": runs[("follow", "2023-2026")],
    "GBP/USD, 6 pips": run(follow, "2023-01-01", spread_pips=6),
    "GBP/JPY, 2 pips": run(follow, "2023-01-01", symbol="GBPJPY"),
}
pd.DataFrame({k: summary(bt) for k, bt in checks.items()}).T'''),
        ('code', '''for (name, period), bt in runs.items():
    print(f"{name:7s} {period}  {bt.url}")
for name, bt in list(checks.items())[1:]:
    print(f"{name:16s} {bt.url}")'''),
        ('md', '''## Reading the result

- **Fading** loses in both periods: the pound doesn't snap back within the hour.
- **Following** is about flat in 2019–2022 and positive since 2023, in line with the event study. It still makes
  a little at three times the spread, and works on GBP/JPY too.
- But the edge per trade is small (a few hundredths of a percent), there are only ~40 trades per period, and it
  only showed up in the second half. That is "worth watching", not "trade it with size".

Next: get it as a live signal (`av.subscribe_signals(follow, "GBPUSD")`) and see whether it keeps working on new
releases, or try other holds and thresholds (`hold_bars`, `threshold`) on 2019–2022 first and check them on
2023–2026, never the other way round.'''),
    ],
    '05_custom_regimes.ipynb': [
        ('md', '''# Build your own macro regimes, point in time

Stack any indicators into regimes, see how each asset did in each one, turn it into an allocation, and get an
alert when the regime changes. Everything uses the numbers **as they were published at the time**; the same regimes
show up in the web builder at https://algovex.ai/regimes.'''),
        ('code', SETUP + '''
from algovex import indicator, market'''),
        ('md', '## 1. Inflation × labor market, since 1990'),
        ('code', '''r = (av.new_regime(start="1990-01-01")
       .threshold("Inflation", indicator("us-cpi-yoy"), cuts=[3], labels=["Low", "High"])
       .direction("Labor", indicator("us-unemployment-rate"), window=3, labels=["Improving", "Worsening"]))
res = r.apply(["^GSPC", "SPY", "TLT", "GLD"])
res'''),
        ('code', '''# Next month's return in each regime: annual return, vol, Sharpe, hit rate, drawdown, t-stats
res.stats[["periods", "annual_return", "annual_vol", "sharpe", "hit_rate", "max_drawdown", "vs_rest_t", "significant"]]'''),
        ('code', '''res.transitions.round(2)   # P(next month's regime | this month's)'''),
        ('code', '''# What SPY did around each switch (0 = the month the new regime was first known)
res.around_switches("SPY").round(1)'''),
        ('code', '''res.plot("SPY")
plt.tight_layout()'''),
        ('md', '''## 2. How much does revised data flatter it?

The same regime on today's revised numbers: the usual backtest. The gap is pure look-ahead.'''),
        ('code', '''rev = av.run_regime({**r.spec, "timing": "revised", "assets": ["SPY"]})
pit = res.stats.loc["SPY", "annual_return"]
pd.DataFrame({"as known then": pit, "revised data": rev.stats.loc["SPY", "annual_return"]})'''),
        ('md', '## 3. An HMM on several variables (fitted only on data known at each date)'),
        ('code', '''hmm = av.new_regime(start="1995-01-01").hmm(
    "Macro", [indicator("us-cpi-yoy"), indicator("us-unemployment-rate", "change", 6), market("^VIX")], states=3)
hmm_res = hmm.apply(["SPY", "TLT"])
hmm_res.share, hmm_res.current'''),
        ('md', '## 4. Turn it into an allocation, save it, and get alerts'),
        ('code', '''r.allocate({"Low · Improving": "SPY", "Low · Worsening": {"SPY": 0.6, "TLT": 0.4},
            "High · Improving": {"SPY": 0.5, "GLD": 0.5}, "High · Worsening": {"GLD": 0.6, "TLT": 0.4}}, cost_bps=5)
alloc = r.apply(["SPY", "TLT", "GLD"])
pd.DataFrame({k: alloc.allocation[k] for k in ("strategy", "benchmark", "equal_weight")}).T'''),
        ('code', '''alloc.allocation_curves.plot(logy=True, figsize=(11, 4), title="Allocation vs buy and hold (growth of 100)")
plt.tight_layout()'''),
        ('code', '''# Saved regimes appear in the web app too; alerts=True emails you when the regime changes
r.save("Inflation x labor (notebook)", alerts=True)
av.regimes()[["id", "name", "current_regime", "created_via"]]'''),
        ('code', '''# What the regime history looked like on a past date (only data published by then)
r.series(as_of="2020-03-31").tail()'''),
    ],
    '06_replicating_abdv_on_first_prints.ipynb': [
        ('md', '''# Do surprises move FX? A classic study, on first prints vs revised data

Andersen, Bollerslev, Diebold and Vega (2003, *American Economic Review*, "Micro Effects of Macro Announcements")
showed that exchange rates jump within minutes of US releases, in proportion to the **standardized surprise**:
(actual − survey expectation) / the standard deviation of those surprises.

This notebook reruns the core test on 2019 onward for five US releases and three assets, using the 5-minute
reaction from the minute before the print. Then it asks the question a backtest has to ask: what if you had
used **today's revised numbers** instead of what was actually published on the day?

Needs Pro + Data (`panel`). Expectations here are the economist consensus, as in the paper.'''),
        ('code', SETUP + '''
import numpy as np'''),
        ('md', '## 1. Every release since 2019: first print, consensus and the market reaction'),
        ('code', '''CODES = ["us-nonfarm-payrolls", "us-cpi-mom", "us-core-cpi-mom", "us-retail-sales-mom", "us-ppi-mom"]
ASSETS = ["eurusd", "usdjpy", "gold"]

panel = av.panel(CODES, start="2019-01-01", reactions=True)
rel = panel.dropna(subset=["actual", "consensus", "rx_eurusd_5m"]).copy()
rel[["date", "indicator", "release_period", "actual", "consensus", "rx_eurusd_5m", "rx_usdjpy_5m", "rx_gold_5m"]].tail()'''),
        ('md', '''## 2. Today's revised value for the same periods

`av.series(code)` returns each period as it stands today. Joined on the period each release reported, it gives the
"revised" actual a typical backtest would use.'''),
        ('code', '''frames = []
for code, g in rel.groupby("indicator"):
    today = av.series(code, start="2018-12-01")
    frames.append(g.assign(revised=g["release_period"].map(today)))
rel = pd.concat(frames).dropna(subset=["revised"])

flips = rel.assign(flip=np.sign(rel["actual"] - rel["consensus"]) != np.sign(rel["revised"] - rel["consensus"]))
flips.groupby("indicator")["flip"].agg(releases="size", surprise_changed_sign="sum")'''),
        ('md', '''## 3. The test: 5-minute move on the standardized surprise

For each release and asset, a regression of the 5-minute % move on the standardized surprise. The slope is the move
per one standard deviation of surprise; R² is how much of the move the surprise explains. The scale is the same
(first-print surprises) for both rows, so only the actual changes.'''),
        ('code', '''def fit(x, y):
    ok = x.notna() & y.notna()
    slope = np.polyfit(x[ok], y[ok], 1)[0]
    return ok.sum(), slope, np.corrcoef(x[ok], y[ok])[0, 1] ** 2

rows = []
for code, g in rel.groupby("indicator"):
    scale = (g["actual"] - g["consensus"]).std()
    for data, col in (("first print", "actual"), ("revised today", "revised")):
        z = (g[col] - g["consensus"]) / scale
        for asset in ASSETS:
            n, slope, r2 = fit(z, g[f"rx_{asset}_5m"])
            rows.append({"release": code, "asset": asset, "data": data, "n": n, "slope_pct_per_sd": slope, "r2": r2})
res = pd.DataFrame(rows)
res.pivot_table(index=["release", "asset"], columns="data", values="r2").round(2)'''),
        ('code', '''r2 = res.pivot_table(index=["release", "asset"], columns="data", values="r2")
ax = r2.plot.barh(figsize=(8, 6), width=0.8)
ax.set_xlabel("R², 5-minute move on the standardized surprise")
ax.set_title("How much of the move the surprise explains")
plt.tight_layout()'''),
        ('md', '''## 4. Is bad news bigger than good news?

The paper found asymmetric responses: negative surprises moved the dollar more than positive ones of the same size.
Here, the slope for surprises below and above expectations (first prints, EUR/USD).'''),
        ('code', '''asym = []
for code, g in rel.groupby("indicator"):
    z = (g["actual"] - g["consensus"]) / (g["actual"] - g["consensus"]).std()
    for side, mask in (("below expectations", z < 0), ("above expectations", z > 0)):
        n, slope, _ = fit(z[mask], g.loc[mask, "rx_eurusd_5m"])
        asym.append({"release": code, "side": side, "n": n, "slope_pct_per_sd": slope})
pd.DataFrame(asym).pivot_table(index="release", columns="side", values=["slope_pct_per_sd", "n"]).round(3)'''),
        ('md', '''## What to take from it

- The surprise explains a real share of the first five minutes for CPI, core CPI and payrolls (R² about 0.25-0.35
  on first prints). PPI and retail sales explain little on their own: they often share the minute with other
  releases, and the market watches other parts of them.
- On today's revised numbers CPI loses a large part of that fit (EUR/USD R² 0.35 → 0.20): seasonal-factor
  revisions change monthly prints after the fact, and about a third of the CPI surprises since 2019 have a
  different sign on revised data. A backtest on revised data tests a number the market never saw.
- Payrolls change less (0.30 → 0.27): the revisions are large in jobs, but fewer of them flip the sign of the
  surprise (11 of 56). PPI fits slightly better on revised data, but explains under a tenth of the move either way.
- Asymmetry: for CPI, cooler-than-expected prints (bad news for the dollar) move EUR/USD 3-5 times more per
  standard deviation than hotter ones, in line with the paper. For payrolls it's the other way round here: strong
  reports moved it more. Small samples (16-43 per side), so treat the slopes as rough.

Next: the minute-by-minute paths for each group are on https://algovex.ai/calendar/reactions, and notebook 04
turns a rule like this into a backtest.

*Minute bars from Dukascopy (bid). Past reactions don't promise future ones. Not investment advice.*'''),
    ],
    '07_why_mexico_pays_more.ipynb': [
        ('md', '''# Why does Mexico pay ~4 points more than the US to borrow for 10 years?

Mexico's 10-year peso bond yields about 4 percentage points more than the US Treasury. This notebook splits that
gap into what is **expected inflation** and what is **real return** (from Mexico's inflation-linked Udibonos), then
asks how far the usual drivers (policy-rate and inflation gaps, peso volatility, global risk appetite, US real yields)
explain where the spread sits today.

Everything comes from `av.spread("MX")`, the same numbers as the
[Mexico spread page](https://algovex.ai/economic-calendar/bond-spreads/mexico-us-10-year/). Needs Pro (Pro + Data
adds every input row, to refit the model yourself). Swap `"MX"` for any country in `av.spreads()`.'''),
        ('code', SETUP),
        ('md', '## 1. Every spread vs the US, widest first'),
        ('code', '''board = av.spreads()
board[["name", "date", "spread", "fair", "verdict"]].head(12)'''),
        ('md', '## 2. Mexico since 2001: where today sits in its own history'),
        ('code', '''mx = av.spread("MX")
d = mx["describe"]
print(f"{mx['name']}: {d['spread']:.2f} pts on {d['date']} (own {d['own']:.2f}%, US {d['us']:.2f}%)")
print(f"Range since {d['start']}: {d['min']:.2f} to {d['max']:.2f}; mean {d['mean']:.2f}; "
      f"today is at the {d['percentile']:.0f}th percentile; 12-month change {d['change_12m']:+.2f}")
ax = mx["history"]["spread"].plot(figsize=(10, 4), title="Mexico 10-year minus US 10-year (percentage points)")
ax.axhline(d["mean"], ls="--", c="grey", lw=1)
plt.show()'''),
        ('md', '''## 3. How much of the gap is inflation?

Mexico also auctions inflation-linked bonds (Udibonos). Nominal yield minus real yield is the inflation the market
prices in (the breakeven); the US equivalent comes from TIPS. So the spread splits into a **breakeven gap** (Mexico is
expected to inflate faster) and a **real gap** (extra real return investors demand to hold pesos).'''),
        ('code', '''split = pd.DataFrame(mx["split"]["history"]).assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")
split[["breakeven_gap", "real_gap"]].plot.area(figsize=(10, 4), title="Spread = breakeven gap + real gap (pts)")
plt.show()
latest = mx["split"]["latest"]
print(f"Latest: {latest['spread']:.2f} = {latest['breakeven_gap']:.2f} expected-inflation gap + "
      f"{latest['real_gap']:.2f} real gap")'''),
        ('md', '''## 4. What the drivers say the spread "should" be

A regression across every auction (peer model) maps the drivers to a fair value. `contributions` shows how each
driver pushes today's spread above or below its long-run average; `fair` compares the model with the market. The
`checklist` and `verdict` say how far to trust the model for this country: read them before the number.'''),
        ('code', '''contrib = pd.DataFrame(mx["contributions"]).set_index("label")
contrib["effect"].sort_values().plot.barh(figsize=(8, 3), title="Push vs average spread (pts)")
plt.show()
f = mx["fair"]
print(f"Fair value {f['value']:.2f} vs actual {f['actual']:.2f} (gap {f['gap']:+.2f}, typical band +/-{f['band']:.2f})")
print("Verdict:", mx["verdict"])
pd.DataFrame(mx["checklist"])[["label", "ok", "detail"]]'''),
        ('md', '''## 5. (Pro + Data) Refit it yourself

`download` holds every input row as published on the day (and `observations_revised` on revised CPI): refit the
model, try other drivers, or test it out of sample.'''),
        ('code', '''if isinstance(mx.get("download"), pd.DataFrame):
    import numpy as np
    obs = mx["download"].dropna()
    X = np.column_stack([np.ones(len(obs))] + [obs[k] for k in ["infl_gap", "pol_gap", "fx_vol", "vix", "us_real"]])
    beta, *_ = np.linalg.lstsq(X, obs["spread"], rcond=None)
    print(dict(zip(["const", "infl_gap", "pol_gap", "fx_vol", "vix", "us_real"], beta.round(3))))
else:
    print("Locked on this plan:", list(mx["locked"]))'''),
    ],
}


def cell(kind, source):
    lines = source.strip('\n').splitlines(keepends=True)
    if kind == 'md':
        return {'cell_type': 'markdown', 'metadata': {}, 'source': lines}
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines}


def build(names=None):
    """Write the notebooks (only `names` when given: rebuilding a notebook drops its executed outputs)."""
    for name, cells in NOTEBOOKS.items():
        if names and name not in names:
            continue
        nb = {'cells': [cell(k, s) for k, s in cells], 'nbformat': 4, 'nbformat_minor': 5,
              'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                           'language_info': {'name': 'python'}}}
        (HERE / name).write_text(json.dumps(nb, indent=1) + '\n')
        print('wrote', name)


def patch_setup(names=None):
    """Swap the old setup cell for SETUP in executed notebooks without dropping their outputs."""
    for name in NOTEBOOKS:
        path = HERE / name
        if (names and name not in names) or not path.exists():
            continue
        nb = json.loads(path.read_text())
        for c in nb['cells']:
            src = ''.join(c['source'])
            if c['cell_type'] == 'code' and src.startswith(OLD_SETUP_START):
                rest = src.split('av = algovex.Client()', 1)[1].split('\n', 1)
                c['source'] = cell('code', SETUP + ('\n' + rest[1] if len(rest) > 1 else ''))['source']
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')  # as nbconvert writes them
        print('patched', name)


if __name__ == '__main__':
    import sys
    build(sys.argv[1:] or None)
