# algovex

Python client for [Algovex](https://algovex.ai/data-api): economic releases captured seconds after publication,
consensus with sources, Kalshi/Polymarket implied values, point-in-time history (what was known on any date,
no later revisions), and backtests. Everything comes back as pandas DataFrames.
Full API reference (each endpoint with its SDK method), limits and changelog: https://algovex.ai/docs

```bash
pip install algovex
export ALGOVEX_API_KEY=avx_...   # create one at https://algovex.ai/data-api
```

```python
import algovex
av = algovex.Client()

# Every US CPI first print since 2019: actual, consensus, our forecast, market-implied, surprise
cpi = av.releases("us-cpi-mom", start="2019-01-01")

# Payrolls exactly as the data stood on 1 June 2024 (no later revisions)
nfp = av.series("us-nonfarm-payrolls", as_of="2024-06-01")

# What was known on each CPI release day, next to how EURUSD and SPY moved (Pro + Data)
panel = av.panel("us-cpi-mom", start="2019-01-01", prices=["EURUSD", "SPY"], reactions=True)
panel[["surprise", "eurusd_ret_1d", "spy_fwd_1d", "rx_eurusd_60m"]].corr()

# Prediction-market odds before each release
odds = av.odds_history("us-cpi-mom", start="2025-01-01")

# Run a backtest and get the results
strategy = av.strategies(defaults=True).iloc[0]
bt = av.backtest(strategy, "SPY", start="2018-01-01")     # waits until it finishes
bt.stats["sharpe_ratio"], bt.equity().tail(), bt.trades().head()
```

## Data

| Method | Returns |
|---|---|
| `indicators(country=, category=, type=)` | every indicator: code, name, unit, importance, history coverage |
| `indicator(code)` | one indicator with its last and next release |
| `calendar(start, end, country=, importance=)` | scheduled and past releases (long ranges are split for you) |
| `releases(indicator, start=, end=, kind=)` | release history (pages followed for you) |
| `release(id)`, `releases_by_id(ids)` | full detail: consensus sources, odds by outcome |
| `updates(since=)` | releases captured since a time; poll with `df.attrs["server_time"]` |
| `series(code, as_of=)` | values by period as they stood on `as_of` (a `pd.Series`; `attrs['first_print_periods']` marks a print released that day) |
| `panel(indicators, start=, end=, freq=, prices=, reactions=)` | point-in-time panel (Pro + Data) |
| `odds_history(code, start=, end=, venue=)` | Kalshi/Polymarket snapshots before each release |
| `surprise_index(country=, kind=, basis=)` | daily surprise index |
| `bulk_releases(country=, indicator=, kind=)` | every released print (Pro + Data) |
| `usage()` | your plan, limits and requests per day |

## Backtests

| Method | Returns |
|---|---|
| `strategies(defaults=False)` | your strategies (plus the public library with `defaults=True`) |
| `strategy(id)` | one strategy with its graph |
| `create_strategy(name, graph)` | save a strategy from a graph |
| `backtest(strategy, symbol, start, end=, asset_type=, interval=, ..., wait=True)` | a `Backtest`: `.stats`, `.equity()`, `.trades()`, `.robustness()`, `.url` |
| `get_backtest(id)`, `backtests()` | one run, or your recent runs |

`bt.robustness()` checks the result without a rerun: 2x/3x costs, without the 5 best trades, first vs second
half (with t), profit by year, and `verdict`, a list of plain-words warnings (empty when it passed everything).

Pro: 10 API backtests a day, one at a time. Pro + Data: 100 a day, two at a time.

## Before the release: markets vs consensus

```python
av.scanner(days=14)       # upcoming releases where Kalshi/Polymarket and the consensus disagree, with the market's record
s = av.create_study(["us-cpi-mom", "us-initial-claims"], name="Inflation & claims")
av.study(s["id"])         # market vs consensus vs our forecast, calibration, next release; updates after every print
```

| Method | Returns |
|---|---|
| `scanner(days=14)` | upcoming priced releases: consensus, market-implied, forecast, gap, P(above/below consensus), past hit rate |
| `create_study(indicators, name=, since=, notify=)`, `studies()`, `study(id)`, `delete_study(id)` | saved studies |

## Custom regimes

Split history by any variables, stack the splits, and see how assets did in each regime, on data as it was known at
the time. The same saved list as the web builder at https://algovex.ai/regimes.

```python
from algovex import indicator, market

r = (av.new_regime(start="1990-01-01")
       .threshold("Inflation", indicator("us-cpi-yoy"), cuts=[3], labels=["Low", "High"])
       .hmm("Risk", [market("^VIX"), market("SPY", "pct_change", 12)], states=2))
res = r.apply(["SPY", "TLT", "GLD"])
res.stats          # asset x regime: annual return, vol, Sharpe, hit rate, drawdown, t-stats, forward returns
res.timeline       # the regime on each date
res.transitions    # P(next regime | this regime)
r.save("Inflation x risk")

av.regimes()                  # saved in the web app or here
av.regime(7).apply()          # re-run on fresh data
fund = av.upload_series("My fund", returns_series, kind="returns")
av.regime(7).apply(["SPY", f"user:{fund}"])
```

## Live signals at release time

When an economic release a strategy trades on comes out, we run the strategy on live bars and send each trade it
makes about two minutes after the bar closes: in-app, by email, and as a signed POST to your webhook.

```python
sub = av.subscribe_signals(strategy, "XAUUSD", interval="5m", webhook_url="https://you.example.com/hook")
sub["secret"]            # verify X-Algovex-Signature with it
av.signals()             # the latest signals: action, price, bar_close, the release that triggered it
```

| Method | Returns |
|---|---|
| `subscribe_signals(strategy, symbol, interval=, asset_type=, email=, webhook_url=)` | the subscription (with its signing secret) |
| `signal_subscriptions()`, `update_signal_subscription(id, ...)`, `unsubscribe_signals(id)` | manage them |
| `signals()` | your 50 latest signals |

Pro: 3 strategies on signals, Pro + Data: 20. The strategy needs a Macro block (e.g. the "Trade the CPI surprise"
library strategies).

## Research shortcuts (0.4.0)

```python
with av.as_of("2023-06-01"):                 # every call sees that day's view
    cpi = av.series("us-cpi-mom")
    hist = av.releases("us-cpi-mom", start="2019-01-01")

av.next_releases("usdjpy")                   # what's coming that moves USD/JPY, biggest typical move first
w = av.blackouts(["us-cpi-mom", "us-nonfarm-payrolls"], start="2024-01-01", before=30, after=60)
bars = algovex.blackout(bars, w)             # drop bars around releases ('keep' or 'flag' also work)
av.compare(["us-cpi-yoy", "gb-cpi-yoy", "ez-hicp-flash-yoy"])   # same release across countries, by period
av.market_venues("us-cpi-mom")               # Kalshi vs Polymarket track record + current disagreements
av.on_release("us-cpi-mom", lambda r: print(r["actual"], r["consensus"]))  # polls every 5 s; Ctrl-C to stop

av = algovex.Client(cache=True)              # keep answers on disk (12 h; past as_of answers for good)
```

## Release-day replay

```python
r = av.replay("us-nonfarm-payrolls", "2026-12-04")   # or av.replay(release_id=3803)
r["timeline"]    # consensus sources, market expectation 48h..close, our capture (latency), moves, corrections
r["paths"]       # % move minute 0-60 per asset, and '<asset>_avg' = average past reaction in the same surprise group
r["tradeable"]   # how much of the first hour was left after the first whole minute past our capture
```

## Central banks, statements and speeches (0.7.0)

```python
av.central_banks()                                   # every bank: rate, last/next decision, market odds
fed = av.central_bank("us-fed-rate-decision")        # decisions: rate, move_bp, vote, market_p, tone
av.statement("us-fed-rate-decision", "2026-12-09")   # the statement vs the last one, word by word, with its tone
av.tone_history()                                    # statement tone per meeting (-2 dovish .. +2 hawkish) + change
sp = av.speeches(speaker="powell", start="2024-01-01")   # Fed Board speeches + testimony with tone
av.speech(sp["id"].iloc[0])["paragraphs"]            # the full text
```

Tone is scored from the text after it is published, with every supporting quote checked against the text; use it
from the statement or speech time on, not before. Method and validation: https://algovex.ai/economic-calendar/speeches/#method

## Bond spreads and source status (0.8.0)

```python
av.spreads()                           # every 10-year spread vs the US: spread, fair value, verdict (widest first)
mx = av.spread("MX")                   # one country's Spread Decoder (dict)
mx["history"]                          # DataFrame by date: spread, own and US yields
mx["split"]["latest"]                  # spread = expected-inflation (breakeven) gap + real gap
mx["fair"], mx["contributions"]        # the peer model's fair value and what pushes it
mx["download"]                         # Pro + Data: every input row as published, to refit the model

av.status()                            # agencies with an outage, a failing feed or a missing calendar, in plain words
av.calendar(start="2027-01-04")["source_status"]   # the same, on each release still waiting
```

`status()` works on free keys. An empty frame means every source is answering.

## Corrections, schedule changes and feedback (0.8.1)

```python
av.corrections(since="2026-12-01")     # values changed after we published them: old, new, reason, when
av.schedule_changes()                  # releases that moved, changed time or left the agency calendar (last 30 days)
av.feedback("Please add Brazil's unemployment rate", kind="missing_data", about="BR")   # straight to the team
```

`feedback()` is free on every plan (10 messages a day). It is the same inbox as the feedback button on the site.

## FOMC minutes (0.9.0)

```python
m = av.fomc_minutes(start="2026-01-01")   # by publication date: meeting_date, words, tone (-2 dovish .. +2 hawkish)
m[["meeting_date", "tone", "tone_label"]]
doc = av.fomc_minutes_text("2026-12-30")  # sections, policymakers' discussion and policy actions first
```

Minutes come out three weeks after each meeting at 14:00 ET; tone is scored from the policymakers' discussion once
they are published. Free keys too (within the plan's history).

## Errors and limits

Errors raise `algovex.AuthenticationError` (401), `PermissionDenied` (403, needs a higher plan), `NotFound` (404),
`RateLimited` (429) or `AlgovexError`; `.detail` has the API's message. Hitting the per-minute request limit waits and
retries (up to `max_retries`); daily limits and backtest limits raise straight away. `av.rate_limit` holds the
`X-RateLimit-*` headers of the last response.

## Example notebooks

Run them in Colab (the first cell installs `algovex` and asks for your key) or download them from
[examples/](https://github.com/Algovex/algovex-python/tree/main/examples). Notebooks that call `panel` need Pro + Data.

| Notebook | What it shows | |
|---|---|---|
| [What was known on any date](examples/01_point_in_time_in_one_call.ipynb) | Payrolls as first published vs today, and a point-in-time panel in one call. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/01_point_in_time_in_one_call.ipynb) |
| [CPI surprises and USD/JPY](examples/02_cpi_surprise_and_usdjpy.ipynb) | Every CPI surprise since 2019 against the move 5 minutes to 5 days later. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/02_cpi_surprise_and_usdjpy.ipynb) |
| [Prediction markets vs outcomes](examples/03_prediction_market_odds_vs_outcomes.ipynb) | Kalshi/Polymarket vs the consensus: errors and calibration. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/03_prediction_market_odds_vs_outcomes.ipynb) |
| [Backtest by API](examples/04_backtest_by_api.ipynb) | A UK CPI rule on GBP/USD, split in two periods, at 3x costs and on another market. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/04_backtest_by_api.ipynb) |
| [Custom regimes](examples/05_custom_regimes.ipynb) | Inflation x labor regimes, the revised-data gap, an HMM and an allocation. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/05_custom_regimes.ipynb) |
| [Do surprises move FX? (first prints vs revised)](examples/06_replicating_abdv_on_first_prints.ipynb) | Andersen, Bollerslev, Diebold & Vega (2003) rerun since 2019: CPI surprises explain 35% of the 5-minute EUR/USD move on first prints, 20% on revised data. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/06_replicating_abdv_on_first_prints.ipynb) |
| [Why does Mexico pay ~4 points more than the US?](examples/07_why_mexico_pays_more.ipynb) | The 10-year spread split into expected inflation and real return, and what the drivers say it should be. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Algovex/algovex-python/blob/main/examples/07_why_mexico_pays_more.ipynb) |

## Development

```bash
pip install -e .
python -m unittest discover -s tests
python examples/build_notebooks.py   # regenerates the notebooks (without outputs)
```
