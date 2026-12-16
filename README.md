# algovex

Python client for [Algovex](https://algovex.ai/data-api): economic releases captured seconds after publication,
consensus with sources, Kalshi/Polymarket implied values, point-in-time history (what was known on any date,
no later revisions), and backtests. Everything comes back as pandas DataFrames.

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
| `series(code, as_of=)` | values by period as they stood on `as_of` (a `pd.Series`) |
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
| `backtest(strategy, symbol, start, end=, asset_type=, interval=, ..., wait=True)` | a `Backtest`: `.stats`, `.equity()`, `.trades()`, `.url` |
| `get_backtest(id)`, `backtests()` | one run, or your recent runs |

Pro: 10 API backtests a day, one at a time. Pro + Data: 100 a day, two at a time.

## Errors and limits

Errors raise `algovex.AuthenticationError` (401), `PermissionDenied` (403, needs a higher plan), `NotFound` (404),
`RateLimited` (429) or `AlgovexError`; `.detail` has the API's message. Hitting the per-minute request limit waits and
retries (up to `max_retries`); daily limits and backtest limits raise straight away. `av.rate_limit` holds the
`X-RateLimit-*` headers of the last response.

Example notebooks (point-in-time panel, CPI surprise vs USD/JPY, prediction-market odds vs outcomes, backtests by
API): [examples/](https://github.com/algovex/algovex-python/tree/main/examples).

## Development

```bash
pip install -e .
python -m unittest discover -s tests
python examples/build_notebooks.py   # regenerates the notebooks (without outputs)
```
