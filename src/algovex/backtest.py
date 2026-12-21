import time

import pandas as pd

from .errors import BacktestFailed, Timeout

POLL_SECONDS = (1, 2, 3, 5)  # then every 5 s


class Backtest:
    """A queued or finished backtest. `stats` holds the results once status is 'completed'."""

    def __init__(self, client, data):
        self._client = client
        self._update(data)

    def _update(self, data):
        self.data = data
        self.id = data['id']
        self.status = data['status']
        self.stats = data.get('stats')
        self.error = data.get('error')
        self.url = data.get('url')

    def __repr__(self):
        ret = f' return={self.stats.get("return_pct")}%' if self.stats else ''
        return f'<Backtest {self.id} {self.data.get("symbol")} {self.status}{ret}>'

    @property
    def done(self):
        return self.status in ('completed', 'failed')

    def refresh(self, include=None):
        params = {'include': include} if include else {}
        self._update(self._client.get(f'/v1/backtests/{self.id}/', **params)['data'])
        return self

    def wait(self, timeout=900, raise_on_failure=True):
        """Poll until the run finishes (backtests usually take seconds to a few minutes)."""
        deadline = time.monotonic() + timeout
        polls = 0
        while not self.done:
            if time.monotonic() > deadline:
                raise Timeout(408, f'Backtest {self.id} still {self.status} after {timeout} s; '
                                   'it keeps running, call .wait() again.')
            time.sleep(POLL_SECONDS[min(polls, len(POLL_SECONDS) - 1)])
            polls += 1
            self.refresh()
        if self.status == 'failed' and raise_on_failure:
            raise BacktestFailed(500, self.error or 'Backtest failed.', self.data)
        return self

    def trades(self):
        """Fills: date, action, price, symbol (and whatever else the engine recorded)."""
        rows = self.refresh(include='trades').data.get('trades') or []
        df = pd.DataFrame(rows)
        if 'date' in df:
            df['date'] = pd.to_datetime(df['date'])
        return df

    def robustness(self):
        """Does the result survive real life? A dict: costs (1x/2x/3x), drop_best (without the 5 best trades),
        halves (first vs second half of the trades, with t), years, and verdict (plain-words warnings; empty when it
        passed every check). Worked out from the run's own trades, so it is instant."""
        return self.refresh(include='robustness').data.get('robustness') or {}

    def equity(self):
        """Equity curve indexed by date: value (the strategy) and benchmark (buy and hold)."""
        rows = self.refresh(include='equity').data.get('equity_curve') or []
        df = pd.DataFrame(rows)
        if 'date' in df:
            df = df.set_index(pd.to_datetime(df['date'])).drop(columns='date')
        return df
