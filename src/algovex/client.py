"""
The Algovex client: macro data (first prints, consensus, prediction-market odds, point-in-time history) and
backtests, as pandas DataFrames.

    import algovex
    av = algovex.Client()                    # reads ALGOVEX_API_KEY
    cpi = av.releases("us-cpi-mom", start="2019-01-01")
    panel = av.panel(["us-cpi-mom", "us-nonfarm-payrolls"], start="2019-01-01", prices=["EURUSD", "SPY"])
"""
import io
import os
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests

from . import __version__
from .backtest import Backtest
from .errors import AlgovexError, AuthenticationError, NotFound, PermissionDenied, RateLimited

DEFAULT_BASE_URL = 'https://algovex.ai/api'
CALENDAR_CHUNK_DAYS = 400  # the calendar endpoint's longest range per request
IDS_PER_REQUEST = 100


def _date(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.strftime('%Y-%m-%d')
    raise TypeError(f'Expected a date or YYYY-MM-DD string, got {value!r}')


def _csv(value):
    """'a,b' / ['a', 'b'] -> 'a,b'; None stays None."""
    if value is None or isinstance(value, str):
        return value
    return ','.join(str(v) for v in value)


def _frame(rows, dates=(), datetimes=()):
    df = pd.DataFrame(rows)
    for col in dates:
        if col in df:
            df[col] = pd.to_datetime(df[col])
    for col in datetimes:
        if col in df:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


RELEASE_DATES = ('release_date', 'reference_period')
RELEASE_DATETIMES = ('scheduled_at', 'first_seen_at')


class Client:
    """One API key for both the data API and the backtest API.

    api_key: an `avx_...` key from https://algovex.ai/data-api (default: the ALGOVEX_API_KEY environment variable).
    max_retries: times to wait and retry when the per-minute request limit is hit (daily and backtest limits
    are raised as RateLimited straight away).
    """

    def __init__(self, api_key=None, base_url=None, timeout=60, max_retries=3, session=None):
        self.api_key = api_key or os.environ.get('ALGOVEX_API_KEY')
        if not self.api_key:
            raise AuthenticationError(401, 'No API key: pass api_key=... or set ALGOVEX_API_KEY. '
                                           'Create one at https://algovex.ai/data-api.')
        self.base_url = (base_url or os.environ.get('ALGOVEX_BASE_URL') or DEFAULT_BASE_URL).rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({'Authorization': f'Bearer {self.api_key}',
                                     'User-Agent': f'algovex-python/{__version__}'})
        self.rate_limit = {}  # X-RateLimit-* headers from the last response

    def __repr__(self):
        return f'<algovex.Client {self.base_url}>'

    # ── transport ─────────────────────────────────────────────────────────

    def request(self, method, path, params=None, json=None, raw=False):
        """Call any endpoint: `path` relative to the API root, e.g. '/macro/v1/usage/'. Returns the decoded
        JSON (or the response itself with raw=True). Errors raise AlgovexError subclasses."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.base_url + path
        for attempt in range(self.max_retries + 1):
            resp = self.session.request(method, url, params=params, json=json, timeout=self.timeout)
            self.rate_limit = {k: v for k, v in resp.headers.items() if k.lower().startswith('x-ratelimit')}
            if resp.status_code == 429 and resp.headers.get('Retry-After') and attempt < self.max_retries:
                time.sleep(min(float(resp.headers['Retry-After']), 60) + 0.5)
                continue
            break
        if resp.status_code >= 400:
            self._raise(resp)
        if resp.status_code == 204:
            return None
        return resp if raw else resp.json()

    def get(self, path, **params):
        return self.request('GET', path, params=params)

    @staticmethod
    def _raise(resp):
        try:
            body = resp.json()
        except ValueError:
            body = {'detail': resp.text[:500]}
        detail = body.get('detail', body) if isinstance(body, dict) else body
        cls = {401: AuthenticationError, 403: PermissionDenied, 404: NotFound}.get(resp.status_code, AlgovexError)
        if resp.status_code == 429:
            retry = resp.headers.get('Retry-After')
            raise RateLimited(429, detail, body, retry_after=float(retry) if retry else None)
        raise cls(resp.status_code, detail, body)

    # ── data API ──────────────────────────────────────────────────────────

    def indicators(self, country=None, category=None, type=None):
        """Every indicator we track: code, name, country, unit, importance, history coverage."""
        body = self.get('/macro/v1/indicators/', country=_csv(country), category=_csv(category), type=type)
        return pd.DataFrame(body['data'])

    def indicator(self, code):
        """One indicator with its history coverage and last/next release (dict)."""
        return self.get(f'/macro/v1/indicators/{code}/')['data']

    def calendar(self, start=None, end=None, country=None, importance=None):
        """Scheduled and past releases between two dates (New York dates, end inclusive). Long ranges are fetched
        in 400-day pieces."""
        params = {'country': _csv(country), 'importance': importance}
        if not (start and end):
            body = self.get('/macro/v1/calendar/', start=_date(start), end=_date(end), **params)
            return _frame(body['data'], RELEASE_DATES, RELEASE_DATETIMES)
        lo, hi = pd.Timestamp(_date(start)).date(), pd.Timestamp(_date(end)).date()
        rows, seen = [], set()
        while lo <= hi:
            to = min(hi, lo + timedelta(days=CALENDAR_CHUNK_DAYS))
            for r in self.get('/macro/v1/calendar/', start=lo.isoformat(), end=to.isoformat(), **params)['data']:
                if r['id'] not in seen:
                    seen.add(r['id'])
                    rows.append(r)
            lo = to + timedelta(days=1)
        return _frame(rows, RELEASE_DATES, RELEASE_DATETIMES)

    def releases(self, indicator, start=None, end=None, kind='initial'):
        """Release history: first prints as published on the day, consensus, our forecast, prediction-market
        implied values and surprises. `indicator` is one code or a list (up to 20). Follows pagination."""
        params = {'indicator': _csv(indicator), 'start': _date(start), 'end': _date(end), 'kind': kind}
        rows, seen = [], set()
        while True:
            body = self.get('/macro/v1/releases/', **params)
            for r in body['data']:
                if r['id'] not in seen:
                    seen.add(r['id'])
                    rows.append(r)
            meta = body.get('meta', {})
            if not meta.get('truncated') or meta.get('next_start') == params['start']:
                break
            params['start'] = meta['next_start']
        df = _frame(rows, RELEASE_DATES, RELEASE_DATETIMES)
        df.attrs['meta'] = {k: v for k, v in body.get('meta', {}).items() if k in ('notice', 'history_limited_from')}
        return df

    def release(self, release_id):
        """One release in full: summary, every consensus source, prediction-market odds by outcome (dict)."""
        return self.get(f'/macro/v1/releases/{int(release_id)}/')['data']

    def releases_by_id(self, ids):
        """Full detail for many releases (100 per request), as a list of dicts like release()."""
        ids = [int(i) for i in ids]
        out = []
        for i in range(0, len(ids), IDS_PER_REQUEST):
            out += self.get('/macro/v1/releases/', ids=_csv(ids[i:i + IDS_PER_REQUEST]))['data']
        return out

    def updates(self, since=None):
        """Releases captured since `since` (ISO datetime or datetime; default: 10 minutes ago, at most 2 days).
        Poll with df.attrs['server_time'] as the next `since`."""
        if isinstance(since, datetime):
            since = since.isoformat()
        body = self.get('/macro/v1/updates/', since=since)
        df = _frame(body['data'], RELEASE_DATES, RELEASE_DATETIMES)
        df.attrs['server_time'] = body['meta']['server_time']
        return df

    def series(self, indicator, as_of=None, start=None, end=None):
        """The indicator's values by period exactly as they stood at the end of `as_of` (default today), before
        any later revisions. Returns a pandas Series indexed by period."""
        body = self.get(f'/macro/v1/series/{indicator}/', as_of=_date(as_of), start=_date(start), end=_date(end))
        points = body['data']
        s = pd.Series([p['value'] for p in points], index=pd.to_datetime([p['period'] for p in points]),
                      name=indicator, dtype='float64')
        s.index.name = 'period'
        s.attrs['meta'] = body['meta']
        # A print released on `as_of` itself comes from the release (source 'first_print'), not the vintage store.
        s.attrs['first_print_periods'] = [p['period'] for p in points if p.get('source') == 'first_print']
        return s

    def panel(self, indicators, start=None, end=None, freq='release', prices=None, reactions=False):
        """Point-in-time panel (Pro + Data): for each indicator and date, what was known at the end of that day,
        plus the last first print with consensus, market-implied value and surprise.

        freq: 'release' (each release day), 'daily', 'weekly' (Fridays) or 'monthly' (month ends).
        prices: up to 5 symbols ('SPY', '^GSPC', 'EURUSD', 'GC=F', 'BTC-USD') -> <sym>_close, _ret_1d, and
            _fwd_1d / _fwd_5d (% move to 1 and 5 closes later: outcomes, not known on the date).
        reactions: add our measured intraday moves on each release row (rx_<asset>_5m, _30m, _60m, _close).
        """
        resp = self.request('GET', '/macro/v1/panel/', raw=True, params={
            'indicator': _csv(indicators), 'start': _date(start), 'end': _date(end), 'freq': freq,
            'prices': _csv(prices), 'reactions': 1 if reactions else None, 'output': 'csv'})
        df = pd.read_csv(io.StringIO(resp.text))
        for col in ('date', 'period', 'release_date', 'release_period'):
            if col in df:
                df[col] = pd.to_datetime(df[col])
        return df

    def odds_history(self, indicator, start=None, end=None, venue=None):
        """Every stored prediction-market snapshot before each release (Kalshi / Polymarket): implied median,
        probability-weighted expectation and the outcome buckets (a list of {label, lo, hi, prob} per row)."""
        body = self.get(f'/macro/v1/odds-history/{indicator}/', start=_date(start), end=_date(end), venue=venue)
        return _frame(body['data'], ('release_date',), ('scheduled_at', 'at'))

    def surprise_index(self, country='US', kind='growth', basis='model', start=None, end=None):
        """Daily surprise index: kind 'growth' or 'inflation'; basis 'model' (vs our forecasts) or 'markets'
        (vs prediction-market expectations, consensus where unpriced)."""
        body = self.get('/macro/v1/surprise-index/', country=country, kind=kind, basis=basis,
                        start=_date(start), end=_date(end))
        return _frame(body['data'], ('date',))

    def bulk_releases(self, country=None, indicator=None, kind='all'):
        """Every released print as one table (Pro + Data): the fastest way to seed a research database."""
        resp = self.request('GET', '/macro/v1/bulk/releases/', raw=True, params={
            'country': _csv(country), 'indicator': _csv(indicator), 'kind': kind})
        df = pd.read_csv(io.StringIO(resp.text))
        for col in RELEASE_DATES:
            if col in df:
                df[col] = pd.to_datetime(df[col])
        for col in RELEASE_DATETIMES:
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def usage(self):
        """Your plan, its limits and requests per day for the last 30 days (dict)."""
        return self.get('/macro/v1/usage/')['data']

    # ── backtest API ──────────────────────────────────────────────────────

    def strategies(self, defaults=False):
        """Your strategies (defaults=True adds the public library) as a DataFrame of id, name, description."""
        body = self.get('/v1/strategies/', defaults=1 if defaults else None)
        return _frame(body['data'], datetimes=('created_at', 'updated_at'))

    def strategy(self, strategy_id):
        """One strategy with its graph and whether it's complete (dict)."""
        return self.get(f'/v1/strategies/{strategy_id}/')['data']

    def create_strategy(self, name, graph, description=''):
        """Save a strategy from a graph ({'nodes': [...], 'edges': [...]}, the format strategy() returns).
        An incomplete graph raises AlgovexError with body['incomplete_reasons']."""
        return self.request('POST', '/v1/strategies/', json={'name': name, 'graph': graph,
                                                             'description': description})['data']

    def backtest(self, strategy, symbol, start, end=None, asset_type='stock', interval='1d', initial_cash=None,
                 commission_perc=None, slippage_perc=None, fill_on_close=None, options=None, param_overrides=None,
                 wait=True, timeout=900):
        """Run a backtest. `strategy` is an id (or a dict/row with 'id'). asset_type: 'stock', 'fx' or
        'crypto'. Costs default to 0.1% commission + 0.1% slippage per fill for stock/crypto and 0 for fx: pass
        options={'spread_pips': 2} for a realistic FX spread. With wait=True (default) blocks until it finishes
        and raises BacktestFailed if it fails;
        wait=False returns the queued Backtest at once (call .wait() later)."""
        if isinstance(strategy, (dict, pd.Series)):
            strategy = strategy['id']
        payload = {'strategy': str(strategy), 'symbol': symbol, 'start': _date(start), 'end': _date(end),
                   'asset_type': asset_type, 'interval': interval, 'initial_cash': initial_cash,
                   'commission_perc': commission_perc, 'slippage_perc': slippage_perc,
                   'fill_on_close': fill_on_close, 'options': options, 'param_overrides': param_overrides}
        body = self.request('POST', '/v1/backtests/', json={k: v for k, v in payload.items() if v is not None})
        bt = Backtest(self, body)
        return bt.wait(timeout=timeout) if wait else bt

    def get_backtest(self, backtest_id):
        """A backtest by id (current status; .wait() to block until done)."""
        return Backtest(self, self.get(f'/v1/backtests/{backtest_id}/')['data'])

    def backtests(self):
        """Your 50 most recent backtests: status, strategy, symbol, dates and headline stats."""
        rows = []
        for b in self.get('/v1/backtests/')['data']:
            stats = b.get('stats') or {}
            rows.append({'id': b['id'], 'status': b['status'], 'strategy': b['strategy']['name'],
                         'symbol': b['symbol'], 'interval': b['interval'], 'start': b['start'], 'end': b['end'],
                         'return_pct': stats.get('return_pct'), 'sharpe_ratio': stats.get('sharpe_ratio'),
                         'max_drawdown_pct': stats.get('max_drawdown_pct'),
                         'total_trades': stats.get('total_trades'), 'created_at': b['created_at']})
        return _frame(rows, ('start', 'end'), ('created_at',))

    # ── live signals at release time ──────────────────────────────────────

    def subscribe_signals(self, strategy, symbol, interval='5m', asset_type='fx', email=True, webhook_url=None):
        """Get a strategy's trades live: when a release its macro nodes watch comes out, we run it on live bars
        (interval 1m to 1h) and send each trade it makes (in-app, email, and a signed POST to webhook_url).
        Returns the subscription, including the webhook signing `secret`."""
        if isinstance(strategy, (dict, pd.Series)):
            strategy = strategy['id']
        payload = {'strategy': str(strategy), 'symbol': symbol, 'interval': interval, 'asset_type': asset_type,
                   'email': email, 'webhook_url': webhook_url}
        return self.request('POST', '/v1/signals/subscriptions/',
                            json={k: v for k, v in payload.items() if v is not None})['data']

    def signal_subscriptions(self):
        """Your signal subscriptions (strategy, symbol, interval, indicators watched, delivery, active)."""
        rows = self.get('/v1/signals/subscriptions/')['data']
        for r in rows:
            r['strategy_name'] = r['strategy']['name']
            r['strategy'] = r['strategy']['id']
        return _frame(rows, datetimes=('created_at', 'last_evaluated_at'))

    def update_signal_subscription(self, subscription_id, is_active=None, email=None, webhook_url=None):
        """Pause/resume (is_active), switch email, or change the webhook URL ('' removes it)."""
        payload = {'is_active': is_active, 'email': email, 'webhook_url': webhook_url}
        return self.request('PATCH', f'/v1/signals/subscriptions/{int(subscription_id)}/',
                            json={k: v for k, v in payload.items() if v is not None})['data']

    def unsubscribe_signals(self, subscription_id):
        """Delete a signal subscription."""
        self.request('DELETE', f'/v1/signals/subscriptions/{int(subscription_id)}/')

    def signals(self):
        """Your 50 latest signals: action, symbol, price, bar close, strategy, the release that triggered it."""
        rows = []
        for x in self.get('/v1/signals/')['data']:
            r = x.get('release') or {}
            rows.append({'id': x['id'], 'bar_close': x['bar_close'], 'action': x['action'], 'symbol': x['symbol'],
                         'price': x['price'], 'interval': x['interval'], 'strategy': x['strategy']['name'],
                         'strategy_id': x['strategy']['id'], 'indicator': r.get('indicator'),
                         'actual': r.get('actual'), 'consensus': r.get('consensus'), 'surprise': r.get('surprise'),
                         'webhook_status': (x.get('webhook') or {}).get('status')})
        return _frame(rows, datetimes=('bar_close',))

    # ── before the release: markets vs consensus ──────────────────────────

    def scanner(self, days=14):
        """Upcoming releases with prediction-market odds: consensus, market-implied, our forecast, the gap (also as
        a multiple of the consensus's usual miss), P(print above / below consensus), and how often the market's side
        was right the last times it disagreed with the consensus (hits, misses, hit_rate)."""
        body = self.get('/macro/v1/scanner/', days=days)
        rows = []
        for r in body['rows']:
            rec = r.get('record') or {}
            side, h2h = rec.get('market_side') or {}, rec.get('market_vs_consensus') or {}
            rows.append({k: v for k, v in r.items() if k != 'record'} | {
                'past_disagreements': side.get('n'), 'past_hits': side.get('hits'), 'past_misses': side.get('misses'),
                'past_hit_rate': side.get('hit_rate'), 'market_closer': h2h.get('market_closer'),
                'compared': h2h.get('n')})
        return _frame(rows, datetimes=('scheduled_at',))

    def create_study(self, indicators, name=None, since=None, notify=True):
        """Save a study (markets vs consensus vs our forecast, odds calibration, next release) for up to 10
        indicators; it updates after every release and, with notify, emails you the new record."""
        payload = {'indicators': [indicators] if isinstance(indicators, str) else list(indicators), 'name': name,
                   'since': _date(since), 'notify': notify}
        return self.request('POST', '/macro/v1/studies/', json={k: v for k, v in payload.items() if v is not None})['data']

    def studies(self):
        """Your saved studies (id, name, indicators, since, notify)."""
        return pd.DataFrame(self.get('/macro/v1/studies/')['data'])

    def study(self, study_id):
        """A saved study's current results, one entry per indicator (dict)."""
        return self.get(f'/macro/v1/studies/{int(study_id)}/')['data']

    def delete_study(self, study_id):
        self.request('DELETE', f'/macro/v1/studies/{int(study_id)}/')
