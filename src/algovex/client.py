"""
The Algovex client: macro data (first prints, consensus, prediction-market odds, point-in-time history) and
backtests, as pandas DataFrames.

    import algovex
    av = algovex.Client()                    # reads ALGOVEX_API_KEY
    cpi = av.releases("us-cpi-mom", start="2019-01-01")
    panel = av.panel(["us-cpi-mom", "us-nonfarm-payrolls"], start="2019-01-01", prices=["EURUSD", "SPY"])
"""
import hashlib
import io
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from . import __version__
from .backtest import Backtest
from .errors import AlgovexError, AuthenticationError, NotFound, PermissionDenied, RateLimited
from .regimes import Regime, RegimeResult

DEFAULT_BASE_URL = 'https://algovex.ai/api'
CALENDAR_CHUNK_DAYS = 400  # the calendar endpoint's longest range per request
IDS_PER_REQUEST = 100
DEFAULT_CACHE_TTL = 12 * 3600  # seconds; answers for a past as_of never change and are kept
BROWSER_CONFIG = '/drive/.algovex.json'  # written by the algovex.ai/lab page: {"api_key": ..., "base_url": ...}


def _utc(values):
    """ISO timestamps to UTC datetimes; the API's may or may not carry microseconds, which pandas 2+ won't mix
    unless told the format is ISO 8601 (pandas 1.x reads them either way)."""
    try:
        return pd.to_datetime(values, utc=True, format='ISO8601')
    except (TypeError, ValueError):
        return pd.to_datetime(values, utc=True)


def _browser_config():
    """In the in-browser notebook at algovex.ai/lab (Pyodide), the page leaves the signed-in user's lab key in a
    hidden file next to the notebooks, so `algovex.Client()` works there with no key in the notebook itself."""
    if sys.platform != 'emscripten':
        return {}
    try:
        with open(BROWSER_CONFIG) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _date(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.strftime('%Y-%m-%d')
    raise TypeError(f'Expected a date or YYYY-MM-DD string, got {value!r}')


def _since(value):
    """A datetime keeps its time (ISO); a date or string passes as _date() does."""
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    return _date(value)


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
            df[col] = _utc(df[col])
    return df


RELEASE_DATES = ('release_date', 'reference_period')
RELEASE_DATETIMES = ('scheduled_at', 'first_seen_at')


class Client:
    """One API key for both the data API and the backtest API.

    api_key: an `avx_...` key from https://algovex.ai/data-api (default: the ALGOVEX_API_KEY environment variable).
    max_retries: times to wait and retry when the per-minute request limit is hit (daily and backtest limits
    are raised as RateLimited straight away).
    cache: True (~/.cache/algovex) or a directory to keep GET answers on disk, so rerunning a notebook doesn't
    spend requests: kept `cache_ttl` seconds (default 12 h; None = forever), and for good when the request asks
    for a past as_of (that answer can't change). av.clear_cache() empties it.
    """

    def __init__(self, api_key=None, base_url=None, timeout=60, max_retries=3, session=None, cache=None,
                 cache_ttl=DEFAULT_CACHE_TTL):
        browser = {} if api_key or os.environ.get('ALGOVEX_API_KEY') else _browser_config()
        self.api_key = api_key or os.environ.get('ALGOVEX_API_KEY') or browser.get('api_key')
        if not self.api_key:
            raise AuthenticationError(401, 'No API key: pass api_key=... or set ALGOVEX_API_KEY. '
                                           'Create one at https://algovex.ai/data-api.')
        self.base_url = (base_url or os.environ.get('ALGOVEX_BASE_URL') or browser.get('base_url')
                         or DEFAULT_BASE_URL).rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({'Authorization': f'Bearer {self.api_key}'})
        if sys.platform != 'emscripten':  # browsers refuse a custom User-Agent
            self.session.headers['User-Agent'] = f'algovex-python/{__version__}'
        self.rate_limit = {}  # X-RateLimit-* headers from the last response
        self._as_of = None  # set by `with av.as_of(day):`
        self.cache_dir = None
        if cache:
            self.cache_dir = Path(cache if isinstance(cache, (str, Path)) else
                                  os.environ.get('ALGOVEX_CACHE_DIR') or Path.home() / '.cache' / 'algovex')
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl = cache_ttl

    def __repr__(self):
        return f'<algovex.Client {self.base_url}>'

    # ── transport ─────────────────────────────────────────────────────────

    def request(self, method, path, params=None, json=None, raw=False):
        """Call any endpoint: `path` relative to the API root, e.g. '/macro/v1/usage/'. Returns the decoded
        JSON (or the response itself with raw=True). Errors raise AlgovexError subclasses."""
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.base_url + path
        cached = self._cache_get(method, url, params)
        if cached is not None:
            return cached if raw else cached.json()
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
        self._cache_put(method, url, params, resp)
        return resp if raw else resp.json()

    # ── local cache (SDK-1) ───────────────────────────────────────────────

    def _cache_file(self, url, params):
        key = json.dumps([url, sorted(params.items())], default=str)
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest() + '.json')

    def _cache_get(self, method, url, params):
        if self.cache_dir is None or method != 'GET':
            return None
        f = self._cache_file(url, params)
        try:
            entry = json.loads(f.read_text())
        except (OSError, ValueError):
            return None
        if not entry.get('forever') and self.cache_ttl is not None and time.time() - entry['at'] > self.cache_ttl:
            return None
        return _CachedResponse(entry['text'], entry.get('headers', {}))

    def _cache_put(self, method, url, params, resp):
        if self.cache_dir is None or method != 'GET' or resp.status_code != 200 or '/usage/' in url \
                or '/backtests/' in url or '/updates/' in url:
            return
        as_of = params.get('as_of')
        forever = bool(as_of) and str(as_of) < (date.today() - timedelta(days=1)).isoformat()
        entry = {'at': time.time(), 'forever': forever, 'text': resp.text,
                 'headers': {k: v for k, v in resp.headers.items() if k.lower() == 'content-disposition'}}
        try:
            self._cache_file(url, params).write_text(json.dumps(entry))
        except OSError:
            pass

    def clear_cache(self):
        """Delete every cached answer; returns how many."""
        if self.cache_dir is None:
            return 0
        files = list(self.cache_dir.glob('*.json'))
        for f in files:
            f.unlink(missing_ok=True)
        return len(files)

    # ── as of a past date (SDK-2) ─────────────────────────────────────────

    @contextmanager
    def as_of(self, day):
        """`with av.as_of("2023-06-01"):` every call inside sees that day's view: series() as it stood then,
        and releases / calendar / panel / odds / surprise index / features / surprises / blackouts end that day.
        (revisions() still shows how each period was revised later: that's its job.)"""
        previous, self._as_of = self._as_of, _date(day)
        try:
            yield self
        finally:
            self._as_of = previous

    def _end(self, end):
        """`end`, cut to the as_of day inside `with av.as_of(...)`."""
        end = _date(end)
        if self._as_of is None:
            return end
        return self._as_of if end is None or end > self._as_of else end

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
        end = self._end(end)
        if not (start and end):
            body = self.get('/macro/v1/calendar/', start=_date(start), end=self._end(end), **params)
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
        params = {'indicator': _csv(indicator), 'start': _date(start), 'end': self._end(end), 'kind': kind}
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
        body = self.get(f'/macro/v1/series/{indicator}/', as_of=_date(as_of) or self._as_of, start=_date(start),
                        end=self._end(end))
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
            'indicator': _csv(indicators), 'start': _date(start), 'end': self._end(end), 'freq': freq,
            'prices': _csv(prices), 'reactions': 1 if reactions else None, 'output': 'csv'})
        df = pd.read_csv(io.StringIO(resp.text))
        for col in ('date', 'period', 'release_date', 'release_period'):
            if col in df:
                df[col] = pd.to_datetime(df[col])
        return df

    def odds_history(self, indicator, start=None, end=None, venue=None):
        """Every stored prediction-market snapshot before each release (Kalshi / Polymarket): implied median,
        probability-weighted expectation and the outcome buckets (a list of {label, lo, hi, prob} per row)."""
        body = self.get(f'/macro/v1/odds-history/{indicator}/', start=_date(start), end=self._end(end), venue=venue)
        return _frame(body['data'], ('release_date',), ('scheduled_at', 'at'))

    def surprise_index(self, country='US', kind='growth', basis='model', start=None, end=None):
        """Daily surprise index: kind 'growth' or 'inflation'; basis 'model' (vs our forecasts) or 'markets'
        (vs prediction-market expectations, consensus where unpriced)."""
        body = self.get('/macro/v1/surprise-index/', country=country, kind=kind, basis=basis,
                        start=_date(start), end=self._end(end))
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
                df[col] = _utc(df[col])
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

    # ── regime builder (same saved list as https://algovex.ai/regimes) ─────

    def new_regime(self, frequency='monthly', start=None, end=None, timing='point_in_time', assets=None):
        """Start a custom regime: chain .threshold() / .quantile() / .trend() / .direction() / .hmm() / .cluster() /
        .preset(), then .apply(assets) or .save(name). timing='revised' uses today's revised data (to measure the
        look-ahead the usual backtest has)."""
        return Regime(self, frequency=frequency, start=_date(start), end=_date(end), timing=timing, assets=assets)

    def run_regime(self, spec=None, regime_id=None):
        """Run a regime spec (dict or Regime) or a saved regime by id. Returns a RegimeResult."""
        if isinstance(spec, Regime):
            spec = spec.spec
        body = {'regime_id': int(regime_id)} if regime_id is not None else {'spec': spec}
        out = self.request('POST', '/macro/v1/regimes/run/', json=body)
        return RegimeResult(out['result'], out['spec'])

    def regimes(self):
        """Your saved regimes, whether built in the web app or here: id, name, current_regime, created_via, ..."""
        df = pd.DataFrame(self.get('/macro/v1/regimes/')['data'])
        return df.drop(columns=['spec'], errors='ignore')

    def regime(self, regime_id):
        """A saved regime as a Regime you can .apply(), change and .save() again."""
        data = self.get(f'/macro/v1/regimes/{int(regime_id)}/', result=0)['data']
        return Regime(self, spec=data['spec'], regime_id=data['id'], name=data['name'])

    def regime_changes(self, regime_id):
        """Changes of a saved regime found by the daily/after-release checks, newest first."""
        data = self.get(f'/macro/v1/regimes/{int(regime_id)}/', result=0)['data']
        df = pd.DataFrame(data.get('changes') or [])
        for col in ('as_of',):
            if col in df:
                df[col] = pd.to_datetime(df[col])
        if 'detected_at' in df:
            df['detected_at'] = _utc(df['detected_at'])
        return df

    def regime_alerts(self, regime_id, email=None, webhook=None):
        """Turn a saved regime's change alerts on/off (email + in-app; webhook needs Pro + Data)."""
        flags = {k: v for k, v in (('email', email), ('webhook', webhook)) if v is not None}
        return self.request('PATCH', f'/macro/v1/regimes/{int(regime_id)}/', params={'result': 0},
                            json={'alerts': flags})['data']['alerts']

    def delete_regime(self, regime_id):
        self.request('DELETE', f'/macro/v1/regimes/{int(regime_id)}/')

    def regime_catalog(self):
        """What regimes can be built from: indicators, built-in regimes, market symbols, your series and plan limits."""
        return self.get('/macro/v1/regimes/catalog/')

    def upload_series(self, name, data, kind='variable'):
        """Upload your own series for the regime builder: kind='variable' (to build regimes from), 'prices' or
        'returns' (% per period, to test). `data`: a pandas Series indexed by date (the date each value was known),
        a two-column DataFrame, or [(date, value), ...]. Private to you. Returns the new series' id."""
        if isinstance(data, pd.DataFrame):
            data = data.set_index(data.columns[0])[data.columns[1]] if data.shape[1] == 2 else data.iloc[:, 0]
        if isinstance(data, pd.Series):
            points = [[_date(pd.Timestamp(d)), float(v)] for d, v in data.dropna().items()]
        else:
            points = [[_date(d), float(v)] for d, v in data]
        out = self.request('POST', '/macro/v1/regimes/series/', json={'name': name, 'kind': kind, 'points': points})
        return out['data']['id']

    def my_series(self):
        """Your uploaded series (id, name, kind, points, first_date, last_date)."""
        return pd.DataFrame(self.get('/macro/v1/regimes/series/')['data'])

    def delete_series(self, series_id):
        self.request('DELETE', f'/macro/v1/regimes/series/{int(series_id)}/')

    # ── research tools (same as https://algovex.ai/tools) ──────────────────

    def check_lookahead(self, data, mapping):
        """Check feature columns for look-ahead against our point-in-time history.

        data: a DataFrame indexed by date (the day each value would have been used), one column per feature, or
        {name: Series}. mapping: {column: indicator code}. Returns a DataFrame, one row per column: verdict (clean,
        lookahead, revised, unmatched), counts of ok / stale / revised / future / unmatched values, median days
        early; the per-column examples are in .attrs['examples']."""
        if isinstance(data, pd.Series):
            data = data.to_frame()
        if isinstance(data, dict):
            data = pd.DataFrame(data)
        columns = {}
        for name in mapping:
            col = data[name].dropna()
            columns[name] = [[_date(pd.Timestamp(d)), float(v)] for d, v in col.items()]
        body = self.request('POST', '/macro/v1/lookahead/', json={'columns': columns, 'mapping': mapping})['data']
        rows, examples = [], {}
        for name, r in body.items():
            if 'error' in r:
                rows.append({'column': name, 'verdict': 'error', 'summary': r['error']})
                continue
            examples[name] = pd.DataFrame(r.get('examples') or [])
            rows.append({'column': name, 'indicator': r['indicator'], 'verdict': r['verdict'], 'summary': r['summary'],
                         'checked': r['checked'], **r['counts'], 'median_days_early': r['median_days_early'],
                         'matched_as': r['matched_as']})
        df = pd.DataFrame(rows).set_index('column')
        df.attrs['examples'] = examples
        return df

    def features(self, indicators=None, set=None, start=None, end=None, freq='monthly', regimes=None):
        """Point-in-time feature table, one row per date: for each indicator its value as known that day, __chg,
        __surprise_z, __days_since, __days_to_next; regimes=[saved ids] adds regime_<id>. set: us_core,
        us_inflation or us_labour."""
        body = self.get('/macro/v1/features/', indicator=_csv([indicators] if isinstance(indicators, str) else indicators),
                        set=set, start=_date(start), end=self._end(end), freq=freq,
                        regimes=_csv(regimes) if regimes else None)
        df = pd.DataFrame(body['data'], columns=body['columns'])
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
        df.attrs['meta'] = body['meta']
        return df

    def revisions(self, indicator, start=None):
        """How much an indicator's first print gets revised: one row per period (published, first, m1, m3, m12,
        latest, revision, settled_days); the summary (bias + t-stat, typical size, share up/down, how much is done
        after 1/3/12 months, by year) is in .attrs['summary']."""
        body = self.get('/macro/v1/revisions/', indicator=indicator, start=_date(start))
        df = _frame(body['data'], dates=('period', 'published'))
        if not df.empty:
            df = df.set_index('period')
        df.attrs['summary'] = body['summary']
        df.attrs['meta'] = body['meta']
        return df

    def surprises(self, indicator, start=None):
        """Every release's surprise vs consensus, market (prediction-market implied), model (our forecast), previous
        and market_else_consensus: columns <benchmark>, surprise_<benchmark>, z_<benchmark> (z scaled by earlier
        surprises only). Summary (beat %, bias + t-stat, typical miss, closest benchmark) in .attrs['summary']."""
        body = self.get('/macro/v1/surprises/', indicator=indicator, start=_date(start))
        df = _frame(body['data'], dates=('release_date', 'period'))
        if not df.empty:
            df = df.set_index('release_date')
            if self._as_of:
                df = df[df.index <= pd.Timestamp(self._as_of)]
        df.attrs['summary'] = body['summary']
        return df

    def expectations(self, indicator, release=None):
        """Prediction-market expectations before each release: market-implied value at t48h, t24h, t4h, t1h, close vs
        consensus and actual (DataFrame by release_date; summary incl. the 24h drift test in .attrs['summary']).
        release=<release_id> also returns that release's full pre-release path in .attrs['path']."""
        body = self.get('/macro/v1/expectations/', indicator=indicator, release=release)
        df = _frame(body['data'], dates=('release_date',))
        if not df.empty:
            df = df.set_index('release_date')
        df.attrs['summary'] = body['summary']
        if body.get('path'):
            p = body['path']
            df.attrs['path'] = pd.Series([v for _, v in p['points']], index=_utc([t for t, _ in p['points']]),
                                         name='implied')
        return df

    def brief(self, date=None, tz='America/New_York', importance='medium', country=None):
        """The pre-release brief for a day: one row per release (consensus, market_implied, p_above_consensus,
        forecast, previous, notes, ...); the full JSON per release in .attrs['releases'] (history, scenarios,
        event_risk) and the whole day as Markdown in .attrs['markdown'] (print it, or paste it into notes)."""
        body = self.get('/macro/v1/brief/', date=_date(date), tz=tz, importance=importance, country=_csv(country))
        cols = ('scheduled_at', 'country', 'indicator', 'name', 'importance', 'consensus', 'market_implied',
                'p_above_consensus', 'p_below_consensus', 'forecast', 'previous', 'actual', 'notes')
        rows = [{k: r.get(k) for k in cols} for r in body['releases']]
        df = _frame(rows, datetimes=('scheduled_at',)) if rows else pd.DataFrame(columns=list(cols))  # a quiet day
        df.attrs['releases'] = body['releases']
        df.attrs['markdown'] = body.get('markdown', '')
        return df

    def next_releases(self, asset=None, days=14, country=None, importance='medium'):
        """Upcoming releases; with asset (spx, ust, gold, usdjpy, eurusd, gbpusd, usdcad, audusd, or SPY/TLT/GLD/
        JPY/...) only those from the countries that move it, ranked by its typical absolute move 30 minutes after
        past releases (move_median_30m, move_p90_30m, move_n; event studies)."""
        body = self.get('/macro/v1/next-releases/', asset=asset, days=days, country=_csv(country), importance=importance)
        rows = []
        for r in body['releases']:
            move = r.pop('typical_move_30m', None) or {}
            rows.append({**r, 'move_median_30m': move.get('median_abs'), 'move_p90_30m': move.get('p90_abs'),
                         'move_n': move.get('n')})
        df = _frame(rows, datetimes=('scheduled_at',))
        df.attrs['asset'] = body['asset']
        return df

    def replay(self, indicator=None, date=None, release_id=None):
        """A release as it happened, in the order information arrived: {'release': dict, 'timeline': DataFrame
        (at, kind, text, ...: consensus sources, market expectation before the release, our capture, moves, context,
        corrections), 'paths': DataFrame (minute 0-60 × asset, % move; '<asset>_avg' = average past reaction),
        'tradeable': DataFrame (the move left after the first whole minute past our capture)}."""
        if release_id is not None:
            body = self.get(f'/macro/v1/replay/{int(release_id)}/')
        else:
            body = self.get('/macro/v1/replay/', code=indicator, date=str(date)[:10] if date else None)
        paths = {}
        for m in body.get('moves', []):
            paths[m['asset']] = pd.Series(m['path'], dtype='float64')
            if m.get('average_path'):
                paths[f"{m['asset']}_avg"] = pd.Series(m['average_path'], dtype='float64')
        df_paths = pd.DataFrame(paths)
        df_paths.index.name = 'minute'
        return {'release': body['release'], 'timeline': _frame(body['timeline'], datetimes=('at',)),
                'paths': df_paths, 'tradeable': pd.DataFrame(body.get('tradeable', []))}

    def blackouts(self, indicators, start=None, end=None, before=30, after=60):
        """Time windows around releases (`before`/`after` minutes of the scheduled time), merged where they
        overlap: DataFrame start, end (UTC), indicators. Pass it to algovex.blackout(df, windows)."""
        body = self.get('/macro/v1/blackouts/', indicator=_csv(indicators), start=_date(start), end=self._end(end),
                        before=before, after=after)
        df = pd.DataFrame(body['windows'], columns=['start', 'end', 'indicators'])
        for col in ('start', 'end'):
            df[col] = _utc(df[col])
        return df

    def compare(self, indicators, start=None):
        """Like-for-like releases across countries by reference period: columns (indicator, field) with field in
        actual, consensus, surprise, surprise_z, release_date, days_after_period. .attrs['pairs'] has the pairwise
        correlations of first prints and surprises; .attrs['indicators'] the median publication lag."""
        body = self.get('/macro/v1/compare/', indicator=_csv(indicators), start=_date(start))
        fields = ('actual', 'consensus', 'surprise', 'surprise_z', 'release_date', 'days_after_period')
        codes = [i['indicator'] for i in body['indicators']]
        records = {}
        for row in body['data']:
            if self._as_of and row['period'] > self._as_of:
                continue
            rec = {}
            for c in codes:
                v = row.get(c) or {}
                if self._as_of and v.get('release_date') and v['release_date'] > self._as_of:
                    v = {}
                for f in fields:
                    rec[(c, f)] = v.get(f)
            records[row['period']] = rec
        df = pd.DataFrame.from_dict(records, orient='index')
        if not df.empty:
            df.columns = pd.MultiIndex.from_tuples(df.columns, names=['indicator', 'field'])
            df.index = pd.to_datetime(df.index)
            df.index.name = 'period'
        df.attrs['pairs'] = pd.DataFrame(body['pairs'])
        df.attrs['indicators'] = pd.DataFrame(body['indicators'])
        return df

    def market_venues(self, indicator=None, days=14, min_steps=1):
        """Kalshi vs Polymarket: closing odds against released first prints, one row per venue (releases,
        median_abs_miss_steps, exact_rate, prob_on_print, favorite_rate, brier). .attrs: head_to_head (dict),
        by_indicator (DataFrame), mismatches (upcoming releases where the venues' implied values differ by at least
        min_steps reporting steps)."""
        body = self.get('/macro/v1/market-venues/', indicator=indicator, days=days, min_steps=min_steps)
        sc = body['scorecard']
        df = pd.DataFrame.from_dict(sc['venues'], orient='index')
        df.index.name = 'venue'
        df.attrs['head_to_head'] = sc['head_to_head']
        df.attrs['by_indicator'] = pd.json_normalize(sc.get('by_indicator', []))
        mm = [{'release_id': m['release_id'], 'indicator': m['indicator'], 'name': m['name'],
               'scheduled_at': m['scheduled_at'], 'consensus': m['consensus'], 'kalshi': m['kalshi']['implied'],
               'polymarket': m['polymarket']['implied'], 'gap': m['gap'], 'gap_steps': m['gap_steps']}
              for m in body['mismatches']['releases']]
        df.attrs['mismatches'] = _frame(mm, datetimes=('scheduled_at',))
        return df

    def event_study(self, indicator, asset=None, windows=None, split='surprise', min_abs_z=None, since=None,
                    until=None, regime=None, regime_states=None, wait=True, timeout=600):
        """How `asset` moved after each release of `indicator`, split by surprise (vs markets, else consensus),
        'direction' (vs the previous print) or 'none'. windows: 5m, 30m, 60m, close, 1d, 5d. regime: a Regime, a
        regime spec, a saved regime id or 'quadrants' (US growth/inflation), with regime_states = the regimes to keep
        (as known before each release). Returns a DataFrame indexed by (group, window): n, mean, median, up_rate,
        abs_mean, t, halves_agree, thin; .attrs: releases (DataFrame), paths (mean 0-60 min path per group),
        contrast (above minus below, Welch t), notes. Missing minute reactions are fetched server-side; with
        wait=True this retries until they're in."""
        body = {'indicator': indicator, 'asset': asset, 'windows': list(windows) if windows else None, 'split': split,
                'min_abs_z': min_abs_z, 'since': _date(since), 'until': self._end(until)}
        if regime is not None:
            if not regime_states:
                raise ValueError('regime_states: which regimes to keep, e.g. ["Growth rising · Inflation rising"]')
            if regime == 'quadrants':
                src = {'preset': 'quadrants'}
            elif isinstance(regime, int):
                src = {'id': regime}
            else:
                src = {'spec': regime.spec if hasattr(regime, 'spec') else regime}
            body['regime'] = {**src, 'states': list(regime_states)}
        body = {k: v for k, v in body.items() if v is not None}
        started = time.monotonic()
        while True:
            out = self.request('POST', '/macro/v1/event-study/', json=body)
            if out.get('status') != 'computing' or not wait:
                break
            if time.monotonic() - started > timeout:
                raise AlgovexError(408, f'Still fetching {out.get("missing")} reactions; call again later.', out)
            time.sleep(15)
        if out.get('status') == 'computing':
            return out
        rows = []
        for g, grp in out['groups'].items():
            for w, st in grp['windows'].items():
                rows.append({'group': g, 'label': grp['label'], 'window': w, **(st or {'n': 0})})
        df = pd.DataFrame(rows).set_index(['group', 'window']) if rows else pd.DataFrame()
        rel = pd.json_normalize(out['releases']) if out['releases'] else pd.DataFrame()
        if not rel.empty:
            rel['time'] = _utc(rel['time'])
            rel.columns = [c.replace('returns.', 'ret_') for c in rel.columns]
        df.attrs.update({'releases': rel, 'contrast': out['contrast'], 'notes': out['notes'], 'raw': out,
                         'paths': pd.DataFrame({g: grp['path'] for g, grp in out['groups'].items() if grp.get('path')})})
        return df

    # ── release callbacks (SDK-4; polls /v1/updates, no socket yet) ───────

    # ── central banks, statements, speeches ──────────────────────────────────

    def central_banks(self):
        """Every central bank we track, at a glance: DataFrame by code with bank, country, rate, last decision,
        next meeting, 12-month change and market odds for the next meeting (nested fields as dicts)."""
        body = self.get('/macro/v1/central-banks/')
        df = pd.DataFrame(body['data'])
        if not df.empty:
            df = df.set_index('code')
        df.attrs['meta'] = body.get('meta', {})
        return df

    def central_bank(self, code, start=None):
        """One bank's decisions (code = its decision indicator, e.g. 'us-fed-rate-decision'), oldest first: DataFrame
        by date with rate, move_bp, vote, statement_url, market_p (probability markets put on the decided rate a day
        before), market_favourite_right, has_text and tone (the statement's hawk/dove score, -2..+2, or NaN)."""
        body = self.get(f'/macro/v1/central-banks/{code}/', start=_date(start))
        data = body['data']
        df = _frame(data['decisions'], dates=('date',))
        if not df.empty:
            df = df.set_index('date').sort_index()
            if self._as_of:
                df = df[df.index <= pd.Timestamp(self._as_of)]
        df.attrs.update(bank=data['bank'], country=data['country'], code=data['code'], meta=body.get('meta', {}))
        return df

    def statement(self, code, date):
        """A decision statement compared with the previous one, word by word: dict with blocks (same / changed /
        added / removed), similarity, url, previous_date, previous_url, language and tone {score, label, summary,
        reason, quotes} (None until scores are published)."""
        return self.get(f'/macro/v1/central-banks/{code}/statements/{_date(date)}/')['data']

    def tone_history(self, code='us-fed-rate-decision', start=None):
        """Statement tone per meeting: DataFrame by date with rate, move_bp, tone and tone_change (vs the previous
        scored statement). Tone is scored from the statement text after it is published (-2 very dovish .. +2 very
        hawkish), so use it from the decision time on, not before."""
        df = self.central_bank(code, start=start)
        if df.empty or 'tone' not in df:
            return pd.DataFrame(columns=['rate', 'move_bp', 'tone', 'tone_change'])
        out = df[['rate', 'move_bp', 'tone']].dropna(subset=['tone']).copy()
        out['tone_change'] = out['tone'].diff()
        out.attrs = df.attrs
        return out

    def speeches(self, speaker=None, start=None, end=None, limit=50):
        """Fed Board speeches and congressional testimony, newest first: DataFrame with id, kind, speaker, role,
        title, venue, delivered_at (UTC), url, page, has_text and the tone columns tone (score), tone_label,
        tone_summary. speaker matches part of the name ('powell'); limit 1-500."""
        body = self.get('/macro/v1/speeches/', speaker=speaker, start=_date(start), end=self._end(end), limit=limit)
        rows = []
        for r in body['data']:
            t = r.get('tone') or {}
            rows.append({**{k: v for k, v in r.items() if k != 'tone'},
                         'tone': t.get('score'), 'tone_label': t.get('label'), 'tone_summary': t.get('summary')})
        df = _frame(rows, datetimes=('delivered_at',))
        if df.empty:
            df = pd.DataFrame(columns=['id', 'kind', 'speaker', 'role', 'title', 'venue', 'delivered_at', 'url', 'page',
                                       'has_text', 'tone', 'tone_label', 'tone_summary'])
        df.attrs['meta'] = body.get('meta', {})
        return df

    def speech(self, speech_id):
        """One speech with its full text: dict with the list fields, tone (dict or None) and paragraphs."""
        return self.get(f'/macro/v1/speeches/{speech_id}/')['data']

    def fomc_minutes(self, start=None, end=None):
        """FOMC minutes we hold, newest first: DataFrame indexed by date (publication day, three weeks after the
        meeting) with meeting_date, published_at (UTC), url, page, words and tone, tone_label, tone_summary (the
        policymakers' discussion scored -2 very dovish .. +2 very hawkish; None until published). Text:
        fomc_minutes_text(date)."""
        body = self.get('/macro/v1/fomc-minutes/', start=_date(start), end=self._end(end))
        rows = []
        for r in body['data']:
            t = r.get('tone') or {}
            rows.append({**{k: v for k, v in r.items() if k != 'tone'},
                         'tone': t.get('score'), 'tone_label': t.get('label'), 'tone_summary': t.get('summary')})
        df = _frame(rows, dates=('date', 'meeting_date'), datetimes=('published_at',))
        if df.empty:
            df = pd.DataFrame(columns=['date', 'meeting_date', 'published_at', 'url', 'page', 'words', 'tone',
                                       'tone_label', 'tone_summary'])
        df = df.set_index('date')
        df.attrs['meta'] = body.get('meta', {})
        return df

    def fomc_minutes_text(self, date):
        """One FOMC minutes (by publication date) with its text: dict with the list fields, tone (dict or None) and
        sections [{heading, paragraphs}], the policymakers' discussion and the policy actions first."""
        return self.get(f'/macro/v1/fomc-minutes/{_date(date)}/')['data']

    def status(self):
        """What is wrong on the agencies' side right now, in plain words (free keys too): DataFrame by agency with
        status ('outage' / 'degraded' / 'calendar' / 'info'), message, since, expected_back, url, indicators (codes, or
        None for every indicator of that agency) and expected ([{indicator, name, expected_around}]: our estimates for
        releases whose official date isn't published yet). Empty when everything is fine. Waiting rows of calendar()
        and releases() carry the same thing as `source_status`."""
        body = self.get('/macro/v1/status/')
        df = _frame(body['data'], datetimes=('since', 'expected_back'))
        if not df.empty:
            df = df.set_index('agency')
        df.attrs['meta'] = body.get('meta', {})
        return df

    def corrections(self, since=None, indicator=None):
        """Changes to values after Algovex published them (values are never edited silently): DataFrame with
        release_id, indicator, field (actual, previous_revised, reference_period), old_value, new_value, reason and
        corrected_at (UTC). since: date or datetime (default 30 days ago); indicator: a code or a list."""
        body = self.get('/macro/v1/corrections/', since=_since(since), indicator=_csv(indicator))
        df = _frame(body['data'], datetimes=('corrected_at',))
        df.attrs['meta'] = body.get('meta', {})
        return df

    def schedule_changes(self, since=None, indicator=None):
        """Releases that moved, changed time or left the agency's calendar: DataFrame with kind ('moved', 'time',
        'cancelled'), old_scheduled_at and new_scheduled_at (UTC). since: date or datetime (default 30 days ago)."""
        body = self.get('/macro/v1/schedule-changes/', since=_since(since), indicator=_csv(indicator))
        df = _frame(body['data'], datetimes=('old_scheduled_at', 'new_scheduled_at'))
        df.attrs['meta'] = body.get('meta', {})
        return df

    def feedback(self, message, kind='other', about=None):
        """Send feedback or a data request to the Algovex team (free on every plan, 10 a day). kind: 'missing_data',
        'bug', 'suggestion' or 'other'; about: the indicator, country or page it concerns. Returns {id, received}."""
        payload = {'message': message, 'kind': kind, 'about': about}
        return self.request('POST', '/macro/v1/feedback/',
                            json={k: v for k, v in payload.items() if v is not None})['data']

    def spreads(self):
        """Every 10-year government bond spread vs the US: DataFrame by country (ISO code) with name, date, spread,
        own and us yields (percent), method, the peer model's fair value and band, verdict and the page path. Widest
        first."""
        body = self.get('/macro/v1/spreads/')
        df = _frame(body['data'], dates=('date',))
        if not df.empty:
            df = df.set_index('country')
        df.attrs['meta'] = body.get('meta', {})
        return df

    def spread(self, country):
        """One country's spread vs the US 10-year and its Spread Decoder (dict): describe (latest, range, percentile,
        12-month change), fair (the peer model's fair value), drivers / drivers_now, split, checklist, verdict and
        source; `history` as a DataFrame by date (spread, own, us). Sections beyond your plan are listed in `locked`.
        Pro + Data adds DataFrames by date of the model's inputs as published (`download`: spread, yields, inflation
        and policy gaps, FX volatility, VIX, US real yield) and on revised CPI (`observations_revised`), and the fitted
        path (`fair_series`)."""
        body = self.get(f'/macro/v1/spreads/{country.upper()}/')
        data = dict(body['data'])
        for key in ('history', 'download', 'observations_revised', 'fair_series'):
            if key == 'history' or isinstance(data.get(key), list):
                df = _frame(data.get(key) or [], dates=('date',))
                if not df.empty:
                    df = df.set_index('date').sort_index()
                    if self._as_of:
                        df = df[df.index <= pd.Timestamp(self._as_of)]
                data[key] = df
        data['meta'] = body.get('meta', {})
        return data

    def watch(self, callback, indicators=None, interval=5, since=None, timeout=None):
        """Call `callback(release)` (a dict, as in updates()) for each release captured from now on, optionally only
        for `indicators`. Polls every `interval` seconds (min 2; each poll is one request) until `timeout` seconds
        pass or Ctrl-C. Returns how many releases it handled. Our captures land a few seconds after the agency
        publishes, so a 5-second poll adds ~2.5 s on average."""
        codes = {indicators} if isinstance(indicators, str) else set(indicators or [])
        interval = max(2.0, float(interval))
        seen, handled = set(), 0
        started = time.monotonic()
        if since is None:
            since = datetime.now(timezone.utc).isoformat()
        try:
            while timeout is None or time.monotonic() - started < timeout:
                body = self.get('/macro/v1/updates/', since=since.isoformat() if isinstance(since, datetime) else since)
                for r in body['data']:
                    if r['id'] in seen or (codes and r.get('indicator') not in codes):
                        continue
                    seen.add(r['id'])
                    callback(r)
                    handled += 1
                since = body['meta']['server_time']
                time.sleep(interval)
        except KeyboardInterrupt:
            pass
        return handled

    def on_release(self, indicator, callback, **kwargs):
        """watch() for one indicator (or a list): av.on_release("us-cpi-mom", lambda r: print(r["actual"]))."""
        return self.watch(callback, indicators=indicator, **kwargs)

    # ── notebook templates (same as "Open as notebook" on the site) ───────

    def template(self, name, path=None, **params):
        """Write a ready-to-run notebook: name = regime (regime_id=7, or spec=...), revisions / surprises /
        expectations (indicator=...), lookahead, features (set=, indicators=[...], regimes=[...]) or brief (date=).
        Returns the path written (default: the server's file name in the current directory)."""
        import json as _json
        from pathlib import Path
        if 'spec' in params or 'regime' in params:
            spec = params.pop('regime', None)
            spec = params.pop('spec', None) or (spec.spec if hasattr(spec, 'spec') else spec)
            resp = self.request('POST', f'/macro/v1/notebooks/{name}/', json={'params': {**params, 'spec': spec}},
                                raw=True)
        else:
            q = {k: (_csv(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()}
            resp = self.request('GET', f'/macro/v1/notebooks/{name}/', params=q, raw=True)
        disposition = resp.headers.get('Content-Disposition', '')
        default = disposition.split('filename="')[-1].rstrip('"') if 'filename="' in disposition else f'{name}.ipynb'
        out = Path(path or default)
        out.write_text(_json.dumps(resp.json(), indent=1, ensure_ascii=False))
        return str(out)


class _CachedResponse:
    """What request(raw=True) returns for an answer read from the local cache."""
    status_code = 200

    def __init__(self, text, headers):
        self.text = text
        self.headers = headers

    def json(self):
        return json.loads(self.text)


def blackout(df, windows, mode='drop', column='blackout', on=None):
    """Apply release windows (from Client.blackouts) to a DataFrame indexed by time (or with a time column `on`):
    mode='drop' removes rows inside a window, 'keep' keeps only those, 'flag' adds a boolean `column`. Naive times
    are read as UTC."""
    times = pd.DatetimeIndex(df[on] if on else df.index)
    times = times.tz_localize('UTC') if times.tz is None else times.tz_convert('UTC')
    starts = pd.DatetimeIndex(windows['start']).tz_convert('UTC') if len(windows) else pd.DatetimeIndex([], tz='UTC')
    ends = pd.DatetimeIndex(windows['end']).tz_convert('UTC') if len(windows) else pd.DatetimeIndex([], tz='UTC')
    order = starts.argsort()
    starts, ends = starts[order], ends[order]
    idx = starts.searchsorted(times, side='right') - 1
    inside = (idx >= 0) & (times <= ends[idx.clip(min=0)] if len(ends) else False)
    inside = pd.Series(inside, index=df.index).astype(bool) if len(ends) else pd.Series(False, index=df.index)
    if mode == 'flag':
        out = df.copy()
        out[column] = inside.values
        return out
    if mode == 'keep':
        return df[inside.values]
    if mode == 'drop':
        return df[~inside.values]
    raise ValueError("mode: 'drop', 'keep' or 'flag'")
