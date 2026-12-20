"""
Custom regimes: split history by any variables, stack the splits, and see how assets did in each regime, on data as
it was known at the time. The same regimes as the web builder (https://algovex.ai/regimes): one saved list.

    import algovex
    from algovex import indicator, market

    av = algovex.Client()
    r = (av.new_regime(start="2006-01-01")
           .threshold("Inflation", indicator("us-cpi-yoy"), cuts=[2.5], labels=["Low", "High"])
           .direction("Labour", indicator("us-unemployment-rate"), window=3, labels=["Improving", "Worsening"]))
    res = r.apply(["SPY", "TLT", "GLD"])
    res.stats            # per asset x regime: annual return, vol, Sharpe, hit rate, drawdown, t-stats, forward returns
    res.timeline         # the regime on each date (and each dimension's state)
    r.save("Inflation x labour")   # now also in the web app's list

    av.regimes()                   # your saved regimes, from the web or the SDK
    av.regime(7).apply()           # re-run a saved regime on fresh data
"""
import copy

import pandas as pd


# ── variables ─────────────────────────────────────────────────────────────

def _var(source, transform='level', window=None, **fields):
    out = {'source': source, **fields, 'transform': transform}
    if window is not None:
        out['window'] = int(window)
    return out


def indicator(code, transform='level', window=None):
    """One of our indicators (see Client.indicators()): its headline value as known on each date.
    transform: level, change, pct_change, zscore, percentile, vs_ma (window = periods)."""
    return _var('indicator', transform, window, code=code)


def market(symbol, transform='level', window=None):
    """Daily closes of a symbol (SPY, ^VIX, EURUSD, BTC-USD...) on each date."""
    return _var('market', transform, window, symbol=symbol)


def surprise(country='US', kind='growth', transform='level', window=None):
    """Our economic surprise index (kind: growth or inflation)."""
    return _var('surprise', transform, window, country=country, kind=kind)


def user_series(series_id, transform='level', window=None):
    """A series you uploaded with Client.upload_series()."""
    return _var('user', transform, window, id=int(series_id))


def preset(family):
    """A built-in regime: growth_inflation, volatility_risk, liquidity or credit_cycle (use with Regime.preset)."""
    return {'source': 'preset', 'family': family}


# ── results ───────────────────────────────────────────────────────────────

class RegimeResult:
    """A regime run. DataFrames: timeline, stats, transitions, curves(asset), variables. `raw` is the JSON."""

    def __init__(self, raw, spec=None):
        self.raw = raw
        self.spec = spec
        self.current = raw.get('current')
        self.regimes = raw.get('regimes', [])
        self.notes = raw.get('notes', [])
        self.sources = raw.get('sources', [])

    def __repr__(self):
        cur = (self.current or {}).get('regime')
        return (f'<RegimeResult {self.raw.get("start")}..{self.raw.get("end")} {self.raw.get("periods")} periods, '
                f'{len(self.regimes)} regimes, now: {cur}>')

    @property
    def timeline(self):
        dims = [d['name'] for d in self.raw.get('dimensions', [])]
        rows = []
        for t in self.raw.get('timeline', []):
            row = {'date': t['date'], 'regime': t['regime']}
            for name, state in zip(dims, t.get('states') or [None] * len(dims)):
                row[name] = state
            row.update({k: v for k, v in t.items() if k.startswith('p') and k[1:].isdigit()})
            rows.append(row)
        df = pd.DataFrame(rows)
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
        return df

    @property
    def stats(self):
        rows = [{'asset': a['asset'], **r} for a in self.raw.get('assets', []) for r in a['rows']]
        df = pd.DataFrame(rows)
        return df.set_index(['asset', 'regime']) if not df.empty else df

    @property
    def transitions(self):
        """P(next period's regime | this period's regime): rows = from, columns = to."""
        return pd.DataFrame(self.raw.get('transitions', {})).T.reindex(index=self.regimes, columns=self.regimes)

    @property
    def share(self):
        return pd.Series(self.raw.get('share', {}), name='share_pct')

    def curves(self, asset=None):
        """Growth of 100 holding `asset` only while each regime was in force (cash otherwise), and buy and hold."""
        curves = self.raw.get('curves', {})
        asset = asset or next(iter(curves), None)
        if asset is None:
            return pd.DataFrame()
        df = pd.DataFrame(curves[asset], index=pd.to_datetime(self.raw['dates']))
        df.index.name = 'date'
        return df

    @property
    def variables(self):
        """The transformed variables behind each dimension, one column each (values older than your plan's history
        window are blank)."""
        df = pd.DataFrame({v['variable']: v['values'] for v in self.raw.get('variables', [])},
                          index=pd.to_datetime(self.raw.get('dates', [])))
        df.index.name = 'date'
        return df

    def around_switches(self, asset=None):
        """Average % change of `asset` around each entry into each regime: rows = regimes, columns = periods from
        the switch (0 = the date the new regime was first known; negative = before). Plus n (entries averaged)."""
        assets = self.raw.get('assets', [])
        a = next((x for x in assets if x['asset'] == asset), assets[0] if assets else None)
        if not a or not a.get('switches'):
            return pd.DataFrame()
        sw = a['switches']
        rows = {r: (v['path'] or [None] * len(sw['offsets'])) + [v['n']] for r, v in sw['regimes'].items()}
        return pd.DataFrame.from_dict(rows, orient='index', columns=sw['offsets'] + ['n'])

    @property
    def variants(self):
        """How many specs you ran on these variables in the last 90 days ('significant' adjusts for all of them)."""
        return self.raw.get('variants', 1)

    @property
    def allocation(self):
        """The allocation backtest (when the regime has .allocate()): summary dict with 'strategy', 'benchmark',
        'equal_weight' stats, switches, turnover; .allocation_curves for the growth curves."""
        a = self.raw.get('allocation')
        return {k: v for k, v in a.items() if k != 'curves'} if a else None

    @property
    def allocation_curves(self):
        a = self.raw.get('allocation')
        if not a:
            return pd.DataFrame()
        df = pd.DataFrame(a['curves'], index=pd.to_datetime(self.raw['dates']))
        df.index.name = 'date'
        return df

    def plot(self, asset=None, ax=None):
        """Regime-only growth curves for one asset (needs matplotlib)."""
        df = self.curves(asset)
        name = asset or next(iter(self.raw.get('curves', {})), '')
        return df.plot(logy=True, ax=ax, title=f'{name} by regime (growth of 100)')


# ── builder ───────────────────────────────────────────────────────────────

class Regime:
    """A regime spec you build step by step (each method returns the Regime, so calls chain)."""

    def __init__(self, client=None, frequency='monthly', start=None, end=None, timing='point_in_time', assets=None,
                 spec=None, regime_id=None, name=None):
        self.client = client
        self.id = regime_id
        self.name = name
        self.spec = copy.deepcopy(spec) if spec else {
            'frequency': frequency, 'start': start, 'end': end, 'timing': timing, 'dimensions': [],
            'assets': list(assets or [])}

    def __repr__(self):
        dims = ' x '.join(f'{d["name"]} ({d["method"]})' for d in self.spec['dimensions']) or 'empty'
        return f'<Regime{" " + str(self.id) if self.id else ""}{" " + repr(self.name) if self.name else ""}: {dims}>'

    def _add(self, name, method, variables, labels=None, **params):
        dim = {'name': name, 'method': method, 'variables': variables,
               'params': {k: v for k, v in params.items() if v is not None}}
        if labels:
            dim['labels'] = list(labels)
        self.spec['dimensions'].append(dim)
        return self

    def threshold(self, name, variable, cuts, labels=None):
        """States split at the cut points (1 to 4), low to high."""
        return self._add(name, 'threshold', [variable], labels, cuts=list(cuts) if hasattr(cuts, '__iter__') else [cuts])

    def quantile(self, name, variable, bins=3, labels=None, min_train=None):
        """Buckets of the variable's own history up to each date (point in time)."""
        return self._add(name, 'quantile', [variable], labels, bins=bins, min_train=min_train)

    def trend(self, name, variable, window=12, labels=None):
        """Above or below its `window`-period mean."""
        return self._add(name, 'trend', [variable], labels, window=window)

    def direction(self, name, variable, window=3, labels=None):
        """Rising or falling over `window` periods."""
        return self._add(name, 'direction', [variable], labels, window=window)

    def hmm(self, name, variables, states=2, labels=None, min_train=None, refit=None):
        """Gaussian hidden Markov model on one or more variables, fitted on an expanding window (point in time);
        states ordered by the first variable's mean."""
        return self._add(name, 'hmm', list(variables) if isinstance(variables, (list, tuple)) else [variables],
                         labels, states=states, min_train=min_train, refit=refit)

    def cluster(self, name, variables, states=3, algorithm='kmeans', labels=None, min_train=None, refit=None):
        """k-means or Gaussian-mixture clusters (algorithm='gmm'), expanding window like hmm()."""
        return self._add(name, 'cluster', list(variables) if isinstance(variables, (list, tuple)) else [variables],
                         labels, states=states, algorithm=algorithm, min_train=min_train, refit=refit)

    def preset(self, name, family):
        """One of our built-in regimes as a dimension."""
        return self._add(name, 'preset', [preset(family)])

    def allocate(self, weights, cost_bps=5):
        """What to hold in each regime: {regime: {asset: weight}} (or {regime: "SPY"} for all-in), weights 0..1, the
        rest in cash; regimes left out are cash. apply() then backtests it and alerts say what to switch to."""
        self.spec['allocation'] = {k: ({v: 1} if isinstance(v, str) else dict(v)) for k, v in weights.items()}
        self.spec['cost_bps'] = cost_bps
        return self

    def stack(self, other):
        """Add another Regime's dimensions to this one (every combination becomes a regime)."""
        self.spec['dimensions'] += copy.deepcopy(other.spec['dimensions'])
        return self

    def _client(self):
        if self.client is None:
            raise ValueError('This Regime has no client: build it with Client.new_regime().')
        return self.client

    def apply(self, assets=None):
        """Run the regime and test `assets` (symbols, or {'id': n} / 'user:n' for your uploaded series); default:
        the saved assets. The assets are kept on the regime, so save() stores them (an allocation needs them).
        Returns a RegimeResult."""
        if assets is not None:
            self.spec['assets'] = [assets] if isinstance(assets, str) else list(assets)
        return self._client().run_regime(copy.deepcopy(self.spec))

    def series(self, as_of=None):
        """The regime on each date (DataFrame) without testing any asset. as_of='2020-03-31' rebuilds it with only
        the data published by that day (and HMM/cluster fits up to then), i.e. what you would have seen that day."""
        spec = copy.deepcopy(self.spec)
        spec['assets'] = []
        spec.pop('allocation', None)
        if as_of is not None:
            spec['end'] = as_of if isinstance(as_of, str) else pd.Timestamp(as_of).strftime('%Y-%m-%d')
        return self._client().run_regime(spec).timeline

    def save(self, name=None, description='', alerts=None, webhook=None):
        """Save it to your account (or update it if it came from Client.regime()); it shows in the web app too.
        alerts=True emails you (and notifies you in the app) when the regime changes; webhook=True also POSTs
        regime.changed to your webhooks (Pro + Data)."""
        client = self._client()
        self.name = name or self.name
        if not self.name:
            raise ValueError('Give the regime a name.')
        body = {'name': self.name, 'description': description, 'spec': self.spec}
        flags = {k: v for k, v in (('email', alerts), ('webhook', webhook)) if v is not None}
        if flags:
            body['alerts'] = flags
        if self.id:
            data = client.request('PATCH', f'/macro/v1/regimes/{self.id}/', params={'result': 0}, json=body)['data']
        else:
            data = client.request('POST', '/macro/v1/regimes/', json={**body, 'run': False})['data']
        self.id, self.spec = data['id'], data['spec']
        return self

    def changes(self):
        """The regime changes found since it was saved (from, to, as_of, hold), newest first."""
        if not self.id:
            return pd.DataFrame()
        return self._client().regime_changes(self.id)
