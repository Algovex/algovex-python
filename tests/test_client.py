"""Unit tests with a fake HTTP session (no network). Run: python -m pytest sdk/python/tests"""
import json
import unittest
from unittest import mock

import pandas as pd

import algovex
from algovex import backtest as backtest_module


class FakeResponse:
    def __init__(self, status=200, body=None, text=None, headers=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else json.dumps(body)
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError('not json')
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append((method, url, params, json))
        return self.responses.pop(0)


def client(*responses):
    return algovex.Client(api_key='avx_test', base_url='https://x/api', session=FakeSession(responses))


def release(i, day):
    return {'id': i, 'indicator': 'us-cpi-mom', 'release_date': day, 'reference_period': day,
            'scheduled_at': f'{day}T13:30:00Z', 'first_seen_at': None, 'actual': 0.2}


class ClientTests(unittest.TestCase):
    def test_needs_a_key(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(algovex.AuthenticationError):
                algovex.Client()

    def test_auth_header_and_errors(self):
        av = client(FakeResponse(404, {'detail': "Unknown indicator 'x'."}),
                    FakeResponse(403, {'detail': 'Needs Pro + Data.'}))
        self.assertEqual(av.session.headers['Authorization'], 'Bearer avx_test')
        with self.assertRaises(algovex.NotFound) as ctx:
            av.indicator('x')
        self.assertIn('Unknown indicator', ctx.exception.detail)
        with self.assertRaises(algovex.PermissionDenied):
            av.panel('us-cpi-mom')

    def test_retries_per_minute_limit_only(self):
        ok = FakeResponse(200, {'data': {'plan': 'data'}}, headers={'X-RateLimit-Remaining-Day': '9'})
        av = client(FakeResponse(429, {'detail': 'slow down'}, headers={'Retry-After': '0'}), ok)
        with mock.patch('algovex.client.time.sleep') as sleep:
            self.assertEqual(av.usage(), {'plan': 'data'})
        sleep.assert_called_once()
        self.assertEqual(av.rate_limit, {'X-RateLimit-Remaining-Day': '9'})
        # A backtest limit (no Retry-After) is raised at once.
        av = client(FakeResponse(429, {'detail': '1 run(s) still in progress'}))
        with self.assertRaises(algovex.RateLimited) as ctx:
            av.backtest('s1', 'SPY', '2020-01-01')
        self.assertIsNone(ctx.exception.retry_after)

    def test_releases_follow_pagination_and_dedupe(self):
        av = client(
            FakeResponse(200, {'data': [release(1, '2024-01-11'), release(2, '2024-02-13')],
                               'meta': {'truncated': True, 'next_start': '2024-02-13'}}),
            FakeResponse(200, {'data': [release(2, '2024-02-13'), release(3, '2024-03-12')],
                               'meta': {'truncated': False}}))
        df = av.releases(['us-cpi-mom'], start='2024-01-01')
        self.assertEqual(df['id'].tolist(), [1, 2, 3])
        self.assertEqual(av.session.calls[1][2]['start'], '2024-02-13')
        self.assertEqual(av.session.calls[0][2]['indicator'], 'us-cpi-mom')
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df['release_date']))

    def test_calendar_splits_long_ranges(self):
        av = client(FakeResponse(200, {'data': [release(1, '2024-01-11')]}),
                    FakeResponse(200, {'data': [release(1, '2024-01-11'), release(5, '2025-03-01')]}))
        df = av.calendar('2024-01-01', '2025-06-01')
        self.assertEqual(len(av.session.calls), 2)
        self.assertEqual(av.session.calls[0][2]['end'], '2025-02-04')
        self.assertEqual(av.session.calls[1][2]['start'], '2025-02-05')
        self.assertEqual(df['id'].tolist(), [1, 5])

    def test_series_and_panel(self):
        av = client(FakeResponse(200, {'data': [{'period': '2024-01-01', 'value': 0.3}], 'meta': {'as_of': '2024-03-01'}}),
                    FakeResponse(200, text='date,indicator,value,spy_close\n2024-02-13,us-cpi-mom,0.3,500.1\n'))
        s = av.series('us-cpi-mom', as_of=pd.Timestamp('2024-03-01'))
        self.assertEqual(s.loc['2024-01-01'], 0.3)
        self.assertEqual(av.session.calls[0][2], {'as_of': '2024-03-01'})
        df = av.panel(['us-cpi-mom'], prices=['SPY', 'EURUSD'], reactions=True)
        params = av.session.calls[1][2]
        self.assertEqual((params['prices'], params['reactions'], params['output']), ('SPY,EURUSD', 1, 'csv'))
        self.assertEqual(df['spy_close'].iloc[0], 500.1)

    def test_backtest_waits_and_loads_results(self):
        queued = {'id': 'b1', 'status': 'running', 'symbol': 'SPY', 'stats': None}
        done = {**queued, 'status': 'completed', 'stats': {'return_pct': 12.5}}
        av = client(FakeResponse(202, queued), FakeResponse(200, {'data': queued}), FakeResponse(200, {'data': done}),
                    FakeResponse(200, {'data': {**done, 'equity_curve': [{'date': '2024-01-02', 'value': 1, 'benchmark': 1}]}}))
        with mock.patch.object(backtest_module.time, 'sleep'):
            bt = av.backtest({'id': 's1'}, 'SPY', '2020-01-01', end='2024-01-01', initial_cash=10000)
        self.assertEqual((bt.status, bt.stats['return_pct']), ('completed', 12.5))
        self.assertEqual(av.session.calls[0][3], {'strategy': 's1', 'symbol': 'SPY', 'start': '2020-01-01',
                                                  'end': '2024-01-01', 'asset_type': 'stock', 'interval': '1d',
                                                  'initial_cash': 10000})
        eq = bt.equity()
        self.assertEqual(av.session.calls[-1][2], {'include': 'equity'})
        self.assertEqual(eq['value'].iloc[0], 1)

    def test_backtest_robustness(self):
        rob = {'verdict': ['The profit disappears at 2x trading costs.'], 'passed': False, 'costs': []}
        av = client(FakeResponse(200, {'data': {'id': 'b1', 'status': 'completed', 'robustness': rob}}))
        bt = algovex.Backtest(av, {'id': 'b1', 'status': 'completed'})
        self.assertEqual(bt.robustness()['passed'], False)
        self.assertEqual(av.session.calls[-1][2], {'include': 'robustness'})

    def test_replay(self):
        body = {'release': {'id': 1, 'actual': -6}, 'timeline': [{'at': '2026-12-04T13:30:00+00:00', 'kind': 'scheduled', 'text': 'x'}],
                'moves': [{'asset': 'gold', 'path': [0, 1.4, 1.8], 'average_path': [0, 0.2, 0.3]}],
                'tradeable': [{'asset': 'gold', 'left_pct': 0.7}]}
        av = client(FakeResponse(200, body))
        out = av.replay('us-nonfarm-payrolls', '2026-12-04')
        self.assertEqual(av.session.calls[0][2], {'code': 'us-nonfarm-payrolls', 'date': '2026-12-04'})
        self.assertEqual((out['paths'].loc[1, 'gold'], out['paths'].loc[2, 'gold_avg']), (1.4, 0.3))
        self.assertEqual(out['tradeable']['left_pct'][0], 0.7)

    def test_failed_backtest_raises(self):
        av = client(FakeResponse(202, {'id': 'b1', 'status': 'running'}),
                    FakeResponse(200, {'data': {'id': 'b1', 'status': 'failed', 'error': 'No data for XYZ'}}))
        with mock.patch.object(backtest_module.time, 'sleep'):
            with self.assertRaises(algovex.BacktestFailed) as ctx:
                av.backtest('s1', 'XYZ', '2020-01-01')
        self.assertIn('No data', str(ctx.exception))


    def test_signals(self):
        sub = {'id': 7, 'strategy': {'id': 's1', 'name': 'NFP gold'}, 'symbol': 'XAUUSD', 'interval': '5m',
               'indicators': ['us-nonfarm-payrolls'], 'email': True, 'webhook_url': None, 'is_active': True,
               'created_at': '2026-12-16T05:00:00Z', 'last_evaluated_at': None, 'secret': 'whsec_x'}
        sig = {'id': 'sig_1', 'bar_close': '2026-12-04T13:40:00Z', 'action': 'BUY', 'symbol': 'XAUUSD', 'price': 3705.19,
               'interval': '5m', 'strategy': {'id': 's1', 'name': 'NFP gold'}, 'webhook': None,
               'release': {'indicator': 'us-nonfarm-payrolls', 'actual': -6, 'consensus': 90, 'surprise': -96}}
        av = client(FakeResponse(201, {'data': sub}), FakeResponse(200, {'data': [sub]}),
                    FakeResponse(200, {'data': [sig]}), FakeResponse(204, text=''))
        self.assertEqual(av.subscribe_signals({'id': 's1'}, 'XAUUSD', webhook_url='https://x.io/h')['secret'], 'whsec_x')
        self.assertEqual(av.session.calls[0][3], {'strategy': 's1', 'symbol': 'XAUUSD', 'interval': '5m',
                                                  'asset_type': 'fx', 'email': True, 'webhook_url': 'https://x.io/h'})
        self.assertEqual(av.signal_subscriptions()['strategy_name'].iloc[0], 'NFP gold')
        df = av.signals()
        self.assertEqual((df['action'].iloc[0], df['surprise'].iloc[0]), ('BUY', -96))
        self.assertIsNone(av.unsubscribe_signals(7))
        self.assertEqual(av.session.calls[-1][:2], ('DELETE', 'https://x/api/v1/signals/subscriptions/7/'))


if __name__ == '__main__':
    unittest.main()


class RegimeTests(unittest.TestCase):
    RESULT = {
        'start': '2010-01-31', 'end': '2010-03-31', 'periods': 3, 'frequency': 'monthly', 'regimes': ['Low', 'High'],
        'dimensions': [{'name': 'Inflation', 'method': 'threshold', 'labels': ['Low', 'High']}],
        'current': {'date': '2010-03-31', 'regime': 'High'}, 'dates': ['2010-01-31', '2010-02-28', '2010-03-31'],
        'timeline': [{'date': '2010-01-31', 'regime': 'Low', 'states': ['Low']},
                     {'date': '2010-02-28', 'regime': 'High', 'states': ['High']},
                     {'date': '2010-03-31', 'regime': 'High', 'states': ['High']}],
        'transitions': {'Low': {'Low': 0.0, 'High': 1.0}, 'High': {'Low': 0.0, 'High': 1.0}},
        'share': {'Low': 33.3, 'High': 66.7},
        'assets': [{'asset': 'SPY', 'rows': [{'regime': 'Low', 'annual_return': -5.0}, {'regime': 'High', 'annual_return': 9.0}]}],
        'curves': {'SPY': {'Buy and hold': [100, 101, 103], 'Low': [100, 99, 99], 'High': [100, 100, 102]}},
        'variables': [{'dimension': 'Inflation', 'variable': 'US CPI YoY', 'values': [1.0, 3.0, 3.1]}],
    }

    def test_build_apply_and_save(self):
        av = client(FakeResponse(body={'spec': {'x': 1}, 'result': self.RESULT}),
                    FakeResponse(201, {'data': {'id': 5, 'spec': {'normalized': True}}}))
        r = (av.new_regime(start='2010-01-01')
             .threshold('Inflation', algovex.indicator('us-cpi-yoy'), cuts=[2.5], labels=['Low', 'High'])
             .hmm('Macro', [algovex.indicator('us-cpi-yoy'), algovex.market('SPY', 'pct_change', 12)], states=3))
        res = r.apply(['SPY'])
        method, url, _, body = av.session.calls[0]
        self.assertEqual((method, url), ('POST', 'https://x/api/macro/v1/regimes/run/'))
        dims = body['spec']['dimensions']
        self.assertEqual(dims[0], {'name': 'Inflation', 'method': 'threshold', 'params': {'cuts': [2.5]},
                                   'labels': ['Low', 'High'],
                                   'variables': [{'source': 'indicator', 'code': 'us-cpi-yoy', 'transform': 'level'}]})
        self.assertEqual(dims[1]['variables'][1], {'source': 'market', 'symbol': 'SPY', 'transform': 'pct_change',
                                                   'window': 12})
        self.assertEqual(body['spec']['assets'], ['SPY'])
        self.assertEqual(res.stats.loc[('SPY', 'High'), 'annual_return'], 9.0)
        self.assertEqual(list(res.timeline['Inflation']), ['Low', 'High', 'High'])
        self.assertEqual(res.transitions.loc['Low', 'High'], 1.0)
        self.assertEqual(res.curves('SPY')['High'].iloc[-1], 102)
        self.assertEqual(res.current['regime'], 'High')
        r.save('Mine')
        self.assertEqual(av.session.calls[1][3]['spec']['assets'], ['SPY'])   # the tested assets are saved
        self.assertEqual((r.id, r.spec), (5, {'normalized': True}))
        self.assertEqual(av.session.calls[1][3]['run'], False)

    def test_saved_regimes_shared_with_the_web(self):
        spec = {'frequency': 'monthly', 'dimensions': [], 'assets': ['SPY']}
        av = client(FakeResponse(body={'data': [{'id': 7, 'name': 'Web one', 'created_via': 'web', 'spec': spec}]}),
                    FakeResponse(body={'data': {'id': 7, 'name': 'Web one', 'spec': spec}}),
                    FakeResponse(body={'spec': spec, 'result': self.RESULT}),
                    FakeResponse(body={'data': {'id': 7, 'spec': spec}}))
        self.assertEqual(list(av.regimes()['created_via']), ['web'])
        r = av.regime(7)
        self.assertEqual(r.apply().raw['periods'], 3)
        self.assertEqual(av.session.calls[2][3]['spec']['assets'], ['SPY'])
        r.save()
        self.assertEqual(av.session.calls[3][:2], ('PATCH', 'https://x/api/macro/v1/regimes/7/'))

    def test_upload_series_from_pandas(self):
        av = client(FakeResponse(201, {'data': {'id': 3}}))
        s = pd.Series([1.0, None, 2.0], index=pd.to_datetime(['2020-01-31', '2020-02-29', '2020-03-31']))
        self.assertEqual(av.upload_series('Fund', s, kind='returns'), 3)
        body = av.session.calls[0][3]
        self.assertEqual(body['points'], [['2020-01-31', 1.0], ['2020-03-31', 2.0]])
        self.assertEqual(body['kind'], 'returns')

    def test_allocation_alerts_and_changes(self):
        av = client(FakeResponse(201, {'data': {'id': 9, 'spec': {}}}),
                    FakeResponse(body={'data': {'id': 9, 'changes': [{'from': 'Low', 'to': 'High', 'as_of': '2026-12-01',
                                                                    'detected_at': '2026-12-02T21:45:00Z'}]}}),
                    FakeResponse(body={'data': {'alerts': {'email': False, 'webhook': False}}}))
        r = (av.new_regime().threshold('Inflation', algovex.indicator('us-cpi-yoy'), cuts=[3], labels=['Low', 'High'])
             .allocate({'High': 'GLD', 'Low': {'SPY': 0.6, 'TLT': 0.4}}, cost_bps=10))
        self.assertEqual(r.spec['allocation'], {'High': {'GLD': 1}, 'Low': {'SPY': 0.6, 'TLT': 0.4}})
        r.save('Mine', alerts=True)
        body = av.session.calls[0][3]
        self.assertEqual((body['alerts'], body['spec']['cost_bps']), ({'email': True}, 10))
        self.assertEqual(r.changes()['to'].tolist(), ['High'])
        self.assertEqual(av.regime_alerts(9, email=False), {'email': False, 'webhook': False})
        self.assertEqual(av.session.calls[2][3], {'alerts': {'email': False}})


class ToolsTests(unittest.TestCase):
    def test_check_lookahead_and_features(self):
        result = {'cpi': {'indicator': 'us-cpi-yoy', 'verdict': 'lookahead', 'summary': 's', 'checked': 2,
                          'counts': {'ok': 0, 'stale': 0, 'revised': 0, 'future': 2, 'unmatched': 0, 'no_data': 0},
                          'median_days_early': 14, 'matched_as': 'headline',
                          'examples': [{'date': '2020-01-31', 'status': 'future'}]},
                  'x': {'error': 'Unknown indicator'}}
        feats = {'columns': ['date', 'us-cpi-yoy', 'regime_7'], 'data': [['2020-01-31', 2.3, 'High']],
                 'meta': {'rows': 1}}
        av = client(FakeResponse(body={'data': result}), FakeResponse(body=feats))
        df = pd.DataFrame({'cpi': [2.5, None, 2.3], 'x': [1, 2, 3]},
                          index=pd.to_datetime(['2020-01-31', '2020-02-29', '2020-03-31']))
        out = av.check_lookahead(df, {'cpi': 'us-cpi-yoy', 'x': 'nope'})
        sent = av.session.calls[0][3]
        self.assertEqual(sent['columns']['cpi'], [['2020-01-31', 2.5], ['2020-03-31', 2.3]])
        self.assertEqual(out.loc['cpi', 'verdict'], 'lookahead')
        self.assertEqual(out.loc['x', 'verdict'], 'error')
        self.assertEqual(len(out.attrs['examples']['cpi']), 1)
        f = av.features(set='us_core', start='2020-01-01', regimes=[7])
        self.assertEqual(av.session.calls[1][2]['regimes'], '7')
        self.assertEqual(f.loc['2020-01-31', 'regime_7'], 'High')


class RegimeExtrasTests(unittest.TestCase):
    def test_around_switches_variants_and_series_as_of(self):
        raw = dict(RegimeTests.RESULT, variants=3)
        raw['assets'] = [dict(raw['assets'][0], switches={'offsets': [-1, 0, 1], 'regimes': {
            'Low': {'n': 2, 'entries': 2, 'path': [-0.5, 0.0, 1.5]}, 'High': {'n': 0, 'entries': 1, 'path': None}}})]
        res = algovex.RegimeResult(raw)
        sw = res.around_switches('SPY')
        self.assertEqual(sw.loc['Low', 1], 1.5)
        self.assertEqual(sw.loc['High', 'n'], 0)
        self.assertEqual(res.variants, 3)
        av = client(FakeResponse(body={'spec': {}, 'result': RegimeTests.RESULT}))
        r = av.new_regime().trend('Growth', algovex.indicator('us-industrial-production-yoy')).allocate({'Above trend': 'SPY'})
        r.series(as_of='2020-03-31')
        sent = av.session.calls[0][3]['spec']
        self.assertEqual((sent['end'], sent['assets']), ('2020-03-31', []))
        self.assertNotIn('allocation', sent)


class RevisionsTests(unittest.TestCase):
    def test_revisions_frame_and_summary(self):
        body = {'indicator': 'us-nonfarm-payrolls', 'summary': {'overall': {'mean': -3.4}}, 'meta': {},
                'data': [{'period': '2024-06-01', 'published': '2024-07-05', 'first': 206.0, 'latest': 87.0,
                          'revision': -119.0}]}
        av = client(FakeResponse(body=body))
        df = av.revisions('us-nonfarm-payrolls', start='2000-01-01')
        self.assertEqual(av.session.calls[0][2], {'indicator': 'us-nonfarm-payrolls', 'start': '2000-01-01'})
        self.assertEqual(df.loc['2024-06-01', 'revision'], -119.0)
        self.assertEqual(df.attrs['summary']['overall']['mean'], -3.4)

    def test_surprises_frame(self):
        body = {'summary': {'by_benchmark': {'consensus': {'mean': -3.5}}}, 'meta': {}, 'benchmarks': ['consensus'],
                'data': [{'release_date': '2026-12-11', 'period': '2026-12-06', 'actual': 189.0, 'consensus': 195.0,
                          'surprise_consensus': -6.0, 'z_consensus': -0.8}]}
        av = client(FakeResponse(body=body))
        df = av.surprises('us-initial-claims')
        self.assertEqual(df.loc['2026-12-11', 'z_consensus'], -0.8)
        self.assertEqual(df.attrs['summary']['by_benchmark']['consensus']['mean'], -3.5)

    def test_expectations_with_path(self):
        body = {'summary': {'drift_24h': {'toward_actual_pct': 62.5}}, 'meta': {},
                'data': [{'release_id': 5, 'release_date': '2026-12-11', 't24h': 196.0, 'close': 192.0, 'actual': 189.0}],
                'path': {'points': [['2026-12-10T13:30:00+00:00', 196.0], ['2026-12-11T13:25:00+00:00', 192.0]]}}
        av = client(FakeResponse(body=body))
        df = av.expectations('us-initial-claims', release=5)
        self.assertEqual(df.loc['2026-12-11', 'close'], 192.0)
        self.assertEqual(df.attrs['path'].iloc[-1], 192.0)
        self.assertEqual(df.attrs['summary']['drift_24h']['toward_actual_pct'], 62.5)


class BriefTests(unittest.TestCase):
    def test_brief_frame_and_markdown(self):
        body = {'date': '2026-12-24', 'tz': 'America/New_York', 'markdown': '# Release brief',
                'releases': [{'scheduled_at': '2026-12-24T13:30:00+00:00', 'country': 'US', 'indicator': 'us-initial-claims',
                              'name': 'Initial Jobless Claims', 'importance': 'medium', 'consensus': None,
                              'market_implied': 183.4, 'notes': ['x'], 'history': {}}]}
        av = client(FakeResponse(body=body))
        df = av.brief('2026-12-24', country=['US'])
        self.assertEqual(av.session.calls[0][2]['country'], 'US')
        self.assertEqual(df.loc[0, 'market_implied'], 183.4)
        self.assertTrue(df.attrs['markdown'].startswith('# Release brief'))


class TemplateTests(unittest.TestCase):
    def test_template_writes_notebook(self):
        import os
        import tempfile
        nb = {'cells': [], 'nbformat': 4}
        av = client(FakeResponse(body=nb, headers={'Content-Disposition': 'attachment; filename="algovex-revisions-x.ipynb"'}),
                    FakeResponse(body=nb, headers={}))
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            path = av.template('revisions', indicator='us-cpi-mom')
            self.assertEqual(path, 'algovex-revisions-x.ipynb')
            self.assertEqual(json.load(open(path))['nbformat'], 4)
            r = av.new_regime().trend('Growth', algovex.indicator('us-industrial-production-yoy'))
            av.template('regime', path='mine.ipynb', regime=r)
            self.assertEqual(av.session.calls[1][0], 'POST')
            self.assertIn('dimensions', av.session.calls[1][3]['params']['spec'])


class BrowserLabTests(unittest.TestCase):
    """Algovex Lab (Pyodide): the key comes from the lab's hidden config file, never from the notebook."""

    def test_reads_the_lab_config_in_pyodide_only(self):
        import tempfile
        from algovex import client as client_module
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            json.dump({'api_key': 'avx_lab', 'base_url': 'https://algovex.ai/api'}, f)
        with mock.patch.dict('os.environ', {}, clear=True), mock.patch.object(client_module, 'BROWSER_CONFIG', f.name):
            with mock.patch.object(client_module.sys, 'platform', 'emscripten'):
                av = algovex.Client(session=FakeSession([]))
                self.assertEqual((av.api_key, av.base_url), ('avx_lab', 'https://algovex.ai/api'))
                self.assertNotIn('User-Agent', av.session.headers)  # browsers refuse it
                self.assertEqual(algovex.Client(api_key='avx_mine', session=FakeSession([])).api_key, 'avx_mine')
            with self.assertRaises(algovex.AuthenticationError):  # not in a browser: the file is ignored
                algovex.Client()

    def test_mixed_iso_timestamps_and_a_quiet_brief(self):
        from algovex.client import _utc
        idx = _utc(['2026-11-24T17:45:00.117963+00:00', '2026-11-24T18:00:00+00:00'])
        self.assertEqual(str(idx[1]), '2026-11-24 18:00:00+00:00')
        b = client(FakeResponse(body={'date': '2026-12-20', 'releases': [], 'markdown': '# Release brief'})).brief('2026-12-20')
        self.assertEqual(len(b), 0)
        self.assertIn('consensus', b.columns)


class DepthTests(unittest.TestCase):
    def test_as_of_cuts_every_end_and_sets_series_as_of(self):
        av = client(FakeResponse(body={'data': [], 'meta': {}}), FakeResponse(body={'data': [], 'meta': {}}),
                    FakeResponse(body={'data': [], 'meta': {}}))
        with av.as_of('2023-06-01'):
            av.series('us-cpi-mom')
            av.releases('us-cpi-mom', end='2024-01-01')
        av.releases('us-cpi-mom', end='2024-01-01')
        calls = av.session.calls
        self.assertEqual(calls[0][2]['as_of'], '2023-06-01')
        self.assertEqual(calls[1][2]['end'], '2023-06-01')
        self.assertEqual(calls[2][2]['end'], '2024-01-01')  # outside the block: unchanged

    def test_cache_reuses_answers_and_keeps_past_as_of(self):
        import tempfile
        body = {'data': [{'period': '2023-04-01', 'value': 0.4}], 'meta': {}}
        with tempfile.TemporaryDirectory() as d:
            av = algovex.Client(api_key='avx_test', base_url='https://x/api', cache=d, cache_ttl=0,
                                session=FakeSession([FakeResponse(body=body), FakeResponse(body=body)]))
            av.series('us-cpi-mom', as_of='2023-06-01')
            again = av.series('us-cpi-mom', as_of='2023-06-01')  # past as_of: kept despite ttl 0
            self.assertEqual(len(av.session.calls), 1)
            self.assertEqual(again.iloc[0], 0.4)
            av.series('us-cpi-mom')  # no as_of + ttl 0: asks again
            self.assertEqual(len(av.session.calls), 2)
            self.assertEqual(av.clear_cache(), 2)

    def test_blackouts_and_blackout(self):
        av = client(FakeResponse(body={'windows': [
            {'start': '2026-06-05T12:00:00+00:00', 'end': '2026-06-05T14:00:00+00:00', 'indicators': ['us-cpi-mom']}]}))
        w = av.blackouts(['us-cpi-mom'], start='2026-01-01')
        self.assertEqual(av.session.calls[0][2]['indicator'], 'us-cpi-mom')
        bars = pd.DataFrame({'close': [1, 2, 3]},
                            index=pd.to_datetime(['2026-06-05 11:00', '2026-06-05 13:00', '2026-06-05 15:00']))
        self.assertEqual(list(algovex.blackout(bars, w)['close']), [1, 3])
        self.assertEqual(list(algovex.blackout(bars, w, mode='keep')['close']), [2])
        self.assertEqual(list(algovex.blackout(bars, w, mode='flag')['blackout']), [False, True, False])
        self.assertEqual(len(algovex.blackout(bars, w.iloc[0:0])), 3)

    def test_compare_and_venues_and_next_releases(self):
        av = client(
            FakeResponse(body={'indicators': [{'indicator': 'a'}, {'indicator': 'b'}], 'pairs': [{'a': 'a', 'b': 'b'}],
                               'data': [{'period': '2026-10-01', 'a': {'actual': 3.0, 'release_date': '2026-11-12'},
                                         'b': {'actual': 2.0, 'release_date': '2026-11-19'}}], 'meta': {}}),
            FakeResponse(body={'scorecard': {'venues': {'kalshi': {'releases': 3, 'exact_rate': 0.5}},
                                             'head_to_head': {'both_priced': 0}, 'by_indicator': []},
                               'mismatches': {'releases': [{'release_id': 1, 'indicator': 'x', 'name': 'X',
                                                            'scheduled_at': '2027-01-13T13:30:00Z', 'consensus': 0.3,
                                                            'kalshi': {'implied': 0.31}, 'polymarket': {'implied': 0.18},
                                                            'gap': 0.13, 'gap_steps': 1.3}]}}),
            FakeResponse(body={'asset': 'usdjpy', 'releases': [
                {'release_id': 1, 'indicator': 'us-cpi-mom', 'scheduled_at': '2027-01-13T13:30:00Z',
                 'typical_move_30m': {'median_abs': 0.21, 'p90_abs': 0.5, 'n': 30}}]}))
        df = av.compare(['a', 'b'])
        self.assertEqual(df[('b', 'actual')].iloc[0], 2.0)
        v = av.market_venues()
        self.assertEqual(v.loc['kalshi', 'exact_rate'], 0.5)
        self.assertEqual(v.attrs['mismatches']['gap_steps'].iloc[0], 1.3)
        n = av.next_releases('JPY')
        self.assertEqual(n['move_median_30m'].iloc[0], 0.21)

    def test_central_banks_tone_and_speeches(self):
        decisions = {'code': 'us-fed-rate-decision', 'bank': 'Fed', 'country': 'US', 'decisions': [
            {'date': '2026-12-09', 'rate': 4.25, 'move_bp': 0, 'tone': 1.0, 'has_text': True},
            {'date': '2026-10-28', 'rate': 4.25, 'move_bp': -25, 'tone': 0.5, 'has_text': True},
            {'date': '2026-09-16', 'rate': 4.5, 'move_bp': -25, 'tone': None, 'has_text': False}]}
        tone = {'score': 1.0, 'label': 'Hawkish', 'summary': 's', 'reason': 'r', 'quotes': ['q']}
        av = client(
            FakeResponse(body={'data': [{'code': 'us-fed-rate-decision', 'bank': 'Fed', 'rate': 4.25}], 'meta': {}}),
            FakeResponse(body={'data': decisions, 'meta': {'count': 3}}),
            FakeResponse(body={'data': {'blocks': [], 'tone': tone}}),
            FakeResponse(body={'data': [{'id': 'powell20261201a', 'speaker': 'Jerome H. Powell',
                                         'delivered_at': '2026-12-01T17:00:00Z', 'tone': tone},
                                        {'id': 'cook20261120a', 'speaker': 'Lisa D. Cook',
                                         'delivered_at': '2026-11-20T15:00:00Z', 'tone': None}], 'meta': {}}),
            FakeResponse(body={'data': {'id': 'powell20261201a', 'paragraphs': ['Thank you.']}}))
        self.assertEqual(av.central_banks().loc['us-fed-rate-decision', 'rate'], 4.25)
        th = av.tone_history()
        self.assertEqual(list(th['tone']), [0.5, 1.0])  # oldest first, unscored meeting dropped
        self.assertEqual(th['tone_change'].iloc[-1], 0.5)
        self.assertEqual(th.attrs['bank'], 'Fed')
        self.assertEqual(av.statement('us-fed-rate-decision', '2026-12-09')['tone']['label'], 'Hawkish')
        self.assertIn('/central-banks/us-fed-rate-decision/statements/2026-12-09/', av.session.calls[2][1])
        sp = av.speeches(speaker='powell')
        self.assertEqual(sp['tone'].iloc[0], 1.0)
        self.assertTrue(pd.isna(sp['tone'].iloc[1]))
        self.assertEqual(str(sp['delivered_at'].dt.tz), 'UTC')
        self.assertEqual(av.session.calls[3][2]['speaker'], 'powell')
        self.assertEqual(av.speech('powell20261201a')['paragraphs'], ['Thank you.'])

    def test_watch_calls_back_once_per_release(self):
        upd = lambda rows, t: FakeResponse(body={'data': rows, 'meta': {'server_time': t}})  # noqa: E731
        r1 = {'id': 1, 'indicator': 'us-cpi-mom', 'actual': 0.3}
        r2 = {'id': 2, 'indicator': 'us-jobless', 'actual': 220}
        av = client(upd([r1, r2], 't1'), upd([r1], 't2'), *[upd([], 't3')] * 5)
        got = []
        with mock.patch('time.sleep'), mock.patch('time.monotonic', side_effect=[0, 0, 1, 2, 9, 9]):
            n = av.on_release('us-cpi-mom', got.append, timeout=5)
        self.assertEqual((n, [r['id'] for r in got]), (1, [1]))
        self.assertEqual(av.session.calls[1][2]['since'], 't1')

    def test_status(self):
        entry = {'agency': 'Australian Bureau of Statistics', 'status': 'outage', 'message': 'ABS is offline.',
                 'since': '2026-12-23T00:00:00+00:00', 'expected_back': '2027-01-03T22:00:00+00:00', 'url': None,
                 'indicators': None, 'expected': []}
        av = client(FakeResponse(body={'data': [entry], 'meta': {'count': 1}}), FakeResponse(body={'data': [], 'meta': {}}))
        df = av.status()
        self.assertEqual(df.loc['Australian Bureau of Statistics', 'status'], 'outage')
        self.assertEqual(df.loc['Australian Bureau of Statistics', 'expected_back'], pd.Timestamp('2027-01-03 22:00', tz='UTC'))
        self.assertEqual(av.session.calls[0][1], 'https://x/api/macro/v1/status/')
        self.assertTrue(av.status().empty)

    def test_corrections_schedule_changes_and_feedback(self):
        from datetime import date, datetime
        fix = {'release_id': 5, 'indicator': 'cn-cpi-yoy', 'field': 'actual', 'old_value': 0.2, 'new_value': 0.6,
               'reason': 'October republished as November', 'corrected_at': '2026-12-31T05:00:00+00:00'}
        moved = {'indicator': 'us-cpi-yoy', 'kind': 'moved', 'old_scheduled_at': '2027-01-13T13:30:00+00:00',
                 'new_scheduled_at': '2027-01-14T13:30:00+00:00'}
        av = client(FakeResponse(body={'data': [fix], 'meta': {'count': 1}}),
                    FakeResponse(body={'data': [moved], 'meta': {'count': 1}}),
                    FakeResponse(status=201, body={'data': {'id': 7, 'received': True}}))
        df = av.corrections(since=date(2026, 12, 1), indicator=['cn-cpi-yoy', 'cn-ppi-yoy'])
        self.assertEqual(df.loc[0, 'corrected_at'], pd.Timestamp('2026-12-31 05:00', tz='UTC'))
        self.assertEqual(av.session.calls[0][2], {'since': '2026-12-01', 'indicator': 'cn-cpi-yoy,cn-ppi-yoy'})
        df = av.schedule_changes(since=datetime(2026, 12, 1, 12, 0))
        self.assertEqual(df.loc[0, 'new_scheduled_at'], pd.Timestamp('2027-01-14 13:30', tz='UTC'))
        self.assertEqual(av.session.calls[1][2]['since'], '2026-12-01T12:00:00')
        self.assertEqual(av.feedback('Please add Brazil', kind='missing_data'), {'id': 7, 'received': True})
        method, url, _, body = av.session.calls[2][:4]
        self.assertEqual((method, url, body), ('POST', 'https://x/api/macro/v1/feedback/',
                                               {'message': 'Please add Brazil', 'kind': 'missing_data'}))

    def test_fomc_minutes(self):
        row = {'date': '2026-12-30', 'meeting_date': '2026-12-09', 'published_at': '2026-12-30T19:00:00Z',
               'url': 'https://fed/x', 'page': 'https://algovex.ai/economic-calendar/fomc-minutes/2026-12-30/',
               'words': 4178, 'tone': {'score': 2.0, 'label': 'very hawkish', 'summary': 's', 'reason': 'r',
                                       'quotes': []}}
        one = {**row, 'sections': [{'heading': "Policymakers' Discussion", 'paragraphs': ['p']}]}
        av = client(FakeResponse(body={'data': [row], 'meta': {'count': 1}}), FakeResponse(body={'data': one}))
        df = av.fomc_minutes(start='2026-01-01')
        self.assertEqual(df.index[0], pd.Timestamp('2026-12-30'))
        self.assertEqual(df.loc['2026-12-30', 'meeting_date'], pd.Timestamp('2026-12-09'))
        self.assertEqual((df.iloc[0]['tone'], df.iloc[0]['tone_label']), (2.0, 'very hawkish'))
        self.assertEqual(df.iloc[0]['published_at'], pd.Timestamp('2026-12-30 19:00', tz='UTC'))
        self.assertEqual(av.session.calls[0][2]['start'], '2026-01-01')
        self.assertEqual(av.fomc_minutes_text('2026-12-30')['sections'][0]['heading'], "Policymakers' Discussion")
        self.assertTrue(av.session.calls[1][1].endswith('/macro/v1/fomc-minutes/2026-12-30/'))

    def test_spreads(self):
        row = {'country': 'MX', 'name': 'Mexico', 'date': '2026-12-15', 'spread': 4.3, 'own': 9.14, 'us': 4.84,
               'method': 'auction', 'fair': 4.43, 'band': [3.9, 5.0], 'verdict': 'unreliable', 'path': '/x/'}
        one = {'country': 'MX', 'describe': {'spread': 4.3}, 'locked': {},
               'history': [{'date': '2026-12-15', 'spread': 4.3, 'own': 9.14, 'us': 4.84},
                           {'date': '2026-11-17', 'spread': 4.5, 'own': 9.3, 'us': 4.8}],
               'download': [{'date': '2026-12-15', 'spread': 4.3, 'vix': 25.4}],
               'fair_series': [{'date': '2026-12-15', 'fair': 4.43}]}
        av = client(FakeResponse(body={'data': [row], 'meta': {'count': 1}}),
                    FakeResponse(body={'data': one, 'meta': {'level': 3}}))
        self.assertEqual(av.spreads().loc['MX', 'spread'], 4.3)
        mx = av.spread('mx')
        self.assertEqual(av.session.calls[1][1], 'https://x/api/macro/v1/spreads/MX/')
        self.assertEqual(list(mx['history'].index), [pd.Timestamp('2026-11-17'), pd.Timestamp('2026-12-15')])
        self.assertEqual((mx['download'].loc['2026-12-15', 'vix'], mx['fair_series']['fair'].iloc[0]), (25.4, 4.43))
        self.assertEqual(mx['meta']['level'], 3)


class EventStudyTests(unittest.TestCase):
    def test_waits_while_computing_then_frames(self):
        done = {'status': 'ok', 'groups': {
            'above': {'label': 'Hotter', 'n': 2, 'windows': {'60m': {'n': 2, 'mean': 0.2, 't': 2.1}}, 'path': [0, 0.1]},
            'all': {'label': 'All', 'n': 3, 'windows': {'60m': {'n': 3, 'mean': 0.0, 't': 0.1}}, 'path': None}},
            'contrast': {'60m': {'diff': 0.5, 't': 3.0}}, 'notes': ['n'],
            'releases': [{'id': 1, 'time': '2026-12-10T13:30:00Z', 'surprise': 0.1, 'returns': {'60m': 0.2}}]}
        av = client(FakeResponse(status=202, body={'status': 'computing', 'missing': 4}), FakeResponse(body=done))
        with mock.patch('time.sleep'):
            df = av.event_study('us-cpi-mom', 'usdjpy', windows=['60m'], regime='quadrants',
                                regime_states=['Growth rising · Inflation rising'])
        self.assertEqual(df.loc[('above', '60m'), 'mean'], 0.2)
        self.assertEqual(df.attrs['releases']['ret_60m'].iloc[0], 0.2)
        self.assertEqual(list(df.attrs['paths'].columns), ['above'])
        body = av.session.calls[0][3]
        self.assertEqual(body['regime'], {'preset': 'quadrants', 'states': ['Growth rising · Inflation rising']})
        with self.assertRaises(ValueError):
            av.event_study('us-cpi-mom', regime='quadrants')
