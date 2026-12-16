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

    def test_failed_backtest_raises(self):
        av = client(FakeResponse(202, {'id': 'b1', 'status': 'running'}),
                    FakeResponse(200, {'data': {'id': 'b1', 'status': 'failed', 'error': 'No data for XYZ'}}))
        with mock.patch.object(backtest_module.time, 'sleep'):
            with self.assertRaises(algovex.BacktestFailed) as ctx:
                av.backtest('s1', 'XYZ', '2020-01-01')
        self.assertIn('No data', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
