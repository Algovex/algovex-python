"""Algovex: economic releases, consensus, prediction-market odds, point-in-time history and backtests."""
__version__ = '0.4.0'

from .backtest import Backtest  # noqa: E402
from .client import Client, blackout  # noqa: E402
from .errors import (AlgovexError, AuthenticationError, BacktestFailed, NotFound, PermissionDenied,  # noqa: E402
                     RateLimited, Timeout)
from .regimes import Regime, RegimeResult, indicator, market, preset, surprise, user_series  # noqa: E402

__all__ = ['Client', 'blackout', 'Backtest', 'Regime', 'RegimeResult', 'indicator', 'market', 'preset', 'surprise', 'user_series',
           'AlgovexError', 'AuthenticationError', 'BacktestFailed', 'NotFound', 'PermissionDenied', 'RateLimited',
           'Timeout', '__version__']
