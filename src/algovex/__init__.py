"""Algovex: economic releases, consensus, prediction-market odds, point-in-time history and backtests."""
__version__ = '0.2.1'

from .backtest import Backtest  # noqa: E402
from .client import Client  # noqa: E402
from .errors import (AlgovexError, AuthenticationError, BacktestFailed, NotFound, PermissionDenied,  # noqa: E402
                     RateLimited, Timeout)

__all__ = ['Client', 'Backtest', 'AlgovexError', 'AuthenticationError', 'BacktestFailed', 'NotFound',
           'PermissionDenied', 'RateLimited', 'Timeout', '__version__']
