class AlgovexError(Exception):
    """An error response from the API: `status` is the HTTP status, `detail` the API's message."""

    def __init__(self, status, detail, body=None):
        super().__init__(f'{status}: {detail}')
        self.status = status
        self.detail = detail
        self.body = body or {}


class AuthenticationError(AlgovexError):
    """401: missing, malformed or revoked key."""


class PermissionDenied(AlgovexError):
    """403: the endpoint or date range needs a higher plan."""


class NotFound(AlgovexError):
    """404: unknown indicator, release, backtest or strategy."""


class RateLimited(AlgovexError):
    """429: a rate limit (requests per minute or day) or a backtest limit (runs per day, runs in flight).
    `retry_after` is set (seconds) for the per-minute request limit."""

    def __init__(self, status, detail, body=None, retry_after=None):
        super().__init__(status, detail, body)
        self.retry_after = retry_after


class BacktestFailed(AlgovexError):
    """A backtest finished with status 'failed'."""


class Timeout(AlgovexError):
    """Backtest.wait() ran out of time; the run continues on the server."""
