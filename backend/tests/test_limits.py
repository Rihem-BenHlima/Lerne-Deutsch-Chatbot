from backend.app.api.limits import RateLimiter


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_blocks_after_limit_and_reports_wait():
    clock = Clock()
    limiter = RateLimiter(limit=3, window=60, clock=clock)
    assert [limiter.check("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    clock.now = 10
    assert limiter.check("a") == 50


def test_clients_are_counted_separately():
    limiter = RateLimiter(limit=1, window=60, clock=Clock())
    assert limiter.check("a") == 0.0
    assert limiter.check("b") == 0.0
    assert limiter.check("a") > 0


def test_window_expires_and_memory_is_swept():
    clock = Clock()
    limiter = RateLimiter(limit=1, window=60, clock=clock)
    limiter.check("a")
    clock.now = 61
    limiter.check("b")
    assert "a" not in limiter.hits
    assert limiter.check("a") == 0.0
