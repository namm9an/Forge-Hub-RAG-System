import asyncio
import pytest


async def invoke(middleware, chunks, headers=(), *, method="POST"):
    queue = list(chunks)
    output = []
    async def receive():
        return {"type": "http.request", "body": queue.pop(0), "more_body": bool(queue)}
    async def send(message):
        output.append(message)
    await middleware({"type": "http", "method": method, "path": "/api/test", "headers": headers}, receive, send)
    return output


@pytest.mark.asyncio
async def test_actual_body_limit_prevents_parser_execution():
    from app.middleware import RequestLimits
    invoked = []
    async def parser(scope, receive, send):
        invoked.append(True)
    output = await invoke(RequestLimits(parser, max_body_bytes=4, max_inflight=1), [b"123", b"45"])
    assert output[0]["status"] == 413
    assert not invoked


@pytest.mark.asyncio
async def test_small_body_replays_exactly_and_adds_security_headers():
    from app.middleware import RequestLimits
    async def parser(scope, receive, send):
        message = await receive()
        assert message["body"] == b"1234"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    output = await invoke(RequestLimits(parser, max_body_bytes=4, max_inflight=1), [b"12", b"34"])
    assert output[0]["status"] == 200
    assert (b"x-content-type-options", b"nosniff") in output[0]["headers"]


def held_stream():
    entered, release = asyncio.Event(), asyncio.Event()

    async def handler(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": b"data: running\n\n", "more_body": True})
        entered.set()
        await release.wait()
        await send({"type": "http.response.body", "body": b"data: finished\n\n"})

    return handler, entered, release


@pytest.mark.asyncio
async def test_browser_can_preflight_and_read_admission_retry_while_a_stream_holds_the_slot(monkeypatch):
    from starlette.middleware.cors import CORSMiddleware
    from app import middleware

    site = "https://frontend.example.test"
    monkeypatch.setattr(middleware, "ADMISSION_WAIT_SECONDS", 0.03)
    handler, entered, release = held_stream()
    cors = CORSMiddleware(handler, allow_origins=[site], allow_methods=["POST"])
    app = middleware.RequestLimits(cors, max_body_bytes=4, max_inflight=1, allowed_origins=[site])
    first = asyncio.create_task(invoke(app, [b""]))
    await entered.wait()
    origin = (b"origin", site.encode())
    try:
        preflight = await invoke(app, [b""], (origin, (b"access-control-request-method", b"POST")), method="OPTIONS")
        assert preflight[0]["status"] == 200
        assert dict(preflight[0]["headers"])[b"cache-control"] == b"no-store"
        blocked = await invoke(app, [b""], (origin,))
        assert blocked[0]["status"] == 429
        headers = dict(blocked[0]["headers"])
        assert headers[b"access-control-allow-origin"] == site.encode()
        assert headers[b"access-control-expose-headers"] == b"Retry-After"
        assert headers[b"retry-after"] == b"1"
        assert headers[b"cache-control"] == b"no-store"
    finally:
        release.set()
        await first


@pytest.mark.asyncio
async def test_admission_waits_until_the_previous_stream_finishes():
    from app.middleware import RequestLimits

    handler, entered, release = held_stream()
    middleware = RequestLimits(handler, max_body_bytes=4, max_inflight=1)
    first = asyncio.create_task(invoke(middleware, [b""]))
    await entered.wait()
    second = asyncio.create_task(invoke(middleware, [b""]))
    try:
        await asyncio.sleep(0)
        assert not second.done()
        assert middleware._loop_admission().waiting == 1
    finally:
        release.set()
        responses = await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
    assert [events[0]["status"] for events in responses] == [200, 200]


@pytest.mark.asyncio
async def test_admission_timeout_returns_retry_after_and_no_store(monkeypatch):
    from app import middleware

    assert middleware.ADMISSION_WAIT_SECONDS == 2
    monkeypatch.setattr(middleware, "ADMISSION_WAIT_SECONDS", 0.03)
    handler, entered, release = held_stream()
    limited = middleware.RequestLimits(handler, max_body_bytes=4, max_inflight=1)
    first = asyncio.create_task(invoke(limited, [b""]))
    await entered.wait()
    try:
        response = await asyncio.wait_for(invoke(limited, [b""]), timeout=1)
        assert response[0]["status"] == 429
        headers = dict(response[0]["headers"])
        assert headers[b"retry-after"] == b"1"
        assert headers[b"cache-control"] == b"no-store"
        assert limited._loop_admission().waiting == 0
    finally:
        release.set()
        await first
    assert (await invoke(limited, [b""]))[0]["status"] == 200


@pytest.mark.asyncio
async def test_admission_queue_is_bounded_and_cancellation_frees_wait_slot():
    from app.middleware import RequestLimits

    handler, entered, release = held_stream()
    middleware = RequestLimits(handler, max_body_bytes=4, max_inflight=1)
    first = asyncio.create_task(invoke(middleware, [b""]))
    await entered.wait()
    waiters = [asyncio.create_task(invoke(middleware, [b""])) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        assert middleware._loop_admission().waiting == 2
        response = await asyncio.wait_for(invoke(middleware, [b""]), timeout=1)
        assert response[0]["status"] == 429
        waiters[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiters[0]
        assert middleware._loop_admission().waiting == 1
        waiters.append(asyncio.create_task(invoke(middleware, [b""])))
        await asyncio.sleep(0)
        assert middleware._loop_admission().waiting == 2
    finally:
        release.set()
        active = [task for task in [first, *waiters] if not task.cancelled()]
        responses = await asyncio.wait_for(asyncio.gather(*active), timeout=2)
    assert [events[0]["status"] for events in responses] == [200, 200, 200]


@pytest.mark.asyncio
@pytest.mark.parametrize("headers,chunks", [
    ([(b"content-length", b"1"), (b"content-length", b"2")], [b"x"]),
    ([(b"content-length", b"1"), (b"transfer-encoding", b"chunked")], [b"x"]),
    ([(b"content-length", b"+1")], [b"x"]),
    ([(b"content-length", b" 1")], [b"x"]),
    ([(b"content-length", b"2")], [b"x"]),
    ([(b"authorization", b"Bearer one"), (b"authorization", b"Bearer two")], [b""]),
])
async def test_ambiguous_framing_and_identity_headers_are_rejected_before_handler(headers, chunks):
    from app.middleware import RequestLimits
    called = []
    async def handler(scope, receive, send):
        called.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})
    output = await invoke(RequestLimits(handler, max_body_bytes=10, max_inflight=1), chunks, headers)
    assert output[0]["status"] == 400
    assert not called


@pytest.mark.asyncio
async def test_early_limit_failures_are_also_not_cacheable():
    from app.middleware import RequestLimits
    async def handler(scope, receive, send):
        raise AssertionError("must not run")
    output = await invoke(RequestLimits(handler, max_body_bytes=1, max_inflight=1), [b"xx"])
    assert output[0]["status"] == 413
    assert (b"cache-control", b"no-store") in output[0]["headers"]


@pytest.mark.asyncio
async def test_endpoint_cannot_override_protected_response_cache_policy():
    from app.middleware import RequestLimits
    async def handler(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"cache-control", b"public, max-age=86400")]})
        await send({"type": "http.response.body", "body": b"private"})
    output = await invoke(RequestLimits(handler, max_body_bytes=1, max_inflight=1), [b""])
    values = [value for name, value in output[0]["headers"] if name == b"cache-control"]
    assert values == [b"no-store"]
