"""flask_sse_from_upstream stops and closes the upstream request when the client disconnects."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask  # noqa: E402

from shared.backends import streaming  # noqa: E402


class FakeUpstream:
    def __init__(self, n):
        self.lines = [
            f'data: {{"choices":[{{"delta":{{"content":"t{i} "}}}}]}}\n\n'.encode() for i in range(n)
        ]
        self.closed = False
        self.headers = {"content-type": "text/event-stream"}

    def iter_content(self, chunk_size=1024):
        for line in self.lines:
            if self.closed:
                return
            yield line

    def close(self):
        self.closed = True


def _run(n, gone_after=None):
    app = Flask(__name__)
    upstream = FakeUpstream(n)
    completed = []
    reads = {"n": 0}

    def client_gone():
        reads["n"] += 1
        return gone_after is not None and reads["n"] > gone_after

    environ = {"waitress.client_disconnected": client_gone}
    with app.test_request_context("/v1/chat/completions", method="POST", environ_base=environ):
        resp = streaming.flask_sse_from_upstream(upstream, on_complete=completed.append)
    body = b"".join(resp.response)
    return upstream, completed, body


def test_disconnect_closes_upstream_and_skips_completion():
    upstream, completed, body = _run(50, gone_after=3)
    assert upstream.closed
    assert completed == []
    assert body.count(b"data:") <= 4


def test_full_stream_completes_and_closes():
    upstream, completed, body = _run(5)
    assert upstream.closed
    assert completed and "t4" in completed[0]
    assert b"[DONE]" in body
