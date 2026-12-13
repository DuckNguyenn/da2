"""Local-only JPEG publisher for the laptop camera bridge."""
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import secrets
import threading
import time
from urllib.parse import parse_qs, urlsplit

MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_FRAME_AGE = .25


@dataclass(frozen=True)
class PublishedFrame:
    index: int
    captured_at: float
    jpeg: bytes


class FrameStore:
    def __init__(self):
        self.session = secrets.token_hex(8)
        self._condition = threading.Condition()
        self._latest = None
        self._closed = False
        self._index = -1

    def publish(self, jpeg, captured_at=None):
        captured_at = time.monotonic() if captured_at is None else float(captured_at)
        if not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= MAX_JPEG_BYTES:
            raise ValueError('invalid JPEG payload size')
        if not math.isfinite(captured_at) or captured_at < 0:
            raise ValueError('invalid capture timestamp')
        with self._condition:
            if self._closed:
                raise RuntimeError('camera publisher is closed')
            self._index += 1
            self._latest = PublishedFrame(self._index, captured_at, jpeg)
            self._condition.notify_all()

    def peek(self):
        with self._condition:
            return self._latest

    def wait_after(self, index=-1, timeout=0.2):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or
                                     (self._latest is not None and self._latest.index > index), timeout)
            return None if self._closed or self._latest is None or self._latest.index <= index else self._latest

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def make_server(store, port=8766):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data=b'', **headers):
            self.send_response(status)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.send_header('X-DA2-Session', store.session)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            if data:
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            request = urlsplit(self.path)
            if request.path == '/health':
                frame = store.peek()
                ready = frame is not None and time.monotonic() - frame.captured_at <= MAX_FRAME_AGE
                self.reply(200, json.dumps({'ready': ready, 'frame': frame.index if frame else None}).encode(),
                           **{'Content-Type': 'application/json'})
                return
            if request.path != '/frame':
                self.reply(404)
                return
            try:
                query = parse_qs(request.query, strict_parsing=True) if request.query else {}
                value = query.get('after', ['-1'])
                if set(query) - {'after'} or len(value) != 1 or len(value[0]) > 20:
                    raise ValueError('invalid query')
                after = int(value[0])
                if not -1 <= after < 2**63:
                    raise ValueError('invalid frame index')
            except ValueError:
                self.reply(400)
                return
            frame = store.wait_after(after)
            age = time.monotonic() - frame.captured_at if frame else float('inf')
            if frame is None or not 0 <= age <= MAX_FRAME_AGE:
                self.reply(503)
                return
            self.reply(200, frame.jpeg, **{'Content-Type': 'image/jpeg',
                       'X-DA2-Frame': str(frame.index),
                       'X-DA2-Age': format(age, '.9f')})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)
