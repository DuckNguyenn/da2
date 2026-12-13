"""Freshness-checked camera transport through an SSH loopback tunnel."""
import math
import re
import queue
import socket
import struct
import threading
import time
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit
import cv2
import numpy as np
from .camera_bridge import MAX_FRAME_AGE, MAX_JPEG_BYTES
from .capture import Frame


def jpeg_dimensions(data):
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('network camera did not send JPEG')
    position = 2
    while position + 4 <= len(data):
        if data[position] != 255:
            break
        while position < len(data) and data[position] == 255:
            position += 1
        if position >= len(data):
            break
        marker = data[position]
        position += 1
        if marker in (0xDA, 0xD9):
            break
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if position + 2 > len(data):
            break
        length = int.from_bytes(data[position:position + 2], 'big')
        if length < 2 or position + length > len(data):
            break
        if marker in (0xC0, 0xC1, 0xC2):
            if length < 8:
                break
            height, width = struct.unpack_from('>HH', data, position + 3)
            if not 0 < width <= 1920 or not 0 < height <= 1080:
                raise ValueError('network JPEG dimensions exceed limit')
            return width, height
        position += length
    raise ValueError('invalid network JPEG header')


def decode_frame(data, headers, started, *, last_index=-1, session=None, clock=None):
    clock = time.monotonic if clock is None else clock
    try:
        index = int(headers['X-DA2-Frame'])
        age = float(headers['X-DA2-Age'])
        incoming_session = headers['X-DA2-Session']
        length = int(headers['Content-Length'])
        content_type = headers['Content-Type']
    except (KeyError, TypeError, ValueError):
        raise ValueError('invalid network camera metadata') from None
    if not 0 <= index < 2**63 or not re.fullmatch('[0-9a-f]{16}', incoming_session):
        raise ValueError('invalid network camera identity')
    if not math.isfinite(age) or age < 0 or content_type != 'image/jpeg':
        raise ValueError('invalid network camera age or content type')
    if not 0 < length <= MAX_JPEG_BYTES or length != len(data):
        raise ValueError('invalid network JPEG length')
    if session is not None and session != incoming_session:
        raise RuntimeError('network camera restarted; restart the monitoring session')
    if index <= last_index or age + clock() - started > MAX_FRAME_AGE:
        return None
    width, height = jpeg_dimensions(data)
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (height, width):
        raise ValueError('network JPEG decode failed')
    received = clock()
    if age + received - started > MAX_FRAME_AGE:
        return None
    # The full request RTT is a conservative upper bound for transit/queue age.
    return Frame(received, image, started - age, index), incoming_session


def camera_url(source):
    parsed = urlsplit(source)
    if (parsed.scheme != 'camera+http' or parsed.hostname not in ('127.0.0.1', 'localhost')
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment
            or parsed.port is None):
        raise ValueError('Use camera+http://127.0.0.1:PORT through the SSH tunnel')
    return f'http://127.0.0.1:{parsed.port}/frame'


class _PendingRequest:
    def __init__(self):
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.socket = None

    def attach(self, sock):
        with self.lock:
            self.socket = sock
        if self.cancelled.is_set():
            self.cancel()
            raise TimeoutError('camera request cancelled')

    def cancel(self):
        self.cancelled.set()
        with self.lock:
            sock = self.socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class HTTPFrameReader:
    def __init__(self, source, timeout=.5):
        self.url = camera_url(source)
        self.port = urlsplit(self.url).port
        if not 0 < timeout <= 1:
            raise ValueError('camera request timeout must be between zero and one second')
        self.timeout = timeout
        self.last_index = -1
        self.session = None
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._active = None

    def close(self):
        self._closed.set()
        with self._lock:
            active = self._active
        if active is not None:
            active.cancel()

    def fetch(self):
        pending = _PendingRequest()
        with self._lock:
            if self._closed.is_set():
                return None
            self._active = pending
        started = time.monotonic()
        deadline = threading.Timer(self.timeout, pending.cancel)
        deadline.daemon = True
        deadline.start()
        connection = HTTPConnection('127.0.0.1', self.port, timeout=self.timeout)
        response = None
        try:
            # Direct loopback HTTP never consults proxies or follows redirects.
            connection.connect()
            pending.attach(connection.sock)
            connection.request('GET', '/frame?after=' + str(self.last_index), headers={'Connection': 'close'})
            response = connection.getresponse()
            if pending.cancelled.is_set():
                return None
            if response.status not in (200, 503):
                raise RuntimeError(f'network camera HTTP {response.status}; redirects are disabled')
            incoming_session = response.headers.get('X-DA2-Session', '')
            if not re.fullmatch('[0-9a-f]{16}', incoming_session):
                raise ValueError('missing network camera session identity')
            if self.session is not None and self.session != incoming_session:
                raise RuntimeError('network camera restarted; restart the monitoring session')
            self.session = incoming_session
            if response.status == 503:
                return None
            try:
                length = int(response.headers['Content-Length'])
            except (KeyError, TypeError, ValueError):
                raise ValueError('network camera requires Content-Length') from None
            if not 0 < length <= MAX_JPEG_BYTES:
                raise ValueError('network JPEG exceeds size limit')
            chunks, remaining = [], length
            while remaining:
                if pending.cancelled.is_set():
                    return None
                chunk = response.read1(min(65536, remaining))
                if pending.cancelled.is_set():
                    return None
                if not chunk:
                    raise HTTPException('incomplete network JPEG')
                chunks.append(chunk)
                remaining -= len(chunk)
            result = decode_frame(b''.join(chunks), response.headers, started,
                                  last_index=self.last_index, session=self.session)
            if result is not None and not pending.cancelled.is_set():
                frame, self.session = result
                self.last_index = frame.index
                return frame
        except (OSError, HTTPException):
            pass  # No packet: the runtime emits UNKNOWN instead of replaying an image.
        finally:
            deadline.cancel()
            if response is not None:
                response.close()
            connection.close()
            with self._lock:
                if self._active is pending:
                    self._active = None
        return None


class NetworkCapture:
    live = True
    eof = False
    error = None

    def __init__(self, source, reader=None):
        self.reader = HTTPFrameReader(source) if reader is None else reader
        self.error = None
        self.fps = 0.
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._produce, name='network-camera-latest', daemon=True)
        self._thread.start()

    def _clear(self):
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass

    def _produce(self):
        try:
            while not self._stop.is_set():
                packet = self.reader.fetch()
                if self._stop.is_set():
                    break
                if packet is None:
                    self._stop.wait(.03)
                    continue
                self._clear()
                self._queue.put_nowait(packet)
        except Exception as exc:
            self._clear()
            self.error = f'network_camera_error: {exc}'

    def read(self, timeout=.15):
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        if hasattr(self.reader, 'close'):
            self.reader.close()
        self._thread.join(timeout=1.25)
        self._clear()
