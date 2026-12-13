import math
import json
import io
from pathlib import Path
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import struct
import threading
import tempfile
import time
import unittest
from urllib.request import urlopen
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import cv2
import numpy as np

from driver_monitor.camera_bridge import FrameStore, make_server
from driver_monitor.network_capture import decode_frame, HTTPFrameReader, NetworkCapture
from driver_monitor.capture import Capture, Frame


IMAGE = np.full((48, 64, 3), 100, np.uint8)
JPEG = cv2.imencode('.jpg', IMAGE)[1].tobytes()
SESSION = '1234567890abcdef'


def headers(index=1, age='0.01', session=SESSION, **extra):
    return {'Content-Type': 'image/jpeg', 'Content-Length': str(len(JPEG)),
            'X-DA2-Frame': str(index), 'X-DA2-Age': age,
            'X-DA2-Session': session, **extra}


class BridgeProtocolTests(unittest.TestCase):
    def test_publisher_keeps_latest_frame_only(self):
        store = FrameStore()
        store.publish(JPEG, 10.)
        store.publish(JPEG, 11.)
        frame = store.wait_after(-1, timeout=0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.index, 1)
        self.assertEqual(frame.captured_at, 11.)
        self.assertEqual(frame.jpeg, JPEG)
        self.assertIsNone(store.wait_after(1, timeout=0))

    def test_publisher_close_wakes_waiter_without_replaying_frame(self):
        store = FrameStore()
        store.close()
        self.assertIsNone(store.wait_after(-1, timeout=0))
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            store.publish(JPEG, 10.)

    def test_decoded_frame_includes_transport_age(self):
        result = decode_frame(JPEG, headers(), 100., clock=lambda: 100.1)
        self.assertIsNotNone(result)
        frame, session = result
        self.assertEqual(session, SESSION)
        self.assertEqual(frame.image.shape, (48, 64, 3))
        self.assertEqual(frame.timestamp, 100.1)
        self.assertAlmostEqual(frame.acquired_at, 99.99)
        self.assertAlmostEqual(frame.timestamp - frame.acquired_at, .11)

    def test_old_and_duplicate_frames_are_missing_observations(self):
        self.assertIsNone(decode_frame(JPEG, headers(age='0.2'), 100., clock=lambda: 100.1))
        self.assertIsNone(decode_frame(JPEG, headers(), 100., last_index=1, clock=lambda: 100.1))
        self.assertIsNone(decode_frame(JPEG, headers(index=0), 100., last_index=1, clock=lambda: 100.1))

    def test_frozen_sender_age_does_not_become_fresh_at_receiver(self):
        self.assertIsNone(decode_frame(JPEG, headers(age='3'), 100., clock=lambda: 100.01))

    def test_camera_restart_must_not_join_observation_sequences(self):
        with self.assertRaisesRegex(RuntimeError, 'restarted'):
            decode_frame(JPEG, headers(), 100., session='fedcba0987654321', clock=lambda: 100.1)

    def test_invalid_age_is_rejected(self):
        for age in ('nan', 'inf', '-1', 'no'):
            with self.subTest(age=age), self.assertRaises(ValueError):
                decode_frame(JPEG, headers(age=age), 100., clock=lambda: 100.1)

    def test_invalid_identity_type_and_length_are_rejected(self):
        for change in ({'X-DA2-Frame': '-1'}, {'X-DA2-Session': ''},
                       {'Content-Type': 'text/html'}, {'Content-Length': '5'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decode_frame(JPEG, {**headers(), **change}, 100., clock=lambda: 100.1)

    def test_large_jpeg_dimensions_rejected_before_decode(self):
        huge = b'\xff\xd8\xff\xc0' + struct.pack('>HBHH', 8, 8, 5000, 5000) + b'\x00'
        h = {**headers(), 'Content-Length': str(len(huge))}
        with patch('driver_monitor.network_capture.cv2.imdecode') as decoder:
            with self.assertRaises(ValueError):
                decode_frame(huge, h, 100., clock=lambda: 100.1)
            decoder.assert_not_called()


class HTTPBridgeTests(unittest.TestCase):
    @contextmanager
    def serving(self, store, redirect=False):
        server = make_server(store, port=0)
        self.assertIsNotNone(server)
        if redirect:
            parent = server.RequestHandlerClass
            class Redirect(parent):
                def do_GET(self):
                    self.reply(302, **{'Location': '/health'})
            server.RequestHandlerClass = Redirect
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        thread.start()
        try:
            self.assertEqual(server.server_address[0], '127.0.0.1')
            yield 'http://127.0.0.1:' + str(server.server_address[1])
        finally:
            store.close()
            server.shutdown()
            server.server_close()
            thread.join(1)

    def test_snapshot_endpoint_exposes_sequence_age_and_jpeg(self):
        store = FrameStore()
        store.publish(JPEG, time.monotonic())
        with self.serving(store) as url, urlopen(url + '/frame?after=-1', timeout=1) as response:
            self.assertEqual(response.headers['X-DA2-Frame'], '0')
            self.assertLess(float(response.headers['X-DA2-Age']), .25)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            self.assertEqual(response.read(), JPEG)

    def test_frozen_snapshot_returns_503_instead_of_image(self):
        store = FrameStore()
        store.publish(JPEG, time.monotonic() - 1)
        with self.serving(store) as url:
            with self.assertRaises(HTTPError) as exc:
                urlopen(url + '/frame', timeout=1)
            self.assertEqual(exc.exception.code, 503)

    def test_reader_fetches_once_and_waits_for_new_capture(self):
        store = FrameStore()
        store.publish(JPEG)
        with self.serving(store) as url:
            reader = HTTPFrameReader('camera+' + url)
            frame = reader.fetch()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.index, 0)
            self.assertLess(time.monotonic() - frame.acquired_at, .25)
            self.assertIsNone(reader.fetch())
            store.publish(JPEG)
            self.assertEqual(reader.fetch().index, 1)

    def test_transient_http_response_is_closed(self):
        reader = HTTPFrameReader('camera+http://127.0.0.1:8766')
        body = io.BytesIO(b'')
        response = MagicMock(status=503, headers={'X-DA2-Session': SESSION})
        response.close.side_effect = body.close
        with patch('driver_monitor.network_capture.HTTPConnection') as connection:
            connection.return_value.getresponse.return_value = response
            self.assertIsNone(reader.fetch())
        self.assertTrue(body.closed)

    def test_partial_network_body_does_not_terminate_the_camera_session(self):
        reader = HTTPFrameReader('camera+http://127.0.0.1:8766')
        response = MagicMock(status=200, headers=headers())
        response.read1.side_effect = [JPEG[:20], b'']
        with patch('driver_monitor.network_capture.HTTPConnection') as connection:
            connection.return_value.getresponse.return_value = response
            try:
                result = reader.fetch()
            except ValueError:
                self.fail('Partial network body must be a missing frame, not a fatal protocol error')
        self.assertIsNone(result)
        self.assertEqual(reader.last_index, -1)

    def test_restart_detected_even_when_old_index_exceeds_reset_counter(self):
        store = FrameStore()
        store.publish(JPEG)
        with self.serving(store) as url:
            reader = HTTPFrameReader('camera+' + url)
            reader.session = 'fedcba0987654321'
            reader.last_index = 1000
            with self.assertRaisesRegex(RuntimeError, 'restarted'):
                reader.fetch()

    def test_redirect_is_refused(self):
        with self.serving(FrameStore(), redirect=True) as url:
            with self.assertRaisesRegex(RuntimeError, '302'):
                HTTPFrameReader('camera+' + url).fetch()


class NetworkCaptureTests(unittest.TestCase):
    def test_source_restricts_transport_to_loopback_without_credentials(self):
        for source in ('camera+http://example.com:8766', 'camera+http://user:pw@127.0.0.1:8766',
                       'camera+http://127.0.0.1:8766/other', 'camera+http://127.0.0.1:8766?secret=x'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                HTTPFrameReader(source)

    def test_capture_dispatches_to_network_source_as_live(self):
        with patch('driver_monitor.capture.cv2.VideoCapture') as local, \
             patch('driver_monitor.network_capture.NetworkCapture') as remote:
            local.return_value.isOpened.return_value = True
            local.return_value.get.return_value = 30.
            remote.return_value.error = None
            capture = Capture('camera+http://127.0.0.1:8766')
            try:
                self.assertTrue(capture.live)
                local.assert_not_called()
                capture.read()
                remote.return_value.read.assert_called_once()
            finally:
                capture.close()
            remote.return_value.close.assert_called_once()

    def test_capture_recognizes_uppercase_and_leading_space_scheme(self):
        for source in ('CAMERA+HTTP://127.0.0.1:8766', '  camera+http://127.0.0.1:8766'):
            with self.subTest(source=source), patch('driver_monitor.capture.cv2.VideoCapture') as local, \
                 patch('driver_monitor.network_capture.NetworkCapture') as remote:
                local.return_value.isOpened.return_value = True
                local.return_value.get.return_value = 30.
                remote.return_value.error = None
                capture = Capture(source)
                try:
                    self.assertTrue(capture.live)
                    local.assert_not_called()
                finally:
                    capture.close()


class TransportDeadlineTests(unittest.TestCase):
    @contextmanager
    def slow_server(self, duration=1.2):
        stop, entered = threading.Event(), threading.Event()
        connections = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_GET(self):
                connections.append(self.connection)
                entered.set()
                began = time.monotonic()
                try:
                    self.wfile.write(b'HTTP/1.1 200 OK\r\nX-Slow: ')
                    self.wfile.flush()
                    while time.monotonic() - began < duration and not stop.wait(.03):
                        self.wfile.write(b'x')
                        self.wfile.flush()
                except OSError:
                    pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        thread.start()
        try:
            yield 'camera+http://127.0.0.1:' + str(server.server_address[1]), entered
        finally:
            stop.set()
            for connection in connections:
                try: connection.shutdown(socket.SHUT_RDWR)
                except OSError: pass
            server.shutdown()
            server.server_close()
            thread.join(1)

    def test_total_deadline_covers_trickled_headers(self):
        with self.slow_server() as (source, _):
            reader = HTTPFrameReader(source, timeout=.12)
            began = time.monotonic()
            try:
                reader.fetch()
            except (ValueError, RuntimeError):
                pass
            self.assertLess(time.monotonic() - began, .6)

    def test_close_interrupts_a_request_inside_header_parsing(self):
        with self.slow_server(duration=2) as (source, entered):
            capture = NetworkCapture(source, reader=HTTPFrameReader(source, timeout=1.))
            try:
                self.assertTrue(entered.wait(1))
                began = time.monotonic()
                capture.close()
                self.assertLess(time.monotonic() - began, .6)
                self.assertFalse(capture._thread.is_alive())
            finally:
                capture.close()

    def test_capture_queue_keeps_newest_network_frame(self):
        done = threading.Event()
        class Reader:
            index = -1
            def fetch(self):
                self.index += 1
                if self.index >= 8:
                    done.set()
                    return None
                now = time.monotonic()
                return Frame(now, IMAGE, now, self.index)
        capture = NetworkCapture('camera+http://127.0.0.1:8766', reader=Reader())
        try:
            self.assertTrue(done.wait(1))
            frame = capture.read()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.index, 7)
        finally:
            capture.close()


class NetworkRuntimeTests(unittest.TestCase):
    def test_stream_stall_resets_real_monitor_and_turns_alert_off(self):
        from driver_monitor.config import Config
        from driver_monitor.runtime import run
        states, alerts = [], []
        store, stop = FrameStore(), threading.Event()
        class Classifier:
            def __init__(self, _, name, *args): self.name = name
            def predict(self, _):
                return {'Closed': .99, 'Open': .01} if self.name == 'eye' else {'yawn': 0., 'no_yawn': 1.}
            def close(self): pass
        def publish():
            began = time.monotonic()
            while time.monotonic() - began < 1.9 and not stop.is_set():
                store.publish(JPEG)
                stop.wait(.04)
        sink = SimpleNamespace(last_error=None, set_alert=lambda active, *args: alerts.append(active), close=lambda: None)
        vision = SimpleNamespace(observe=lambda *args, **kwargs: SimpleNamespace(
            quality='usable', eye_quality='usable', crops=(IMAGE, IMAGE, IMAGE), boxes=(), metrics={}, track_changed=False))
        observer = SimpleNamespace(start=lambda *_: None, wants_preview=lambda: False,
            record=lambda record, *_: states.append(record['state']), fault=lambda *_: None, end=lambda *_: None)
        with HTTPBridgeTests.serving(self, store) as url, tempfile.TemporaryDirectory() as directory:
            thread = threading.Thread(target=publish, daemon=True)
            thread.start()
            try:
                with patch('driver_monitor.runtime.Classifier', Classifier), \
                     patch('driver_monitor.runtime.Vision', return_value=vision), \
                     patch('driver_monitor.runtime.NullAlertSink', return_value=sink):
                    run(Config(log_dir=Path(directory) / 'logs'), 'camera+' + url, duration=2.8, observer=observer)
            finally:
                stop.set()
                thread.join(1)
        self.assertIn('ALERT', states)
        self.assertIn('UNKNOWN', states[states.index('ALERT') + 1:])
        self.assertIn(True, alerts)
        self.assertFalse(alerts[-1])

    def test_restart_fault_clears_previous_frames(self):
        class Reader:
            def fetch(self):
                raise RuntimeError('network camera restarted')
        capture = NetworkCapture('camera+http://127.0.0.1:8766', reader=Reader())
        try:
            self.assertIsNone(capture.read(.2))
            self.assertIsNotNone(capture.error)
            self.assertIn('restarted', capture.error)
        finally:
            capture.close()


if __name__ == '__main__':
    unittest.main()
