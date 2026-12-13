import unittest
from unittest.mock import patch

import cv2
import numpy as np
from driver_monitor.camera_bridge import FrameStore
from tools.stream_camera import run_camera


class StreamToolTests(unittest.TestCase):
    def test_invalid_capture_settings_rejected_before_opening_camera(self):
        for values in ({'fps': 0}, {'fps': float('nan')}, {'quality': 101}, {'width': 4000}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                run_camera(**values)

    def test_raw_frames_resize_without_changing_aspect_and_release_camera(self):
        store = FrameStore()
        class Webcam:
            released = False
            count = 0
            def isOpened(self): return True
            def set(self, *_): return True
            def read(self):
                self.count += 1
                if self.count > 1:
                    raise KeyboardInterrupt
                return True, np.full((720, 1280, 3), 100, np.uint8)
            def release(self): self.released = True
        webcam = Webcam()
        with patch('tools.stream_camera.cv2.VideoCapture', return_value=webcam), \
             patch('tools.stream_camera.FrameStore', return_value=store):
            self.assertEqual(run_camera(port=0, preview=False), 1)
        self.assertTrue(webcam.released)
        latest = store.peek()
        self.assertIsNotNone(latest)
        image = cv2.imdecode(np.frombuffer(latest.jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (360, 640))


if __name__ == '__main__':
    unittest.main()
