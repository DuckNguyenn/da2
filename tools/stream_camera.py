"""Publish a laptop webcam on loopback for the Radxa SSH camera bridge."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import math
import platform
import threading
import time
import cv2
from driver_monitor.camera_bridge import FrameStore, make_server


def run_camera(source=0, port=8766, width=640, height=480, fps=20., quality=85,
               preview=True, duration=0.):
    if (not math.isfinite(fps) or not 1 <= fps <= 60 or not 1 <= quality <= 95
            or not 16 <= width <= 1920 or not 16 <= height <= 1080
            or not math.isfinite(duration) or duration < 0):
        raise ValueError('Invalid FPS, JPEG quality, dimensions or duration')
    store = FrameStore()
    camera = cv2.VideoCapture(source, cv2.CAP_DSHOW if platform.system() == 'Windows' else cv2.CAP_ANY)
    server = thread = None
    window_open = False
    published = 0
    title = 'Laptop camera -> Radxa (Q / Esc to stop)'
    try:
        if not camera.isOpened():
            raise RuntimeError(f'Cannot open laptop camera {source}; try tools/probe_camera.py')
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        server = make_server(store, port)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        thread.start()
        print(f'Laptop camera {source}: http://127.0.0.1:{server.server_address[1]}/health', flush=True)
        print('Raw frames only. AI runs on Radxa. Q / Esc or Ctrl+C stops the publisher.', flush=True)
        began, last_published = time.monotonic(), float('-inf')
        while not duration or time.monotonic() - began < duration:
            ok, image = camera.read()
            captured_at = time.monotonic()
            if not ok:
                raise RuntimeError('Laptop camera_read_failed')
            h, w = image.shape[:2]
            scale = min(1., width / w, height / h)
            if scale < 1:
                image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
            if captured_at - last_published >= 1 / fps:
                ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise RuntimeError('JPEG encoding failed')
                store.publish(jpeg.tobytes(), captured_at)
                published += 1
                last_published = captured_at
            if preview:
                cv2.imshow(title, image)
                window_open = True
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        store.close()
        camera.release()
        if server is not None:
            if thread is not None and thread.is_alive():
                server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=1)
        if window_open:
            cv2.destroyWindow(title)
    print(f'Publisher stopped; frames published: {published}', flush=True)
    return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=int, default=0)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=float, default=20.)
    parser.add_argument('--quality', type=int, default=85)
    parser.add_argument('--no-preview', dest='preview', action='store_false')
    parser.add_argument('--duration', type=float, default=0.)
    args = parser.parse_args()
    try:
        run_camera(**vars(args))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
