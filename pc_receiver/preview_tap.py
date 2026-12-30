"""Small JPEGs of the newest camera frames, for the hand booth's page (booth_page.py). Runs in the PySpin environment.

Two programs hand it frames they already have as BGR arrays:

    camera_preview.py       the live view while nothing records
    multicamera_worker.py   the view while recording, and only when the worker's config has `livePreview`. Only
                            the Kinesphere link sets that key; an iPhone capture never loads this module

`offer` is called from a camera's capture thread. There it only looks at a clock and, a few times a second, makes a
small nearest-neighbour copy of the frame (under 0.1 ms for a 1440x1080 frame). The JPEG encoding and the file
writes happen in this module's own thread. Nothing here raises into the caller, and nothing waits: if the thread
is behind, the older small frame is dropped, never a camera frame.

Files, in the folder it is given (the link reads them by modification time):

    <camera>.jpg    the newest small frame of that camera; replaced atomically
    state.json      {at, cameras: {<camera>: {...}}}: what the caller's `state` returns, about once a second
"""
import json
import os
import threading
import time

import cv2


class FrameTap:
    def __init__(self, directory, every_ms=500, width=480, quality=70, state=None, smooth=False):
        self.directory = str(directory)
        os.makedirs(self.directory, exist_ok=True)
        self.every_ns = int(max(0.0, float(every_ms)) * 1e6)
        self.width = max(16, int(width))
        self.quality = min(95, max(10, int(quality)))
        self.state = state  # () -> {camera: {...}}, JSON
        self.interpolation = cv2.INTER_AREA if smooth else cv2.INTER_NEAREST
        self.failed = None  # the last thing that went wrong here; the pictures are a convenience, nothing depends on them
        self._last = {}
        self._slots = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._state_due = 0.0
        self._thread = threading.Thread(target=self._run, name='frame-tap', daemon=True)
        self._thread.start()

    @classmethod
    def from_config(cls, config, state=None):
        """From the worker's `livePreview`: {dir, everyMs, width, quality}."""
        return cls(config['dir'], config.get('everyMs', 500), config.get('width', 480), config.get('quality', 70), state)

    def offer(self, name, frame):
        """A frame the caller has anyway (BGR, height x width x 3). Taken only when one is due for this camera."""
        try:
            now = time.monotonic_ns()
            last = self._last.get(name)
            if self._closed or (last is not None and now - last < self.every_ns):
                return
            self._last[name] = now
            height, width = frame.shape[:2]
            if width > self.width:
                size = (self.width, max(1, round(height * self.width / width)))
                small = cv2.resize(frame, size, interpolation=self.interpolation)
            else:
                small = frame.copy()
            with self._lock:
                self._slots[name] = small
            self._wake.set()
        except Exception as exc:  # never the caller's problem
            self.failed = f'{type(exc).__name__}: {exc}'

    def poke(self):
        """Write the state soon (something in it changed)."""
        self._state_due = 0.0
        self._wake.set()

    def close(self):
        self._closed = True
        self._wake.set()
        self._thread.join(2.0)

    def _write(self, name, data):
        temp = os.path.join(self.directory, f'.{name}.tmp')
        with open(temp, 'wb') as handle:
            handle.write(data)
        os.replace(temp, os.path.join(self.directory, name))

    def _write_state(self):
        if self.state is None:
            return
        try:
            cameras = json.loads(json.dumps(self.state(), default=str))
        except (RuntimeError, TypeError, ValueError):  # a capture thread was changing it: next time
            return
        self._write('state.json', json.dumps(dict(at=time.time(), tapError=self.failed, cameras=cameras)).encode())

    def _run(self):
        while True:
            self._wake.wait(0.25)
            self._wake.clear()
            closing = self._closed
            with self._lock:
                slots, self._slots = self._slots, {}
            try:
                for name, small in slots.items():
                    done, data = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if done:
                        self._write(f'{name}.jpg', data.tobytes())
                if closing or time.monotonic() >= self._state_due:
                    self._state_due = time.monotonic() + 1.0
                    self._write_state()
            except Exception as exc:  # a full or vanished folder: the pictures stop, the cameras do not
                self.failed = f'{type(exc).__name__}: {exc}'
            if closing:
                return
