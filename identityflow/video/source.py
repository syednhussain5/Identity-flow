"""
Threaded frame reader. Decoding (especially 4K H.264) is a big slice of the
per-frame budget, so it runs on its own thread and overlaps with inference.

* file mode     - every frame is delivered, in order (bounded queue = back-pressure)
* realtime mode - only the newest frame is kept, so latency never builds up on a
                  live RTSP / webcam stream when inference is slower than the camera
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


def is_stream(source: str) -> bool:
    return source.isdigit() or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))


class VideoSource:
    def __init__(self, source: str, realtime: Optional[bool] = None, queue_size: int = 8):
        self.source = source
        self.realtime = is_stream(source) if realtime is None else realtime
        self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")
        if self.realtime:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 240 else 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = n if n > 0 and not self.realtime else None
        self.q: "queue.Queue" = queue.Queue(maxsize=1 if self.realtime else queue_size)
        self._stop = threading.Event()
        self.dropped = 0
        self._thread = threading.Thread(target=self._reader, name="video-reader", daemon=True)
        self._thread.start()
        log.info("Opened %s | %dx%d @ %.1f fps | frames=%s | realtime=%s",
                 source, self.width, self.height, self.fps, self.frame_count, self.realtime)

    def _reader(self) -> None:
        idx = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if self.realtime:  # transient stream hiccup: reconnect
                    log.warning("stream read failed, reconnecting in 1s")
                    time.sleep(1.0)
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.source)
                    continue
                break
            idx += 1
            item = (idx, frame)
            if self.realtime:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put(item)
            else:
                while not self._stop.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        self.q.put(None)

    def read(self, timeout: float = 5.0) -> Optional[Tuple[int, np.ndarray]]:
        """Next (frame_index, frame) or None at end of stream."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2)
        self.cap.release()
