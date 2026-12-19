"""
Asynchronous write-behind queue.

The original code did a blocking DB round-trip (plus an image write) on the video
thread for every event and every recognition. Here the video thread only enqueues
small jobs; a single background thread drains them in batches inside one
transaction and also does the JPEG encoding/writing of face crops.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Callable, Optional

import cv2

from .database import Database

log = logging.getLogger(__name__)

_STOP = object()


class AsyncWriter:
    def __init__(self, db: Database, max_batch: int = 200, maxsize: int = 10_000):
        self.db = db
        self.q: "queue.Queue" = queue.Queue(maxsize=maxsize)
        self.max_batch = max_batch
        self.errors = 0
        self._thread = threading.Thread(target=self._run, name="db-writer", daemon=True)
        self._thread.start()

    def submit(self, fn: Callable, *args, **kwargs) -> None:
        """Queue `fn(conn, *args, **kwargs)` to run inside a DB transaction."""
        self.q.put(("db", fn, args, kwargs))

    def save_image(self, path: str, image, quality: int = 90) -> None:
        self.q.put(("img", path, image, quality))

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is _STOP:
                return
            batch = [item]
            while len(batch) < self.max_batch:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is _STOP:
                    self._process(batch)
                    return
                batch.append(nxt)
            self._process(batch)

    def _process(self, batch) -> None:
        db_jobs = [b for b in batch if b[0] == "db"]
        for _, path, image, quality in (b for b in batch if b[0] == "img"):
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            except Exception as exc:  # noqa: BLE001 - never kill the writer thread
                self.errors += 1
                log.warning("image write failed %s: %s", path, exc)
        if not db_jobs:
            return
        try:
            with self.db.engine.begin() as conn:
                for _, fn, args, kwargs in db_jobs:
                    fn(conn, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            # Retry one by one so one bad row doesn't lose the whole batch.
            log.warning("batch write failed (%s); retrying individually", exc)
            for _, fn, args, kwargs in db_jobs:
                try:
                    with self.db.engine.begin() as conn:
                        fn(conn, *args, **kwargs)
                except Exception as exc2:  # noqa: BLE001
                    self.errors += 1
                    log.error("write dropped: %s", exc2)

    def flush(self, timeout: Optional[float] = 10.0) -> None:
        """Block until everything queued so far is written."""
        done = threading.Event()
        self.q.put(("db", lambda conn: done.set(), (), {}))
        done.wait(timeout)

    def close(self) -> None:
        self.flush()
        self.q.put(_STOP)
        self._thread.join(timeout=10)
