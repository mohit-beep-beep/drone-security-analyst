"""Progress file for background runs: a small JSON document rewritten atomically, read by the dashboard."""
import json, os, time

STAGES = ["uploaded", "validating", "queued", "processing", "indexing", "generating_summary", "completed", "failed"]


class Progress:
    def __init__(self, path, min_interval_s=0.5):
        self.path, self.min_interval = path, min_interval_s
        self.state, self._last = {}, 0.0
        if path and os.path.exists(path):
            try:
                self.state = json.load(open(path))
            except (OSError, ValueError):
                self.state = {}

    def update(self, force=False, **kw):
        self.state.update(kw, updated_at=time.time())
        if not self.path:
            return
        now = time.time()
        if not force and now - self._last < self.min_interval:
            return
        self._last = now
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, default=str)
        os.replace(tmp, self.path)


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
