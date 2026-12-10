"""Replay clock for the demo: maps wall-clock time to video time. Pure Python, so it is unit-tested.

The dashboard does NOT read the browser video player's playhead. The replay clock is the single source of
time: the frame shown, the activity feed and the alerts are all selected by video_ts <= clock.
"""
import bisect
import time


class ReplayClock:
    def __init__(self, duration, state=None):
        self.duration = float(duration)
        self.s = state if state is not None else {}
        self.s.setdefault("playing", False)
        self.s.setdefault("base_t", 0.0)
        self.s.setdefault("anchor", 0.0)
        self.s.setdefault("speed", 1.0)

    def now(self, wall=None):
        wall = time.time() if wall is None else wall
        t = self.s["base_t"] + ((wall - self.s["anchor"]) * self.s["speed"] if self.s["playing"] else 0.0)
        if t >= self.duration:
            t = self.duration
            if self.s["playing"]:  # reached the end: stop there
                self.s.update(playing=False, base_t=t)
        return max(0.0, t)

    def play(self, wall=None):
        wall = time.time() if wall is None else wall
        t = self.now(wall)
        if t >= self.duration:
            t = 0.0  # Start at the end restarts from the beginning
        self.s.update(playing=True, base_t=t, anchor=wall)

    def pause(self, wall=None):
        wall = time.time() if wall is None else wall
        self.s.update(base_t=self.now(wall), playing=False, anchor=wall)

    def seek(self, t, wall=None):
        wall = time.time() if wall is None else wall
        self.s.update(base_t=min(max(0.0, float(t)), self.duration), anchor=wall)

    def reset(self):
        self.s.update(playing=False, base_t=0.0, anchor=time.time())

    def set_speed(self, speed, wall=None):
        wall = time.time() if wall is None else wall
        self.s.update(base_t=self.now(wall), anchor=wall, speed=float(speed))

    @property
    def playing(self):
        return self.s["playing"]


def visible(items, t):
    """Items (sorted by video_ts) that have happened by video time t."""
    keys = [i["video_ts"] for i in items]
    return items[: bisect.bisect_right(keys, t)]
