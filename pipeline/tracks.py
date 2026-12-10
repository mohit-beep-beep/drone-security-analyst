"""TrackManager: lifecycle, dwell, stationary, speed, lost/returned."""
import math
from collections import Counter, deque

from pipeline.stitching import link_cost


class Track:
    def __init__(self, tid, cls, ts, frame_idx, frame_id, det):
        self.id, self.cls = tid, cls
        self.first_ts = self.last_ts = ts
        self.first_frame = self.last_frame = frame_idx
        self.first_frame_id = frame_id
        self.hist = deque()                 # (ts, cx, cy, h)
        self.frames = []                    # (ts, frame_id) evidence candidates
        self.colors = Counter()
        self.region = det.region
        self.bbox = det.bbox
        self.is_stationary = False
        self.stationary_since = None
        self.max_stationary_s = 0.0
        self.returning_of = None            # id of a similar track that exited recently (candidate only)
        self.status = "active"
        # online identity: a track confirmed right after a similar track was lost continues that identity
        self.identity, self.predecessor, self.successor = tid, None, None
        self.carry_stationary_since = None  # inherited stationary start, used if this track is stationary too

    @property
    def color(self):
        return self.colors.most_common(1)[0][0] if self.colors else None

    @property
    def is_person(self): return self.cls == "person"

    def label(self):
        n = f"{self.cls.capitalize()} #{self.id}"
        return f"{n} ({self.color})" if self.color and not self.is_person else n

    def add(self, ts, frame_idx, frame_id, det, keep_s):
        self.last_ts, self.last_frame, self.region = ts, frame_idx, det.region
        self.bbox = det.bbox
        if det.color: self.colors[det.color] += 1
        self.hist.append((ts, det.cx, det.cy, det.h))
        while self.hist and self.hist[0][0] < ts - keep_s:
            self.hist.popleft()
        if frame_id is not None and len(self.frames) < 5000:  # only indexed frames can be evidence
            self.frames.append((ts, frame_id))

    def _window(self, now, win):
        return [p for p in self.hist if p[0] >= now - win]

    def displacement(self, now, win, min_span):
        pts = self._window(now, win)
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < win * min_span:
            return None
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys)), sum(p[3] for p in pts) / len(pts), pts[0][0]

    def speed(self, now, win):
        """Net centroid speed in bbox-heights per second over the last `win` s (None if not enough history)."""
        pts = self._window(now, win)
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < win * 0.8:
            return None
        (t0, x0, y0, _), (t1, x1, y1, _) = pts[0], pts[-1]
        h = sum(p[3] for p in pts) / len(pts)
        return math.hypot(x1 - x0, y1 - y0) / h / (t1 - t0)

    def stationary_for(self, now):
        return now - self.stationary_since if self.is_stationary and self.stationary_since is not None else 0.0

    def evidence(self, since_ts, n=3):
        fr = [f for t, f in self.frames if t >= since_ts]
        return pick(fr, n)

    def row(self, now_time_fn):
        return dict(track_id=self.id, class_name=self.cls, first_frame=self.first_frame, last_frame=self.last_frame,
                    first_time=now_time_fn(self.first_ts), last_time=now_time_fn(self.last_ts),
                    duration_s=round(self.last_ts - self.first_ts, 2), max_stationary_s=round(self.max_stationary_s, 2),
                    color=self.color, status=self.status, online_identity=self.identity)

    def as_tracklet(self, edge=3):
        """Shape expected by stitching.link_cost (positions/size = medians of the first/last `edge` samples)."""
        pts = list(self.hist)
        med = lambda xs: sorted(xs)[len(xs) // 2]
        agg = lambda part: tuple(med([p[i] for p in part]) for i in (1, 2, 3))
        return dict(id=self.id, cls=self.cls, start=self.first_ts, end=self.last_ts, first=agg(pts[:edge]),
                    last=agg(pts[-edge:]), colors=self.colors)


def pick(seq, n=3):
    if len(seq) <= n:
        return list(dict.fromkeys(seq))
    return list(dict.fromkeys([seq[0], seq[len(seq) // 2], seq[-1]]))


class TrackManager:
    def __init__(self, cfg, return_window_s=300):
        self.cfg, self.return_window_s = cfg, return_window_s
        self.active, self.exited = {}, []   # exited: finished Track objects
        self.pending = {}                   # id -> [(ts, frame_idx, frame_id, det)] until confirmed
        self.keep_s = max(cfg["window_s"], 2.0) + 1.0

    def update(self, ts, frame_idx, frame_id, dets):
        """Returns state-change events: list of (type, track, extra_dict)."""
        c, out = self.cfg, []
        for d in dets:
            t = self.active.get(d.track_id)
            if t is None:
                seen = self.pending.setdefault(d.track_id, [])
                seen.append((ts, frame_idx, frame_id, d))
                if len(seen) < c.get("confirm_hits", 1) or ts - seen[0][0] < c.get("min_track_age_s", 0):
                    continue
                del self.pending[d.track_id]
                t0, fi0, fid0, d0 = seen[0]
                t = Track(d.track_id, d.class_name, t0, fi0, fid0, d0)
                self.active[t.id] = t
                for s_ts, s_fi, s_fid, s_d in seen:  # replay, so first_ts is the true first sighting
                    t.add(s_ts, s_fi, s_fid, s_d, self.keep_s)
                prev = self._link(t) if t.cls in (c.get("online_link") or []) else None
                if prev is not None:
                    out.append(("relinked", t, {"prev": prev, "gap_s": t.first_ts - prev.last_ts}))
                else:
                    out.append(("enter", t, {}))
                if not t.is_person and prev is None:
                    prev = self._similar_recent(t, ts)
                    if prev:
                        t.returning_of = prev.id
                        out.append(("returned", t, {"prev": prev, "gap_s": ts - prev.last_ts}))
            else:
                t.add(ts, frame_idx, frame_id, d, self.keep_s)
            self._stationary(t, ts, out)
        for tid in [k for k, v in self.pending.items() if ts - v[-1][0] > c["lost_after_s"]]:
            del self.pending[tid]  # never confirmed: dropped silently
        for t in list(self.active.values()):
            if ts - t.last_ts > c["lost_after_s"]:
                t.status = "exited" if t.successor is None else "relinked"
                del self.active[t.id]
                self.exited.append(t)
                out.append(("exit", t, {"successor": t.successor}))
        return out

    def _link(self, t):
        """Online version of post-hoc stitching, run once when t is confirmed: pick the cheapest track that was
        lost just before t appeared and passes the same gates (class, gap, jump/height, size, colour).
        NOTE: t is confirmed min_track_age_s after its first sighting, so 'the old track was not seen while t
        existed' is checked over that whole period."""
        sc = self.cfg["stitching"]
        new, best = t.as_tracklet(sc["edge_frames"]), None
        cands = list(self.active.values()) + [p for p in self.exited if t.first_ts - p.last_ts <= sc["max_gap_s"]]
        for p in cands:
            if p is t or p.successor is not None or p.cls != t.cls or not p.hist:
                continue
            if p.last_ts > t.first_ts + sc["max_overlap_s"]:
                continue  # seen while t existed: a different object
            r = link_cost(p.as_tracklet(sc["edge_frames"]), new, sc)
            if r and (best is None or r[0] < best[0]):
                best = (r[0], p, r[1]["dist_norm"])
        if best is None:
            return None
        _, p, jump = best
        p.successor, t.predecessor, t.identity = t.id, p.id, p.identity
        # The identity gate allows walking during the gap; a *standing* clock only carries over if the new track
        # starts where the old one stood. NOTE: without this a wrong link moved a 60 s clock across the scene.
        # (missing key = configs from before this gate existed: unlimited, which reproduces those runs exactly)
        if p.is_stationary and jump <= self.cfg.get("stationary_carry_max_jump", float("inf")):
            t.carry_stationary_since = p.stationary_since
        return p

    def _similar_recent(self, t, ts):
        for p in reversed(self.exited):
            if p.cls == t.cls and p.color and p.color == t.color and 0 <= ts - p.last_ts < self.return_window_s:
                return p
        return None

    def _stationary(self, t, ts, out):
        c = self.cfg
        d = t.displacement(ts, c["window_s"], c["min_stationary_span"])
        if d is None:
            return
        disp, h, wstart = d
        if not t.is_stationary and disp < c["stationary_frac"] * h:
            since = wstart
            if t.carry_stationary_since is not None:  # same identity was already standing here: keep its clock
                since = min(since, t.carry_stationary_since)
            t.is_stationary, t.stationary_since, t.carry_stationary_since = True, since, None
            out.append(("became_stationary", t, {}))
        elif not t.is_stationary and t.carry_stationary_since is not None:
            t.carry_stationary_since = None  # the continued identity moved: its old clock no longer applies
        elif t.is_stationary and disp > c["stationary_frac"] * c["move_hysteresis"] * h:
            t.max_stationary_s = max(t.max_stationary_s, ts - t.stationary_since)
            t.is_stationary, t.stationary_since = False, None
            out.append(("started_moving", t, {}))
        if t.is_stationary:
            t.max_stationary_s = max(t.max_stationary_s, ts - t.stationary_since)
