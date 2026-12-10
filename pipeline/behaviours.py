"""Scene-level behaviours built from tracks. GroupDetector: >= min_size persons close together."""
import math
from collections import Counter


class Group:
    def __init__(self, gid, ts):
        self.id, self.first_ts, self.last_ts = gid, ts, ts
        self.current, self.members = set(), set()
        self.center, self.h, self.region = (0.0, 0.0), 1.0, None
        self.max_size, self.announced = 0, False

    def label(self):
        return f"Group G{self.id}"


def _clusters(persons, dist_frac):
    """Single-link clusters: two persons are linked if centroid distance <= dist_frac * mean bbox height."""
    parent = list(range(len(persons)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pts = [p.hist[-1] for p in persons]  # (ts, cx, cy, h)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if math.hypot(pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]) <= dist_frac * (pts[i][3] + pts[j][3]) / 2:
                parent[root(i)] = root(j)
    out = {}
    for i, p in enumerate(persons):
        out.setdefault(root(i), []).append(p)
    return list(out.values())


class GroupDetector:
    """Groups survive tracker ID switches: a cluster is matched to an open group by shared track ids first,
    then by centre distance (match_frac * bbox height). Logged once when it has existed min_s, and when it disperses."""

    def __init__(self, cfg):
        self.c, self.groups, self.next_id = cfg, {}, 1

    def update(self, ts, tracks):
        c, out, used = self.c, [], set()
        persons = [t for t in tracks if t.is_person and t.hist and ts - t.last_ts <= c["fresh_s"]]
        for cl in _clusters(persons, c["dist_frac"]):
            if len(cl) < c["min_size"]:
                continue
            ids = {t.id for t in cl}
            cx = sum(t.hist[-1][1] for t in cl) / len(cl)
            cy = sum(t.hist[-1][2] for t in cl) / len(cl)
            h = sum(t.hist[-1][3] for t in cl) / len(cl)
            g = self._match(ids, cx, cy, h, used)
            if g is None:
                g = Group(self.next_id, ts)
                self.next_id += 1
                self.groups[g.id] = g
            used.add(g.id)
            g.current, g.last_ts, g.center, g.h = ids, ts, (cx, cy), h
            g.members |= ids
            g.max_size = max(g.max_size, len(ids))
            g.region = Counter(t.region for t in cl).most_common(1)[0][0]
            if not g.announced and ts - g.first_ts >= c["min_s"]:
                g.announced = True
                out.append(("group_formed", g))
        for gid, g in list(self.groups.items()):
            if ts - g.last_ts > c["gap_s"]:
                del self.groups[gid]
                if g.announced:
                    out.append(("group_dispersed", g))
        return out

    def _match(self, ids, cx, cy, h, used):
        free = [g for g in self.groups.values() if g.id not in used]
        best = max(free, key=lambda g: len(ids & g.members), default=None)
        if best is not None and ids & best.members:
            return best
        near = [(math.hypot(cx - g.center[0], cy - g.center[1]), g) for g in free]
        near = [(d, g) for d, g in near if d <= self.c["match_frac"] * h]
        return min(near, key=lambda x: x[0])[1] if near else None

    def finish(self):
        out = [("group_dispersed", g) for g in self.groups.values() if g.announced]
        self.groups = {}
        return out


def describe_group_event(etype, g, now):
    ids = ", ".join(f"#{i}" for i in sorted(g.current))
    if etype == "group_formed":
        return f"{g.label()}: {len(g.current)} persons together ({ids}), {g.region}."
    return (f"{g.label()} dispersed after {g.last_ts - g.first_ts:.0f}s "
            f"(max {g.max_size} persons, {len(g.members)} track ids), {g.region}.")
