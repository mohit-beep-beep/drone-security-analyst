"""VIRAT (DIVA yml) ground-truth loader: types.yml, geom.yml, activities.yml. Frame index ts0 == video frame index."""
import os
import re
from collections import defaultdict

_GEOM = re.compile(r"id1:\s*(\d+),\s*id0:\s*\d+,\s*ts0:\s*(\d+),.*?g0:\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
_TYPE = re.compile(r"id1:\s*(\d+)\s*,\s*cset3:\s*\{\s*(\w+)")
_ACT = re.compile(r"act2:\s*\{\s*(\w+).*?id2:\s*(\d+)")
_ACTOR = re.compile(r"id1:\s*(\d+)\s*,\s*timespan:\s*\[\{tsr0:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]")


def load_types(path):
    return {int(i): t for i, t in _TYPE.findall(open(path).read())}


def load_geom(path):
    """{frame_idx: [(gt_id, (x1, y1, x2, y2))]}"""
    by_frame = defaultdict(list)
    with open(path) as f:
        for line in f:
            m = _GEOM.search(line)
            if m:
                by_frame[int(m[2])].append((int(m[1]), tuple(float(m[k]) for k in (3, 4, 5, 6))))
    return dict(by_frame)


def load_activities(path):
    """[{name, id, actors: [(gt_id, start_frame, end_frame)]}]"""
    out = []
    for line in open(path):
        m = _ACT.search(line)
        if not m or "actors" not in line:
            continue
        actors_part = line[line.index("actors"):]
        out.append(dict(name=m[1], id=int(m[2]),
                        actors=[(int(a), int(s), int(e)) for a, s, e in _ACTOR.findall(actors_part)]))
    return out


class ViratGT:
    def __init__(self, ann_dir, stem, type_map):
        p = lambda kind: os.path.join(ann_dir, f"{stem}.{kind}.yml")
        self.types = load_types(p("types"))
        self.geom = load_geom(p("geom"))
        self.activities = load_activities(p("activities"))
        self.cls = {gid: type_map.get(t, "ignore") for gid, t in self.types.items()}

    def boxes(self, frame_idx):
        """(gt list [(gid, cls, box)], ignore boxes [box]) at a frame."""
        gts, ign = [], []
        for gid, box in self.geom.get(frame_idx, []):
            c = self.cls.get(gid, "ignore")
            (ign.append(box) if c == "ignore" else gts.append((gid, c, box)))
        return gts, ign

    def ids(self, cls):
        return sorted(g for g, c in self.cls.items() if c == cls)
