"""Replay stored detections through the unchanged Pipeline (track manager, rules, episodes) into an in-memory db.

- YOLO replay: the run's raw tracks.csv. This lets rule thresholds be swept without re-running YOLO.
- Oracle replay: VIRAT ground-truth boxes as detections ("perfect perception"). The same rules on GT tracks
  are the reference for rules that have no human label (B02-B05).
Images aren't available in a replay: colour is None (only used for the B04 returning-vehicle candidate and the
stitching colour gate) and frame quality is None (B06 can't fire). Everything else is the live code path.
"""
import copy
import csv
import tempfile
from collections import defaultdict

from db import store
from pipeline.detector import Detection
from pipeline.run_pipeline import Pipeline


def frames_from_csv(tracks_csv, frame_list):
    """frame_list: [(frame_idx, video_ts)] of the run. Returns [(frame_idx, ts, [Detection])]."""
    by = defaultdict(list)
    with open(tracks_csv, newline="") as f:
        for r in csv.DictReader(f):
            by[int(r["frame_idx"])].append(Detection(int(r["track_id"]), r["class_name"], float(r["conf"]),
                                                     tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))))
    return [(fi, ts, by.get(fi, [])) for fi, ts in frame_list]


def frames_from_gt(gt, frame_list, cls_to_pred=None):
    """GT person/vehicle boxes as detections (vehicles as 'car'). Ignore-class boxes are left out."""
    cls_to_pred = cls_to_pred or {"person": "person", "vehicle": "car"}
    out = []
    for fi, ts in frame_list:
        gts, _ = gt.boxes(fi)
        out.append((fi, ts, [Detection(gid, cls_to_pred[c], 1.0, box) for gid, c, box in gts]))
    return out


def replay(det_frames, settings, rules, rule_overrides=None):
    """Returns the in-memory sqlite connection holding tracks/events/alerts of the replay."""
    rules = copy.deepcopy(rules)
    for rid, kv in (rule_overrides or {}).items():
        rules[rid].update(kv)
    tmp = tempfile.mkdtemp(prefix="replay_")
    s = dict(settings, frames_dir=tmp, run_dir=None)
    con = store.connect(":memory:")
    pipe = Pipeline(s, rules, con, zones=None, console=False)
    for fi, ts, dets in det_frames:
        pipe.step(fi, ts, [copy.copy(d) for d in dets], img=None, quality=None, index=True)
    pipe.finish()
    con.commit()
    return con
