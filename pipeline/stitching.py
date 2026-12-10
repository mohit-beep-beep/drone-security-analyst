"""Post-hoc tracklet stitching: link track B to an earlier track A when B looks like A continuing after a
tracker id switch / dropout. Runs after the pipeline, over the stored tracks + detections.

Gates (all must pass), params from settings.yaml `stitching:`
  same class; -max_overlap_s <= gap <= max_gap_s;
  centroid jump / bbox height <= base_dist_frac + speed_frac * gap   (a person can move ~speed_frac heights/s);
  bbox height ratio <= max_size_ratio;  colour histogram similarity >= min_color_sim (if both have colours).
Cost = dist/allowed + w_size*|ln ratio|/ln(max_ratio) + w_color*(1-sim) + w_time*gap/max_gap_s, accept <= max_cost.
Links are taken greedily by cost, one successor and one predecessor per tracklet. Chains share an identity
(= first track id of the chain). Writes tracks.stitched_id and the track_links table.

    python -m pipeline.stitching --run <run_id>      (re-stitches that run's db and rewrites its tracks_stitched.csv)
"""
import argparse
import math
from collections import Counter

import yaml


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def color_similarity(a, b):
    """Histogram intersection of two named-colour Counters, in [0, 1]. None if either is empty."""
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb:
        return None
    return sum(min(a[k] / na, b[k] / nb) for k in set(a) | set(b))


def make_tracklet(tid, cls, dets, edge_frames=3):
    """dets: list of (ts, cx, cy, h, color) sorted by ts."""
    head, tail = dets[:edge_frames], dets[-edge_frames:]
    agg = lambda part: tuple(_median([d[i] for d in part]) for i in (1, 2, 3))
    return dict(id=tid, cls=cls, start=dets[0][0], end=dets[-1][0], first=agg(head), last=agg(tail),
                colors=Counter(d[4] for d in dets if d[4]))


def link_cost(a, b, c):
    """Cost of 'b continues a', or None if any gate fails. Returns (cost, details)."""
    if a["cls"] != b["cls"]:
        return None
    gap = b["start"] - a["end"]
    if gap < -c["max_overlap_s"] or gap > c["max_gap_s"]:
        return None
    (ax, ay, ah), (bx, by, bh) = a["last"], b["first"]
    h = (ah + bh) / 2
    dist = math.hypot(bx - ax, by - ay) / h
    allowed = c["base_dist_frac"] + c["speed_frac"] * max(gap, 0.0)
    ratio = max(ah, bh) / max(1e-6, min(ah, bh))
    sim = color_similarity(a["colors"], b["colors"])
    if dist > allowed or ratio > c["max_size_ratio"] or (sim is not None and sim < c["min_color_sim"]):
        return None
    cost = (dist / allowed + c["w_size"] * math.log(ratio) / math.log(c["max_size_ratio"])
            + c["w_color"] * (1 - (sim if sim is not None else 0.5)) + c["w_time"] * max(gap, 0.0) / c["max_gap_s"])
    if cost > c["max_cost"]:
        return None
    return cost, dict(gap_s=gap, dist_norm=dist, size_ratio=ratio, color_sim=sim)


def stitch(tracklets, c):
    """Returns ({track_id: identity_id}, [link dicts])."""
    cands = []
    for a in tracklets:
        for b in tracklets:
            if a["id"] != b["id"] and b["start"] > a["start"]:
                r = link_cost(a, b, c)
                if r:
                    cands.append((r[0], a["id"], b["id"], r[1]))
    succ, pred, links = {}, {}, []
    for cost, ai, bi, det in sorted(cands, key=lambda x: x[0]):
        if ai in succ or bi in pred:
            continue
        succ[ai], pred[bi] = bi, ai
        links.append(dict(from_track=ai, to_track=bi, cost=cost, **det))
    ident = {}
    for t in sorted(tracklets, key=lambda t: t["start"]):
        tid = t["id"]
        ident[tid] = ident[pred[tid]] if tid in pred else tid
    return ident, links


def load_tracklets(con, edge_frames):
    rows = con.execute(
        "SELECT d.track_id, t.class_name, f.video_ts, d.cx, d.cy, d.y2 - d.y1, d.color "
        "FROM detections d JOIN frames f USING(frame_id) JOIN tracks t ON t.track_id = d.track_id "
        "ORDER BY d.track_id, f.video_ts").fetchall()
    by = {}
    for tid, cls, ts, cx, cy, h, col in rows:
        by.setdefault((tid, cls), []).append((ts, cx, cy, h, col))
    return [make_tracklet(tid, cls, dets, edge_frames) for (tid, cls), dets in by.items()]


def stitch_db(con, c):
    ident, links = stitch(load_tracklets(con, c["edge_frames"]), c)
    con.execute("UPDATE tracks SET stitched_id = track_id")
    con.executemany("UPDATE tracks SET stitched_id=? WHERE track_id=?", [(v, k) for k, v in ident.items()])
    con.execute("DELETE FROM track_links")
    con.executemany("INSERT INTO track_links VALUES(?,?,?,?,?,?,?)",
                    [(l["from_track"], l["to_track"], l["gap_s"], l["dist_norm"], l["size_ratio"], l["color_sim"],
                      l["cost"]) for l in links])
    con.commit()
    return ident, links


def stitch_csv(csv_path, ident):
    """Adds stitched_id to the raw tracker CSV (blank for ids that never became confirmed tracks)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    df["stitched_id"] = df["track_id"].map(ident).astype("Int64")
    out = csv_path.replace(".csv", "_stitched.csv")
    df.to_csv(out, index=False)
    return out


def summary(con):
    q = lambda s: con.execute(s).fetchall()
    return {cls: (n, m) for cls, n, m in q("SELECT class_name, count(*), count(DISTINCT stitched_id) FROM tracks GROUP BY 1")}


def main(argv=None):
    from db import store
    ap = argparse.ArgumentParser()
    import os
    from pipeline.run_context import resolve_db
    ap.add_argument("--settings", default="config/settings.yaml")
    ap.add_argument("--run", help="run_id (default: latest completed run)")
    ap.add_argument("--runs-root")
    ap.add_argument("--db", help="explicit db file (it will be modified)")
    ap.add_argument("--csv", help="raw tracks CSV to annotate (default: the run's tracks.csv)")
    a = ap.parse_args(argv)
    s = yaml.safe_load(open(a.settings))
    path, rid = resolve_db(a.runs_root or s["runs_root"], a.run, a.db)
    print(f"# db: {path}" + (f"  (run {rid})" if rid else ""))
    if rid and not a.csv:
        a.csv = os.path.join(os.path.dirname(path), "tracks.csv")
    con = store.connect(path)
    ident, links = stitch_db(con, s["stitching"])
    for l in links:
        print(f"#{l['from_track']} -> #{l['to_track']}  gap {l['gap_s']:.1f}s  jump {l['dist_norm']:.2f}h  "
              f"size x{l['size_ratio']:.2f}  colour {l['color_sim'] if l['color_sim'] is None else round(l['color_sim'], 2)}  "
              f"cost {l['cost']:.2f}")
    for cls, (n, m) in summary(con).items():
        print(f"{cls}: {n} tracks -> {m} identities after stitching")
    if a.csv:
        print("stitched CSV:", stitch_csv(a.csv, ident))


if __name__ == "__main__":
    main()
