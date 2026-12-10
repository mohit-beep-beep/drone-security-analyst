"""Ground-truth events and alert <-> event matching.

GT loitering (B01) comes from human activity labels (standing / talking / phone), independent of our stationary
heuristic. A person whose merged label spans last >= loiter_s is a GT loiterer from (span start + loiter_s) to span end.
Like the system's alerts, GT loiterers are grouped into episodes per (region, cooldown).
For rules with no human label (B02-B05), the reference episodes are the alerts the SAME rules raise on
GT tracks (oracle replay). Those numbers measure how much perception errors change the alerts.

Matching: an alert matches a GT episode of the same rule when their time intervals overlap (+- tol_s) AND (one of
the alert's tracks maps to an actor of the episode OR both are in the same region). One-to-one, greedy in time order;
extra alerts on an already-matched episode count as duplicates (false positives).
"""
import json

from pipeline.attributes import region_label


def merge_spans(spans, gap):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def actor_spans(activities, names, gt_ids, merge_gap_frames):
    """{gt_id: [(start_frame, end_frame)]} of the given activity names, merged per actor."""
    raw = {}
    for a in activities:
        if a["name"] in names:
            for gid, s, e in a["actors"]:
                if gid in gt_ids:
                    raw.setdefault(gid, []).append((s, e))
    return {g: merge_spans(v, merge_gap_frames) for g, v in raw.items()}


def _centre_region(gt, gid, frame, size):
    for g, box in gt.geom.get(frame, []):
        if g == gid:
            return region_label((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, *size)
    return None


def gt_loiter_events(gt, spans, loiter_s, fps, size=(1920, 1080)):
    ev = []
    for gid, ss in spans.items():
        for s, e in ss:
            if (e - s) / fps >= loiter_s:
                onset = s + int(round(loiter_s * fps))
                ev.append(dict(gid=gid, start_s=onset / fps, end_s=e / fps, region=_centre_region(gt, gid, onset, size)))
    return sorted(ev, key=lambda x: x["start_s"])


def group_episodes(events, cooldown_s, rule="B01"):
    """Same semantics as the live episodes: per region, a new event within cooldown of the episode's end joins it."""
    eps = []
    for e in events:
        ep = next((p for p in eps if p["region"] == e["region"] and e["start_s"] <= p["end_s"] + cooldown_s), None)
        if ep is None:
            eps.append(dict(rule=rule, region=e["region"], start_s=e["start_s"], end_s=e["end_s"], actors={e["gid"]}))
        else:
            ep["end_s"] = max(ep["end_s"], e["end_s"])
            ep["actors"].add(e["gid"])
    return eps


def alerts_from_db(con, rules=None):
    rows = con.execute("SELECT alert_id, rule_id, region, video_ts, last_video_ts, track_ids FROM alerts "
                       "ORDER BY video_ts").fetchall()
    out = []
    for aid, rid, region, t0, t1, tids in rows:
        if rules and rid not in rules:
            continue
        out.append(dict(alert_id=aid, rule=rid, region=region, start_s=t0, end_s=t1 if t1 is not None else t0,
                        tracks=set(json.loads(tids or "[]"))))
    return out


def oracle_episodes(oracle_alerts):
    """Oracle alerts' track ids ARE GT ids."""
    return [dict(rule=a["rule"], region=a["region"], start_s=a["start_s"], end_s=a["end_s"], actors=set(a["tracks"]))
            for a in oracle_alerts]


def match(alerts, episodes, tol_s, track_to_gt=None):
    """Returns dict of counts/metrics plus per-alert and per-episode outcomes."""
    track_to_gt = track_to_gt or {}
    taken, rows, ttd = {}, [], []
    for a in sorted(alerts, key=lambda x: x["start_s"]):
        actors = {track_to_gt.get(t, None) for t in a["tracks"]} - {None}
        cands = [i for i, ep in enumerate(episodes) if ep["rule"] == a["rule"]
                 and a["start_s"] <= ep["end_s"] + tol_s and a["end_s"] >= ep["start_s"] - tol_s
                 and (actors & ep["actors"] or a["region"] == ep["region"])]
        free = [i for i in cands if i not in taken]
        if free:
            i = min(free, key=lambda i: abs(episodes[i]["start_s"] - a["start_s"]))
            taken[i] = a
            ttd.append(a["start_s"] - episodes[i]["start_s"])
            rows.append(dict(alert_id=a.get("alert_id"), outcome="TP", episode=i))
        else:
            rows.append(dict(alert_id=a.get("alert_id"), outcome="FP_duplicate" if cands else "FP", episode=None))
    n_tp = len(taken)
    n_a, n_e = len(alerts), len(episodes)
    p = n_tp / n_a if n_a else None
    r = n_tp / n_e if n_e else None
    f1 = None if not (n_a or n_e) else (0.0 if n_tp == 0 else 2 * p * r / (p + r))
    return dict(alerts=n_a, gt_episodes=n_e, tp=n_tp, fp=n_a - n_tp, fn=n_e - n_tp,
                duplicates=sum(r_["outcome"] == "FP_duplicate" for r_ in rows),
                precision=p, recall=r, f1=f1,
                mean_ttd_s=sum(ttd) / len(ttd) if ttd else None,
                missed=[i for i in range(n_e) if i not in taken], alert_rows=rows)
