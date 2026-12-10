"""Builds log/alert messages, prints a live chat-style feed, writes to DB, saves evidence thumbnails."""
import os
from collections import OrderedDict

import cv2

from db import store
from pipeline.video_source import fmt_clock

RED, YEL, DIM, RST = "\033[1;31m", "\033[1;33m", "\033[2m", "\033[0m"


def t0(a):
    return fmt_clock(a["sim_sec"])


def on_event_flagged(event):
    """Phase 4 hook (VLM/Gemini describes flagged events). Intentionally a no-op in Phase 1."""
    return None


class ThumbStore:
    """Keeps recent frames as small JPEGs in memory; writes to disk only when referenced or every N frames."""

    def __init__(self, con, frames_dir, width=480, cache=1500, every_n=25, rel_to=None):
        self.con, self.dir, self.width, self.cache, self.every_n = con, frames_dir, width, cache, every_n
        self.rel_to = rel_to  # run folder: thumb paths in the db are stored relative to it (folder is relocatable)
        self.mem, self.saved = OrderedDict(), {}
        os.makedirs(frames_dir, exist_ok=True)

    def add(self, frame_id, img, n):
        if img is None:
            return
        h, w = img.shape[:2]
        small = cv2.resize(img, (self.width, int(h * self.width / w))) if w > self.width else img
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        self.mem[frame_id] = buf.tobytes()
        while len(self.mem) > self.cache:
            self.mem.popitem(last=False)
        if n % self.every_n == 0:
            self.save(frame_id)

    def save(self, frame_id):
        if frame_id in self.saved:
            return self.saved[frame_id]
        data = self.mem.get(frame_id)
        if data is None:
            return None
        path = os.path.join(self.dir, f"f{frame_id:07d}.jpg")
        with open(path, "wb") as f:
            f.write(data)
        store.set_thumb(self.con, frame_id, os.path.relpath(path, self.rel_to) if self.rel_to else path)
        self.saved[frame_id] = path
        return path


class Logger:
    def __init__(self, con, thumbs, console=True, hook=on_event_flagged):
        self.con, self.thumbs, self.console, self.hook = con, thumbs, console, hook
        self.n_events = 0
        self.alert_counts = {}
        self.n_updates = 0

    def event(self, etype, track, sim_sec, ts, frame_id, message, region=None, class_name=None):
        t = fmt_clock(sim_sec)
        store.insert_event(self.con, t, ts, etype, track.id if track else None,
                           class_name or (track.cls if track else None),
                           region or (track.region if track else None), message, frame_id)
        self.thumbs.save(frame_id)
        self.n_events += 1
        if self.console:
            print(f"{DIM}[{t}]{RST} {message}", flush=True)

    def alert(self, action, a):
        """action: new -> insert + print highlighted; update -> update row in place; close -> persist end time."""
        for fid in a["evidence"]:
            self.thumbs.save(fid)
        if action == "new":
            t = fmt_clock(a["sim_sec"])
            a["alert_id"] = store.insert_alert(self.con, t, a["ts"], a["rule_id"], a["severity"], a["track_id"],
                                               a["message"], a["evidence"], a.get("region"), a.get("track_ids"))
            self.alert_counts[a["rule_id"]] = self.alert_counts.get(a["rule_id"], 0) + 1
            store.insert_alert_update(self.con, a["alert_id"], "new", t, a["ts"], a.get("track_ids") or
                                      ([a["track_id"]] if a["track_id"] is not None else []), a["evidence"], a["message"])
            if self.console:
                col = RED if a["severity"] == "high" else YEL
                ev = ", ".join(map(str, a["evidence"]))
                print(f"{col}[{t}] {a['severity'].upper()} · {a['rule_id']} {a['message']}. Evidence: frames {ev}{RST}",
                      flush=True)
            self.hook(a)
            return
        t = fmt_clock(a["last_sim"])
        store.update_alert(self.con, a["alert_id"], a["message"], a["evidence"], a["track_ids"], t, a["last_ts"],
                           a["n_updates"])
        # NOTE: the alert row holds the episode's latest state; alert_updates keeps each step (dashboard timeline)
        at_ts = a["last_ts"] if action == "update" else a.get("closed_ts", a["last_ts"])
        store.insert_alert_update(self.con, a["alert_id"], action, fmt_clock(a["sim_sec"] - a["ts"] + at_ts), at_ts,
                                  a["track_ids"], a["evidence"], a["message"])
        if action == "update":
            self.n_updates += 1
            if self.console:
                print(f"{DIM}[{t}] ↻ alert #{a['alert_id']} {a['rule_id']} ({a['region']}) updated: "
                      f"+track #{a['track_ids'][-1]}, now {len(a['track_ids'])} track ids{RST}", flush=True)
        elif self.console:  # printed at the time the cooldown expires, so the feed stays chronological
            now = fmt_clock(a["sim_sec"] - a["ts"] + a["closed_ts"])
            print(f"{DIM}[{now}] ✓ alert #{a['alert_id']} {a['rule_id']} ({a['region']}) episode closed: active "
                  f"{t0(a)}–{t}, {len(a['track_ids'])} track ids{RST}", flush=True)


def describe_state_event(etype, t, extra):
    """Human-readable log line for a track state change. Observable behaviour only."""
    where = t.region
    if etype == "enter":
        return f"{t.label()} entered view, {where}."
    if etype == "exit" and extra.get("successor") is not None:
        return f"{t.label()} track ended; same identity continues as #{extra['successor']} (last seen {where})."
    if etype == "exit":
        return f"{t.label()} left view after {t.last_ts - t.first_ts:.0f}s (last seen {where})."
    if etype == "relinked":
        p = extra["prev"]
        return (f"{t.label()} continues {p.label()} (tracker id changed after a {extra['gap_s']:.1f}s gap; "
                f"identity #{t.identity}), {where}.")
    if etype == "became_stationary":
        return f"{t.label()} became stationary, {where}."
    if etype == "started_moving":
        return f"{t.label()} started moving, {where}."
    if etype == "returned":
        p = extra["prev"]
        return (f"{t.label()} appeared, similar to {p.label()} that left {extra['gap_s']:.0f}s ago "
                f"(returning-vehicle candidate, not a confirmed match), {where}.")
    return f"{etype} {t.label()}"
