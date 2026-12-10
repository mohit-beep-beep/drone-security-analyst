"""Rule engine. Thresholds come from rules.yaml.

Two alert styles:
- per-key (B04-B06, T01-T02): one alert per (rule, key) per episode, re-armed when the condition clears.
- episodic (rules with an `episode:` block, B01-B03): one alert per (rule, region) episode. Further tracks
  meeting the condition in that region, or a track already in the episode, UPDATE the open alert. The
  episode closes after `cooldown_s` with no track meeting the condition. This keeps tracker ID switches
  (one person -> many track ids) from becoming many alerts.

step() returns a list of (action, alert) with action in {"new", "update", "close"}."""
import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from pipeline.tracks import pick


@dataclass
class Snapshot:
    ts: float                       # video seconds
    sim_sec: float                  # simulated clock, seconds since 00:00
    frame_id: int
    tracks: list                    # active Track objects
    brightness: Optional[float] = None
    sharpness: Optional[float] = None
    telemetry: Optional[dict] = None


def _in_window(sec_of_day, start, end):
    """True if sec_of_day lies in [start, end), supporting windows that wrap midnight."""
    s = sec_of_day % 86400
    return (start <= s < end) if start <= end else (s >= start or s < end)


def _hms(s):
    p = [int(x) for x in s.split(":")] + [0, 0]
    return p[0] * 3600 + p[1] * 60 + p[2]


def _rect_dist(px, py, x1, y1, x2, y2):
    return math.hypot(max(x1 - px, 0, px - x2), max(y1 - py, 0, py - y2))


class RuleEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self._since, self._fired, self._touched = {}, set(), set()
        self._last_eval = {}                 # timer key -> last time it was evaluated (for rule max_gap_s)
        self._last_true = {}                 # timer key -> last time its condition held (for rule false_gap_s)
        self._base = {"b": deque(), "s": deque()}
        self._recent = deque(maxlen=3000)    # (ts, frame_id) for non-track rules
        self.episodes = {}                   # (rule, region) -> open episodic alert
        self._track_ep = {}                  # (rule, track_id) -> episode key, so a walker stays in one episode

    # ---- episode helpers ----
    def _timer(self, rid, key, cond, now):
        k = (rid, key)
        self._touched.add(k)
        self._last_eval[k] = now
        if not cond:
            tol = self.cfg.get(rid, {}).get("false_gap_s", 0)
            if k in self._since and now - self._last_true.get(k, now) <= tol:
                return None  # short gap (e.g. nobody detected for a few frames): keep the clock, don't fire now
            self._since.pop(k, None)
            self._last_true.pop(k, None)
            return None
        self._last_true[k] = now
        return now - self._since.setdefault(k, now)

    def _fire(self, rid, key, ok):
        k = (rid, key)
        self._touched.add(k)
        if not ok:
            self._fired.discard(k)
            return False
        if k in self._fired:
            return False
        self._fired.add(k)
        return True

    def _alert(self, rid, snap, tid, msg, evidence, region=None):
        return dict(rule_id=rid, severity=self.cfg[rid]["severity"], track_id=tid, message=msg,
                    evidence=list(evidence), ts=snap.ts, sim_sec=snap.sim_sec, region=region,
                    track_ids=[tid] if tid is not None else [], last_ts=snap.ts, last_sim=snap.sim_sec,
                    n_updates=0, alert_id=None)

    def _episode(self, rid, snap, t, msg_fn, since_ts):
        """Track t currently meets episodic rule rid. Returns [] (heartbeat), [("new", e)] or [("update", e)]."""
        ep_cfg = self.cfg[rid]["episode"]
        key = self._track_ep.get((rid, t.id))
        if key not in self.episodes:
            key = (rid, t.region if ep_cfg.get("key", "region") == "region" else "scene")
        self._track_ep[(rid, t.id)] = key
        e = self.episodes.get(key)
        if e is None:
            e = self._alert(rid, snap, t.id, msg_fn(), t.evidence(since_ts), region=key[1])
            e["first_msg"] = e["message"]
            self.episodes[key] = e
            return [("new", e)]
        e["last_ts"], e["last_sim"] = snap.ts, snap.sim_sec
        if t.id in e["track_ids"]:
            return []
        e["track_ids"].append(t.id)
        e["n_updates"] += 1
        for f in t.evidence(since_ts)[-1:]:
            if f not in e["evidence"] and len(e["evidence"]) < ep_cfg["max_evidence"]:
                e["evidence"].append(f)
        others = ", ".join(f"#{i}" for i in e["track_ids"][1:])
        e["message"] = f"{e['first_msg']}; same episode also tracks {others}"
        return [("update", e)]

    def _close_episodes(self, now=None):
        out = []
        for key, e in list(self.episodes.items()):
            if now is None or now - e["last_ts"] > self.cfg[e["rule_id"]]["episode"]["cooldown_s"]:
                del self.episodes[key]
                e["closed_ts"] = now if now is not None else e["last_ts"]
                out.append(("close", e))
        return out

    def finish(self):
        return self._close_episodes()

    # ---- main ----
    def step(self, snap):
        self._touched = set()
        self._recent.append((snap.ts, snap.frame_id))
        ep, single = [], []
        persons = [t for t in snap.tracks if t.is_person]
        vehicles = [t for t in snap.tracks if not t.is_person]
        for t in persons:
            ep += self._b01(snap, t) + self._b02(snap, t)
            single += self._b05(snap, t)
        ep += self._b03(snap, persons, vehicles)
        for t in vehicles:
            single += self._b04(snap, t)
        single += self._b06(snap) + self._telemetry(snap)
        for k in [k for k in list(self._since) + list(self._fired) if k not in self._touched]:
            grace = self.cfg.get(k[0], {}).get("max_gap_s", 0)
            if k in self._since and snap.ts - self._last_eval.get(k, snap.ts) <= grace:
                continue  # not evaluated this frame (e.g. identity between two tracks), keep the clock running
            self._since.pop(k, None)
            self._fired.discard(k)
            self._last_eval.pop(k, None)
            self._last_true.pop(k, None)
        return ep + [("new", a) for a in single] + self._close_episodes(snap.ts)

    def _b01(self, snap, t):
        r = self.cfg["B01"]
        dur = t.stationary_for(snap.ts)
        if dur < r["loiter_s"]:
            return []
        return self._episode("B01", snap, t, lambda: f"{t.label()} stationary for {dur:.0f}s, {t.region}",
                             t.stationary_since)

    def _b02(self, snap, t):
        r = self.cfg["B02"]
        night = _in_window(snap.sim_sec, _hms(r["night_start"]), _hms(r["night_end"]))
        if not night:
            return []
        return self._episode("B02", snap, t, lambda: f"{t.label()} present after hours, {t.region}", t.first_ts)

    def _b05(self, snap, t):
        r = self.cfg["B05"]
        sp = t.speed(snap.ts, r["speed_window_s"])
        fast = sp is not None and sp > r["run_speed_frac"] and snap.ts - t.first_ts >= r["min_age_s"]
        dur = self._timer("B05", t.id, fast, snap.ts)
        if self._fire("B05", t.id, dur is not None and dur >= r["run_s"]):
            return [self._alert("B05", snap, t.id, f"{t.label()} moving fast ({sp:.1f} body-heights/s), {t.region}",
                                t.evidence(snap.ts - dur))]
        return []

    def _b03(self, snap, persons, vehicles):
        """Keyed by VEHICLE: fires when at least one person has been continuously within reach of a stationary
        vehicle for near_s, whoever it is. NOTE: per-person keying missed the VIRAT case because 2-3 people at
        the car kept swapping tracker ids, so no single identity reached near_s although someone was always there."""
        r, out = self.cfg["B03"], []
        if r.get("key_by", "person") == "person":  # configs from before key_by existed: replay exactly as run
            return self._b03_per_person(snap, persons, vehicles)
        for v in vehicles:
            near = []
            if v.is_stationary:
                for p in persons:
                    if p.hist:
                        _, px, py, ph = p.hist[-1]
                        if _rect_dist(px, py, *v.bbox) <= r["near_px_frac"] * ph:
                            near.append(p)
            dur = self._timer("B03", v.identity, bool(near), snap.ts)
            if dur is not None and dur >= r["near_s"]:
                who = ", ".join(f"#{p.id}" for p in near)
                out += self._episode("B03", snap, v, lambda: f"Person(s) within reach of stationary {v.label()} "
                                     f"continuously for {dur:.0f}s (now: {who}), {v.region}", snap.ts - dur)
        return out

    def _b03_per_person(self, snap, persons, vehicles):
        """Previous semantics: one (person identity, vehicle identity) pair must stay near for near_s."""
        r, out = self.cfg["B03"], []
        for p in persons:
            if not p.hist:
                continue
            _, px, py, ph = p.hist[-1]
            near_v = None
            for v in vehicles:
                if v.is_stationary and _rect_dist(px, py, *v.bbox) <= r["near_px_frac"] * ph:
                    near_v = v
                    break
            key = (p.identity, near_v.identity if near_v else None)
            dur = self._timer("B03", key, near_v is not None, snap.ts)
            if dur is not None and dur >= r["near_s"]:
                out += self._episode("B03", snap, p, lambda: f"{p.label()} within reach of stationary "
                                     f"{near_v.label()} for {dur:.0f}s, {p.region}", snap.ts - dur)
        return out

    def _b04(self, snap, t):
        r, out = self.cfg["B04"], []
        dur = t.stationary_for(snap.ts)
        if self._fire("B04", ("stop", t.id), dur >= r["vehicle_stop_s"]):
            out.append(self._alert("B04", snap, t.id, f"{t.label()} stationary for {dur:.0f}s, {t.region}",
                                   t.evidence(t.stationary_since)))
        if self._fire("B04", ("ret", t.id), t.returning_of is not None):
            out.append(self._alert("B04", snap, t.id,
                                   f"{t.label()} is a returning-vehicle candidate (similar class+colour to #{t.returning_of} seen earlier), {t.region}",
                                   t.evidence(t.first_ts)))
        return out

    def _b06(self, snap):
        r = self.cfg["B06"]
        if snap.brightness is None or snap.sharpness is None:
            return []
        vals = {"b": snap.brightness, "s": snap.sharpness}
        drops, ready = {}, False
        for k, v in vals.items():
            q = self._base[k]
            if q and q[-1][0] - q[0][0] >= r["min_baseline_s"]:
                med = statistics.median(x for _, x in q)
                drops[k] = (1 - v / med) if med > 0 else 0.0
                ready = True
        bad = ready and any(d > r["obstruct_drop"] for d in drops.values())
        if not bad:  # NOTE: don't let an obstruction pollute the rolling baseline
            for k, v in vals.items():
                q = self._base[k]
                q.append((snap.ts, v))
                while q and q[0][0] < snap.ts - r["median_window_s"]:
                    q.popleft()
        dur = self._timer("B06", "cam", bad, snap.ts)
        if self._fire("B06", "cam", dur is not None and dur >= r["obstruct_s"]):
            what = "brightness" if drops.get("b", 0) > r["obstruct_drop"] else "sharpness"
            ev = pick([f for t, f in self._recent if t >= snap.ts - dur])
            return [self._alert("B06", snap, None,
                                f"Camera view degraded: {what} down {max(drops.values()) * 100:.0f}% vs recent median for {dur:.0f}s", ev)]
        return []

    def _telemetry(self, snap):
        tel, out = snap.telemetry, []
        for rid, field_, bad in (("T01", "battery_pct", lambda v, c: v < c["battery_min"]),
                                 ("T02", "signal_pct", lambda v, c: v < c["signal_min"])):
            r = self.cfg[rid]
            on = tel is not None and bad(tel[field_], r)
            if self._fire(rid, "drone", on):
                msg = (f"Drone battery low ({tel['battery_pct']:.0f}%)" if rid == "T01"
                       else f"Drone link degraded (signal {tel['signal_pct']:.0f}%)")
                out.append(self._alert(rid, snap, None, msg, [snap.frame_id]))
        return out
