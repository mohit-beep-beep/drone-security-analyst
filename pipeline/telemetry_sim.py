"""Simulated 1 Hz drone health stream (deterministic given seed)."""
import random


class TelemetrySim:
    def __init__(self, cfg, battery_min, signal_min):
        self.cfg, self.bmin, self.smin = cfg, battery_min, signal_min
        self.rng = random.Random(cfg.get("seed", 0))
        self.sec = -1
        self.dip_left = 0

    def sample(self, video_ts):
        """Return telemetry rows for every whole second reached since the last call."""
        rows = []
        while self.sec < int(video_ts):
            self.sec += 1
            c = self.cfg
            battery = max(0.0, c["battery_start"] - c["drain_per_min"] * self.sec / 60)
            if self.dip_left == 0 and self.rng.random() < c["dip_prob"]:
                self.dip_left = self.rng.randint(5, 10)
            if self.dip_left:
                self.dip_left -= 1
                signal = self.rng.uniform(20, 38)
            else:
                signal = c["signal_base"] + self.rng.uniform(-5, 5)
            status = "low_battery" if battery < self.bmin else ("link_degraded" if signal < self.smin else "ok")
            rows.append(dict(ts=float(self.sec), battery_pct=round(battery, 1), signal_pct=round(signal, 1),
                             temp_c=round(38 + self.rng.uniform(-1, 1), 1), status=status))
        return rows


# ---- uploaded telemetry (same sample() interface as TelemetrySim) ----
TELEMETRY_REQUIRED = ("ts", "battery_pct", "signal_pct")
TELEMETRY_OPTIONAL = ("temp_c",)
# NOTE: `status` is not accepted from a CSV: it is always derived from the T01/T02 thresholds, so an uploaded
# file can never disagree with the rule engine about what "low battery" means.


def validate_telemetry_csv(path, max_rows=100000):
    """Returns (rows, errors). rows: list of dicts with float values. ts = seconds from the start of the video."""
    import csv
    errors, rows = [], []
    try:
        f = open(path, newline="", encoding="utf-8-sig")
    except OSError as e:
        return [], [f"cannot open telemetry file: {e}"]
    with f:
        rd = csv.DictReader(f)
        cols = [c.strip() for c in (rd.fieldnames or [])]
        if not cols:
            return [], ["telemetry CSV is empty or has no header row"]
        missing = [c for c in TELEMETRY_REQUIRED if c not in cols]
        extra = [c for c in cols if c not in TELEMETRY_REQUIRED + TELEMETRY_OPTIONAL]
        if missing:
            errors.append(f"missing required column(s): {', '.join(missing)}")
        if extra:
            errors.append(f"unsupported column(s): {', '.join(extra)} "
                          f"(allowed: {', '.join(TELEMETRY_REQUIRED + TELEMETRY_OPTIONAL)})")
        if errors:
            return [], errors
        prev = None
        for i, raw in enumerate(rd, start=2):
            if len(rows) >= max_rows:
                errors.append(f"too many rows (max {max_rows})")
                break
            r = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            try:
                row = {c: float(r[c]) for c in TELEMETRY_REQUIRED}
                row["temp_c"] = float(r["temp_c"]) if r.get("temp_c") else None
            except (ValueError, TypeError):
                errors.append(f"line {i}: non-numeric value")
                continue
            if row["ts"] < 0 or (prev is not None and row["ts"] <= prev):
                errors.append(f"line {i}: ts must be >= 0 and strictly increasing (got {row['ts']})")
            for c in ("battery_pct", "signal_pct"):
                if not 0 <= row[c] <= 100:
                    errors.append(f"line {i}: {c} must be within 0-100 (got {row[c]})")
            prev = row["ts"]
            rows.append(row)
            if len(errors) > 20:
                errors.append("... (stopped after 20 errors)")
                break
        if not rows and not errors:
            errors.append("telemetry CSV has no data rows")
    return (rows if not errors else []), errors


class TelemetryCSV:
    """Replays uploaded telemetry rows as the video clock passes their ts."""

    def __init__(self, rows, battery_min, signal_min):
        self.rows, self.bmin, self.smin, self.i = rows, battery_min, signal_min, 0

    def sample(self, video_ts):
        out = []
        while self.i < len(self.rows) and self.rows[self.i]["ts"] <= video_ts:
            r = dict(self.rows[self.i])
            r["status"] = ("low_battery" if r["battery_pct"] < self.bmin
                           else "link_degraded" if r["signal_pct"] < self.smin else "ok")
            out.append(r)
            self.i += 1
        return out
