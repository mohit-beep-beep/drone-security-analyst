# CLAUDE.md — FlytBase Drone Security Analyst Agent

## Context
This is a hiring assignment for FlytBase (Agentic AI Engineer). **Hard deadline: 08:00 IST, Dec 11.**
Reviewers do NOT read the code. They open the deployed app, read a PDF report and watch a 5-min video.
So: working behaviour, clear outputs and measurable evaluation matter more than code elegance.
Prefer simple, working, tested code over clever abstractions. Never leave the pipeline broken at the end of a step.

## The scenario (keep this framing everywhere)
A drone sits **docked at a fixed position** and watches one property. The camera is **stationary**,
so this is effectively CCTV footage. No flight paths, no GPS navigation, no camera-motion compensation.
The drone does NOT know the property layout, so alert logic is **behaviour-based**, not
"restricted-zone" based. Named zones are optional config that an owner could add later.

## What the system does
```
video file ──► frame sampler (OpenCV) ──► YOLO11n + ByteTrack ──► track manager
                                                                     │
        simulated telemetry (drone health) ──────────────────────────┤
                                                                     ▼
                                   behaviour extractor ──► rule engine (rules.yaml)
                                                                     │
                                  ┌──────────────────────────────────┼─────────────────┐
                                  ▼                                  ▼                 ▼
                         LOGS (live chat feed)               ALERTS (flagged)    FRAME INDEX
                                  └──────────────► SQLite (data/security.db) ◄─────────┘
                                                          │
                                                 query layer (by time / object / track / alert)
                                                 → later: LLM→SQL Q&A + Streamlit dashboard
```
Three required outputs:
1. **Logs**: continuous, chronological, human-readable stream of meaningful events (like a live chat).
   e.g. `[23:58:14] Car #12 (white) entered view, centre-left.`
2. **Alerts**: only when a rule fires. Each alert references rule_id, track_id, severity and evidence frame ids.
   e.g. `[00:01:02] HIGH · B02 Person #7 present after hours, centre. Evidence: frames 412, 418, 430`
3. **Frame index**: every sampled frame is recorded with timestamp and detections, and can be queried
   by time range, object class, track id or alert.

## Phases (do them in order; do NOT start a phase until the previous one runs end to end)
- **Phase 1 (NOW): pipeline.** Video in → YOLO11n + ByteTrack → tracks → logs + alerts + frame index in SQLite → CLI queries → pytest.
- Phase 2: evaluation (ground-truth events CSV, per-rule precision/recall/F1, loitering threshold sweep).
- Phase 3: Streamlit dashboard (live log replay, alerts, frame explorer, evaluation tab) + deploy.
- Phase 4: VLM (Gemini), **event-triggered only**: describe flagged events from 3 keyframes/crops, a one-line video summary, LLM→read-only SQL Q&A.
Do not add VLM/LLM code during Phase 1. Leave a clean hook (`on_event_flagged(event)`) for it.

## Tech stack
- Python 3.10+, `ultralytics` (YOLO11n, built-in ByteTrack via `model.track(..., tracker="bytetrack.yaml", persist=True)`),
  `opencv-python`, `numpy`, `pandas`, `pyyaml`, stdlib `sqlite3`, `pytest`. Later: `streamlit`, `google-genai`.
- No LangChain, no vector DB, no ORM. Plain `sqlite3` with parameterised queries.
- Heavy processing runs **offline** (laptop/Colab). The deployed app only reads `security.db` + thumbnails.

## Folder layout
```
config/
  settings.yaml      # video path, sample fps, sim start clock, model, conf, classes
  rules.yaml         # all rule thresholds + severities (no magic numbers in code)
  zones.yaml         # OPTIONAL named polygons; if absent, use 3x3 grid labels
pipeline/
  video_source.py    # frame generator: (frame_idx, video_ts_sec, sim_clock, frame)
  detector.py        # YOLO+ByteTrack wrapper -> list[Detection]
  tracks.py          # TrackManager: lifecycle, dwell, stationary, speed, lost/returned
  attributes.py      # dominant colour of bbox crop (HSV), grid/zone label
  telemetry_sim.py   # 1 Hz drone health stream
  behaviours.py      # per-track features
  rules.py           # rule engine, reads rules.yaml, dedups alerts
  logger.py          # builds log/alert messages, prints live to console, writes to DB
  run_pipeline.py    # entry point: python -m pipeline.run_pipeline --video data/videos/x.mp4
db/
  schema.sql
  store.py           # insert/query helpers
  query.py           # CLI: python -m db.query --class car | --from 00:00 --to 00:05 | --track 7 | --alerts
tests/
data/videos/  data/frames/  data/security.db   (gitignored except a small demo db later)
```

## Database schema (db/schema.sql)
- `frames(frame_id PK, frame_idx, video_ts REAL, sim_time TEXT, thumb_path TEXT NULL, n_persons INT, n_vehicles INT, brightness REAL, sharpness REAL)`
- `detections(det_id PK, frame_id FK, track_id INT, class_name TEXT, conf REAL, x1,y1,x2,y2 REAL, cx,cy REAL, color TEXT, region TEXT)`
- `tracks(track_id PK, class_name, first_frame, last_frame, first_time, last_time, duration_s REAL, max_stationary_s REAL, color TEXT, status TEXT)`
- `events(event_id PK, sim_time, video_ts, event_type, track_id NULL, class_name NULL, region, message TEXT, frame_id)`  ← this is the LOG feed
- `alerts(alert_id PK, sim_time, video_ts, rule_id, severity, track_id NULL, message TEXT, evidence_frames TEXT /*json list*/, status DEFAULT 'open')`
- `telemetry(ts, sim_time, battery_pct, status, signal_pct, temp_c)`
- Indexes on `detections(class_name)`, `detections(track_id)`, `frames(video_ts)`, `events(sim_time)`, `alerts(rule_id)`.
- Store image files on disk, never BLOBs. Save thumbnails (≤480px wide JPEG) every N frames AND for every frame referenced by an event/alert.

## Detection + tracking details
- Classes (COCO ids): person 0, bicycle 1, car 2, motorcycle 3, bus 5, truck 7. Map to `person`, `vehicle` subtypes kept in class_name.
- Sample at `sample_fps` (default 5) via `vid_stride`. ByteTrack needs consecutive-ish frames, so don't go below ~3 fps.
- `sim_clock = sim_start_time + video_ts`. `sim_start_time` is in settings.yaml (e.g. "23:57:00") so night rules can be demoed.
- A track is **lost** if not seen for `lost_after_s` (default 2s) → emit `exit` log, finalise track row.
- **Stationary** = centroid displacement over the last `window_s` < `stationary_frac` × bbox height.
- Colour: median HSV of the central 50% of the bbox → nearest named colour (white, black, grey, red, blue, green, yellow, silver). Keep it simple and label it "approx colour".
- Region: zone name if zones.yaml exists, else 3x3 grid label like "top-left", "centre".

## Log events (descriptive, emitted once per state change, never per frame)
`enter`, `exit`, `became_stationary`, `started_moving`, `returned` (similar vehicle re-appears), `telemetry` (status changes only).
Deduplicate: one log per (track_id, event_type) per state change.

## Alert rules (config/rules.yaml, behaviour-based)
| id | name | logic (all thresholds from yaml) | severity |
|---|---|---|---|
| B01 | Loitering | person stationary ≥ `loiter_s` (default 60) | medium |
| B02 | After-hours presence | person present and sim_time within `night_start`–`night_end` (22:00–05:00) | high |
| B03 | Lingering near vehicle | person within `near_px_frac` of a stationary vehicle for ≥ `near_s` | medium |
| B04 | Vehicle long stop / repeat visit | vehicle stationary ≥ `vehicle_stop_s`, OR a new vehicle track with same colour+class as one that exited < `return_window_s` ago ("returning vehicle candidate", never claim identity) | medium |
| B05 | Sudden fast movement | person centroid speed > `run_speed_frac` × bbox height per second for ≥ 1s | medium |
| B06 | Camera obstruction / tamper | frame brightness or Laplacian sharpness drops > `obstruct_drop` vs rolling median for ≥ `obstruct_s` | high |
| T01 | Drone low battery | battery_pct < `battery_min` | high |
| T02 | Link degraded | signal_pct < `signal_min` | medium |
Rules must be **idempotent**: one alert per (rule_id, track_id) per episode; re-arm only after the condition clears.
Alert wording describes observable behaviour only ("person stationary for 75s near vehicle"), never intent ("thief").

## Testing (pytest), required in Phase 1
- Rule tests use **synthetic tracks built in code** (no YOLO needed): stationary person 70s → B01 fires; 30s → no B01;
  person at 00:30 → B02; at 14:00 → no B02; obstruction sequence → B06; alert not duplicated across frames.
- DB tests: insert a fake frame/detections → query by class, time range and track returns the right rows.
- Integration smoke test: run the pipeline on the first ~10s of the video → db has frames, ≥1 track, events, no crash.
- Run with `pytest -q`. Keep tests fast (< 30s total).

## Commands
```
pip install -r requirements.txt
python -m pipeline.run_pipeline --video data/videos/demo.mp4 --reset-db
python -m db.query --alerts
python -m db.query --class truck
python -m db.query --from 00:00:00 --to 00:02:00
pytest -q
```

## Working rules for Claude Code
- Work in small steps. After each step: run it, show the output, then continue.
- Every threshold lives in yaml. No magic numbers in rule code.
- Console output during a pipeline run must look like a live chat feed (logs in normal text, alerts highlighted).
- Print a run summary at the end: frames processed, fps, tracks, events, alerts per rule, runtime.
- When unsure about a design choice, choose the simpler option and leave a one-line `# NOTE:` explaining it (useful for the report).
- Keep a running `NOTES.md`: decisions made, what failed, what was changed and why. This feeds the report and the "process" part of the video.
- Don't commit `.env`, model weights, or the full videos.
