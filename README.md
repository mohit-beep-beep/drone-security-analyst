# Drone Security Analyst

A drone at a fixed position watches one property, so its footage is effectively CCTV. The pipeline does the following:

1. It detects and tracks people and vehicles with YOLO11n and ByteTrack.
2. It turns tracks into a chronological **activity log**.
3. A deterministic rule engine raises **alerts** (loitering, after-hours presence, lingering near a vehicle, and others).
4. Every sampled frame goes into a searchable **frame index** in SQLite.

A Streamlit dashboard replays a precomputed analysis, analyses your own clip in a background job, and lets an AI analyst answer questions from the run's database.

## Quick start (local)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add GEMINI_API_KEY
streamlit run streamlit_app.py  # http://localhost:8501
```

The demo needs one completed run of `data/videos/VIRAT_S_000002.mp4` in `data/runs/`, or an exported copy in `demo_runs/`:

```bash
python -m pipeline.run_pipeline --video data/videos/VIRAT_S_000002.mp4   # ~70 s on a laptop
python -m evaluation.run_eval                                            # metrics for the Model Evaluation page
pytest -q                                                                # 86 tests
```

## Dashboard

There is one app with two modes. Both use the same result pages; only the source run differs.

| Mode | Source of results | What happens on open |
|---|---|---|
| **Demo replay** (default) | The latest *verified* completed run of `VIRAT_S_000002.mp4`, which has ground truth. `VIRAT_S_000200…` is an optional second scenario. | Nothing is computed. YOLO is never loaded. The run's `run.json`, its db tables, its frame index and its video name are checked before the run is selected. |
| **Analyse your own video** | Your upload, processed by a background worker into its own `data/runs/<run_id>/`. | Server-side validation, then queue, then processing, then indexing, then summary, then done. |

Pages:

* **Overview**: camera, mode, duration, counts and telemetry status.
  * A replay player (Start / Pause / Reset / 1–8× / scrubber) shows the stored frame thumbnails with detection boxes. Tracks in an active alert are drawn red.
  * The activity feed and alerts appear as the replay clock passes their video timestamps.
  * Below the player: the AI summary and recent evidence.
* **Activity Logs**: the full chronological log. Filter by class, event type, time range and track or identity. Each entry expands to its evidence frame.
* **Security Alerts**: one card per alert episode, with first and last time, merged updates, tracks and stitched identities, region, evidence frames, the rule that fired (with this run's thresholds) and the episode timeline. Tabs separate potential incidents, drone health, and unconfirmed observations (returning-vehicle candidates, identity re-links).
* **Frame Explorer**: search the index by class, time, track or identity, event type, alert rule, region, or "person near vehicle". There are preset queries. Results show as a thumbnail grid with a detail view (boxes, detections, events, alerts).
* **AI Analyst**: a 2–4 sentence video summary that keeps observed facts and interpretation apart, cached per run. You can ask follow-up questions.
* **Model Evaluation**: detection P/R/F1; tracking (IDF1, MOTA, ID switches, fragmentation) for raw vs confirmed vs stitched tracks; per-rule alert P/R/F1, TTD and duplicates, labelled by reference type; the loitering sweep; performance. Accuracy metrics appear only for videos with ground truth.

### Architecture

```
streamlit_app.py      mode, run selection, navigation (no pipeline logic)
dashboard/views.py    pages            dashboard/ui.py   shared components    dashboard/replay.py  replay clock
service/runs.py       run catalogue + verification, RunData: read-only queries (mode=ro + query_only)
service/jobs.py       JobManager: upload → validate → queue → spawn worker; O_EXCL lock = 1 active job
service/worker.py     subprocess: runs pipeline.run_pipeline.main(...) unchanged, then caches the summary
service/uploads.py    MP4 'ftyp' check + ffprobe (OpenCV fallback): size, duration, codec, resolution, decodability
service/analyst.py    allowlisted read-only tools; Gemini (function calling) or deterministic fallback
pipeline/progress.py  progress.json written atomically by worker + pipeline (survives reruns / refresh)
```

Each upload gets a job folder `data/uploads/<job_id>/` (video, optional telemetry, `progress.json`). It also gets a unique run id `YYYYmmdd-HHMMSS_upload-<job>_<name>`, passed as an explicit `--run-id`. The pipeline refuses to reuse an existing run folder, so one run can never overwrite another. The job id is kept in the URL (`?job=`), so a browser refresh recovers the job's progress.

### Upload limits (config/app.yaml)

| Limit | Default |
|---|---|
| Format | MP4 container, checked from the file bytes |
| Size | 25 MB |
| Duration | 60 s |
| Resolution | 1920×1080 (either orientation) |
| Codecs | h264/avc1, hevc, mpeg-4 part 2 (browsers only play h264 inline) |
| Concurrency | 1 active inference job (others wait as *Queued*) |
| Retention | Uploaded videos and job folders are deleted after 24 h. Run outputs are kept. |
| Telemetry CSV | `ts, battery_pct, signal_pct` required, `temp_c` optional. `ts` is seconds from video start, strictly increasing. Unknown columns are rejected. Status is derived from the T01/T02 thresholds. Without a CSV, the seeded simulator is used and labelled SIMULATED. |

### AI analyst

* The model never sees SQL. It can only call nine read-only functions: overview, alerts, one alert, events, counts, track, frame search, telemetry, rule explanation. These run parameterised queries on a connection opened `mode=ro` with `PRAGMA query_only=ON`.
* The analyst cannot create alerts. Its prompt forbids claims about intent and requires timestamps.
* **Gemini** is used when `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set; the model (default `gemini-3.5-flash-lite`, with fallbacks if Google retires it) is configured in `config/app.yaml`. The summary request sends run facts plus at most 3 evidence keyframes, never the whole video.
* **No key, or the provider fails**: a deterministic summary and an offline analyst that maps common questions onto the same tools. The rest of the dashboard is unaffected.

## Deployment (Streamlit Community Cloud)

1. Export the demo run into the repo, so the deployed app doesn't need `data/runs/` or the 640 MB video: `python scripts/export_demo.py`. This writes `demo_runs/<run_id>/` (~19 MB: db, thumbnails, evaluation, cached summary).
   **Check the VIRAT release agreement before publishing these frames.** The videos themselves are never copied.
2. Push the repo. Keep `.env`, `*.pt`, `data/videos/` and `data/runs/` out (`.gitignore`).
3. On share.streamlit.io: main file `streamlit_app.py`, Python 3.12. `packages.txt` installs ffmpeg/ffprobe and the OpenCV system libraries.
4. Optional: in App settings → Secrets, add `GEMINI_API_KEY = "..."`.

The demo works without the upload feature and without an API key. Uploaded videos and their runs live on the instance's local disk, which Streamlit Cloud does not persist. Treat them as temporary.

## Known limitations

* **Replay player.** It shows stored index thumbnails (one every 0.6 s, plus every evidence frame), not the original video stream. The browser's native player, shown for uploads, is *not* synchronised with the replay clock.
* **Person recall** on VIRAT_S_000002 is 0.60, limited by occlusion. Tracker ids switch, so "identities" are estimated by tracklet stitching (41 person tracks become 18 identities, against 7 real people).
* **B02 after-hours presence** over-alerts (precision 0.29 against the oracle) because walkers fragment into several identities.
* **Uploads.** CPU inference runs at about 20 frames/s at 5 fps sampling, so a 60 s clip takes 15–40 s on a laptop and longer on a shared cloud CPU. Persons far from the camera in low-resolution clips are often missed.
* **Colour labels** are approximate. They are used only as a stitching cue and for "returning-vehicle candidates", never as identity.
* Ground truth exists only for VIRAT_S_000002, so no accuracy metrics are shown for other videos.
