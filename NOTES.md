# NOTES — Phase 1 (pipeline)

## Decisions
- `Pipeline.step()` (run_pipeline.py) holds all per-frame logic and takes detections as input, so rule tests use synthetic tracks and need no YOLO.
- Rules keep their own episode state: one alert per (rule, key); re-armed when the condition clears or the key stops being evaluated.
- Evidence thumbnails: JPEGs kept in an in-memory ring (`thumb_cache_frames`), written to disk only when an event/alert references them or every `thumb_every_n` frames.
- B06 baseline excludes frames that look obstructed so a long obstruction doesn't become the new normal.
- Colour is only computed for vehicles (clothing colour is unreliable); it's labelled approximate.
- Returning vehicle = same class + colour as a track that exited within `return_window_s`. Wording says "candidate", never identity.
- Telemetry is simulated (seeded, 1 Hz); battery drain and signal dips are in settings.yaml.

## Observations
- Verified on a short busy street clip (not the assignment video, which isn't in the repo): 57 frames in 30s at ~4 fps on CPU, 23 tracks, B02/B04 alerts fire.
- Busy scenes with many short-lived ByteTrack ids produce noisy "returning vehicle" candidates and "left view after 0s" lines. Expected to be much quieter on real fixed CCTV footage; revisit in Phase 2 (e.g. min track age before logging).

## TODO / not done
- Phase 2 (evaluation) not started, per CLAUDE.md ordering.

## Data source change (Dec 10)
- Removed the earlier test clip (a personal phone video, not a fixed-CCTV scene) along with its DB and thumbnails.
- Chosen footage: VIRAT Ground Release 2.0, a stationary ground camera over parking lots. It matches the docked-drone/CCTV framing, and its object-track annotations can act as ground truth for Phase 2.
- VIRAT ground data sits behind the VIRAT Video Dataset Protection Agreement, so the user downloads it manually.
  Videos: https://data.kitware.com/#collection/56f56db28d777f753209ba9f/folder/56f57e748d777f753209bed6
  Annotations: https://gitlab.kitware.com/viratdata/viratannotations
- Added a raw per-frame CSV export (`--csv`, default `data/tracks_<video>.csv`): frame_idx, video_ts, sim_time, track_id, class, conf, bbox.
  It is written before any rule logic so Phase 2 can compare tracker output against VIRAT annotations (MOT metrics).
- Observed: an Ultralytics track id can switch class between frames (car -> person on a close-up). TrackManager keeps the first class seen. Revisit if it shows up on VIRAT.

## First VIRAT run (VIRAT_S_000002, 5 min, 1080p, 30 fps, Dec 10)
Ground truth (types.yml): 7 persons, 1 vehicle, 5 "Other", 2 push/pulled objects, 1 prop.

| run | tracks | events | alerts | notes |
|---|---|---|---|---|
| v1 (lost_after 2s, no confirmation) | 75 | 222 | 90 (B02 86) | 29 tracks lasted 5 detections or fewer; ids revived by ByteTrack were counted as re-entries, so B02 fired twice for the same id |
| v2 (lost_after 6s, confirm_hits 5) | 52 | 144 | 55 (B01 4, B02 50, T02 1) | no duplicate ids; 1 car tracked for about 110s |

- Fix 1: `lost_after_s` 2 -> 6. Ultralytics builds ByteTrack with frame_rate=30, so track_buffer=30 *sampled* frames (6s at 5 fps). Dropping a track sooner made a revived id look like a new entry.
- Fix 2: `confirm_hits: 5`. An id must be seen 5 times before it's logged or evaluated, which removes 1-frame flicker. Cost: the enter log comes about 1s late; the logged time is still the true first sighting.
- Fix 3: `--reset-db` now clears old thumbnails as well (previously 397 files on disk vs 288 paths in the db).
- Remaining: about 50 person tracks for 7 real people. That's ID switching in a close group of people standing and talking. Since B02 is keyed per track, every switch means another B02 alert. Phase 2 should measure this (IDF1 / ID switches against geom.yml) and try a larger ByteTrack `track_buffer`, a higher `conf`, and a cooldown or scene-level episode for B02.
- Speed: about 12 fps processing on an M-series CPU, so 5 min of video takes about 2 min.

## Fixing track fragmentation (Dec 10), VIRAT_S_000002, ground truth 7 persons
Baseline before these steps (v2 above): 50 person tracks, 55 alerts (B01 4, B02 50, T02 1).

### Step 1: track-age gating, region episodes, groups
- `min_track_age_s: 2.0` (settings). A track must have 5 hits AND span 2s before it's logged or seen by any rule.
- B01/B02/B03 are now **episodic**: one alert per (rule, region). A later track that meets the condition in that region, or a
  track that already belongs to the episode, updates the open alert row (`track_ids`, `evidence_frames`, `last_time`, `n_updates`)
  instead of inserting a new row. The episode closes after `cooldown_s: 60` with no track meeting the condition.
  A track stays in its episode even if it walks into another grid cell, so one walker doesn't create 3 alerts.
- Group detection (`pipeline/behaviours.py`): persons within 1.5x the mean bbox height are single-link clustered. A cluster is
  matched to an open group by shared track ids, otherwise by centre distance. That lets a group survive id switches inside it.
  Logs `group_formed` after 5s and `group_dispersed`.
- Feed fix: "episode closed" lines are printed at the moment the cooldown expires, so the feed stays chronological.

| run | person tracks | alerts (rows) | breakdown | merged updates | groups |
|---|---|---|---|---|---|
| baseline v2 | 50 | 55 | B01 4, B02 50, T02 1 | – | – |
| step 1 | 41 | 11 | B01 3, B02 7, T02 1 | 35 | 4 |

Observations: B02 episodes now hold up to 11 track ids each, which is the fragmentation made visible in one row. The 4 groups line up with
the annotated Talking activities (left group ~23:57:35, bottom/bottom-left groups for the last ~3 min). Person tracks are
still 41 for 7 people: gating only removes short fragments, it doesn't fix id switches. That's for steps 2-3.

### Step 2: decouple tracking fps from index fps, imgsz, config/tracker.yaml
- Track at `track_fps: 15` (every frame goes through YOLO+ByteTrack and TrackManager); index at `index_fps: 5`
  (frames/detections rows, thumbnails, rules, groups, telemetry). Events on tracking-only frames attach to the latest indexed frame.
- `imgsz: 640` in settings, passed to `model.track`.
- `config/tracker.yaml`: ByteTrack defaults except `track_buffer: 90` (= 6s at 15 fps, the same memory as 30 frames at 5 fps).
  In ultralytics 8.4 `max_frames_lost == track_buffer` (no frame-rate scaling). Startup warns if `lost_after_s < track_buffer/track_fps`.
- Detector `conf` 0.3 -> 0.1 (= `track_low_thresh`) so ByteTrack's low-score second association stage gets boxes;
  new ids still need `new_track_thresh` 0.25.

| run | person tracks | alerts (rows) | breakdown | merged updates | groups | runtime |
|---|---|---|---|---|---|---|
| step 1 (5 fps) | 41 | 11 | B01 3, B02 7, T02 1 | 35 | 4 | 127s |
| step 2 (15/5 fps) | **70** | 11 | B01 3, B02 7, T02 1 | 64 | 6 | 336s (13.5 tracked fps) |

**Result: fragmentation got worse** (41 -> 70 person tracks; raw tracker ids 75 -> 143). Alert rows didn't change, because the
step 1 episodes absorbed the extra ids (64 merged updates; one B02 episode now holds 22 ids).
Diagnosis so far: the low-conf boxes are not the cause (only 4/70 tracks are mostly < 0.25 conf; 6% of rows overall).
Half the confirmed tracks last < 6s, so it is association breaking more often. Hypotheses, untested: (a) 3x more frames means 3x
more association decisions in the crowded talking group, and each one can switch ids; (b) at 15 fps the Kalman/IoU match is
fine, but YOLO detections at imgsz 640 flicker frame to frame for the ~100px people, and that now happens 3x as often;
(c) conf 0.1 adds jittery low-score boxes that steal matches. An ablation (15 fps with conf 0.3; 5 fps with conf 0.1;
imgsz 960) would separate these. Not done yet; each run costs ~6 min.

### Step 3: post-hoc tracklet stitching (`pipeline/stitching.py`)
- After the run, link track B to an earlier track A when every gate passes: same class; gap between -0.5s and +8s;
  centroid jump <= (1.0 + 1.0 x gap_s) bbox heights; height ratio <= 1.6; named-colour histogram intersection >= 0.2
  (skipped if either side has no colour). The cost mixes jump, size, colour and gap; links are taken greedily by cost,
  one-to-one, and chains share an identity. Writes `tracks.stitched_id`, the `track_links` table (gap, jump, size ratio,
  colour sim, cost per link) and `data/tracks_<video>_stitched.csv`. Can also run standalone: `python -m pipeline.stitching`.
- Person detections now store an approximate clothing colour too (needed for the colour gate). Logs still show colour only for vehicles.
- 10 unit tests on synthetic tracklets: each gate, chains, one-to-one choice, coexisting tracks never merged, DB round trip.

| run | person tracks | person identities after stitching | alerts (rows) | breakdown | track ids in alerts -> identities |
|---|---|---|---|---|---|
| baseline v2 | 50 | – | 55 | B01 4, B02 50, T02 1 | – |
| step 1 | 41 | – | 11 | B01 3, B02 7, T02 1 | – |
| step 2 | 70 | – | 11 | B01 3, B02 7, T02 1 | – |
| step 3 | 70 | **24** | 11 | B01 3, B02 7, T02 1 | 70 -> 24 |

(Tracking is the same as step 2, so the person track and alert counts are the same. Stitching is post-hoc and doesn't change
alert rows; it changes how many distinct people the alerts refer to.)
- 46 links made. 12 of the 24 identities last >= 30s. The three longest identities each cover ~105s -> end of video (5 ids each).
  That matches the annotated Talking activity in the last ~150s (3 actors) and suggests the stitched chains follow real people.
- Still 24 identities vs 7 annotated people. Stitching only repairs fragments (track ends, another starts nearby). It can't
  repair swaps, where two people exchange ids mid-track inside the group. A Phase 2 MOT evaluation against geom.yml
  (IDF1 / ID switches before and after stitching) is needed to show the links are correct, not just fewer.
- Runtime caveat: this run reported 20,037s wall clock because the laptop slept mid-run. The compute was the same as step 2 (~336s).
- The step 3 DB (`track_links` details) was later overwritten by a user run on VIRAT_S_000200_01_000226_000268. The summary
  above comes from `data/run_step3.log` and `data/tracks_VIRAT_S_000002_stitched.csv`, which are intact.

### Ablation: what made step 2 worse? (`scripts/run_ablation.py`, results in `data/ablation/results.csv`)
Same clip, same rules, stitching on. Each variant has its own db/frames/CSV under `data/ablation/<name>/`.
`track_buffer` scales with fps, so every variant keeps 6s of lost-track memory. Run under `caffeinate` (no sleep).

| variant | track fps | conf | imgsz | raw person ids | person tracks | tracks < 6s | median track | identities after stitching | alerts | runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| ref (= step 1 setup) | 5 | 0.3 | 640 | 72 | **41** | 15 | 14.8s | **18** | 11 | 110s |
| B | 5 | 0.1 | 640 | 70 | 41 | 13 | 16.6s | 23 | 11 | 105s |
| A | 15 | 0.3 | 640 | 124 | 63 | 28 | 8.3s | 25 | 12 | 259s |
| step 2 / step 3 run | 15 | 0.1 | 640 | 143 | 70 | – | – | 24 | 11 | 336s |
| C | 15 | 0.1 | 960 | 111 | 71 | 36 | 5.9s | 28 | 10 | 502s |

Findings:
- **Tracking frame rate is the main cause.** 5 -> 15 fps raises person tracks 41 -> 63 (conf 0.3) and 41 -> 70 (conf 0.1),
  and halves the median track length. This goes against the usual "denser frames = easier association" assumption on this
  clip. Likely reason, untested: with 3x the frames, the people standing close in the talking group go through 3x as many
  IoU association decisions, and each one can swap or split an id.
- **conf 0.1 vs 0.3 barely matters.** At 5 fps both give 41 tracks; at 15 fps 0.1 adds 7 tracks. ByteTrack's low-score
  stage doesn't help on this footage.
- **imgsz 960 doesn't help fragmentation** (71 tracks, 28 identities) and is ~2x slower. It finds fewer raw ids
  (111 vs 143), which suggests steadier detections, but the confirmed tracks are shorter.
- Best on every fragmentation count and fastest: **5 fps tracking, conf 0.3, imgsz 640** -> 41 tracks -> 18 identities after stitching.
- Caveat: fewer identities is not proof of correctness, because stitching could also merge two different people. The Phase 2 MOT
  evaluation against geom.yml (IDF1, ID switches, before/after stitching) is needed to confirm the choice.
- Config was NOT changed yet: settings.yaml still has the step 2 values (15/5 fps, conf 0.1).

### Decision: back to 5 fps tracking, conf 0.3 (Dec 10)
- `settings.yaml`: track_fps 15 -> 5, conf 0.1 -> 0.3 (index_fps 5, imgsz 640 unchanged). `tracker.yaml`: track_buffer 90 -> 30 (still 6s).
- The 15/5 decoupling code stays (track_fps / index_fps are separate knobs); at 5/5 every tracked frame is indexed.
- The defaults now match the ablation `ref_5fps_conf0.3` run exactly (checked programmatically), so its numbers are the current
  baseline: **41 person tracks -> 18 identities after stitching, 11 alerts, ~110s for the 5-min clip.**
  Results: `data/ablation/ref_5fps_conf0.3/`.
- Didn't re-run on `data/security.db`, because it holds the user's run on VIRAT_S_000200_01_000226_000268.

## Run isolation (Dec 10)
**Why:** every run wrote to the shared `data/security.db` + `data/frames/` + `data/tracks_<video>.csv`.
- `--reset-db` deleted the db and *every* thumbnail in `data/frames/`, whichever video they came from.
- Without it, a second video was appended into the same db. ByteTrack ids restart at 1 and `tracks` is
  `INSERT OR REPLACE` keyed on track_id, so tracks were silently overwritten, and `sim_time` restarts at 23:57:00 for every video.
- **Incident:** `tests/test_smoke.py` ran the real pipeline on the first video in `data/videos/` with the real `frames_dir`
  and (in one test) the default CSV path. The pytest run at 13:49 cut
  `data/tracks_VIRAT_S_000200_01_000226_000268(.csv|_stitched.csv)` from 42s to 10s, and replaced that run's thumbnails in
  `data/frames/` with test frames under the same names. Its `data/security.db` rows survived, but some thumb paths
  point at the wrong images. Earlier, a 13:03 run had overwritten the step 3 db of VIRAT_S_000002.

**Now:** each execution gets `run_id = <YYYYmmdd-HHMMSS>_<video stem>` and writes only into `data/runs/<run_id>/`:
`run.json` (video probe, model/tracker/fps, settings snapshot, annotation files found by video name, status running ->
completed/failed, summary), `config/` (exact yaml used), `security.db` (with a `run_meta` table), `tracks.csv`,
`tracks_stitched.csv`, `alerts.csv`, `frames/`, `console.log`. `data/runs/index.csv` gets one line per run.
- A folder is never reused: `os.makedirs(exist_ok=False)`. An explicit `--run-id` that exists fails; auto ids get a `-2` suffix.
- Thumbnail paths in the db are relative to the run folder, so a run folder can be moved or deployed as a unit.
- `--reset-db`, `--db` and `--csv` are gone from run_pipeline (`--reset-db` is accepted as a no-op so old commands still work).
- `db.query` reads the latest completed run by default, or `--run <id>` / `--db <file>`, always **read-only**
  (opening the legacy db with the old code would have added tables to it). `--list-runs` shows the index.
  `pipeline.stitching` takes `--run`.
- Ablations: `scripts/run_ablation.py` now writes each variant to its own run folder and the summary to a new
  `data/ablation_results/results_<stamp>.csv` (opened with mode "x").
- Tests write only to pytest tmp dirs. `test_runs.py` asserts that two videos produce separate, complete folders and that
  `data/security.db`, `data/frames`, `data/ablation`, `data/runs` and `data/tracks_*.csv` are unchanged (size+mtime) afterwards.
- Verified: shasum of all 982 legacy files (data/ablation, data/frames, data/security.db, data/tracks_*.csv, data/run_*.log)
  is identical before and after implementing and running everything.
- Unchanged: detection, tracking, tracker/rules yaml, behaviours, alert rules and stitching logic.

Fresh isolated runs (current config, 5 fps / conf 0.3):
| run_id | video | annotations | person tracks | identities | alerts | runtime |
|---|---|---|---|---|---|---|
| 20261210-140713_VIRAT_S_000002 | VIRAT_S_000002 | yes (4 files) | 41 | 18 | 11 (B01 3, B02 7, T02 1) | 71s |
| 20261210-140701_VIRAT_S_000200_01_000226_000268 | VIRAT_S_000200_01_000226_000268 | no | 0 (8 cars, 1 truck) | – | 1 (B04) | 9s |
The VIRAT_S_000002 run reproduces the ablation `ref_5fps_conf0.3` numbers exactly, so the pipeline is deterministic.

# Phase 2: evaluation (Dec 10), run 20261210-140713_VIRAT_S_000002
Command: `python -m evaluation.run_eval [--run <run_id>]`. It writes a new `data/runs/<run_id>/eval/<stamp>/` (metrics.json,
detection_mot.csv, gt_events.csv, rule_metrics.csv, loiter_sweep.csv, alert_matches.csv, report.md). Takes 2s: YOLO isn't re-run.

## How it works
- **GT** (`evaluation/gt_virat.py`): VIRAT types/geom/activities yml. 7 persons + 1 vehicle, annotated on every frame (ts0 == video frame index).
  `Other` (5 static boxes for the full video), `Prop` and `Push_Pulled_Object` are ignore regions: a prediction mostly inside one is not an FP.
- **Perception** (`evaluation/mot.py`, written from the published definitions, no MOT library; Hungarian in `evaluation/assign.py`,
  tested against brute force): detection P/R/F1, CLEAR MOT (MOTA, ID switches) and IDF1 at IoU 0.5 on the 1513 indexed frames,
  for three prediction variants: raw ByteTrack ids, confirmed tracks (what the system logs), and confirmed + stitched ids.
- **Replay** (`evaluation/replay.py`): stored detections go through the unchanged Pipeline/rules into an in-memory db.
  YOLO `tracks.csv` replay reproduces the live run's alerts exactly (rule, region, time, track ids; this is a test), so rule
  thresholds can be swept without re-running YOLO. GT boxes replayed = **oracle**: the same rules with perfect perception.
- **GT events** (`evaluation/events.py`): B01 loitering from **human activity labels** (standing / Talking / phone spans merged
  per person, >= loiter_s; onset = span start + loiter_s), grouped into region episodes like the live system. B02-B05 have no human
  label, so their reference is the oracle alerts: that measures how much perception errors change the alerts.
  Match = same rule, time overlap within ±10s, and (a track maps to an episode actor OR same region). One-to-one; extras are duplicates (FP).

## Results
Perception (persons, IoU 0.5):
| variant | precision | recall | MOTA | IDF1 | ID switches | ids | ids per GT person |
|---|---|---|---|---|---|---|---|
| raw ByteTrack | 0.904 | 0.603 | 0.527 | 0.420 | 86 | 71 | 10.4 |
| confirmed (min age 2s) | 0.909 | 0.594 | 0.527 | 0.423 | 59 | 41 | 6.9 |
| confirmed + stitched | 0.909 | 0.594 | 0.529 | **0.490** | **42** | **18** | **4.1** |
Vehicle: P 0.97 / R 0.98 / IDF1 0.975, 0 switches (1 GT vehicle).

- Stitching: IDF1 +0.067 (0.423 -> 0.490), ID switches -29%, ids per person 6.9 -> 4.1. **The links are mostly correct**
  (IDF1 would drop if they joined different people). Gating removes 30 flicker ids at no cost in recall (0.603 -> 0.594).
- Recall 0.60 is the bottleneck, and it's occlusion, not size: all people are 115-157 px tall, but GT #8 (standing next to #7 in the
  talking group) is detected in 19% of frames, #2 in 59%, #3 in 85%. Missed frames break tracks, so this also drives fragmentation.

Alerts:
| rule | reference | alerts | GT episodes | P | R | F1 | mean TTD |
|---|---|---|---|---|---|---|---|
| B01 loitering | human labels | 3 | 3 | 1.00 | 1.00 | 1.00 | +22.3s |
| B01 (oracle: GT tracks) | human labels | 3 | 3 | 1.00 | 1.00 | 1.00 | -0.6s |
| B02 after-hours | oracle | 7 | 2 | 0.29 | 1.00 | 0.44 | +3.8s |
| B03 near vehicle | oracle | 0 | 1 | – | 0.00 | 0.00 | – |
| B04 / B05 | oracle | 0 | 0 | – | – | – | – |
- B01 finds every loitering episode with no false alarms, but **22s late**. With perfect tracks it is on time (-0.6s).
  The delay is fragmentation: each id switch restarts that person's 60s stationary clock.
- B02 over-alerts (7 vs 2): fragments of walking people start new region episodes. Recall is fine.
- B03 missed: the oracle raises it (person #6 next to the parked vehicle, 117-154s), but the live person/vehicle pair timer
  is keyed by track id, so id switches keep resetting the 30s clock.
- Small sample: 3 B01 episodes, 2 B02, 1 B03 in one 5-min clip. The P/R values are coarse; they show where errors come from,
  not statistically stable rates.

Loitering sweep (B01 vs human labels; human GT re-derived for each threshold):
| loiter_s | YOLO P/R/F1 | YOLO TTD | GT-tracks P/R/F1 | GT-tracks TTD |
|---|---|---|---|---|
| 30 | 1.00/1.00/1.00 | 1.4s | 1.00/0.67/0.80 | -0.5s |
| 45 | 1.00/1.00/1.00 | 8.7s | 1.00/0.67/0.80 | -0.5s |
| 60 | 1.00/1.00/1.00 | 22.3s | 1.00/1.00/1.00 | -0.6s |
| 90 | 1.00/1.00/1.00 | 33.4s | 1.00/1.00/1.00 | 32.9s |
| 120 | 1.00/0.50/0.67 | 0.2s | 1.00/0.50/0.67 | 0.0s |
| 150 | 1.00/0.50/0.67 | 0.2s | 1.00/0.50/0.67 | 0.0s |
- No false alarms at any threshold. Recall drops at >= 120s: one labelled episode needs a person to stay stationary for 2
  min, and our stationary test (0.25 x bbox height in 3s) breaks on gesturing. TTD grows with the threshold up to 90s
  because the system needs longer unbroken tracks. 30-45s gives the fastest detection with full recall on YOLO tracks.
- Keeping 60s (the CLAUDE.md default). The sweep supports a lower threshold, but one clip is too little to tune on.

## Next (not done)
- Key the B01 stationary clock and the B03 pair timer by stitched identity / region instead of raw track id (fixes the 22s
  delay and the B03 miss).
- Evaluate on more annotated VIRAT clips (needs downloads + the data agreement), so the rates mean something.

## Identity-keyed B01 clock and B03 timer (Dec 10)
**Change:** online identity linking in `TrackManager._link` (persons only, `online_link: [person]`). When a person track
is confirmed, it's linked to the cheapest track lost just before it appeared, using the **same gates and cost as post-hoc
stitching** (`stitching.link_cost`). The track inherits that `identity`. The log shows `Person #32 continues Person #10 (...)`
instead of a new `entered view`, and the old track's exit says the identity continues. `tracks.online_identity` is stored.
- B01: a relinked track inherits the predecessor's `stationary_since` if the predecessor was standing **and** the new
  track starts within `stationary_carry_max_jump: 0.5` heights of where it stood.
- B03: the person/vehicle timer is keyed by (person identity, vehicle identity), and survives `max_gap_s: 6` without
  being evaluated (rules.yaml). The default for other rules is 0.
- Vehicles aren't linked, so B04 behaviour is unchanged (a test failed when vehicles were linked: a car back at the same spot after
  7s stopped being a "returning candidate").
- Old run configs replay identically (a missing `stationary_carry_max_jump` means unlimited, `online_link` missing means off).

**What went wrong on the way:** the first version carried the stationary clock across any identity link. On VIRAT that
moved person #60's 60s clock (standing at the left until 108s) onto track #179 in the centre after a 7s gap (the identity gate
allows walking 8 heights in 7s). Result: a false B01 at 118s (precision 1.00 -> 0.75). Fix: the jump gate above.
Regression test `test_stationary_clock_not_carried_across_scene`.

**Results** (runs 20261210-140713 -> 20261210-143116, same detections; 24 online links, 41 person tracks -> 17 online identities):
| rule | metric | before | after |
|---|---|---|---|
| B01 vs human labels | P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| B01 vs human labels | mean time-to-detect | **+22.3s** | **-0.4s** (oracle with perfect tracks: -0.6s) |
| B01 sweep 30s / 45s | mean TTD | 1.4s / 8.7s | 1.4s / 1.6s |
| B03 vs oracle | recall | 0 / 1 | 0 / 1 (still missed) |
| B02 vs oracle | P / R | 0.29 / 1.00 | unchanged (not touched) |
- B01 now matches perfect-perception timing. The 22s delay was entirely caused by id fragmentation.
- B03 is still missed, and the reason is different from what I expected. Several people are within 1 body height of the parked car
  between 118 and 150s; one identity is near it for ~26s, another for ~22s, so none reaches 30s. GT person #6 is split across 3-4
  identity chains that **overlap in time** (2-3 people around the car swapping ids while visible together). Sequential linking
  can't repair swaps. Options (not done, change the rule semantics): key B03 by vehicle ("someone has been at this vehicle 30s")
  instead of per person, or add appearance re-identification.
- Tests: 64 pass (8 new in tests/test_identity.py).

## B03 keyed by vehicle (Dec 10)
**Change:** `rules.yaml B03 key_by: vehicle`. For each stationary vehicle, the timer runs while *at least one* person is within
`near_px_frac` x their bbox height of it; it fires after `near_s` continuous seconds, whoever is there. The alert's track is the
vehicle; the message lists the people currently near ("Person(s) within reach of stationary Car #71 (black) continuously for
30s (now: #154, #210, #224, #234), centre"). Episodes are still per region. `key_by: person` (the default for older config
snapshots) keeps the previous per-person code path, so old runs still replay exactly.
Tests: people taking turns at a car fire it; a moving vehicle doesn't; a real absence > lost_after_s resets it; old configs keep per-person semantics.

**Results** (run 20261210-143526, same detections as before; eval 20261210-143639):
| rule | metric | per-person (before) | per-vehicle (after) |
|---|---|---|---|
| B03 vs oracle | alerts / P / R / F1 | 0 / – / 0.00 / 0.00 | 1 / **1.00 / 1.00 / 1.00** |
| B03 | time-to-detect vs oracle | – | +24.0s (live 140.9s vs oracle 116.9s) |
| B01, B02 | all | unchanged | unchanged |

Where the 24s goes (traced frame by frame through the replay):
- Oracle (GT tracks): someone is at the parked car continuously from 86.9s -> fires at 116.9s.
- Live: first person detected near the car at 94.3s (the person getting out is partly hidden by the car, so it starts
  7s late), then a 5.2s stretch (105.7-110.9s) with **nobody detected** near it resets the clock -> continuous from 110.9s -> 140.9s.
- That's perception (occlusion at the car), not rule logic. Possible fix (not done): let the B03 timer tolerate condition-false
  gaps up to `max_gap_s` (6s) the same way it already tolerates unevaluated gaps. It would bridge 105.7-110.9 and fire at ~124s.
- A phantom stationary vehicle #188 (119-127s, a box overlapping the real car) is also "near" people for 7s; it's too short to
  matter here, but it shows a duplicate vehicle box could create its own B03 episode.

### Current scorecard (VIRAT_S_000002, live YOLO pipeline)
| rule | reference | P | R | F1 | TTD |
|---|---|---|---|---|---|
| B01 loitering | human labels (3 ep.) | 1.00 | 1.00 | 1.00 | -0.4s |
| B02 after-hours | oracle (2 ep.) | 0.29 | 1.00 | 0.44 | +3.8s |
| B03 near vehicle | oracle (1 ep.) | 1.00 | 1.00 | 1.00 | +24.0s |
| B04 / B05 | oracle (0 ep.) | – | – | – | – (no false alarms) |

## B03 gap tolerance (Dec 10)
**Change:** new generic rule-timer option `false_gap_s` (rules.yaml). The clock survives its condition being false for up to
that long (it can't fire during the gap). Set only for B03: `false_gap_s: 6.0`. Default 0 elsewhere and for old config
snapshots, so old runs replay unchanged.
- Caveat: a lost track already counts at its last position for `lost_after_s` (6s), so for B03 an absence of up to
  ~12s can be bridged; longer absences reset. Tests: 4s step-away bridged, the same scenario with `false_gap_s: 0` resets,
  15s absence resets.

**Results** (run 20261210-144226, eval 20261210-144336):
| rule | metric | before | after |
|---|---|---|---|
| B03 vs oracle | P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| B03 | alert time / TTD vs oracle (116.9s) | 140.9s / +24.0s | **124.3s / +7.4s** |
| B01, B02, B04, B05 | all | unchanged | unchanged (no new false alarms) |
- The 5.2s detection gap (105.7-110.9s) is now bridged; the clock runs from 94.3s. The remaining 7.4s is the late first
  detection of the person stepping out of the car (94.3s live vs 86.9s in GT; the car hides them).

### Current scorecard (VIRAT_S_000002, live YOLO pipeline, run 20261210-144226)
| rule | reference | P | R | F1 | TTD |
|---|---|---|---|---|---|
| B01 loitering | human labels (3 ep.) | 1.00 | 1.00 | 1.00 | -0.4s |
| B02 after-hours | oracle (2 ep.) | 0.29 | 1.00 | 0.44 | +3.8s |
| B03 near vehicle | oracle (1 ep.) | 1.00 | 1.00 | 1.00 | +7.4s |
| B04 / B05 | oracle (0 ep.) | – | – | – | no false alarms |
Tests: 70 pass.

## Phase 3: dashboard + deploy prep (Dec 10)
**Pipeline additions (behaviour unchanged):**
- `alert_updates` table: each alert's `new` / `update` / `close` step, so the dashboard can show an episode timeline
  while the `alerts` row keeps the episode's latest state.
- `--progress-file`: stage + frames done/total + fps + detections/events/alerts, rewritten atomically (`pipeline/progress.py`).
- `--telemetry-csv`: validated uploaded telemetry (`ts,battery_pct,signal_pct[,temp_c]`) replaces the simulator.
  `status` is always derived from the T01/T02 thresholds.
- `thumb_every_n` 25 → 3: a thumbnail every 0.6s (597 for VIRAT_S_000002, 19 MB). It feeds the synced replay player.
- Demo re-run: **20261210-151453_VIRAT_S_000002**, eval 20261210-151707. Same 12 alerts and identical metrics to run
  144226 (B01 1/1/1, B02 0.29/1/0.44, B03 1/1/1 TTD +7.4s); 61 alert-history rows.

**Dashboard decisions:**
- One app, two modes, shared pages. `service/` is the app layer (runs, jobs, uploads, analyst); `streamlit_app.py` has no pipeline logic.
- Demo run selection verifies run.json status, the db's core tables, frame count and the video name, and excludes partial and
  upload runs. No hard-coded run id: `pinned_run_id` is optional and is also verified.
- NOTE: the replay player shows stored thumbnails at the replay clock rather than the original video. It is truly
  synchronised with the feed and the alerts, and the 640 MB VIRAT video is neither streamed nor redistributed. The browser's
  native player is shown only for uploads and is labelled "not synchronised".
- Episodes still open when the footage ends get a `close` from `rules.finish()`; the dashboard reports them as
  "active at end of footage", not as resolved (found while testing: 4 of 11 "closed" were really open).
- The feed shows the post-hoc *stitched id*, while log messages carry the online identity; the label says "stitched id"
  so the two numbers aren't confused.
- Uploads: bytes are checked (`ftyp`), then ffprobe if present, else OpenCV (must decode a frame). Limits are in
  `config/app.yaml`. Jobs run as a subprocess with an explicit run id. An O_EXCL lock file allows one active job; extra
  jobs wait as *queued* and are started by `pump()` on the next page refresh. A dead worker is detected from its pid.
- AI analyst: allowlist of 9 read-only tool functions (Gemini function calling), never raw SQL. The connection is mode=ro +
  query_only. With no API key, or on a provider error, a deterministic summary and keyword-routed offline analyst are used.
  The summary is cached in `<run>/ai/summary.json`.
- Tests (`tests/test_dashboard.py`, 16) cover the app loading with the YOLO constructor patched to fail; demo run
  selection; the replay clock; chronological logs; alert→evidence links; frame queries; read-only AI access; per-run
  summaries; LLM fallback; video and telemetry validation; two real background jobs (isolation, queueing, progress,
  CSV telemetry → T01); dead-worker detection; cleanup. **86 tests pass.**
- Manual browser check: demo replay at 1×/8×, pause, scrub, alert cards and frame dialog, Frame Explorer presets, analyst
  questions, evaluation page, upload job progress → results, refresh recovery via `?job=`.

**Open items:** the deployment itself (needs the user's account; VIRAT frame redistribution is the user's call);
the Gemini path is untested against the live API (no key here). Its failure path is tested.
- Demo exported to `demo_runs/` (user approved, Dec 10): 20261210-151453_VIRAT_S_000002 (19.2 MB) and
  20261210-140701_VIRAT_S_000200… (0.9 MB). No videos, no absolute paths. Verified that the app loads its demo from
  `demo_runs/` alone. Pinned streamlit 1.68.0 / google-genai 3.9.0 / ultralytics 8.4.231; replaced the deprecated
  `use_container_width` with `width="stretch"`.
- Gemini bugs found on the deployed app (Dec 10): questions fell back with `TypeError`. (1) The SDK deep-copies its
  config, and the tools were bound methods, so it tried to copy the RunData sqlite connection ("cannot pickle"). Fixed by
  passing plain wrapper functions with the same name/signature/docstring. (2) `self._client().models.generate_content`
  let the temporary client be garbage-collected and closed before the request; the summary path had the same bug. Fixed
  by holding the client in a variable. Two regression tests fail on the old code. 88 tests pass.
- Scenario switch crash (Dec 10): the VIRAT_S_000200 demo run predates `tracks.online_identity`, so the feed query
  failed ("no such column"). RunData now reads only the columns a run's db actually has; all 11 runs on disk were
  checked through every query and analyst question.
- Gemini, second pass: replaced the SDK's automatic function calling (its schemas are generated from type hints,
  e.g. `items: {}` for list results) with explicit FunctionDeclarations and our own loop. Only allowlisted names and
  declared parameters ever run, and tool errors go back to the model as data. Errors now show Google's actual message,
  and the AI Analyst page has a "Test Gemini connection" button. 90 tests pass. Not yet verified against the live API
  (no key here).
- Live Gemini error from the deployed app: `404 NOT_FOUND: models/gemini-2.5-flash is no longer available to new users`.
  Switched to `gemini-3.5-flash-lite` (the replacement Google named) and added `llm.fallback_models`: a NOT_FOUND
  moves on to the next model, which is then remembered for the rest of the session. 91 tests pass.
- Upload jobs failed on Streamlit Cloud: `ModuleNotFoundError: No module named 'lap'`. ByteTrack needs `lap`, which
  ultralytics only auto-installs at runtime (worked locally, not on the cloud). Pinned `lap==0.5.14`. Verified in a
  fresh venv built only from requirements.txt with YOLO_AUTOINSTALL=False: full pipeline on an MPEG-4 clip + 91 tests pass.

## Dashboard redesign: light theme, plain language (Dec 10)
- Theme: light "intelligence console" (white surfaces, GitHub greys and borders, olive accent, monospace labels).
  Top nav is plain text; no emoji anywhere.
- Bug: the page title was hidden under Streamlit's fixed top bar (most visible after picking "Analyse your own video"
  in the sidebar). Cause: my CSS set `.block-container` top padding to 1.2rem, below the header height. Now 4.6rem.
- The duplicate "Analyse your video" top-bar entry is gone. In demo mode the upload page stays registered but hidden, so
  `/upload?job=...` links still resolve. Switching the sidebar source jumps to that source's main page.
- Internal rule codes (B01, T02, ...) are never shown. `service.runs.plain_rules` maps them to names for summaries and
  chat answers, including cached ones; Gemini is also told to use names. Tool-call traces under answers were removed.
- Evaluation page: four before → after cards (alerts 55 → 12, IDs for 7 people 71 → 18, loitering 22 s late → on time,
  person at the parked car missed → found), a five-number scorecard and the known weak spots. The full tables are in
  one folded expander. Before-values live in config/eval_history.yaml (earlier runs, see above).
- Demo videos are shown as "Footage 1" / "Footage 2" (`demo.labels` in config/app.yaml). File names and run ids stay
  internal; AI text that quotes the file name is rewritten to the display name.
