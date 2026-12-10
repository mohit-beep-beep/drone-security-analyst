"""Server-side validation of uploaded videos / telemetry, temporary storage and expiry cleanup.

Nothing here trusts the file name or the browser's MIME type: the bytes are checked (MP4 'ftyp' box), then the
stream is probed with ffprobe when it is installed, else with OpenCV (which must also decode a frame).
"""
import json
import os
import re
import shutil
import subprocess
import time
import uuid

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
TERMINAL = {"completed", "failed", "rejected"}


def safe_stem(filename, maxlen=40):
    stem = os.path.splitext(os.path.basename(filename or "upload"))[0]
    return (_SAFE.sub("-", stem).strip("-.") or "upload")[:maxlen]


def _ffprobe(path):
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(error=f"ffprobe failed: {e}")
    if out.returncode != 0:
        return dict(error=(out.stderr.strip() or "ffprobe could not read the file")[:300])
    data = json.loads(out.stdout or "{}")
    vs = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        return dict(error="no video stream found")
    v = vs[0]
    dur = v.get("duration") or data.get("format", {}).get("duration")
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return dict(probe="ffprobe", codec=(v.get("codec_name") or "").lower(), width=int(v.get("width") or 0),
                height=int(v.get("height") or 0), duration_s=float(dur) if dur else None, fps=round(fps, 3))


def _opencv_probe(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return dict(error="the file could not be opened as a video")
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ").lower()
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        if not ok or frame is None:
            return dict(error="no frame could be decoded (corrupted file or unsupported codec)")
        return dict(probe="opencv", codec=codec, width=w, height=h, fps=round(fps, 3),
                    duration_s=round(n / fps, 2) if fps > 0 and n > 0 else None)
    finally:
        cap.release()


def validate_video(path, limits):
    """Returns (info, errors). errors == [] means the video may be analysed."""
    errors, info = [], dict(path=path)
    if not os.path.isfile(path):
        return info, ["file not found"]
    size = os.path.getsize(path)
    info["size_mb"] = round(size / 1e6, 2)
    if size == 0:
        return info, ["the file is empty"]
    if size > limits["max_mb"] * 1e6:
        return info, [f"file is {info['size_mb']} MB; the limit is {limits['max_mb']} MB"]
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12 or head[4:8] != b"ftyp":
        return info, ["not an MP4 file (no 'ftyp' header): only .mp4 videos are accepted"]
    p = _ffprobe(path)
    if p is None or p.get("error"):
        if p and p.get("error"):
            return dict(info, probe="ffprobe"), [f"invalid or corrupted video: {p['error']}"]
        p = _opencv_probe(path)
        if p.get("error"):
            return dict(info, probe="opencv"), [f"invalid or corrupted video: {p['error']}"]
    info.update(p)
    allowed = [c.lower() for c in limits.get("allowed_codecs", [])]
    if allowed and info["codec"] not in allowed:
        errors.append(f"unsupported video codec '{info['codec'] or 'unknown'}' (allowed: {', '.join(allowed)})")
    if not info.get("duration_s"):
        errors.append("could not determine the video duration (corrupted or streaming-only file)")
    elif info["duration_s"] > limits["max_seconds"]:
        errors.append(f"video is {info['duration_s']:.1f}s long; the limit is {limits['max_seconds']}s")
    long_, short = max(info["width"], info["height"]), min(info["width"], info["height"])
    if not info["width"] or not info["height"]:
        errors.append("could not read the video resolution")
    elif long_ > max(limits["max_width"], limits["max_height"]) or short > min(limits["max_width"], limits["max_height"]):
        errors.append(f"resolution {info['width']}x{info['height']} exceeds {limits['max_width']}x{limits['max_height']}")
    return info, errors


def new_job_dir(uploads_dir):
    job_id = uuid.uuid4().hex[:12]
    d = os.path.join(uploads_dir, job_id)
    os.makedirs(d)  # NOTE: exist_ok=False, a job folder is never shared
    return job_id, d


def cleanup_expired(uploads_dir, retention_hours, now=None, keep=()):
    """Delete job folders (uploaded video, telemetry, job state) older than the retention period.
    Folders of jobs still running are kept. Analysis outputs in data/runs/<run_id>/ are not touched."""
    now, removed = now or time.time(), []
    if not os.path.isdir(uploads_dir):
        return removed
    for name in os.listdir(uploads_dir):
        d = os.path.join(uploads_dir, name)
        if not os.path.isdir(d) or name in keep:
            continue
        try:
            with open(os.path.join(d, "progress.json")) as f:
                stage = json.load(f).get("stage")
        except (OSError, ValueError):
            stage = None
        age_h = (now - os.path.getmtime(d)) / 3600
        if age_h < retention_hours:
            continue
        if stage and stage not in TERMINAL and stage != "pipeline_done":
            if age_h < retention_hours * 2:  # NOTE: a job stuck for 2x retention is treated as abandoned
                continue
        shutil.rmtree(d, ignore_errors=True)
        removed.append(name)
    return removed
