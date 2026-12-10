"""Frame generator: yields (frame_idx, video_ts_sec, sim_sec, frame)."""
import cv2


def parse_clock(s):
    p = [int(x) for x in s.split(":")] + [0, 0]
    return p[0] * 3600 + p[1] * 60 + p[2]


def fmt_clock(sec):
    sec = int(sec) % 86400
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def frames(path, sample_fps, sim_start="00:00:00", max_seconds=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(fps / sample_fps))  # NOTE: stride on native frames == vid_stride
    start = parse_clock(sim_start)
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % stride == 0:
                ts = idx / fps
                if max_seconds is not None and ts > max_seconds:
                    break
                ok, frame = cap.retrieve()
                if ok:
                    yield idx, ts, start + ts, frame
            idx += 1
    finally:
        cap.release()
