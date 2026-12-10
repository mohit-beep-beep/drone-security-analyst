"""YOLO11n + ByteTrack wrapper -> list[Detection]."""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Detection:
    track_id: int
    class_name: str
    conf: float
    bbox: Tuple[float, float, float, float]
    color: Optional[str] = None
    region: Optional[str] = None

    @property
    def cx(self): return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self): return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def h(self): return max(1.0, self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, cfg):
        from ultralytics import YOLO  # imported lazily so tests need no YOLO
        self.model = YOLO(cfg["model"])
        self.names = {int(k): v for k, v in cfg["classes"].items()}
        self.cfg = cfg

    def __call__(self, frame):
        r = self.model.track(frame, persist=True, tracker=self.cfg["tracker"], conf=self.cfg["conf"],
                             imgsz=self.cfg.get("imgsz", 640), classes=list(self.names), verbose=False)[0]
        out = []
        if r.boxes is None or r.boxes.id is None:  # NOTE: untracked boxes are ignored
            return out
        for b, tid, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
            out.append(Detection(tid, self.names[k], c, tuple(b)))
        return out
