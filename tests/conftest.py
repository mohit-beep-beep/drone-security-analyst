import os, sys, yaml, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from db import store
from pipeline.detector import Detection
from pipeline.run_pipeline import Pipeline


@pytest.fixture
def cfg():
    return yaml.safe_load(open("config/settings.yaml")), yaml.safe_load(open("config/rules.yaml"))


@pytest.fixture
def make_pipe(cfg, tmp_path):
    def _make(start="14:00:00"):
        s, r = dict(cfg[0]), cfg[1]
        s["sim_start_time"], s["frames_dir"] = start, str(tmp_path / "f")
        s["telemetry"] = dict(s["telemetry"], dip_prob=0.0)
        return Pipeline(s, r, store.connect(":memory:"), console=False, frame_size=(1920, 1080))
    return _make


def run(pipe, seconds, dets_fn, fps=5, quality=(120.0, 300.0)):
    """Drive the pipeline with synthetic detections: dets_fn(ts) -> list[Detection]."""
    for i in range(int(seconds * fps)):
        ts = i / fps
        pipe.step(i, ts, dets_fn(ts), quality=quality)


def person(tid=7, x=960, y=540, h=200):
    return Detection(tid, "person", 0.9, (x - 40, y - h / 2, x + 40, y + h / 2))


def car(tid=3, x=400, y=700, color="white"):
    return Detection(tid, "car", 0.9, (x - 150, y - 80, x + 150, y + 80), color=color)


def alerts(pipe, rule=None):
    return [a for a in store.q_alerts(pipe.con) if rule is None or a["rule_id"] == rule]
