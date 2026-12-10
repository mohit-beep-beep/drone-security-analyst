import json
import yaml
from collections import Counter
from pipeline.stitching import stitch, make_tracklet, stitch_db, color_similarity
from tests.conftest import run, person

C = yaml.safe_load(open("config/settings.yaml"))["stitching"]


def tl(tid, start, end, x0=900, x1=None, h=200, cls="person", color="blue", y=540):
    """Tracklet from a straight line x0 -> x1 at 5 fps."""
    x1 = x0 if x1 is None else x1
    n = max(2, int((end - start) * 5) + 1)
    dets = [(start + (end - start) * i / (n - 1), x0 + (x1 - x0) * i / (n - 1), y, h, color) for i in range(n)]
    return make_tracklet(tid, cls, dets)


def test_links_id_switch():
    ident, links = stitch([tl(1, 0, 10), tl(2, 11, 20, x0=950)], C)
    assert ident[2] == 1 and len(links) == 1


def test_chain_shares_identity():
    ident, _ = stitch([tl(1, 0, 10), tl(2, 11, 20), tl(3, 21, 30)], C)
    assert ident[1] == ident[2] == ident[3] == 1


def test_class_gate():
    assert stitch([tl(1, 0, 10), tl(2, 11, 20, cls="car")], C)[0][2] == 2


def test_distance_gate_scales_with_gap():
    # 1s gap: allowed 2 heights = 400px. 1000px jump is rejected, 300px accepted
    assert stitch([tl(1, 0, 10), tl(2, 11, 20, x0=1900)], C)[0][2] == 2
    assert stitch([tl(1, 0, 10), tl(2, 11, 20, x0=1200)], C)[0][2] == 1


def test_size_gate():
    assert stitch([tl(1, 0, 10, h=200), tl(2, 11, 20, h=400)], C)[0][2] == 2


def test_colour_gate():
    assert stitch([tl(1, 0, 10, color="red"), tl(2, 11, 20, color="blue")], C)[0][2] == 2
    assert color_similarity(Counter(blue=3), Counter()) is None  # missing colour: gate skipped
    assert stitch([tl(1, 0, 10, color=None), tl(2, 11, 20)], C)[0][2] == 1


def test_gap_gate():
    assert stitch([tl(1, 0, 10), tl(2, 30, 40)], C)[0][2] == 2


def test_coexisting_tracks_not_linked():
    # two people side by side for the same 10 s must never be merged
    assert stitch([tl(1, 0, 10), tl(2, 1, 10, x0=1000)], C)[0][2] == 2


def test_one_to_one_prefers_cheapest():
    ident, links = stitch([tl(1, 0, 10), tl(2, 11, 20, x0=910), tl(3, 11, 20, x0=1150)], C)
    assert ident[2] == 1 and ident[3] == 3 and len(links) == 1


def test_stitch_db_roundtrip(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 40, lambda ts: [person(tid=7)] if ts < 20 else ([person(tid=8, x=980)] if ts > 21 else []))
    p.finish()
    ident, links = stitch_db(p.con, C)
    rows = dict(p.con.execute("select track_id, stitched_id from tracks").fetchall())
    assert rows == {7: 7, 8: 7}
    assert p.con.execute("select count(*) from track_links").fetchone()[0] == 1
