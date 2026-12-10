import itertools, json, os, random
import pytest
import yaml
from evaluation.assign import hungarian, max_weight
from evaluation import mot, events as ev
from evaluation.gt_virat import load_activities, load_geom, load_types
from pipeline.run_context import list_runs

B = lambda x, y=100, w=40, h=100: (x, y, x + w, y + h)


def test_hungarian_matches_bruteforce():
    rng = random.Random(0)
    for n, m in [(3, 3), (3, 5), (5, 3), (4, 6)]:
        c = [[rng.random() for _ in range(m)] for _ in range(n)]
        got = sum(c[i][j] for i, j in hungarian(c))
        if n <= m:
            best = min(sum(c[i][p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
        else:
            best = min(sum(c[p[j]][j] for j in range(m)) for p in itertools.permutations(range(n), m))
        assert abs(got - best) < 1e-9


def test_max_weight_drops_zero_pairs():
    assert max_weight([[5, 0], [0, 0]]) == [(0, 0)]


def _frames(n, preds_fn, gts=((1, 100),), ign=()):
    return [(f, [(g, B(x)) for g, x in gts], preds_fn(f), list(ign)) for f in range(n)]


def test_perfect_tracking():
    m, mapping, _ = mot.evaluate(_frames(10, lambda f: [(7, B(100))]))
    assert m["mota"] == 1 and m["idf1"] == 1 and m["idsw"] == 0 and mapping == {7: 1}


def test_id_switch_counted_and_idf1_halved():
    m, _, per_gt = mot.evaluate(_frames(10, lambda f: [(7 if f < 5 else 8, B(100))]))
    assert m["idsw"] == 1 and m["idf1"] == pytest.approx(0.5) and per_gt[1] == [7, 8]
    assert m["pred_ids_per_gt"] == 2


def test_misses_and_false_positives():
    m, _, _ = mot.evaluate(_frames(10, lambda f: [(7, B(100))] if f % 2 else [(9, B(900))]))
    assert m["fn"] == 5 and m["fp"] == 5 and m["recall"] == 0.5 and m["precision"] == 0.5


def test_prediction_inside_ignore_box_is_not_fp():
    m, _, _ = mot.evaluate(_frames(4, lambda f: [(7, B(100)), (9, B(905, w=30, h=90))], ign=[B(900)]))
    assert m["fp"] == 0 and m["tp"] == 4


def test_low_iou_is_not_a_match():
    m, _, _ = mot.evaluate(_frames(3, lambda f: [(7, B(130))]))  # IoU 0.4 < 0.5
    assert m["tp"] == 0 and m["fp"] == 3 and m["fn"] == 3


def test_merge_spans():
    assert ev.merge_spans([(10, 20), (0, 5), (22, 30)], gap=2) == [(0, 5), (10, 30)]


def _ep(rule="B01", s=100, e=200, region="left", actors=(2,)):
    return dict(rule=rule, start_s=s, end_s=e, region=region, actors=set(actors))


def _al(s, e=None, region="left", tracks=(50,), rule="B01", aid=1):
    return dict(alert_id=aid, rule=rule, start_s=s, end_s=e if e is not None else s, region=region, tracks=set(tracks))


def test_match_tp_fp_duplicate_fn():
    eps = [_ep(), _ep(s=400, e=500, region="right", actors=(3,))]
    alerts = [_al(110, aid=1), _al(150, aid=2), _al(900, aid=3)]
    m = ev.match(alerts, eps, tol_s=10, track_to_gt={50: 2})
    assert (m["tp"], m["fp"], m["fn"], m["duplicates"]) == (1, 2, 1, 1)
    assert m["precision"] == pytest.approx(1 / 3) and m["recall"] == 0.5 and m["mean_ttd_s"] == 10


def test_match_needs_actor_or_region():
    eps = [_ep(region="left", actors=(2,))]
    assert ev.match([_al(120, region="right", tracks=(50,))], eps, 10, {50: 9})["tp"] == 0
    assert ev.match([_al(120, region="right", tracks=(50,))], eps, 10, {50: 2})["tp"] == 1
    assert ev.match([_al(120, region="left", tracks=(50,))], eps, 10, {})["tp"] == 1


def test_match_time_tolerance_and_empty_cases():
    assert ev.match([_al(85)], [_ep()], tol_s=10, track_to_gt={50: 2})["tp"] == 0  # 15 s early
    assert ev.match([], [_ep()], 10)["f1"] == 0.0
    assert ev.match([], [], 10)["f1"] is None


def test_virat_parsers(tmp_path):
    (tmp_path / "x.types.yml").write_text('- { meta: "x"}\n- { types: { id1: 2 , cset3: { Person: 1.0 } } }\n')
    (tmp_path / "x.geom.yml").write_text(
        '- { geom: { id1: 2, id0: 0, ts0: 7, ts1: 0.2, g0: 10 20 30 40 , src: truth, occlusion: partially, } }\n')
    (tmp_path / "x.act.yml").write_text(
        '- { act: { act2: { Talking: 1.0 } , id2: 3, timespan: [{tsr0: [5, 9]}], src: truth, actors: '
        '[{ id1: 2, timespan: [{tsr0: [5, 9]}]} , { id1: 4, timespan: [{tsr0: [6, 8]}]} ,  ]} }\n')
    assert load_types(tmp_path / "x.types.yml") == {2: "Person"}
    assert load_geom(tmp_path / "x.geom.yml") == {7: [(2, (10.0, 20.0, 30.0, 40.0))]}
    (a,) = load_activities(tmp_path / "x.act.yml")
    assert a["name"] == "Talking" and a["actors"] == [(2, 5, 9), (4, 6, 8)]


RUNS = [r for r in list_runs("data/runs") if r["status"] == "completed" and r["has_annotations"] == "True"
        and not r["max_seconds"]] if os.path.isdir("data/runs") else []


@pytest.mark.skipif(not RUNS, reason="no full annotated run in data/runs")
def test_replay_reproduces_live_alerts():
    """Replaying a run's tracks.csv through the rules must give the same alerts as the live run (no images needed)."""
    import sqlite3
    from evaluation import replay
    run_dir = os.path.join("data/runs", RUNS[-1]["run_id"])
    s = yaml.safe_load(open(os.path.join(run_dir, "config", "settings.yaml")))
    r = yaml.safe_load(open(os.path.join(run_dir, "config", "rules.yaml")))
    con = sqlite3.connect(f"file:{os.path.abspath(os.path.join(run_dir, 'security.db'))}?mode=ro", uri=True)
    frames = [(fi, ts) for fi, ts in con.execute("select frame_idx, video_ts from frames order by frame_idx")]
    rep = replay.replay(replay.frames_from_csv(os.path.join(run_dir, "tracks.csv"), frames), s, r)
    q = "select rule_id, region, round(video_ts, 2), track_ids from alerts where rule_id in ('B01','B02','B03','B05') order by 3, 1"
    assert [tuple(x) for x in con.execute(q)] == [tuple(x) for x in rep.execute(q)]
