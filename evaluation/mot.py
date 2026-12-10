"""Detection + multi-object tracking metrics, implemented from the standard definitions (no external MOT library).

CLEAR MOT (Bernardin & Stiefelhagen 2008): per frame, GT<->prediction matches from the previous frame are kept if
IoU >= thr, the rest are assigned by Hungarian on (1 - IoU) with IoU >= thr. IDSW = a GT matched to a different
prediction id than the one it was last matched to. MOTA = 1 - (FN + FP + IDSW) / #GT.
IDF1 (Ristani et al. 2016): one global one-to-one GT-id <-> pred-id assignment maximising the number of frames in which
the pair overlaps with IoU >= thr. IDTP = that total; IDF1 = 2 IDTP / (#GT dets + #pred dets).
Predictions not matched to GT and lying mostly inside an ignore box are dropped before counting (not FP).
"""
from collections import Counter, defaultdict

from evaluation.assign import hungarian, max_weight


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ioa(a, b):
    """Fraction of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def _safe(n, d):
    return n / d if d else 0.0


def evaluate(frames, thr=0.5, ignore_ioa=0.5, min_match_frames=3):
    """frames: iterable of (frame_idx, gts [(gid, box)], preds [(pid, box)], ignore_boxes [box]).
    Returns (metrics dict, per-pred-id GT mapping {pid: gid}, per-GT list of matched pred ids)."""
    last_pid, prev = {}, {}
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    n_gt = n_pred = 0
    gt_frames, gt_matched = Counter(), Counter()
    pair = Counter()                 # (gid, pid) -> frames overlapping with IoU >= thr (for IDF1)
    pred_ids_per_gt = defaultdict(list)
    all_pids = set()
    for _, gts, preds, ign in frames:
        gbox, pbox = dict(gts), dict(preds)
        cur = {}
        for g, p in prev.items():    # continuity first
            if g in gbox and p in pbox and iou(gbox[g], pbox[p]) >= thr:
                cur[g] = p
        rg = [g for g in gbox if g not in cur]
        rp = [p for p in pbox if p not in cur.values()]
        if rg and rp:
            cost = [[1 - iou(gbox[g], pbox[p]) for p in rp] for g in rg]
            for i, j in hungarian(cost):
                if 1 - cost[i][j] >= thr:
                    cur[rg[i]] = rp[j]
        matched_p = set(cur.values())
        ignored = {p for p in pbox if p not in matched_p and any(ioa(pbox[p], b) >= ignore_ioa for b in ign)}
        live = {p: b for p, b in pbox.items() if p not in ignored}
        all_pids |= set(live)
        for g, p in cur.items():
            if g in last_pid and last_pid[g] != p:
                idsw += 1
            last_pid[g] = p
            iou_sum += iou(gbox[g], pbox[p])
            gt_matched[g] += 1
            if not pred_ids_per_gt[g] or pred_ids_per_gt[g][-1] != p:
                pred_ids_per_gt[g].append(p)
        for g in gbox:
            gt_frames[g] += 1
            for p, b in live.items():
                if iou(gbox[g], b) >= thr:
                    pair[(g, p)] += 1
        tp += len(cur)
        fn += len(gbox) - len(cur)
        fp += len(live) - len(cur)
        n_gt += len(gbox)
        n_pred += len(live)
        prev = cur
    gids = sorted(gt_frames)
    pids = sorted({p for _, p in pair})
    w = [[pair[(g, p)] for p in pids] for g in gids]
    idtp = sum(w[i][j] for i, j in max_weight(w))
    mapping = {}
    for p in pids:
        g, c = max(((g, pair[(g, p)]) for g in gids), key=lambda x: x[1])
        if c >= min_match_frames:
            mapping[p] = g
    ratios = {g: gt_matched[g] / gt_frames[g] for g in gids}
    m = dict(
        gt_dets=n_gt, pred_dets=n_pred, tp=tp, fp=fp, fn=fn, idsw=idsw,
        precision=_safe(tp, tp + fp), recall=_safe(tp, n_gt), f1=_safe(2 * tp, 2 * tp + fp + fn),
        mota=1 - _safe(fn + fp + idsw, n_gt), motp_iou=_safe(iou_sum, tp),
        idtp=idtp, idfp=n_pred - idtp, idfn=n_gt - idtp,
        idp=_safe(idtp, n_pred), idr=_safe(idtp, n_gt), idf1=_safe(2 * idtp, n_gt + n_pred),
        gt_ids=len(gids), pred_ids=len(all_pids),
        mostly_tracked=sum(r >= 0.8 for r in ratios.values()), mostly_lost=sum(r <= 0.2 for r in ratios.values()),
        pred_ids_per_gt=round(_safe(sum(len(set(v)) for v in pred_ids_per_gt.values()), len(gids)), 2))
    return m, mapping, {g: list(dict.fromkeys(v)) for g, v in pred_ids_per_gt.items()}
