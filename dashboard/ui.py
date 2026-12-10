"""Shared dashboard components (both modes use these): styling, frame rendering, feed items, alert cards."""
import html
import json

import cv2
import numpy as np
import streamlit as st

from service.analyst import vtime
from service.runs import VEHICLES

CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: .2px;}
.banner {border:1px solid #2A3644; background:#101820; color:#9FB3C8; padding:.45rem .8rem; border-radius:6px;
         font-size:.82rem; letter-spacing:.08em; font-weight:600; margin-bottom:.6rem;}
.banner b {color:#E8EEF5;}
.kpi {border:1px solid #1F2933; border-radius:8px; padding:.55rem .75rem; background:#0F151C; height:100%;}
.kpi .l {color:#7D8B99; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi .v {color:#E8EEF5; font-size:1.35rem; font-weight:600; line-height:1.4;}
.kpi .s {color:#7D8B99; font-size:.75rem;}
.feed {font-size:.86rem;}
.fi {border-left:3px solid #2A3644; padding:.35rem .6rem; margin:.25rem 0; background:#0F151C; border-radius:0 6px 6px 0;}
.fi .t {color:#7D8B99; font-family:ui-monospace,Menlo,monospace; font-size:.78rem; margin-right:.4rem;}
.fi .ty {color:#7D8B99; font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; margin-right:.35rem;}
.fi.group {border-left-color:#4FA3FF;}
.fi.vehicle {border-left-color:#B48EF0;}
.fi.telemetry {border-left-color:#5C6B7A;}
.fi.alert-high {border-left-color:#F05252; background:#1D1214;}
.fi.alert-medium {border-left-color:#F2A93B; background:#1C1710;}
.fi.alert-update {border-left-color:#5C6B7A; background:#0F151C; color:#9FB0C0;}
.fi.alert-close {border-left-color:#3D8B6A; color:#9FB0C0;}
.sev {display:inline-block; padding:0 .4rem; border-radius:4px; font-size:.7rem; font-weight:700; letter-spacing:.05em;}
.sev.high {background:#3A1518; color:#FF8A8A; border:1px solid #6B2228;}
.sev.medium {background:#33260F; color:#F7C26B; border:1px solid #5E4616;}
.sev.info {background:#14202C; color:#8FB8DE; border:1px solid #23384D;}
.sev.closed {background:#10241B; color:#7FD1A8; border:1px solid #1F4A36;}
.muted {color:#7D8B99; font-size:.8rem;}
.live {color:#F05252; font-weight:700; font-size:.75rem; letter-spacing:.1em;}
div[data-testid="stExpander"] details {border-color:#1F2933;}
</style>
"""

PERSON_BGR, VEHICLE_BGR, HILITE_BGR = (255, 200, 80), (240, 140, 180), (80, 80, 255)


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def banner(text, sub=""):
    st.markdown(f'<div class="banner"><b>{html.escape(text)}</b>{"  ·  " + html.escape(sub) if sub else ""}</div>',
                unsafe_allow_html=True)


def kpis(items, cols=None):
    cols = st.columns(cols or len(items))
    for c, (label, value, sub) in zip(cols, items):
        c.markdown(f'<div class="kpi"><div class="l">{html.escape(label)}</div><div class="v">{html.escape(str(value))}'
                   f'</div><div class="s">{html.escape(sub or "")}</div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=600)
def render_frame(run_dir, frame_id, highlight=(), _rd=None):
    """Thumbnail with detection boxes drawn from the frame index (None if no image is stored)."""
    rd = _rd
    f = rd.frame(frame_id)
    if not f:
        return None
    p = rd.thumb_abspath(f["thumb_path"])
    if not p:
        return None
    img = cv2.imread(p)
    if img is None:
        return None
    sx, sy = img.shape[1] / rd.frame_w, img.shape[0] / rd.frame_h
    for d in f["detections"]:
        x1, y1, x2, y2 = int(d["x1"] * sx), int(d["y1"] * sy), int(d["x2"] * sx), int(d["y2"] * sy)
        hot = d["track_id"] in highlight
        col = HILITE_BGR if hot else (PERSON_BGR if d["class_name"] == "person" else VEHICLE_BGR)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if hot else 1)
        lab = f"{'P' if d['class_name'] == 'person' else d['class_name'][:3]} #{d['track_id']}"
        cv2.putText(img, lab, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def frame_caption(rd, f):
    return f"frame {f['frame_id']} · video {vtime(f['video_ts'])} · {f['sim_time']}"


def feed_html(items, limit=40, newest_first=True):
    rows = list(items)[-limit:]
    if newest_first:
        rows = rows[::-1]
    out = []
    for i in rows:
        t = f'<span class="t">{html.escape(i.get("sim_time") or "")} · {vtime(i["video_ts"])}</span>'
        if i["kind"] == "event":
            cls = ("group" if i.get("class_name") == "group" else "telemetry" if i["event_type"] == "telemetry"
                   else "vehicle" if i.get("class_name") in VEHICLES else "")
            ident = (f' <span class="muted">stitched id #{i["identity"]}</span>'
                     if i.get("identity") and i["identity"] != i.get("track_id") else "")
            out.append(f'<div class="fi {cls}">{t}<span class="ty">{html.escape(i["event_type"].replace("_", " "))}'
                       f'</span>{html.escape(i["message"])}{ident}</div>')
        elif i["kind"] == "alert_new":
            out.append(f'<div class="fi alert-{i["severity"]}">{t}<span class="sev {i["severity"]}">'
                       f'{i["severity"].upper()}</span> <b>{i["rule_id"]} {html.escape(i["title"])}</b> · alert '
                       f'#{i["alert_id"]}<br>{html.escape(i["message"])}. <span class="muted">Evidence: frames '
                       f'{", ".join(map(str, i["evidence"][:6]))}</span></div>')
        elif i["kind"] == "alert_update":
            out.append(f'<div class="fi alert-update">{t}↻ alert #{i["alert_id"]} {i["rule_id"]} updated: same '
                       f'episode, now {len(i["track_list"])} track id(s) ({html.escape(i.get("region") or "")})</div>')
        elif i["kind"] == "alert_close":
            out.append(f'<div class="fi alert-close">{t}✓ alert #{i["alert_id"]} {i["rule_id"]} episode closed '
                       f'(condition no longer observed)</div>')
        elif i["kind"] == "alert_end":
            out.append(f'<div class="fi alert-update">{t}■ alert #{i["alert_id"]} {i["rule_id"]} still active when '
                       f'the footage ended</div>')
    return '<div class="feed">' + "".join(out) + "</div>" if out else '<div class="muted">No activity yet.</div>'


def sev_badge(sev):
    return f'<span class="sev {html.escape(sev)}">{html.escape(sev.upper())}</span>'


def show_frame_detail(rd, frame_id, highlight=()):
    f = rd.frame(frame_id)
    if not f:
        st.warning(f"Frame {frame_id} is not in this run's index.")
        return
    img = render_frame(rd.dir, int(frame_id), tuple(highlight), _rd=rd)
    if img is not None:
        st.image(img, caption=frame_caption(rd, f), width="stretch")
    else:
        st.info(f"No image stored for frame {frame_id}: the index keeps metadata for every sampled frame but "
                f"thumbnails only every few frames and for evidence.")
    st.markdown(f"**{frame_caption(rd, f)}** · source frame #{f['frame_idx']} · {f['n_persons']} person(s), "
                f"{f['n_vehicles']} vehicle(s) · brightness {f['brightness'] or 0:.0f}, sharpness "
                f"{f['sharpness'] or 0:.0f}")
    if f["detections"]:
        st.dataframe([dict(track=d["track_id"], identity=d["identity"], cls=d["class_name"],
                           conf=round(d["conf"], 2), bbox=f"{d['x1']:.0f},{d['y1']:.0f},{d['x2']:.0f},{d['y2']:.0f}",
                           colour=d["color"], region=d["region"]) for d in f["detections"]],
                     hide_index=True, width="stretch")
    for e in f["events"]:
        st.markdown(f"- log · `{e['event_type']}` {e['message']}")
    if f["alert_ids"]:
        st.markdown("Evidence for alert(s): " + ", ".join(f"#{a}" for a in f["alert_ids"]))


@st.dialog("Frame detail", width="large")
def frame_dialog(rd, frame_id, highlight=()):
    show_frame_detail(rd, frame_id, highlight)


def evidence_strip(rd, frames, highlight=(), key="ev", n=6):
    frames = [f for f in frames][:n]
    if not frames:
        st.caption("No evidence frames.")
        return
    cols = st.columns(min(len(frames), 3))
    for k, fid in enumerate(frames):
        with cols[k % len(cols)]:
            img = render_frame(rd.dir, int(fid), tuple(highlight), _rd=rd)
            f = rd.frame(fid)
            if img is not None:
                st.image(img, width="stretch")
            else:
                st.caption("(no stored image)")
            if f and st.button(f"frame {fid} · {vtime(f['video_ts'])}", key=f"{key}_{fid}_{k}",
                               width="stretch"):
                frame_dialog(rd, fid, highlight)


def jdump(x):
    return json.dumps(x, default=str)
