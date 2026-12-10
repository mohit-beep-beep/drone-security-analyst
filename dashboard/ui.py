"""Shared dashboard components (both modes use these): styling, frame rendering, feed items, alert cards."""
import html
import json

import cv2
import numpy as np
import streamlit as st

from service.analyst import vtime
from service.runs import VEHICLES

MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# NOTE: light console look (GitHub greys + olive accent + monospace labels). Do NOT shrink .block-container's top
# padding below the header height: Streamlit's top bar is fixed and would cover the page title (the old 1.2rem did).
CSS = """
<style>
.block-container {padding-top: 4.6rem; padding-bottom: 2.5rem; max-width: 1440px;}
h1, h2, h3, h4 {color:#1F2328; letter-spacing:-.01em;}
header[data-testid="stHeader"] {background:#FFFFFF; border-bottom:1px solid #D0D7DE;}
section[data-testid="stSidebar"] {border-right:1px solid #D0D7DE;}
/* top navigation: plain text tabs, active one underlined (GitHub repo tabs) */
header [data-testid="stTopNavLink"], header a[href] {border-radius:6px;}
header [data-testid="stTopNavLink"] span, header a[href] span {font-size:.9rem; color:#1F2328;}
header [data-testid="stTopNavLink"][aria-current="page"], header a[aria-current="page"]
    {box-shadow: inset 0 -2px 0 #4B5B2A; border-radius:0;}
header [data-testid="stTopNavLink"][aria-current="page"] span, header a[aria-current="page"] span {font-weight:600;}

.brand {font-family:{MONO}; font-size:.72rem; letter-spacing:.14em; color:#59636E; text-transform:uppercase;}
.brand-name {font-size:1.05rem; font-weight:600; color:#1F2328; margin:.1rem 0 .2rem 0;}
.brand-name .logo {font-size:1.35rem; margin-right:.45rem; vertical-align:-.12rem;}
.kicker {font-family:{MONO}; font-size:.7rem; letter-spacing:.14em; color:#59636E; text-transform:uppercase;
         margin-bottom:.1rem;}
.ptitle {font-size:1.55rem; font-weight:600; color:#1F2328; margin:0 0 .5rem 0; line-height:1.25;}
.banner {display:flex; gap:.75rem; align-items:center; border:1px solid #D0D7DE; border-left:4px solid #4B5B2A;
         background:#F6F8FA; color:#59636E; padding:.4rem .75rem; border-radius:6px; font-family:{MONO};
         font-size:.74rem; letter-spacing:.06em; margin-bottom:.9rem; flex-wrap:wrap;}
.banner b {color:#1F2328; letter-spacing:.1em;}
.section {font-family:{MONO}; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#59636E;
          border-bottom:1px solid #D8DEE4; padding-bottom:.3rem; margin:1.1rem 0 .6rem 0;}
.kpi {border:1px solid #D0D7DE; border-radius:6px; padding:.6rem .8rem; background:#FFFFFF; height:100%;}
.kpi .l {color:#59636E; font-family:{MONO}; font-size:.66rem; text-transform:uppercase; letter-spacing:.12em;}
.kpi .v {color:#1F2328; font-size:1.4rem; font-weight:600; line-height:1.45; font-variant-numeric:tabular-nums;}
.kpi .s {color:#59636E; font-size:.76rem;}
.kpi.good {border-top:3px solid #1A7F37;} .kpi.warn {border-top:3px solid #9A6700;} .kpi.bad {border-top:3px solid #CF222E;}
.feed {font-size:.86rem;}
.fi {border:1px solid #D8DEE4; border-left:3px solid #8C959F; padding:.35rem .6rem; margin:.25rem 0; background:#FFFFFF;
     border-radius:0 6px 6px 0; color:#1F2328;}
.fi .t {color:#59636E; font-family:{MONO}; font-size:.76rem; margin-right:.45rem;}
.fi .ty {color:#59636E; font-family:{MONO}; font-size:.66rem; text-transform:uppercase; letter-spacing:.1em;
         margin-right:.4rem;}
.fi.group {border-left-color:#0969DA;}
.fi.vehicle {border-left-color:#8250DF;}
.fi.telemetry {border-left-color:#8C959F;}
.fi.alert-high {border-left-color:#CF222E; background:#FFF5F5;}
.fi.alert-medium {border-left-color:#BF8700; background:#FFFBEB;}
.fi.alert-update {border-left-color:#8C959F; background:#F6F8FA; color:#59636E;}
.fi.alert-close {border-left-color:#1A7F37; background:#F6F8FA; color:#59636E;}
.sev {display:inline-block; padding:0 .45rem; border-radius:2em; font-family:{MONO}; font-size:.66rem; font-weight:600;
      letter-spacing:.08em; line-height:1.55rem; border:1px solid;}
.sev.high {background:#FFEBE9; color:#CF222E; border-color:#FF8182;}
.sev.medium {background:#FFF8C5; color:#9A6700; border-color:#D4A72C;}
.sev.info {background:#F6F8FA; color:#59636E; border-color:#D0D7DE;}
.sev.closed {background:#DAFBE1; color:#1A7F37; border-color:#4AC26B;}
.muted {color:#59636E; font-size:.8rem;}
.mono {font-family:{MONO};}
.live {color:#CF222E; font-family:{MONO}; font-weight:600; font-size:.72rem; letter-spacing:.12em;}
.paused {color:#59636E; font-family:{MONO}; font-weight:600; font-size:.72rem; letter-spacing:.12em;}
.delta {display:grid; grid-template-columns: 1fr auto auto auto; gap:.2rem 1rem; align-items:baseline;}
.story {border:1px solid #D0D7DE; border-radius:6px; background:#FFFFFF; padding:.75rem .9rem; height:100%;}
.story .n {font-family:{MONO}; font-size:.66rem; letter-spacing:.12em; color:#59636E; text-transform:uppercase;}
.story .h {font-weight:600; color:#1F2328; margin:.15rem 0 .45rem 0;}
.story .ba {font-size:1.25rem; font-weight:600; font-variant-numeric:tabular-nums; color:#1F2328;}
.story .ba .b {color:#8C959F; text-decoration:line-through; font-weight:500; margin-right:.35rem;}
.story .ba .arrow {color:#8C959F; margin:0 .35rem;}
.story .ba .a {color:#1A7F37;}
.story .w {font-size:.8rem; color:#59636E; margin-top:.4rem;}
div[data-testid="stExpander"] details {border-color:#D0D7DE;}
div[data-testid="stChatMessage"] {background:#F6F8FA; border:1px solid #D8DEE4;}
</style>
""".replace("{MONO}", MONO)

PERSON_BGR, VEHICLE_BGR, HILITE_BGR = (255, 200, 80), (240, 140, 180), (80, 80, 255)


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def banner(text, *subs):
    parts = "".join(f"<span>/ {html.escape(s)}</span>" for s in subs if s)
    st.markdown(f'<div class="banner"><b>{html.escape(text)}</b>{parts}</div>', unsafe_allow_html=True)


def page_title(title, kicker=""):
    st.markdown((f'<div class="kicker">{html.escape(kicker)}</div>' if kicker else "")
                + f'<div class="ptitle">{html.escape(title)}</div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{html.escape(text)}</div>', unsafe_allow_html=True)


def kpis(items, cols=None):
    """items: (label, value, sub) or (label, value, sub, tone) with tone in good / warn / bad."""
    cols = st.columns(cols or len(items))
    for c, it in zip(cols, items):
        label, value, sub = it[:3]
        tone = it[3] if len(it) > 3 else ""
        c.markdown(f'<div class="kpi {tone}"><div class="l">{html.escape(label)}</div><div class="v">'
                   f'{html.escape(str(value))}</div><div class="s">{html.escape(sub or "")}</div></div>',
                   unsafe_allow_html=True)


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
            ident = (f' <span class="muted">same object as #{i["identity"]}</span>'
                     if i.get("identity") and i["identity"] != i.get("track_id") else "")
            out.append(f'<div class="fi {cls}">{t}<span class="ty">{html.escape(i["event_type"].replace("_", " "))}'
                       f'</span>{html.escape(i["message"])}{ident}</div>')
        elif i["kind"] == "alert_new":
            out.append(f'<div class="fi alert-{i["severity"]}">{t}<span class="sev {i["severity"]}">'
                       f'{i["severity"].upper()}</span> <b>{html.escape(i["title"])}</b> '
                       f'<span class="muted">alert #{i["alert_id"]}</span><br>{html.escape(i["message"])}.</div>')
        elif i["kind"] == "alert_update":
            out.append(f'<div class="fi alert-update">{t}<span class="ty">update</span>Alert #{i["alert_id"]} '
                       f'({html.escape(i.get("title") or "")}): same incident, now {len(i["track_list"])} '
                       f'tracked object(s)</div>')
        elif i["kind"] == "alert_close":
            out.append(f'<div class="fi alert-close">{t}<span class="ty">closed</span>Alert #{i["alert_id"]} '
                       f'({html.escape(i.get("title") or "")}): no longer observed</div>')
        elif i["kind"] == "alert_end":
            out.append(f'<div class="fi alert-update">{t}<span class="ty">open</span>Alert #{i["alert_id"]} '
                       f'({html.escape(i.get("title") or "")}): still active when the footage ended</div>')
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
