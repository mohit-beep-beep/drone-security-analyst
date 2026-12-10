"""Dashboard pages. Every page reads the selected run through service.runs.RunData (read-only)."""
import html
import os
import time

import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.replay import ReplayClock, visible
from service.analyst import Analyst, vtime
from service.runs import VEHICLES, plain_rules, rule_title


def _ctx():
    return st.session_state["ctx"]  # set by streamlit_app: dict(rd, mode, label, cfg, jm)


@st.cache_data(show_spinner=False)
def _feed(run_dir, _rd):
    return _rd.feed()


def _hdr(title, kicker=""):
    c = _ctx()
    ui.page_title(title, kicker)
    if c["mode"] == "demo":
        ui.banner("DEMO REPLAY — PRECOMPUTED ANALYSIS", c["label"])
    else:
        ui.banner("UPLOADED VIDEO — OFFLINE ANALYSIS", c["label"])


def _clean(text):
    """User-facing AI text: rule names instead of codes, the demo's display name instead of its file name."""
    text = plain_rules(text or "")
    c = _ctx()
    vid = os.path.basename(c["rd"].meta.get("video", {}).get("name") or "")
    if c["mode"] == "demo" and vid:
        text = text.replace(vid, c["label"]).replace(vid.rsplit(".", 1)[0], c["label"])
    return text


def _parse_t(s):
    """'mm:ss', 'hh:mm:ss' or seconds -> seconds; '' -> None."""
    s = (s or "").strip()
    if not s:
        return None
    p = [float(x) for x in s.split(":")]
    v = 0.0
    for x in p:
        v = v * 60 + x
    return v


# =====================================================================================================  OVERVIEW
def overview():
    c = _ctx()
    rd = c["rd"]
    _hdr("Overview", "Situation summary")
    o = rd.overview()
    tel = o["telemetry_last"] or {}
    tsrc = o["telemetry_source"]
    high = sum(a["severity"] == "high" for a in rd_alerts(rd))
    ui.kpis([
        ("Footage", vtime(o["duration_s"]), f"{o['resolution']} · clock starts {o['sim_start']}"),
        ("People", o["person_identities"], "distinct people (estimated)"),
        ("Vehicles", o["vehicle_identities"], "distinct vehicles (estimated)"),
        ("Log entries", o["events"], "meaningful observations"),
        ("Alerts", o["alerts"], f"{high} high severity", "bad" if high else ("warn" if o["alerts"] else "good")),
        ("Drone health", (tel.get("status") or "n/a").replace("_", " ").capitalize(),
         f"{'simulated' if tsrc['source'] == 'simulated' else 'from CSV'} · battery ≥ {o['battery_min'] or 0:.0f}% "
         f"· signal ≥ {o['signal_min'] or 0:.0f}%"),
    ])
    if c.get("video_path"):
        with st.expander("Original video (separate player, not synced with the replay)"):
            st.video(c["video_path"])
    ui.section("Replay monitor")
    _monitor(rd, c)
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("AI summary")
        _summary_block(rd, c, key="ov")
    with right:
        ui.section("Latest alert evidence")
        al = rd.alerts()
        frames = []
        for a in sorted(al, key=lambda a: -a["video_ts"]):
            frames += a["evidence"][:1]
        ui.evidence_strip(rd, frames[:6], key="ov_ev")


def _monitor(rd, c):
    cfg = c["cfg"]["replay"]
    dur = rd.duration_s
    state = st.session_state.setdefault(f"clock_{rd.run_id}", {})
    clock = ReplayClock(dur, state)
    feed = _feed(rd.dir, rd)

    b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1.4, 3])
    if b1.button("Play" if not clock.playing else "Playing", icon=":material/play_arrow:", width="stretch",
                 type="primary", disabled=clock.playing):
        clock.play()
        st.rerun()
    if b2.button("Pause", icon=":material/pause:", width="stretch", disabled=not clock.playing):
        clock.pause()
        st.rerun()
    if b3.button("Reset", icon=":material/replay:", width="stretch"):
        clock.reset()
        st.rerun()
    speeds = cfg.get("speeds", [1, 2, 4, 8])
    sp = b4.selectbox("Speed", speeds, index=speeds.index(int(state["speed"])) if int(state["speed"]) in speeds else 0,
                      format_func=lambda x: f"{x}× speed", label_visibility="collapsed", key=f"speed_{rd.run_id}")
    if sp != state["speed"]:
        clock.set_speed(sp)
    b5.markdown('<div class="muted" style="padding-top:.5rem">Frame, activity feed and alerts follow one clock. '
                'The picture is the stored analysis frames, not the original video.</div>', unsafe_allow_html=True)

    def body():
        t = clock.now()
        skey = f"scrub_{rd.run_id}"
        st.session_state[skey] = round(t, 1)

        def on_scrub():
            clock.seek(st.session_state[skey])

        left, right = st.columns([3, 2])
        with left:
            fr = rd.frame_at(t)
            active = [a for a in rd_alerts(rd) if a["video_ts"] <= t <= (a["last_video_ts"] or a["video_ts"]) + 1]
            hot = tuple(sorted({tid for a in active for tid in a["track_list"]}))
            img = ui.render_frame(rd.dir, fr["frame_id"], hot, _rd=rd) if fr else None
            if img is not None:
                st.image(img, width="stretch")
            else:
                st.info("No stored frame image for this moment.")
            st.slider("Timeline (seconds into the video)", 0.0, float(round(dur, 1)), step=0.5, key=skey,
                      on_change=on_scrub, format="%.1f s")
            sim = rd.overview()["sim_start"]
            from pipeline.video_source import fmt_clock, parse_clock
            st.markdown(f'<span class="{"live" if clock.playing else "paused"}">'
                        f'{"● REPLAYING" if clock.playing else "PAUSED"}</span> '
                        f'<span class="muted mono">{vtime(t)} / {vtime(dur)} · clock '
                        f'{fmt_clock(parse_clock(sim) + t)} · {state["speed"]:.0f}×</span> '
                        f'<span class="muted">· red boxes mark objects in an active alert</span>',
                        unsafe_allow_html=True)
        with right:
            seen = visible(feed, t)
            n_alerts = sum(1 for i in seen if i["kind"] == "alert_new")
            st.markdown(f"<span class='kicker'>Activity feed</span> <span class='muted'>· {len(seen)} entries · "
                        f"{n_alerts} alerts so far</span>", unsafe_allow_html=True)
            with st.container(height=460, border=False):
                st.markdown(ui.feed_html(seen, cfg.get("feed_items", 40)), unsafe_allow_html=True)
        if not clock.playing and t >= dur and state.get("was_playing"):
            state["was_playing"] = False
        state["was_playing"] = clock.playing

    st.fragment(body, run_every=cfg.get("tick_s", 0.5) if clock.playing else None)()


@st.cache_data(show_spinner=False)
def _alerts_cached(run_dir, _rd):
    return _rd.alerts()


def rd_alerts(rd):
    return _alerts_cached(rd.dir, rd)


def _summary_block(rd, c, key):
    an = Analyst(rd, c["cfg"])
    s = an.cached_summary()
    cols = st.columns([1, 3])
    gen = cols[0].button("Generate summary" if not s else "Regenerate", icon=":material/refresh:", key=f"gen_{key}")
    cols[1].markdown(f'<div class="muted" style="padding-top:.5rem">Written by '
                     f'{"Gemini" if an.provider.startswith("gemini") else "the offline analyst"} from this run\'s '
                     f'logs and alerts</div>', unsafe_allow_html=True)
    # NOTE: a summary cached by the offline analyst is replaced once an API key is configured; a failed LLM attempt
    # is cached with llm_error, so it is not retried on every rerun (use Regenerate)
    stale = bool(s) and bool(an.key) and not s.get("provider", "").startswith("gemini") and not s.get("llm_error")
    if gen or not s or stale:
        with st.spinner("Summarising from the run's events, alerts and up to 3 evidence keyframes…"):
            s = an.summary(refresh=bool(gen))
    st.markdown(_clean(s["text"]))
    with st.expander("Facts vs interpretation", expanded=False):
        st.markdown("**Observed**")
        for x in s.get("observed", []):
            st.markdown(f"- {_clean(x)}")
        st.markdown(f"**Interpretation** — {_clean(s.get('interpretation', ''))}")
        st.markdown(f"**Human review** — {'recommended' if s.get('needs_review') else 'not required'}: "
                    f"{_clean(s.get('review', ''))}")
        st.caption(f"generated {s.get('generated_at', '')} by {s.get('provider')}"
                   + (f" ({s['model']})" if s.get("model") else "")
                   + (f" · LLM error, fell back: {s['llm_error']}" if s.get("llm_error") else ""))


# =====================================================================================================  LOGS
def logs():
    c = _ctx()
    rd = c["rd"]
    _hdr("Activity Log", "Chronological record")
    st.caption("What the camera saw, written once per change (arrivals, departures, stops, groups, drone health).")
    ev_types = rd.event_types()
    classes = [x for x in ["person", "car", "truck", "bus", "motorcycle", "bicycle", "group"]
               if x in set(rd.classes()) | {"group"}]
    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([2, 2, 1, 1, 1])
        cls = f1.multiselect("Object class", classes + ["(none / telemetry)"], key="lg_cls")
        ets = f2.multiselect("Event type", ev_types, key="lg_et")
        t0 = f3.text_input("From (mm:ss)", key="lg_t0")
        t1 = f4.text_input("To (mm:ss)", key="lg_t1")
        tr = f5.text_input("Track / identity", key="lg_tr")
        g1, g2 = st.columns([1, 4])
        show_alerts = g1.toggle("Show alerts in feed", value=True, key="lg_al")
    try:
        t0v, t1v = _parse_t(t0), _parse_t(t1)
        trv = int(tr.strip().lstrip("#")) if tr.strip() else None
    except ValueError:
        st.error("Times must look like 01:30 (or seconds); track must be a number.")
        return
    want_none = "(none / telemetry)" in cls
    real = [x for x in cls if x != "(none / telemetry)"]
    rows = rd.events(classes=real or None, event_types=ets or None, t0=t0v, t1=t1v, track=trv)
    if want_none:
        rows += [r for r in rd.events(event_types=ets or None, t0=t0v, t1=t1v) if r["class_name"] is None]
    if cls and not real and not want_none:
        rows = []
    items = [dict(kind="event", **r) for r in rows]
    if show_alerts and not ets and trv is None and not real:
        for a in rd_alerts(rd):
            if (t0v is None or a["video_ts"] >= t0v) and (t1v is None or a["video_ts"] <= t1v):
                items.append(dict(kind="alert", **a))
    items.sort(key=lambda i: (i["video_ts"], 0 if i["kind"] == "alert" else 1))
    st.markdown(f"**{len(items)} entries** <span class='muted'>(chronological; expand an entry for its evidence "
                f"frame)</span>", unsafe_allow_html=True)
    per = 30
    pages = max(1, -(-len(items) // per))
    pg = st.number_input("Page", 1, pages, 1, key="lg_pg") if pages > 1 else 1
    for i in items[(pg - 1) * per: pg * per]:
        if i["kind"] == "alert":
            label = (f"{i['sim_time']} · {vtime(i['video_ts'])} · ALERT ({i['severity']}) {i['title']} — "
                     f"{i['message']}")
            with st.expander(label, icon=":material/warning:"):
                st.markdown(f"Alert #{i['alert_id']} · {i['explanation']}")
                ui.evidence_strip(rd, i["evidence"], i["track_list"], key=f"lga{i['alert_id']}", n=3)
            continue
        who = ""
        if i["track_id"] is not None:
            who = f" · track #{i['track_id']}" + (f" (same object as #{i['identity']})" if i["identity"] != i["track_id"] else "")
        label = f"{i['sim_time']} · {vtime(i['video_ts'])} · {i['event_type'].replace('_', ' ')} — {i['message']}"
        with st.expander(label):
            st.markdown(f"**Type** `{i['event_type']}` · **class** {i['class_name'] or '—'}{who} · **region** "
                        f"{i['region'] or '—'} · **frame** {i['frame_id']}"
                        + (f" · **related alerts** {', '.join('#' + str(a) for a in i['alert_ids'])}"
                           if i["alert_ids"] else ""))
            img = ui.render_frame(rd.dir, int(i["frame_id"]), (i["track_id"],), _rd=rd) if i["frame_id"] else None
            if img is not None:
                st.image(img, width=520)
            else:
                st.caption("No image stored for this frame.")
            if i["frame_id"] and st.button("Open frame detail", key=f"lgf{i['event_id']}"):
                ui.frame_dialog(rd, i["frame_id"], (i["track_id"],))


# =====================================================================================================  ALERTS
def alerts():
    c = _ctx()
    rd = c["rd"]
    _hdr("Alerts", "Flagged behaviour")
    al = rd_alerts(rd)
    beh = [a for a in al if a["rule_id"].startswith("B")]
    dev = [a for a in al if a["rule_id"].startswith("T")]
    n_high = sum(a["severity"] == "high" for a in beh)
    ui.kpis([("Behaviour alerts", len(beh), f"{n_high} high severity", "bad" if n_high else ("warn" if beh else "good")),
             ("Resolved", sum(a["state"] == "closed" for a in al), "no longer observed"),
             ("Still active", sum(a["state"] == "open" for a in al), "when the footage ended"),
             ("Drone health", len(dev), "battery / signal alerts", "warn" if dev else "good")])
    st.caption("Each card is one incident; later sightings update it rather than adding duplicates.")
    rules = sorted({a["rule_id"] for a in al})
    f1, f2 = st.columns([3, 1])
    pick = f1.multiselect("Alert type", rules, format_func=rule_title, key="al_rule")
    sev = f2.multiselect("Severity", ["high", "medium"], key="al_sev")
    shown = [a for a in al if (not pick or a["rule_id"] in pick) and (not sev or a["severity"] in sev)]
    tabs = st.tabs([f"Behaviour ({sum(a['rule_id'].startswith('B') for a in shown)})",
                    f"Drone health ({sum(a['rule_id'].startswith('T') for a in shown)})",
                    "Unconfirmed"])
    with tabs[0]:
        for a in [a for a in shown if a["rule_id"].startswith("B")]:
            _alert_card(rd, a)
        if not any(a["rule_id"].startswith("B") for a in shown):
            st.info("No behaviour alerts match.")
    with tabs[1]:
        for a in [a for a in shown if a["rule_id"].startswith("T")]:
            _alert_card(rd, a)
        if not any(a["rule_id"].startswith("T") for a in shown):
            st.info("No drone-health alerts.")
    with tabs[2]:
        st.caption("Noted but not alerted: possible returning vehicles and possible same-person re-sightings.")
        rows = rd.events(event_types=["returned", "relinked"])
        if not rows:
            st.info("None in this run.")
        for r in rows:
            st.markdown(f"- `{r['sim_time']}` · {vtime(r['video_ts'])} · **{r['event_type']}** — "
                        f"{html.escape(r['message'])} <span class='muted'>(unconfirmed)</span>",
                        unsafe_allow_html=True)


def _alert_card(rd, a):
    with st.container(border=True):
        h1, h2 = st.columns([5, 2])
        h1.markdown(f"{ui.sev_badge(a['severity'])} &nbsp;<b>{html.escape(a['title'])}</b> "
                    f"<span class='muted mono'>#{a['alert_id']}</span><br>{html.escape(a['message'])}",
                    unsafe_allow_html=True)
        state = ("closed" if a["state"] == "closed" else "info")
        h2.markdown(f"<div style='text-align:right'><span class='sev {state}'>"
                    f"{'RESOLVED' if a['state'] == 'closed' else 'ACTIVE AT END'}</span></div>", unsafe_allow_html=True)
        m = st.columns(4)
        m[0].markdown(f"<div class='kicker'>First seen</div><span class='mono'>{a['sim_time']}</span> "
                      f"<span class='muted'>({vtime(a['video_ts'])})</span>", unsafe_allow_html=True)
        last = a["last_video_ts"] or a["video_ts"]
        m[1].markdown(f"<div class='kicker'>Last seen</div><span class='mono'>{a['last_time'] or a['sim_time']}</span> "
                      f"<span class='muted'>({vtime(last)})</span>", unsafe_allow_html=True)
        n_obj = len(a["identities"]) or len(a["track_list"])
        m[2].markdown(f"<div class='kicker'>Objects involved</div>{n_obj} "
                      f"<span class='muted'>({a['n_updates'] or 0} updates)</span>", unsafe_allow_html=True)
        m[3].markdown(f"<div class='kicker'>Area</div>{a['region'] or '—'}", unsafe_allow_html=True)
        with st.expander("Evidence and timeline"):
            st.markdown(f"**Why it fired:** {a['explanation']}")
            ui.evidence_strip(rd, a["evidence"], a["track_list"], key=f"al{a['alert_id']}")
            if a["history"]:
                st.markdown("**Timeline**")
                st.dataframe(pd.DataFrame([dict(step=u["action"], clock=u["sim_time"], video=vtime(u["video_ts"]),
                                                tracks=", ".join(map(str, u["track_list"])),
                                                evidence=", ".join(map(str, u["evidence"])))
                                           for u in a["history"]]), hide_index=True, width="stretch")


# =====================================================================================================  FRAMES
PRESETS = {
    "All frames with trucks": dict(classes=["truck"]),
    "Person near a vehicle": dict(near_vehicle=True),
    "Between 01:00 and 02:00": dict(t0="01:00", t1="02:00"),
    "Evidence: lingering near a vehicle": dict(rule_id="B03"),
    "Frames with cars": dict(classes=["car"]),
    "Group formations": dict(event_type="group_formed"),
}


def frames():
    c = _ctx()
    rd = c["rd"]
    _hdr("Frame Explorer", "Search the frame index")
    o = rd.overview()
    st.caption(f"{o['frames_indexed']} frames indexed ({o['index_fps']} per second of video), {o['thumbnails']} with "
               f"stored images. Pick a preset or filter below.")
    ss = st.session_state
    pc = st.columns(3)
    for k, (name, p) in enumerate(PRESETS.items()):
        col = pc[k % 3]
        if col.button(name, width="stretch", key=f"pre_{name}"):
            ss["fx_cls"] = p.get("classes", [])
            ss["fx_t0"], ss["fx_t1"] = p.get("t0", ""), p.get("t1", "")
            ss["fx_rule"] = p.get("rule_id", "")
            ss["fx_et"] = p.get("event_type", "")
            ss["fx_near"] = p.get("near_vehicle", False)
            ss["fx_tr"], ss["fx_reg"], ss["fx_pg"] = "", "", 1
    with st.container(border=True):
        r1 = st.columns([2, 1, 1, 1, 1])
        cls = r1[0].multiselect("Object class", rd.classes(), key="fx_cls")
        t0 = r1[1].text_input("From (mm:ss)", key="fx_t0")
        t1 = r1[2].text_input("To (mm:ss)", key="fx_t1")
        tr = r1[3].text_input("Track / identity", key="fx_tr", placeholder="e.g. 18")
        reg = r1[4].selectbox("Region", [""] + rd.regions(), key="fx_reg")
        r2 = st.columns([1, 1, 1, 1])
        et = r2[0].selectbox("Event type", [""] + rd.event_types(), key="fx_et")
        rules = sorted({a["rule_id"] for a in rd_alerts(rd)})
        rule = r2[1].selectbox("Alert evidence", [""] + rules, key="fx_rule",
                               format_func=lambda r: rule_title(r) if r else "")
        near = r2[2].toggle("Person near vehicle", key="fx_near")
        img_only = r2[3].toggle("Only frames with images", value=True, key="fx_img")
    try:
        t0v, t1v = _parse_t(t0), _parse_t(t1)
        trv = int(tr.strip().lstrip("#")) if tr.strip() else None
    except ValueError:
        st.error("Times must look like 01:30 (or seconds); track must be a number.")
        return
    rows = rd.search_frames(classes=cls or None, t0=t0v, t1=t1v, track=trv, event_type=et or None,
                            rule_id=rule or None, region=reg or None, near_vehicle=near, images_only=img_only)
    n_img = sum(1 for r in rows if r["thumb_path"])
    st.markdown(f"**{len(rows)} matching frames** · {n_img} with stored images"
                + ("" if img_only else " · frames without an image show metadata only"))
    if ss.get("fx_sel"):
        with st.container(border=True):
            cc = st.columns([6, 1])
            cc[0].markdown(f"**Selected frame {ss['fx_sel']}**")
            if cc[1].button("Close", key="fx_close"):
                ss["fx_sel"] = None
                st.rerun()
            hl = (trv,) if trv is not None else ()
            ui.show_frame_detail(rd, ss["fx_sel"], tuple(rd.tracks_of_identity(trv)) if trv is not None else hl)
    per = 24
    pages = max(1, -(-len(rows) // per))
    pg = st.number_input("Page", 1, pages, key="fx_pg") if pages > 1 else 1
    pg = min(pg, pages)
    hl = tuple(rd.tracks_of_identity(trv)) if trv is not None else ()
    cols = st.columns(4)
    for k, r in enumerate(rows[(pg - 1) * per: pg * per]):
        with cols[k % 4]:
            with st.container(border=True):
                img = ui.render_frame(rd.dir, r["frame_id"], hl, _rd=rd) if r["thumb_path"] else None
                if img is not None:
                    st.image(img, width="stretch")
                else:
                    st.markdown("<div class='muted' style='height:60px'>no stored image (metadata only)</div>",
                                unsafe_allow_html=True)
                st.markdown(f"<div class='muted'>{r['sim_time']} · video {vtime(r['video_ts'])} · frame "
                            f"{r['frame_id']}<br>{', '.join(r['classes']) or 'no detections'} · tracks "
                            f"{', '.join(map(str, r['track_ids'][:6]))}{'…' if len(r['track_ids']) > 6 else ''}"
                            + (f"<br>alerts {', '.join('#' + str(a) for a in r['alert_ids'])}" if r["alert_ids"] else "")
                            + "</div>", unsafe_allow_html=True)
                if st.button("Open", key=f"fx_open_{r['frame_id']}", width="stretch"):
                    ss["fx_sel"] = r["frame_id"]
                    st.rerun()


# =====================================================================================================  ANALYST
EXAMPLES = ["What happened in this video?", "How many vehicles appeared?", "When did the truck enter?",
            "Were any people loitering?", "Which alerts were generated?", "Show evidence for alert 10",
            "What happened near the parked vehicle?"]


def analyst():
    c = _ctx()
    rd = c["rd"]
    _hdr("AI Analyst", "Ask questions about this video")
    an = Analyst(rd, c["cfg"])
    st.caption("Answers come only from this video's logs and alerts (read-only). The analyst cannot create alerts.")
    ui.section("Summary")
    _summary_block(rd, c, key="an")
    ui.section("Ask")
    hkey = f"chat_{rd.run_id}"
    hist = st.session_state.setdefault(hkey, [])
    ex = st.columns(4)
    clicked = None
    for k, q in enumerate(EXAMPLES):
        if ex[k % 4].button(q, key=f"ex{k}", width="stretch"):
            clicked = q
    for m in hist:
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/radar:"):
            st.markdown(_clean(m["content"]) if m["role"] == "assistant" else m["content"])
            if m.get("evidence"):
                ui.evidence_strip(rd, m["evidence"], key=f"ch{id(m)}", n=3)
    q = st.chat_input("Ask about events, alerts, tracks, times…") or clicked
    if q:
        hist.append(dict(role="user", content=q))
        with st.spinner("Querying the run database…"):
            r = an.ask(q, [dict(role=m["role"], content=m["content"]) for m in hist[:-1]])
        hist.append(dict(role="assistant", content=r["text"], evidence=r.get("evidence_frames"),
                         tools=r.get("tool_calls")))
        st.rerun()
    if hist and st.button("Clear conversation"):
        st.session_state[hkey] = []
        st.rerun()
    with st.expander("Gemini connection check"):
        st.caption("Sends one tiny request (no video data) and shows Google's reply or error.")
        if st.button("Test connection", key="gem_test"):
            with st.spinner("Contacting Gemini…"):
                ok, msg = an.test_connection()
            (st.success if ok else st.error)(msg)


# =====================================================================================================  EVALUATION
def _eval_history(video):
    import yaml
    from service.runs import ROOT
    p = os.path.join(ROOT, "config", "eval_history.yaml")
    if not os.path.exists(p):
        return None
    h = yaml.safe_load(open(p)) or {}
    return h if h.get("video") == video else None


def _rule_row(m, rule, reference_has):
    for r in m.get("rules", []):
        if r["rule"] == rule and reference_has in r["reference"] and r["system"].startswith("live"):
            return r
    return None


def _late(ttd):
    if ttd is None:
        return "—"
    return "on time" if ttd <= 1.0 else f"{ttd:.0f} s late"


def _story(n, head, before, after, why, good=True):
    a_cls = "a" if good else ""
    return (f'<div class="story"><div class="n">{html.escape(n)}</div><div class="h">{html.escape(head)}</div>'
            f'<div class="ba"><span class="b">{html.escape(before)}</span><span class="arrow">→</span>'
            f'<span class="{a_cls}">{html.escape(after)}</span></div><div class="w">{html.escape(why)}</div></div>')


def evaluation():
    c = _ctx()
    rd = c["rd"]
    _hdr("Evaluation", "How well does it work")
    perf = rd.performance()
    speed = (f"Processed {vtime(perf['video_s'])} of video in {perf['runtime_s']:.0f} s on a laptop CPU "
             f"({perf['realtime_factor']}× real time)." if perf["runtime_s"] and perf["realtime_factor"] else "")
    if not rd.has_annotations:
        st.info("Accuracy can only be measured on a video with hand-labelled ground truth. Select the "
                "Footage 1 demo to see it. " + speed)
        return
    m = rd.latest_eval()
    if not m:
        st.warning("Ground truth exists for this video but no evaluation has been run for this run yet "
                   "(python -m evaluation.run_eval --run " + rd.run_id + ").")
        return
    mot = pd.DataFrame(m["detection_mot"])
    pp = mot[mot.cls == "person"].set_index("variant")
    vv = mot[(mot.cls == "vehicle") & (mot.variant == "raw")].iloc[0]
    loiter = _rule_row(m, "B01", "human")
    near = _rule_row(m, "B03", "oracle")
    night = _rule_row(m, "B02", "oracle")
    n_alerts = len(rd_alerts(rd))
    st.caption(f"Measured against hand-labelled ground truth for this 5-minute clip ({m['gt_persons']} people, "
               f"{m['gt_vehicles']} vehicle). " + speed)

    # ---- 1. what got better (before -> after, one fix each)
    h = _eval_history(rd.overview()["video"])
    if h:
        ui.section("What improved")
        cards = [_story("01 · Duplicate alerts", "Alerts raised on this clip", str(h["alerts_total"]["before"]),
                        str(n_alerts), h["alerts_total"]["fix"]),
                 _story("02 · One person, many IDs", f"IDs created for {int(pp.loc['raw', 'gt_ids'])} real people",
                        str(int(pp.loc["raw", "pred_ids"])), str(int(pp.loc["stitched", "pred_ids"])),
                        f"Fragments that line up in time and place are linked into one person. Identity accuracy "
                        f"{pp.loc['raw', 'idf1']:.0%} → {pp.loc['stitched', 'idf1']:.0%}.")]
        if loiter:
            cards.append(_story("03 · Late loitering alert", "Loitering alert timing",
                                _late(h["loiter_delay_s"]["before"]), _late(loiter["mean_ttd_s"]),
                                h["loiter_delay_s"]["fix"]))
        if near:
            found = lambda k: "found" if k >= near["gt_episodes"] else ("missed" if k == 0 else f"{k} of {near['gt_episodes']}")
            cards.append(_story("04 · Missed incident", "Person lingering at the parked car",
                                found(h["near_vehicle_found"]["before"]), found(near["tp"]),
                                h["near_vehicle_found"]["fix"]))
        for col, card in zip(st.columns(len(cards)), cards):
            col.markdown(card, unsafe_allow_html=True)

    # ---- 2. where it stands now
    ui.section("Where it stands now")
    items = []
    if loiter:
        items.append(("Loitering", f"{loiter['tp']} of {loiter['gt_episodes']}",
                      f"found · {loiter['fp']} false alarms · {_late(loiter['mean_ttd_s'])}",
                      "good" if not loiter["fp"] and not loiter["fn"] else "warn"))
    if near:
        items.append(("Lingering at a vehicle", f"{near['tp']} of {near['gt_episodes']}",
                      f"found · {near['fp']} false alarms · {_late(near['mean_ttd_s'])}",
                      "good" if not near["fp"] and not near["fn"] else "warn"))
    if night:
        items.append(("After-hours presence", f"{night['tp']} of {night['gt_episodes']}",
                      f"found · but {night['fp']} duplicate alerts", "warn" if night["fp"] else "good"))
    items.append(("People detected", f"{pp.loc['raw', 'recall']:.0%}",
                  f"of the time they are visible · {pp.loc['raw', 'precision']:.0%} of detections correct",
                  "warn" if pp.loc["raw", "recall"] < .8 else "good"))
    items.append(("Vehicles detected", f"{vv['recall']:.0%}", f"of the time · {vv['precision']:.0%} of detections "
                                                              "correct", "good" if vv["recall"] >= .9 else "warn"))
    ui.kpis(items)

    # ---- 3. what is still weak
    ui.section("Still weak")
    weak = []
    if night and night["fp"]:
        weak.append(f"**After-hours alerts are duplicated** ({night['alerts']} alerts for {night['gt_episodes']} real "
                    "incidents): when the tracker loses a walking person, the next sighting can open a new alert.")
    weak.append(f"**People in tight groups are often hidden** behind each other, so they are detected only "
                f"{pp.loc['raw', 'recall']:.0%} of the time. This is also what splits one person into several IDs.")
    weak.append("**One labelled clip** (a handful of incidents) is enough to find problems, not to quote stable rates.")
    for w in weak:
        st.markdown(f"- {w}")

    # ---- 4. full numbers, folded away
    with st.expander("Full numbers and method"):
        st.markdown("**Detection and tracking** (raw tracker → after linking fragments)")
        det = mot[["variant", "cls", "precision", "recall", "idf1", "idsw", "pred_ids", "gt_ids"]].rename(columns={
            "variant": "tracks", "cls": "class", "idf1": "identity accuracy (IDF1)", "idsw": "ID switches",
            "pred_ids": "IDs created", "gt_ids": "real objects"})
        det["tracks"] = det["tracks"].map({"raw": "raw tracker", "confirmed": "confirmed (≥ 2 s)",
                                           "stitched": "confirmed + linked"}).fillna(det["tracks"])
        st.dataframe(det, hide_index=True, width="stretch")
        rules = pd.DataFrame(m["rules"])
        if not rules.empty:
            rules = rules[rules["system"].str.startswith("live") & rules["gt_episodes"].gt(0)]
            rules = rules.assign(alert=rules["rule"].map(rule_title),
                                 reference=rules["reference"].map(lambda r: "hand labels" if "human" in r
                                                                  else "same rules on true tracks"))
            st.markdown("**Alerts**")
            st.dataframe(rules[["alert", "reference", "gt_episodes", "alerts", "tp", "fp", "fn", "mean_ttd_s"]].rename(
                columns={"gt_episodes": "real incidents", "alerts": "alerts raised", "tp": "found", "fp": "extra",
                         "fn": "missed", "mean_ttd_s": "delay (s)"}), hide_index=True, width="stretch")
        st.markdown("""
- **Ground truth:** VIRAT annotations for this clip: a box for every person and vehicle in every frame, plus
  hand-labelled activities (standing / talking long enough counts as loitering).
- **Detection:** a prediction counts as correct when it overlaps a labelled box by at least 50% (IoU ≥ 0.5).
- **Alerts:** an alert is *found* if it matches a real incident within ±10 s; a second alert for the same incident
  counts as *extra*. Where no hand label exists, the reference is the same rules run on the true (labelled) tracks,
  which isolates errors caused by detection and tracking.
- **Delay:** alert time minus the moment the incident met its threshold (negative = slightly early).
""")
        if m.get("_report"):
            st.download_button("Download full evaluation report (markdown)", m["_report"], "evaluation_report.md")


# =====================================================================================================  UPLOAD
def upload():
    c = _ctx()
    jm, lim = c["jm"], c["cfg"]["upload"]
    ui.page_title("Analyse your own video", "Upload")
    ui.banner("UPLOAD MODE", "processed in the background", "results open in this dashboard")
    st.caption(f"MP4 · up to {lim['max_mb']} MB, {lim['max_seconds']} s, {lim['max_width']}×{lim['max_height']} · one "
               f"analysis at a time · deleted after {lim['retention_hours']} h. Works best with a fixed, CCTV-like "
               "camera.")
    from pipeline.telemetry_sim import TELEMETRY_OPTIONAL, TELEMETRY_REQUIRED
    with st.form("upload", clear_on_submit=False, border=True):
        v = st.file_uploader("Video (MP4)", type=["mp4"], key="up_v")
        t = st.file_uploader("Optional drone telemetry CSV", type=["csv"], key="up_t",
                             help="Columns: " + ", ".join(TELEMETRY_REQUIRED) + " (required), "
                                  + ", ".join(TELEMETRY_OPTIONAL) + " (optional). ts = seconds from video start.")
        st.markdown(f"<div class='muted'>Telemetry CSV fields: <b>{', '.join(TELEMETRY_REQUIRED)}</b> required, "
                    f"<b>{', '.join(TELEMETRY_OPTIONAL)}</b> optional; status comes from the battery and signal "
                    "thresholds. Without a CSV, simulated telemetry is used and labelled as such.</div>",
                    unsafe_allow_html=True)
        go = st.form_submit_button("Validate and analyse", type="primary", icon=":material/upload:")
    if go:
        if v is None:
            st.error("Choose an MP4 file first.")
        else:
            with st.spinner("Validating on the server…"):
                job_id, stt = jm.create(v.getvalue(), v.name, t.getvalue() if t is not None else None,
                                        t.name if t is not None else None)
            st.session_state.setdefault("jobs", [])
            if job_id not in st.session_state["jobs"]:
                st.session_state["jobs"].append(job_id)
            st.query_params["job"] = job_id
            st.session_state["job"] = job_id
            st.session_state["_mode_next"] = "Analyse your own video"
            st.rerun()
    job = st.session_state.get("job")
    if job:
        _job_panel(jm, job)
    mine = [j for j in st.session_state.get("jobs", []) if j != job]
    if mine:
        with st.expander("Earlier uploads in this session"):
            for j in reversed(mine):
                s = jm.status(j) or {}
                cc = st.columns([4, 1])
                cc[0].markdown(f"`{s.get('filename', j)}` · {s.get('stage')} · run {s.get('run_id', '—')}")
                if cc[1].button("Show", key=f"show_{j}"):
                    st.session_state["job"] = j
                    st.query_params["job"] = j
                    st.rerun()


LABELS = {"uploaded": "Uploaded", "validating": "Validating", "queued": "Queued", "processing": "Processing",
          "indexing": "Indexing", "pipeline_done": "Generating summary", "generating_summary": "Generating summary",
          "completed": "Completed", "failed": "Failed", "rejected": "Rejected (validation failed)"}


def _job_panel(jm, job_id):
    def body():
        jm.pump()
        s = jm.status(job_id)
        if not s:
            st.warning("This job no longer exists (uploads are deleted after the retention period).")
            return
        stage = s.get("stage")
        order = ["uploaded", "validating", "queued", "processing", "indexing", "generating_summary", "completed"]
        cur = "generating_summary" if stage == "pipeline_done" else stage
        steps = " → ".join((f"**{LABELS[x]}**" if x == cur else (f"~~{LABELS[x]}~~" if cur in order and
                            order.index(x) < order.index(cur) else LABELS[x])) for x in order)
        with st.container(border=True):
            st.markdown(f"**Job** `{job_id}` · `{s.get('filename', '')}` · stage: **{LABELS.get(stage, stage)}**")
            st.markdown(steps)
            vi = s.get("video_info") or {}
            if vi.get("codec"):
                st.caption(f"validated: {vi.get('codec')} · {vi.get('width')}×{vi.get('height')} · "
                           f"{vi.get('duration_s')} s · {vi.get('size_mb')} MB (probe: {vi.get('probe')}) · telemetry: "
                           f"{s.get('telemetry_source', 'simulated')}")
            if stage == "rejected":
                for e in s.get("errors", []):
                    st.error(e)
                st.info("Nothing was analysed. Fix the file and upload again.")
                return
            if stage == "failed":
                st.error("Analysis failed: " + str(s.get("error", "unknown error"))[:800])
                return
            if stage == "queued":
                st.info(f"Waiting for the processing slot (position {s.get('queue_position', 1)}). Another "
                        "analysis is running; this starts automatically.")
            done, total = s.get("frames_done"), s.get("frames_total")
            if total and done is not None and stage in ("processing", "indexing"):
                st.progress(min(1.0, done / total), text=f"{done} / {total} frames ({100 * done / total:.0f}%)")
            el = s.get("elapsed_s") or (time.time() - s["started_at"] if s.get("started_at") else 0)
            ui.kpis([("Frames processed", f"{done or 0}" + (f" / {total}" if total else ""), "sampled at track fps"),
                     ("Processing FPS", s.get("fps") or "—", "frames per second"),
                     ("Elapsed", f"{el:.0f} s", ""), ("Detections", s.get("detections") or 0, ""),
                     ("Events", s.get("events") or 0, ""), ("Alerts", s.get("alerts") or 0, "")], cols=6)
            if stage == "completed":
                st.success("Analysis complete. The other pages now show this video's results.")
                if st.button("Open results", type="primary", key="open_res"):
                    st.session_state["upload_run"] = s.get("run_id")
                    st.session_state["_mode_next"] = "Analyse your own video"
                    st.session_state["goto_overview"] = True
                    st.rerun(scope="app")
            elif s.get("run_dir") and os.path.exists(os.path.join(s["run_dir"], "security.db")):
                try:
                    from service.runs import connect_ro
                    con = connect_ro(os.path.join(s["run_dir"], "security.db"))
                    rows = con.execute("SELECT sim_time, message FROM events ORDER BY event_id DESC LIMIT 8").fetchall()
                    con.close()
                    if rows:
                        st.markdown("**Latest logs (live from the job's database)**")
                        for r in rows:
                            st.markdown(f"<div class='fi'><span class='t'>{r[0]}</span>{html.escape(r[1])}</div>",
                                        unsafe_allow_html=True)
                except Exception:
                    pass  # db busy mid-commit: next refresh shows it
        if stage in ("completed", "failed", "rejected"):
            if st.session_state.get(f"refreshed_{job_id}") != stage:
                st.session_state[f"refreshed_{job_id}"] = stage
                if stage == "completed":
                    st.session_state["upload_run"] = s.get("run_id")
                st.rerun(scope="app")

    s0 = jm.status(job_id) or {}
    live = s0.get("stage") not in ("completed", "failed", "rejected", None)
    st.fragment(body, run_every=1.0 if live else None)()
