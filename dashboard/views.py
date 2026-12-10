"""Dashboard pages. Every page reads the selected run through service.runs.RunData (read-only)."""
import html
import os
import time

import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.replay import ReplayClock, visible
from service.analyst import Analyst, vtime
from service.runs import RULE_INFO, VEHICLES


def _ctx():
    return st.session_state["ctx"]  # set by streamlit_app: dict(rd, mode, label, cfg, jm)


@st.cache_data(show_spinner=False)
def _feed(run_dir, _rd):
    return _rd.feed()


def _hdr(title):
    c = _ctx()
    st.markdown(f"### {title}")
    if c["mode"] == "demo":
        ui.banner("DEMO REPLAY — PRECOMPUTED ANALYSIS", f"{c['label']} · run {c['rd'].run_id}")
    else:
        ui.banner("UPLOADED VIDEO — OFFLINE ANALYSIS", f"{c['label']} · run {c['rd'].run_id}")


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
    _hdr("Overview")
    o = rd.overview()
    tel = o["telemetry_last"] or {}
    tsrc = o["telemetry_source"]
    ui.kpis([
        ("Camera", "Fixed · docked", f"{o['video']}"),
        ("Monitoring", "Replay" if c["mode"] == "demo" else "Analysed", f"mode: {'demo' if c['mode'] == 'demo' else 'upload'}"),
        ("Duration", vtime(o["duration_s"]), f"{o['resolution']} · sim start {o['sim_start']}"),
        ("Persons", o["person_identities"], f"identities · {o['person_tracks']} raw tracks"),
        ("Vehicles", o["vehicle_identities"], f"identities · {o['vehicle_tracks']} raw tracks"),
    ])
    st.write("")
    ui.kpis([
        ("Tracks", o["tracks"], f"{o['person_identities'] + o['vehicle_identities']} identities after stitching"),
        ("Events", o["events"], "activity log entries"),
        ("Alerts", o["alerts"], "from the rule engine"),
        ("Indexed frames", o["frames_indexed"], f"@ {o['index_fps']} fps · {o['thumbnails']} with images"),
        ("Drone telemetry", (tel.get("status") or "n/a").replace("_", " "),
         f"{'SIMULATED' if tsrc['source'] == 'simulated' else 'uploaded CSV'} · battery min "
         f"{o['battery_min'] or 0:.0f}% · signal min {o['signal_min'] or 0:.0f}%"),
    ])
    st.write("")
    if c.get("video_path"):
        with st.expander("Uploaded video (browser player — not synchronised with the replay clock below)"):
            st.video(c["video_path"])
    _monitor(rd, c)
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### AI video summary")
        _summary_block(rd, c, key="ov")
    with right:
        st.markdown("#### Recent evidence")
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
    if b1.button("▶ Start" if not clock.playing else "▶ Playing", width="stretch", type="primary",
                 disabled=clock.playing):
        clock.play()
        st.rerun()
    if b2.button("⏸ Pause", width="stretch", disabled=not clock.playing):
        clock.pause()
        st.rerun()
    if b3.button("⟲ Reset", width="stretch"):
        clock.reset()
        st.rerun()
    speeds = cfg.get("speeds", [1, 2, 4, 8])
    sp = b4.selectbox("Speed", speeds, index=speeds.index(int(state["speed"])) if int(state["speed"]) in speeds else 0,
                      format_func=lambda x: f"{x}× speed", label_visibility="collapsed", key=f"speed_{rd.run_id}")
    if sp != state["speed"]:
        clock.set_speed(sp)
    b5.markdown('<div class="muted" style="padding-top:.5rem">The replay clock drives the frame, the feed and the '
                'alerts together. Frames are the stored index thumbnails (every '
                f'{3 / (rd.meta.get("model", {}).get("index_fps") or 5):.1f}s), not the original video stream.</div>',
                unsafe_allow_html=True)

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
            st.slider("Timeline (video seconds)", 0.0, float(round(dur, 1)), step=0.5, key=skey, on_change=on_scrub,
                      format="%.1f s")
            sim = rd.overview()["sim_start"]
            from pipeline.video_source import fmt_clock, parse_clock
            st.markdown(f'<span class="live">{"● REPLAYING" if clock.playing else "■ PAUSED"}</span> '
                        f'<span class="muted">video {vtime(t)} / {vtime(dur)} · simulated clock '
                        f'{fmt_clock(parse_clock(sim) + t)} · {state["speed"]:.0f}× · '
                        f'red boxes = tracks in an active alert</span>', unsafe_allow_html=True)
        with right:
            seen = visible(feed, t)
            n_alerts = sum(1 for i in seen if i["kind"] == "alert_new")
            st.markdown(f"**Activity feed** <span class='muted'>· {len(seen)} entries · {n_alerts} alerts so far</span>",
                        unsafe_allow_html=True)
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
    cols = st.columns([1, 1, 3])
    gen = cols[0].button("Generate summary" if not s else "Regenerate", key=f"gen_{key}")
    cols[2].markdown(f'<div class="muted" style="padding-top:.5rem">Provider: {html.escape(an.provider)}</div>',
                     unsafe_allow_html=True)
    # NOTE: a summary cached by the offline analyst is replaced once an API key is configured; a failed LLM attempt
    # is cached with llm_error, so it is not retried on every rerun (use Regenerate)
    stale = bool(s) and bool(an.key) and not s.get("provider", "").startswith("gemini") and not s.get("llm_error")
    if gen or not s or stale:
        with st.spinner("Summarising from the run's events, alerts and up to 3 evidence keyframes…"):
            s = an.summary(refresh=bool(gen))
    st.markdown(s["text"])
    with st.expander("Observed facts vs interpretation", expanded=False):
        st.markdown("**Observed (from the database)**")
        for x in s.get("observed", []):
            st.markdown(f"- {x}")
        st.markdown(f"**Interpretation** — {s.get('interpretation', '')}")
        st.markdown(f"**Human review** — {'recommended' if s.get('needs_review') else 'not required'}: "
                    f"{s.get('review', '')}")
        st.caption(f"generated {s.get('generated_at', '')} by {s.get('provider')}"
                   + (f" ({s['model']})" if s.get("model") else "")
                   + (f" · LLM error, fell back: {s['llm_error']}" if s.get("llm_error") else ""))


# =====================================================================================================  LOGS
def logs():
    c = _ctx()
    rd = c["rd"]
    _hdr("Activity Logs")
    st.caption("Meaningful observations written by the pipeline (state changes, groups, telemetry), not raw "
               "detections. Alerts are listed on the Security Alerts page and interleaved here when selected.")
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
            label = f"🚨 {i['sim_time']} · {vtime(i['video_ts'])} · {i['severity'].upper()} {i['rule_id']} — {i['message']}"
            with st.expander(label):
                st.markdown(f"Alert #{i['alert_id']} · {i['title']} · {i['explanation']}")
                ui.evidence_strip(rd, i["evidence"], i["track_list"], key=f"lga{i['alert_id']}", n=3)
            continue
        who = ""
        if i["track_id"] is not None:
            who = f" · track #{i['track_id']}" + (f" (stitched id #{i['identity']})" if i["identity"] != i["track_id"] else "")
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
    _hdr("Security Alerts")
    al = rd_alerts(rd)
    beh = [a for a in al if a["rule_id"].startswith("B")]
    dev = [a for a in al if a["rule_id"].startswith("T")]
    ui.kpis([("Potentially suspicious activity", len(beh), "behaviour-rule alerts"),
             ("Episodes closed", sum(a["state"] == "closed" for a in al), "condition no longer observed"),
             ("Still active at end", sum(a["state"] == "open" for a in al), "open when footage ended"),
             ("Evidence updates merged", sum(a["n_updates"] or 0 for a in al), "kept in one alert per episode"),
             ("Drone health alerts", len(dev), "telemetry rules")])
    st.caption("Alerts come only from the deterministic rule engine (config/rules.yaml). Wording describes "
               "observable behaviour; it does not assert intent. One card per episode: later observations update "
               "the same alert instead of creating duplicates.")
    rules = sorted({a["rule_id"] for a in al})
    f1, f2 = st.columns([3, 1])
    pick = f1.multiselect("Rule", rules, format_func=lambda r: f"{r} · {RULE_INFO.get(r, (r,))[0]}", key="al_rule")
    sev = f2.multiselect("Severity", ["high", "medium"], key="al_sev")
    shown = [a for a in al if (not pick or a["rule_id"] in pick) and (not sev or a["severity"] in sev)]
    tabs = st.tabs([f"Potential security incidents ({sum(a['rule_id'].startswith('B') for a in shown)})",
                    f"Drone health ({sum(a['rule_id'].startswith('T') for a in shown)})",
                    "Unconfirmed observations"])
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
        st.caption("Observations that are deliberately NOT alerts: returning-vehicle candidates (similar class + "
                   "colour is not identity) and identity re-links after a tracker id switch (heuristic).")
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
        h1.markdown(f"{ui.sev_badge(a['severity'])} &nbsp;<b>{a['rule_id']} · {html.escape(a['title'])}</b> "
                    f"<span class='muted'>alert #{a['alert_id']}</span><br>{html.escape(a['message'])}",
                    unsafe_allow_html=True)
        state = ("closed" if a["state"] == "closed" else "info")
        h2.markdown(f"<div style='text-align:right'>{ui.sev_badge(state) if a['state'] == 'closed' else ui.sev_badge('info')}"
                    f" <span class='muted'>{'episode closed' if a['state'] == 'closed' else 'active at end of footage'}"
                    f"</span></div>", unsafe_allow_html=True)
        m = st.columns(5)
        m[0].markdown(f"<div class='muted'>First detected</div>{a['sim_time']} · {vtime(a['video_ts'])}",
                      unsafe_allow_html=True)
        last = a["last_video_ts"] or a["video_ts"]
        m[1].markdown(f"<div class='muted'>Last observed</div>{a['last_time'] or a['sim_time']} · {vtime(last)}",
                      unsafe_allow_html=True)
        m[2].markdown(f"<div class='muted'>Updates</div>{a['n_updates'] or 0} merged", unsafe_allow_html=True)
        ids = ", ".join(f"#{t}" for t in a["track_list"]) or "—"
        m[3].markdown(f"<div class='muted'>Tracks → stitched ids</div>{ids} → "
                      f"{', '.join('#' + str(i) for i in a['identities']) or '—'}", unsafe_allow_html=True)
        m[4].markdown(f"<div class='muted'>Region</div>{a['region'] or '—'}", unsafe_allow_html=True)
        with st.expander("Evidence, rule and episode timeline"):
            st.markdown(f"**Why it fired:** {a['explanation']} *(thresholds from this run's rules.yaml snapshot)*")
            ui.evidence_strip(rd, a["evidence"], a["track_list"], key=f"al{a['alert_id']}")
            if a["history"]:
                st.markdown("**Episode timeline** (the alert row keeps the latest state; each step is listed here)")
                st.dataframe(pd.DataFrame([dict(step=u["action"], clock=u["sim_time"], video=vtime(u["video_ts"]),
                                                tracks=", ".join(map(str, u["track_list"])),
                                                evidence=", ".join(map(str, u["evidence"])))
                                           for u in a["history"]]), hide_index=True, width="stretch")


# =====================================================================================================  FRAMES
PRESETS = {
    "All frames with trucks": dict(classes=["truck"]),
    "Person near a vehicle": dict(near_vehicle=True),
    "Between 01:00 and 02:00": dict(t0="01:00", t1="02:00"),
    "Evidence for B03 alerts": dict(rule_id="B03"),
    "Frames with cars": dict(classes=["car"]),
    "Group formations": dict(event_type="group_formed"),
}


def frames():
    c = _ctx()
    rd = c["rd"]
    _hdr("Frame Explorer")
    o = rd.overview()
    st.caption(f"Index coverage: {o['frames_indexed']} sampled frames at {o['index_fps']} fps carry metadata "
               f"(timestamps, detections, track ids, boxes, events, alerts). Images are stored for "
               f"{o['thumbnails']} of them (every few frames + every evidence frame, ≤480 px). The original video's "
               f"other frames are not stored.")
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
        rule = r2[1].selectbox("Alert rule (evidence frames)", [""] + rules, key="fx_rule")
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
    _hdr("AI Analyst")
    an = Analyst(rd, c["cfg"])
    st.caption(f"Provider: {an.provider}. The analyst answers only from this run's database through an allowlist "
               "of read-only query functions (no free SQL, no writes). It cannot create alerts.")
    with st.expander("Gemini connection check"):
        st.caption("Sends one tiny request (no run data) and shows Google's exact reply or error.")
        if st.button("Test Gemini connection", key="gem_test"):
            with st.spinner("Contacting Gemini…"):
                ok, msg = an.test_connection()
            (st.success if ok else st.error)(msg)
    st.markdown("#### Video summary")
    _summary_block(rd, c, key="an")
    st.divider()
    st.markdown("#### Ask about this run")
    hkey = f"chat_{rd.run_id}"
    hist = st.session_state.setdefault(hkey, [])
    ex = st.columns(4)
    clicked = None
    for k, q in enumerate(EXAMPLES):
        if ex[k % 4].button(q, key=f"ex{k}", width="stretch"):
            clicked = q
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("evidence"):
                ui.evidence_strip(rd, m["evidence"], key=f"ch{id(m)}", n=3)
            if m.get("tools"):
                st.caption("queries: " + "; ".join(f"{t['tool']}({', '.join(f'{k}={v}' for k, v in t['args'].items())})"
                                                    for t in m["tools"]))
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


# =====================================================================================================  EVALUATION
def evaluation():
    c = _ctx()
    rd = c["rd"]
    _hdr("Model Evaluation")
    perf = rd.performance()
    st.markdown("#### Performance (this run)")
    ui.kpis([("Processing speed", f"{perf['processing_fps'] or '—'} fps", f"frames tracked per second · "
                                                                           f"{perf['track_fps']} fps sampling"),
             ("Processing time", f"{perf['runtime_s'] or '—'} s", "detection + tracking + rules + indexing"),
             ("Video duration", vtime(perf["video_s"]), f"imgsz {perf['imgsz']}"),
             ("Runtime per video minute", f"{perf['runtime_per_video_min'] or '—'} s",
              f"{perf['realtime_factor'] or '—'}× real time"),
             ("Hardware", "CPU/MPS laptop" if "macOS" in (perf["platform"] or "") else (perf["platform"] or "—")[:20],
              (perf["platform"] or "")[:40])])
    if not rd.has_annotations:
        st.info("This video has no ground-truth annotations, so accuracy metrics (precision, recall, IDF1, alert "
                "F1) are not shown for it. Select the VIRAT_S_000002 demo to see the evaluation.")
        return
    m = rd.latest_eval()
    if not m:
        st.warning("Ground truth exists for this video but no evaluation has been run for this run yet "
                   "(python -m evaluation.run_eval --run " + rd.run_id + ").")
        return
    st.caption(f"Evaluation {m['evaluated_at']} · {m['frames_evaluated']} indexed frames · ground truth: VIRAT "
               f"annotations ({m['gt_persons']} people, {m['gt_vehicles']} vehicle). IoU ≥ {m['eval_config']['iou_thr']}; "
               "boxes overlapping VIRAT 'Other/Prop' ignore regions are not counted.")
    mot = pd.DataFrame(m["detection_mot"])
    st.markdown("#### Detection")
    det = mot[mot.variant == "raw"][["cls", "gt_dets", "pred_dets", "precision", "recall", "f1"]]
    st.dataframe(det.rename(columns={"cls": "class", "gt_dets": "GT boxes", "pred_dets": "predicted boxes"}),
                 hide_index=True, width="stretch")
    st.markdown("#### Tracking: raw ByteTrack vs confirmed vs confirmed + stitched")
    trk = mot[["variant", "cls", "idf1", "mota", "idsw", "pred_ids", "gt_ids", "pred_ids_per_gt", "mostly_tracked",
               "mostly_lost"]].rename(columns={"variant": "tracks", "cls": "class", "idf1": "IDF1", "mota": "MOTA",
                                               "idsw": "ID switches", "pred_ids": "predicted ids", "gt_ids": "GT ids",
                                               "pred_ids_per_gt": "ids per GT object (fragmentation)"})
    st.dataframe(trk, hide_index=True, width="stretch")
    pp = mot[mot.cls == "person"].set_index("variant")
    if {"raw", "stitched"} <= set(pp.index):
        ui.kpis([("Person IDF1", f"{pp.loc['raw', 'idf1']:.2f} → {pp.loc['stitched', 'idf1']:.2f}", "raw → stitched"),
                 ("Person ID switches", f"{int(pp.loc['raw', 'idsw'])} → {int(pp.loc['stitched', 'idsw'])}",
                  "raw → stitched"),
                 ("Person identities", f"{int(pp.loc['raw', 'pred_ids'])} → {int(pp.loc['stitched', 'pred_ids'])}",
                  f"vs {int(pp.loc['raw', 'gt_ids'])} real people"),
                 ("Person recall", f"{pp.loc['raw', 'recall']:.2f}", "occlusion-limited")])
    st.markdown("#### Alert engine")
    rules = pd.DataFrame(m["rules"])
    if not rules.empty:
        rules["reference type"] = rules["reference"].map(
            lambda r: "human-labelled (VIRAT activities)" if "human" in r else "oracle: same rules on GT tracks")
        show = rules[["rule", "reference type", "system", "alerts", "gt_episodes", "tp", "fp", "fn", "duplicates",
                      "precision", "recall", "f1", "mean_ttd_s"]]
        st.dataframe(show.rename(columns={"gt_episodes": "reference episodes", "mean_ttd_s": "mean time-to-detect (s)"}),
                     hide_index=True, width="stretch")
        st.caption("Human-labelled reference = VIRAT activity annotations (standing/talking ≥ threshold → loitering). "
                   "Oracle reference = the same rule engine run on ground-truth tracks: it measures how much "
                   "perception errors (missed boxes, id switches) change the alerts, not whether the rule itself "
                   "is right. TTD < 0 means the alert fired before the reference episode reached its threshold.")
    sw = pd.DataFrame(m.get("loiter_sweep", []))
    if not sw.empty:
        st.markdown("#### Loitering threshold sweep (B01 vs human labels)")
        st.dataframe(sw, hide_index=True, width="stretch")
    rc = m.get("replay_consistency", {})
    if rc:
        st.markdown("#### Replay consistency (alerts per rule)")
        st.dataframe(pd.DataFrame(rc).T, width="stretch")
    with st.expander("Methodology and full evaluation report"):
        st.markdown("""
- **Ground truth:** VIRAT DIVA annotations for VIRAT_S_000002 (`types.yml`, `geom.yml`, `activities.yml`): per-frame
  person/vehicle boxes and human activity labels. Only this video has annotations.
- **Detection / tracking:** predictions on every indexed frame matched to GT boxes with the Hungarian algorithm at
  IoU ≥ 0.5 (CLEAR-MOT: MOTA, ID switches; IDF1 from a global id assignment). Three variants: raw ByteTrack ids,
  confirmed tracks (≥ 5 hits and ≥ 2 s), and confirmed + post-hoc stitched identities.
- **Alerts:** episode-level matching (±10 s tolerance, overlapping actors/region), one-to-one; extra alerts on an
  already matched episode count as duplicates; TTD = alert time − reference time at which the threshold was met.
""")
        if m.get("_report"):
            st.markdown(m["_report"])


# =====================================================================================================  UPLOAD
def upload():
    c = _ctx()
    jm, lim = c["jm"], c["cfg"]["upload"]
    st.markdown("### Analyse your own video")
    ui.banner("UPLOAD MODE", "your video is processed offline in a background job; results open in the same dashboard")
    st.caption(f"Limits: MP4 only · ≤ {lim['max_mb']} MB · ≤ {lim['max_seconds']} s · ≤ {lim['max_width']}×"
               f"{lim['max_height']} · one analysis at a time · uploads deleted after {lim['retention_hours']} h. "
               "A fixed, CCTV-like camera works best (the pipeline assumes a stationary docked drone).")
    from pipeline.telemetry_sim import TELEMETRY_OPTIONAL, TELEMETRY_REQUIRED
    with st.form("upload", clear_on_submit=False, border=True):
        v = st.file_uploader("Video (MP4)", type=["mp4"], key="up_v")
        t = st.file_uploader("Optional drone telemetry CSV", type=["csv"], key="up_t",
                             help="Columns: " + ", ".join(TELEMETRY_REQUIRED) + " (required), "
                                  + ", ".join(TELEMETRY_OPTIONAL) + " (optional). ts = seconds from video start.")
        st.markdown(f"<div class='muted'>Telemetry CSV fields: <b>{', '.join(TELEMETRY_REQUIRED)}</b> required, "
                    f"<b>{', '.join(TELEMETRY_OPTIONAL)}</b> optional; status is derived from the T01/T02 thresholds. "
                    "Without a CSV the seeded telemetry simulator is used and labelled SIMULATED.</div>",
                    unsafe_allow_html=True)
        go = st.form_submit_button("Validate and analyse", type="primary")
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
