"""Drone Security Analyst — dashboard entry point:  streamlit run streamlit_app.py

Two modes, one set of result pages:
  * Demo replay   — a precomputed, verified run of a preloaded video (no YOLO is loaded or run).
  * Analyse video — upload a short MP4; a background worker runs the same pipeline into its own run folder.
"""
import os
import time

import streamlit as st

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

from dashboard import ui, views  # noqa: E402
from service.jobs import JobManager  # noqa: E402
from service.runs import RunData, abspath, load_app_config, scan_runs, select_demo_run  # noqa: E402

ui.style()

# ---- secrets -> env (deployment secrets or a local .env; never hard-coded) ----
try:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass
if os.path.exists(".env"):
    for line in open(".env"):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@st.cache_resource
def _app_config(path, mtime):  # NOTE: mtime in the key: a redeploy reloads code in the same process, and a cache
    return load_app_config(path)  # keyed only on the function would keep serving the old app.yaml


def app_config():
    path = os.environ.get("DSA_APP_CONFIG") or abspath("config/app.yaml")
    return _app_config(path, os.path.getmtime(path))


@st.cache_resource
def job_manager():
    return JobManager(app_config())


@st.cache_resource(max_entries=8)
def run_data(run_dir, mtime):  # mtime in the key: a re-finished run is reopened
    return RunData(run_dir)


@st.cache_data(ttl=30, show_spinner=False)
def demo_runs():
    cfg = app_config()
    out = []
    for vid in [cfg["demo"]["primary_video"]] + list(cfg["demo"].get("extra_videos") or []):
        r = select_demo_run(cfg["runs_roots"], vid, cfg["demo"].get("pinned_run_id")
                            if vid == cfg["demo"]["primary_video"] else None)
        if r:
            out.append(dict(video=vid, run_id=r["run_id"], dir=r["dir"],
                            name=(cfg["demo"].get("labels") or {}).get(vid) or vid.replace(".mp4", ""),
                            annotated=r["meta"].get("annotations", {}).get("available", False)))
    return out


_last_cleanup = {"t": 0.0}


def periodic_cleanup(jm):
    if time.time() - _last_cleanup["t"] > 600:  # NOTE: at most every 10 minutes, on any page view
        _last_cleanup["t"] = time.time()
        try:
            jm.cleanup()
        except Exception:
            pass


cfg, jm = app_config(), job_manager()
periodic_cleanup(jm)
ss = st.session_state

# ---- restore an upload job from the URL (survives a browser refresh) ----
qjob = st.query_params.get("job")
if qjob and not ss.get("job"):
    try:
        if jm.status(qjob):
            ss["job"] = qjob
            ss.setdefault("jobs", []).append(qjob)
            ss["mode"] = "Analyse your own video"
            st_ = jm.status(qjob)
            if st_.get("stage") == "completed":
                ss["upload_run"] = st_.get("run_id")
    except ValueError:
        pass

if "_mode_next" in ss:  # pages ask for a mode switch through this flag (the radio's key can't be set after render)
    ss["mode"] = ss.pop("_mode_next")

# ---- sidebar ----
with st.sidebar:
    st.markdown('<div class="brand">Property watch · docked drone</div>'
                '<div class="brand-name"><span class="logo">🛰️</span>Drone Security Analyst</div>', unsafe_allow_html=True)
    st.caption("Fixed camera. Alerts are raised on observed behaviour.")
    def _on_mode():  # NOTE: land on the new source's main page (demo hides the upload page from the top bar)
        ss["goto_overview"] = ss["mode"] == "Demo replay"
        ss["goto_upload"] = ss["mode"] != "Demo replay"
    mode = st.radio("Source", ["Demo replay", "Analyse your own video"], key="mode", on_change=_on_mode)
    ctx = dict(cfg=cfg, jm=jm, rd=None, mode="demo" if mode == "Demo replay" else "upload", label="")
    if ctx["mode"] == "demo":
        runs = demo_runs()
        if not runs:
            st.error("No valid precomputed demo run was found. Run the pipeline on the demo video first "
                     "(python -m pipeline.run_pipeline --video data/videos/VIRAT_S_000002.mp4).")
        else:
            labels = [f"{r['name']}{' · hand-labelled' if r['annotated'] else ''}" for r in runs]
            i = st.selectbox("Scenario", range(len(runs)), format_func=lambda k: labels[k], key="scenario")
            r = runs[i]
            ctx["rd"] = run_data(r["dir"], os.path.getmtime(os.path.join(r["dir"], "run.json")))
            ctx["label"] = r["name"]
            st.caption("Precomputed analysis of a sample video. Nothing is re-processed when you open it.")
    else:
        rid = ss.get("upload_run")
        if rid:
            root = abspath(cfg["runs_roots"][0])
            d = os.path.join(root, rid)
            if os.path.exists(os.path.join(d, "run.json")):
                hits = [x for x in scan_runs([root]) if x["run_id"] == rid and x["valid"]]
                if hits:
                    ctx["rd"] = run_data(d, os.path.getmtime(os.path.join(d, "run.json")))
                    ctx["label"] = (jm.status(ss.get("job")) or {}).get("filename") or rid
                    vp = ctx["rd"].meta.get("video", {}).get("path")
                    ctx["video_path"] = vp if vp and os.path.exists(abspath(vp)) else None
        if ctx["rd"]:
            st.caption(f"Showing results for `{ctx['label']}`.")
        else:
            st.caption("Upload a short MP4. Results open here when the analysis finishes.")
    st.divider()
    an_key = any(os.environ.get(k) for k in cfg["llm"]["api_key_env"])
    st.caption(f"AI analyst: {'Gemini' if an_key else 'offline mode'}")

ss["ctx"] = ctx

# NOTE: the upload page is registered in both modes, so a refreshed /upload?job=... URL always resolves. In demo
# mode it is hidden from the top bar: the sidebar's "Analyse your own video" is the single entry point.
up_visible = ctx["mode"] == "upload"
upload_page = st.Page(views.upload, title="Upload", url_path="upload", default=ctx["rd"] is None,
                      visibility="visible" if up_visible else "hidden")
pages = [upload_page]
if ctx["rd"] is not None:
    ss["overview_page"] = st.Page(views.overview, title="Overview", url_path="overview", default=True)
    results = [
        ss["overview_page"],
        st.Page(views.logs, title="Activity Log", url_path="logs"),
        st.Page(views.alerts, title="Alerts", url_path="alerts"),
        st.Page(views.frames, title="Frame Explorer", url_path="frames"),
        st.Page(views.analyst, title="AI Analyst", url_path="analyst"),
        st.Page(views.evaluation, title="Evaluation", url_path="evaluation"),
    ]
    pages = (pages + results) if up_visible else (results + pages)
nav = st.navigation(pages, position="top")
if ss.pop("goto_upload", False) and ctx["rd"] is not None:
    st.switch_page(upload_page)
if ss.pop("goto_overview", False) and ss.get("overview_page") is not None and ctx["rd"] is not None:
    st.switch_page(ss["overview_page"])
nav.run()
