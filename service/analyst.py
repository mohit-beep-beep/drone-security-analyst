"""AI analyst: video summary + follow-up questions, grounded ONLY in the selected run's database.

Access to data goes through an allowlist of read-only tool functions (parameterised SQL in service.runs,
connection opened mode=ro + query_only). The LLM can call these tools; it can never send SQL. Alerts are never
created here: the analyst only reads what the deterministic rule engine produced.

Provider: Gemini (google-genai) when GEMINI_API_KEY / GOOGLE_API_KEY is set. Without a key, or on any provider
error, a deterministic analyst answers from the same tools, so the dashboard always works.
"""
import datetime as dt
import json
import os
import re

from pipeline.video_source import fmt_clock, parse_clock
from service.runs import RULE_INFO, VEHICLES, ROOT

SYSTEM = """You are a security analyst assistant for a docked drone that watches one property through a fixed
camera (CCTV-like footage). You answer ONLY from the tool results for the selected run; never from general
knowledge. Rules:
- Call tools to get facts. If the tools do not contain the answer, say so.
- Alerts come only from the deterministic rule engine; never invent or upgrade alerts.
- Describe observable behaviour only ("person stationary for 75s"); never assert intent or crime. Use the
  phrase "potentially suspicious activity" where a judgement is needed.
- Proximity does not prove interaction; colour does not establish vehicle identity; tracker ids may switch,
  so one person can have several track ids (an 'identity' groups them, but is itself an estimate).
- Quote times as video time (mm:ss) and the simulated clock (HH:MM:SS) when available.
- Keep answers short: a few sentences or a compact list. Mention alert ids / frame ids as evidence.
- Name rules by their title (e.g. "Loitering", "After-hours presence"), never by internal codes such as B01 or T02.
- Do not mention tool or function names."""


def vtime(ts):
    ts = max(0.0, float(ts or 0))
    return f"{int(ts // 60):02d}:{ts % 60:04.1f}"


class Tools:
    """The allowlist. Each method is read-only and returns small JSON-serialisable data."""

    NAMES = ["get_overview", "list_alerts", "get_alert", "list_events", "count_objects", "get_track",
             "search_frames", "telemetry_summary", "explain_rule"]

    def __init__(self, rd):
        self.rd = rd
        self.calls = []
        self.start = parse_clock(rd.meta.get("settings", {}).get("sim_start_time", "00:00:00"))

    def _t(self, ts):
        return dict(video=vtime(ts), clock=fmt_clock(self.start + float(ts or 0)), video_s=round(float(ts or 0), 1))

    def _log(self, name, **args):
        self.calls.append(dict(tool=name, args={k: v for k, v in args.items() if v not in (None, "", -1, False)}))

    def get_overview(self) -> dict:
        """Counts for the whole run: duration, person/vehicle tracks and identities, events, alerts, frames."""
        self._log("get_overview")
        o = self.rd.overview()
        keep = ["video", "duration_s", "sim_start", "person_tracks", "person_identities", "vehicle_tracks",
                "vehicle_identities", "classes", "events", "alerts", "frames_indexed", "thumbnails", "index_fps",
                "telemetry_source", "has_annotations"]
        out = {k: o[k] for k in keep}
        out["event_types"] = dict(self.rd.con.execute("SELECT event_type, count(*) FROM events GROUP BY 1").fetchall())
        out["alerts_by_rule"] = dict(self.rd.con.execute("SELECT rule_id, count(*) FROM alerts GROUP BY 1").fetchall())
        return out

    def list_alerts(self, rule_id: str = "") -> list:
        """All rule-engine alerts (optionally one rule id such as B01, B02, B03, T02) with first/last time."""
        self._log("list_alerts", rule_id=rule_id)
        return [dict(alert_id=a["alert_id"], rule_id=a["rule_id"], title=a["title"], severity=a["severity"],
                     first=self._t(a["video_ts"]), last=self._t(a["last_video_ts"] or a["video_ts"]),
                     region=a["region"], updates=a["n_updates"], track_ids=a["track_list"],
                     identities=a["identities"], state=a["state"], message=a["message"],
                     evidence_frames=a["evidence"])
                for a in self.rd.alerts(rule_id.upper().strip() or None)]

    def get_alert(self, alert_id: int) -> dict:
        """One alert with its rule explanation, update history and evidence frame ids."""
        self._log("get_alert", alert_id=alert_id)
        a = self.rd.alert(int(alert_id))
        if not a:
            return dict(error=f"no alert {alert_id} in this run")
        return dict(alert_id=a["alert_id"], rule_id=a["rule_id"], title=a["title"], severity=a["severity"],
                    rule_logic=a["explanation"], first=self._t(a["video_ts"]),
                    last=self._t(a["last_video_ts"] or a["video_ts"]), region=a["region"], message=a["message"],
                    track_ids=a["track_list"], identities=a["identities"], evidence_frames=a["evidence"],
                    history=[dict(action=u["action"], at=self._t(u["video_ts"]), track_ids=u["track_list"])
                             for u in a["history"]][:20])

    def list_events(self, event_type: str = "", class_name: str = "", start_s: float = -1, end_s: float = -1,
                    track_id: int = -1, limit: int = 40) -> list:
        """Activity-log events, chronological. event_type e.g. enter, exit, became_stationary, started_moving,
        relinked, group_formed, group_dispersed, returned, telemetry. class_name e.g. person, car, truck."""
        self._log("list_events", event_type=event_type, class_name=class_name, start_s=start_s, end_s=end_s,
                  track_id=track_id)
        rows = self.rd.events(classes=[class_name] if class_name else None,
                              event_types=[event_type] if event_type else None,
                              t0=start_s if start_s >= 0 else None, t1=end_s if end_s >= 0 else None,
                              track=track_id if track_id >= 0 else None)
        limit = max(1, min(int(limit), 100))
        return [dict(at=self._t(r["video_ts"]), event_type=r["event_type"], class_name=r["class_name"],
                     track_id=r["track_id"], identity=r["identity"], region=r["region"], message=r["message"],
                     frame_id=r["frame_id"]) for r in rows[:limit]] + (
            [dict(note=f"{len(rows) - limit} more events not shown")] if len(rows) > limit else [])

    def count_objects(self, class_name: str = "") -> dict:
        """Raw tracker tracks and estimated identities per class (identity = tracks linked as the same object)."""
        self._log("count_objects", class_name=class_name)
        cls = self.rd.overview()["classes"]
        if class_name:
            c = class_name.lower().rstrip("s")
            if c in ("vehicle", "vehicle"):
                return {k: v for k, v in cls.items() if k in VEHICLES} or dict(note="no vehicles tracked")
            if c in ("people", "peopl"):
                c = "person"
            return {c: cls.get(c, dict(tracks=0, identities=0))}
        return cls

    def get_track(self, track_id: int) -> dict:
        """A track id (or identity number): its linked track segments, times and events."""
        self._log("get_track", track_id=track_id)
        t = self.rd.track(int(track_id))
        if not t["tracks"]:
            return dict(error=f"no track {track_id} in this run")
        return dict(identity=t["identity"], segments=[dict(track_id=r["track_id"], class_name=r["class_name"],
                                                           first=r["first_time"], last=r["last_time"],
                                                           duration_s=r["duration_s"], color=r["color"])
                                                      for r in t["tracks"]],
                    events=[dict(at=self._t(e["video_ts"]), message=e["message"]) for e in t["events"][:30]])

    def search_frames(self, class_name: str = "", start_s: float = -1, end_s: float = -1, track_id: int = -1,
                      rule_id: str = "", near_vehicle: bool = False, limit: int = 20) -> dict:
        """Search the frame index. near_vehicle=True keeps frames where a person is within B03 reach of a
        vehicle. rule_id keeps evidence frames of that rule's alerts. Returns counts and the first frames."""
        self._log("search_frames", class_name=class_name, start_s=start_s, end_s=end_s, track_id=track_id,
                  rule_id=rule_id, near_vehicle=near_vehicle)
        rows = self.rd.search_frames(classes=[class_name] if class_name else None,
                                     t0=start_s if start_s >= 0 else None, t1=end_s if end_s >= 0 else None,
                                     track=track_id if track_id >= 0 else None, rule_id=rule_id or None,
                                     near_vehicle=near_vehicle)
        limit = max(1, min(int(limit), 50))
        return dict(matching_frames=len(rows), with_images=sum(1 for r in rows if r["thumb_path"]),
                    first=self._t(rows[0]["video_ts"]) if rows else None,
                    last=self._t(rows[-1]["video_ts"]) if rows else None,
                    frames=[dict(frame_id=r["frame_id"], at=self._t(r["video_ts"]), classes=r["classes"],
                                 has_image=bool(r["thumb_path"])) for r in rows[:limit]])

    def telemetry_summary(self) -> dict:
        """Drone telemetry for the run (source: simulated or uploaded CSV): ranges and status changes."""
        self._log("telemetry_summary")
        rows = self.rd.telemetry()
        if not rows:
            return dict(note="no telemetry rows")
        changes, last = [], None
        for r in rows:
            if r["status"] != last:
                changes.append(dict(at=self._t(r["ts"]), status=r["status"]))
                last = r["status"]
        return dict(source=self.rd.telemetry_source(), samples=len(rows),
                    battery=[min(r["battery_pct"] for r in rows), max(r["battery_pct"] for r in rows)],
                    signal=[min(r["signal_pct"] for r in rows), max(r["signal_pct"] for r in rows)],
                    status_changes=changes[:20])

    def explain_rule(self, rule_id: str) -> dict:
        """What a rule id means, with this run's thresholds."""
        self._log("explain_rule", rule_id=rule_id)
        rid = rule_id.upper().strip()
        if rid not in RULE_INFO:
            return dict(error=f"unknown rule {rule_id}", known=list(RULE_INFO))
        return dict(rule_id=rid, title=RULE_INFO[rid][0], logic=self.rd.rule_explanation(rid),
                    severity=self.rd.rules.get(rid, {}).get("severity"))

    _TYPES = {int: "INTEGER", float: "NUMBER", str: "STRING", bool: "BOOLEAN"}

    def declarations(self):
        """Explicit Gemini function declarations built from the allowlisted methods' signatures and docstrings."""
        import inspect
        from google.genai import types
        out = []
        for name in self.NAMES:
            m = getattr(self, name)
            props, req = {}, []
            for p in inspect.signature(m).parameters.values():
                props[p.name] = types.Schema(type=self._TYPES[p.annotation])
                if p.default is inspect.Parameter.empty:
                    req.append(p.name)
            params = types.Schema(type="OBJECT", properties=props, required=req) if props else None
            out.append(types.FunctionDeclaration(name=name, description=" ".join((m.__doc__ or name).split()),
                                                 parameters=params))
        return out

    def run(self, name, args):
        """Execute one model-requested call: only allowlisted names, only declared parameters, coerced types."""
        import inspect
        if name not in self.NAMES:
            return {"error": f"unknown tool {name}"}
        m = getattr(self, name)
        sig = inspect.signature(m).parameters
        clean = {}
        for k, v in (args or {}).items():
            if k in sig:
                try:
                    clean[k] = sig[k].annotation(v) if sig[k].annotation is not bool else bool(v)
                except (TypeError, ValueError):
                    return {"error": f"bad value for {k}: {v!r}"}
        try:
            return m(**clean)
        except Exception as e:  # a tool error goes back to the model as data, not as a crash
            return {"error": f"{type(e).__name__}: {e}"}

    def as_functions(self):
        """Plain functions for Gemini function calling. NOTE: not bound methods: the SDK deep-copies its config,
        and copying a bound method copies this object and its sqlite connection (TypeError: cannot pickle)."""
        import inspect
        out = []
        for name in self.NAMES:
            m = getattr(self, name)

            def f(*args, _m=m, **kwargs):
                return _m(*args, **kwargs)
            f.__name__ = f.__qualname__ = name
            f.__doc__ = m.__doc__
            f.__signature__ = inspect.signature(m)
            f.__annotations__ = dict(m.__annotations__)
            out.append(f)
        return out


def describe_error(e):
    """Short, user-facing description of a provider error (never includes the key)."""
    msg = " ".join(str(e).split())
    for marker in ("API key not valid", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "NOT_FOUND", "UNAVAILABLE",
                   "DEADLINE_EXCEEDED", "INVALID_ARGUMENT"):
        if marker in msg:
            i = msg.index(marker)
            return f"{type(e).__name__}: {msg[max(0, i - 20): i + 220]}"
    return f"{type(e).__name__}: {msg[:240]}"


def api_key(cfg):
    for name in cfg.get("llm", {}).get("api_key_env", ["GEMINI_API_KEY", "GOOGLE_API_KEY"]):
        if os.environ.get(name):
            return os.environ[name]
    return None


class Analyst:
    def __init__(self, rd, cfg):
        self.rd, self.cfg = rd, cfg
        self.llm = cfg.get("llm", {})
        self.key = api_key(cfg)

    @property
    def provider(self):
        return f"gemini ({self.llm.get('model')})" if self.key else "deterministic (no API key configured)"

    def _generate(self, client, **kw):
        """generate_content on the configured model; on NOT_FOUND (model retired / not available to this key) try the
        fallback models in order and remember the one that works for this session."""
        models = [self.llm["model"]] + [m for m in self.llm.get("fallback_models", []) if m != self.llm["model"]]
        err = None
        for m in models:
            try:
                r = client.models.generate_content(model=m, **kw)
                if m != self.llm["model"]:
                    self.llm = dict(self.llm, model=m)  # later calls (tool loop) go straight to the working model
                return r
            except Exception as e:
                if "NOT_FOUND" not in str(e) and "404" not in str(e):
                    raise
                err = e
        raise err

    def _client(self):
        from google import genai
        return genai.Client(api_key=self.key)

    # ---------------- summary ----------------
    def _cache_paths(self):
        return [os.path.join(self.rd.dir, "ai", "summary.json"),
                os.path.join(ROOT, "data", "ai_cache", self.rd.run_id, "summary.json")]

    def cached_summary(self):
        for p in self._cache_paths():
            try:
                with open(p) as f:
                    return json.load(f)
            except (OSError, ValueError):
                continue
        return None

    def summary(self, refresh=False):
        c = self.cached_summary()
        if c and not refresh and (c.get("provider", "").startswith("gemini") or not self.key):
            return c
        s = self.deterministic_summary()
        if self.key:
            try:
                s = self.llm_summary(s)
            except Exception as e:  # provider down / quota / bad output -> keep the deterministic summary
                s["llm_error"] = describe_error(e)
        s["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        for p in self._cache_paths():  # NOTE: run folder first; fall back to an app cache if it is read-only
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p + ".tmp", "w") as f:
                    json.dump(s, f, indent=2)
                os.replace(p + ".tmp", p)
                break
            except OSError:
                continue
        return s

    def _facts(self):
        t = Tools(self.rd)
        return t, t.get_overview(), t.list_alerts()

    def deterministic_summary(self):
        t, o, alerts = self._facts()
        dur = o["duration_s"]
        cls = o["classes"]
        veh = {k: v for k, v in cls.items() if k in VEHICLES}
        veh_txt = ", ".join(f"{v['identities']} {k}{'s' if v['identities'] != 1 else ''}" for k, v in veh.items())
        start = t.start
        objects = (f"Over {vtime(dur)} of footage (simulated clock {fmt_clock(start)}–{fmt_clock(start + dur)}), the "
                   f"system tracked about {o['person_identities']} distinct people ({o['person_tracks']} raw tracks)"
                   + (f" and {veh_txt}." if veh_txt else " and no vehicles."))
        et = o["event_types"]
        act = []
        if et.get("group_formed"):
            act.append(f"{et['group_formed']} group(s) of people formed")
        if et.get("became_stationary"):
            act.append(f"{et['became_stationary']} stationary periods began")
        if et.get("returned"):
            act.append(f"{et['returned']} returning-vehicle candidate(s) (unconfirmed)")
        activity = ("Activity: " + "; ".join(act) + ".") if act else "No notable group or dwell activity was logged."
        by_rule = {}
        for a in alerts:
            by_rule.setdefault(a["rule_id"], []).append(a)
        if alerts:
            parts = [f"{len(v)}× {RULE_INFO.get(k, (k,))[0].lower()} (first at {v[0]['first']['clock']}, "
                     f"video {v[0]['first']['video']})" for k, v in sorted(by_rule.items())]
            alert_txt = f"The rule engine raised {len(alerts)} alert(s): " + "; ".join(parts) + "."
        else:
            alert_txt = "The rule engine raised no alerts."
        behav = [a for a in alerts if a["rule_id"] in ("B01", "B03", "B04", "B05", "B06")]
        if behav:
            review = ("Human review suggested for potentially suspicious activity: " + "; ".join(
                f"alert #{a['alert_id']} ({a['title'].lower()}) at {a['first']['clock']}, {a['region']}" for a in behav[:5])
                + ".")
            needs = True
        elif alerts:
            review = ("Only presence / drone-health alerts fired; review is optional (after-hours presence is "
                      "flagged for any visible person on the simulated night clock).")
            needs = False
        else:
            review, needs = "Nothing in this run needs human review.", False
        interp = ("Alerts are threshold rules on observed behaviour (presence time, dwell, proximity); they do not "
                  "establish intent. Person counts are estimates: tracker ids switch under occlusion, so identities "
                  "are linked heuristically.")
        return dict(provider="deterministic", model=None, text=" ".join([objects, alert_txt, review]),
                    observed=[objects, activity, alert_txt], interpretation=interp, review=review, needs_review=needs,
                    evidence_frames=[a["evidence_frames"][0] for a in alerts if a["evidence_frames"]][:3],
                    tool_calls=t.calls)

    def _evidence_images(self, alerts, n):
        order = sorted(alerts, key=lambda a: (a["severity"] != "high", a["rule_id"] in ("B02", "T01", "T02"),
                                              a["first"]["video_s"]))
        picked = []
        for a in order:
            for fid in a["evidence_frames"][:1]:
                r = self.rd.q("SELECT frame_id, video_ts, thumb_path FROM frames WHERE frame_id=?", (fid,))
                p = self.rd.thumb_abspath(r[0]["thumb_path"]) if r else None
                if p and len(picked) < n:
                    picked.append((a, fid, p))
        return picked

    def llm_summary(self, base):
        from google.genai import types
        t, o, alerts = self._facts()
        key_events = t.list_events(event_type="group_formed") + t.list_events(event_type="enter", class_name="car") + \
            t.list_events(event_type="enter", class_name="truck") + t.list_events(event_type="returned")
        ctx = dict(overview=o, alerts=alerts, key_events=key_events, telemetry=t.telemetry_summary())
        imgs = self._evidence_images(alerts, int(self.llm.get("max_evidence_images", 3)))
        parts = [f"Run data (JSON):\n{json.dumps(ctx, default=str)[:30000]}\n\nWrite a 2-4 sentence summary of this "
                 "video for a security operator: what objects appeared, what meaningful activity occurred, which "
                 "rule-triggered alerts occurred (with clock times), and whether anything needs human review. "
                 "Then separate facts from interpretation. Return JSON with keys: summary (string, 2-4 sentences), "
                 "observed_facts (list of short strings, each directly supported by the data), interpretation "
                 "(string, cautious), needs_review (bool), review_reason (string)."]
        for a, fid, p in imgs:
            parts.append(f"Evidence keyframe: frame {fid} for alert #{a['alert_id']} ({a['title']}) at "
                         f"{a['first']['clock']}.")
            with open(p, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(), mime_type="image/jpeg"))
        client = self._client()  # NOTE: keep a reference; a temporary client is closed before the request is sent
        resp = self._generate(
            client, contents=parts,
            config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2,
                                               response_mime_type="application/json"))
        d = json.loads(resp.text)
        if not isinstance(d.get("summary"), str) or not d["summary"].strip():
            raise ValueError("LLM returned no summary")
        return dict(base, provider="gemini", model=self.llm["model"], text=d["summary"].strip(),
                    observed=[str(x) for x in d.get("observed_facts", [])][:8] or base["observed"],
                    interpretation=str(d.get("interpretation") or base["interpretation"]),
                    needs_review=bool(d.get("needs_review", base["needs_review"])),
                    review=str(d.get("review_reason") or base["review"]),
                    evidence_frames=[fid for _, fid, _ in imgs] or base["evidence_frames"],
                    tool_calls=t.calls, deterministic_text=base["text"])

    # ---------------- questions ----------------
    def ask(self, question, history=None):
        """Returns dict(text, provider, tool_calls, evidence_frames, alert_ids)."""
        question = (question or "").strip()[:500]
        if not question:
            return dict(text="Please type a question.", provider="none", tool_calls=[], evidence_frames=[])
        if self.key:
            try:
                return self._ask_llm(question, history or [])
            except Exception as e:
                r = self._ask_rules(question)
                r["text"] = f"(Gemini unavailable: {describe_error(e)}; answered by the offline analyst.)\n\n" + r["text"]
                return r
        return self._ask_rules(question)

    def _ask_llm(self, question, history):
        """Manual tool-calling loop. NOTE: explicit declarations + our own loop instead of the SDK's automatic
        function calling, so we control exactly what schema is sent and which functions can run."""
        from google.genai import types
        t = Tools(self.rd)
        convo = "".join(f"{m['role']}: {m['content'][:600]}\n" for m in history[-6:])
        prompt = (f"Earlier conversation:\n{convo}\n" if convo else "") + f"Question: {question}"
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM, temperature=0.1, tools=[types.Tool(function_declarations=t.declarations())],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        client = self._client()  # NOTE: keep a reference; a temporary client is closed before the request is sent
        resp = None
        for _ in range(int(self.llm.get("max_tool_calls", 6)) + 1):
            resp = self._generate(client, contents=contents, config=config)
            calls = resp.function_calls or []
            if not calls:
                break
            contents.append(resp.candidates[0].content)  # keeps the model's turn (incl. thought signatures)
            parts = [types.Part.from_function_response(name=c.name, response={"result": t.run(c.name, c.args)})
                     for c in calls]
            contents.append(types.Content(role="user", parts=parts))
        text = ((resp.text if resp is not None else "") or "").strip() or \
            "I could not find an answer in this run's data."
        ev, aids = self._evidence_from(t.calls, text)
        return dict(text=text, provider=self.provider, tool_calls=t.calls, evidence_frames=ev, alert_ids=aids)

    def test_connection(self):
        """One tiny request, no run data: returns (ok, message). Used by the dashboard's diagnostics button."""
        if not self.key:
            return False, "No GEMINI_API_KEY / GOOGLE_API_KEY found in the environment or Streamlit secrets."
        try:
            client = self._client()
            r = self._generate(client, contents="Reply with the single word OK.")
            return True, f"Gemini answered: {(r.text or '').strip()[:40]!r} (model {self.llm['model']})"
        except Exception as e:
            return False, describe_error(e)

    def _evidence_from(self, calls, text):
        aids = [int(c["args"]["alert_id"]) for c in calls if c["tool"] == "get_alert" and "alert_id" in c["args"]]
        aids += [int(x) for x in re.findall(r"alert\s*#?\s*(\d+)", text, re.I)]
        aids = list(dict.fromkeys(a for a in aids if self.rd.alert(a)))
        ev = []
        for a in aids[:3]:
            ev += self.rd.alert(a)["evidence"][:3]
        return ev, aids

    def _ask_rules(self, q):
        """Offline analyst: maps common questions onto the same allowlisted tools."""
        t, ql = Tools(self.rd), q.lower()
        out, ev, aids = [], [], []
        classes = [c for c in ("person", "car", "truck", "bus", "motorcycle", "bicycle") if c in ql]
        if "people" in ql or "persons" in ql:
            classes.append("person")
        m_alert = re.search(r"alert\s*#?\s*(\d+)", ql)
        m_rule = re.search(r"\b([bt]0\d)\b", ql)
        m_track = re.search(r"(?:track|identity|id)\s*#?\s*(\d+)", ql)
        if m_alert:
            a = t.get_alert(int(m_alert.group(1)))
            if "error" in a:
                out.append(a["error"] + ".")
            else:
                aids.append(a["alert_id"])
                ev += a["evidence_frames"]
                out.append(f"Alert #{a['alert_id']} — {a['title']} ({a['severity']}), "
                           f"{a['first']['clock']}–{a['last']['clock']} (video {a['first']['video']}–"
                           f"{a['last']['video']}), {a['region']}. {a['message']}. Rule: {a['rule_logic']} "
                           f"Evidence frames: {', '.join(map(str, a['evidence_frames']))}.")
        elif m_rule or "loiter" in ql or ("near" in ql and ("vehicle" in ql or "car" in ql or "parked" in ql)):
            rid = m_rule.group(1).upper() if m_rule else ("B01" if "loiter" in ql else "B03")
            al = t.list_alerts(rid)
            info = t.explain_rule(rid)
            if not al:
                out.append(f"No {info.get('title', '').lower()} alerts in this run. Rule: {info.get('logic', '')}")
            else:
                out.append(f"{len(al)} {info['title'].lower()} alert(s). Rule: {info['logic']}")
                for a in al:
                    aids.append(a["alert_id"])
                    ev += a["evidence_frames"][:2]
                    out.append(f"• #{a['alert_id']} {a['first']['clock']}–{a['last']['clock']} (video "
                               f"{a['first']['video']}), {a['region']}: {a['message']}.")
            if rid == "B03" or "near" in ql:
                f = t.search_frames(near_vehicle=True, limit=1)
                out.append(f"Frame index: {f['matching_frames']} indexed frames show a person within reach of a "
                           f"vehicle ({f['with_images']} with stored images). Proximity alone does not show "
                           "interaction with the vehicle.")
        elif m_track:
            r = t.get_track(int(m_track.group(1)))
            if "error" in r:
                out.append(r["error"] + ".")
            else:
                segs = r["segments"]
                out.append(f"Track {m_track.group(1)} belongs to identity #{r['identity']} ({segs[0]['class_name']}), "
                           f"{len(segs)} tracker segment(s) from {segs[0]['first']} to {segs[-1]['last']}.")
                out += [f"• {e['at']['clock']} — {e['message']}" for e in r["events"][:12]]
        elif "how many" in ql or "count" in ql or "number of" in ql:
            c = t.count_objects()
            want = classes or (list(VEHICLES) if "vehicle" in ql else list(c))
            if "vehicle" in ql and not classes:
                want = [k for k in c if k in VEHICLES]
            for k in want:
                v = c.get(k)
                if v:
                    out.append(f"{k}: about {v['identities']} distinct (from {v['tracks']} raw tracks).")
                else:
                    out.append(f"{k}: none tracked in this run.")
            out.append("Identities are estimates: tracks are linked when a tracker id changes for the same object.")
        elif any(w in ql for w in ("when", "enter", "arriv", "appear")) and (classes or "vehicle" in ql):
            want = classes or [k for k in t.count_objects() if k in VEHICLES]
            for c in want:
                evs = t.list_events(event_type="enter", class_name=c, limit=10)
                evs = [e for e in evs if "at" in e]
                if not evs:
                    out.append(f"No {c} entered view in this run.")
                for e in evs:
                    ev.append(e["frame_id"])
                    out.append(f"• {e['at']['clock']} (video {e['at']['video']}) — {e['message']}")
        elif any(w in ql for w in ("alert", "incident", "suspicious", "flag")):
            al = t.list_alerts()
            out.append(f"{len(al)} alert(s) from the rule engine:" if al else "No alerts in this run.")
            for a in al:
                aids.append(a["alert_id"])
                out.append(f"• #{a['alert_id']} {a['severity'].upper()} {a['title']} at "
                           f"{a['first']['clock']} (video {a['first']['video']})" + (f", {a['region']}" if a["region"] else "")
                           + (f", {a['updates']} updates" if a["updates"] else ""))
        elif any(w in ql for w in ("battery", "signal", "telemetry", "drone health", "link")):
            s = t.telemetry_summary()
            if "note" in s:
                out.append(s["note"])
            else:
                out.append(f"Telemetry ({s['source']['source']}): {s['samples']} samples; battery "
                           f"{s['battery'][0]:.0f}–{s['battery'][1]:.0f}%, signal {s['signal'][0]:.0f}–"
                           f"{s['signal'][1]:.0f}%. Status changes: " + ", ".join(
                               f"{c['at']['clock']} {c['status']}" for c in s["status_changes"]) + ".")
        elif any(w in ql for w in ("what happened", "summary", "summar", "overview", "describe")):
            s = self.deterministic_summary()
            out.append(s["text"])
            ev += s["evidence_frames"]
            t.calls += s["tool_calls"]
        else:
            out.append("The offline analyst understands questions like: “What happened in this video?”, “How many "
                       "vehicles appeared?”, “When did the car enter?”, “Were any people loitering?”, “Which alerts "
                       "were generated?”, “Show evidence for alert 5”, “What happened near the parked vehicle?”, "
                       "“Track 60”. Set GEMINI_API_KEY for free-form questions.")
        return dict(text="  \n".join(out), provider="deterministic", tool_calls=t.calls,
                    evidence_frames=list(dict.fromkeys(ev))[:6], alert_ids=aids)
