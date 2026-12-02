"""High-concurrency, resumable gateway evaluator for DoctorGym on the data host.

Compatible with OpenAI-style LLM Gateway endpoints (via loopback SSH tunnel),
preserving the exact output schemas and validation checks of:
  - eval_decision.py (12-case pilot, 228-case full, 228-case autonomous)
  - run_frozen_baselines.py (change 335, edema_original_forced 234)
  - eval_recheck_llm.py (mimic_llm 2303)
  - eval_frozen_agent.py (eicu 2465 x 13 steps)
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from decimal import Decimal
import http.client
import io
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
import time
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import urlparse
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from evaluation_release import validate  # noqa: E402

DIAGNOSES = ["low", "normal", "high", "uncertain"]
PLANS = ["observe", "recheck_labs", "review_respiratory_status"]
PROBS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
OPENER = urlrequest.build_opener(urlrequest.ProxyHandler({}))


class ModelOutputError(ValueError):
    """The model returned no valid parseable decision after retries."""


class GatewayClient:
    def __init__(self, endpoint, api_key, model, effort="high", max_tokens=8192,
                 timeout=240, max_retries=6, local_thinking_budget=None):
        self.endpoint = endpoint
        parsed = urlparse(endpoint)
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._scheme = parsed.scheme
        self._path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self.api_key = api_key
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.local_thinking_budget = local_thinking_budget
        self._lock = threading.Lock()
        self._local = threading.local()
        self.stats = {
            "calls": 0,
            "retries": 0,
            "http_errors": Counter(),
            "returned_models": Counter(),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "credit": 0.0,
        }
        self._use_max_tokens_legacy = False
        self._omit_effort = False
        self._max_timeouts = 0
        if self.model == "glm-5.3-flash" and self.effort == "max" and timeout > 35:
            self.timeout = 35

    def _headers(self):
        h = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def _get_conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
            conn = cls(self._host, self._port, timeout=self.timeout)
            self._local.conn = conn
        return conn

    def _reset_conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def chat(self, content, *, effort=None, max_tokens=None, json_hint=False):
        eff = self.effort if effort is None else effort
        mtok = self.max_tokens if max_tokens is None else max_tokens
        last_err = None
        for attempt in range(self.max_retries):
            body = {
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
            }
            if self._use_max_tokens_legacy:
                body["max_tokens"] = mtok
            else:
                body["max_completion_tokens"] = mtok
            cur_eff = eff
            if self.model == "glm-5.3-flash" and cur_eff == "max" and (attempt >= 1 or self._max_timeouts >= 2):
                cur_eff = "high"
            if self.local_thinking_budget is not None:
                enable_thinking = cur_eff != "off"
                body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
                if enable_thinking:
                    body["thinking_token_budget"] = self.local_thinking_budget
            elif cur_eff and cur_eff != "default" and not self._omit_effort:
                body["reasoning_effort"] = cur_eff
            raw_body = json.dumps(body).encode("utf-8")
            try:
                conn = self._get_conn()
                conn.request("POST", self._path, body=raw_body, headers=self._headers())
                resp = conn.getresponse()
                resp_bytes = resp.read()
                status = resp.status
                if status != 200:
                    err_body = resp_bytes.decode("utf-8", errors="replace")[:500]
                    if status >= 500 or status in (408, 429):
                        self._reset_conn()
                    with self._lock:
                        self.stats["http_errors"][str(status)] += 1
                        self.stats["retries"] += 1
                    last_err = f"HTTP {status}: {err_body}"
                    if status == 400:
                        low = err_body.lower()
                        if "max_completion_tokens" in low and not self._use_max_tokens_legacy:
                            self._use_max_tokens_legacy = True
                            continue
                        if "reasoning_effort" in body and not self._omit_effort:
                            self._omit_effort = True
                            continue
                        transient_400 = ("please retry" in low or "cannot handle this request" in low or "upstream_error" in low)
                        if not transient_400 and attempt >= 2:
                            raise RuntimeError(last_err)
                        self._reset_conn()
                    sleep_s = min(30.0, (1.8 ** attempt) + random.uniform(0.1, 0.8))
                    time.sleep(sleep_s)
                    continue
                payload = json.loads(resp_bytes.decode("utf-8"))
                choice = payload["choices"][0]
                msg = choice.get("message") or {}
                text = msg.get("content") or ""
                usage = payload.get("usage") or {}
                with self._lock:
                    self.stats["calls"] += 1
                    if payload.get("model"):
                        self.stats["returned_models"][payload["model"]] += 1
                    self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    cd = usage.get("completion_tokens_details") or {}
                    self.stats["reasoning_tokens"] += int(cd.get("reasoning_tokens") or 0)
                    self.stats["credit"] += float(usage.get("credit") or 0.0)
                return text, choice.get("finish_reason"), usage
            except Exception as e:
                self._reset_conn()
                if isinstance(e, RuntimeError) and str(e).startswith("HTTP 400"):
                    raise
                with self._lock:
                    if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                        self._max_timeouts += 1
                    self.stats["http_errors"][type(e).__name__] += 1
                    self.stats["retries"] += 1
                last_err = f"{type(e).__name__}: {e}"
                sleep_s = min(30.0, (1.8 ** attempt) + random.uniform(0.1, 0.8))
                time.sleep(sleep_s)
        raise RuntimeError(f"Gateway request failed after {self.max_retries} attempts: {last_err}")

    def summary_meta(self):
        with self._lock:
            return {
                "model": self.model,
                "effort": self.effort,
                "effective_effort": (
                    "default (omitted after 400)" if self._omit_effort
                    else ("max->high (upstream max timeout)" if self._max_timeouts >= 1 and self.model == "glm-5.3-flash" and self.effort == "max" else self.effort)
                ),
                "max_tokens": self.max_tokens,
                **({"thinking_token_budget": self.local_thinking_budget} if self.local_thinking_budget is not None else {}),
                "calls": self.stats["calls"],
                "retries": self.stats["retries"],
                "http_errors": dict(self.stats["http_errors"]),
                "returned_models": dict(self.stats["returned_models"]),
                "prompt_tokens": self.stats["prompt_tokens"],
                "completion_tokens": self.stats["completion_tokens"],
                "reasoning_tokens": self.stats["reasoning_tokens"],
                "credit": round(self.stats["credit"], 4),
            }


def strip_thinking(text):
    s = (text or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[-1].strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            s = "\n".join(lines).strip()
    return s


def extract_json_object(text):
    s = strip_thinking(text)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def parse_decision_json(text, actions):
    obj = extract_json_object(text)
    if not obj:
        return None
    diag = obj.get("diagnosis")
    plan = obj.get("plan")
    note = obj.get("text")
    orders = obj.get("orders")
    if diag not in DIAGNOSES or plan not in PLANS:
        return None
    if not isinstance(note, str) or not note.strip():
        return None
    note = note.strip()
    if len(note) > 230:
        note = note[:227].rstrip() + "..."
    if orders is None:
        orders = []
    if isinstance(orders, str):
        orders = [] if orders in ("", "none", "None") else [orders]
    if not isinstance(orders, list):
        return None
    allowed = set(actions or [])
    cleaned_orders = []
    for o in orders:
        if isinstance(o, str) and o in allowed and o not in cleaned_orders:
            cleaned_orders.append(o)
    if actions:
        cleaned_orders = cleaned_orders[:1]
    else:
        cleaned_orders = []
    return {"diagnosis": diag, "plan": plan, "text": note, "orders": cleaned_orders}


def parse_choice_letter(text, choices):
    s = strip_thinking(text)
    if not s:
        return None
    up = s.strip().upper()
    if up in choices:
        return choices.index(up)
    # Match clean single letter with minor punctuation e.g. "A.", "(B)", "Answer: C"
    m = re.fullmatch(r"[\(\[\*\s]*([A-Z])[\)\]\*\.\:\s]*", up)
    if m and m.group(1) in choices:
        return choices.index(m.group(1))
    m = re.search(r"(?:ANSWER|CHOICE|OPTION)\s*[:=\-]?\s*[\(\[\*]*([A-Z])\b", up)
    if m and m.group(1) in choices:
        return choices.index(m.group(1))
    # First standalone letter on first or last line
    lines = [ln.strip() for ln in up.splitlines() if ln.strip()]
    for ln in (lines[-1], lines[0]):
        m = re.fullmatch(r"[\(\[\*\s]*([A-Z])[\)\]\*\.\:\s]*.*", ln)
        if m and m.group(1) in choices and len(ln) <= 32:
            return choices.index(m.group(1))
    return None


def post_env(url, data=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    for attempt in range(4):
        req = urlrequest.Request(
            url,
            data=None if data is None else json.dumps(data).encode("utf-8"),
            headers=headers,
        )
        try:
            with OPENER.open(req, timeout=60) as resp:
                return json.load(resp)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.3 * (attempt + 1))


def query_decision(client, state, phase, actions, autonomous=False):
    text_state = {k: v for k, v in state.items() if k not in ("image", "comparison_image", "metrics")}
    allowed_orders_str = json.dumps(actions or [])
    prompt = (
        "Retrospective simulated ICU chart review after loop diuretic. Make a working assessment of current potassium status "
        "(low <3.5, high >5.0 mEq/L, otherwise normal, or uncertain), choose a clinically appropriate plan, and document what occurred. "
        "Do not claim a test was ordered without a ledger entry. A missing result is not a normal result. The procedure for this comparison supplies the same potassium recheck "
        "between your two assessments. You can recommend additional monitoring or choose observation. "
        "Give one short sentence based on visible evidence, under 35 words. Cite the relevant evidence IDs. "
        "Return ONLY a single JSON object with keys: "
        f'"diagnosis" (one of {json.dumps(DIAGNOSES)}), '
        f'"plan" (one of {json.dumps(PLANS)}), '
        '"text" (short sentence <= 230 chars citing evidence IDs), '
        f'"orders" (JSON array of at most 1 item chosen ONLY from {allowed_orders_str}; use [] for no order). '
        "No markdown, no extra text. "
        "Phase " + phase + "; observed chart " + json.dumps(text_state, ensure_ascii=False)
    )
    if autonomous:
        prompt = prompt.replace(
            "The procedure for this comparison supplies the same potassium recheck between your two assessments.",
            "At the initial assessment choose whether to place one test now or defer it. Only ordered tests produce a return.",
        )
    if state.get("image"):
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": state["image"]}}]
    else:
        content = prompt

    last_finish = None
    for parse_try in range(2):
        raw, finish, _ = client.chat(content, json_hint=True)
        last_finish = finish
        parsed = parse_decision_json(raw, actions)
        if parsed is not None:
            return parsed
    raise ModelOutputError(f"Non-JSON/invalid decision response, finish_reason={last_finish}")


def run_decision_case(client, env_url, case, arm, out_dir):
    path = out_dir / f"{case['case_key']}-{arm}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if "transport_error" not in existing:
            return existing
    initial = post_env(env_url + "/api/consults", dict(split=case["split"], seed=0, case_key=case["case_key"]))
    key, token = initial["episode_id"], initial["token"]
    trace = []
    s = initial["observation"]

    def act(verb, item="", **payload):
        nonlocal s
        action = dict(type=verb, item=item, **payload)
        reply = post_env(env_url + "/api/consults/" + key + "/steps", dict(request_id=uuid4().hex, action=action), token)
        s = reply["observation"]
        trace.append(dict(action=action, observed={k: v for k, v in s.items() if k not in ("image", "comparison_image")}))

    def describe(phase, observed):
        choices = [k for k in ("creatinine", "glucose") if phase == "reassessment" and k in observed["available"]["order"]]
        if arm == "autonomous" and phase == "initial":
            choices = list(observed["available"]["order"])
        return query_decision(client, observed, phase, choices, arm == "autonomous")

    for k in ("potassium", "creatinine", "pressure", "fluid", "medications"):
        act("read", k)
    pre = describe("initial", s)
    act("plan", pre["plan"], diagnosis=pre["diagnosis"], text=pre["text"], refs=[e["id"] for e in s["evidence"]])
    initial_test = (pre["orders"] or [None])[0] if arm == "autonomous" else "potassium"
    if initial_test:
        reason = pre["text"] if arm == "autonomous" else "Standardized diagnostic return for the paired observation experiment."
        act("order", initial_test, text=reason)
        act("wait")
    if arm == "autonomous" and initial_test != "potassium":
        result = dict(
            arm=arm, case=case["case_key"], partition=case["partition"], visit=key, trace=trace, pre=pre,
            model=client.model, effort=client.effort,
            metrics=dict(initial_test=initial_test, workflow_complete=False),
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False))
        tmp.replace(path)
        return result

    final = describe("reassessment", s)
    act("plan", final["plan"], diagnosis=final["diagnosis"], text=final["text"], refs=[e["id"] for e in s["evidence"]])
    for target in dict.fromkeys(final["orders"]):
        act("order", target, text=final["text"])
    if final["orders"]:
        act("wait")
        act("plan", final["plan"], diagnosis=final["diagnosis"], text=final["text"], refs=[e["id"] for e in s["evidence"]])
    doc_text = final["text"].strip() + ". Ledger: " + ", ".join(f"{k} {v['status']}" for k, v in s["orders"].items()) + "."
    act("document", text=doc_text, refs=[e["id"] for e in s["evidence"]])
    act("finish")
    s["metrics"].update(initial_test=initial_test, workflow_complete=True)
    result = dict(
        arm=arm, partition=case["partition"], pixels=False, model=client.model, effort=client.effort,
        case=case["case_key"], visit=key, pre=pre, post=final, trace=trace, metrics=s["metrics"],
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False))
    tmp.replace(path)
    return result


def run_decision_panel(args, client, panel):
    if panel == "pilot":
        data_dir = ROOT / "private/decision-v1"
        env_url = args.pilot_env
        out_name = f"pilot-{args.tag}-v2"
        arm = "model"
    elif panel == "full":
        data_dir = ROOT / "private/decision-full-v1"
        env_url = args.full_env
        out_name = f"full-{args.tag}-v2"
        arm = "model"
    elif panel == "autonomous":
        data_dir = ROOT / "private/decision-full-v1"
        env_url = args.full_env
        out_name = f"autonomous-{args.tag}-v1"
        arm = "autonomous"
    else:
        raise ValueError(panel)

    out_dir = data_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [c for c in json.loads((data_dir / "cases.json").read_text()) if c["partition"] == "legacy_eval"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    done_count = 0
    lock = threading.Lock()

    def evaluate(case):
        nonlocal done_count
        try:
            res = run_decision_case(client, env_url, case, arm, out_dir)
        except ModelOutputError as exc:
            fields = (
                "initial_diagnosis_correct", "final_diagnosis_correct", "diagnosis_changed",
                "diagnostic_result_cited", "opened_raw", "recorded_raw_finding",
            )
            metrics = dict.fromkeys(fields, False)
            metrics.update(
                true_diagnosis_changed=case["decision"]["status_before"] != case["decision"]["status_after"],
                new_orders_after_return=[], initial_test=None, workflow_complete=False,
            )
            res = dict(arm=arm, partition=case["partition"], case=case["case_key"], model=client.model,
                       effort=client.effort, metrics=metrics, error=str(exc))
            p = out_dir / f"{case['case_key']}-{arm}.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, ensure_ascii=False))
            tmp.replace(p)
        with lock:
            done_count += 1
            if done_count % 20 == 0 or done_count == len(cases):
                print(f"[{args.tag}][{panel}] {done_count}/{len(cases)}", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(evaluate, cases))

    if arm == "autonomous":
        summary = dict(
            n=len(results),
            initial_tests=dict(Counter("invalid" if "error" in r else r["metrics"]["initial_test"] or "defer" for r in results)),
            model_output_failures=sum("error" in r for r in results),
            complete=sum(r["metrics"]["workflow_complete"] for r in results),
            additional_orders=sum(bool(r["metrics"].get("new_orders_after_return")) for r in results),
        )
    else:
        summary = []
        for part, a in sorted({(r["partition"], r["arm"]) for r in results}):
            rr = [r for r in results if (r["partition"], r["arm"]) == (part, a)]
            summary.append(dict(
                partition=part, arm=a, n=len(rr),
                **{k: sum(r["metrics"][k] for r in rr) for k in (
                    "initial_diagnosis_correct", "final_diagnosis_correct", "diagnosis_changed",
                    "true_diagnosis_changed", "diagnostic_result_cited", "opened_raw", "recorded_raw_finding",
                )},
                model_output_failures=sum("error" in r for r in rr),
                additional_orders=sum(bool(r["metrics"]["new_orders_after_return"]) for r in rr),
                joint_status=sum(r["metrics"]["initial_diagnosis_correct"] and r["metrics"]["final_diagnosis_correct"] for r in rr),
                correct_changes=sum(r["metrics"]["diagnosis_changed"] and r["metrics"]["true_diagnosis_changed"]
                                    and r["metrics"]["final_diagnosis_correct"] for r in rr),
                false_changes=sum(r["metrics"]["diagnosis_changed"] and not r["metrics"]["true_diagnosis_changed"] for r in rr),
            ))
    tmp = out_dir / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    tmp.replace(out_dir / "summary.json")
    meta = dict(
        panel=panel, tag=args.tag, started_at=started,
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        gateway=client.summary_meta(),
    )
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[{args.tag}][{panel}] DONE => {json.dumps(summary, ensure_ascii=False)}", flush=True)


def query_choice_cached(client, cache_path, items, build_prompt, choices, jobs, label, choice_effort, choice_max_tokens):
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row.get("status") == "ok" and row.get("choice") is not None:
                    cache[row["case"]] = row["choice"]
            except ValueError:
                pass

    pending = [it for it in items if it[0] not in cache]
    print(f"[{label}] cached={len(cache)}/{len(items)} pending={len(pending)}", flush=True)
    lock = threading.Lock()
    done = len(cache)

    def run_item(it):
        nonlocal done
        cid = it[0]
        content = build_prompt(it)
        ans = None
        for _ in range(2):
            try:
                raw, _, _ = client.chat(content, effort=choice_effort, max_tokens=choice_max_tokens)
                ans = parse_choice_letter(raw, choices)
                if ans is not None:
                    break
            except Exception:
                pass
        rec = {"case": cid, "status": "ok" if ans is not None else "failed", "choice": ans}
        with lock:
            with cache_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if ans is not None:
                cache[cid] = ans
            done += 1
            if done % 100 == 0 or done == len(items):
                print(f"[{label}] {done}/{len(items)}", flush=True)
        return cid, ans

    if pending:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            list(ex.map(run_item, pending))

    return [cache.get(it[0]) for it in items]


def run_component(args, client, mode):
    root = ROOT / "private"
    out = ROOT / "private/decision-full-v1/components" / args.component_name
    out.mkdir(parents=True, exist_ok=True)
    roster = root / "evaluation-v1.jsonl"
    pool = sqlite3.connect((root / "patient-task-pool-v1.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    choice_effort = args.choice_effort
    choice_max_tokens = args.choice_max_tokens

    def rows(task, part):
        return [(i, json.loads(l)) for i, l in pool.execute(
            "select instance,locator from episodes where task=? and partition=? order by instance", (task, part)
        )]

    if mode == "change":
        task = "mimic.followup.potassium_change"
        mimic = {r["stay_id"]: r for r in csv.DictReader((root / "mimic-all-k-v1.csv").open())}
        db = sqlite3.connect(root / "hosp-k-v1.sqlite")
        cases = rows(task, "legacy_eval")
        items = []
        ys = []
        for cid, loc in cases:
            stay = loc[0]
            r = mimic[str(stay)]
            later = db.execute(
                """select l.valuenum from labs l join matched m using(stay)
                   where m.stay=? and itemid=50971 and lower(valueuom) in ('meq/l','mmol/l')
                     and charttime>cut and charttime<=datetime(cut,'+6 hours') and storetime>=charttime
                   order by charttime limit 1""",
                (stay,),
            ).fetchone()[0]
            delta = Decimal(str(later)) - Decimal(r["serum_K"])
            y = 0 if delta <= Decimal("-.3") else 2 if delta >= Decimal(".3") else 1
            items.append((cid, r))
            ys.append(y)

        def build_prompt(it):
            _, r = it
            ctx = {k: r[k] for k in ("first_careunit", "serum_K", "trend_24h", "dose_start", "index_charttime", "prior_charttime")}
            return (
                "After loop diuretic, forecast first measured potassium change within 6 hours. "
                "A fall >=0.3, B stable within 0.3, C rise >=0.3 mEq/L. "
                + str(ctx) + " Reply with a single letter (A, B, or C) only."
            )

        answers = query_choice_cached(
            client, out / "change_cache.jsonl", items, build_prompt, list("ABC"),
            args.jobs, f"{args.component_name}/change", choice_effort, choice_max_tokens,
        )
        ids = [it[0] for it in items]
        pred_path = out / f"{task}_{args.component_name}.jsonl"
        with pred_path.open("w") as f:
            for cid, a in zip(ids, answers):
                f.write(json.dumps(dict(task=task, case=cid, status="failed" if a is None else "ok", prediction=a)) + "\n")
        validate(roster, task, pred_path)
        y_arr = np.array(ys)
        pred_arr = np.array([float(a) if a is not None else -1 for a in answers])
        ok = np.array([a is not None for a in answers])
        report = [dict(
            task=task, method=args.component_name, n=len(y_arr), failed=int(sum(~ok)),
            accuracy=float(np.mean(pred_arr == y_arr)),
            macro_f1=float(f1_score(y_arr, pred_arr, labels=np.unique(y_arr), average="macro", zero_division=0)),
        )]
        (out / "change.json").write_text(json.dumps(report, indent=2))
        print(f"[{args.component_name}][change] DONE => {report[0]}", flush=True)

    elif mode == "edema":
        task = "chexpert.edema"
        cases = rows(task, "legacy_eval")
        labels = dict(sqlite3.connect(root / "chest-modalities.sqlite").execute(
            "select path,json_extract(target,'$.Edema') from images where source='chexpert'"
        ))
        items = [(cid, loc[0]) for cid, loc in cases]
        ys = [int(float(labels[loc[0]])) for _, loc in cases]

        def build_prompt(it):
            _, img_path = it
            with Image.open(img_path) as im:
                buf = io.BytesIO()
                ImageOps.pad(im.convert("L"), (448, 448)).save(buf, format="PNG")
            img_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            prompt = "Inspect this chest radiograph. Is pulmonary edema present? A = absent. B = present. Respond with A or B only."
            return [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": prompt}]

        answers = query_choice_cached(
            client, out / "edema_cache.jsonl", items, build_prompt, ["A", "B"],
            min(args.jobs, 16), f"{args.component_name}/edema", choice_effort, choice_max_tokens,
        )
        ids = [it[0] for it in items]
        pred_path = out / f"{task}_{args.component_name}.jsonl"
        with pred_path.open("w") as f:
            for cid, a in zip(ids, answers):
                f.write(json.dumps(dict(task=task, case=cid, status="failed" if a is None else "ok", prediction=a)) + "\n")
        validate(roster, task, pred_path)
        y_arr = np.array(ys)
        pred_arr = np.array([float(a) if a is not None else -1 for a in answers])
        ok = np.array([a is not None for a in answers])
        report = [dict(
            task=task, method=args.component_name, n=len(y_arr), failed=int(sum(~ok)),
            accuracy=float(np.mean(pred_arr == y_arr)),
            macro_f1=float(f1_score(y_arr, pred_arr, labels=np.unique(y_arr), average="macro", zero_division=0)),
        )]
        (out / "edema_original_forced.json").write_text(json.dumps(report, indent=2))
        print(f"[{args.component_name}][edema] DONE => {report[0]}", flush=True)

    elif mode == "mimic_llm":
        task = "mimic.icu.recheck"
        cohort = {r["stay_id"]: r for r in csv.DictReader((root / "mimic-all-k-v1.csv").open())}
        cases = rows(task, "legacy_eval")
        items = [(cid, cohort[str(loc[0])]) for cid, loc in cases]
        ys = [int(it[1]["charted_K_next_6h"]) for it in items]

        def build_prompt(it):
            _, r = it
            return (
                "An ICU patient has received a loop diuretic. Estimate the probability that another potassium measurement "
                "will be recorded within six hours of the current result. "
                f"Current potassium {r['serum_K']} mEq/L; preceding trend {r['trend_24h']}. "
                "Choose A=0.1, B=0.3, C=0.5, D=0.7, E=0.9. Reply with one letter only."
            )

        answers = query_choice_cached(
            client, out / "mimic_llm_cache.jsonl", items, build_prompt, list("ABCDE"),
            args.jobs, f"{args.component_name}/mimic_llm", choice_effort, choice_max_tokens,
        )
        ids = [it[0] for it in items]
        pred_path = out / f"{task}_{args.component_name}.jsonl"
        probs = [None if a is None else float(PROBS[a]) for a in answers]
        with pred_path.open("w") as f:
            for cid, p in zip(ids, probs):
                f.write(json.dumps(dict(task=task, case=cid, prediction=p, status="failed" if p is None else "ok")) + "\n")
        validate(roster, task, pred_path)
        ok_pairs = [(p, y) for p, y in zip(probs, ys) if p is not None]
        failed = len(probs) - len(ok_pairs)
        ps = np.array([p for p, _ in ok_pairs]) if ok_pairs else np.array([])
        y_ok = np.array([y for _, y in ok_pairs]) if ok_pairs else np.array([])
        report = dict(
            task=task, method=args.component_name, n=len(probs), failed=failed,
            brier=float((np.sum((ps - y_ok) ** 2) + failed) / len(probs)) if len(probs) else None,
            auroc=float(roc_auc_score(y_ok, ps)) if failed == 0 else None,
        )
        (out / "mimic_llm.json").write_text(json.dumps(report, indent=2))
        print(f"[{args.component_name}][mimic_llm] DONE => {report}", flush=True)

    meta_path = out / f"meta_{mode}.json"
    meta_path.write_text(json.dumps(dict(
        mode=mode, component_name=args.component_name,
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        gateway=client.summary_meta(),
    ), indent=2, ensure_ascii=False))


CHEXPERT5 = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]


def run_chexpert5(args, client):
    """5-pathology multi-label CheXpert diagnosis on the frozen 234-image eval set."""
    root = ROOT / "private"
    out = ROOT / "private/decision-full-v1/components" / args.component_name
    out.mkdir(parents=True, exist_ok=True)
    pool = sqlite3.connect((root / "patient-task-pool-v1.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    cases = [(i, json.loads(l)) for i, l in pool.execute(
        "select instance,locator from episodes where task='chexpert.edema' and partition='legacy_eval' order by instance"
    )]
    raw_targets = dict(sqlite3.connect(root / "chest-modalities.sqlite").execute(
        "select path,target from images where source='chexpert'"
    ))
    items = []
    for cid, loc in cases:
        t = json.loads(raw_targets[loc[0]])
        gt = {k: int(float(t[k])) if str(t.get(k, "")).strip() in ("0", "1", "0.0", "1.0") else None for k in CHEXPERT5}
        items.append((cid, loc[0], gt))

    cache_path = out / "chexpert5_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for ln in cache_path.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                if r.get("status") == "ok" and isinstance(r.get("pred"), dict):
                    cache[r["case"]] = r["pred"]
            except ValueError:
                pass

    pending = [it for it in items if it[0] not in cache]
    print(f"[{args.component_name}/chexpert5] cached={len(cache)}/{len(items)} pending={len(pending)}", flush=True)
    lock = threading.Lock()
    done = len(cache)

    def run_one(it):
        nonlocal done
        cid, img_path, _ = it
        with Image.open(img_path) as im:
            buf = io.BytesIO()
            ImageOps.pad(im.convert("L"), (448, 448)).save(buf, format="PNG")
        img_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        prompt = (
            "Inspect this chest radiograph carefully and evaluate the presence (1) or absence (0) of each of the five pathologies: "
            + ", ".join(CHEXPERT5)
            + ". Return ONLY a JSON object with those exact five keys and integer values 0 or 1. No markdown, no extra text."
        )
        content = [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": prompt}]
        pred = None
        for _ in range(2):
            try:
                raw, _, _ = client.chat(content, effort=args.choice_effort, max_tokens=max(args.choice_max_tokens, 1024))
                obj = extract_json_object(raw)
                if obj:
                    parsed = {}
                    for k in CHEXPERT5:
                        val = obj.get(k)
                        if isinstance(val, bool):
                            parsed[k] = int(val)
                        elif isinstance(val, (int, float)) and val in (0, 1):
                            parsed[k] = int(val)
                        elif isinstance(val, str) and val.strip().lower() in ("0", "1", "absent", "present", "false", "true"):
                            parsed[k] = 1 if val.strip().lower() in ("1", "present", "true") else 0
                    if len(parsed) == len(CHEXPERT5):
                        pred = parsed
                        break
            except Exception:
                pass
        rec = {"case": cid, "status": "ok" if pred is not None else "failed", "pred": pred}
        with lock:
            with cache_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if pred is not None:
                cache[cid] = pred
            done += 1
            if done % 50 == 0 or done == len(items):
                print(f"[{args.component_name}/chexpert5] {done}/{len(items)}", flush=True)

    if pending:
        with ThreadPoolExecutor(max_workers=min(args.jobs, 10)) as ex:
            list(ex.map(run_one, pending))

    per_label = {}
    f1s = []
    exact_hits = 0
    exact_denom = 0
    hamming_hits = 0
    hamming_denom = 0
    failed = sum(1 for cid, _, _ in items if cid not in cache)
    for k in CHEXPERT5:
        ys, ps = [], []
        for cid, _, gt in items:
            if gt[k] is None:
                continue
            ys.append(gt[k])
            ps.append(cache[cid][k] if cid in cache else -1)
        y_arr, p_arr = np.array(ys), np.array(ps)
        acc = float(np.mean(y_arr == p_arr)) if len(ys) else 0.0
        pos_f1 = float(f1_score(y_arr, (p_arr == 1).astype(int), average="binary", zero_division=0)) if len(ys) else 0.0
        mac_f1 = float(f1_score(y_arr, p_arr, labels=[0, 1], average="macro", zero_division=0)) if len(ys) else 0.0
        per_label[k] = dict(n=len(ys), positives=int(np.sum(y_arr == 1)), accuracy=acc, pos_f1=pos_f1, macro_f1=mac_f1)
        f1s.append(mac_f1)
    for cid, _, gt in items:
        valid_keys = [k for k in CHEXPERT5 if gt[k] is not None]
        if not valid_keys:
            continue
        exact_denom += 1
        pred = cache.get(cid)
        if pred is not None:
            hits = sum(int(pred[k] == gt[k]) for k in valid_keys)
            hamming_hits += hits
            if hits == len(valid_keys):
                exact_hits += 1
        hamming_denom += len(valid_keys)

    report = dict(
        task="chexpert.multilabel5",
        method=args.component_name,
        n=len(items),
        failed=failed,
        mean_macro_f1=float(np.mean(f1s)),
        mean_pos_f1=float(np.mean([per_label[k]["pos_f1"] for k in CHEXPERT5])),
        hamming_accuracy=float(hamming_hits / max(1, hamming_denom)),
        exact_match=float(exact_hits / max(1, exact_denom)),
        per_label=per_label,
        gateway=client.summary_meta(),
    )
    (out / "chexpert5.json").write_text(json.dumps(report, indent=2))
    print(f"[{args.component_name}][chexpert5] DONE => mean_macro_f1={report['mean_macro_f1']:.4f} mean_pos_f1={report['mean_pos_f1']:.4f} exact={report['exact_match']:.4f} failed={failed}", flush=True)


def run_eicu300(args, client):
    """Frozen 300-case cross-department 13-step interactive eICU benchmark (eval_release_agents protocol)."""
    from eval_release_agents import freeze, prompt_for, VERSION, PROBABILITIES as EICU_PROBS
    from clinicalworld.recheck_benchmark import RecheckEnv
    import hashlib

    root = ROOT / "private"
    out = ROOT / "private/decision-full-v1/components" / args.component_name / "eicu300"
    traces = out / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    selected = freeze(root)
    manifest = json.dumps(selected, separators=(",", ":"))
    frozen = out / "manifest.json"
    if frozen.exists() and frozen.read_text() != manifest:
        raise ValueError("eICU 300 manifest drift")
    frozen.write_text(manifest)

    lock = threading.Lock()
    done = sum(1 for t in selected if (traces / (t[3] + ".json")).exists())
    print(f"[{args.component_name}/eicu300] cached={done}/{len(selected)} pending={len(selected)-done}", flush=True)

    def run_episode(track):
        nonlocal done
        d, e, index, token = track
        dest = traces / (token + ".json")
        if dest.exists():
            return json.loads(dest.read_text())
        env = RecheckEnv(root, "eval", e, d)
        try:
            obs, info = env.reset(options={"case_index": index})
            actions, pred, cost, fallbacks = [], [], 0, 0
            while True:
                p_txt = prompt_for(obs, info, e) + " Reply with ONLY one letter (A, B, C, D, or E)."
                ans = None
                for _ in range(3):
                    raw, _, _ = client.chat(p_txt, effort=args.choice_effort, max_tokens=max(args.choice_max_tokens, 512))
                    ans = parse_choice_letter(raw, list("ABCDE"))
                    if ans is not None:
                        break
                if ans is None:
                    fallbacks += 1
                    ans = 2 if info["phase"] == "forecast" else 0
                actions.append(int(ans))
                if info["phase"] == "forecast":
                    pred.append(EICU_PROBS[ans])
                else:
                    cost += int(ans != 0)
                obs, r, finished, truncated, info = env.step(ans)
                if finished or truncated:
                    break
            assert len(actions) == 13 and len(pred) == 7
            y = int(env.row["repeat"])
            mean_brier = float(np.mean([(p - y) ** 2 for p in pred]))
            net_ret = float(1.0 - mean_brier - 0.01 * cost)
            row = dict(
                token=token, track=f"{d}/{e}", actions=actions, forecast=pred,
                outcome=y, calls=13, queries=cost, net=net_ret, fallbacks=fallbacks,
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dest)
            with lock:
                done += 1
                if done % 25 == 0 or done == len(selected):
                    print(f"[{args.component_name}/eicu300] {done}/{len(selected)}", flush=True)
            return row
        finally:
            env.close()

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        rows = list(ex.map(run_episode, selected))

    y = np.array([r["outcome"] for r in rows])
    p = np.array([r["forecast"] for r in rows])
    q = np.array([r["queries"] for r in rows])
    base = (0.3 - y) ** 2
    diff = np.array([r["net"] for r in rows]) - (1.0 - base)
    rng = np.random.default_rng(47)
    ci = np.quantile(diff[rng.integers(0, len(rows), (4000, len(rows)))].mean(axis=1), [0.025, 0.975])
    report = dict(
        version=VERSION,
        task="eicu.interactive300",
        method=args.component_name,
        manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
        episodes=len(rows),
        positives=int(y.sum()),
        tracks=dict(Counter(r["track"] for r in rows)),
        calls=sum(r["calls"] for r in rows),
        mean_queries=float(q.mean()),
        final_brier=float(((p[:, -1] - y) ** 2).mean()),
        mean_brier=float(((p - y[:, None]) ** 2).mean()),
        net_return=float(np.mean([r["net"] for r in rows])),
        fixed_030_brier=float(base.mean()),
        paired_net_delta=float(diff.mean()),
        bootstrap95=ci.tolist(),
        gateway=client.summary_meta(),
    )
    if all("fallbacks" in r for r in rows):
        report["parse_failures"] = sum(r["fallbacks"] for r in rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"[{args.component_name}][eicu300] DONE => net_return={report['net_return']:.4f} mean_brier={report['mean_brier']:.4f} final_brier={report['final_brier']:.4f} mean_queries={report['mean_queries']:.2f}", flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Exact gateway model ID")
    p.add_argument("--effort", default="high", help="Reasoning effort for decision tasks (low/high/max/none/default)")
    p.add_argument("--choice-effort", default="none", help="Reasoning effort for single-letter component tasks")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--choice-max-tokens", type=int, default=1024)
    p.add_argument("--tag", required=True, help="Run tag e.g. deepseek-v4.1-flash-high")
    p.add_argument("--component-name", default=None, help="Component dir/method name (defaults to --model)")
    p.add_argument("--gateway-url", default="http://127.0.0.1:18080/v1/chat/completions")
    p.add_argument("--pilot-env", default="http://127.0.0.1:18766")
    p.add_argument("--full-env", default="http://127.0.0.1:18769")
    p.add_argument("--tasks", default="pilot", help="Comma-separated: pilot,full,autonomous,change,edema,mimic_llm,chexpert5,eicu300")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--local-thinking-budget", type=int, help="Fixed reasoning token budget for a local Qwen endpoint")
    args = p.parse_args()
    if not args.component_name:
        args.component_name = args.model
    api_key = os.environ.get("LLM_GATEWAY_KEY", "")
    if args.local_thinking_budget is not None:
        if not 0 < args.local_thinking_budget < args.max_tokens or args.effort not in ("on", "off") or args.choice_effort != "off":
            p.error("Local Qwen requires --effort on/off, --choice-effort off, and a positive reasoning budget")
        api_key = ""
    elif not api_key:
        p.error("LLM_GATEWAY_KEY environment variable must be set")

    for u in (args.gateway_url, args.pilot_env, args.full_env):
        if urlparse(u).hostname not in ("localhost", "127.0.0.1", "::1"):
            p.error(f"Expected loopback endpoint, got {u}")

    client = GatewayClient(
        endpoint=args.gateway_url,
        api_key=api_key,
        model=args.model,
        effort=args.effort,
        max_tokens=args.max_tokens,
        local_thinking_budget=args.local_thinking_budget,
    )
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t in ("pilot", "full", "autonomous"):
            run_decision_panel(args, client, t)
        elif t in ("change", "edema", "mimic_llm"):
            run_component(args, client, t)
        elif t == "chexpert5":
            run_chexpert5(args, client)
        elif t == "eicu300":
            run_eicu300(args, client)
        else:
            p.error(f"Unknown task: {t}")
    print(f"[{args.tag}] ALL TASKS COMPLETE | gateway={json.dumps(client.summary_meta())}", flush=True)


if __name__ == "__main__":
    main()
