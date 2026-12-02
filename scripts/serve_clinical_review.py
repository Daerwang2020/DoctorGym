"""Serve an independent two-reader, before/after clinical evidence review on loopback."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys


PHASES = ("before", "masked", "disclosed")
READERS = ("reviewer-1", "reviewer-2")
ACTIONS = {"maintain", "add", "revise", "defer", "other"}
ID = re.compile(r"[A-Za-z0-9_-]{1,96}")
PROTOCOL = "clinical-review-v1"
DEFAULT_HTML = Path(__file__).resolve().parents[1] / "clinicalworld/static/clinical_review.html"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def valid_text(value, limit):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit


def load_panel(path):
    raw = path.read_bytes()
    panel = json.loads(raw)
    if (not isinstance(panel, dict) or set(panel) != {"version", "cases"}
            or panel["version"] != "doctor-review-v1" or not isinstance(panel["cases"], list)
            or not panel["cases"]):
        raise ValueError("Expected a nonempty doctor-review-v1 case panel")
    cases = {}
    for case in panel["cases"]:
        if (not isinstance(case, dict) or set(case) - {"case_id", "before", "masked", "report"}
                or not ID.fullmatch(str(case.get("case_id", "")))
                or not isinstance(case.get("case_id"), str) or case["case_id"] in cases):
            raise ValueError("Invalid or duplicate review case")
        ids = set()
        for phase in ("before", "masked", "report"):
            rows = case.get(phase, [] if phase == "masked" else None)
            if not isinstance(rows, list) or (phase != "masked" and not rows):
                raise ValueError("Missing phase evidence in review panel")
            for row in rows:
                if (not isinstance(row, dict) or set(row) != {"id", "label", "value"}
                        or not isinstance(row["id"], str) or not ID.fullmatch(row["id"])
                        or row["id"] in ids or not valid_text(row["label"], 300)
                        or not valid_text(row["value"], 12000)):
                    raise ValueError("Invalid display evidence or duplicate identifier")
                ids.add(row["id"])
        cases[case["case_id"]] = case
    return fingerprint(raw), cases


def initialize(panel, directory):
    digest, cases = load_panel(panel)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    with closing(sqlite3.connect(directory / "reviews.sqlite")) as db, db:
        db.executescript("""
            CREATE TABLE protocol(version TEXT NOT NULL, digest TEXT NOT NULL, salt TEXT NOT NULL);
            CREATE TABLE readers(name TEXT PRIMARY KEY, token_digest TEXT NOT NULL UNIQUE);
            CREATE TABLE reviews(reader TEXT NOT NULL, case_id TEXT NOT NULL, phase TEXT NOT NULL,
                                 answer TEXT NOT NULL, submitted_at TEXT NOT NULL DEFAULT
                                 (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                                 PRIMARY KEY(reader,case_id,phase));
        """)
        db.execute("INSERT INTO protocol VALUES(?,?,?)", (PROTOCOL, digest, secrets.token_hex(16)))
        for reader in READERS:
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO readers VALUES(?,?)", (reader, fingerprint(token.encode())))
            with (directory / (reader + ".token")).open("x") as handle:
                handle.write(token + "\n")
    return len(cases)


class Conflict(ValueError):
    pass


def norm_answer(body, visible_ids):
    allowed = {"case_id", "phase", "actions", "certainty", "rationale", "evidence_ids", "prior_plan",
               "other_action"}
    if not isinstance(body, dict) or set(body) - allowed or not (allowed - {"other_action"}).issubset(body):
        raise ValueError("Invalid assessment fields")
    if body["certainty"] not in ("sufficient", "uncertain"):
        raise ValueError("Select evidence sufficiency")
    if body["prior_plan"] not in ("documented", "uncertain", "absent"):
        raise ValueError("Assess the prior plan")
    for key, choices in (("actions", ACTIONS), ("evidence_ids", visible_ids)):
        values = body[key]
        if (not isinstance(values, list) or not all(isinstance(x, str) and x in choices for x in values)
                or len(values) != len(set(values))):
            raise ValueError("Invalid action or unavailable evidence identifier")
        if body["certainty"] == "sufficient" and not values:
            raise ValueError("Sufficient evidence requires an action and an evidence reference")
    if not valid_text(body["rationale"], 3500):
        raise ValueError("Enter a rationale of 1 to 3500 characters")
    extra = body.get("other_action", "")
    if not isinstance(extra, str) or len(extra) > 500 or ("other" in body["actions"]) != bool(extra.strip()):
        raise ValueError("Specify the other action only when selected")
    return dict(actions=sorted(body["actions"]), certainty=body["certainty"], rationale=body["rationale"].strip(),
                evidence_ids=sorted(body["evidence_ids"]), prior_plan=body["prior_plan"], other_action=extra.strip())


class ReviewStore:
    def __init__(self, panel, directory):
        self.panel_digest, self.cases = load_panel(panel)
        self.db_path = directory / "reviews.sqlite"
        if not self.db_path.is_file():
            raise ValueError("Run init before serve or export")
        with closing(self.connect()) as db:
            version, digest, salt = db.execute("SELECT version,digest,salt FROM protocol").fetchone()
        if version != PROTOCOL or digest != self.panel_digest:
            raise ValueError("Panel or review protocol changed after initialization")
        self.orders = {}
        for reader in READERS:
            order = []
            for phase in PHASES:
                ids = sorted(self.cases, key=lambda k: fingerprint(encoded([salt, reader, phase, k])))
                order.extend((k, phase) for k in ids)
            self.orders[reader] = order

    def connect(self):
        return sqlite3.connect(self.db_path, isolation_level=None, timeout=10)

    def authenticate(self, token):
        if not isinstance(token, str) or not (30 <= len(token) <= 128):
            return None
        with closing(self.connect()) as db:
            row = db.execute("SELECT name FROM readers WHERE token_digest=?", (fingerprint(token.encode()),)).fetchone()
        return row[0] if row else None

    def state(self, reader, db):
        completed = db.execute("SELECT count(*) FROM reviews WHERE reader=?", (reader,)).fetchone()[0]
        order = self.orders[reader]
        result = dict(case_id=None, phase="done", completed=completed, total=len(order),
                      before=[], masked=[], report=[])
        if completed < len(order):
            key, phase = order[completed]
            case = self.cases[key]
            result.update(case_id=key, phase=phase, before=case["before"],
                          masked=case.get("masked", []) if phase != "before" else [],
                          report=case["report"] if phase == "disclosed" else [])
        return result

    def submit(self, reader, body):
        if not isinstance(body, dict) or not isinstance(body.get("case_id"), str) or body.get("phase") not in PHASES:
            raise ValueError("Invalid review step")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            state = self.state(reader, db)
            key, phase = body["case_id"], body["phase"]
            if (key, phase) != (state["case_id"], state["phase"]):
                old = db.execute("SELECT answer FROM reviews WHERE reader=? AND case_id=? AND phase=?",
                                 (reader, key, phase)).fetchone()
                if old:
                    saved = json.loads(old[0])
                    try:
                        unchanged = saved == norm_answer(body, set(saved["evidence_ids"]))
                    except ValueError:
                        unchanged = False
                    if unchanged:
                        return state
                raise Conflict("This assessment is locked or has not been released")
            visible = {e["id"] for field in ("before", "masked", "report") for e in state[field]}
            answer = norm_answer(body, visible)
            db.execute("INSERT INTO reviews(reader,case_id,phase,answer) VALUES(?,?,?,?)",
                       (reader, key, phase, encoded(answer).decode()))
            return self.state(reader, db)

    def export(self):
        with closing(self.connect()) as db:
            data = db.execute("SELECT reader,case_id,phase,answer,submitted_at FROM reviews "
                              "ORDER BY case_id,phase,reader").fetchall()
        by_case = {}
        counts = Counter()
        for reader, key, phase, answer, stamp in data:
            counts[reader] += 1
            by_case.setdefault((key, phase), {})[reader] = dict(**json.loads(answer), submitted_at=stamp)
        rows = []
        phase_counts = {phase: dict(paired=0, actions_agree=0, structured_agree=0,
                                    structured_disagree=0, either_uncertain=0, pending=0)
                        for phase in PHASES}
        for key in sorted(self.cases):
            for phase in PHASES:
                answers = by_case.get((key, phase), {})
                agree = None
                counts_for_phase = phase_counts[phase]
                if len(answers) == 2:
                    a, b = (answers[name] for name in READERS)
                    counts_for_phase["paired"] += 1
                    counts_for_phase["actions_agree"] += (a["actions"], a["other_action"]) == (b["actions"], b["other_action"])
                    agree = all(a[f] == b[f] for f in ("actions", "certainty", "other_action", "prior_plan"))
                    counts_for_phase["structured_agree" if agree else "structured_disagree"] += 1
                    counts_for_phase["either_uncertain"] += any(v["certainty"] == "uncertain" for v in (a, b))
                else:
                    counts_for_phase["pending"] += 1
                rows.append(dict(case_id=key, phase=phase, answers=answers, structured_agreement=agree))
        expected = len(self.cases) * len(PHASES)
        return dict(protocol=PROTOCOL, panel_sha256=self.panel_digest, cases=len(self.cases),
                    expected_per_reviewer=expected, submitted={r: counts[r] for r in READERS},
                    complete=all(counts[r] == expected for r in READERS), phase_counts=phase_counts,
                    assessments=rows)


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def reply(self, code, value, *, html=False):
        payload = value if html else encoded(value)
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def reader(self):
        field = self.headers.get("Authorization", "")
        return self.server.store.authenticate(field[7:]) if field.startswith("Bearer ") else None

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, self.server.page, html=True)
        if self.path != "/api/state":
            return self.reply(404, {"error": "Unknown resource"})
        reader = self.reader()
        if not reader:
            return self.reply(401, {"error": "Valid reviewer token required"})
        with closing(self.server.store.connect()) as db:
            self.reply(200, self.server.store.state(reader, db))

    def do_POST(self):
        if self.path != "/api/score":
            return self.reply(404, {"error": "Unknown resource"})
        reader = self.reader()
        if not reader:
            return self.reply(401, {"error": "Valid reviewer token required"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Expected JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(size))
            self.reply(200, self.server.store.submit(reader, body))
        except Conflict as exc:
            self.reply(409, {"error": str(exc)})
        except (ValueError, UnicodeError):
            self.reply(400, {"error": "Invalid assessment. Check selections and rationale."})


def run():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("init", "serve", "status", "export"):
        sub = subs.add_parser(command)
        sub.add_argument("--panel", required=True, type=Path)
        sub.add_argument("--state", required=True, type=Path)
        if command == "serve":
            sub.add_argument("--port", type=int, default=19731)
            sub.add_argument("--html", type=Path, default=DEFAULT_HTML)
        if command == "export":
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        n = initialize(args.panel, args.state)
        print(f"Initialized {n} cases. Separate token files are in the private state directory.")
        return
    store = ReviewStore(args.panel, args.state)
    if args.command == "status":
        summary = store.export()
        del summary["assessments"]
        print(json.dumps(summary, indent=2))
        return
    if args.command == "export":
        with args.out.open("x") as f:
            json.dump(store.export(), f, indent=2, ensure_ascii=False)
            f.write("\n")
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
        server.store = store
        server.page = args.html.read_bytes()
        print(f"Listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError, sqlite3.Error) as err:
        sys.exit(str(err))
