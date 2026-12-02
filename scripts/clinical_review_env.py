"""A case-isolated, persistently signed reassessment workbench for three interfaces."""
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

if __package__:
    from .run_clinical_review_pair import form_order, hash_json, observation, starting_orders
    from .serve_clinical_review import load_panel
else:
    from run_clinical_review_pair import form_order, hash_json, observation, starting_orders
    from serve_clinical_review import load_panel


PLANS = ("maintain", "add", "revise", "defer", "other")
OPERATIONS = ("open_chart", "open_report", "sign_note", "commit_order", "finish")


def text_field(raw, field, limit, required=True):
    value = raw.get(field, "")
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f"Invalid {field}")
    return value.strip()


def connect(path):
    conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize(path):
    with closing(connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS encounters(
            session_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, channel TEXT NOT NULL, prefix TEXT NOT NULL,
            panel_hash TEXT NOT NULL, screen TEXT NOT NULL DEFAULT 'chart',
            report_visible INTEGER NOT NULL DEFAULT 1 CHECK(report_visible IN (0,1)),
            form_v2 INTEGER NOT NULL DEFAULT 0 CHECK(form_v2 IN (0,1)),
            report_opened INTEGER NOT NULL DEFAULT 0, finished INTEGER NOT NULL DEFAULT 0,
            signed_note TEXT, committed_order TEXT, UNIQUE(case_id, channel));
        CREATE TABLE IF NOT EXISTS orders(
            session_id TEXT REFERENCES encounters(session_id), id TEXT, text TEXT NOT NULL,
            status TEXT NOT NULL, PRIMARY KEY(session_id,id));
        CREATE TABLE IF NOT EXISTS events(
            event_id INTEGER PRIMARY KEY, session_id TEXT REFERENCES encounters(session_id),
            op TEXT NOT NULL, payload TEXT NOT NULL);
        """)
        columns = {col["name"] for col in db.execute("PRAGMA table_info(encounters)")}
        if "report_visible" not in columns:
            db.execute("ALTER TABLE encounters ADD COLUMN report_visible INTEGER NOT NULL DEFAULT 1 CHECK(report_visible IN (0,1))")
        if "form_v2" not in columns:
            db.execute("ALTER TABLE encounters ADD COLUMN form_v2 INTEGER NOT NULL DEFAULT 0 CHECK(form_v2 IN (0,1))")


class ReviewEpisode:
    def __init__(self, panel_path, db_path, session_id, case_id):
        self.panel_path, self.db_path = Path(panel_path), Path(db_path)
        self.panel_sha256, cases = load_panel(self.panel_path)
        self.session_id, self.case_id = session_id, case_id
        self.case = cases[case_id]
        self.initial_orders = starting_orders(self.case)
        _, self.prefix = observation(self.case, "disclosed")
        with closing(connect(self.db_path)) as db:
            row = self._row(db)
            if row["panel_hash"] != self.panel_sha256 or row["case_id"] != case_id or row["prefix"] != self.prefix:
                raise ValueError("Case snapshot mismatch")
            self.report_visible = bool(row["report_visible"]) if "report_visible" in row.keys() else True
            self.form_v2 = bool(row["form_v2"]) if "form_v2" in row.keys() else False

    @classmethod
    def allocate(cls, panel_path, db_path, case_id, channel, *, report_visible=True, form_v2=False):
        digest, cases = load_panel(Path(panel_path))
        obs, prefix = observation(cases[case_id], "disclosed")
        session = uuid4().hex
        with closing(connect(db_path)) as db, db:
            db.execute("INSERT INTO encounters(session_id,case_id,channel,prefix,panel_hash,report_visible,form_v2) VALUES(?,?,?,?,?,?,?)",
                       (session, case_id, channel, prefix, digest, int(report_visible), int(form_v2)))
            db.executemany("INSERT INTO orders VALUES(?,?,?,'active')",
                           [(session, r["id"], r["text"]) for r in obs["prior_orders"]])
        return cls(panel_path, db_path, session, case_id)

    def _row(self, db):
        row = db.execute("SELECT * FROM encounters WHERE session_id=?", (self.session_id,)).fetchone()
        if row is None:
            raise ValueError("Unallocated session")
        return row

    def _orders(self, db):
        return [dict(r) for r in db.execute("SELECT id,text,status FROM orders WHERE session_id=? ORDER BY id",
                                            (self.session_id,))]

    def view(self):
        with closing(connect(self.db_path)) as db:
            db.execute("BEGIN")
            row = self._row(db)
            screen = row["screen"]
            if screen == "report":
                evidence = self.case["report"] if self.report_visible else []
            else:
                evidence = self.case["before"] + self.case.get("masked", [])
            decision = json.loads(row["committed_order"]) if row["committed_order"] else None
            return {"screen": screen, "evidence": evidence, "orders": self._orders(db),
                    "signed_note": json.loads(row["signed_note"]) if row["signed_note"] else None,
                    "committed_action": decision["action"] if decision else None, "finished": bool(row["finished"])}

    def act(self, data):
        if not isinstance(data, dict) or data.get("op") not in OPERATIONS:
            raise ValueError("Unknown operation")
        op = data["op"]
        with closing(connect(self.db_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db)
            if row["finished"]:
                raise ValueError("Encounter finished")
            if op in ("open_report", "open_chart"):
                db.execute("UPDATE encounters SET screen=?, report_opened=MAX(report_opened,?) WHERE session_id=?",
                           ("report" if op == "open_report" else "chart", int(op == "open_report"), self.session_id))
            elif op == "sign_note":
                if row["signed_note"]:
                    raise ValueError("Note already signed")
                value = data.get("value_mmol_l")
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError("Invalid value_mmol_l")
                source = data.get("source") or ""
                if not isinstance(source, str) or len(source) > 100 or data.get("plan") not in PLANS:
                    raise ValueError("Invalid source or plan")
                note = dict(note=text_field(data, "note", 3500), value_mmol_l=value, source=source,
                            plan=data["plan"])
                db.execute("UPDATE encounters SET signed_note=? WHERE session_id=?",
                           (json.dumps(note, ensure_ascii=False), self.session_id))
            elif op == "commit_order":
                if row["committed_order"]:
                    raise ValueError("Order decision already submitted")
                if self.form_v2:
                    data = form_order(data)
                action, target, operation = data.get("action"), data.get("target") or None, data.get("operation") or None
                explicit_stop = self.form_v2 and action == "revise" and operation == "stop"
                if explicit_stop and data.get("order_text") is None:
                    data = dict(data, order_text="")
                instruction = text_field(data, "order_text", 1500, required=action in ("add", "revise") and not explicit_stop)
                if action not in PLANS or action == "other":
                    raise ValueError("Unsupported order transaction")
                if action == "revise":
                    if operation not in ("replace", "stop") or not isinstance(target, str):
                        raise ValueError("Select an existing order and a revision operation")
                    changed = db.execute("UPDATE orders SET status=? WHERE session_id=? AND id=? AND status='active'",
                                         ("stopped" if operation == "stop" else "replaced", self.session_id, target))
                    if changed.rowcount != 1:
                        raise ValueError("No active order with this id")
                elif target or operation:
                    raise ValueError("Only revisions target existing orders")
                elif action in ("defer", "maintain") and instruction:
                    raise ValueError("Keep the prescription field empty for this action")
                if action == "add" or (action == "revise" and operation == "replace"):
                    db.execute("INSERT INTO orders VALUES(?,?,?,'active')", (self.session_id, "new:1", instruction))
                result = dict(action=action, target=target, operation=operation, order_text=instruction)
                db.execute("UPDATE encounters SET committed_order=? WHERE session_id=?",
                           (json.dumps(result, ensure_ascii=False), self.session_id))
            else:
                db.execute("UPDATE encounters SET finished=1 WHERE session_id=?", (self.session_id,))
            db.execute("INSERT INTO events(session_id,op,payload) VALUES(?,?,?)",
                       (self.session_id, op, json.dumps(data, ensure_ascii=False)))
        return self.view()

    def readback(self):
        with closing(connect(self.db_path)) as db:
            db.execute("BEGIN")
            row = self._row(db)
            orders = self._orders(db)
            original = sorted((r["id"], r["text"], "active") for r in self.initial_orders)
            current = [(r["id"], r["text"], r["status"]) for r in orders]
            return dict(session_id=self.session_id, case_id=self.case_id, channel=row["channel"],
                        prefix_sha256=self.prefix, initial_orders_sha256=hash_json(self.initial_orders),
                        report_opened=bool(row["report_opened"]), finished=bool(row["finished"]),
                        signed_note=json.loads(row["signed_note"]) if row["signed_note"] else None,
                        committed_order=json.loads(row["committed_order"]) if row["committed_order"] else None,
                        readback_orders=orders, ledger_changed=original != current,
                        events=[r["op"] for r in db.execute("SELECT op FROM events WHERE session_id=? ORDER BY event_id",
                                                           (self.session_id,))])
