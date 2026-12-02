"""Deterministic clinical episodes stored in separate SQLite files."""

import hashlib
import hmac
import json
import math
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Tuple

from clinicalworld.evidence import load_case
from clinicalworld.evaluator import EVALUATOR_VERSION, evaluate


class EvidenceCase(Protocol):
    @property
    def summary(self) -> dict:
        """Public case metadata and catalog."""
        ...

    def match(self, code: str, ordered_at: int, occurrence: int) -> Optional[dict]:
        """Resolve a private result candidate for a request, or None if unavailable."""
        ...


@dataclass(frozen=True)
class RuntimeBackend:
    name: str
    case_loader: Callable[[str], EvidenceCase]
    scorer: Callable[[str, dict], Tuple[float, bool]]
    scorer_version: str


class RuntimeFault(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _text(value, field, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise RuntimeFault(f"{field} must be a nonempty string of at most {limit} characters")
    return value


def _public_summary(case):
    raw = case.summary
    fields = ("case_id", "case_version", "title", "patient", "source", "brief")
    summary = {key: raw[key] for key in fields}
    catalog = [{"code": entry["code"], "label": entry["label"]} for entry in raw["catalog"]]
    if not all(isinstance(value, str) for value in summary.values()) or not all(
        isinstance(value, str) for entry in catalog for value in entry.values()
    ):
        raise ValueError("Public case and catalog fields must be strings")
    summary["catalog"] = catalog
    return summary


def _record(db, minute, kind, details):
    db.execute("INSERT INTO events (minute, kind, details) VALUES (?, ?, ?)", (minute, kind, _json(details)))


def _observation(db, meta, case):
    # A pending result lives in the private queue. Only materialized orders/results reach callers.
    orders = []
    for row in db.execute("SELECT order_id, code, ordered_at, status, result FROM orders ORDER BY rowid"):
        order = dict(row)
        order["result"] = json.loads(order["result"]) if order["result"] is not None else None
        orders.append(order)
    notes = [json.loads(row[0]) for row in db.execute("SELECT payload FROM notes ORDER BY rowid")]
    return {"case": _public_summary(case), "minute": meta["minute"], "orders": orders,
            "notes": notes, "terminated": bool(meta["ended"])}


def _release(db, minute):
    # Equal timestamps are resolved by the original insertion sequence.
    rows = db.execute("SELECT rowid, order_id, due, payload FROM pending WHERE due <= ? ORDER BY due, rowid",
                      (minute,)).fetchall()
    for row in rows:
        db.execute("UPDATE orders SET status='available', result=? WHERE order_id=?",
                   (row["payload"], row["order_id"]))
        db.execute("DELETE FROM pending WHERE rowid=?", (row["rowid"],))
        _record(db, row["due"], "result_released", {"order_id": row["order_id"]})


def _order(db, meta, action, case):
    code = _text(action.get("code"), "code", 128)
    if code not in {entry["code"] for entry in case.summary["catalog"]}:
        raise RuntimeFault("Unknown order code")
    occurrence = db.execute("SELECT COUNT(*) + 1 FROM orders WHERE code=?", (code,)).fetchone()[0]
    next_id = db.execute("SELECT COUNT(*) + 1 FROM orders").fetchone()[0]
    order_id = f"ord-{next_id}"
    minute = meta["minute"]
    candidate = case.match(code, minute, occurrence)
    status = "unavailable" if candidate is None else "pending"
    db.execute("INSERT INTO orders (order_id, code, ordered_at, status) VALUES (?, ?, ?, ?)",
               (order_id, code, minute, status))
    _record(db, minute, "order", {"order_id": order_id, "code": code, "status": status})
    if candidate is not None:
        fields = ("released_at", "observed_at", "value", "unit", "label", "source")
        result = {key: candidate[key] for key in fields}
        due = result["released_at"]
        observed = result["observed_at"]
        if type(due) is not int or type(observed) is not int or not 0 <= observed <= due or due < minute:
            raise ValueError("Evidence provider returned invalid result times")
        if type(result["value"]) not in (int, float, str) or not all(
            isinstance(result[key], str) for key in ("unit", "label", "source")
        ):
            raise ValueError("Evidence provider returned invalid public result fields")
        db.execute("INSERT INTO pending (order_id, due, payload) VALUES (?, ?, ?)", (order_id, due, _json(result)))
        _release(db, minute)


def _apply(db, meta, action, case):
    kind = action["type"]
    minute = meta["minute"]
    if kind == "order":
        _order(db, meta, action, case)
    elif kind == "advance":
        delta = action.get("minutes")
        if type(delta) is not int or delta <= 0 or minute + delta > 2**31 - 1:
            raise RuntimeFault("minutes must be a positive integer within simulated clock range")
        _record(db, minute, "advance", {"to": minute + delta})
        _release(db, minute + delta)
        db.execute("UPDATE meta SET minute=?", (minute + delta,))
    elif kind == "acknowledge":
        order_id = _text(action.get("order_id"), "order_id", 128)
        updated = db.execute("UPDATE orders SET status='acknowledged' WHERE order_id=? AND status='available'",
                             (order_id,))
        if updated.rowcount != 1:
            raise RuntimeFault("Order has no result available to acknowledge", 409)
        _record(db, minute, kind, {"order_id": order_id})
    elif kind == "note":
        text = _text(action.get("text"), "text", 8000).strip()
        rows = db.execute("SELECT order_id, status FROM orders ORDER BY rowid").fetchall()
        note = {"minute": minute, "text": text,
                "acknowledged_ids": [r["order_id"] for r in rows if r["status"] == "acknowledged"],
                "unavailable_ids": [r["order_id"] for r in rows if r["status"] == "unavailable"]}
        db.execute("INSERT INTO notes (payload) VALUES (?)", (_json(note),))
        _record(db, minute, kind, note)
    elif kind == "finish":
        db.execute("UPDATE meta SET ended=1")
        _record(db, minute, kind, {})


_FIELDS = {"order": {"code"}, "advance": {"minutes"}, "acknowledge": {"order_id"}, "note": {"text"},
           "finish": set()}

_SCHEMA = (
    "CREATE TABLE {schema}.meta (token_hash TEXT NOT NULL, case_id TEXT NOT NULL, seed INTEGER NOT NULL,"
    " minute INTEGER NOT NULL, ended INTEGER NOT NULL, active INTEGER NOT NULL, score REAL NOT NULL)",
    "CREATE TABLE {schema}.orders (order_id TEXT NOT NULL UNIQUE, code TEXT NOT NULL, ordered_at INTEGER NOT NULL,"
    " status TEXT NOT NULL, result TEXT)",
    "CREATE TABLE {schema}.pending (order_id TEXT NOT NULL UNIQUE, due INTEGER NOT NULL, payload TEXT NOT NULL)",
    "CREATE TABLE {schema}.notes (payload TEXT NOT NULL)",
    "CREATE TABLE {schema}.events (minute INTEGER NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL)",
    "CREATE TABLE {schema}.requests (request_id TEXT PRIMARY KEY, action TEXT NOT NULL, response TEXT NOT NULL)",
)


class Runtime:
    def __init__(self, root_dir, *, backend=None):
        self.backend = backend if backend is not None else RuntimeBackend(
            name="synthetic", case_loader=load_case, scorer=evaluate, scorer_version=EVALUATOR_VERSION
        )
        if not self.backend.name or not self.backend.scorer_version:
            raise ValueError("Use a stable backend name and scorer version")
        self.root = Path(root_dir).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _load_case(self, case_id):
        if not isinstance(case_id, str) or not case_id:
            raise RuntimeFault("case_id is required")
        try:
            case = self.backend.case_loader(case_id)
        except KeyError as exc:
            raise RuntimeFault("Unknown case", 404) from exc
        if case.summary["case_id"] != case_id:
            raise ValueError("Evidence provider returned a different case")
        return case

    def _score(self, observation):
        # An evaluator may annotate its working copy; those annotations stay private.
        score, success = self.backend.scorer(observation["case"]["case_id"], deepcopy(observation))
        if type(score) not in (int, float) or not math.isfinite(score) or type(success) is not bool:
            raise ValueError("Scorer must return a finite numeric score and a boolean")
        return score, success

    def _new_file(self):
        episode_id = uuid.uuid4().hex
        path = self.root / (episode_id + ".sqlite3")
        path.touch(mode=0o600, exist_ok=False)
        return episode_id, path

    @contextmanager
    def _transaction(self, path, write):
        # mode=rw prevents an observation for an unknown episode creating an empty DB.
        db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise RuntimeFault("Episode is busy; retry this request", 503) from exc
            raise
        finally:
            db.close()  # SQLite rolls back any uncommitted transaction.

    def _path(self, episode_id):
        if not isinstance(episode_id, str) or re.fullmatch(r"[a-f0-9]{32}", episode_id) is None:
            raise RuntimeFault("Unknown episode", 404)
        path = self.root / (episode_id + ".sqlite3")
        if not path.is_file():
            raise RuntimeFault("Unknown episode", 404)
        return path

    def _authorize(self, db, token):
        meta = db.execute("SELECT * FROM meta").fetchone()
        if not isinstance(token, str) or not hmac.compare_digest(meta["token_hash"], _token_hash(token)):
            raise RuntimeFault("Invalid episode credential", 403)
        if not meta["active"]:
            raise RuntimeFault("Episode has been reset", 410)
        header = json.loads(db.execute("SELECT details FROM events WHERE rowid=1").fetchone()[0])
        # Episodes from the original synthetic release predate backend metadata.
        if (header.get("backend", "synthetic") != self.backend.name
                or header.get("evaluator_version", "1.0") != self.backend.scorer_version):
            raise RuntimeFault("Reopen this episode with its original backend and scorer version", 409)
        case = self._load_case(meta["case_id"])
        if header.get("case_version", "1.0") != case.summary["case_version"]:
            raise RuntimeFault("Reopen this episode with its original case version", 409)
        return meta, case

    def _initialize(self, db, schema, episode_id, case, seed):
        token = secrets.token_urlsafe(32)
        summary = _public_summary(case)
        observation = {"case": summary, "minute": 0, "orders": [], "notes": [], "terminated": False}
        score, _ = self._score(observation)
        for statement in _SCHEMA:
            db.execute(statement.format(schema=schema))
        db.execute(f"INSERT INTO {schema}.meta VALUES (?, ?, ?, 0, 0, 1, ?)",
                   (_token_hash(token), summary["case_id"], seed, score))
        db.execute(f"INSERT INTO {schema}.events VALUES (0, 'start', ?)",
                   (_json({"case_id": summary["case_id"], "seed": seed, "backend": self.backend.name,
                           "case_version": summary["case_version"], "evaluator_version": self.backend.scorer_version}),))
        return {"episode_id": episode_id, "token": token, "observation": observation}

    def create(self, case_id, seed=0):
        case = self._load_case(case_id)
        if type(seed) is not int or not -(2**63) <= seed < 2**63:
            raise RuntimeFault("seed must be a signed 64-bit integer")
        episode_id, path = self._new_file()
        try:
            with self._transaction(path, True) as db:
                return self._initialize(db, "main", episode_id, case, seed)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def observe(self, episode_id, token):
        with self._transaction(self._path(episode_id), False) as db:
            meta, case = self._authorize(db, token)
            return _observation(db, meta, case)

    def step(self, episode_id, token, action, request_id):
        request_id = _text(request_id, "request_id", 200)
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise RuntimeFault("Action must be an object with a type")
        fields = _FIELDS.get(action["type"])
        if fields is None or set(action) != fields | {"type"}:
            raise RuntimeFault("Invalid action type or fields")
        try:
            encoded = _json(action)
        except (TypeError, ValueError) as exc:
            raise RuntimeFault("Action must contain JSON values") from exc
        with self._transaction(self._path(episode_id), True) as db:
            meta, case = self._authorize(db, token)
            cached = db.execute("SELECT action, response FROM requests WHERE request_id=?", (request_id,)).fetchone()
            if cached:
                if cached["action"] != encoded:
                    raise RuntimeFault("request_id already belongs to another action", 409)
                return json.loads(cached["response"])
            if meta["ended"]:
                raise RuntimeFault("Episode has finished", 409)
            _apply(db, meta, action, case)
            updated = db.execute("SELECT * FROM meta").fetchone()
            observation = _observation(db, updated, case)
            score, success = self._score(observation)
            ended = bool(updated["ended"])
            info = {"success": bool(success), "score": score} if ended else {}
            reward = round(score - meta["score"], 10)
            response = {"observation": observation, "reward": reward,
                        "terminated": ended, "truncated": False, "info": info}
            _record(db, updated["minute"], "scored", {"action": action["type"], "score": score, "reward": reward,
                                                       "evaluator_version": self.backend.scorer_version,
                                                       "case_version": observation["case"]["case_version"]})
            db.execute("UPDATE meta SET score=?", (score,))
            db.execute("INSERT INTO requests VALUES (?, ?, ?)", (request_id, encoded, _json(response)))
            return response

    def reset(self, episode_id, token):
        # SQLite's multi-file rollback journal commits both the replacement and invalidation atomically.
        # Keep the default DELETE journal mode on these DBs; WAL does not provide that guarantee.
        path = self._path(episode_id)
        replacement = None
        try:
            with self._transaction(path, True) as db:
                meta, case = self._authorize(db, token)
                next_id, replacement = self._new_file()
                db.execute("ATTACH DATABASE ? AS fresh", (str(replacement),))
                result = self._initialize(db, "fresh", next_id, case, meta["seed"])
                db.execute("UPDATE meta SET active=0")
                return result
        except Exception:
            if replacement is not None:
                replacement.unlink(missing_ok=True)
            raise

    def trace(self, episode_id, token):
        """Read local audit events. This method belongs to the evaluator, outside the agent HTTP API."""
        with self._transaction(self._path(episode_id), False) as db:
            self._authorize(db, token)
            return [{"seq": row["rowid"], "minute": row["minute"], "type": row["kind"],
                     "details": json.loads(row["details"])}
                    for row in db.execute("SELECT rowid, * FROM events ORDER BY rowid")]
