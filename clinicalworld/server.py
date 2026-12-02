"""Local HTTP transport for the synthetic workbench. Only public projections are routed."""
import argparse
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__
from .evidence import list_cases
from .openemr_target import resolve_target
from .runtime import Runtime, RuntimeFault

_STATIC = Path(__file__).with_name("static")
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/consult": ("consult.html","text/html"),
    "/static/consult.js": ("consult.js","text/javascript"),
    "/static/app.js": ("app.js", "text/javascript"),
    "/static/styles.css": ("styles.css", "text/css"),
}
_EPISODE = re.compile(r"/api/episodes/([a-f0-9]{32})(?:/(steps|reset))?")
_MAX_BODY = 65536


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "ClinicalWorld/" + __version__

    def log_request(self, code="-", size="-"):
        if self.server.access_log and getattr(self, "path", "") != "/health":
            super().log_request(code, size)

    def _send(self, status, payload, content_type="application/json", allow=None):
        if content_type == "application/json":
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; base-uri 'none'; object-src 'none'; frame-ancestors 'none'")
        if allow:
            self.send_header("Allow", allow)
        self.end_headers()
        self.wfile.write(payload)

    def _body(self, required, optional=()):
        if self.headers.get_content_type() != "application/json":
            raise RuntimeFault("Expected application/json", 415)
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RuntimeFault("Content-Length required", 411)
        if not 0 < size <= _MAX_BODY:
            raise RuntimeFault("Invalid JSON body size", 413 if size > _MAX_BODY else 400)
        try:
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise RuntimeFault("Invalid JSON")
        if not isinstance(payload, dict) or not set(required) <= payload.keys() <= set(required) | set(optional):
            raise RuntimeFault("Invalid request fields")
        return payload

    def _token(self):
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token or not token.isascii():
            raise RuntimeFault("Episode credential required", 401)
        return token

    def _dispatch(self):
        runtime = self.server.runtime
        path = urlsplit(self.path).path
        method = self.command
        if path in _ASSETS or path in ("/health", "/api/cases", "/api/openemr"):
            if method != "GET":
                return self._send(405, {"error": "Method not allowed"}, allow="GET")
            if path in _ASSETS:
                name, mime = _ASSETS[path]
                return self._send(200, (_STATIC / name).read_bytes(), mime)
            if path == "/health":
                return self._send(200, {"status": "ok", "profile": "consult+synthetic" if self.server.consult else "synthetic", "version": __version__})
            if path == "/api/openemr":
                return self._send(200, self.server.openemr)
            return self._send(200, {"cases": list_cases()})
        if path.startswith("/api/consults"):
            consult=self.server.consult
            if consult is None:
                raise RuntimeFault("Consult data unavailable on this host",503)
            if path=="/api/consults" and method=="POST":
                return self._send(201,consult.create(**self._body({"split","seed"}, ("case_key",) if getattr(consult,"case_keys",False) else ())))
            match=re.fullmatch(r"/api/consults/([a-f0-9]{32})(/steps)?",path)
            if match and not match[2] and method=="GET":
                return self._send(200,consult.access(match[1],self._token()))
            if match and match[2] and method=="POST":
                body=self._body({"action","request_id"})
                return self._send(200,consult.access(match[1],self._token(),body["request_id"],body["action"]))
            raise RuntimeFault("Invalid consult route",404)
        if path == "/api/episodes":
            if method != "POST":
                return self._send(405, {"error": "Method not allowed"}, allow="POST")
            args = self._body({"case_id"}, {"seed"})
            return self._send(201, runtime.create(**args))
        match = _EPISODE.fullmatch(path)
        if not match:
            raise RuntimeFault("Not found", 404)
        episode_id, operation = match.groups()
        allowed = "POST" if operation else "GET"
        if method != allowed:
            return self._send(405, {"error": "Method not allowed"}, allow=allowed)
        token = self._token()
        if not operation:
            return self._send(200, runtime.observe(episode_id, token))
        if operation == "reset":
            self._body(set())
            return self._send(201, runtime.reset(episode_id, token))
        args = self._body({"action", "request_id"})
        return self._send(200, runtime.step(episode_id, token, **args))

    def _handle(self):
        try:
            self._dispatch()
        except RuntimeFault as exc:
            self._send(exc.status, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            self.log_error("Internal workbench error")
            self._send(500, {"error": "Internal workbench error"})

    do_GET = _handle
    do_POST = _handle


def make_server(host, port, data_dir, *, access_log=True, openemr_target=None, openemr_url=None):
    openemr = resolve_target(openemr_target, openemr_url)
    runtime = Runtime(data_dir)
    if not list_cases() or not all((_STATIC / name).is_file() for name, _ in _ASSETS.values()):
        raise RuntimeError("The packaged synthetic cases and web assets are required")
    # Verify writes on the actual episode volume before advertising readiness.
    with tempfile.TemporaryDirectory(dir=runtime.root) as probe:
        with closing(sqlite3.connect(str(Path(probe) / "readiness.db"))) as db:
            db.execute("CREATE TABLE readiness (value INTEGER)")
    consult=None
    decision_cases=os.environ.get("DOCTORGYM_DECISION_CASES")
    source=decision_cases or os.environ.get("DOCTORGYM_CONSULT_CASES")
    if source:
        if host not in {"127.0.0.1","localhost","::1"}:
            raise ValueError("Restricted consult data requires a loopback listener")
        from .consult import Consult
        if decision_cases:
            from .decision import DecisionConsult
            consult=DecisionConsult(source, runtime.root/"decision.sqlite")
        else:
            consult=Consult(source, runtime.root/"consult.sqlite")
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    server.consult = consult
    server.runtime = runtime
    server.openemr = openemr
    server.access_log = access_log
    return server


def main():
    parser = argparse.ArgumentParser(description="Start the OpenEMR launcher and synthetic exercise workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default=os.environ.get("CLINICALWORLD_DATA", ".clinicalworld/episodes"))
    parser.add_argument("--openemr-target", choices=("local", "demo"), help="Native EHR destination")
    parser.add_argument("--openemr-url", help="Loopback URL for your local OpenEMR instance")
    args = parser.parse_args()
    with make_server(args.host, args.port, args.data_dir, openemr_target=args.openemr_target,
                     openemr_url=args.openemr_url) as server:
        print(f"ClinicalWorld ready at http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
