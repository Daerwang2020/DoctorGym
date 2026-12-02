"""OpenEMR entry point shared by the workbench and native browser adapter."""
import os
from urllib.parse import urlsplit


LOCAL_URL = "http://127.0.0.1:8300"
DEMO_URL = "https://demo.openemr.io/openemr/"


def resolve_target(target=None, url=None):
    target = target if target is not None else os.getenv("CLINICALWORLD_OPENEMR_TARGET", "local")
    if target not in ("local", "demo"):
        raise ValueError("OpenEMR target must be local or demo")
    if url is None:
        url = os.getenv("CLINICALWORLD_OPENEMR_URL", DEMO_URL if target == "demo" else LOCAL_URL)
    if not url or any(c.isspace() for c in url) or any(c in url for c in "\\?#"):
        raise ValueError("OpenEMR requires a plain instance URL")
    url = url.rstrip("/")
    if target == "demo":
        if url != DEMO_URL.rstrip("/"):
            raise ValueError("Demo mode requires the official OpenEMR demo URL")
        # The demo's directory redirect can downgrade a slashless entry point to HTTP.
        url = DEMO_URL
    else:
        address = urlsplit(url)
        if (address.scheme not in ("http", "https") or address.username is not None
                or address.password is not None or address.hostname not in ("localhost", "127.0.0.1", "::1")
                or address.port == 0):
            raise ValueError("Local mode requires a loopback OpenEMR URL without credentials")
    return {
        "target": target,
        "url": url,
        "label": "官方公开演示" if target == "demo" else "本机训练环境",
        "patient": "Phil Belford" if target == "demo" else "Casey DoctorGym",
        "operations": ["Finder", "Dashboard", "Visit History"],
    }
