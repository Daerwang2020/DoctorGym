"""Verify the native training chart in an isolated OpenEMR installation."""
import argparse
import json
import os
import subprocess
import uuid
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]

# Check both native data rows and the forms index that drives the Visit History UI.
CHART_SQL = """
SELECT (SELECT COUNT(*) FROM patient_data), (SELECT COUNT(*) FROM form_encounter),
       (SELECT COUNT(*) FROM form_soap), (SELECT COUNT(*) FROM form_vitals);
SELECT p.pid, e.encounter, f.formdir, f.form_id,
       CASE f.formdir WHEN 'soap' THEN s.subjective
                      WHEN 'vitals' THEN CONCAT(CAST(v.pulse AS DECIMAL), '/', CAST(v.respiration AS DECIMAL)) END
FROM patient_data p
JOIN form_encounter e ON e.pid = p.pid
JOIN forms f ON f.pid = p.pid AND f.encounter = e.encounter AND f.deleted = 0
LEFT JOIN form_soap s ON f.formdir = 'soap' AND s.id = f.form_id AND s.pid = p.pid
LEFT JOIN form_vitals v ON f.formdir = 'vitals' AND v.id = f.form_id AND v.pid = p.pid
WHERE p.pubpid = 'CW-TRAIN-001' AND e.external_id = 'CW-VISIT-001' AND DATE(e.date) = '2025-01-15'
  AND f.formdir IN ('soap', 'vitals')
ORDER BY f.formdir;
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose", help="Standalone docker-compose binary; defaults to docker compose")
    args = parser.parse_args()
    project = "cwemrverify-" + uuid.uuid4().hex
    cmd = ([args.compose] if args.compose else ["docker", "compose"]) + [
        "-p", project, "-f", str(ROOT / "compose.yaml")
    ]
    env = dict(os.environ, OPENEMR_PORT="0", CLINICALWORLD_PORT="0")

    def compose(*parts, input_text=None, capture=False):
        result = subprocess.run(cmd + list(parts), cwd=ROOT, env=env, check=True, text=True,
                                input=input_text, stdout=subprocess.PIPE if capture else None)
        return result.stdout.strip() if capture else None

    def sql(query):
        return compose(
            "exec", "-T", "openemr", "sh", "-ec",
            'export MYSQL_PWD="$MYSQL_PASS"; exec mariadb -h "$MYSQL_HOST" -u "$MYSQL_USER" '
            '--batch --skip-column-names openemr',
            input_text="START TRANSACTION READ ONLY;\n" + query + "\nCOMMIT;\n", capture=True
        )

    def chart():
        lines = sql(CHART_SQL).splitlines()
        if len(lines) != 3 or lines[0].split("\t") != ["1", "1", "1", "1"]:
            raise RuntimeError("Expected exactly one patient, encounter, SOAP record and vital record.")
        soap, vital = (line.split("\t") for line in lines[1:])
        if (soap[:2] != vital[:2] or soap[2] != "soap" or vital[2] != "vitals"
                or soap[4] != "DoctorGym synthetic training note." or vital[4] != "72/16"):
            raise RuntimeError(f"Unexpected native training forms or links: {lines[1:]}")
        return lines

    def start(*options):
        compose("up", "-d", "--wait", "--wait-timeout", "300", *options, "mysql", "openemr")
        address = compose("port", "openemr", "80", capture=True)
        if not address.startswith("127.0.0.1:"):
            raise RuntimeError("Verification expects a loopback-only OpenEMR port.")
        local_http = build_opener(ProxyHandler({}))
        with local_http.open("http://" + address + "/meta/health/readyz", timeout=10) as response:
            health = json.load(response)
        if health["status"] != "ready" or not health["checks"]["database"]:
            raise RuntimeError("OpenEMR readiness check did not confirm a database connection.")

    def seed():
        compose("run", "--rm", "--no-deps", "-T", "openemr-seed")

    try:
        start()
        if sql("SELECT COUNT(*) FROM patient_data;") != "0":
            raise RuntimeError("Expected an empty patient table in the disposable project.")
        seed()
        first = chart()
        print("PASS fresh database: one training patient, encounter, linked SOAP and Vitals", flush=True)
        seed()
        if chart() != first:
            raise RuntimeError("Second seed changed the training chart.")
        print("PASS repeat seed preserved native records and identifiers", flush=True)
        start("--force-recreate")
        if chart() != first:
            raise RuntimeError("Recreating the database and application containers changed the chart.")
        seed()
        if chart() != first:
            raise RuntimeError("Reseeding after container recreation changed the chart.")
        print("PASS both containers recreated: original identifiers and chart contents persisted", flush=True)
    finally:
        # Only resources under the new UUID project belong to this verification run.
        compose("down", "--volumes")


if __name__ == "__main__":
    main()
