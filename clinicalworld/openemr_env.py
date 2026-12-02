"""Browser actions on OpenEMR's English physician UI, using a private browser session."""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from clinicalworld.openemr_target import resolve_target


class OpenEMRError(RuntimeError):
    """The requested screen, session or selection could not be confirmed."""


def _one(items, field, value, label):
    matches = [item for item in items if item[field] == value]
    if len(matches) != 1:
        raise OpenEMRError(f"Expected one matching {label}, found {len(matches)}")
    return matches[0]


class OpenEMREnv:
    """Native OpenEMR navigation plus a local-only note on the training encounter.

    step returns observations read from the active OpenEMR UI. Use the IDs returned by
    finder/visits to disambiguate people sharing a name or visits sharing a date.
    """

    def __init__(self, *, target=None, url=None, headed=False, executable=None, timeout=20000):
        self.target = resolve_target(target, url)
        self.headed = headed
        self.executable = executable
        self.timeout = timeout
        self.page = self._browser = self._pw = None
        self._screen = self._patient = self._visit = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        try:
            if self._browser:
                self._browser.close()
        finally:
            if self._pw:
                self._pw.stop()
            self.page = self._browser = self._pw = None
            self._screen = self._patient = self._visit = None

    def reset(self):
        self.close()
        try:
            from playwright.sync_api import Error, sync_playwright
        except ImportError:
            raise OpenEMRError("Install the openemr extra and Playwright Chromium first") from None

        self._browser_error = Error
        phase = "launching Chromium"
        try:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=not self.headed, executable_path=self.executable)
            self.page = self._browser.new_page(viewport={"width": 1440, "height": 960})
            self.page.set_default_timeout(self.timeout)
            if self.target["target"] == "local":
                registration = self.page.locator(".product-registration-modal")
                self.page.add_locator_handler(registration, lambda: registration.get_by_role(
                    "button", name="Ask again later", exact=True).click())
            phase = "opening the OpenEMR login screen"
            self.page.goto(self.target["url"], wait_until="domcontentloaded")
            user_field = self.page.locator("input[name=authUser]")
            user_field.wait_for()
            if not self._login_origin_matches(user_field):
                raise OpenEMRError("The login page or login form changed origin")
            phase = "signing in and loading the English physician menu"
            if self.target["target"] == "demo":
                user = password = "physician"
            else:
                user = os.environ.get("OPENEMR_USER", "trainer")
                password = os.environ.get("OPENEMR_PASSWORD", "DoctorGym-Local!")
            user_field.fill(user)
            password_field = self.page.locator("input[name=clearPass], input[name=authPass]:visible").first
            password_field.fill(password)
            password_field.press("Enter")
            self.page.locator("#mainMenu").get_by_text("Finder", exact=True).wait_for()
            self._screen = "home"
            return self.observe()
        except Error:
            self.close()
            raise OpenEMRError(f"OpenEMR stopped while {phase}. Check the browser, server and configured login.") from None
        except Exception:
            self.close()
            raise

    def _login_origin_matches(self, field):
        expected = urlsplit(self.target["url"])
        action = field.evaluate("el => el.form.action || window.location.href")
        return all((urlsplit(u).scheme, urlsplit(u).netloc) == (expected.scheme, expected.netloc)
                   for u in (action, self.page.url))

    @property
    def _active(self):
        return self.page.frame_locator("#framesDisplay .frameDisplay:visible > iframe")

    @property
    def _active_frame(self):
        return self.page.locator("#framesDisplay .frameDisplay:visible > iframe").element_handle().content_frame()

    def _check_chart(self):
        if self._patient is None:
            raise OpenEMRError("Select a patient from Finder first")
        banner = self.page.locator("#attendantData .ptName")
        if not banner.is_visible() or banner.inner_text().strip() != self._patient["banner"]:
            raise OpenEMRError("The active patient has changed. Select the intended patient from Finder again.")

    def step(self, action, **parameters):
        if self.page is None:
            raise OpenEMRError("Call reset() first")
        handlers = {"finder": self._finder, "open_patient": self._open_patient, "dashboard": self._dashboard,
                    "visits": self._visits, "open_visit": self._open_visit,
                    "append_soap": self._append_soap, "read_soap": self._read_soap}
        if action not in handlers:
            raise ValueError("Unknown OpenEMR action: " + str(action))
        try:
            result = handlers[action](**parameters)
            observation = self.observe()
            if action in ("append_soap", "read_soap"):
                observation["soap"] = result
            return observation
        except self._browser_error:
            # Playwright errors may contain session URLs, tokens and page contents.
            raise OpenEMRError(f"OpenEMR could not complete {action}; check the active English screen and session.") from None

    def _finder(self, query=""):
        self.page.locator("#mainMenu").get_by_text("Finder", exact=True).click()
        frame = self._active
        search = frame.locator("input[type=search][aria-controls=pt_table]:visible")
        # OpenEMR can briefly show the old Finder document before it reloads.
        # If the reload discarded the query, re-enter it in the new document.
        for _ in range(3):
            search.wait_for()
            frame.locator("#pt_table_info").wait_for()
            if search.input_value() != query:
                search.fill(query)
                search.press("Enter")
            status = self._active_frame.wait_for_function("""query => {
                const input = document.querySelector('input[type=search][aria-controls=pt_table]');
                if (!input || !window.jQuery?.fn.dataTable?.isDataTable('#pt_table')) return false;
                if (input.value !== query) return 'reloaded';
                const table = window.jQuery('#pt_table').DataTable();
                const request = table.ajax.params();
                const reply = table.ajax.json();
                return request && reply && request.sSearch === query &&
                    Number(reply.sEcho) === Number(request.sEcho) && 'ready';
            }""", arg=query)
            if status.json_value() == "ready":
                break
        else:
            raise OpenEMRError("OpenEMR Finder reloaded before the search finished")
        self._screen, self._patient, self._visit = "finder", None, None

    def _patients(self):
        return self._active.locator("#pt_table tbody tr[id^='pid_']").evaluate_all("""rows => rows.map(row => ({
            id: row.id.slice(4), name: row.querySelector('a')?.innerText.trim()
        })).filter(p => p.name)""")

    def _open_patient(self, name=None, patient_id=None):
        if self._screen != "finder":
            raise OpenEMRError("Open Finder before selecting a patient")
        if (name is None) == (patient_id is None):
            raise ValueError("Supply exactly one of name or patient_id")
        row = _one(self._patients(), "name" if patient_id is None else "id",
                   name if patient_id is None else str(patient_id), "patient")
        if not row["id"].isdigit():
            raise OpenEMRError("Invalid patient row in Finder")
        self._active.locator(f"#pt_table #pid_{row['id']}").get_by_text(row["name"], exact=True).click()
        self._active.locator("#medical_problem_ps_expand").wait_for(state="attached")
        params = parse_qs(urlsplit(self._active_frame.url).query)
        if params.get("set_pid") != [row["id"]]:
            raise OpenEMRError("The opened chart does not match the selected Finder row")
        banner = self.page.locator("#attendantData .ptName")
        banner.wait_for()
        self._patient = dict(row, banner=banner.inner_text().strip())
        self._screen, self._visit = "dashboard", None

    def _dashboard(self):
        self._check_chart()
        if not self._active.locator("#medical_problem_ps_expand").count():
            dashboard = self.page.locator("#tabs_div .tabTitle").filter(has_text=re.compile(r"^Dashboard$"))
            if dashboard.count():
                dashboard.click()
            else:
                self.page.locator("#attendantData .ptName").click()
        self._active.locator("#medical_problem_ps_expand").wait_for(state="attached")
        self._screen, self._visit = "dashboard", None

    def _visits(self):
        self._check_chart()
        history = self.page.locator("#tabs_div .tabTitle").filter(has_text=re.compile(r"^Visit History$"))
        if history.count():
            history.click()
        else:
            self.page.locator("#attendantData a[title='Visit History']").click()
        self._active.locator("#encounters").wait_for()
        self._screen, self._visit = "visits", None

    def _visit_rows(self):
        return self._active.locator("#encounters tr.encrow").evaluate_all("""rows => rows.map(row => ({
            id: row.id.split('~')[0], date: row.cells[0].innerText.trim(),
            forms: Array.from(row.querySelectorAll('[data-original-title], [data-formdir]'))
                .filter(e => e.tagName === 'DIV').map(e => e.innerText.trim()).filter(Boolean)
        }))""")

    def _open_visit(self, date=None, visit_id=None):
        if self._screen != "visits":
            raise OpenEMRError("Open the visit history before selecting a visit")
        self._check_chart()
        if (date is None) == (visit_id is None):
            raise ValueError("Supply exactly one of date or visit_id")
        row = _one(self._visit_rows(), "date" if visit_id is None else "id",
                   date if visit_id is None else str(visit_id), "visit")
        if not row["id"].isdigit():
            raise OpenEMRError("Invalid visit in history")
        self._active.locator(f"#encounters tr.encrow[id^='{row['id']}~'] td").first.click()
        forms = self._active.frame_locator("iframe[src^='forms.php']")
        forms.locator("#encounter_forms").wait_for()
        params = parse_qs(urlsplit(self._active_frame.url).query)
        if params.get("set_encounter") != [row["id"]]:
            raise OpenEMRError("The encounter summary does not match the selected visit")
        self._screen, self._visit = "visit", row
        for header in forms.locator(".form_header > a:visible").all():
            target = header.get_attribute("data-target") or ""
            if re.fullmatch(r"#divid_\d+", target):
                report = forms.locator(target)
                if not report.is_visible():
                    header.click()
                    report.wait_for()

    def _check_soap_target(self):
        if self.target["target"] != "local":
            raise OpenEMRError("This SOAP action requires the local training instance")
        if self._screen != "visit":
            raise OpenEMRError("Open the training encounter first")
        self._check_chart()

    def _append_soap(self, text):
        self._check_soap_target()
        from clinicalworld.openemr_soap import append_soap
        return append_soap(self, text)

    def _read_soap(self):
        self._check_soap_target()
        from clinicalworld.openemr_soap import read_soap
        return read_soap(self)

    def observe(self):
        if self.page is None:
            raise OpenEMRError("Call reset() first")
        # OpenEMR can replace its active iframe as a tab switches. Repeat the read on
        # the replacement document without replaying the action that initiated it.
        for attempt in range(3):
            try:
                return self._read_screen()
            except self._browser_error as exc:
                transient = any(hint in str(exc).lower() for hint in
                                ("execution context was destroyed", "frame was detached", "frame has been detached"))
                if not transient or attempt == 2:
                    raise OpenEMRError("The active OpenEMR screen is unavailable or changed") from None

    def _read_screen(self):
        observation = {"screen": self._screen, "target": self.target["target"]}
        if self._screen == "home":
            self.page.locator("#mainMenu").get_by_text("Finder", exact=True).wait_for()
        elif self._screen == "finder":
            self._active.locator("#pt_table").wait_for()
            observation["patients"] = self._patients()
        else:
            self._check_chart()
            observation["patient"] = {key: self._patient[key] for key in ("id", "name")}
            if self._screen == "dashboard":
                self._active.locator("#medical_problem_ps_expand").wait_for(state="attached")
                observation["sections"] = self._active.locator("h6").evaluate_all(
                    "els => els.filter(e => e.getClientRects().length).map(e => e.innerText.trim()).filter(Boolean)")
                clinical_fields = "#allergy_ps_expand:visible, #medical_problem_ps_expand:visible, #medication_ps_expand:visible"
                observation["summary"] = self._active.locator(clinical_fields).evaluate_all(
                    "els => Object.fromEntries(els.map(e => [e.id.replace(/_ps_expand$/, ''), e.innerText.trim()]))")
            elif self._screen == "visits":
                self._active.locator("#encounters").wait_for()
                observation["visits"] = self._visit_rows()
            elif self._screen == "visit":
                forms = self._active.frame_locator("iframe[src^='forms.php']")
                forms.locator("#encounter_forms").wait_for()
                current_id = parse_qs(urlsplit(self._active_frame.url).query).get("set_encounter")
                if current_id != [self._visit["id"]]:
                    raise OpenEMRError("The active encounter has changed. Reopen it from visit history.")
                observation["visit"] = dict(self._visit)
                reports = forms.locator(".form_header > a:visible").evaluate_all("""links => links.map(link => {
                    const target = link.getAttribute('data-target') || '';
                    const body = target.startsWith('#') && document.getElementById(target.slice(1));
                    return {title: link.innerText.trim(), text: body && body.getClientRects().length
                        ? body.innerText.trim() : null};
                })""")
                observation["reports"] = reports
                observation["form_headers"] = [report["title"] for report in reports]
        return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("local", "demo"))
    parser.add_argument("--url", help="Override the local instance URL")
    parser.add_argument("--patient", help="Exact Finder label, for example 'DoctorGym, Casey'")
    parser.add_argument("--date", help="Exact display date of the visit")
    parser.add_argument("--headed", action="store_true", help="Show the browser during execution")
    parser.add_argument("--executable", help="Chromium or Chrome executable path")
    args = parser.parse_args()
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    executable = args.executable or (str(mac_chrome) if mac_chrome.is_file() else None)
    try:
        with OpenEMREnv(target=args.target, url=args.url, headed=args.headed, executable=executable) as env:
            demo = env.target["target"] == "demo"
            patient = args.patient or ("Belford, Phil" if demo else "DoctorGym, Casey")
            date = args.date or ("2014-02-01" if demo else "2025-01-15")
            print(json.dumps(env.reset(), ensure_ascii=False), flush=True)
            actions = (("finder", {"query": patient.split(",")[0]}), ("open_patient", {"name": patient}),
                       ("dashboard", {}), ("visits", {}), ("open_visit", {"date": date}))
            for action, parameters in actions:
                print(json.dumps(env.step(action, **parameters), ensure_ascii=False), flush=True)
    except (OpenEMRError, ValueError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
