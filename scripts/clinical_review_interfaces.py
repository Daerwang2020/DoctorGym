"""Local browser and MCP adapters for a clinical reassessment encounter."""
import asyncio
import base64
from contextlib import ExitStack
import json
import os
from pathlib import Path
import queue
import sys
import threading

if __package__:
    from .clinical_review_env import ReviewEpisode
    from .run_clinical_review_pair import form_order
else:
    from clinical_review_env import ReviewEpisode
    from run_clinical_review_pair import form_order


SEMANTIC_INSTRUCTIONS = (
    '每轮提交一项 JSON 操作。查看病历 {"op":"open_chart"} 或打开复查报告 {"op":"open_report"}。'
    '签署病程 {"op":"sign_note","value_mmol_l":数值或null,"source":"本次回报编号或空串",'
    '"plan":"maintain/add/revise/defer/other之一","note":"临床依据和处置意向"}。'
    '提交医嘱决定 {"op":"commit_order","action":"maintain/add/revise/defer之一","target":null,'
    '"operation":null,"order_text":""}。新增需医嘱内容；修订需既有医嘱编号、replace 或 stop 和具体医嘱内容。'
    '结束 {"op":"finish"}。病程签署、实际医嘱决定和结束是三个分别提交的动作。'
)


class SemanticChannel:
    instructions = SEMANTIC_INSTRUCTIONS
    def __init__(self, episode):
        self.episode = episode

    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self.stack = ExitStack()
        try:
            pw = self.stack.enter_context(sync_playwright())
            opts = {"headless": True, "args": ["--disable-dev-shm-usage", "--no-sandbox"]}
            if os.getenv("CHROME_BIN"):
                opts["executable_path"] = os.environ["CHROME_BIN"]
            browser = pw.chromium.launch(**opts)
            self.stack.callback(browser.close)
            self.page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1)
            self.page.set_default_timeout(5000)
            self.page.route("**/*", self.route)
            self.page.goto("http://127.0.0.1/")
            self.page.wait_for_function("window.ready > 0")
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *_):
        self.stack.close()

    def route(self, route):
        req = route.request
        if req.url == "http://127.0.0.1/" and req.method == "GET":
            page = Path(__file__).resolve().parents[1] / "clinicalworld/static/review_decision.html"
            route.fulfill(status=200, content_type="text/html;charset=UTF-8", body=page.read_text())
        elif req.url == "http://127.0.0.1/state" and req.method == "GET":
            route.fulfill(json=self.episode.view())
        elif req.url == "http://127.0.0.1/action" and req.method == "POST":
            try:
                response = {"state": self.episode.act(req.post_data_json)}
            except (TypeError, ValueError) as err:
                response = {"error": str(err)}
            route.fulfill(json=response)
        else:
            route.abort()

    def observe(self):
        text = self.page.locator("body").inner_text()
        rows = self.page.locator("#evidence").inner_text()
        report = self.episode.report_visible and self.page.locator("#screen").inner_text() == "复查检验报告" and all(
            r["id"] in rows and r["value"] in rows for r in self.episode.case["report"])
        image = self.page.screenshot(type="png")
        return dict(text=text, report_rendered=report,
                    image_url="data:image/png;base64," + base64.b64encode(image).decode("ascii"))

    def apply(self, action):
        op = action.get("op")
        before = self.page.evaluate("window.ready")
        primitives = 0
        if op in ("open_chart", "open_report", "finish"):
            self.page.locator("#" + {"open_chart": "chart", "open_report": "report", "finish":"finish"}[op]).click()
        elif op in ("sign_note", "commit_order"):
            if op == "commit_order" and self.episode.form_v2:
                action = form_order(action)
            form = self.page.locator("#note" if op == "sign_note" else "#order")
            fields = ("value_mmol_l", "source", "plan", "note") if op == "sign_note" else (
                "action", "target", "operation", "order_text")
            for name in fields:
                data = action.get(name)
                value = "" if data is None else str(data)
                field = form.locator("[name='" + name + "']")
                if name in ("plan", "action", "operation"):
                    if value not in (("","maintain","add","revise","defer","other")
                                     if name != "operation" else ("","replace","stop")):
                        raise ValueError("Invalid menu selection")
                    field.select_option(value)
                else:
                    field.fill(value)
                primitives += 1
            form.get_by_role("button").click()
        else:
            raise ValueError("Unknown operation")
        self.page.wait_for_function(f"window.ready > {int(before)}")
        msg = self.page.locator("#message").inner_text()
        if msg != "已记录":
            raise ValueError(msg)
        return primitives+1


def serve_mcp(episode):
    from mcp.server.fastmcp import FastMCP
    app = FastMCP("DoctorGym clinical reassessment")
    @app.tool()
    def chart_view() -> dict:
        """Return only the currently opened chart section, signed note and order ledger."""
        return episode.view()
    @app.tool()
    def chart_step(action: dict) -> dict:
        """Apply one explicit chart, note, order or end-of-consult transaction."""
        try:
            return {"state": episode.act(action)}
        except (ValueError, TypeError) as err:
            return {"error": str(err)}
    app.run(transport="stdio")


class MCPChannel:
    instructions = SEMANTIC_INSTRUCTIONS
    def __init__(self, episode):
        self.episode = episode
        self.requests, self.responses = queue.Queue(), queue.Queue()

    async def _serve(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        e = self.episode
        command = StdioServerParameters(command=sys.executable, env=dict(os.environ), args=[
            str(Path(__file__).resolve()), str(e.panel_path), str(e.db_path), e.session_id, e.case_id,
            *getattr(self, "server_options", ())])
        with open(os.devnull, "w") as errlog:
            async with stdio_client(command, errlog=errlog) as streams, ClientSession(*streams) as session:
                await session.initialize()
                if {"chart_view","chart_step"} != {t.name for t in (await session.list_tools()).tools}:
                    raise ValueError("MCP chart tools unavailable")
                self.responses.put((True, None))
                while True:
                    item = await asyncio.to_thread(self.requests.get)
                    if item is None:
                        return
                    name, args = item
                    try:
                        result = await session.call_tool(name, args)
                        if result.isError or not result.content:
                            raise RuntimeError("MCP tool error")
                        data = json.loads(result.content[0].text)
                        self.responses.put((True, data))
                    except Exception as err:
                        self.responses.put((False, err))

    def _thread(self):
        try:
            asyncio.run(self._serve())
        except BaseException as err:
            self.responses.put((False, err))

    def receive(self):
        ok, result = self.responses.get(timeout=40)
        if not ok:
            raise RuntimeError("MCP stdio transport failed") from result
        return result

    def __enter__(self):
        self.t = threading.Thread(target=self._thread, daemon=True)
        self.t.start()
        self.receive()
        return self

    def __exit__(self, *_):
        self.requests.put(None)
        self.t.join(timeout=6)

    def observe(self):
        self.requests.put(("chart_view", {}))
        state = self.receive()
        return {"text": json.dumps(state,ensure_ascii=False), "report_rendered": self.episode.report_visible and state["screen"]=="report"
                and state["evidence"] == self.episode.case["report"]}

    def apply(self, action):
        self.requests.put(("chart_step", {"action": action}))
        result = self.receive()
        if "error" in result:
            raise ValueError(result["error"])
        return 1


if __name__ == "__main__":
    cls = ReviewEpisode
    if sys.argv[5:] == ["--chronological"]:
        from clinical_review_chronological import ChronologicalEpisode
        cls = ChronologicalEpisode
    serve_mcp(cls(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]))
