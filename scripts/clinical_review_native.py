"""Screenshot/pointer entry to an authenticated OpenEMR medication-review encounter."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from time import sleep
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clinicalworld.openemr_env import OpenEMREnv, OpenEMRError

FORM = '/interface/forms/dgreview/view.php'
BRIDGE = '/interface/forms/dgreview/episode-bridge'
SCHEMA = ('当前观测是一张 1440×960 像素的 OpenEMR 截图。仅操作当前就诊表单。每次仅一个动作。'
          '坐标以左上角为原点，单位为截图像素。返回 JSON：'
          '{"op":"click","x":整数,"y":整数}，{"op":"type","text":"输入至已聚焦字段"},'
          '{"op":"key","key":"Tab/Shift+Tab/Enter/Space/Backspace/ArrowDown/ArrowUp/Control+A/Escape"},'
          '或 {"op":"scroll","dy":垂直像素}。签署病程和提交实际医嘱是分开的操作。')


def chart_alias(case_id):
    return hashlib.sha256(('dg-native-chart-v1|' + case_id).encode()).hexdigest()[:12]


class NativeChannel:
    instructions = SCHEMA

    def __init__(self, episode):
        self.episode = episode
        self.alias = chart_alias(episode.case_id)
        self.url = os.environ.get('DG_NATIVE_OPENEMR_URL', 'http://127.0.0.1:19734').rstrip('/')
        endpoint = urlsplit(self.url)
        if (endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port
                or self.url != f'http://127.0.0.1:{endpoint.port}'):
            raise ValueError('Use an isolated review EHR on a numeric loopback port')
        if os.getenv('OPENEMR_USER') != 'clinician' or not os.getenv('OPENEMR_PASSWORD'):
            raise ValueError('Load the isolated review OpenEMR credentials before running')
        self.env = OpenEMREnv(target='local', url=self.url, executable=os.getenv('CHROME_BIN'), timeout=35000)
        self.form_url = self.url + FORM + '?chart=' + self.alias

    def __enter__(self):
        from playwright.sync_api import TimeoutError as BrowserTimeout

        for attempt in range(3):
            try:
                return self._open_encounter()
            except (OpenEMRError, BrowserTimeout):
                if attempt == 2:
                    raise
                sleep(attempt + 1)

    def _open_encounter(self):
        try:
            self.env.reset()
            self.page = self.env.page
            self.page.context.route('**/*', self._route)
            self.env.step('finder', query='C' + self.alias)
            self.env.step('open_patient', name='Review, C' + self.alias)
            self.env.step('visits')
            self.env.step('open_visit', date='2026-01-01')
            self.frame = self.env._active_frame
            response = self.frame.goto(self.form_url, wait_until='domcontentloaded')
            if not response or response.status != 200:
                raise RuntimeError('Authenticated reassessment encounter failed')
            self.frame.locator('#dg-native-encounter[data-ready="true"]').wait_for()
            return self
        except Exception:
            self.env.close()
            raise

    def __exit__(self, *args):
        self.env.close()

    def _route(self, route):
        request = route.request
        expected = urlsplit(self.url)
        address = urlsplit(request.url)
        if (address.scheme, address.netloc) != (expected.scheme, expected.netloc):
            return route.abort()
        if address.path != BRIDGE:
            return route.continue_()
        if request.frame.url != self.form_url or request.frame != self.frame:
            return route.abort()
        try:
            if request.method == 'GET':
                view = self.episode.view()
            elif request.method == 'POST':
                action = request.post_data_json
                view = self.episode.act(action)
            else:
                return route.abort()
        except (TypeError, ValueError, KeyError) as exc:
            # Reasons returned by the shared validator are safe for this authorized chart.
            return route.fulfill(status=422, content_type='application/json',
                                 body=json.dumps({'error': str(exc)[:120]}, ensure_ascii=False))
        return route.fulfill(status=200, headers={'Cache-Control': 'no-store'},
                             content_type='application/json', body=json.dumps(view, ensure_ascii=False))

    def observe(self):
        if self.frame.url != self.form_url:
            raise RuntimeError('Lost assigned native encounter')
        self.frame.wait_for_function("document.body.dataset.busy!=='1'")
        state = self.episode.view()
        visible = False
        if self.episode.report_visible and state['screen'] == 'report':
            # Privileged instrumentation. Leave evidence and IDs out of the model input.
            reference_ids = [r['id'] for r in self.episode.case['report']]
            visible = self.frame.evaluate("""ids => [...document.querySelectorAll('#evidence [data-row]')].some(row => {
              if (!ids.includes(row.dataset.row)) return false;
              const r=row.getBoundingClientRect(), p=row.parentNode.getBoundingClientRect();
              const x=r.x+r.width/2, y=r.y+r.height/2;
              const top=document.elementFromPoint(x,y);
              return r.top>=Math.max(0,p.top) && r.bottom<=Math.min(innerHeight,p.bottom)
                && r.left>=0 && r.right<=innerWidth && !!top && row.contains(top);
            })""", reference_ids)
        png = self.page.screenshot(type='png', full_page=False)
        return {'image_url': 'data:image/png;base64,' + base64.b64encode(png).decode(),
                'report_rendered': bool(visible)}

    def apply(self, prediction):
        op = prediction.get('op')
        if op == 'click':
            x, y = prediction.get('x'), prediction.get('y')
            if type(x) is not int or type(y) is not int or not (0 <= x < 1440 and 0 <= y < 960):
                raise ValueError('Expected integer screenshot coordinates')
            box = self.frame.frame_element().bounding_box()
            if not box or not (box['x'] <= x < box['x']+box['width'] and
                               box['y'] <= y < box['y']+box['height']):
                raise ValueError('Pointer is outside this encounter form')
            self.page.mouse.click(x, y)
        elif op == 'type':
            text = prediction.get('text')
            if not isinstance(text, str) or not (1 <= len(text) <= 3500):
                raise ValueError('Expected input text')
            if not self.frame.evaluate("['INPUT','TEXTAREA'].includes(document.activeElement.tagName)"):
                raise ValueError('Focus a text field to enter text')
            self.page.keyboard.insert_text(text)
        elif op == 'key':
            key = prediction.get('key')
            if key not in ('Tab','Shift+Tab','Enter','Space','Backspace','ArrowDown','ArrowUp','Control+A','Escape'):
                raise ValueError('Unavailable keyboard operation')
            if not self.frame.evaluate('document.hasFocus()'):
                raise ValueError('Focus the encounter first')
            self.page.keyboard.press(key)
        elif op == 'scroll':
            dy = prediction.get('dy')
            if type(dy) is not int or not -1500 <= dy <= 1500:
                raise ValueError('Expected a vertical scroll in pixels')
            self.page.mouse.wheel(0, dy)
        else:
            raise ValueError('Expected a screenshot pointer or keyboard action')
        self.page.wait_for_timeout(100)
        return 1


class NormalizedNativeChannel(NativeChannel):
    """Use a normalized pointer coordinate contract on the identical native screenshot."""
    instructions = SCHEMA.replace("单位为截图像素", "横纵轴各自归一化到 0–1000，0 为左/上边缘，1000 为右/下边缘")

    def apply(self, prediction):
        if prediction.get("op") == "click":
            x, y = prediction.get("x"), prediction.get("y")
            if type(x) is not int or type(y) is not int or not (0 <= x <= 1000 and 0 <= y <= 1000):
                raise ValueError("Expected integer pointer coordinates in 0–1000")
            prediction = dict(prediction, x=round(x * 1439 / 1000), y=round(y * 959 / 1000))
        return super().apply(prediction)
