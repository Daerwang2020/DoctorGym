"""Provision pseudonymous OpenEMR encounters or exercise a fictional chart by pointer."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from clinical_review_env import ReviewEpisode, initialize
from clinical_review_native import NativeChannel, chart_alias
from serve_clinical_review import load_panel


def seed(panels, project='doctorgym-clinical-native-v1'):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
        raise ValueError("Invalid Compose project name")
    aliases = {chart_alias(key) for path in panels for key in load_panel(path)[1]}
    args = ['docker','exec','-i','-u','apache',project + '-openemr-1',
            'php','/tmp/dg-review-chart-seed.php']
    subprocess.run(args, input=json.dumps(sorted(aliases)), text=True, check=True)


def smoke(panel, operation):
    if not panel.samefile(Path(__file__).resolve().parents[1] / 'examples/clinical_review_demo.json'):
        raise ValueError('Only the included fictional chart is used for the pointer check')
    with TemporaryDirectory() as d:
        db = Path(d) / 'ledger.sqlite'
        initialize(db)
        ep = ReviewEpisode.allocate(panel, db, 'DEMO-01', 'scripted-smoke')
        with NativeChannel(ep) as browser:
            assert browser.observe()['report_rendered'] is False
            cdp = browser.page.context.new_cdp_session(browser.page)
            cdp.send('DOM.enable')
            cdp.send('CSS.enable')
            nodes = cdp.send('DOM.getFlattenedDocument', {'depth': -1, 'pierce': True})['nodes']
            node = next(n for n in nodes if 'open_report' in n.get('attributes', []))
            fonts = cdp.send('CSS.getPlatformFontsForNode', {'nodeId': node['nodeId']})['fonts']
            if not any(f['glyphCount'] and any(k in f['familyName'].lower() for k in
                       ('cjk','uming','ukai','wqy','wenquanyi','source han','simplified chinese','pingfang','heiti','songti'))
                       for f in fonts):
                raise RuntimeError('Chinese characters in the report control lack a verified glyph font')
            print('Chromium rendered Chinese control with', ', '.join(f['familyName'] for f in fonts if f['glyphCount']))
            count = 0
            def act(action):
                nonlocal count
                count += 1
                browser.apply(action)
            def click(selector):
                field = browser.frame.locator(selector)
                box = field.bounding_box()
                act(dict(op='click', x=round(box['x'] + box['width']/2),
                         y=round(box['y'] + box['height']/2)))
            def enter(selector, text):
                click(selector)
                act(dict(op='type',text=text))
            plan = 'add' if operation == 'add' else 'revise'
            click('#open_report')
            assert browser.observe()['report_rendered'] is True
            enter('#value','4.6')
            enter('#source','E6')
            enter('#note','Synthetic receipt and ledger check.')
            click(f'input[name="plan"][value="{plan}"]')
            click('#sign_note')
            signed = ep.readback()
            assert signed['signed_note']['source']=='E6' and signed['signed_note']['value_mmol_l']==4.6
            assert signed['signed_note']['plan']==plan and not signed['ledger_changed']
            click(f'input[name="action"][value="{plan}"]')
            if plan=='revise':
                click('#target')
                act(dict(op='key',key='ArrowDown'))
                act(dict(op='key',key='Enter'))
                click(f'input[name="operation"][value="{operation}"]')
            enter('#order_text','Synthetic order for transport validation.')
            click('#commit_order')
            click('#finish')
            final=ep.readback()
            assert final['ledger_changed'] and final['finished'] and final['report_opened']
            assert final['committed_order']['action']==plan
            rows = {r['id']:r['status'] for r in final['readback_orders']}
            assert ('new:1' in rows)==(operation!='stop')
            assert rows['E3']=={'add':'active','replace':'replaced','stop':'stopped'}[operation]
            print(f'PASS synthetic native {operation} in {count} one-action steps using DOM-selected pixel centers; verified report, signed note, order transaction and finish.')


if __name__ == '__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', nargs='+', type=Path)
    p.add_argument('--compose-project', default='doctorgym-clinical-native-v1')
    p.add_argument('--smoke', type=Path)
    p.add_argument('--operation',choices=('add','replace','stop'),default='add')
    args=p.parse_args()
    if args.seed:
        seed(args.seed, args.compose_project)
    if args.smoke:
        smoke(args.smoke,args.operation)
    if not args.seed and not args.smoke:
        p.error('Select a seed or smoke action')
