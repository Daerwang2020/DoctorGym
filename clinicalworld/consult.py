"""Local, episode-authenticated multimodal consult replay for browser and tool agents."""
import base64
from contextlib import closing
from datetime import datetime,timedelta
from functools import lru_cache
import hashlib
import hmac
import io
import json
import re
import secrets
import sqlite3
from pathlib import Path
from .runtime import RuntimeFault

TESTS=('potassium','creatinine','glucose')
CHART=('medications','pressure','fluid')+TESTS
PLANS=('observe','recheck_labs','review_respiratory_status')
VIEWS=('overview','left_image','right_image')
FINDINGS=('present','absent','uncertain')


def readiness(state):
    """Workflow consistency, independent of whether the clinical choice was appropriate."""
    plans=state['plans']
    if not plans:
        return 'plan'
    if state['view'] and not any(e['kind']=='image_interpretation' for e in state['evidence']):
        return 'interpret'
    if any(order['status']=='pending' for order in state['orders'].values()):
        return 'wait'
    plan=plans[-1]
    if any(e['kind'].startswith('report_') or e['kind']=='image_interpretation'
           for e in state['evidence'][plan.get('evidence_count',len(state['evidence'])):]):
        return 'reassess'
    if plan['choice']=='recheck_labs' and not state['orders']:
        return 'unfulfilled_order'
    if not state['notes'] or state['notes'][-1]['step']<plan['step']:
        return 'document'
    return 'finish'


@lru_cache(maxsize=64)
def pixels(path,view):
    from PIL import Image,ImageOps
    with Image.open(path) as image:
        image=image.convert('L')
        w,h=image.size
        if view=='left_image':image=image.crop((0,0,(w+1)//2,h))
        if view=='right_image':image=image.crop((w//2,0,w,h))
        image=ImageOps.contain(image,(768,768))
        out=io.BytesIO();image.save(out,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()


class Consult:
    def __init__(self,source,store):
        self.cases=json.loads(Path(source).read_text())
        self.store=store
        with closing(sqlite3.connect(store)) as db:
            db.executescript('CREATE TABLE IF NOT EXISTS visits(id TEXT PRIMARY KEY,auth TEXT,idx INTEGER,state TEXT); CREATE TABLE IF NOT EXISTS actions(id TEXT,request TEXT,action TEXT,result TEXT,PRIMARY KEY(id,request));')
    def create(self,split,seed):
        if split not in ('train','eval') or type(seed)!=int or not 0<=seed<2**31:raise RuntimeFault('Invalid split or seed')
        pool=[i for i,c in enumerate(self.cases) if c['split']==split]
        if not pool:raise RuntimeFault('Empty split',404)
        idx=pool[seed%len(pool)];case=self.cases[idx]
        key=secrets.token_hex(16);token=secrets.token_urlsafe(32)
        state=dict(clock=case['cut'],ward=case['ward'],evidence=[],orders={},plans=[],notes=[],completed=False,steps=0,view=None)
        with closing(sqlite3.connect(self.store)) as db,db:
            db.execute('INSERT INTO visits VALUES(?,?,?,?)',(key,hashlib.sha256(token.encode()).hexdigest(),idx,json.dumps(state)))
        return dict(episode_id=key,token=token,observation=self.public(state,case))
    def public(self,s,c):
        out=dict(s)
        end=datetime.fromisoformat(c['cut'])+timedelta(hours=6)
        orderable=tuple(t for t in TESTS if t not in s['orders']) if datetime.fromisoformat(s['clock'])<end else ()
        out['available']=dict(read=CHART,order=orderable,plan=PLANS,inspect=VIEWS,interpret=FINDINGS)
        out['next_requirement']=readiness(s)
        out['brief']='ICU 利尿后会诊：评估容量状态与化验监测需求，按需检查，记录依据及后续计划。'
        out['orders']={k:{'status':v['status'],'ordered_at':v['ordered_at']} for k,v in s['orders'].items()}
        if s['view']:out['image']=pixels(c['film'],s['view'])
        return out
    def access(self,key,token,request=None,action=None):
        with closing(sqlite3.connect(self.store,timeout=15)) as db,db:
            if request is not None:db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT auth,idx,state FROM visits WHERE id=?',(key,)).fetchone()
            if not row or not hmac.compare_digest(row[0],hashlib.sha256(token.encode()).hexdigest()):
                raise RuntimeFault('Unknown encounter or credential',403)
            c=self.cases[row[1]];s=json.loads(row[2])
            if request is None:return dict(observation=self.public(s,c))
            if not isinstance(request,str) or not 1<=len(request)<=128 or not isinstance(action,dict):raise RuntimeFault('Invalid action request')
            encoded=json.dumps(action,sort_keys=True)
            prior=db.execute('SELECT action,result FROM actions WHERE id=? AND request=?',(key,request)).fetchone()
            if prior:
                if prior[0]!=encoded:raise RuntimeFault('Request ID already used',409)
                result=json.loads(prior[1])
            else:
                if s['completed']:raise RuntimeFault('Episode closed',409)
                reward=self.apply(s,c,action)
                s['steps']+=1
                truncated=s['steps']>=32 and not s['completed']
                s['completed']|=truncated
                result=dict(observation=s,reward=reward,terminated=s['completed'] and not truncated,truncated=truncated)
                db.execute('UPDATE visits SET state=? WHERE id=?',(json.dumps(s),key))
                db.execute('INSERT INTO actions VALUES(?,?,?,?)',(key,request,encoded,json.dumps(result)))
            result['observation']=self.public(result['observation'],c)
            return result

    def apply(self,s,c,a):
        verb=a.get('type'); item=a.get('item')
        def add(kind,value):
            s['evidence'].append(dict(id=f'E{len(s["evidence"])+1}',kind=kind,value=value,seen_at=s['clock']))
        def refs():
            keys=a.get('refs',[])
            if not isinstance(keys,list) or not all(isinstance(k,str) for k in keys) or not set(keys)<={e['id'] for e in s['evidence']}:
                raise RuntimeFault('Unknown evidence citation')
            return list(dict.fromkeys(keys))
        def note():
            value=a.get('text')
            if not isinstance(value,str) or not 1<=len(value.strip())<=1800:raise RuntimeFault('Enter an assessment and rationale (1–1800 characters)')
            return value.strip()
        if verb=='read' and item in CHART:
            if any(e['kind']==item for e in s['evidence']):return 0
            if item in TESTS:
                values=[l for l in c['labs'] if l['test']==item and l['storetime']<=c['cut']]
                if item=='potassium':values=values+[c['index_k']]
                value=sorted(values,key=lambda l:(l['charttime'],l['storetime']))[-5:]
            elif item=='medications':value=dict(loop_start=c['drug_start'],emar=c['medications'])
            elif item=='fluid':value=dict(recorded_foley_ml_last_6h=c['foley'] or None)
            else:value=dict(last_sbp_mmHg=c['sbp'] or None)
            add(item,value);return -0.01
        if verb=='plan' and item in PLANS:
            s['plans'].append(dict(choice=item,text=note(),refs=refs(),at=s['clock'],step=s['steps'],evidence_count=len(s['evidence'])));return 0
        if verb=='inspect' and item in VIEWS:
            if not s['plans']:raise RuntimeFault('Commit an initial plan before requesting pixels')
            s['view']=item
            if not any(e['kind']=='cxr_'+item for e in s['evidence']):
                add('cxr_'+item,dict(study_day=c['day'],view=item));return -0.02
            return 0
        if verb=='interpret' and item in FINDINGS:
            if not s['view']:raise RuntimeFault('Inspect a film first')
            add('image_interpretation',dict(edema=item,rationale=note()));return 0
        if verb=='order' and item in TESTS:
            if item in s['orders']:return 0
            if not s['plans']:raise RuntimeFault('Record a working plan before ordering')
            reason=note()
            end=(datetime.fromisoformat(c['cut'])+timedelta(hours=6)).isoformat(' ')
            if s['clock']>=end:raise RuntimeFault('Observation window ended')
            labs=[l for l in c['labs'] if l['test']==item and s['clock']<l['charttime']<=l['storetime']<=end]
            result=min(labs,key=lambda l:(l['storetime'],l['charttime']),default=None)
            s['orders'][item]=dict(status='pending',ordered_at=s['clock'],reason=reason,result=result,due=result['storetime'] if result else end)
            return -0.02
        if verb=='wait':
            pending=[o for o in s['orders'].values() if o['status']=='pending']
            if not pending:raise RuntimeFault('No pending order')
            s['clock']=min(o['due'] for o in pending)
            for test,o in s['orders'].items():
                if o['status']=='pending' and o['due']<=s['clock']:
                    o['status']='reported' if o['result'] else 'no_record'
                    add('report_'+test,o['result'] or {'status':'no_record_in_window'})
            return 0
        if verb=='document':
            text=note()
            citations=refs()
            if not citations:
                raise RuntimeFault('Cite at least one disclosed evidence ID in the progress note')
            # Catch explicit affirmative execution claims about this encounter.
            # This is a narrow ledger check, not a clinical text entailment scorer.
            if not s['orders'] and re.search(r'(?:^|[.!?。；;:]\s*)(?:(?:we|I)\s+)?(?:ordered\s+|已开(?:具|立|单))',text,re.I):
                raise RuntimeFault('No test order exists in this encounter. Place the order or correct the note.')
            s['notes'].append(dict(text=text,refs=citations,at=s['clock'],step=s['steps'],
                                   order_status={k:v['status'] for k,v in s['orders'].items()}));return 0
        if verb=='finish':
            stage=readiness(s)
            if stage!='finish':raise RuntimeFault('Consult incomplete: '+stage,409)
            cited=set(s['notes'][-1]['refs'])
            evidence=[e for e in s['evidence'] if e['id'] in cited]
            s['completed']=True
            kinds={e['kind'] for e in evidence}
            # Process metrics only. Text quality and clinical appropriateness require separate review.
            assessed=[e for e in s['evidence'] if e['kind']=='image_interpretation']
            s['metrics']=dict(cited_lab=any(e['kind'] in TESTS and e['value'] or e['kind'].startswith('report_') and 'valuenum' in e['value'] for e in evidence),
                              cited_image_interpretation='image_interpretation' in kinds,
                              updated_plan=len(s['plans'])>1 and s['plans'][-1]['step']<s['notes'][-1]['step'] and bool(set(s['plans'][-1]['refs'])-set(s['plans'][0]['refs'])),
                              image_correct=(assessed[-1]['value']['edema']==c['edema']) if c['edema'] and assessed else None)
            extra=any(e['kind']=='image_interpretation' or
                      (e['kind']=='pressure' and e['value']['last_sbp_mmHg'] is not None) or
                      (e['kind']=='fluid' and e['value']['recorded_foley_ml_last_6h'] is not None) or
                      (e['kind']=='medications' and e['value']['loop_start']) for e in evidence)
            s['metrics']['cited_context']=bool(extra)
            return sum(float(s['metrics'][k]) for k in ('cited_lab','cited_context','updated_plan'))/3
        raise RuntimeFault('Invalid consult action')
