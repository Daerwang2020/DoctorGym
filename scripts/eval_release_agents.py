"""Freeze patient-distinct interactive episodes, run loopback models and score paired trajectories."""
import argparse
import concurrent.futures
import hashlib
import json
from collections import Counter
import os
from pathlib import Path
import random
import sys
import time
import urllib.request

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from clinicalworld.recheck_benchmark import DEPARTMENTS, PROBABILITIES, RecheckEnv

VERSION='doctorgym-interactive-v1'
TRACKS=[(d,e) for d in DEPARTMENTS for e in ('order','infusion')]
N=300


def freeze(root):
    pools={}
    for d,e in TRACKS:
        env=RecheckEnv(root,'eval',e,d)
        pools[d,e]=sorted([(hashlib.sha256(f'{VERSION}|{d}|{e}|{r["patient"]}'.encode()).hexdigest(),i,r['patient']) for i,r in enumerate(env.cases)],reverse=True)
        env.close()
    used=set(); selected=[]
    while len(selected)<N:
        before=len(selected)
        for track in TRACKS:
            while pools[track]:
                token,i,p=pools[track].pop()
                if p not in used:
                    selected.append((*track,i,token))
                    used.add(p);break
            if len(selected)==N:break
        if len(selected)==before:raise ValueError('Insufficient distinct patients')
    return selected


def choose(port,model,prompt):
    payload=dict(model=model,messages=[{'role':'user','content':prompt}],max_tokens=4,
                 temperature=0,chat_template_kwargs={'enable_thinking':False},
                 structured_outputs={'choice':list('ABCDE')})
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req,timeout=90) as resp:
                reply=json.load(resp)
            a=reply['choices'][0]['message']['content'].strip()
            if a not in list('ABCDE'):raise ValueError('Unexpected action')
            return 'ABCDE'.index(a),reply.get('usage',{})
        except (OSError,ValueError):
            if attempt==2:raise
            time.sleep(2**attempt)


def prompt_for(obs,info,exposure):
    # Cap by channel and hour identically for both models. Every read remains in history.
    history=[]
    for h in info['history']:
        events=h['events']
        ids=np.linspace(0,len(events)-1,min(3,len(events)),dtype=int) if events else []
        history.append([h['channel'],len(events),[
            [events[i]['source'],str(events[i]['data'])[:180]] for i in ids]])
    menu=' '.join(f'{letter}={v}' for letter,v in zip('ABCDE',info['actions']))
    labs=f'Current K={obs[9]}, prior K={obs[10]}.' if info['minutes_to_index']==0 else 'Index labs pending.'
    return (f'ICU: {info["unit"]}. Loop-diuretic {exposure} cohort. Forecast whether another potassium measurement will be recorded within six hours AFTER the index result. '
            'Historical behavior endpoint. Seven probability forecasts are scored by mean squared error. Each optional evidence-channel query costs 0.01. '
            f'Minutes until index result: {info["minutes_to_index"]}. {labs} Previous forecasts: {info["forecasts"]}. '
            f'Acquired evidence [channel,count,sampled rows]: {history}. '
            f'Current phase: {info["phase"]}. Choose next action: {menu}. Return one letter.')


def episode(root,track,model,port,out):
    d,e,index,token=track
    dest=out/(token+'.json')
    if dest.exists():return
    env=RecheckEnv(root,'eval',e,d)
    try:
        obs,info=env.reset(options={'case_index':index})
        actions=[];pred=[];cost=0;usage=Counter();ret=0
        while True:
            a,u=choose(port,model,prompt_for(obs,info,e)); usage.update({k:v for k,v in u.items() if isinstance(v,int)})
            actions.append(int(a))
            if info['phase']=='forecast':pred.append(PROBABILITIES[a])
            else:cost+=int(a!=0)
            obs,r,done,truncated,info=env.step(a);ret+=r
            if done or truncated:break
        assert len(actions)==13 and len(pred)==7
        y=int(env.row['repeat'])
        result=dict(token=token,track=d+'/'+e,actions=actions,forecast=pred,outcome=y,calls=len(actions),
                    queries=cost,net=ret,usage=usage)
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(dest)
    finally:env.close()


def evaluate(root,model,port,workers,output):
    selected=freeze(root)
    output.mkdir(exist_ok=True,parents=True)
    manifest=json.dumps(selected,separators=(',',':'))
    frozen=output.parent/'manifest.json'
    if frozen.exists() and frozen.read_text()!=manifest:raise ValueError('Manifest drift')
    frozen.write_text(manifest)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda t:episode(root,t,model,port,output),selected))
    rows=[json.loads((output/(t[3]+'.json')).read_text()) for t in selected]
    y=np.array([r['outcome'] for r in rows]); p=np.array([r['forecast'] for r in rows])
    q=np.array([r['queries'] for r in rows]); base=(.3-y)**2
    diff=np.array([r['net'] for r in rows])-(1-base)
    rng=np.random.default_rng(47)
    ci=np.quantile(diff[rng.integers(0,len(rows),(4000,len(rows)))].mean(axis=1),[.025,.975])
    return dict(version=VERSION,model=model,manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                episodes=len(rows),positives=int(y.sum()),tracks=dict(Counter(r['track'] for r in rows)),
                calls=sum(r['calls'] for r in rows),mean_queries=float(q.mean()),final_brier=float(((p[:,-1]-y)**2).mean()),
                mean_brier=float(((p-y[:,None])**2).mean()),net_return=float(np.mean([r['net'] for r in rows])),
                fixed_030_brier=float(base.mean()),paired_net_delta=float(diff.mean()),bootstrap95=ci.tolist())


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('model');p.add_argument('port',type=int);p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    print(json.dumps(evaluate(a.root,a.model,a.port,a.workers,a.output),indent=2))
