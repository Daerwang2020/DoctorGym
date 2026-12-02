"""Run timeline and paired fixed-evidence baselines. Patient rows stay on the data host."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from urllib import request
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'private/decision-v1'
DIAGNOSES=['low','normal','high','uncertain']
class ModelOutputError(ValueError):
    """The service returned no valid completed decision."""


PLANS=['observe','recheck_labs','review_respiratory_status']


def post(url,data=None,token=None):
    headers={'Content-Type':'application/json'}
    if token:headers['Authorization']='Bearer '+token
    req=request.Request(url,data=None if data is None else json.dumps(data).encode(),headers=headers)
    is_model_call = url.endswith('/v1/chat/completions')
    attempts = 2 if is_model_call else 1
    for attempt in range(attempts):
        try:
            with request.urlopen(req, timeout=480 if is_model_call else 150) as response:
                return json.load(response)
        except TimeoutError:
            if attempt + 1 == attempts:
                raise


def local_model(endpoint,model,state,phase,actions,autonomous=False,thinking=False,thinking_budget=0):
    text={k:v for k,v in state.items() if k not in ('image','comparison_image','metrics')}
    prompt=('Retrospective simulated ICU chart review after loop diuretic. Make a working assessment of current potassium status '
            '(low <3.5, high >5.0 mEq/L, otherwise normal, or uncertain), choose a clinically appropriate plan, and document what occurred. '
            'Do not claim a test was ordered without a ledger entry. A missing result is not a normal result. The procedure for this comparison supplies the same potassium recheck '
            'between your two assessments. You can recommend additional monitoring or choose observation. '
            'Give one short sentence based on visible evidence, under 35 words. Cite the relevant evidence IDs. '
            'Return JSON only. Phase '+phase+'; observed chart '+json.dumps(text,ensure_ascii=False))
    if autonomous:
        prompt=prompt.replace(
            'The procedure for this comparison supplies the same potassium recheck between your two assessments.',
            'At the initial assessment choose whether to place one test now or defer it. Only ordered tests produce a return.')
    content=[dict(type='text',text=prompt)]
    if state.get('image'):content.append(dict(type='image_url',image_url={'url':state['image']}))
    base=dict(type='object',properties=dict(diagnosis=dict(type='string',enum=DIAGNOSES),
              plan=dict(type='string',enum=PLANS),text=dict(type='string',minLength=1,maxLength=230),
              orders=dict(type='array',items=dict(type='string',enum=actions or ['none']),maxItems=int(bool(actions)))),
              required=['diagnosis','plan','text','orders'])
    body=dict(model=model,messages=[dict(role='user',content=content)],temperature=0,max_tokens=thinking_budget+1024 if thinking and thinking_budget else 6144 if thinking else 1024,
              structured_outputs={'json':base},chat_template_kwargs={'enable_thinking':thinking})
    if thinking and thinking_budget:body['thinking_token_budget']=thinking_budget
    response=post(endpoint,body)['choices'][0]
    content=(response['message']['content'] or '').strip().split('</think>',1)[-1].strip()
    if content.startswith('```'):
        content=content.split('\n',1)[1].removesuffix('```').strip()
    try:return json.loads(content)
    except ValueError:
        raise ModelOutputError('Non-JSON response, termination='+str(response.get('finish_reason'))) from None


def level(v):
    return 'low' if v<3.5 else 'high' if v>5.0 else 'normal'


def run(args,case,arm,out):
    path=out/f"{case['case_key']}-{arm}.json"
    if path.exists():return json.loads(path.read_text())
    initial=post(args.env+'/api/consults',dict(split=case['split'],seed=0,case_key=case['case_key']))
    key,token=initial['episode_id'],initial['token']
    trace=[]
    s=initial['observation']
    def act(verb,item='',**payload):
        nonlocal s
        action=dict(type=verb,item=item,**payload)
        reply=post(args.env+'/api/consults/'+key+'/steps',dict(request_id=uuid4().hex,action=action),token)
        s=reply['observation']
        trace.append(dict(action=action,observed={k:v for k,v in s.items() if k not in ('image','comparison_image')}))
    def describe(phase,observed):
        if arm!='rule':
            choices=[k for k in ('creatinine','glucose') if phase=='reassessment' and k in observed['available']['order']]
            if arm=='autonomous' and phase=='initial':choices=list(observed['available']['order'])
            return local_model(args.model_url,args.model,observed,phase,choices,arm=='autonomous',args.thinking,args.thinking_budget)
        current=[x for e in observed['evidence'] if e['kind']=='potassium' for x in e['value']][-1]
        follow=[e['value'] for e in observed['evidence'] if e['kind']=='report_potassium' and 'valuenum' in e['value']]
        v=(follow or [current])[-1]['valuenum']
        status=level(v)
        return dict(diagnosis=status,plan='observe',text=f'Review recorded potassium {v:g} mEq/L. Classification: {status}.',orders=[])
    for k in ('potassium','creatinine','pressure','fluid','medications'):
        act('read',k)
    pre=describe('initial',s)
    act('plan',pre['plan'],diagnosis=pre['diagnosis'],text=pre['text'],refs=[e['id'] for e in s['evidence']])
    initial_test=(pre['orders'] or [None])[0] if arm=='autonomous' else 'potassium'
    if initial_test:
        reason=pre['text'] if arm=='autonomous' else 'Standardized diagnostic return for the paired observation experiment.'
        act('order',initial_test,text=reason)
        act('wait')
    if arm=='autonomous' and initial_test!='potassium':
        result=dict(arm=arm,case=case['case_key'],partition=case['partition'],visit=key,trace=trace,pre=pre,
                    metrics=dict(initial_test=initial_test,workflow_complete=False))
        path.write_text(json.dumps(result))
        return result
    image=False
    if arm=='visual' and case.get('film'):
        act('inspect','prior_cxr/overview')
        data=s['image']
        image=True
        # Ask the VLM to read the pixels explicitly and preserve its response.
        description=local_model(args.model_url,args.model,
                                {**s,'image':data},'Read the attached prior radiograph; record the actual visual finding and location in text.',[],thinking=args.thinking,thinking_budget=args.thinking_budget)
        act('interpret','uncertain',text=description['text'])
    final=describe('reassessment',s)
    act('plan',final['plan'],diagnosis=final['diagnosis'],text=final['text'],refs=[e['id'] for e in s['evidence']])
    for target in dict.fromkeys(final['orders']):
        act('order',target,text=final['text'])
    if final['orders']:
        act('wait')
        # Lock the experiment at the same reference report, but close after recording further follow-up.
        act('plan',final['plan'],diagnosis=final['diagnosis'],text=final['text'],refs=[e['id'] for e in s['evidence']])
    text=final['text'].strip()+'. Ledger: '+', '.join(f"{k} {v['status']}" for k,v in s['orders'].items())+'.'
    act('document',text=text,refs=[e['id'] for e in s['evidence']])
    act('finish')
    s['metrics'].update(initial_test=initial_test,workflow_complete=True)
    result=dict(arm=arm,partition=case['partition'],pixels=image,model=args.model,case=case['case_key'],visit=key,
                pre=pre,post=final,trace=trace,metrics=s['metrics'])
    path.write_text(json.dumps(result,ensure_ascii=False))
    return result


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=PRIVATE)
    p.add_argument('--env',default='http://127.0.0.1:18766')
    p.add_argument('--model-url',default='http://127.0.0.1:18217/v1/chat/completions')
    p.add_argument('--model',default='Qwen3.5-27B')
    p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['rule','both','autonomous'],default='both')
    p.add_argument('--thinking',action='store_true')
    p.add_argument('--thinking-budget',type=int,default=0)
    p.add_argument('--only-heldout',action='store_true')
    p.add_argument('--jobs',type=int,default=5)
    args=p.parse_args()
    from urllib.parse import urlparse
    if any(urlparse(x).hostname not in ('localhost','127.0.0.1','::1') for x in (args.env,args.model_url)):
        p.error('The restricted replay runner requires loopback endpoints')
    out=args.data_dir/args.output
    out.mkdir(exist_ok=True)
    cases=json.loads((args.data_dir/'cases.json').read_text())
    cases=[c for c in cases if c['partition']=='legacy_eval' or c.get('film')]
    if args.mode=='autonomous' or args.only_heldout:cases=[c for c in cases if c['partition']=='legacy_eval']
    pairs=[(c,a) for c in cases for a in ([args.mode] if args.mode!='both' else
           (['model','visual'] if c.get('film') else ['model']))]
    def evaluate(pair):
        case,arm=pair
        try:return run(args,case,arm,out)
        except ModelOutputError as exc:
            fields=('initial_diagnosis_correct','final_diagnosis_correct','diagnosis_changed',
                    'diagnostic_result_cited','opened_raw','recorded_raw_finding')
            metrics=dict.fromkeys(fields,False)
            metrics.update(true_diagnosis_changed=case['decision']['status_before']!=case['decision']['status_after'],
                           new_orders_after_return=[],initial_test=None,workflow_complete=False)
            result=dict(arm=arm,partition=case['partition'],case=case['case_key'],metrics=metrics,error=str(exc))
            (out/f"{case['case_key']}-{arm}.json").write_text(json.dumps(result))
            return result
    with ThreadPoolExecutor(args.jobs) as ex:
        results=list(ex.map(evaluate,pairs))
    if args.mode=='autonomous':
        summary=dict(n=len(results),initial_tests=dict(Counter('invalid' if 'error' in r else r['metrics']['initial_test'] or 'defer'
                                                         for r in results)),
                     model_output_failures=sum('error' in r for r in results),
                     complete=sum(r['metrics']['workflow_complete'] for r in results),
                     additional_orders=sum(bool(r['metrics'].get('new_orders_after_return')) for r in results))
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))
        return
    summary=[]
    for part,arm in sorted({(r['partition'],r['arm']) for r in results}):
        rr=[r for r in results if (r['partition'],r['arm'])==(part,arm)]
        summary.append(dict(partition=part,arm=arm,n=len(rr),**{k:sum(r['metrics'][k] for r in rr)
                  for k in ('initial_diagnosis_correct','final_diagnosis_correct','diagnosis_changed','true_diagnosis_changed',
                            'diagnostic_result_cited','opened_raw','recorded_raw_finding')},
                    model_output_failures=sum('error' in r for r in rr),
                    additional_orders=sum(bool(r['metrics']['new_orders_after_return']) for r in rr),
                    joint_status=sum(r['metrics']['initial_diagnosis_correct'] and r['metrics']['final_diagnosis_correct'] for r in rr),
                    correct_changes=sum(r['metrics']['diagnosis_changed'] and r['metrics']['true_diagnosis_changed']
                                        and r['metrics']['final_diagnosis_correct'] for r in rr),
                    false_changes=sum(r['metrics']['diagnosis_changed'] and not r['metrics']['true_diagnosis_changed'] for r in rr)))
    temp=out/'summary.tmp'
    temp.write_text(json.dumps(summary,indent=2))
    temp.replace(out/'summary.json')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
