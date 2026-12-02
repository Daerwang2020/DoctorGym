"""Two-round consult replay with a time-gated diagnostic viewer."""
import base64
from functools import lru_cache
import io

from .consult import Consult, pixels
from .runtime import RuntimeFault

MODALITIES = ('cxr','ecg','mri')
DIAGNOSES = ('low','normal','high','uncertain')
LEADS = ('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')


@lru_cache(maxsize=32)
def render_raw(asset, modality, view):
    if modality == 'cxr':
        return pixels(asset, 'overview')
    import numpy as np
    from PIL import Image, ImageDraw
    if modality == 'mri':
        import nibabel as nib
        volume = nib.as_closest_canonical(nib.load(asset, mmap=True)).dataobj
        if len(volume.shape)!=3:
            raise RuntimeFault('MRI requires a 3D sequence')
        i = int(view) if view else volume.shape[2]//2
        if not 0<=i<volume.shape[2]:
            raise RuntimeFault('Slice outside this sequence')
        image = np.asarray(volume[:, :, i], dtype=float).T
        sampled = np.asarray(volume[::4,::4,::4],dtype=float)
        lo, hi = np.nanpercentile(sampled, [1, 99])
        img = Image.fromarray(np.nan_to_num(np.clip((image-lo)/max(hi-lo,1e-6), 0, 1)*255).astype('uint8'))
        from PIL import ImageOps
        img = ImageOps.contain(img,(680,680))
    else:
        import wfdb
        signal, meta = wfdb.rdsamp(asset)
        hz = meta['fs']
        channel, _, second = view.partition(':')
        if channel and channel not in LEADS:
            raise RuntimeFault('Choose a standard ECG lead')
        names = {x.lower(): i for i,x in enumerate(meta['sig_name'])}
        if not {name.lower() for name in LEADS}<=names.keys() or any(u.lower()!='mv' for u in meta['units']):
            raise RuntimeFault('Expected calibrated 12-lead ECG')
        start = float(second or 0)
        if not 0 <= start <= len(signal)/hz-2.5:
            raise RuntimeFault('Time window outside the recording')
        img = Image.new('RGB',(1120,800) if not channel else (1000,290),'white')
        draw = ImageDraw.Draw(img)
        for j,lead in enumerate((channel,) if channel else LEADS):
            col,row = (0,0) if channel else divmod(j,3)
            x,y = (45+row*365,65+col*191) if not channel else (48,135)
            width = 320 if not channel else 880
            draw.text((x,y-62), lead+'   '+str(start)+' s',fill='black')
            for px in range(0,width+1,8):
                draw.line((x+px,y-51,x+px,y+74),fill='#f1caca')
            for py in range(-48,74,8):
                draw.line((x,y+py,x+width,y+py),fill='#f1caca')
            values = signal[round(start*hz):round((start+2.5)*hz),names[lead.lower()]]
            points = [(x+k*width/max(1,len(values)-1),y-np.clip(v*40,-72,50))
                      for k,v in enumerate(values) if np.isfinite(v)]
            if len(points)>1:
                draw.line(points,fill='black',width=2)
    image = io.BytesIO()
    img.save(image,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(image.getvalue()).decode()


def studies(case):
    raw = case.get('studies',[])
    if case.get('film'):
        # In the existing projection, a full-day upper bound certifies pre-index availability.
        raw = [dict(id='prior_cxr',modality='cxr',previous=True,available_at=case['cut'],
                    acquired=case['day'],views={'overview':case['film']},finding_reference=case.get('edema'))]+raw
    return raw


def visible(state, exam):
    order = state['orders'].get(exam['modality'],{})
    return exam['available_at']<=state['clock'] and (
        exam.get('previous',False) or order.get('study')==exam['id'] and order['status']=='reported')


class DecisionConsult(Consult):
    case_keys = True
    def create(self,split,seed,case_key=None):
        if case_key is not None:
            pool=[c for c in self.cases if c['split']==split]
            try:
                seed=next(i for i,c in enumerate(pool) if c['case_key']==case_key)
            except StopIteration:
                raise RuntimeFault('Unknown case in this split',404) from None
        return super().create(split,seed)

    def public(self,s,c):
        # The inherited viewer is bound to the legacy single film.
        out = super().public({**s,'view':None},c)
        out['view'] = s['view']
        out['case_key'] = c['case_key']
        out['decision_mode'] = True
        out['brief'] = c.get('brief','利尿后复评。记录初步诊断和计划，申请需要的检查，等回报后复评并签署病程。')
        out['available']['report'] = []
        out['available']['diagnoses'] = c['decision'].get('diagnoses',DIAGNOSES)
        out['available']['wait'] = any(o['status']=='pending' for o in s['orders'].values())
        out['available']['inspect'] = []
        if s['clock']<c['end']:
            out['available']['order'] = tuple(out['available']['order'])+tuple(
                k for k in c.get('orderable_exams',[]) if k not in s['orders'])
        else:
            out['available']['order'] = []
        out['available']['cancel'] = [k for k,x in s['orders'].items() if x['status']=='pending']
        out['studies'] = []
        for exam in studies(c):
            if not visible(s,exam):
                continue
            if exam.get('report_at') and s['clock']<exam['report_at']<=c['end']:
                out['available']['wait']=True
            out['studies'].append({k:exam[k] for k in ('id','modality','acquired')} |
                                  {'views':list(exam['views']), 'slice_counts':exam.get('slice_counts',{})})
            out['available']['inspect'].extend(exam['id']+'/'+v for v in exam['views'])
            if (exam.get('report_at') and exam.get('report_text') and exam['report_at']<=s['clock']
                and not any(e['kind']=='written_'+exam['id'] for e in s['evidence'])):
                out['available']['report'].append(exam['id'])
            if s['view'] and s['view']['study']==exam['id']:
                out['image'] = render_raw(exam['views'][s['view']['series']],exam['modality'],s['view']['detail'])
            if s.get('comparison') and s['comparison']['study']==exam['id']:
                out['comparison_image']=render_raw(exam['views'][s['comparison']['series']],exam['modality'],s['comparison']['detail'])
        established = any(e['kind']=='report_'+c['decision']['required_result'] and
                          ('valuenum' in e['value'] or 'study' in e['value']) for e in s['evidence'])
        if s['plans'] and not established and out['next_requirement'] in ('document','finish'):
            out['next_requirement']='await_diagnostic_result'
        if s['view'] and not any(e['kind']=='image_interpretation' and e['value'].get('view')==s['view']
                                 for e in s['evidence']):
            out['next_requirement']='interpret'
        return out

    def apply(self,s,c,a):
        verb,item = a.get('type'),a.get('item')
        def add(kind,value):
            entry=dict(id=f'E{len(s["evidence"])+1}',kind=kind,value=value,seen_at=s['clock'])
            s['evidence'].append(entry)
            return entry['id']
        if verb=='plan':
            code = a.get('diagnosis')
            if code not in c['decision'].get('diagnoses',DIAGNOSES):
                raise RuntimeFault('Provide an allowed provisional or revised diagnosis code')
            result = super().apply(s,c,a)
            s['plans'][-1]['diagnosis']=code
            return result
        if verb=='order' and item in MODALITIES:
            if item not in c.get('orderable_exams',[]) or not s['plans'] or s['clock']>=c['end']:
                raise RuntimeFault('Exam cannot be ordered at this time')
            if item in s['orders']:
                return 0
            reason=a.get('text')
            if not isinstance(reason,str) or not reason.strip() or len(reason)>1800:
                raise RuntimeFault('Enter an exam indication')
            exam = min((x for x in studies(c) if x['modality']==item and not x.get('previous')
                        and s['clock']<x['available_at']<=c['end']),key=lambda x:x['available_at'],default=None)
            s['orders'][item]=dict(status='pending',ordered_at=s['clock'],reason=reason,
                                  due=exam['available_at'] if exam else c['end'],study=exam['id'] if exam else None,
                                  result={'study':exam['id'],'modality':item} if exam else None)
            return -0.02
        if verb=='order':
            if s['clock']>=c['end']:
                raise RuntimeFault('Observation window ended')
            cost=super().apply(s,c,a)
            s['orders'][item]['due']=min(s['orders'][item]['due'],c['end'])
            return cost
        if verb=='cancel':
            order=s['orders'].get(item)
            if not order or order['status']!='pending':
                raise RuntimeFault('Only a pending order can be cancelled')
            order['status']='cancelled'
            return 0
        if verb=='wait':
            diagnostic_due = min((o['due'] for o in s['orders'].values() if o['status']=='pending'),default=None)
            written_due = min((x['report_at'] for x in studies(c) if visible(s,x) and x.get('report_at')
                               and s['clock']<x['report_at']<=c['end']),default=None)
            if written_due and (diagnostic_due is None or written_due<diagnostic_due):
                s['clock']=written_due
                return 0
            if diagnostic_due is None:
                raise RuntimeFault('No pending result or scheduled written report')
            return super().apply(s,c,a)
        if verb in ('inspect','compare','read_report'):
            ident, _, series = (item or '').partition('/')
            exam=next((e for e in studies(c) if e['id']==ident and visible(s,e)),None)
            if exam is None:
                raise RuntimeFault('Raw examination has not been released')
            if verb=='read_report':
                if not exam.get('report_at') or exam['report_at']>s['clock'] or not exam.get('report_text'):
                    raise RuntimeFault('Written report has not been released')
                if not any(e['kind']=='written_'+ident for e in s['evidence']):
                    add('written_'+ident,exam['report_text'])
                return 0
            if not s['plans'] or series not in exam['views']:
                raise RuntimeFault('Save an initial plan and choose an available view')
            detail=str(a.get('detail',''))
            try:
                render_raw(exam['views'][series],exam['modality'],detail)
            except (ValueError,KeyError,TypeError) as exc:
                raise RuntimeFault('Invalid lead, time window or slice') from exc
            if verb=='compare' and not s['view']:
                raise RuntimeFault('Open the primary exam before comparing')
            opened=dict(study=ident,series=series,detail=detail)
            s['comparison' if verb=='compare' else 'view']=opened
            if not any(e['kind']=='raw_view' and e['value']==opened for e in s['evidence']):
                add('raw_view',opened)
            return -0.02
        if verb=='interpret':
            if not s['view']:
                raise RuntimeFault('Open the raw examination first')
            finding=a.get('text')
            if not isinstance(finding,str) or not 1<=len(finding.strip())<=1800:
                raise RuntimeFault('Record a finding and its location or lead')
            add('image_interpretation',dict(edema=item,rationale=finding.strip(),view=s['view'].copy(),comparison=s.get('comparison')))
            return 0
        if verb=='finish':
            stage=self.public(s,c)['next_requirement']
            if stage!='finish':
                raise RuntimeFault('Consult incomplete: '+stage,409)
            # Use the inherited transition and release independent research metrics.
            reward = super().apply(s,c,a)
            initial,final=s['plans'][0],s['plans'][-1]
            targets=c['decision']
            result_steps=[value['due'] for value in s['orders'].values() if value['status']=='reported']
            first_result=min(result_steps,default=s['clock'])
            added_orders={key for key,value in s['orders'].items() if value['ordered_at']>=first_result}
            raw=[e for e in s['evidence'] if e['kind']=='raw_view']
            findings=[e for e in s['evidence'] if e['kind']=='image_interpretation']
            reviewed={x['id']:x.get('finding_reference') for x in studies(c)}
            coded=[(e['value']['edema'],reviewed.get(e['value']['view']['study'])) for e in findings]
            available_labels=[(label,reference) for label,reference in coded if reference is not None]
            returned={e['id'] for e in s['evidence'] if e['kind']=='report_'+targets['required_result']}
            s['metrics'].update(opened_raw=bool(raw), recorded_raw_finding=bool(findings),
                                raw_finding_correct=(all(a==b for a,b in available_labels) if available_labels else None),
                                diagnostic_result_cited=bool(returned.intersection(final['refs'])),
                                initial_diagnosis_correct=initial['diagnosis']==targets['status_before'],
                                final_diagnosis_correct=final['diagnosis']==targets['status_after'],
                                diagnosis_changed=initial['diagnosis']!=final['diagnosis'],
                                true_diagnosis_changed=targets['status_before']!=targets['status_after'],
                                new_orders_after_return=sorted(added_orders),
                                cancelled_orders=sorted(k for k,v in s['orders'].items() if v['status']=='cancelled'),
                                appropriate_plan=None)
            reference=targets.get('clinical_reference')
            if reference is not None:
                actual=dict(diagnosis=final['diagnosis'],plan=final['choice'],
                            added_orders=sorted(added_orders),cancelled_orders=s['metrics']['cancelled_orders'])
                s['metrics']['appropriate_plan']=actual in reference['acceptable_actions']
                s['metrics']['decision_changed']=(initial['diagnosis'],initial['choice'])!=(final['diagnosis'],final['choice']) or bool(added_orders or actual['cancelled_orders'])
                s['metrics']['indicated_change']=reference['should_change']
                return float(s['metrics']['appropriate_plan'] and s['metrics']['diagnostic_result_cited'])
            return reward
        return super().apply(s,c,a)
