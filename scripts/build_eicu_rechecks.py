"""Construct separate eICU order-indexed and infusion-indexed potassium replay cohorts."""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

LOOP = re.compile(r'\b(furosemide|lasix|bumetanide|bumex|torsemide|demadex)\b', re.I)


def records(root, table):
    with (root / (table + '.csv')).open() as source:
        yield from csv.DictReader(source)


def number(value):
    try:
        result = Decimal(value)
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def build(root, target):
    stays = {r['patientunitstayid']: r for r in records(root, 'patient') if r['uniquepid']}
    labs = defaultdict(lambda: defaultdict(set))
    for r in records(root, 'lab'):
        name = r['labname'].lower()
        if name not in ('potassium', 'glucose', 'creatinine'):
            continue
        unit = r['labmeasurenamesystem'].lower()
        valid = ('meq/l','mmol/l') if name == 'potassium' else ('mg/dl',)
        value = number(r['labresult'])
        if value is None or unit not in valid or not r['labresultrevisedoffset']:
            continue
        measured = int(r['labresultoffset'])
        visible = max(measured, int(r['labresultrevisedoffset']))
        if measured >= 0:
            labs[r['patientunitstayid']][name].add((measured,visible,value))
    indexes = defaultdict(set)
    for r in records(root, 'medication'):
        if LOOP.search(r['drugname']) and r['drugordercancelled']=='No' and r['prn']=='No' and r['drugstartoffset'] and r['drugorderoffset']:
            indexes['order',r['patientunitstayid']].add((int(r['drugstartoffset']),int(r['drugorderoffset'])))
    for r in records(root, 'infusiondrug'):
        rate = number(r['drugrate'])
        if LOOP.search(r['drugname']) and rate is not None and rate > 0:
            at = int(r['infusionoffset'])
            indexes['infusion',r['patientunitstayid']].add((at,at))
    people = {}
    for (source,stay),doses in sorted(indexes.items()):
        if stay not in stays:
            continue
        patient = stays[stay]
        end = int(patient['unitdischargeoffset'])
        events = sorted(labs[stay]['potassium'])
        for at,known in sorted(doses):
            after = [e for e in events if 0 <= at < e[0] <= at+720]
            if not after:
                continue
            c,t,k = after[0]
            if known>t or t+360>end or any(c<e[0]<=t for e in events):
                continue
            prior = [e for e in events if c-1440<=e[0]<c and e[1]<=t]
            if not prior or any(e[0]==c and e[2]!=k for e in events) or any(e[0]==prior[-1][0] and e[2]!=prior[-1][2] for e in prior):
                continue
            pid=patient['uniquepid']
            def last_visible(name):
                options=sorted(e for e in labs[stay][name] if e[1]<=t)
                return options[-1][2] if options else ''
            row=dict(patient=pid,stay=stay,unit=patient['unittype'],hospital=patient['hospitalid'],
                     exposure=source,split='eval' if int.from_bytes(hashlib.sha256(pid.encode()).digest()[:4],'big')%5==0 else 'train',
                     dose_offset=at,index_offset=t,K=k,prior_K=prior[-1][2],prior_offset=prior[-1][0],
                     creatinine=last_visible('creatinine'),glucose=last_visible('glucose'),
                     repeat=int(any(t<e[0]<=t+360 for e in events)))
            # Offsets from different admissions have no common time origin.
            # Use a stable stay-ID tie break independent of the future outcome.
            key = source,pid
            if key not in people or int(stay)<int(people[key]['stay']):
                people[key]=row
            break
    summary={}
    with target.open('x') as out:
        writer=None
        for row in people.values():
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row)
    for source in ('order','infusion'):
        group=[r for r in people.values() if r['exposure']==source]
        held=[r for r in group if r['split']=='eval']
        summary[source]=dict(patients=len(group),test=len(held),test_repeat=sum(r['repeat'] for r in held),
                             hospitals=len({r['hospital'] for r in group}),units=dict(Counter(r['unit'] for r in group)),
                             threshold_correct=sum((r['K']<Decimal('3.5') or r['K']>=Decimal('5.5'))==r['repeat'] for r in held))
    summary['distinct_patients']=len({pid for _,pid in people})
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('target',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    print(json.dumps(build(a.root,a.target),indent=2))
