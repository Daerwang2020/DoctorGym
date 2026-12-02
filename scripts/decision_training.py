"""Export initial and follow-up evidence packets and grade a fixed-evidence clinical decision."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]/'private/decision-v1'
ACTION=('diagnosis','plan','added_orders','cancelled_orders')
ROSTER_SHA256 = '09f4ca8f932892acb3039513da133906adb3cbd0a5dce89addb7f47fcb846007'
RECHECK_SHA256 = 'e76b8832958cc7a5a07ebefb1dd2050860ac5c61b08c7734b159351c0b98b367'



def read_result(text):
    payload=json.loads(text)
    if not isinstance(payload,dict) or any(key not in payload for key in ACTION):
        raise ValueError('Incomplete decision')
    if not all(isinstance(payload[k],str) and payload[k] for k in ACTION[:2]):
        raise ValueError('Invalid diagnosis or plan')
    for key in ACTION[2:]:
        value=payload[key]
        if not isinstance(value,list) or not all(isinstance(item,str) for item in value) or len(value)!=len(set(value)):
            raise ValueError('Expected distinct order names')
    return {key:sorted(payload[key]) if key in ACTION[2:] else payload[key] for key in ACTION}


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """veRL custom reward for independently reviewed decisions over fixed evidence."""
    try:
        result=read_result(solution_str)
    except (ValueError,TypeError):
        return 0.0
    target=json.loads(ground_truth) if isinstance(ground_truth,str) else ground_truth
    return float(any(result==read_result(json.dumps(action)) for action in target['acceptable_actions']))


def load_cases(source):
    cases = json.loads((source/'cases.json').read_text())
    with (source/'screening.jsonl').open() as stream:
        records = {row['key']: row for row in map(json.loads, stream)}
    return cases, records


def write_packet(case, record, review):
    key, cut = case['case_key'], case['cut']
    index, result = case['index_k'], record['first']
    if record['cut'] != cut or not (
        index['charttime'] <= index['storetime'] <= cut <
        result['charttime'] <= result['storetime'] <= case['end']
    ):
        raise ValueError('Packet evidence does not match the episode clock')
    initial = {
        'case': key, 'cut': cut, 'ward': case['ward'], 'index_k': index,
        'sbp': case['sbp'], 'foley': case['foley'],
        'medications': [m for m in case['medications'] if m['storetime'] <= cut],
        'labs': [lab for lab in case['labs'] if lab['storetime'] <= cut],
        'studies': [dict(acquired=case['day'], modality='cxr', asset=case['film'])]
                   if case.get('film') and case['day'] and case['day'] <= cut else [],
    }
    folder = review/key
    folder.mkdir(exist_ok=True, mode=0o700)
    (folder/'initial.json').write_text(json.dumps(initial, ensure_ascii=False))
    (folder/'diagnostic_return.json').write_text(json.dumps(dict(case=key, result=result)))


def prepare_packets(source=ROOT):
    cases, records = load_cases(source)
    review = source/'review-packets'
    review.mkdir(exist_ok=True, mode=0o700)
    for case in cases:
        write_packet(case, records[case['case_key']], review)
    print('Wrote '+str(len(cases))+' review packets with separate initial and follow-up evidence.')


def collect_reviews(source, output, train_pairs, dev_pairs):
    if output.exists() or min(train_pairs, dev_pairs) < 1:
        raise ValueError('Choose a new output directory and positive Train and Dev pair counts')
    roster = source.parent/'evaluation-v1.jsonl'
    panel = source/'heldout-panel.json'
    if hashlib.sha256(roster.read_bytes()).hexdigest() != ROSTER_SHA256:
        raise ValueError('Unrecognized benchmark roster')
    panel_bytes = panel.read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest() != RECHECK_SHA256:
        raise ValueError('Unrecognized held-out panel')
    heldout = set(json.loads(panel_bytes))
    cases, records = load_cases(source)
    keys = {case['case_key'] for case in cases}
    if len(keys) != len(cases) or keys != records.keys():
        raise ValueError('Case and screening files must have the same unique keys')
    if len({row['patient'] for row in records.values()}) != len(cases):
        raise ValueError('Collection requires the patient-disjoint cohort')
    strata = defaultdict(lambda: ([], []))
    for case in sorted(cases, key=lambda case: case['case_key']):
        key, partition = case['case_key'], case['partition']
        row = records[key]
        if partition != row['partition'] or ((key in heldout) != (partition == 'legacy_eval')):
            raise ValueError('Case membership disagrees with the frozen partition')
        if partition in ('train', 'development'):
            matched = Decimal(str(case['index_k']['valuenum']))
            changed = row['status_before'] != row['status_after']
            strata[partition, matched][changed].append(key)
    chosen = []
    for partition, count in (('train', train_pairs), ('development', dev_pairs)):
        pairs = [pair for (split, _), (stable, changed) in strata.items()
                 if split == partition for pair in zip(stable, changed)]
        pairs.sort(key=lambda pair: hashlib.sha256(('doctor-review-v1|'+'|'.join(pair)).encode()).digest())
        if len(pairs) < count:
            raise ValueError(f'Only {len(pairs)} matched pairs available in {partition}')
        chosen.extend(dict(partition=partition, pair=list(pair)) for pair in pairs[:count])
    plan = {key: row['partition'] for row in chosen for key in row['pair']}
    summary = dict(version='doctor-review-v1', patients=len(plan), partitions=dict(Counter(plan.values())),
                   pairs={'train':train_pairs,'development':dev_pairs}, heldout_cases=0,
                   independently_reviewed=0, roster_sha256=ROSTER_SHA256, heldout_sha256=RECHECK_SHA256)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp)/'collection'
        review = staged/'review-packets'
        review.mkdir(parents=True, mode=0o700)
        for case in cases:
            key = case['case_key']
            if key in plan:
                write_packet(case, records[key], review)
        (staged/'collection.json').write_text(json.dumps(dict(cases=plan, pairs=chosen), indent=2))
        (staged/'summary.json').write_text(json.dumps(summary, indent=2))
        header = ('case', 'reviewer', 'initial_plan', 'should_change', 'acceptable_actions')
        keys = sorted(plan, key=lambda key: hashlib.sha256(('review-order|'+key).encode()).digest())
        (staged/'review.tsv').write_text('\t'.join(header)+'\n'+''.join(key+'\t'*4+'\n' for key in keys))
        staged.rename(output)
    print(json.dumps(summary, indent=2))


def load_reviews(path):
    if path.suffix != '.tsv':
        return json.loads(path.read_text())

    reviewed = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if not any(row[k].strip() for k in ('reviewer','initial_plan','should_change','acceptable_actions')):
                continue
            key = row['case']
            if key in reviewed or not row['initial_plan'].strip():
                raise ValueError('Each reviewed case requires one initial plan')
            reply = row['should_change'].strip().lower()
            if reply not in ('true','false'):
                raise ValueError('Set should_change to true or false on reviewed rows')
            reviewed[key] = dict(reviewer=row['reviewer'].strip(), initial_plan=row['initial_plan'],
                                 should_change=reply=='true', acceptable_actions=json.loads(row['acceptable_actions']))
    return reviewed


def export(reference_path,teacher_path,out,source=ROOT,collection=None):
    cases={c['case_key']:c for c in json.loads((source/'cases.json').read_text())}
    reviewed=load_reviews(reference_path)
    teachers=json.loads(teacher_path.read_text())
    plan=json.loads((collection/'collection.json').read_text())['cases'] if collection else None
    if plan is not None and any(plan.get(key) != 'train' for key in teachers):
        raise ValueError('Teacher responses must come from Train collection cases')
    evaluation='dev' if collection else 'eval'
    rows={'sft':[],'grpo':[],evaluation:[]}
    for key,label in reviewed.items():
        case=cases[key]
        if plan is not None and (plan.get(key)!=case['partition'] or case['partition'] not in ('train','development')):
            raise ValueError('Reviewed export case is outside the Train/Dev collection')
        start=(collection or source)/'review-packets'/key
        if not label.get('acceptable_actions') or not isinstance(label.get('should_change'),bool):
            raise ValueError('Clinical review must define accepted actions and whether change is indicated')
        if collection and (not isinstance(label.get('reviewer'),str) or not label['reviewer'].strip()):
            raise ValueError('A collection label needs an independent reviewer')
        for action in label['acceptable_actions']:read_result(json.dumps(action))
        observed=json.loads((start/'initial.json').read_text())
        studies=observed.pop('studies')
        images=[{'bytes':Path(x.pop('asset')).read_bytes()} for x in studies]
        released=json.loads((start/'diagnostic_return.json').read_text())
        if collection:
            observed.pop('case', None)
            released.pop('case', None)
        fixed=dict(chart=observed,diagnostic_return=released,
                   prior_plan=label['initial_plan'],visible_studies=studies)
        instructions='Reassess this simulated chart. Return JSON with diagnosis, plan, added_orders and cancelled_orders.'
        prompt=[dict(role='user',content='<image>'*len(images)+instructions+' '+json.dumps(fixed,ensure_ascii=False))]
        example=dict(prompt=prompt,images=images,data_source='doctorgym-fixed',
                     reward_model=dict(ground_truth=json.dumps(label),style='rule'),
                     extra_info=dict(case=key,should_change=label['should_change']))
        if case['partition']==('development' if collection else 'legacy_eval'):
            rows[evaluation].append(example)
        elif case['partition']=='train':
            if key not in teachers:
                rows['grpo'].append(example)
                continue
            response=teachers[key]
            if not compute_score('doctorgym-fixed',response,label):
                raise ValueError('Teacher trajectory disagrees with independent review')
            rows['sft'].append(dict(messages=prompt+[dict(role='assistant',content=response)],images=images))
    if not all(rows.values()):
        raise ValueError('Supply independent labels for disjoint SFT, GRPO and validation cases')
    import pyarrow as pa
    import pyarrow.parquet as pq
    if collection:
        if out.exists():
            raise ValueError('Choose a new export directory for the collection')
        with TemporaryDirectory(dir=out.parent) as temp:
            staged=Path(temp)/'export'
            staged.mkdir(mode=0o700)
            for split,examples in rows.items():
                pq.write_table(pa.Table.from_pylist(examples),staged/(split+'.parquet'))
            staged.rename(out)
    else:
        out.mkdir(mode=0o700,exist_ok=True)
        for split,examples in rows.items():
            pq.write_table(pa.Table.from_pylist(examples),out/(split+'.parquet'))
    print({split:len(examples) for split,examples in rows.items()})


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT)
    p.add_argument('--collect',type=Path)
    p.add_argument('--train-pairs',type=int,default=24)
    p.add_argument('--dev-pairs',type=int,default=8)
    p.add_argument('--collection-dir',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    exporting=(a.reference,a.teacher,a.output)
    if a.collect and not any(exporting) and not a.collection_dir:
        collect_reviews(a.data_dir,a.collect,a.train_pairs,a.dev_pairs)
    elif all(exporting) and not a.collect:
        export(a.reference,a.teacher,a.output,a.data_dir,a.collection_dir)
    elif not any(exporting) and not a.collect and not a.collection_dir:
        prepare_packets(a.data_dir)
    else:
        p.error('Use --collect, or provide the reference, teacher and export paths together')
