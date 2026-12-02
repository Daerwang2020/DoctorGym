"""Build the v1 evaluation roster or validate one prediction per frozen case."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(pool, destination):
    db = sqlite3.connect(pool.resolve().as_uri() + '?mode=ro', uri=True)
    fingerprint = hashlib.sha256()
    for query in ('select * from tasks order by task', 'select * from episodes order by instance'):
        for row in db.execute(query):
            fingerprint.update((json.dumps(row, separators=(',', ':')) + '\n').encode())
    if fingerprint.hexdigest() != '1d1fdb17cf74cece315ab773521f956e2011837c470e10190d924a3a88340c51':
        raise ValueError('Unexpected parent pool')
    groups = defaultdict(list)
    for instance, task, partition, locator in db.execute(
            "select instance, task, partition, locator from episodes where partition in ('legacy_eval','reference')"):
        if task == 'openi.report':
            case = sha(('openi.report|' + json.loads(locator)[0]).encode())
        else:
            case = instance
        groups[task, case].append(instance)
    db.close()
    data = ''.join(json.dumps(dict(task=t, case=c, members=sorted(ids)),separators=(',', ':'))+'\n'
                   for (t,c),ids in sorted(groups.items())).encode()
    with destination.open('xb') as stream:
        stream.write(data)
    print(sha(data), len(groups), dict(Counter(t for t,c in groups)))


def validate(roster, task, predictions):
    data = roster.read_bytes()
    if sha(data) != roster.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Roster checksum mismatch')
    expected = {r['case'] for r in map(json.loads,data.splitlines()) if r['task']==task}
    if not expected:
        raise ValueError('Task has no formal evaluation members')
    seen = set()
    failed = 0
    with predictions.open() as stream:
        for line in stream:
            row = json.loads(line)
            case = row['case']
            if case not in expected or case in seen or row['task'] != task:
                raise ValueError('Unknown, duplicate or cross-task prediction')
            if row['status'] not in ('ok','failed') or (row['status']=='ok' and row.get('prediction') is None):
                raise ValueError('Invalid result')
            seen.add(case)
            failed += row['status']=='failed'
    if seen != expected:
        raise ValueError(f'Missing {len(expected-seen)} cases')
    print(json.dumps(dict(task=task,denominator=len(expected),failed=failed)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest='action',required=True)
    b = cmd.add_parser('build')
    b.add_argument('pool',type=Path)
    b.add_argument('roster',type=Path)
    v = cmd.add_parser('validate')
    v.add_argument('roster',type=Path)
    v.add_argument('task')
    v.add_argument('predictions',type=Path)
    a = p.parse_args()
    if a.action=='build':
        build(a.pool,a.roster)
    else:
        validate(a.roster,a.task,a.predictions)
