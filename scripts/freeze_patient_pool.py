"""Freeze source-scoped patients and task locators. Run beside restricted source indexes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def build(root, catalog, output):
    def db(name):
        return sqlite3.connect((root/name).resolve().as_uri()+'?mode=ro', uri=True)

    def records(name):
        with (root/name).open() as stream:
            return list(csv.DictReader(stream))

    tasks = {t['id']:t for t in json.loads(catalog.read_text())['tasks']}
    tasks['mimic.demo.rounds'] = dict(id='mimic.demo.rounds', mode='openemr_demo',
        scene='综合住院两轮查房', department='住院病房', cohort='patient-v2')
    conn = sqlite3.connect(output)
    conn.execute('create table tasks(task primary key, definition)')
    conn.executemany('insert into tasks values (?,?)', [(k,json.dumps(v,sort_keys=True)) for k,v in tasks.items()])
    conn.execute('create table episodes(instance text primary key, task text, source text, patient text, encounter text, original_split text, partition text, scene text, locator text)')
    development = set()

    def add(task, source, patient, encounter, split, scene, locator, dev=False):
        person = digest(source+'|'+str(patient)) if patient is not None else None
        enc = str(encounter) if encounter is not None else None
        loc = json.dumps(locator, sort_keys=True, separators=(',',':'))
        partition = {'train':'train','eval':'legacy_eval','valid':'legacy_eval','unassigned':'reference'}[split]
        conn.execute('insert into episodes values (?,?,?,?,?,?,?,?,?)',
            (digest(task+'|'+loc),task,source,person,enc,split,partition,scene,loc))
        if dev:
            development.add(person)

    departments = {unit:dept for dept,units in {
        'cardiac':['Cardiac ICU','CCU-CTICU','CSICU','CTICU'],
        'medical':['MICU','Med-Surg ICU'],'surgical_neuro':['SICU','Neuro ICU']}.items() for unit in units}
    tested = {r[3] for r in json.loads((root/'release-v1/manifest.json').read_text())}
    hits = set()
    for r in records('eicu-full-k-v1.csv'):
        d,e,p = departments[r['unit']],r['exposure'],r['patient']
        token = digest(f'doctorgym-interactive-v1|{d}|{e}|{p}')
        if token in tested:
            hits.add(token)
        add(f'eicu.{d}.{e}','eicu',p,r['stay'],r['split'],r['unit'],[r['stay'],r['index_offset']],token in tested)
    assert hits == tested

    mimic = records('mimic-all-k-v1.csv')
    films = dict(db('linked-films-v1.sqlite').execute('select stay,path from paired'))
    consult = {r['film']:i for i,r in enumerate(json.loads((root/'consult-v1.json').read_text()))}
    eligible = {stay for stay, in db('hosp-k-v1.sqlite').execute("""
        with draws as (select m.stay,l.charttime,count(distinct l.valuenum) n,
        row_number() over(partition by m.stay order by l.charttime) seq
        from labs l join matched m using(stay) where l.itemid=50971
        and lower(l.valueuom) in ('meq/l','mmol/l') and l.charttime>m.cut
        and l.charttime<=datetime(m.cut,'+6 hours') and l.storetime>=l.charttime
        group by m.stay,l.charttime) select stay from draws where seq=1 and n=1""")}
    prior = sorted((r for r in mimic if int(r['stay_id']) in eligible and r['split']=='eval'),
                   key=lambda r:digest('DG-hosp-change-v1|'+r['subject_id']))[:300]
    prior_ids = {r['subject_id'] for r in prior}
    for r in mimic:
        stay = int(r['stay_id'])
        args = ('mimic',r['subject_id'],r['hadm_id'],r['split'],r['first_careunit'])
        add('mimic.icu.recheck',*args,[stay],r['subject_id'] in prior_ids)
        if stay in eligible:
            add('mimic.followup.potassium_change',*args,[stay])
        if stay in films:
            add('mimic.cxr.link',*args,[stay])
            add('mimic.icu.multimodal_consult',*args,[stay,consult[films[stay]]],r['split']=='eval')
    for task,p,adm,split,i,time,scene in json.loads((root/'pool-inputs-v1/demo.json').read_text()):
        add(task,'mimic',p,adm,split,scene,[adm,i,time],True)

    for source,study,path,split,target in db('chest-modalities.sqlite').execute('select * from images'):
        if source=='openi':
            add('openi.report',source,None,None,split,'胸片与报告',[study,path])
        elif source=='chexpert' and json.loads(target)['Edema'] in ('0','1','0.0','1.0'):
            patient = re.search(r'/(patient\d+)/',path).group(1)
            add('chexpert.edema',source,patient,None,split,'肺水肿',[path])
    for ct in json.loads((root/'pool-inputs-v1/ct.json').read_text()):
        add('abdomen.localize','abdomenatlas',None,None,'unassigned','腹部 CT',[ct])

    conn.execute('create index person_idx on episodes(patient)')
    conn.executemany("update episodes set partition='development' where patient=?",[(p,) for p in development])
    assert not conn.execute('select patient from episodes where patient is not null group by patient having count(distinct partition)>1').fetchone()
    assert set(tasks)=={r[0] for r in conn.execute('select distinct task from episodes')}
    def summary(group):
        return [dict(zip([group,'partition','instances','patients','encounters'],r)) for r in
                conn.execute(f'select {group},partition,count(*),nullif(count(distinct patient),0),nullif(count(distinct encounter),0) from episodes group by {group},partition order by {group},partition')]
    h = hashlib.sha256()
    for query in ['select * from tasks order by task','select * from episodes order by instance']:
        for row in conn.execute(query):
            h.update((json.dumps(row,separators=(',',':'))+'\n').encode())
    result = dict(version='patient-task-pool-v1', membership_sha256=h.hexdigest(),tasks=summary('task'),
                  sources=summary('source'),scenes=summary('scene'))
    conn.commit()
    assert conn.execute('pragma integrity_check').fetchone()==('ok',)
    conn.close()
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','catalog','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp)/'pool.sqlite'
        result = build(args.root,args.catalog,path)
        os.chmod(path,0o400)
        os.link(path,args.output)
        print(json.dumps(result,ensure_ascii=False,indent=2))
