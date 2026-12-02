"""Gymnasium replay of time-ordered eICU evidence and an independent chest image task."""
import csv
import json
from pathlib import Path
import sqlite3

import gymnasium as gym
from gymnasium import spaces
import numpy as np

CHANNELS = {
    'skip': (),
    'monitor': ('vitalperiodic','vitalaperiodic'),
    'fluid_respiratory': ('intakeoutput','respiratorycharting'),
    'nursing_exam': ('nursecharting','nurseassessment','physicalexam'),
    'plans': ('diagnosis','treatment','careplangoal','note'),
}
DEPARTMENTS = {
    'cardiac': {'Cardiac ICU','CCU-CTICU','CSICU','CTICU'},
    'medical': {'MICU','Med-Surg ICU'},
    'surgical_neuro': {'SICU','Neuro ICU'},
}
PROBABILITIES = (0.1,0.3,0.5,0.7,0.9)


class RecheckEnv(gym.Env):
    """Seven forecast commitments interleaved with six evidence acquisitions; raw text/series are in info."""
    def __init__(self, root, split='train', exposure='order', department='cardiac'):
        super().__init__()
        if split not in ('train','eval') or exposure not in ('order','infusion'):
            raise ValueError('Unsupported split or exposure')
        root=Path(root)
        with (root/'eicu-full-k-v1.csv').open() as stream:
            self.cases=[r for r in csv.DictReader(stream) if r['split']==split and
                        r['exposure']==exposure and r['unit'] in DEPARTMENTS[department]]
        if not self.cases:
            raise ValueError('No eligible stays')
        self.db=sqlite3.connect((root/'eicu-modalities.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        # Forecast and acquisition phases each have five legal actions.
        self.action_space=spaces.Discrete(5)
        self.observation_space=spaces.Box(-1e6,1e6,(12,),dtype=np.float32)
        self.finished=True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index=(options or {}).get('case_index')
        if index is None:
            index=int(self.np_random.integers(len(self.cases)))
        if not 0<=index<len(self.cases):
            raise ValueError('Invalid case index')
        self.row=self.cases[index]
        self.cut=int(self.row['index_offset'])
        self.step_no=0
        self.finished=False
        self.forecast_phase=True
        self.forecasts=[]
        self.features=np.zeros(12,dtype=np.float32)
        self.seen=[]
        return self.features.copy(),self.info([])

    def info(self, events):
        # Include the accumulated transcript for stateless language-model clients.
        return dict(unit=self.row['unit'],minutes_to_index=360-60*self.step_no,
                    phase="forecast" if self.forecast_phase else "acquire",
                    forecasts=list(self.forecasts),actions=list(PROBABILITIES if self.forecast_phase else CHANNELS),
                    new_events=events,history=list(self.seen))

    def step(self,action):
        if self.finished or not self.action_space.contains(action):
            raise ValueError('Reset episode or choose an available action')
        if self.forecast_phase:
            self.forecasts.append(PROBABILITIES[action])
            if self.step_no==6:
                outcome=int(self.row['repeat'])
                reward=1-sum((p-outcome)**2 for p in self.forecasts)/len(self.forecasts)
                self.finished=True
                return self.features.copy(),reward,True,False,self.info([])
            self.forecast_phase=False
            self.features[11]=1
            return self.features.copy(),0.0,False,False,self.info([])
        channel=list(CHANNELS)[action]
        start=self.cut-360+60*self.step_no
        end=start+60
        events=[]
        if CHANNELS[channel]:
            names=CHANNELS[channel]
            marks=','.join('?' for _ in names)
            sql=f'SELECT modality,observed,available,payload FROM evidence WHERE stay=? AND available>? AND available<=? AND observed>? AND modality IN ({marks}) ORDER BY available,observed,rowid'
            for kind,at,known,payload in self.db.execute(sql,(int(self.row['stay']),start,end,self.cut-360,*names)):
                events.append(dict(source=kind,observed=at,available=known,data=json.loads(payload)))
        self.seen.append(dict(channel=channel,end=end,events=events))
        self.features[1+action]+=len(events)
        self.step_no+=1
        self.forecast_phase=True
        self.features[11]=0
        self.features[0]=self.step_no
        for i,key in enumerate(('heartrate','sao2','respiration'),6):
            for e in reversed(events):
                if key in e['data']:
                    self.features[i]=float(e['data'][key]); break
        # The current lab and the already-visible prior are exposed at the decision point only.
        if self.step_no==6:
            self.features[9:11]=[float(self.row['K']),float(self.row['prior_K'])]
        np.clip(self.features,-1e6,1e6,out=self.features)
        return self.features.copy(),(-0.01 if action else 0.0),False,False,self.info(events)

    def close(self):
        self.db.close()


class ChestEdemaEnv(gym.Env):
    """Review a low-resolution overview, inspect up to four quadrants and report edema."""
    def __init__(self,root,split='train'):
        super().__init__()
        if split not in ('train','eval'):
            raise ValueError('Unsupported split')
        db=sqlite3.connect((Path(root)/'chest-modalities.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            rows=db.execute("SELECT path,json_extract(target,'$.Edema') AS edema FROM images WHERE source='chexpert' AND split=? AND json_extract(target,'$.Edema') IN ('0.0','1.0','0','1') ORDER BY path",('train' if split=='train' else 'valid',))
            self.cases=list(rows)
        finally:
            db.close()
        self.action_space=spaces.Discrete(6)
        self.observation_space=spaces.Box(0,255,(224,224,1),dtype=np.uint8)
        self.finished=True

    def reset(self,*,seed=None,options=None):
        from PIL import Image,ImageOps
        super().reset(seed=seed)
        i=(options or {}).get('case_index')
        if i is None:
            i=int(self.np_random.integers(len(self.cases)))
        path,label=self.cases[i]
        with Image.open(path) as im:
            self.film=im.convert('L').copy()
            preview=ImageOps.pad(self.film,(56,56)).resize((224,224))
            self.image=np.asarray(preview)[:,:,None]
        self.label=int(float(label)); self.finished=False; self.reviewed=set(); self.reads=0
        return self.image.copy(),self._info()

    def _info(self):
        return dict(actions=['absent','present','upper_left','upper_right','lower_left','lower_right'],
                    reviewed=sorted(self.reviewed),reads_left=4-self.reads,
                    action_mask=[1,1]+[int(self.reads<4 and a not in self.reviewed) for a in range(2,6)])

    def step(self,action):
        if self.finished or not self.action_space.contains(action):
            raise ValueError('Reset episode or choose a valid action')
        if action<2:
            self.finished=True
            return self.image.copy(),float(action==self.label),True,False,self._info()
        if self.reads>=4:
            self.finished=True
            return self.image.copy(),0.0,False,True,self._info()
        from PIL import ImageOps
        self.reads+=1
        self.reviewed.add(action)
        width,height=self.film.size
        x=(action-2)%2; y=(action-2)//2
        box=(x*width//2,y*height//2,(x+1)*width//2,(y+1)*height//2)
        self.image=np.asarray(ImageOps.pad(self.film.crop(box),(224,224)))[:,:,None]
        return self.image.copy(),-0.01,False,False,self._info()


def make_task(task_id,root,split='train'):
    """Build one of the seven Gym replay/vision tracks in benchmark/tasks.json."""
    if task_id=='chexpert.edema':
        return ChestEdemaEnv(root,split)
    pieces=task_id.split('.')
    if len(pieces)==3 and pieces[0]=='eicu' and pieces[1] in DEPARTMENTS:
        return RecheckEnv(root,split,exposure=pieces[2],department=pieces[1])
    raise ValueError(f'Unknown Gym task: {task_id}')
