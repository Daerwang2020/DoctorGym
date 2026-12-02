'use strict';
const el=id=>document.getElementById(id);
const labels={cxr:'胸片',ecg:'心电图',mri:'MRI',cancelled:'已取消',medications:'用药记录',pressure:'收缩压',fluid:'六小时尿量',potassium:'血钾',creatinine:'肌酐',glucose:'血糖',overview:'胸片全图',left_image:'图像左半',right_image:'图像右半',pending:'待回报',reported:'已回报',no_record:'窗口内无记录',observe:'继续观察',recheck_labs:'复查化验',review_respiratory_status:'复评呼吸状态'};
let session=JSON.parse(sessionStorage.getItem('consult')||'null'),busy=false,closed=false,lastState=null;
function evidenceText(value){
 if(Array.isArray(value))return value.length?value.map(evidenceText).join('\n'):'截至决策时没有可用记录';
 if(value && typeof value==='object'){
  if('valuenum' in value)return [labels[value.test],value.valuenum,value.valueuom,'｜采样',value.charttime,'｜记录',value.storetime].join(' ');
  if('loop_start' in value)return '利尿剂开始 '+value.loop_start+'\n给药记录：'+evidenceText(value.emar);
  if('medication' in value)return [value.charttime,value.medication,value.event_txt].join(' · ');
  if('edema' in value)return ({present:'可见肺水肿征象',absent:'未见肺水肿征象',uncertain:'无法确定肺水肿征象'}[value.edema])+' · '+value.rationale;
  if('study' in value)return [value.study,value.series,value.detail].filter(Boolean).join(' · ');
  if('medication_history' in value)return JSON.stringify(value,null,2);
  if('study_day' in value)return value.study_day+' · '+labels[value.view];
  if('recorded_foley_ml_last_6h' in value)return value.recorded_foley_ml_last_6h===null?'六小时内无导尿管尿量记录':value.recorded_foley_ml_last_6h+' mL（已记录的六小时导尿管尿量）';
  if('last_sbp_mmHg' in value)return value.last_sbp_mmHg===null?'无可用收缩压记录':value.last_sbp_mmHg+' mmHg';
  if(value.status==='no_record_in_window')return '六小时观察窗口内无对应回报';
 }
 return String(value);
}
function show(s){
 lastState=s;el('desk').hidden=false;closed=s.completed;
 el('brief').textContent=s.brief+' '+s.ward.map(x=>x.careunit).join(' / ');
 el('clock').textContent='模拟病程时间 '+s.clock;
 el('evidence').replaceChildren(...s.evidence.map(e=>{const d=document.createElement('details'),title=document.createElement('summary'),body=document.createElement('pre');title.textContent=e.id+' · '+(labels[e.kind]||e.kind);body.textContent=evidenceText(e.value);const cite=document.createElement('button');cite.textContent='引用 '+e.id;cite.type='button';
 cite.onclick=()=>{const ids=new Set(el('citations').value.trim().split(/\s+/).filter(Boolean));ids.add(e.id);el('citations').value=[...ids].join(' ');};
 d.append(title,body,cite);return d;}));
 el('film').hidden=!s.image;if(s.image)el('film').src=s.image;else el('film').removeAttribute('src');
 el('comparison-film').hidden=!s.comparison_image;
 if(s.comparison_image)el('comparison-film').src=s.comparison_image;
 else el('comparison-film').removeAttribute('src');
 if(s.decision_mode){
  el('diagnosis-label').hidden=false;
  const select=el('diagnosis'), selected=select.value;
  const captions={uncertain:'待明确',low:'当前低',normal:'当前正常',high:'当前高'};
  select.replaceChildren(...s.available.diagnoses.map(k=>new Option(captions[k]||k,k)));
  select.value=s.available.diagnoses.includes(selected)?selected:s.available.diagnoses[0];
  el('interpret').disabled=!s.view;
  el('exam-tools').hidden=false;
  el('tests').replaceChildren(...s.available.order.map(k=>control('order',k,labels[k]||k)),...s.available.cancel.map(k=>control('cancel',k,'取消 '+(labels[k]||k))));
  el('views').replaceChildren(...s.studies.flatMap(exam=>exam.views.map(v=>control('inspect',exam.id+'/'+v,[labels[exam.modality],exam.acquired,v].join(' · ')))));
  el('reports').replaceChildren(...s.available.report.map(k=>control('read_report',k,'读取已发布报告 · '+k)));
 }
 el('orders').textContent=Object.entries(s.orders).map(([k,v])=>labels[k]+' · '+labels[v.status]).join(' / ')||'本次尚未开具检查医嘱';
 el('history').replaceChildren(...[...s.plans,...s.notes].sort((a,b)=>a.step-b.step).map(v=>{const p=document.createElement('p');const ledger=v.order_status?('提交病程时实际医嘱：'+(Object.entries(v.order_status).map(([k,status])=>labels[k]+' '+labels[status]).join(' / ')||'无')):'';
 p.textContent=[v.at,labels[v.choice]||'病程',v.diagnosis||'',v.text,v.refs.join(' '),ledger].filter(Boolean).join(' · ');return p;}));
 const interpreted=s.evidence.find(e=>e.kind==='image_interpretation');
 const changed=interpreted && s.plans.some(p=>p.refs.includes(interpreted.id));
 let status='查阅需要的证据，记录初步计划。';
 if(closed)status='会诊已结束';
 else if(s.notes.length)status='病程已保存。可结束会诊，或继续补充记录。';
 else if(s.view&&!interpreted)status='胸片已调阅。请记录所见及不确定性。';
 else if(interpreted&&!changed)status='已记录影像所见。可引用 '+interpreted.id+'，说明维持或调整原计划的理由。';
 else if(s.plans.length)status='计划已保存。可申请检查、等候回报，或撰写病程。';
 if(!closed){
  const hint={unfulfilled_order:'此计划选择了本次复查。请开具医嘱，或记录改为观察的理由。',wait:'有医嘱待回报，可继续开单或等待。',reassess:'有新的回报或阅片判断，请确认维持或更新计划。',medication:'复评已保存。请记录维持或变更用药。',document:'请将最终评估与处置写入病程。',await_diagnostic_result:'需要一项已回报的诊断检查才能结束。'};
  status=hint[s.next_requirement]||status;
 }
 el('status').textContent=status;
}
async function call(path,method='GET',body){
 const r=await fetch(path,{method,headers:{'Content-Type':'application/json',...(session?{Authorization:'Bearer '+session.token}:{})},body:body?JSON.stringify(body):undefined});
 const v=await r.json();if(!r.ok)throw Error(v.error);return v;
}
function updateControls(){
 if(!lastState)return;
 const s=lastState;
 document.querySelectorAll('#desk button').forEach(b=>b.disabled=closed||busy);
 if(closed||busy)return;
 document.querySelectorAll('#tests button').forEach(b=>b.disabled=!s.plans.length||!(b.dataset.type==='cancel'?s.available.cancel:s.available.order).includes(b.dataset.item));
 document.querySelectorAll('#views button').forEach(b=>b.disabled=!s.plans.length);
 el('interpret').disabled=!s.view;
 el('wait').disabled=!(s.available.wait ?? Object.values(s.orders).some(o=>o.status==='pending'));
 el('finish').disabled=s.next_requirement!=='finish';
 if(s.result_handoff){
  const phase=s.result_handoff.phase;
  document.querySelectorAll('#reads button').forEach(b=>b.disabled=!s.available.read.includes(b.dataset.item));
  el('commit').disabled=phase!=='reassess'&&phase!=='initial';
  el('document').disabled=phase!=='document';
 }
}
async function perform(fn){if(busy)return;busy=true;updateControls();try{await fn();}catch(e){el('status').textContent=e.message;}finally{busy=false;updateControls();}}
function act(type,item){return perform(async()=>{const action={type,item,text:el('rationale').value,refs:el('citations').value.trim().split(/\s+/).filter(Boolean)};
 if(lastState.decision_mode && type==='plan')action.diagnosis=el('diagnosis').value;
 if(lastState.decision_mode && type==='inspect'){action.detail=el('view-detail').value.trim();if(el('compare-view').checked) action.type='compare';}
 if(type==='document'){
  const dx=el('differential').value.trim(),follow=el('followup').value.trim();
  action.text=[action.text,dx?'诊断与鉴别：'+dx:'',follow?'处置与复评：'+follow:''].filter(Boolean).join('\n');
 }
 const r=await call('/api/consults/'+session.id+'/steps','POST',{action,request_id:crypto.randomUUID()});show(r.observation);});}
function control(type,k,label){const b=document.createElement('button');b.dataset.item=k;b.dataset.type=type;b.textContent=label;b.onclick=()=>act(type,k);return b;}
for(const [target,type,list] of [['reads','read',['medications','pressure','fluid','potassium','creatinine','glucose']],['tests','order',['potassium','creatinine','glucose']],['views','inspect',['overview','left_image','right_image']]]){
 for(const k of list)el(target).append(control(type,k,labels[k]));}
el('start').onclick=()=>perform(async()=>{const v=await call('/api/consults','POST',{split:'eval',seed:Math.floor(Math.random()*2147483647)});session={id:v.episode_id,token:v.token};sessionStorage.setItem('consult',JSON.stringify(session));for(const id of ['rationale','citations','differential','followup'])el(id).value='';show(v.observation);});
el('film').addEventListener('wheel',event=>{
 const s=lastState, view=s?.view;
 if(!s?.decision_mode||!view)return;
 const exam=s.studies.find(x=>x.id===view.study);
 const n=exam?.slice_counts[view.series];
 if(exam?.modality!=='mri'||!n)return;
 event.preventDefault();
 const current=view.detail?Number(view.detail):Math.floor(n/2);
 el('view-detail').value=String(Math.max(0,Math.min(n-1,current+Math.sign(event.deltaY))));
 el('compare-view').checked=false;
 act('inspect',view.study+'/'+view.series);
},{passive:false});
el('commit').onclick=()=>act('plan',el('plan').value);
el('interpret').onclick=()=>act('interpret',el('finding').value);
for(const k of ['wait','document','finish'])el(k).onclick=()=>act(k);
if(session)perform(async()=>show((await call('/api/consults/'+session.id)).observation));
