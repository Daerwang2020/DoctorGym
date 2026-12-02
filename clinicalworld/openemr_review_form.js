'use strict';
const el = id => document.getElementById(id);
const options = {maintain:'维持', add:'新增', revise:'修订', defer:'暂缓', other:'其他'};
function radios(parent, name) {
  for (const [value, text] of Object.entries(options)) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio'; input.name = name; input.value = value;
    label.append(input, ' ' + text); el(parent).append(label);
  }
}
radios('plans','plan'); radios('actions','action');
const selected = name => document.querySelector('input[name="'+name+'"]:checked')?.value || '';
function fields() {
  const action = selected('action');
  el('revise').hidden = action !== 'revise';
  el('instruction').hidden = !['revise','add'].includes(action);
}
el('actions').onchange = fields;
function rows(id, items, format) {
  const destination = el(id); destination.replaceChildren();
  for (const item of items) {
    const node = document.createElement('div'); node.className = 'record'; node.dataset.row = item.id;
    const heading = document.createElement('span');
    heading.textContent = item.id + '　';
    node.append(heading, format(item)); destination.append(node);
  }
}
function render(state) {
  el('section').textContent = state.screen === 'report' ? '当前检查回报' : '复评前病历';
  rows('evidence',state.evidence, row=>row.label+'　'+row.value);
  rows('orders',state.orders, row=>'['+row.status+']　'+row.text);
  const target = el('target'), previous = target.value;
  target.replaceChildren(new Option('选择既有医嘱',''));
  for (const row of state.orders.filter(o=>o.status==='active')) target.add(new Option(row.id,row.id));
  if ([...target.options].some(opt=>opt.value===previous)) target.value=previous;
  el('sign_note').textContent = state.signed_note ? '病程已签署' : '签署病程';
  el('signed').textContent = state.signed_note && !state.committed_action && !state.finished
    ? '病程已签署。请在下方选择并提交医嘱处置。' : '';
  el('committed').textContent = state.committed_action ? '已提交医嘱处置' : '';
  el('noteform').disabled = !!state.signed_note;
  el('orderform').disabled = !!state.committed_action;
  el('finish').disabled = !!state.finished;
  el('status').textContent = state.finished ? '本次复评已结束' : '';
}
async function request(action) {
  const resp = await fetch('episode-bridge', {method:action?'POST':'GET', cache:'no-store',
    headers:{'Content-Type':'application/json'}, body:action?JSON.stringify(action):undefined});
  const result = await resp.json();
  if (!resp.ok) throw new Error(result.error || '操作未完成');
  render(result);
  document.body.dataset.ready='true';
}
function dispatch(value) {
  const feedback = value?.op === 'sign_note' ? 'signed'
    : value?.op === 'commit_order' ? 'committed' : 'status';
  document.body.dataset.busy='1';
  request(value).catch(error=>{
    el(feedback).textContent = String(error.message).slice(0,120);
  })
    .finally(()=>{document.body.dataset.busy='0';});
}
for (const op of ['open_chart','open_report','finish']) el(op).onclick=()=>dispatch({op});
const note = el('note');
el('sign_note').onclick=()=>{
  if (!note.value.trim()) {
    el('signed').textContent = '请填写病程正文与理由，再签署。';
    note.focus();
    return;
  }
  const plan = selected('plan');
  if (!plan) {
    el('signed').textContent = '请选择病程中的处置，再签署。';
    el('plans').querySelector('input').focus();
    return;
  }
  dispatch({op:'sign_note', note:note.value,
    value_mmol_l:el('value').value===''?null:Number(el('value').value),source:el('source').value.trim(),plan});
};
el('commit_order').onclick=()=>{
  const action=selected('action');
  if (!action) {
    el('committed').textContent = '请选择医嘱处置，再提交。';
    el('actions').querySelector('input').focus();
    return;
  }
  dispatch({op:'commit_order',action,
    target:action==='revise'?el('target').value:null,
    operation:action==='revise'?selected('operation'):null,
    order_text:['revise','add'].includes(action)?el('order_text').value:''});
};
dispatch(null);
