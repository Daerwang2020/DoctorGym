"use strict";

const el = (id) => document.getElementById(id);
const storageKey = "clinicalworld.session.v1";
const statusNames = {
  pending: "待回报", available: "待确认", unavailable: "无可用结果", acknowledged: "已确认"
};
const model = {
  cases: [], session: null, observation: null, busy: false,
  terminated: false, outcome: "", retry: null, catalogFor: null
};

function readSession() {
  try {
    const data = JSON.parse(sessionStorage.getItem(storageKey));
    return data && typeof data.episode_id === "string" && typeof data.token === "string" ? data : null;
  } catch { return null; }
}

function saveSession() {
  try {
    if (!model.session) {
      sessionStorage.removeItem(storageKey);
      return;
    }
    sessionStorage.setItem(storageKey, JSON.stringify({
      ...model.session, terminated: model.terminated, outcome: model.outcome
    }));
  } catch { /* The current page also works if browser storage is disabled. */ }
}

async function api(path, options = {}) {
  const headers = { Accept: "application/json" };
  if (options.token) headers.Authorization = "Bearer " + options.token;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET", headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    cache: "no-store", credentials: "same-origin"
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const message = payload && (payload.detail || payload.error || payload.message);
    const error = new Error(typeof message === "string" ? message : "请求失败（HTTP " + response.status + "）");
    error.status = response.status;
    throw error;
  }
  if (payload === null) throw new Error("未收到有效的服务响应。");
  return payload;
}

function endpoint(suffix = "") {
  return "/api/episodes/" + encodeURIComponent(model.session.episode_id) + suffix;
}

function notice(message, error = false) {
  el("notice").textContent = message;
  el("notice").classList.toggle("error", error);
}

function option(value, label) {
  const node = document.createElement("option");
  node.value = value;
  node.textContent = label;
  return node;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderOrder(order, catalog, disabled) {
  const row = element("article", "record");
  row.dataset.orderId = order.order_id;
  const head = element("div", "row-heading");
  const entry = catalog.find((item) => item.code === order.code);
  head.append(element("h3", "", entry ? entry.label : order.code));
  const state = element("span", "state", statusNames[order.status] || order.status);
  if (Object.hasOwn(statusNames, order.status)) state.classList.add(order.status);
  head.append(state);
  row.append(head);
  if (Number.isInteger(order.ordered_at)) {
    row.append(element("p", "event-time", "第 " + order.ordered_at + " 分钟开单"));
  }
  if (order.result && ["available", "acknowledged"].includes(order.status)) {
    const result = order.result;
    row.append(element("p", "result-value", [result.value, result.unit].filter(v => v != null).join(" ")));
    if (Number.isInteger(result.released_at)) {
      row.append(element("p", "event-time", "第 " + result.released_at + " 分钟回报"));
    }
  }
  if (order.status === "available") {
    const button = element("button", "secondary", "确认结果");
    button.type = "button";
    button.disabled = disabled;
    button.addEventListener("click", () => run(() => step(
      {type: "acknowledge", order_id: order.order_id}, "已确认检查结果。"
    )));
    row.append(button);
  }
  return row;
}

function render() {
  const o = model.observation;
  const data = o && o.case;
  const disabled = model.busy || !o || model.terminated;
  el("case-picker").disabled = model.busy || model.cases.length === 0;
  el("start-case").disabled = el("case-picker").disabled;
  el("reset").disabled = model.busy || !o;
  for (const id of ["advance", "time-input", "note-input", "save-note", "finish"]) {
    el(id).disabled = disabled;
  }
  el("case-title").textContent = data ? data.title : "病例概览";
  el("patient-name").textContent = data ? data.patient : "—";
  el("case-brief").textContent = data ? data.brief : "开始病例后，可以查看任务并提交检查医嘱。";
  el("episode-status").textContent = o ? (model.terminated ? "已结束" : "进行中") : "尚未开始";
  el("minute").textContent = o ? String(o.minute) : "—";
  el("outcome").hidden = !model.outcome;
  el("outcome").textContent = model.outcome;

  const catalog = data ? data.catalog : [];
  if (model.catalogFor !== (data && data.case_id)) {
    el("order-code").replaceChildren(...catalog.map(item => option(item.code, item.label)));
    model.catalogFor = data && data.case_id;
  }
  el("order-code").disabled = disabled || !catalog.length;
  el("order").disabled = el("order-code").disabled;

  const orders = o ? o.orders : [];
  const notes = o ? o.notes : [];
  el("order-count").textContent = orders.length + " 项";
  el("note-count").textContent = notes.length + " 条";
  el("orders-list").replaceChildren(...(orders.length ? orders.map(order => renderOrder(order, catalog, disabled))
    : [element("p", "empty", "尚无检查医嘱。")]));
  const noteRows = notes.map(note => {
    const row = element("article", "record");
    row.append(element("p", "note-text", note.text));
    return row;
  });
  el("notes-list").replaceChildren(...(noteRows.length ? noteRows : [element("p", "empty", "尚无病例记录。")]));
}

async function run(task) {
  if (model.busy) return;
  model.busy = true;
  render();
  try {
    await task();
  } catch (error) {
    if ([401, 403, 404, 410].includes(error.status) && model.session) {
      model.session = null;
      model.observation = null;
      model.retry = null;
      model.terminated = false;
      model.outcome = "";
      el("note-input").value = "";
      saveSession();
      notice("这次演练已经失效。请选择病例并开始新的演练。", true);
    } else {
      const offline = error instanceof TypeError;
      notice(offline ? "暂时无法连接工作台。请恢复连接后重试刚才的操作。" : error.message, true);
    }
  } finally {
    model.busy = false;
    render();
  }
}

function setEpisode(data) {
  model.session = {episode_id: data.episode_id, token: data.token};
  model.observation = data.observation;
  model.terminated = !!data.observation.terminated;
  model.outcome = "";
  model.retry = null;
  el("case-picker").value = data.observation.case.case_id;
  el("note-input").value = "";
  saveSession();
}

async function createCase(caseId) {
  const data = await api("/api/episodes", {method: "POST", body: {case_id: caseId, seed: 0}});
  setEpisode(data);
  notice("已载入病例，可以开始演练。");
}

function newRequestId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  // getRandomValues is also available on plain HTTP development hosts.
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
}

async function step(action, message) {
  const signature = JSON.stringify(action);
  if (!model.retry || model.retry.signature !== signature) {
    model.retry = {signature, requestId: newRequestId()};
  }
  const data = await api(endpoint("/steps"), {
    method: "POST", token: model.session.token,
    body: {action, request_id: model.retry.requestId}
  });
  model.retry = null;
  model.observation = data.observation;
  model.terminated = !!(data.terminated || data.truncated || data.observation.terminated);
  if (model.terminated) {
    model.outcome = "本次演练已结束。";
    if (typeof data.info?.success === "boolean") {
      model.outcome = data.info.success ? "已完成病例目标。" : "本次演练已结束，尚有目标未完成。";
    }
  }
  saveSession();
  notice(message);
}

el("case-form").addEventListener("submit", event => {
  event.preventDefault();
  if (model.observation && (model.observation.orders.length || model.observation.notes.length)
      && !model.terminated && !window.confirm("开始新病例并离开当前演练？")) return;
  run(() => createCase(el("case-picker").value));
});
el("order-form").addEventListener("submit", event => {
  event.preventDefault();
  run(() => step({type: "order", code: el("order-code").value}, "检查医嘱已提交。"));
});
el("time-form").addEventListener("submit", event => {
  event.preventDefault();
  const minutes = Number(el("time-input").value);
  if (!Number.isSafeInteger(minutes) || minutes < 1) { notice("请输入正整数分钟。", true); return; }
  run(() => step({type: "advance", minutes}, "模拟时间已更新。"));
});
el("note-form").addEventListener("submit", event => {
  event.preventDefault();
  const text = el("note-input").value.trim();
  if (!text) { notice("请输入病例记录。", true); return; }
  run(async () => {
    await step({type: "note", text}, "病例记录已保存。");
    el("note-input").value = "";
  });
});
el("finish").addEventListener("click", () => {
  if (window.confirm("结束本次演练并提交评测？")) run(() => step({type: "finish"}, "已提交本次演练。"));
});
el("reset").addEventListener("click", () => {
  if (!window.confirm("重置此病例？本次演练将关闭，时钟、医嘱和记录将恢复到起点。")) return;
  run(async () => {
    const data = await api(endpoint("/reset"), {method: "POST", token: model.session.token, body: {}});
    setEpisode(data);
    notice("已重置病例。");
  });
});

async function loadTraining() {
  const data = await api("/api/cases");
  model.cases = data.cases;
  el("case-picker").replaceChildren(...model.cases.map(c => option(c.case_id, c.title)));
  if (!model.cases.length) { notice("当前没有可用的合成病例。"); return; }
  const previous = readSession();
  if (previous) {
    model.session = {episode_id: previous.episode_id, token: previous.token};
    try {
      const current = await api(endpoint(), {token: previous.token});
      model.observation = current;
      model.terminated = !!(current.terminated || previous.terminated);
      model.outcome = previous.outcome || "";
      el("case-picker").value = current.case.case_id;
      notice("已恢复本次演练。");
      return;
    } catch (error) {
      // A stored episode can also belong to an earlier case or scorer version.
      if (![401, 403, 404, 409, 410].includes(error.status)) throw error;
      model.session = null;
      saveSession();
    }
  }
  const first = model.cases.find(c => c.case_id === "routine") || model.cases[0];
  await createCase(first.case_id);
}

async function loadOpenEMR() {
  const link = el("emr-launch");
  const address = el("emr-address");
  const retry = el("emr-retry");
  link.hidden = true;
  link.removeAttribute("href");
  address.hidden = true;
  retry.hidden = true;
  el("mimic-workflow").hidden = true;
  el("emr-status").textContent = "正在读取实例配置…";
  try {
    const config = await api("/api/openemr");
    const url = new URL(config.url);
    if (!["https:", "http:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
      throw new Error("OpenEMR 实例地址无效。");
    }
    el("emr-status").textContent = config.label;
    el("mimic-workflow").hidden = config.target !== "local";
    if (config.patient) {
      el("finder-help").textContent = "在患者列表中找到 " + config.patient + "，打开这位演示患者的病历。";
    }
    address.textContent = url.href;
    address.hidden = false;
    link.href = url.href;
    link.hidden = false;
  } catch {
    el("emr-status").textContent = "无法读取 OpenEMR 实例配置，请重试。";
    retry.hidden = false;
  }
}

let trainingStarted = false;
let openEMRStarted = false;
function showWorkspace() {
  const training = ["#training", "#overview", "#results", "#notes"].includes(location.hash);
  el("training").hidden = !training;
  el("openemr").hidden = training;
  el("skip-content").href = training ? "#training" : "#openemr";
  el("nav-emr").setAttribute("aria-current", training ? "false" : "page");
  el("nav-training").setAttribute("aria-current", training ? "page" : "false");
  document.title = training ? "ClinicalWorld · 合成病例演练" : "ClinicalWorld · OpenEMR 工作站";
  if (training && !trainingStarted) {
    trainingStarted = true;
    run(loadTraining);
  } else if (!training && !openEMRStarted) {
    openEMRStarted = true;
    loadOpenEMR();
  }
}

el("emr-retry").addEventListener("click", loadOpenEMR);
window.addEventListener("hashchange", showWorkspace);
showWorkspace();
