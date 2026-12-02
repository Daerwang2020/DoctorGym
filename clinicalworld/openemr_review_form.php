<?php
/** DoctorGym medication reassessment encounter form for the isolated evaluation EHR. */
use OpenEMR\Common\Acl\AclMain;
use OpenEMR\Common\Session\SessionWrapperFactory;
use OpenEMR\Core\Header;

require_once __DIR__ . '/../../globals.php';
$sess = SessionWrapperFactory::getInstance()->getActiveSession();
$alias = (string)($_GET['chart'] ?? '');
$pid = (int)$sess->get('pid', 0);
$enc = (int)$sess->get('encounter', 0);
$visit = sqlQuery('SELECT p.pubpid,e.external_id FROM patient_data p JOIN form_encounter e ON e.pid=p.pid WHERE p.pid=? AND e.encounter=?', [$pid, $enc]);
if ($sess->get('authUser') !== 'clinician' || !AclMain::aclCheckCore('patients', 'med')
    || !preg_match('/^[a-f0-9]{12}$/D', $alias)
    || ($visit['pubpid'] ?? '') !== 'DGR-' . $alias
    || ($visit['external_id'] ?? '') !== 'DGRE-' . $alias) {
    http_response_code(403);
    exit('This form requires its assigned active encounter.');
}
header('Cache-Control: no-store');
?>
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Medication reassessment</title>
<?php Header::setupHeader(); ?>
<style>
body {padding:16px 22px; background:#fff; color:#172831; font:16px/1.4 Arial,'Noto Sans CJK SC',sans-serif}
h1 {font-size:23px} h2 {font-size:19px} h3 {font-size:17px; margin-top:14px}
.layout {display:grid; grid-template-columns:minmax(360px,1.1fr) minmax(400px,1fr); gap:26px}
.toolbar {display:flex; gap:10px; align-items:center; margin:8px 0} #status {min-height:22px;color:#184660}
fieldset {border:1px solid #aab9c0;padding:10px 12px;margin-bottom:12px} legend {font-size:18px;width:auto;margin-bottom:0}
label {margin:4px 12px 4px 0} input[type=text],input[type=number],textarea,select {border:1px solid #8298a0;padding:4px 8px;border-radius:3px}
.rowlist {max-height:330px; overflow:auto; border-bottom:1px solid #d1d9dc; margin-bottom:8px}
.record {padding:6px 3px; border-top:1px solid #d1d9dc;overflow-wrap:anywhere} .record span {font-weight:600}
.btn {font-size:15px;padding:4px 10px} #signed,#committed {color:#21576a;overflow-wrap:anywhere}
</style></head>
<body id="dg-native-encounter"><h1>用药复评 / Medication reassessment</h1>
<div id="status" role="status" aria-live="polite"></div>
<div class="layout"><section><div class="toolbar">
<button type="button" class="btn btn-outline-primary" id="open_chart">病历与已知资料</button>
<button type="button" class="btn btn-primary" id="open_report">打开最新检查回报</button></div>
<h2 id="section"></h2><div class="rowlist" id="evidence"></div>
<h3>实际医嘱账本</h3><div id="orders"></div></section>
<section><fieldset id="noteform"><legend>签署复评病程</legend>
<label>本次血钾值 <input type="number" id="value" step="any" style="width:100px"></label>
<label>来源编号 <input type="text" id="source" style="width:80px"></label>
<div aria-label="病程中的处置" id="plans"></div>
<label for="note">病程正文与理由（必填）</label><textarea class="w-100" id="note" rows="2" required></textarea>
<button type="button" class="btn btn-primary" id="sign_note">签署病程</button></fieldset>
<div id="signed" role="status" aria-live="polite"></div>
<fieldset id="orderform"><legend>提交实际医嘱处置</legend>
<div aria-label="医嘱操作" id="actions"></div>
<div id="revise" hidden><label>既有医嘱 <select id="target"></select></label>
<label><input type="radio" name="operation" value="replace"> 替换</label>
<label><input type="radio" name="operation" value="stop"> 撤停</label></div>
<div id="instruction" hidden><label for="order_text">医嘱内容</label><textarea class="w-100" id="order_text" rows="2"></textarea></div>
<button type="button" class="btn btn-primary" id="commit_order">提交医嘱处置</button></fieldset>
<div id="committed" role="status" aria-live="polite"></div>
<button class="btn btn-success" id="finish" type="button">结束复评</button></section></div>
<script src="review.js"></script></body></html>
