<?php
/** Install the local DoctorGym exercise using the pinned OpenEMR application's services. */
use OpenEMR\Common\Database\QueryUtils;
use OpenEMR\Common\Session\SessionWrapperFactory;
use OpenEMR\Common\Uuid\UuidRegistry;
use OpenEMR\Services\EncounterService;
use OpenEMR\Services\PatientService;

if (PHP_SAPI !== 'cli') {
    exit(1);
}
const CHART_NUMBER = 'CW-TRAIN-001';
const VISIT_KEY = 'CW-VISIT-001';
const VISIT_DATE = '2025-01-15';
const SOAP_SUBJECT = 'DoctorGym synthetic training note.';
$root = '/var/www/localhost/htdocs/openemr';
$_SERVER['HTTP_HOST'] = 'localhost';
$_SERVER['DOCUMENT_ROOT'] = $root;
$_GET['site'] = 'default';
$ignoreAuth = true; // This fixture runs from the local Compose CLI, outside a browser session.
$sessionAllowWrite = true;
require $root . '/interface/globals.php';
require_once $root . '/library/forms.inc.php';

try {
    $user = sqlQuery('SELECT id, username, facility_id FROM users WHERE username = ? AND active = 1', [getenv('OE_USER')]);
    if (empty($user['id'])) {
        throw new RuntimeException('Cannot find the configured local training user.');
    }
    $group = sqlQuery('SELECT name FROM `groups` WHERE user = ? ORDER BY id LIMIT 1', [$user['username']]);
    $session = SessionWrapperFactory::getInstance()->getActiveSession();
    $session->set('authUser', $user['username']);
    $session->set('authUserID', (int)$user['id']);
    $session->set('authProvider', $group['name'] ?? 'Default');
    $session->set('userauthorized', 1);
    if ((int)sqlQuery("SELECT GET_LOCK('clinicalworld.local.seed', 15) AS acquired")['acquired'] !== 1) {
        throw new RuntimeException('Another fixture installation is still running.');
    }
    QueryUtils::startTransaction();
    $patient = sqlQuery('SELECT pid, uuid, fname, lname FROM patient_data WHERE pubpid = ?', [CHART_NUMBER]);
    if (!$patient) {
        $patient = (new PatientService())->databaseInsert([
            'pubpid' => CHART_NUMBER, 'fname' => 'Casey', 'lname' => 'DoctorGym',
            'DOB' => '1980-05-12', 'sex' => 'Female'
        ]);
    }
    if (!$patient || $patient['fname'] !== 'Casey' || $patient['lname'] !== 'DoctorGym') {
        throw new RuntimeException('The training chart identifier is already in use.');
    }
    $pid = (int)$patient['pid'];
    $visits = new EncounterService();
    $visit = sqlQuery('SELECT encounter, DATE(date) AS visit_date FROM form_encounter WHERE pid = ? AND external_id = ?', [$pid, VISIT_KEY]);
    if (!$visit) {
        $facility = sqlQuery('SELECT id, name FROM facility ORDER BY (id = ?) DESC, id LIMIT 1', [$user['facility_id']]);
        $result = $visits->insertEncounter(UuidRegistry::uuidToString($patient['uuid']), [
            'date' => VISIT_DATE . ' 09:00:00', 'external_id' => VISIT_KEY,
            'reason' => 'DoctorGym synthetic training visit', 'class_code' => 'AMB', 'pc_catid' => 5,
            'facility_id' => $facility['id'], 'facility' => $facility['name'], 'provider_id' => $user['id'],
            'user' => $user['username'], 'group' => $session->get('authProvider')
        ]);
        if (!$result->isValid() || !$result->hasData()) {
            throw new RuntimeException('OpenEMR did not create the training encounter.');
        }
        $visit = ['encounter' => $result->getFirstDataResult()['encounter'], 'visit_date' => VISIT_DATE];
    }
    if ($visit['visit_date'] !== VISIT_DATE) {
        throw new RuntimeException('The training visit identifier is already in use.');
    }
    $eid = (int)$visit['encounter'];
    $forms = QueryUtils::fetchRecords('SELECT formdir FROM forms WHERE pid = ? AND encounter = ? AND deleted = 0', [$pid, $eid]);
    $dirs = array_column($forms, 'formdir');
    if (!in_array('vitals', $dirs, true)) {
        $visits->insertVital($pid, $eid, ['date' => VISIT_DATE . ' 09:10:00', 'pulse' => 72, 'respiration' => 16]);
    }
    if (!in_array('soap', $dirs, true)) {
        if (!$visits->insertSoapNote($pid, $eid, [
            'subjective' => SOAP_SUBJECT,
            'objective' => 'Training observation recorded in Vitals.',
            'assessment' => 'Workflow exercise.',
            'plan' => 'Review the encounter forms.'
        ])) {
            throw new RuntimeException('OpenEMR did not save the training SOAP note.');
        }
    }
    // The native SOAP import service leaves the forms index author empty. The
    // encounter's Edit screen uses that index to display the author of the seeded note.
    QueryUtils::sqlStatementThrowException(
        "UPDATE forms f JOIN form_soap s ON s.id = f.form_id AND s.pid = f.pid
         SET f.user = ?, f.groupname = ?
         WHERE f.pid = ? AND f.encounter = ? AND f.formdir = 'soap' AND f.deleted = 0
           AND COALESCE(f.user, '') = '' AND s.subjective = ?",
        [$user['username'], $session->get('authProvider'), $pid, $eid, SOAP_SUBJECT]
    );
    $linked = QueryUtils::fetchRecords(
        "SELECT DISTINCT f.formdir FROM forms f
         LEFT JOIN form_soap s ON f.formdir = 'soap' AND s.id = f.form_id AND s.pid = f.pid
         LEFT JOIN form_vitals v ON f.formdir = 'vitals' AND v.id = f.form_id AND v.pid = f.pid
         WHERE f.pid = ? AND f.encounter = ? AND f.deleted = 0 AND (s.id IS NOT NULL OR v.id IS NOT NULL)", [$pid, $eid]
    );
    if (count($linked) !== 2 || !in_array('newpatient', $dirs, true)) {
        throw new RuntimeException('Native forms failed their patient and visit linkage check.');
    }
    QueryUtils::commitTransaction();
    echo "READY Casey DoctorGym | CW-TRAIN-001 | 2025-01-15 | Vitals + SOAP\n";
} catch (Throwable $error) {
    QueryUtils::rollbackTransaction();
    fwrite(STDERR, 'Fixture failed: ' . $error->getMessage() . "\n");
    exit(1);
}
