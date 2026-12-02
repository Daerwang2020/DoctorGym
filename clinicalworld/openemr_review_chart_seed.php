<?php
/** Create isolated, pseudonymous encounter shells for the clinical review panel. */
use OpenEMR\Common\Database\QueryUtils;
use OpenEMR\Common\Session\SessionWrapperFactory;
use OpenEMR\Common\Uuid\UuidRegistry;
use OpenEMR\Services\EncounterService;
use OpenEMR\Services\PatientService;

if (PHP_SAPI !== 'cli' || getenv('OE_USER') !== 'clinician') {
    exit(2);
}
$root = '/var/www/localhost/htdocs/openemr';
$_SERVER['HTTP_HOST'] = 'localhost';
$_SERVER['DOCUMENT_ROOT'] = $root;
$_GET['site'] = 'default';
$ignoreAuth = true;
$sessionAllowWrite = true;
require $root . '/interface/globals.php';
$aliases = json_decode(stream_get_contents(STDIN), true, flags: JSON_THROW_ON_ERROR);
if (!is_array($aliases) || count($aliases) < 1 || count($aliases) > 100 || count(array_unique($aliases)) !== count($aliases)) {
    exit(2);
}
try {
    $user = sqlQuery('SELECT id,username,facility_id FROM users WHERE username=? AND active=1', ['clinician']);
    $facility = sqlQuery('SELECT id,name FROM facility ORDER BY (id=?) DESC,id LIMIT 1', [$user['facility_id']]);
    $group = sqlQuery('SELECT name FROM `groups` WHERE user=? ORDER BY id LIMIT 1', [$user['username']])['name'] ?? 'Default';
    $session = SessionWrapperFactory::getInstance()->getActiveSession();
    $session->set('authUser', $user['username']);
    $session->set('authUserID', (int)$user['id']);
    $session->set('authProvider', $group);
    $session->set('userauthorized', 1);
    QueryUtils::startTransaction();
    foreach ($aliases as $id) {
        if (!is_string($id) || !preg_match('/^[a-f0-9]{12}$/D', $id)) {
            throw new RuntimeException('Bad chart alias');
        }
        $pubid = 'DGR-' . $id;
        $visitKey = 'DGRE-' . $id;
        $person = sqlQuery('SELECT pid,uuid,lname,fname FROM patient_data WHERE pubpid=?', [$pubid]);
        if (!$person) {
            $person = (new PatientService())->databaseInsert(['pubpid'=>$pubid, 'lname'=>'Review', 'fname'=>'C' . $id]);
        }
        if ($person['lname'] !== 'Review' || $person['fname'] !== ('C' . $id)) {
            throw new RuntimeException('Chart alias collision');
        }
        $rows = QueryUtils::fetchRecords('SELECT external_id FROM form_encounter WHERE pid=?', [$person['pid']]);
        if (!$rows) {
            $res = (new EncounterService())->insertEncounter(UuidRegistry::uuidToString($person['uuid']), [
                'date'=>'2026-01-01 00:00:00', 'external_id'=>$visitKey, 'reason'=>'Frozen medication reassessment',
                'class_code'=>'VR', 'pc_catid'=>5, 'facility_id'=>$facility['id'], 'facility'=>$facility['name'],
                'provider_id'=>$user['id'], 'user'=>$user['username'], 'group'=>$group
            ]);
            if (!$res->isValid() || !$res->hasData()) {
                throw new RuntimeException('Encounter creation failed');
            }
        } elseif (count($rows) !== 1 || $rows[0]['external_id'] !== $visitKey) {
            throw new RuntimeException('Unexpected encounters on chart');
        }
    }
    QueryUtils::commitTransaction();
    echo 'Authenticated encounter shells ready: ' . count($aliases) . PHP_EOL;
} catch (Throwable $error) {
    QueryUtils::rollbackTransaction();
    fwrite(STDERR, "Chart initialization failed.\n");
    exit(1);
}
