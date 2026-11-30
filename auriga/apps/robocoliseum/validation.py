"""Native interface validation facts, independent of official task scoring."""
from copy import deepcopy
import json
from pathlib import Path

VALIDATION_FILES = ('case.json', 'policy/manifest.json', 'policy/acceptance.json')


def _document(root, relative):
    path = Path(root) / relative
    # Policy evidence belongs to this archive; never follow a substituted
    # policy directory or metadata file into another run.
    if path.is_symlink() or path.parent.is_symlink():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def validation_result(case, manifest, report, policy_cleanup):
    """Classify delivered probe evidence without interpreting a task score."""
    if not case.get('native_validation'):
        return None
    result = {'status': 'unverified', 'report_path': 'policy/acceptance.json',
              'policy_exit_code': policy_cleanup.get('exit_code'), 'failed_checks': []}
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        return {**result, 'reason': 'native_validation_result_missing_or_invalid'}
    spec = case['native_validation']
    if (manifest.get('task') != case['task'] or manifest.get('native_validation') != spec
            or report.get('mode', spec['mode']) != spec['mode']
            or manifest.get('case_id', case.get('case_id')) != case.get('case_id')
            or report.get('case_id', case.get('case_id')) != case.get('case_id')
            or report.get('task', case['task']) != case['task']):
        return {**result, 'reason': 'native_validation_identity_mismatch'}
    checks = report.get('checks', {})
    if not isinstance(checks, dict):
        return {**result, 'reason': 'native_validation_checks_invalid'}
    failed = [name for name, check in checks.items() if isinstance(check, dict) and check.get('status') == 'failed']
    result.update(mode=spec['mode'], report_status=report.get('status'), checks=deepcopy(checks),
                  failed_checks=failed, error=deepcopy(report.get('error')), completion=deepcopy(report.get('completion')),
                  finished_at=report.get('finished_at'))
    if (report.get('status') == 'failed' or failed
            or type(policy_cleanup.get('exit_code')) is int and policy_cleanup['exit_code'] != 0):
        return {**result, 'status': 'failed', 'reason': 'native_validation_failed'}
    if (report.get('status') != 'checks_completed' or not report.get('finished_at')
            or policy_cleanup.get('process_exited') is not True or policy_cleanup.get('exit_code') != 0):
        return {**result, 'reason': 'native_validation_incomplete'}
    return {**result, 'status': 'checks_completed', 'reason': None}


def read_native_validation_result(case: dict, run_dir: Path, policy_cleanup: dict) -> dict | None:
    return validation_result(case, _document(run_dir, 'policy/manifest.json'),
                             _document(run_dir, 'policy/acceptance.json'), policy_cleanup)


def project_historical_validation(summary, evidence_root):
    """Derive acceptance status only for a matching archived scripted run.

    The caller has already reconciled official task scores. Preserve every score
    field, native result and model identity while projecting interface health.
    """
    if summary.get('environment') != 'robocoliseum':
        return summary
    case = _document(evidence_root, 'case.json')
    manifest = _document(evidence_root, 'policy/manifest.json')
    report = _document(evidence_root, 'policy/acceptance.json')
    if not isinstance(case, dict) or not isinstance(manifest, dict):
        return summary
    spec = case.get('native_validation')
    if (case.get('version') != 1 or case.get('role') != 'validation'
            or not isinstance(spec, dict) or not isinstance(spec.get('mode'), str)
            or not spec['mode'] or not isinstance(case.get('case_id'), str) or not case['case_id']
            or not isinstance(case.get('task'), str) or not case['task']
            or any(summary.get(key) != case[key] for key in ('case_id', 'task'))
            or any(type(case.get(key)) is not int or type(summary.get(key)) is not int
                   or summary[key] != case[key] for key in ('seed', 'layout_id'))
            or manifest.get('task') != case['task'] or manifest.get('native_validation') != spec
            or manifest.get('runtime_protocol') != 'robocoliseum-native-acceptance-v1'
            or 'model' not in manifest or manifest['model'] is not None
            or manifest.get('model_call_scope') != 'controller_only'
            or type(manifest.get('control_model_calls')) is not int or manifest['control_model_calls'] != 0
            or type(manifest.get('model_calls')) is not int or manifest['model_calls'] != 0
            or manifest.get('case_id',case['case_id']) != case['case_id']
            or isinstance(report,dict) and report.get('role','native_interface_validation_without_control_model')
                != 'native_interface_validation_without_control_model'
            or isinstance(report,dict) and any(key in report and
                (type(report[key]) is not int or report[key] != 0) for key in ('model_calls','control_model_calls'))
            or isinstance(report,dict) and report.get('model_call_scope','controller_only') != 'controller_only'):
        return summary
    cleanup = summary.get('cleanup')
    policy = cleanup.get('policy') if isinstance(cleanup,dict) else None
    if not isinstance(policy,dict):
        return summary
    validation = validation_result(case,manifest,report,policy)
    if validation.get('reason') == 'native_validation_identity_mismatch':
        return summary
    result = deepcopy(summary)
    result.update(native_validation=validation, validation_status=validation['status'],
                  execution_role='native_interface_validation', control_model_calls=0)
    if validation['status']=='failed':
        result['status']='failed'
    result['validation_reconciliation'] = dict(applied=True,
        reason='matching_archived_native_interface_validation', case_id=case['case_id'],
        original_status=summary.get('status'), sources=list(VALIDATION_FILES)+['summary.json:cleanup.policy'])
    return result
