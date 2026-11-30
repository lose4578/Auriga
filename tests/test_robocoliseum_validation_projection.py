"""Historical acceptance repair is an identity-checked, read-only projection."""
from copy import deepcopy
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

from auriga.apps.library.experiments import Catalog, allocate_run, atomic_json
from auriga.apps.library.scoring import SCORING_POLICY, load_effective_summary
from auriga.apps.library.task_review import TaskReviewService
from auriga.apps.library.service import Library, group_summary


class NativeValidationProjectionTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.run=allocate_run(self.root,category='validation',task='g2op_if_pick_block_color',run_id='native-gripper')
        self.case=dict(version=1,case_id='native-gripper',task='g2op_if_pick_block_color',
            role='validation',seed=1,layout_id=0,native_validation={'mode':'gripper'})
        self.manifest=dict(task=self.case['task'],native_validation=self.case['native_validation'],
            runtime_protocol='robocoliseum-native-acceptance-v1',model=None,
            model_call_scope='controller_only',control_model_calls=0,model_calls=0)
        self.report=dict(mode='gripper',status='failed',role='native_interface_validation_without_control_model',
            model_call_scope='controller_only',model_calls=0,control_model_calls=0,
            checks={'gripper':{'status':'failed','errors_rad':[.066,.057]}},finished_at='2026-11-06T09:05:00Z')
        native=dict(valid_episode=True,task_success=False,normalized_score=0.,
            success_authority='robocoliseum_evaluator')
        self.summary=dict(environment='robocoliseum',case_id=self.case['case_id'],task=self.case['task'],
            seed=1,layout_id=0,status='completed',model='gpt-6-astra',
            evaluation=deepcopy(native),native_evaluation_snapshot=deepcopy(native),
            native_episode={'ended':True,'authority':'robocoliseum_evaluator'},
            scoring_policy=deepcopy(SCORING_POLICY),scored_episode=True,
            task_success=False,normalized_score=0.,valid_episode=True,
            cleanup={'policy':{'process_exited':True,'exit_code':1,'forced':False}},
            started_at='2026-11-06T09:00:00Z',finished_at='2026-11-06T09:05:01Z')
        atomic_json(self.run/'runtime.json',{'status':'completed'})
        self.save()

    def save(self):
        for relative,value in (('case.json',self.case),('summary.json',self.summary),
                ('policy/manifest.json',self.manifest),('policy/acceptance.json',self.report)):
            atomic_json(self.run/relative,value)

    def bytes_and_times(self):
        return {str(path.relative_to(self.run)):(path.read_bytes(),path.stat().st_mtime_ns)
                for path in self.run.rglob('*') if path.is_file()}

    def test_failed_validation_preserves_formal_zero_and_original_bytes(self):
        before=self.bytes_and_times()
        result=load_effective_summary(self.run)
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['validation_status'],'failed')
        self.assertEqual(result['native_validation']['failed_checks'],['gripper'])
        self.assertEqual(result['native_validation']['policy_exit_code'],1)
        self.assertTrue(result['valid_episode'])
        self.assertFalse(result['task_success'])
        self.assertEqual(result['normalized_score'],0.)
        self.assertEqual(result['evaluation'],self.summary['evaluation'])
        self.assertEqual(result['native_evaluation_snapshot'],self.summary['native_evaluation_snapshot'])
        self.assertEqual(result['execution_role'],'native_interface_validation')
        self.assertEqual(result['control_model_calls'],0)
        self.assertEqual(self.bytes_and_times(),before)

    def test_report_failure_cannot_be_hidden_by_zero_policy_exit(self):
        self.summary['cleanup']['policy']['exit_code']=0
        self.save()
        self.assertEqual(load_effective_summary(self.run)['validation_status'],'failed')

    def test_policy_failure_cannot_be_hidden_by_completed_report(self):
        self.report.update(status='checks_completed',checks={'motion':{'status':'passed'}})
        self.save()
        result=load_effective_summary(self.run)
        self.assertEqual(result['validation_status'],'failed')
        self.assertEqual(result['status'],'failed')

    def test_foreign_case_task_variant_and_role_do_not_project(self):
        changes=[('case','case_id','foreign'),('case','task','foreign'),('case','layout_id',2),
            ('case','seed',2),('case','role','candidate'),('manifest','task','foreign'),
            ('manifest','native_validation',{'mode':'body'}),('manifest','case_id','foreign'),
            ('manifest','model','gpt-6-astra'),('manifest','control_model_calls',1),
            ('manifest','runtime_protocol','robodojo-native-v1'),('report','case_id','foreign'),
            ('report','task','foreign'),('report','mode','body'),('report','role','model_run'),
            ('report','control_model_calls',1)]
        for document,key,value in changes:
            with self.subTest(document=document,key=key):
                original=deepcopy(getattr(self,document))
                getattr(self,document)[key]=value
                self.save()
                result=load_effective_summary(self.run)
                self.assertEqual(result['status'],'completed')
                self.assertNotIn('validation_reconciliation',result)
                setattr(self,document,original)

    def test_model_runs_and_other_environments_are_unchanged(self):
        for environment,role,spec in (('robodojo','validation',{'mode':'gripper'}),
                ('robocoliseum','candidate',None)):
            with self.subTest(environment=environment,role=role):
                self.summary['environment']=environment
                self.case.update(role=role,native_validation=spec)
                self.save()
                result=load_effective_summary(self.run)
                self.assertEqual(result['status'],'completed')
                self.assertNotIn('validation_status',result)

    def test_legacy_error_report_without_mode_is_bound_by_policy_manifest(self):
        self.report={"status":"failed","error":{"type":"ValueError","message":"g2_waist_target_out_of_limits"},
                     'model_calls':0,'control_model_calls':0,'model_call_scope':'controller_only'}
        self.save()
        result=load_effective_summary(self.run)
        self.assertEqual(result['validation_status'],'failed')
        self.assertEqual(result['native_validation']['error'],self.report['error'])

    def test_catalog_and_task_review_refresh_when_only_acceptance_changes(self):
        self.report.update(status='checks_completed',checks={'sensors':{'status':'unverified'}})
        self.summary['cleanup']['policy']['exit_code']=0
        self.save()
        catalog=Catalog(self.root)
        catalog.scan()
        entry=next(iter(catalog.entries.values()))
        self.assertEqual(entry['item']['status'],'completed')
        self.assertEqual(entry['item']['summary']['validation_status'],'checks_completed')
        review=TaskReviewService(self.root/'missing-task-source')
        first=review.get(entry)
        self.assertEqual(first['result']['validation_status'],'checks_completed')
        self.assertEqual(first['result']['native_validation']['checks']['sensors']['status'],'unverified')
        original_summary=(self.run/'summary.json').read_bytes()
        original_mtime=(self.run/'summary.json').stat().st_mtime_ns
        self.report.update(status='failed',checks={'gripper':{'status':'failed'}})
        atomic_json(self.run/'policy/acceptance.json',self.report)
        second=review.get(entry)  # Even a cached catalog entry must read new evidence.
        self.assertEqual(second['result']['validation_status'],'failed')
        self.assertEqual(second['result']['normalized_score'],0.)
        self.assertTrue(catalog.scan())
        item=next(iter(catalog.entries.values()))['item']
        self.assertEqual(item['status'],'failed')  # Old runtime.json still says completed.
        self.assertEqual(item['summary']['validation_status'],'failed')
        self.assertEqual((self.run/'summary.json').read_bytes(),original_summary)
        self.assertEqual((self.run/'summary.json').stat().st_mtime_ns,original_mtime)

    def test_symlinked_policy_evidence_is_never_used(self):
        policy=self.run/'policy'
        target=self.root/'foreign-policy'
        policy.rename(target)
        policy.symlink_to(target,target_is_directory=True)
        result=load_effective_summary(self.run)
        self.assertEqual(result['status'],'completed')
        self.assertNotIn('validation_reconciliation',result)

    def test_loopback_library_exposes_validation_failure_without_changing_official_zero(self):
        before=self.bytes_and_times()
        async def check():
            library=Library(self.root,task_source_root=self.root/'missing-task-source',scan_interval=60)
            async with TestClient(TestServer(library.app())) as client:
                response=await client.get('/v1/experiments')
                self.assertEqual(response.status,200)
                item=(await response.json())['experiments'][0]
                self.assertEqual(item['status'],'failed')
                self.assertEqual(item['summary']['normalized_score'],0.)
                self.assertEqual(item['summary']['validation_status'],'failed')
                detail=await (await client.get('/v1/experiments/'+item['id'])).json()
                result=detail['task_review']['result']
                self.assertEqual(result['validation_status'],'failed')
                self.assertEqual(result['normalized_score'],0.)
                self.assertFalse(result['task_success'])
                self.assertEqual(result['control_model_calls'],0)
        asyncio.run(check())
        self.assertEqual(self.bytes_and_times(),before)

    def test_group_summary_keeps_acceptance_role_separate_from_score(self):
        summary=load_effective_summary(self.run)
        public=group_summary({'cases':[{'case_key':'fixture','run':{'summary':summary}}]})
        value=public['cases'][0]['run']['summary']
        self.assertEqual(value['validation_status'],'failed')
        self.assertEqual(value['normalized_score'],0.)
        self.assertEqual(value['execution_role'],'native_interface_validation')
        self.assertEqual(value['control_model_calls'],0)


if __name__=='__main__':
    unittest.main()
