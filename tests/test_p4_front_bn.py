"""Qualify the registered front-end DomainBN policy against synthetic inputs."""
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from model.research_config import digest
from research_runtime import code_snapshot, hash_file, write_json
from test_p4_three_arm_fit import fitting_schema, isolated_worker, setup
from train_spatial import SpatialConfig
from transfer import p4_front_bn as bn
from transfer import p4_full_budget_audit as audit
from transfer import p4_full_budget_campaign as campaign
from transfer import p4_full_budget_registration as registration
from transfer import p4_runtime_device as device
from transfer import p4_spatial, p4_three_arm_contract as contract, p4_three_arm_review as review
from transfer import p4_update_evidence as updates
from transfer.g3_training import _optimizer, _update


def load_state(folder):
    return torch.load(folder / 'state.pt', map_location='cpu', weights_only=True)


def adam_steps(state, index):
    return int(state['optimizer']['state'][index]['step'])


def test_registered_front_bn_matrix(tmp_path):
    code = code_snapshot()
    with fitting_schema(22):
        scope, execution = setup(tmp_path, 22, code, 'front_bn_synthetic')
        sha = hash_file(scope)
        advance = isolated_worker(22, direct=True)
        boundaries = {}

        def observe(command, logs, case, operation, locks):
            result = advance(command, logs, case, operation, locks)
            if operation == 'advance' and int(command[-1]) in (29, 30, 31):
                state = load_state(campaign.bound_folder(execution, case))
                boundaries[case['model_seed'], case['front_bn'], state['cursor']] = state['fingerprints']
            return result

        try:
            run = campaign.run(scope, sha, execution, code, launcher=observe)
        except RuntimeError as error:
            raise AssertionError(campaign.read(execution / 'status.json')['errors']) from error
        assert run['status'] == 'completed' and run['optimizer_updates'] == 720
        accepted = campaign.accept(scope, sha, execution, code)
        path = review.review(scope, sha, execution, accepted, hash_file(accepted), tmp_path / 'review', code)
        evidence = campaign.read(path)
        assert evidence['fixed_endpoint_step'] == 120 and evidence['independent_confirmation'] is None
        assert evidence['hypothesis_supported'] is None and evidence['verified_training_updates'] == 720
        assert evidence['optimizer_updates'] == 0 and len(evidence['development_comparisons']) == 9
        assert evidence['primary_conditions'] == ['training_stride']
        assert evidence['protection']['focal_classes'] == [15, 21, 22]
        assert all(len(row['recall_delta_pp']) == 22 for row in evidence['development_comparisons'])
        assert evidence['raw_gt_loaded'] is evidence['query_accessed'] is False

        def unexpected_dispatch(*args):
            raise AssertionError('Completed reentry dispatched a worker')

        before = {file: hash_file(file) for file in execution.rglob('*') if file.is_file()}
        reentry = campaign.run(scope, sha, execution, code, resume=True, launcher=unexpected_dispatch)
        assert reentry['optimizer_updates_this_invocation'] == 0
        assert before == {file: hash_file(file) for file in before}

        _, reg = registration.load(scope, sha, code)
        pairs = {(row['case']['model_seed'], row['case']['front_bn']): row for row in evidence['rows']}
        report = []
        for seed in contract.SEEDS:
            control, treatment = (pairs[seed, mode] for mode in bn.MODES)
            for step in (29, 30):
                assert boundaries[seed, bn.CONTROL, step] == boundaries[seed, bn.FROZEN, step]
            assert boundaries[seed, bn.CONTROL, 31]['model'] != boundaries[seed, bn.FROZEN, 31]['model']
            assert treatment['exposure'] == control['exposure']
            assert treatment['initialization'] == control['initialization']
            assert treatment['front_bn']['warmup_buffers'] == control['front_bn']['warmup_buffers']
            assert treatment['front_bn']['frozen_updates'] == 90 and control['front_bn']['frozen_updates'] == 0
            assert treatment['front_bn']['final_buffers'] == treatment['front_bn']['warmup_buffers']
            assert all(row['count'] == 120 for row in control['front_bn']['final_buffers'].values())
            targets = set(treatment['front_bn']['final_buffers'])
            assert len(targets) == 2
            reference_trace = load_state(campaign.bound_folder(execution, control['case']))['trace']
            for row in (control, treatment):
                case = row['case']
                folder = campaign.bound_folder(execution, case)
                state = load_state(folder)
                trajectory = row['fitting']['validation_trajectory']
                assert [event['step'] for event in trajectory] == [30, 60, 90, 120]
                assert min(trajectory, key=lambda event: event['heads']['fused']['nll'])['step'] == row['selected_step']
                assert [event['tile'] for event in reference_trace] == [event['tile'] for event in state['trace']]
                resumes = row['fitting']['resume']
                assert [(part['start'], part['until']) for part in resumes] == [(0, 29), (29, 30), (30, 31), (31, 120)]
                assert all(left['after'] == right['before'] for left, right in zip(resumes, resumes[1:]))
                _, calls = audit.ledger(folder, case, sha, stops=[29, 30, 31, 120])
                assert [call['new_optimizer_updates'] for call in calls] == [29, 1, 1, 89]
                timings = [timing for call in calls for timing in call['timing']['steps']]
                assert [timing['step'] for timing in timings] == list(range(1, 121))
                assert all(timing['train_peak_memory'] is None for timing in timings)
                assert row['completed_resume_updates'] == 0
                for event in trajectory:
                    assert set(event['heads']) == {'fused', 'graph', 'cnn'}
                    for head in event['heads'].values():
                        assert head['class_support'] == [5] * 22
                        assert len(head['class_correct']) == len(head['prediction_counts']) == 22
                        assert sum(head['prediction_counts']) == 110
                other_counts = {name: int(value) for name, value in state['model'].items()
                                if name.endswith('.num_batches_tracked')
                                and name.rsplit('.', 1)[0] not in targets}
                assert other_counts and set(other_counts.values()) == {120}
                names = state['parameter_audit']['layout']
                post_warmup = [bytes.fromhex(event['parameter_flags']) for event in state['trace'][30:]]
                target_affine = {}
                active_groups = set()
                for offset, parameter in enumerate(names):
                    name = parameter['name']
                    observed = updates.NONZERO | updates.CHANGED
                    count = sum((flags[offset] & observed) == observed for flags in post_warmup)
                    if name.rsplit('.', 1)[0] in targets:
                        assert count > 0 and adam_steps(state, parameter['index']) == 120
                        target_affine[name] = count
                    if count:
                        active_groups.add(parameter['category'])
                assert len(target_affine) == 4
                assert {'shared_backbone', 'learned_graph', 'target_heads'} <= active_groups
                report.append({'seed': seed, 'policy': case['front_bn'], 'updates': 120,
                               'selected_step': row['selected_step'], 'front_bn': row['front_bn'],
                               'post_warmup_affine_updates': target_affine, 'other_bn_counts': other_counts,
                               'fingerprints': state['fingerprints'],
                               'boundary_fingerprints': {str(step): boundaries[seed, case['front_bn'], step]
                                                         for step in (29, 30, 31)},
                               'resume_intervals': [[part['start'], part['until']] for part in resumes],
                               'exposure_sha256': digest(row['exposure']), 'validation_trajectory': trajectory,
                               'cost': row['fitting']['cost']})
                if case['front_bn'] == bn.FROZEN or seed == contract.SEEDS[0]:
                    continuous = tmp_path / f"continuous-{case['id']}"
                    runtime = audit.runtime_contract(sha, case, row['numeric'])
                    if case['front_bn'] == bn.CONTROL:
                        runtime['case'] = {key: value for key, value in case.items() if key != 'front_bn'}
                    with device.arithmetic(case['protocol']):
                        rerun = p4_spatial.run_case(reg, case['index'], continuous, 120, code,
                                                   coverage_arm='none', runtime=runtime)
                    assert rerun['updates_this_call'] == 120
                    full = load_state(continuous)
                    if case['front_bn'] == bn.CONTROL:
                        assert all(full['fingerprints'][key] == value for key, value in state['fingerprints'].items()
                                   if key != 'trace')
                        assert full['trace'] == [{key: value for key, value in event.items() if key != 'front_bn'}
                                                 for event in state['trace']]
                    else:
                        assert full['fingerprints'] == state['fingerprints']

    if output := os.environ.get('WP05_FRONT_BN_EVIDENCE'):
        write_json(Path(output), {'commit': code['commit'], 'registered_updates': 720,
                                   'continuous_treatment_updates': 360, 'legacy_comparison_updates': 120,
                                   'complete_reentry_updates': 0, 'rows': report})


def test_native_update_keeps_other_domain_trainable_and_uses_stored_moments(tmp_path):
    code = code_snapshot()
    with fitting_schema(22), device.arithmetic(device.CPU):
        scope, _ = setup(tmp_path, 22, code, 'front_bn_synthetic')
        _, reg = registration.load(scope, hash_file(scope), code)
        plan = campaign.read(Path(reg['plan']))
        exposure = campaign.read(Path(reg['exposure']['plan']))
        _, allowed, scene, _ = audit.prior.inputs(reg, plan, exposure)
        other = replace(scene, dataset='xuzhou')
        config = SpatialConfig(reg['config'])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(64)
            model = config.research.build_model({scene.dataset: 22, other.dataset: 22})
        optimizer = _optimizer(model, config)
        target_bn = bn.modules(model, scene.dataset)
        other_bn = bn.modules(model, other.dataset)
        assert not set(target_bn.values()) & set(other_bn.values())
        tile = allowed['train'][0]
        view = p4_spatial.p4_guarded.observation_provider(scene, allowed)(tile)
        labels = np.zeros(view.observation.global_ids.shape, dtype=np.int64)
        labels.flat[:22] = range(1, 23)
        _update(model, scene, tile, labels, config, optimizer, observation_view=view)
        warmup = bn.snapshot(target_bn)
        initial_other = bn.snapshot(other_bn)
        called = []

        def exact_eval(leaf, inputs, actual):
            with torch.no_grad():
                expected = F.batch_norm(inputs[0], leaf.running_mean, leaf.running_var, leaf.weight,
                                        leaf.bias, training=False, eps=leaf.eps)
            assert torch.equal(actual, expected) and not leaf.training
            called.append(leaf)

        hooks = [norm.register_forward_hook(exact_eval) for norm in target_bn.values()]
        try:
            _update(model, scene, tile, labels, config, optimizer, observation_view=view,
                    frozen_front_bn=target_bn.values())
        finally:
            for hook in hooks:
                hook.remove()
        assert set(called) == set(target_bn.values()) and len(called) == len(target_bn)
        assert all(norm.weight.grad.abs().sum() > 0 and norm.bias.grad.abs().sum() > 0 for norm in called)
        assert bn.snapshot(target_bn) == warmup and bn.snapshot(other_bn) == initial_other
        assert {module for module in model.modules() if not module.training} == set(target_bn.values())
        _update(model, other, tile, labels, config, optimizer, observation_view=view)
        assert bn.snapshot(target_bn) == warmup
        assert all(state['count'] == 1 for state in bn.snapshot(other_bn).values())
        assert all(module.training for module in model.modules())


def test_front_bn_real_requires_separate_execution_release(tmp_path):
    scope = {'fit': {'variant': 'front_bn_real', 'execution': str(tmp_path), 'release': None}}
    with pytest.raises(ValueError, match='preflight is read-only'):
        contract.registered_for_dispatch(scope, tmp_path)
    code = {'commit': '1' * 40, 'source_hash': '2' * 64}
    approval = tmp_path / 'execution.json'
    independent = tmp_path / 'independent.json'
    write_json(independent, {'schema': 'wp05_front_domainbn_independent_role_v1',
        'approved_for_independent_development': True, 'scene': 'whu-honghu',
        'minimum_points_per_class': 50, 'class_count': 22, 'assessment_step': 120, 'research_issue': 1,
        'window_manifest_sha256': '3' * 64})
    fields = {'schema': 'wp05_front_domainbn_execution_release_v1', 'decision': 'approved',
        'source_commit': code['commit'], 'source_hash': code['source_hash'], 'gpus': ['a', 'b'],
        'qualification_sha256': {}, 'execution': str(tmp_path), 'planned_optimizer_updates': 720,
        'freeze_after': 30, 'independent_endpoint': 120, 'reference_sha256': contract.LONG_PREFLIGHT_SHA,
        'research_issue': 1, 'independent_release': {'path': str(independent), 'sha256': hash_file(independent)}}
    write_json(approval, fields)

    def verify_release():
        pin = {'path': str(approval), 'sha256': hash_file(approval)}
        return contract.release_pins(pin, code, ['a', 'b'], {}, str(tmp_path), variant='front_bn_real')

    assert verify_release() == {str(approval): hash_file(approval), str(independent): hash_file(independent)}
    for change in ({'planned_optimizer_updates': 719}, {'freeze_after': 29},
                   {'schema': 'wp05_three_arm_execution_release_v2'}):
        write_json(approval, {**fields, **change})
        with pytest.raises(ValueError, match='Separate 720-step'):
            verify_release()


def test_front_bn_reference_requires_original_120_step_prefix(tmp_path, monkeypatch):
    sequence = [step % 3 for step in range(1500)]
    plan = tmp_path / 'old-exposure.json'
    original = tmp_path / 'old-registration.json'
    write_json(plan, {'cohorts': [{'support_seed': 2048, 'k': 5, 'tile_sequence': sequence}]})
    write_json(original, {'exposure': {'plan': str(plan)}})
    monkeypatch.setattr(contract, 'EXPECTED_SEQUENCE_SHA', digest(sequence))
    conditions = {name: {'status': 'ready', 'sampling': {'condition': name}} for name in contract.CONDITIONS}
    reg = {'coverage': {'records': {'val': conditions['training_stride']['sampling']}}}
    exposed = {'populations': {'train': 'fixed', 'val': 'fixed'}, 'first_all_classes_step': 3,
               'release_sha256': contract.EXPECTED_RELEASE_SHA, 'sequence_sha256': digest(sequence[:120])}
    role = {'support_seed': 2048, 'k': 5, 'method': 'scratch', 'model_seed': 64, 'arm': 'none',
            'initialization': {'digest': 'fixed'}}
    reference = {'registration': str(original), 'protected_files': {str(f): hash_file(f) for f in (original, plan)},
                 'exposure': {'s2048-k5': {**exposed, 'sequence_sha256': digest(sequence)}},
                 'observation_diagnostics': conditions, 'cases': [role]}
    contract.check_reference(reg, [role], {'s2048-k5': exposed}, conditions, reference, variant='front_bn_real')
    with pytest.raises(ValueError, match='original 120-step prefix'):
        contract.check_reference(reg, [role], {'s2048-k5': {**exposed, 'sequence_sha256': digest(sequence[1:121])}},
                                 conditions, reference, variant='front_bn_real')
