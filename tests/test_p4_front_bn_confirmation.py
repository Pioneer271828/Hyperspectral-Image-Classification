"""Exercise the complete independent confirmation with synthetic released crops."""

from math import fsum
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.io import loadmat

from loadData.dataset_registry import DATASETS
from research_runtime import code_snapshot, hash_file, write_json
from test_p4_three_arm_fit import fitting_schema, isolated_worker, setup
from transfer import p4_front_bn as bn, p4_front_bn_confirmation as confirm, p4_front_bn_window as window
from transfer import p4_full_budget_audit as audit, p4_full_budget_campaign as campaign
from transfer import p4_full_budget_registration as registration, p4_runtime_device as device, p4_spatial


def link(path):
    return confirm.pin(path, hash_file(path))


def published_window(root, reg):
    root.mkdir()
    plan = campaign.read(Path(reg['plan']))
    geometry = campaign.read(Path(reg['development']))
    unused = [r['box'] for r in geometry['roles'] if r['role'] == 'unused']
    assert len(unused) == 2
    history = root / 'history.json'
    write_json(history, {'schema': window.HISTORY, 'scene': 'whu-honghu', 'inventory_complete': True,
                         'parent_plan_hash': plan['plan_hash'], 'footprints': {use: [] for use in window.USES}})
    blocks, pixels = [], []
    source_variable = DATASETS['whu-honghu'][1]
    cube = loadmat(reg['image'], variable_names=[source_variable])[source_variable]
    for i, box in enumerate(reversed(unused)):
        y0, y1, x0, x1 = box
        path = root / f'block-{i}.npy'
        np.save(path, np.asarray(cube[y0:y1, x0:x1], dtype=np.float32))
        blocks.append({'role': 'independent_development', 'parent_box': box, 'box': box, 'crop': link(path)})
        yy, xx = np.mgrid[y0:y1, x0:x1]
        pixels.extend((yy * plan['shape'][1] + xx).ravel()[:550].tolist())
    labels = {'schema': window.LABELS, 'scene': 'whu-honghu', 'role': 'independent_development',
              'pixels': sorted(pixels), 'classes': np.tile(np.arange(1, 23), 50).tolist()}
    labels_path = root / 'labels.json'
    write_json(labels_path, labels)
    manifest = {'schema': window.SCHEMA, 'scene': 'whu-honghu', 'synthetic': True, 'assessment_step': 120,
                'role': labels['role'], 'shape': plan['shape'], 'parent_plan_hash': plan['plan_hash'],
                'training_roles_hash': geometry['development_roles_hash'], 'minimum_gap': plan['gap'],
                'history': link(history), 'labels_sha256': hash_file(labels_path), 'blocks': blocks,
                'source_image_sha256': reg['pins'][reg['image']],
                'band_axis_sha256': reg['coverage']['source_metadata_sha256']}
    manifest_path = root / 'manifest.json'
    write_json(manifest_path, manifest)
    return manifest_path, labels_path


def independently_count(values, truth, primary):
    probabilities = values.numpy().astype('float64')
    predicted = np.argmax(probabilities, axis=1)
    labels = np.asarray(truth) - 1
    counts = np.zeros((22, 22), dtype=np.int64)
    np.add.at(counts, (labels, predicted), 1)
    expected = primary(values, truth)
    nll = -fsum(np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-8))) / len(labels)
    assert expected['confusion'] == counts.tolist() and expected['oa'] == np.trace(counts) / len(labels)
    assert expected['recall'] == (np.diag(counts) / counts.sum(axis=1)).tolist()
    assert expected['nll'] == pytest.approx(nll, abs=1e-12, rel=0)
    return expected


def test_six_accepted_terminal_states_score_one_independent_roster(tmp_path):
    code = code_snapshot()
    with fitting_schema(22):
        scope, execution = setup(tmp_path, 22, code, 'front_bn_synthetic', shape=(96, 128))
        checked = link(scope)
        _, reg = registration.load(scope, checked['sha256'], code)
        manifest, labels = published_window(tmp_path / 'published', reg)
        labels_pin = link(labels)
        roster = link(manifest)
        unpublished = checked, execution, confirm.pin(execution / 'acceptance.json', '0' * 64), roster
        with pytest.raises(FileNotFoundError):
            confirm.freeze(*unpublished, tmp_path / 'early', code)
        assert not (tmp_path / 'early').exists()
        try:
            run = campaign.run(scope, checked['sha256'], execution, code, launcher=isolated_worker(22, direct=True))
        except RuntimeError as error:
            raise AssertionError(campaign.read(execution / 'status.json')['errors']) from error
        assert run['status'] == 'completed' and run['optimizer_updates'] == 720
        accepted = campaign.accept(scope, checked['sha256'], execution, code)
        batch = checked, execution, link(accepted)
        original = {path: hash_file(path) for path in execution.rglob('*') if path.is_file()}
        with patch.object(window, 'observations', side_effect=AssertionError('Freeze opened the roster')):
            frozen = confirm.freeze(*batch, roster, tmp_path / 'freeze', code)
        inventory = campaign.read(frozen)
        assert inventory['endpoint'] == 120 and not inventory['labels_opened']
        different = next(row for row in inventory['cases'] if row['selected_step'] != 120)
        saved = torch.load(execution / 'cases' / different['case'] / 'state.pt', weights_only=True)
        assert different['model_sha256'] == confirm.diagnostics.model_tensor_hash(saved['model'])
        assert different['model_sha256'] != confirm.diagnostics.model_tensor_hash(saved['best']['model'])

        for wrong in (30, 119):
            bad = tmp_path / f'wrong-step-{wrong}.json'
            write_json(bad, {**inventory, 'cases': [{**inventory['cases'][0], 'step': wrong}, *inventory['cases'][1:]]})
            with patch.object(window, 'observations', side_effect=AssertionError('Opened a rejected roster')):
                with pytest.raises(ValueError, match='endpoint or window changed'):
                    confirm.score(link(bad), labels_pin, code)
        with patch.object(window, 'observations', side_effect=AssertionError('Opened a rejected roster')):
            bad = tmp_path / 'short.json'
            write_json(bad, {**inventory, 'cases': inventory['cases'][:-1]})
            with pytest.raises(ValueError, match='endpoint or window changed'):
                confirm.score(link(bad), labels_pin, code)
        damaged = campaign.read(accepted)
        damaged['case_audits'].pop(next(iter(damaged['case_audits'])))
        incomplete = tmp_path / 'not-accepted'
        with patch.object(confirm, 'read_pinned', side_effect=lambda path, sha: damaged
                   if path == accepted else window.read_pinned(path, sha)):
            with pytest.raises(ValueError, match='six exact case audits'):
                confirm.freeze(*batch, roster, incomplete, code)
        assert not incomplete.exists()

        manifest_record = campaign.read(manifest)
        sealed = next(tile['box'] for tile in campaign.read(Path(reg['plan']))['tiles'] if tile['partition'] == 'test')
        for name, edit, reason in (
                ('mixed', lambda body: body['blocks'][0].update(role='devval'), 'cannot mix'),
                ('exposed', lambda body: body['blocks'][0].update(parent_box=sealed, box=sealed),
                 'protected spatial footprint'),
                ('source', lambda body: body.update(source_image_sha256='0' * 64), 'development role and buffer')):
            changed = tmp_path / f'{name}.json'
            modified = campaign.read(manifest)
            edit(modified)
            write_json(changed, modified)
            with pytest.raises(ValueError, match=reason):
                confirm.freeze(*batch, link(changed), tmp_path / name, code)
            assert not (tmp_path / name).exists()

        for field, values, reason in (
                ('classes', [1] * 1100, 'at least 50 points'),
                ('role', 'devval', 'independent development role')):
            changed = tmp_path / f'bad-{field}.json'
            write_json(changed, {**campaign.read(labels), field: values})
            bad_manifest = tmp_path / f'bad-manifest-{field}.json'
            write_json(bad_manifest, {**manifest_record, 'labels_sha256': hash_file(changed)})
            freeze_bad = confirm.freeze(*batch, link(bad_manifest), tmp_path / f'freeze-{field}', code)
            with pytest.raises(ValueError, match=reason):
                confirm.score(link(freeze_bad), link(changed), code)
            assert not (freeze_bad.parent / 'score.json').exists()

        metric = confirm.diagnostics.score
        with patch.object(confirm.diagnostics, 'score', side_effect=lambda values, truth: independently_count(values, truth, metric)) as reviewed:
            score = confirm.score(link(frozen), labels_pin, code)
        assert reviewed.call_count == 6 * 6 * 3
        result = campaign.read(score)
        assert result['population']['count'] == 1100 and result['population']['per_class'] == [50] * 22
        assert result['hypothesis_supported'] is None and result['optimizer_updates'] == 0
        assert [case['step'] for case in result['cases']] == [120] * 6
        assert all(len(v['graphs']) == 2 and set(v['heads']) == {'fused', 'graph', 'cnn'}
                   for row in result['cases'] for v in row['views'].values())
        assert all(row['views'].keys() == set(window.VIEWS) for row in result['cases'])
        assert (result['primary_view'], result['supplemental_views']) == (window.VIEWS[0], list(window.VIEWS[1:]))
        with pytest.raises(ValueError, match='already been scored'):
            confirm.score(link(frozen), labels_pin, code)
        replay = confirm.freeze(*batch, roster, tmp_path / 'replay', code)
        assert campaign.read(confirm.score(link(replay), labels_pin, code)) == result
        assert original == {path: hash_file(path) for path in original}
    if output := os.environ.get('WP05_FRONT_BN_CONFIRMATION_EVIDENCE'):
        write_json(Path(output), result)


def test_paired_protection_requires_mean_nll_two_directions_and_focal_guards():
    def sample(outcome):
        rows = []
        for seed in (64, 512, 2048):
            for arm in bn.MODES:
                cm = np.eye(22, dtype=int) * 50
                nll = 1.0
                if arm == bn.FROZEN:
                    nll, lost = outcome[seed]
                    cm[14, 14] -= lost
                    cm[14, 0] += lost
                    cm[0, 0] += lost
                value = {'nll': nll, 'confusion': cm.tolist()}
                rows.append({'seed': seed, 'policy': arm, 'views': {window.VIEWS[0]: {'heads': {'fused': value}}}})
        return confirm.comparison(rows)

    assert sample({64: (.6, 0), 512: (.9, 0), 2048: (1.1, 0)})['passed']
    assert not sample({64: (.5, 0), 512: (1.1, 0), 2048: (1.1, 0)})['checks']['minimum_improved_seeds']
    assert not sample({64: (.6, 0), 512: (.9, 0), 2048: (2.0, 0)})['checks']['mean_nll_improved']
    assert not sample({64: (.6, 4), 512: (.9, 2), 2048: (1.1, 0)})['checks']['focal_recalls_protected']


@pytest.mark.skipif(not os.environ.get('WP05_FRONT_BN_INCREMENTAL_GPU'), reason='separate synthetic CUDA qualification')
def test_synthetic_cuda_incremental_front_bn_switch_resume(tmp_path):
    gpu = os.environ['WP05_FRONT_BN_INCREMENTAL_GPU']
    code = code_snapshot()
    initial = device.snapshot(gpu)
    try:
        device.gate(gpu)
    except device.ResourceUnavailable as error:
        legacy = {'status': 'waiting_for_resources', 'free_mib': initial['free_mib'], 'utilization': initial['utilization']}
        print(f'Original dispatcher: {error}')
    else:
        legacy = {'status': 'eligible', 'free_mib': initial['free_mib'], 'utilization': initial['utilization']}
    assert initial['free_mib'] >= 2048, 'Synthetic GPU run needs headroom for the 512 MiB allocator cap and CUDA context'
    with fitting_schema(22):
        scope, execution = setup(tmp_path, 22, code, 'front_bn_synthetic')
        sha = hash_file(scope)
        frozen, reg = registration.load(scope, sha, code)
        assert frozen['synthetic'] is True and frozen['protocol'] == device.CPU and not execution.exists()
        with device.arithmetic(device.CUDA_FP64_WEIGHT, gpu, enforce_resource_thresholds=False) as numeric:
            torch.cuda.set_per_process_memory_fraction(512 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
            cases = [{**case, 'physical_uuid': gpu, 'protocol': device.CUDA_FP64_WEIGHT} for case in frozen['cases'][:2]]
            schedules = [(cases[0], 'running', [32]), (cases[1], 'split', [29, 30, 31, 32]),
                         (cases[1], 'full', [32])]
            reports, states = {}, {}
            for case, name, stops in schedules:
                runtime = audit.runtime_contract(sha, case, numeric)
                folder = tmp_path / name
                updates, cursor = [], 0
                for stop in stops:
                    got = p4_spatial.run_case(reg, case['index'], folder, stop, code, coverage_arm='none', runtime=runtime)
                    assert (got['cursor'], got['updates_this_call']) == (stop, stop - cursor)
                    updates.append(got['updates_this_call'])
                    cursor = stop
                states[name] = torch.load(folder / 'state.pt', weights_only=True)
                reports[name] = updates
            control, split, full = (states[name] for name in ('running', 'split', 'full'))
            assert split['fingerprints'] == full['fingerprints']
            assert split['trace'][:30] == control['trace'][:30]
            for i in (30, 31):
                assert split['trace'][i]['front_bn'] == {'frozen': True, 'buffers': split['trace'][29]['front_bn']['buffers']}
                assert all(b['count'] == i + 1 for b in control['trace'][i]['front_bn']['buffers'].values())
            report = {'status': 'passed', 'synthetic': True, 'commit': code['commit'], 'optimizer_updates': 96,
                      'math_protocol': numeric['protocol'], 'allocator_cap_mib': 512, 'original_gate': legacy,
                      'max_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'max_reserved_bytes': torch.cuda.max_memory_reserved(), 'updates_by_path': reports,
                      'fingerprints': split['fingerprints'], 'post_switch_steps_verified': [31, 32]}
    if output := os.environ.get('WP05_FRONT_BN_CUDA_EVIDENCE'):
        write_json(Path(output), report)
