"""Freeze and score the six accepted P4 terminal states on one independent roster."""

from fractions import Fraction
from math import fsum
from pathlib import Path

import torch

from model.research_config import canonical_json
from research_runtime import external_directory, hash_file, require_frozen_code, tensor_hash
from transfer import p4_coverage_batch as batch, p4_frozen_diagnostics as diagnostics
from transfer import p4_front_bn as bn, p4_front_bn_window as independent
from transfer import p4_full_budget_audit as audit, p4_full_budget_campaign as campaign
from transfer import p4_full_budget_registration as registration, p4_runtime_device as device
from transfer import p4_three_arm_contract as contract
from transfer.development_bank import _atomic_new
from transfer.g2_contract import read_pinned
from transfer.g3_training import state_hash


FREEZE = 'wp05_front_domainbn_confirmation_freeze_v1'
SCORE = 'wp05_front_domainbn_confirmation_result_v1'
TERMINAL = 120


def pin(path, checksum):
    return {'path': str(Path(path).resolve()), 'sha256': checksum}


def write(path, result):
    _atomic_new(path, (canonical_json(result) + '\n').encode('utf-8'))
    return path


def accepted_matrix(scope_pin, execution, acceptance_pin, code):
    scope_path = independent.pinned(scope_pin)
    sha = scope_pin['sha256']
    scope, reg = registration.load(scope_path, sha, code)
    fit = scope.get('fit', {})
    device.require(fit.get('variant') in bn.VARIANTS and scope['budget']['steps'] == TERMINAL
                   and scope['budget']['validation_steps'] == [30, 60, 90, TERMINAL],
                   'Independent confirmation requires the registered 120-step DomainBN matrix')
    contract.registered_for_dispatch(scope, execution)
    accepted_path = independent.pinned(acceptance_pin)
    device.require(accepted_path == execution / 'acceptance.json', 'Acceptance lies outside the registered execution')
    receipt = read_pinned(accepted_path, acceptance_pin['sha256'])
    cases = scope['cases']
    device.require(receipt['status'] == 'passed' and receipt['scope_sha256'] == sha
                   and receipt['producer_commit'] == code['commit'] and receipt['fit_variant'] == fit['variant']
                   and receipt['cases'] == 6 and receipt['pairs'] == 3 and receipt['optimizer_updates'] == 720
                   and receipt['audit_optimizer_updates'] == 0
                   and receipt['raw_gt_loaded'] is receipt['query_accessed'] is False
                   and [(row['model_seed'], row['front_bn']) for row in cases]
                   == [(seed, mode) for seed in contract.SEEDS for mode in bn.MODES],
                   'Independent freeze requires the complete accepted six-case matrix')
    pins = {**receipt['protected_files'], str(accepted_path): acceptance_pin['sha256']}
    expected = {str(campaign.bound_folder(execution, case) / 'audit.json') for case in cases}
    device.require(set(receipt['case_audits']) == expected and all(
        pins.get(path) == checksum for path, checksum in receipt['case_audits'].items()),
        'Independent freeze requires all six exact case audits')
    batch.check_pins(pins)
    rows, states = [], []
    for case in cases:
        folder = campaign.bound_folder(execution, case)
        report = campaign.accepted(folder, scope, case, sha)
        device.require(all(pins.get(name) == checksum for name, checksum in report['artifact_pins'].items()),
                       'Accepted case files differ from the matrix pins')
        state, result, _, _ = audit.train_state(folder, scope, reg, case, sha, report['numeric'])
        latest = diagnostics.model_tensor_hash(state['model'])
        device.require(state['cursor'] == TERMINAL and latest == report['state_sha256']['last']
                       and [event['step'] for event in state['history']] == [30, 60, 90, TERMINAL],
                       'Expected the actual accepted step-120 state')
        rows.append({'case': case['id'], 'seed': case['model_seed'], 'policy': case['front_bn'],
                     'step': TERMINAL, 'selected_step': state['best']['step'], 'model_sha256': latest,
                     'state_sha256': result['state_sha256']})
        states.append(state['model'])
    batch.check_pins(pins)
    return scope, reg, rows, states, pins


def freeze(scope_pin, execution, acceptance_pin, window_pin, out, code):
    execution = Path(execution).resolve(strict=True)
    out = external_directory(out)
    device.require(out != execution and not out.is_relative_to(execution),
                   'Independent freeze must use its own output directory')
    with device.lease(execution / '.coordinator.lock'):
        scope, reg, cases, _, pins = accepted_matrix(scope_pin, execution, acceptance_pin, code)
        manifest, _, _, footprint = independent.window(window_pin, scope, reg)
        batch.check_pins({**pins, str(independent.pinned(window_pin)): window_pin['sha256'],
                          str(independent.pinned(manifest['history'])): manifest['history']['sha256']})
        for block in manifest['blocks']:
            crop = block['crop']
            device.require(hash_file(independent.pinned(crop)) == crop['sha256'], 'Independent crop pin differs')
        require_frozen_code(code)
        out.mkdir(parents=True, exist_ok=False)
        return write(out / 'freeze.json', {'schema': FREEZE, 'commit': code['commit'], 'source_hash': code['source_hash'],
            'synthetic': scope['synthetic'], 'scope': scope_pin, 'acceptance': acceptance_pin,
            'execution': str(execution), 'window': window_pin, 'footprint': footprint, 'cases': cases,
            'endpoint': TERMINAL, 'views': list(independent.VIEWS), 'labels_opened': False,
            'optimizer_updates': 0, 'numeric_protocol': device.CPU})


def comparison(rows):
    pairs = {(row['seed'], row['policy']): row['views'][independent.VIEWS[0]]['heads']['fused'] for row in rows}
    limits = contract.FRONT_BN_PROTECTION
    nll, oa, recalls = [], [], {str(c): [] for c in limits['focal_classes']}
    for seed in contract.SEEDS:
        control, treatment = (pairs[seed, arm] for arm in bn.MODES)
        nll.append(treatment['nll'] - control['nll'])
        matrices = (control['confusion'], treatment['confusion'])
        baseline, candidate = (Fraction(sum(row[i] for i, row in enumerate(cm)), sum(map(sum, cm)))
                               for cm in matrices)
        oa.append(candidate - baseline)
        for name, values in recalls.items():
            index = int(name) - 1
            baseline, candidate = (Fraction(cm[index][index], sum(cm[index])) for cm in matrices)
            values.append(candidate - baseline)
    mean_nll = fsum(nll) / len(nll)
    improves = sum(delta < 0 for delta in nll)
    oa_mean = 100 * sum(oa) / len(oa)
    recall_mean = {name: 100 * sum(vals) / len(vals) for name, vals in recalls.items()}
    checks = {'mean_nll_improved': mean_nll < 0, 'minimum_improved_seeds': improves >= limits['minimum_positive_seeds'],
              'oa_protected': oa_mean >= -limits['max_oa_drop_pp'],
              'focal_recalls_protected': all(val >= -limits['max_focal_recall_drop_pp'] for val in recall_mean.values())}
    return {'seeds': list(contract.SEEDS), 'nll_delta': nll, 'mean_nll_delta': mean_nll, 'improved_seeds': improves,
            'oa_delta_pp': [100 * float(val) for val in oa], 'mean_oa_delta_pp': float(oa_mean),
            'focal_recall_delta_pp': {name: [100 * float(val) for val in vals] for name, vals in recalls.items()},
            'mean_focal_recall_delta_pp': {name: float(val) for name, val in recall_mean.items()},
            'checks': checks, 'passed': all(checks.values())}


def score(freeze_pin, labels_pin, code):
    freeze_path = independent.pinned(freeze_pin)
    frozen = read_pinned(freeze_path, freeze_pin['sha256'])
    device.require(frozen['schema'] == FREEZE and (frozen['commit'], frozen['source_hash'])
                   == (code['commit'], code['source_hash']) and frozen['endpoint'] == TERMINAL
                   and frozen['views'] == list(independent.VIEWS) and frozen['labels_opened'] is False
                   and frozen['optimizer_updates'] == 0 and frozen['numeric_protocol'] == device.CPU,
                   'Expected the authentic untouched step-120 freeze')
    execution = Path(frozen['execution']).resolve(strict=True)
    destination = freeze_path.parent / 'score.json'
    with device.lease(execution / '.coordinator.lock'):
        scope, reg, cases, states, pins = accepted_matrix(frozen['scope'], execution, frozen['acceptance'], code)
        manifest, scene, conditions, footprint = independent.window(frozen['window'], scope, reg)
        device.require(frozen['cases'] == cases and frozen['footprint'] == footprint
                       and frozen['synthetic'] is scope['synthetic'], 'Frozen matrix, endpoint or window changed')
        label_path = independent.pinned(labels_pin)
        device.require(labels_pin['sha256'] == manifest['labels_sha256'] and str(label_path) not in pins,
                       'Independent label file must have its own approved release')
        device.require(not destination.exists(), 'This freeze has already been scored')
        evidence = {**pins, str(freeze_path): freeze_pin['sha256'], frozen['window']['path']: frozen['window']['sha256'],
                    manifest['history']['path']: manifest['history']['sha256'],
                    **{block['crop']['path']: block['crop']['sha256'] for block in manifest['blocks']}}
        batch.check_pins(evidence)
        require_frozen_code(code)
        views, order, truth, population = independent.observations(manifest, scene, conditions, labels_pin)
        batch.check_pins({**evidence, str(label_path): labels_pin['sha256']})
        rows = []
        with device.arithmetic(device.CPU), torch.random.fork_rng(devices=[]):
            for registered, case, state in zip(scope['cases'], cases, states, strict=True):
                model, initial = registration.initialize_case(reg, registered)
                device.require(initial == registered['initialization'], 'Frozen model initialization differs')
                model.load_state_dict(state, strict=True)
                model.eval()
                model.backbone.adapter.cache_attention = False
                model.backbone.adapter.clear_attention_cache()
                device.require(state_hash(model) == case['model_sha256'], 'Model does not match the step-120 freeze')
                scored = {}
                for name in independent.VIEWS:
                    values, graphs = diagnostics.forward_rows(model, scene, views[name], 'none', require_local_graph=True)
                    ordered = {head: value[order] for head, value in values.items()}
                    scored[name] = {'heads': {head: diagnostics.score(value, truth) for head, value in ordered.items()},
                        'ordered_score_sha256': {head: tensor_hash(value) for head, value in ordered.items()},
                        'graphs': graphs}
                device.require(state_hash(model) == case['model_sha256'], 'Independent forwards changed weights or buffers')
                rows.append({**case, 'views': scored})
        primary = comparison(rows)
        batch.check_pins({**evidence, str(label_path): labels_pin['sha256']})
        require_frozen_code(code)
        return write(destination, {'schema': SCORE, 'commit': code['commit'], 'freeze_sha256': freeze_pin['sha256'],
            'synthetic': frozen['synthetic'], 'endpoint': TERMINAL, 'primary_view': independent.VIEWS[0],
            'supplemental_views': list(independent.VIEWS[1:]), 'population': population, 'footprint': footprint,
            'cases': rows, 'primary': primary, 'hypothesis_supported': None if frozen['synthetic'] else primary['passed'],
            'raw_gt_loaded': False, 'query_accessed': False, 'optimizer_updates': 0, 'numeric_protocol': device.CPU})
