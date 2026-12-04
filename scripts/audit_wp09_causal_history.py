"""Verify the original PaviaU predictions from their committed predecessor states."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from evaluate_tta import HEADS, _Session
from evaluation.frozen_training_stages import json_pin, require
from evaluation.wp09_stream_review import HISTORY, _drift
from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code
from transfer import online_tta_run as tta
from transfer.online_tta_stream import StreamRegistration


def frozen_checkpoint(reg, root, event, session):
    cursor = event['cursor']
    state = tta.load_checkpoint(root / f'frame-{cursor:06d}' / 'checkpoint.pt', event['checkpoint'])
    require(state['registration'] == reg.pin['sha256'] and state['cursor'] == cursor
            and state['frame'] == event['frame'] and tta._rng_hash(state['rng']) == event['rng']
            and digest(state['optimizer']) == event['optimizer'],
            'Archived checkpoint, RNG, or optimizer is foreign to its event')
    tta.restore(session, state)
    require(digest(session.state()) == event['after'], 'Archived post-frame tensor state differs')


def audit_case(reg, full, history, accepted, baseline):
    events, tip = tta.committed_history(reg, full, complete=True)
    split, split_tip = tta.committed_history(reg, history, complete=True)
    require(events == split and tip == split_tip == accepted['full']['tip'] == accepted['split']['tip']
            and accepted['complete_zero'] and len(events) == accepted['identical_events'],
            'Full and split histories differ from independent historical acceptance')
    require(reg.value['runtime'] == tta.runtime_identity(), 'Historical CPU numerical runtime changed')
    source = reg.source_model()
    depth = 0
    with tta.isolated_rng(reg.settings['seed']):
        session = tta.new_session(reg, source)
        reset_digest = digest(session.state())
        for i, event in enumerate(events):
            if event['reset']:
                session = tta.new_session(reg, source)
                depth = 0
                require(event['before'] == reset_digest, 'Reset did not load the frozen initial tensor state')
            require(digest(session.state()) == event['before'], 'Wrong pre-prediction state')
            frame = event['frame']
            inputs = reg.observation(frame['observation'])
            probs = tta.predict(session, inputs, len(reg.value['class_ids']))
            saved = tta.read_predictions(full / f"frame-{event['cursor']:06d}" / 'prediction.npz')
            require(reg.fingerprints(probs) == reg.fingerprints(saved) == event['predictions']['heads'],
                    'Prediction does not match its committed pre-update state')
            frozen_event = baseline[i]
            expected = (frozen_event['frame'], frozen_event['observation_sha256'])
            require(expected == (frame, event['observation_sha256']), 'The paired frozen frame changed')
            cold = reg.provenance['baseline_hashes'][frame['observation']]
            if event['reset']:
                require(reg.fingerprints(probs) == cold, 'True reset did not reproduce the authenticated cold start')
            drift = _drift(probs, frozen_event['probabilities'])
            yield depth, event, drift
            frozen_checkpoint(reg, full, event, session)
            depth += event['counts']['optimizer_updates'] + event['counts']['statistics_updates']


def review(root):
    links = {
        'campaign': 'wp09-online-tta-preparation01/registration/campaign.json',
        'execution': 'wp09-online-tta-real01/execution.json',
        'audit': 'wp09-online-tta-real01/audit/audit.json',
    }
    campaign, execution, audit = (json_pin(root, dict(path=str(root/value), sha256=HISTORY[key]))
                                 for key,value in links.items())
    require(execution['campaign_sha256'] == audit['campaign_sha256'] == HISTORY['campaign']
            and audit['execution_sha256'] == HISTORY['execution']
            and audit['status'] == 'passed_known_scene_online_tta_custody'
            and execution['actual'] == campaign['budget'] and audit['query'] == audit['raw_gt'] == 0
            and audit['independent_optimizer_updates'] == audit['independent_statistics_updates'] == 0,
            'Unexpected historical stream authorization')
    registered = campaign['registrations']
    require(set(registered) == set(audit['cases']) == set(execution['combinations']) and len(registered) == 24,
            'Historical run roster differs')
    directory = root / 'wp09-online-tta-real01'
    rows, total, frozen_cache = {}, Counter(), {}
    for name, pin in registered.items():
        reg = StreamRegistration(pin)
        mode, order, reset = reg.settings['mode'], reg.value['order'], reg.settings['reset']
        require(reg.provenance['kind'] == 'e4b_pavia_development' and reg.value['commit'] == campaign['commit']
                and reg.value['provenance'] == campaign['provenance'] and reg.frames == campaign['orders'][order],
                'Unadmitted source or recorded order')
        key = f'{order}-frozen-{reset}'
        if key not in frozen_cache:
            frozen = StreamRegistration(registered[key])
            full = directory / f'{key}-full'
            events, _ = tta.committed_history(frozen, full, complete=True)
            frozen_cache[key] = [dict(event, probabilities=tta.read_predictions(
                full / f"frame-{event['cursor']:06d}" / 'prediction.npz')) for event in events]
        by_depth, resets = defaultdict(dict), 0
        for depth, event, drift in audit_case(reg, directory/f'{name}-full', directory/f'{name}-split',
                                              audit['cases'][name], frozen_cache[key]):
            total.update(event['counts'])
            resets += event['reset']
            groups = by_depth[depth]
            for head in HEADS:
                value = groups.setdefault(head, dict(events=0, decision_changes=0, max_abs_probability=0., max_tv=0.))
                value['events'] += 1
                value['decision_changes'] += drift[head]['decision_changes']
                value['max_abs_probability'] = max(value['max_abs_probability'], drift[head]['max_abs_probability'])
                value['max_tv'] = max(value['max_tv'], drift[head]['mean_total_variation'])
        rows[f'{mode}/{reset}/{order}'] = dict(resets=resets, by_prior_updates=by_depth)
    expected = {'predictions': 144, 'optimizer_updates': 72, 'statistics_updates': 36}
    require(total == expected, 'Unexpected one-path committed counters')
    return dict(runs=rows, archived_full_counts=dict(total), archived_full_plus_split={k:2*v for k,v in total.items()},
                replay_predictions=total['predictions'], new_optimizer_updates=0, new_statistics_updates=0,
                label_reads=0, query_reads=0, execution_commit=campaign['commit'], real_scope='single_scene')


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--expected-commit', required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code['commit'] == args.expected_commit, 'Unexpected consumer source')
    root = args.runs.resolve(strict=True)
    raw = root.parent / 'datasets'

    def deny(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(raw) or path.is_relative_to(root) and any(
                    part in path.name.lower() for part in ('label', 'truth', 'query', 'raw_gt')):
                raise AssertionError('Protected role opened')

    sys.addaudithook(deny)
    with patch.object(_Session, 'adapt', side_effect=AssertionError('Historical replay must not adapt')), \
            patch.object(torch.optim.SGD, 'step', side_effect=AssertionError('Historical replay must not update')):
        value = review(root)
    print(json.dumps(dict(commit=code['commit'], seconds=perf_counter()-start, **value), sort_keys=True))


if __name__ == '__main__':
    main()
