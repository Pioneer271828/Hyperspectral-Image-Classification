"""Owner-bound independent HongHu crops with original P4 preprocessing."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from loadData.data_read import read_band_metadata
from loadData.observation_sampling import subset_statistics
from model.research_config import digest
from research_runtime import tensor_hash
from transfer import p4_frozen_diagnostics as diagnostics, p4_guarded as guarded
from transfer.development_bank import _gap
from transfer.g2_contract import read_pinned
from transfer.g3_training import Scene
from transfer.p4_runtime_device import require
from transfer.p4_three_arm_contract import UNSEEN


SCHEMA = 'wp05_front_domainbn_independent_window_v1'
HISTORY = 'wp05_front_domainbn_exposure_footprints_v1'
LABELS = 'wp05_front_domainbn_ordered_confirmation_v1'
USES = ('train', 'selection', 'preprocessing', 'graph', 'prior_confirmation')
VIEWS = (diagnostics.REFERENCE, *UNSEEN)
CLASSES = 22
MINIMUM = 50


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def pinned(item):
    require(isinstance(item, dict) and item.keys() == {'path', 'sha256'} and is_sha(item['sha256']),
            'Expected an explicit independent artifact pin')
    path = Path(item['path'])
    require(path.is_absolute() and path == path.resolve(), 'Independent artifact path must be canonical')
    return path


def checked_box(box, shape):
    require(isinstance(box, list) and len(box) == 4 and all(type(i) is int for i in box)
            and 0 <= box[0] < box[1] <= shape[0] and 0 <= box[2] < box[3] <= shape[1],
            'Independent footprint lies outside the scene')
    return box


def within(box, parent):
    return parent[0] <= box[0] < box[1] <= parent[1] and parent[2] <= box[2] < box[3] <= parent[3]


def window(item, scope, reg):
    path = pinned(item)
    if not scope['synthetic']:
        execution = scope['fit']['release']
        approval = read_pinned(pinned(execution), execution['sha256'])
        owner = approval['independent_release']
        binding = read_pinned(pinned(owner), owner['sha256'])
        require(binding['window_manifest_sha256'] == item['sha256'], 'Window differs from custodian approval')
    manifest = read_pinned(path, item['sha256'])
    plan = read_pinned(Path(reg['plan']), reg['pins'][reg['plan']])
    geometry = read_pinned(Path(reg['development']), reg['pins'][reg['development']])
    fit_plan, _ = guarded.bind_inputs(reg, plan, geometry)
    expected = {'schema': SCHEMA, 'scene': guarded.SCENE, 'synthetic': scope['synthetic'],
                'role': 'independent_development', 'shape': plan['shape'], 'parent_plan_hash': plan['plan_hash'],
                'training_roles_hash': fit_plan['plan_hash'], 'assessment_step': 120,
                'source_image_sha256': reg['pins'][reg['image']],
                'band_axis_sha256': reg['coverage']['source_metadata_sha256']}
    require(manifest.keys() == expected.keys() | {'minimum_gap', 'history', 'labels_sha256', 'blocks'}
            and all(manifest[key] == value for key, value in expected.items())
            and type(manifest['synthetic']) is bool and is_sha(manifest['labels_sha256'])
            and type(manifest['minimum_gap']) is int and manifest['minimum_gap'] >= plan['gap'],
            'Expected the separately approved independent development role and buffer')
    history_pin = manifest['history']
    history = read_pinned(pinned(history_pin), history_pin['sha256'])
    require(history.keys() == {'schema', 'scene', 'parent_plan_hash', 'inventory_complete', 'footprints'}
            and history['schema'] == HISTORY and history['scene'] == guarded.SCENE
            and history['parent_plan_hash'] == plan['plan_hash'] and history['inventory_complete'] is True
            and set(history['footprints']) == set(USES), 'Expected complete historical footprint inventory')
    # Block the whole parent of every guarded development tile and the sealed test parents.
    parents = {row.get('parent_tile', row['id']) for row in geometry['roles']
               if row['role'] in ('devtrain', 'devval', 'test')}
    forbidden = [row['box'] for row in plan['tiles'] if row['id'] in parents]
    for rectangles in history['footprints'].values():
        require(isinstance(rectangles, list), 'Invalid historical footprint list')
        forbidden.extend(checked_box(box, plan['shape']) for box in rectangles)

    crops = manifest['blocks']
    require(isinstance(crops, list) and crops, 'Missing independent blocks')
    gap = manifest['minimum_gap']
    tiles, parent_boxes, crop_paths = [], [], set()
    for index, block in enumerate(crops):
        require(block.keys() == {'role', 'parent_box', 'box', 'crop'} and block['role'] == manifest['role'],
                'Independent scoring cannot mix development, confirmation or sealed test roles')
        parent, box = (checked_box(block[key], plan['shape']) for key in ('parent_box', 'box'))
        require(within(box, parent) and min(box[1] - box[0], box[3] - box[2]) >= 4
                and all(_gap(parent, old) >= gap for old in forbidden),
                'Independent block or parent intersects a protected spatial footprint')
        crop_path = pinned(block['crop'])
        require(crop_path.suffix == '.npy' and crop_path not in crop_paths and str(crop_path) not in scope['protected_files'],
                'Only distinct newly released raw crops are permitted')
        crop_paths.add(crop_path)
        tiles.append({'id': index, 'partition': 'val', 'box': box})
        parent_boxes.append(parent)
    require(all(_gap(a, b) >= gap for a, b in combinations(parent_boxes, 2)),
            'Independent parent blocks overlap or violate the approved buffer')

    stats = read_pinned(Path(reg['statistics']), reg['pins'][reg['statistics']])
    bands = read_band_metadata(guarded.SCENE, len(stats['minimum']))
    require(bands.fingerprint == manifest['band_axis_sha256'] and stats.get('fit_role') == 'devtrain'
            and stats.get('development_roles_hash') == fit_plan['plan_hash'],
            'Independent preprocessing requires the original devtrain statistics')
    scene = Scene(guarded.SCENE, None, {**fit_plan, 'tiles': tiles}, bands, CLASSES, stats)
    conditions = {name: scope['observation_diagnostics'][name] for name in VIEWS}
    require(all(row['status'] == 'ready' and row['sampling']['partition'] == 'val' for row in conditions.values()),
            'The fixed primary and five supplemental observations must be ready')
    preprocessing = {name: subset_statistics(stats, bands, row['sampling']) for name, row in conditions.items()}
    evidence = {'block_footprints_sha256': digest(parent_boxes), 'historical_footprints_sha256': history_pin['sha256'],
                'protected_parent_count': len(forbidden), 'minimum_gap': gap,
                'blocks': len(tiles), 'preprocessing_sha256': digest(preprocessing),
                'source_image_sha256': manifest['source_image_sha256'], 'band_axis_sha256': bands.fingerprint,
                'devtrain_statistics_sha256': stats['statistics_hash'],
                'view_band_ids': {name: row['sampling']['selected_band_ids'] for name, row in conditions.items()}}
    return manifest, scene, conditions, evidence


def observations(manifest, scene, conditions, labels_pin):
    label_path = pinned(labels_pin)
    require(labels_pin['sha256'] == manifest['labels_sha256'], 'Wrong independent label release')
    labels = read_pinned(label_path, labels_pin['sha256'])
    require(labels.keys() == {'schema', 'scene', 'role', 'pixels', 'classes'} and labels['schema'] == LABELS
            and labels['role'] == manifest['role'] and labels['scene'] == manifest['scene'],
            'Labels must belong to the independent development role')
    pixels, classes = labels['pixels'], labels['classes']
    require(isinstance(pixels, list) and isinstance(classes, list) and len(pixels) == len(classes)
            and all(type(i) is int for i in pixels) and pixels == sorted(set(pixels))
            and all(type(y) is int and 1 <= y <= CLASSES for y in classes),
            'Independent points require unique ordered coordinates and valid class IDs')
    counts = np.bincount(classes, minlength=CLASSES + 1)[1:]
    require(len(pixels) >= CLASSES * MINIMUM and int(min(counts)) >= MINIMUM,
            'Independent evaluation requires at least 50 points in every class')

    views = defaultdict(list)
    joined, footprints = [], []
    for block, tile in zip(manifest['blocks'], scene.plan['tiles'], strict=True):
        crop = block['crop']
        raw = pinned(crop).read_bytes()
        require(sha256(raw).hexdigest() == crop['sha256'], 'Independent raw crop changed')
        cube = np.load(BytesIO(raw), allow_pickle=False)
        require(isinstance(cube, np.ndarray) and cube.dtype == np.float32 and cube.ndim == 3
                and np.isfinite(cube).all(), 'Independent crop requires a finite raw float32 HWC array')
        for name, condition in conditions.items():
            view = guarded.retained_window(scene, tile, cube, condition)
            ids = view.observation.global_ids.ravel()
            rows = np.flatnonzero(np.isin(ids, pixels))
            require(len(rows) > 0, 'Independent crop has no scoring points')
            views[name].append((tile, rows, view))
            if name == VIEWS[0]:
                joined.extend(ids[rows].tolist())
            footprints.append({'view': name, 'tile': tile['id'], 'global_ids': digest(ids.tolist()),
                               'features': tensor_hash(view.observation.spectral), 'shape': list(cube.shape[:2])})
    order = np.argsort(joined)
    require(np.asarray(joined)[order].tolist() == pixels, 'Released scoring points escape the independent crops')
    return views, order, classes, {'count': len(pixels), 'per_class': counts.tolist(),
        'ordered_pixels_sha256': digest(pixels), 'ordered_labeled_population_sha256': digest(labels),
        'actual_observations_sha256': digest(footprints)}
