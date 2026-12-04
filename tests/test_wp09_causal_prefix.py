import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from evaluate_tta import _Session
from test_wp09_online_tta import fixture, pin, registration, write
from transfer.online_tta_run import committed_history, execute
from transfer.online_tta_stream import StreamRegistration


def test_future_observations_are_not_opened_and_do_not_influence_prefix(tmp_path):
    root = tmp_path / 'source'
    _, payloads, spec = fixture(root, 9)
    first = registration(root, spec, 'adapter')
    future = root / 'B.npz'
    hidden = future.with_suffix('.unavailable')
    future.rename(hidden)
    original = _Session.adapt
    witnessed = []
    output = tmp_path / 'prefix'

    def adapt(session, inputs):
        attempt = output / f'.pending-{len(witnessed)+1:06d}'
        assert (attempt / 'prediction.npz').is_file()
        witnessed.append(True)
        return original(session, inputs)

    with patch.object(_Session, 'adapt', adapt):
        assert execute(first, output, to_frame=2)['actual']['optimizer_updates'] == 2
    assert len(witnessed) == 2
    _, one_tip = committed_history(StreamRegistration(first), output)
    with pytest.raises(FileNotFoundError):
        execute(first, output, to_frame=3)
    assert not (output / '.pending-000003' / 'prediction.npz').exists()
    assert not (output / 'frame-000003').exists()
    hidden.rename(future)

    poison = root / 'alternate.npz'
    np.savez(poison, **{**payloads['B'], 'spectral': payloads['B']['spectral'] * -75.0})
    observations = {**spec['observations'], 'B': pin(poison)}
    old = json.loads(Path(spec['provenance']['path']).read_bytes())
    changed = {**spec, 'observations': observations,
               'provenance': write(root / 'alternate-provenance.json', {**old, 'observations': observations})}
    alternative_directory = root / 'alternate-registration'
    alternative_directory.mkdir()
    alternate = registration(alternative_directory, changed, 'adapter', reset='continual')
    assert alternate != first
    output_other = tmp_path / 'alternate'
    execute(alternate, output_other, to_frame=2)
    before = StreamRegistration(alternate)
    left = json.loads((output / 'frame-000002' / 'event.json').read_bytes())
    right, other_tip = committed_history(before, output_other)
    for key in ('frame', 'observation_sha256', 'before', 'after', 'predictions', 'rng', 'optimizer', 'entropy'):
        assert left[key] == right[1][key]
    assert one_tip != other_tip
    with pytest.raises(ValueError, match='different registration'):
        execute(alternate, output, to_frame=2)
