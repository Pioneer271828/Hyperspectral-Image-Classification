from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.native_released_bank_fixture import release_fixture
from transfer import development_bank as custody, native_production_provider as production
from transfer.development_bank_training import _baseline
from transfer.development_blocks import array_hash
from transfer.native_production_model import Switches, export_production, open_production
from transfer.native_scale_observation import from_bank, forward, head_hashes
from transfer.spatial_coverage_protocol import bank_view, release_statistics, retained_positions


def publish(root, name, release, arrays):
    statistics = release_statistics(arrays, release.rows, release.plan_hash)
    rows = tuple({**row, "origin": {**row["origin"], "array_sha256": array_hash(arrays[row["id"]])}}
                 for row in release.rows)
    current = replace(release, statistics=statistics, rows=rows)
    pin = custody.publish(root / name, root, current, lambda row: arrays[row["id"]])
    return custody.Bank({k: pin[k] for k in ("root", "sha256", "registration")}, root, current)


@pytest.mark.parametrize("paviau", [False, True])
@pytest.mark.parametrize("route", ["sparse", "coverage"])
def test_excluded_fp32_columns_do_not_reach_normalization_graph_or_heads(tmp_path, paviau, route):
    release, arrays = release_fixture(9, paviau=paviau)
    dropped_route = "central_gap"
    sparse = {"mode": "uniform_stride", "stride": 2, "offset": 0}
    kept = (retained_positions(release.bands, dropped_route) if route == "coverage"
            else tuple(range(0, len(release.bands.band_ids), 2)))
    excluded = sorted(set(range(len(release.bands.band_ids))) - set(kept))
    first = publish(tmp_path, "first", release, arrays)
    changed = {key: array.copy() for key, array in arrays.items()}
    for array in changed.values():
        array[..., excluded] = np.finfo(np.float32).max
        array[0, 0, excluded] *= -1
    second = publish(tmp_path, "changed", release, changed)
    assert first.pin != second.pin
    switch = Switches(graph_scale=50 if paviau else 100)
    axis = release.bands.band_ids
    producer = "retained-band-poison"
    model = _baseline(release, 64)
    export_production(model, tmp_path / "weights.pt", switch, axis)
    restored, verified, registered = open_production(tmp_path / "weights.pt", "cpu")
    assert (verified, registered) == (switch, axis)
    roles = {role: [row["id"] for row in first.role_rows(bank_role)]
             for role, bank_role in (("support", "devtrain"), ("calibration", "devval"))}
    roles["evaluation"] = []

    for tile in roles["support"]:
        event = dict(tile=tile, band=dropped_route, factor=2)
        with np.errstate(over="raise", invalid="raise"):
            actual = []
            providers = []
            for bank in (first, second):
                if route == "sparse":
                    observed, _ = from_bank(bank, "devtrain", tile, sparse, 2, producer, engineering=True)
                else:
                    provider = production.ProductionProvider(
                        tmp_path, bank, roles, axis=axis, config=switch, source={}, seed=64,
                        budget=2 * len(roles["support"]), producer=producer, read_only=True)
                    observed, _, _ = provider.materialize("devtrain", event, producer)
                    assert provider.materialize("devtrain", event, producer)[0] is observed
                    providers.append(provider)
                actual.append(observed)
            a, b = actual
            assert a.receipt["observation"] != b.receipt["observation"]
            assert a.receipt["source"]["statistics"]["parent_statistics_hash"] != b.receipt["source"]["statistics"]["parent_statistics_hash"]
            for field in ("minimum", "maximum"):
                sa, sb = (view.receipt["source"]["statistics"][field] for view in (a, b))
                assert ([sa[i] for i in kept] == [sb[i] for i in kept] if route == "coverage" else sa == sb)
            assert a.view.bands == b.view.bands
            assert np.array_equal(a.view.observation.spectral, b.view.observation.spectral)
            if route == "coverage":
                left, right = providers
                key = left.key("devtrain", event)
                left._cache[key] = right._cache[key]
                with pytest.raises(ValueError, match="Cached observation"):
                    left.materialize("devtrain", event, producer)
            with torch.no_grad():
                out_a, graph_a = forward(model, a, producer, "devtrain", graph_scale=switch.graph_scale)
                out_b, graph_b = forward(restored, b, producer, "devtrain", graph_scale=switch.graph_scale)
            assert graph_a == graph_b
            assert head_hashes(out_a, a) == head_hashes(out_b, b)

    # The same deliberately extreme data remain observable under the full view.
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        bank_view(second, second.role_row("devtrain", roles["support"][0]), producer, "full")
