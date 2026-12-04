"""Cache invariants at the native production boundary, without model updates."""
from transfer import development_bank as custody, native_production_fixture as fixture
from transfer.native_production_model import Switches, axis_slots
from transfer.native_production_provider import ProductionProvider

import pytest


def production(tmp_path, *, read_only=False):
    release, arrays, roles, _ = fixture.definition("target", fixture.SUPPORT[0])
    registered = custody.publish(tmp_path / "bank", tmp_path, release, lambda row: arrays[row["id"]])
    pin = {name:registered[name] for name in ("root","sha256","registration")}
    bank = custody.Bank(pin,tmp_path,release)
    return ProductionProvider(tmp_path,bank,roles,axis=fixture.BANDS,config=Switches(),source=None,
                              seed=64,budget=6,producer="fixture",read_only=read_only)


def test_stale_same_role_bank_view_is_rejected_before_sealing_the_roster(tmp_path):
    provider = production(tmp_path)
    train, _ = provider.exposure(64)
    requested = train[1]
    other = next(event for event in train if event["tile"] != requested["tile"])
    stale = provider.make_observation("devtrain",other)
    # The old final role/axis guard alone successfully authenticated another
    # authorized tile, because checking membership is different from identity.
    assert axis_slots(fixture.BANDS, stale[0], "fixture", "devtrain")
    key = provider.key("devtrain",requested)
    provider._cache[key] = stale
    with pytest.raises(ValueError, match="does not match its requested bank"):
        provider.contract(provider.classes,64,"native",1,"fixture")
    assert provider._roster is None
    provider._cache.pop(key)
    spec = provider.contract(provider.classes,64,"native",1,"fixture")
    assert spec["inputs"][key]["observation"] != stale[0].receipt["observation"]
    assert spec == provider.contract(provider.classes,64,"native",1,"fixture")


def test_read_only_scope_rejects_optimizer_and_held_roles(tmp_path):
    provider = production(tmp_path, read_only=True)
    train, validation = provider.exposure(64)
    with pytest.raises(ValueError, match="cannot authorize"):
        provider.contract(provider.classes,64,"native",1,"fixture")
    with pytest.raises(ValueError, match="outside the development release"):
        provider.materialize("query",train[0],"fixture")
    event = train[0]
    provider._cache[provider.key("devtrain",event)] = provider.make_observation("devval",validation[0])
    with pytest.raises(ValueError, match="role"):
        provider.materialize("devtrain",event,"fixture")
