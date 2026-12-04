"""Production budget registry semantics before any real optimizer step."""
from copy import deepcopy

import pytest

from transfer.native_live_pair import BUDGET_ARMS, BUDGET_PLAN, PLAN, ARMS, budget_exposure, budget_policies, registered_arms
from transfer.native_live_slots import NativeLiveSlots, validate_policy
from tests.test_native_live_budget import fixture, take


def test_new_schema_does_not_alias_historical_pair():
    assert registered_arms({"schema":PLAN,"arms":list(ARMS)}) == ARMS
    assert registered_arms({"schema":BUDGET_PLAN,"arms":list(BUDGET_ARMS)}) == tuple(BUDGET_ARMS)
    with pytest.raises(ValueError):
        registered_arms({"schema":PLAN,"arms":list(BUDGET_ARMS)})


def test_equal_exposure_is_explicitly_per_block_and_depends_on_eligibility():
    period = 3
    schedule = [{"step":i+1,"tile":i%period} for i in range(5*period)]
    policies = budget_policies(period)
    for policy in policies.values():
        validate_policy(policy,len(schedule))
    unrestricted = {str(i):{"matchable":8} for i in range(period)}
    ledger = budget_exposure(schedule,unrestricted,policies)
    a,b = (ledger[key] for key in ("tighten_a","tighten_b"))
    assert a != b
    assert sum(x[1] for x in a) == sum(x[1] for x in b) == 66
    assert a[-1] == b[-1] == [2,2]
    assert a[period] == [6,6] and b[period] == [5,5]
    insufficient = deepcopy(unrestricted)
    insufficient["1"]["matchable"] = 5
    changed = budget_exposure(schedule,insufficient,policies)
    assert sum(x[1] for x in changed["tighten_a"]) != sum(x[1] for x in changed["tighten_b"])
    insufficient["1"]["matchable"] = 0
    assert all(changed[arm][0][1] == ledger[arm][0][1] for arm in BUDGET_ARMS)
    assert all(budget_exposure(schedule,insufficient,policies)["tighten_a"][i][1] == 0 for i in (1,4,7,10,13))


def test_jump_and_wrong_clock_replay():
    entry = fixture()
    registration = budget_policies(4)
    selector = NativeLiveSlots(entry,registration["tighten_a"],64,20)
    check = NativeLiveSlots(entry,registration["tighten_a"],64,20)
    _, change = take(selector,entry,1)
    first = selector.snapshot()
    check.replay(1,first,change)
    _, change = take(selector,entry,17)
    assert change["epoch"] == 17
    assert selector.snapshot()["budget"]["used"] == 2
    check.replay(17,selector.snapshot(),change)
    wrong = NativeLiveSlots(entry,registration["tighten_b"],64,20)
    wrong.replay(1,first,None)
    _, change2 = take(selector,entry,20)
    forged = deepcopy(selector.snapshot())
    forged["budget"]["cap"] = 6
    with pytest.raises(ValueError):
        wrong.replay(20,forged,change2)
