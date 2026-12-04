import json
from pathlib import Path

import pytest
import torch

from evaluation.linear_probe import fingerprint
from scripts.run_wp06_controlled_distance import synthetic_base
from scripts.run_wp08_live_refresh import fixture
from transfer.regional_support_evolution import Schedule
from transfer.wp08_live_refresh import LiveRefresh


def test_scheduled_source_reads_and_next_refresh_continue(tmp_path):
    root = Path(__file__).parents[1]
    protocol = json.loads((root/"docs/references/wp08-live-refresh-protocol.json").read_text())
    slot = json.loads((root/protocol["slot_contract"]).read_text())
    spec = protocol["task"]
    schedule = Schedule(**protocol["schedule"])
    design = fixture(slot, spec)
    train = synthetic_base(spec["train_stream"], 64, schedule.updates)
    check = synthetic_base(spec["heldout_stream"], 64, 1)
    cues = []
    for source in (spec["source_a"], spec["source_b"]):
        cue = torch.zeros_like(train[0])
        cue[..., :8][design[3] == source] = .65
        cues.append(cue)
    args = design, train, check, cues, schedule, spec
    before = LiveRefresh(*args, "joint_remote", 64, True)
    before.advance(3)
    state = fingerprint(before.snapshot())
    before.validate(0)
    assert fingerprint(before.snapshot()) == state
    path = tmp_path/"sealed.pt"
    sha = before.save(path)
    bad = LiveRefresh(*args, "spectral_remote", 64, True)
    with pytest.raises(ValueError, match="contract"):
        bad.restore(path, sha)
    resumed = LiveRefresh(*args, "joint_remote", 64, True)
    resumed.restore(path, sha)
    assert resumed.advance(4) == before.advance(4) == 1
    assert resumed.history[0]["last_training_step"] == 3
    assert fingerprint(resumed.snapshot()) == fingerprint(before.snapshot())
