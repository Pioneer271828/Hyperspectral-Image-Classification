"""Unit tests for the WP05 HongHu front-end DomainBN development-role real runner."""

import pytest
import torch

from scripts.run_wp05_honghu_domainbn_dev_real import (
    _compare_front_bn_step30_vs_step120,
    _front_bn_param_snapshot,
)


def _sample_state(*, count=30, mean_shift=0.0, weight_shift=0.0):
    return {
        "backbone.CNN_denoise.0.norm.norm.norms.whu-honghu.running_mean": torch.zeros(4) + mean_shift,
        "backbone.CNN_denoise.0.norm.norm.norms.whu-honghu.running_var": torch.ones(4) + mean_shift,
        "backbone.CNN_denoise.0.norm.norm.norms.whu-honghu.num_batches_tracked": torch.tensor(count, dtype=torch.long),
        "backbone.CNN_denoise.0.norm.norm.norms.whu-honghu.weight": torch.ones(4) + weight_shift,
        "backbone.CNN_denoise.0.norm.norm.norms.whu-honghu.bias": torch.zeros(4) + weight_shift,
        "backbone.CNN_Branch.0.norm.norm.norms.whu-honghu.running_mean": torch.zeros(4),
    }


def test_front_bn_snapshot_filters_only_cnn_denoise_domain_tensors():
    snap = _front_bn_param_snapshot(_sample_state(), "whu-honghu")
    assert len(snap) == 5
    assert all(k.startswith("backbone.CNN_denoise.") for k in snap)


def test_compare_front_bn_verifies_treatment_freeze_and_affine_updates():
    s30 = _front_bn_param_snapshot(_sample_state(count=30, mean_shift=0.0, weight_shift=0.0), "whu-honghu")
    s120_ok = _front_bn_param_snapshot(_sample_state(count=30, mean_shift=0.0, weight_shift=0.05), "whu-honghu")
    res = _compare_front_bn_step30_vs_step120(s30, s120_ok, "freeze_after_30")
    assert all(row["unchanged"] for row in res["buffers"].values())
    assert all(row["changed_elements"] == 4 for row in res["affines"].values())

    # Buffer drift must be rejected on treatment
    s120_bad_buf = _front_bn_param_snapshot(_sample_state(count=30, mean_shift=1e-4, weight_shift=0.05), "whu-honghu")
    with pytest.raises(ValueError, match="buffers changed after step 30"):
        _compare_front_bn_step30_vs_step120(s30, s120_bad_buf, "freeze_after_30")

    # Frozen affine parameters must be rejected on treatment
    s120_bad_aff = _front_bn_param_snapshot(_sample_state(count=30, mean_shift=0.0, weight_shift=0.0), "whu-honghu")
    with pytest.raises(ValueError, match="affine parameters did not update"):
        _compare_front_bn_step30_vs_step120(s30, s120_bad_aff, "freeze_after_30")

    # Control arm must show continuing buffer updates
    s120_ctrl = _front_bn_param_snapshot(_sample_state(count=120, mean_shift=0.2, weight_shift=0.05), "whu-honghu")
    ctrl_res = _compare_front_bn_step30_vs_step120(s30, s120_ctrl, "running")
    assert any(not row["unchanged"] for row in ctrl_res["buffers"].values())
    with pytest.raises(ValueError, match="did not continue updating"):
        _compare_front_bn_step30_vs_step120(s30, s120_ok, "running")
