"""Run pinned timm and DOFA probes against actual project interfaces on synthetic CPU inputs."""

import argparse
import ast
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from subprocess import check_output
import sys
from typing import Type
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loadData.observation_sampling import BandMetadata, replay, sample
from loadData.spatial_protocol import PartitionObservation
from transfer.conditional_multiscale import ConditionalMultiscaleVCASAHGCN

SOURCE_REVIEW = ROOT / "docs/references/oss-a-priority-source-review.json"
TIMM_LAYER = "timm/layers/selective_kernel.py"
TIMM_TRACE = "timm/layers/trace_utils.py"
DOFA_LAYER = "wave_dynamic_layer.py"
ARCHITECTURE = dict(latent_channels=8, adapter_embed_dim=8, locality_window=None,
                    norm_type="group_norm", graph_mode="learned")
CLASSES = {"xuzhou": 3}


def git(directory, *args):
    return check_output(["git", "-C", str(directory), *args])


def source_files(directory, repository, paths):
    entries = json.loads(SOURCE_REVIEW.read_text(encoding="utf-8"))["priority"]
    source = next(entry for entry in entries if entry["repository"] == repository)
    revision = source["sha"]
    if git(directory, "rev-parse", "HEAD").decode().strip() != revision:
        raise ValueError(f"{repository}: expected {revision}")
    hashes = {**source["files"], "LICENSE": source["license"]["sha256"]}
    files = {name: git(directory, "show", f"{revision}:{name}") for name in ("LICENSE", *paths)}
    digests = {name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()}
    if any(digests[name] != hashes[name] for name in digests.keys() & hashes.keys()):
        raise ValueError(f"{repository}: pinned file hash mismatch")
    return files, dict(repository=repository, revision=revision, spdx=source["license"]["spdx"],
                       sha256=digests)


def timm_attention(files):
    # Execute the unchanged attention class and its actual assertion dependency.
    # The rest of timm, including full selective-kernel convolution, is outside the probe.
    scope = dict(torch=torch, nn=nn, Type=Type)
    exec(compile(files[TIMM_TRACE], TIMM_TRACE, "exec"), scope)
    tree = ast.parse(files[TIMM_LAYER], TIMM_LAYER)
    definition = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "SelectiveKernelAttn")
    exec(compile(ast.Module(body=[definition], type_ignores=[]), TIMM_LAYER, "exec"), scope)
    return scope["SelectiveKernelAttn"]


def max_gap(left, right):
    return float((left.detach() - right.detach()).abs().max())


def gradient_norms(loss, *parameters):
    norms = [float(gradient.detach().double().norm()) for gradient in torch.autograd.grad(loss, parameters)]
    assert all(np.isfinite(norm) and norm > 0 for norm in norms)
    return norms


def rejects(error, call):
    try:
        call()
    except error as failure:
        return str(failure).splitlines()[0] if str(failure) else type(failure).__name__
    raise AssertionError(f"Expected {error.__name__}")


def forward(model, x, **metadata):
    return model("xuzhou", x, superpixel_scale=12, return_logits=True, return_graph_info=True, **metadata)


def model_with_mode(mode):
    return ConditionalMultiscaleVCASAHGCN(CLASSES, cnn_multiscale=mode, graph_multiscale=mode,
                                         **ARCHITECTURE).eval()


def scale_probe(attention_class):
    torch.manual_seed(71)
    model = model_with_mode("metadata")
    layer = model.backbone.CNN_Branch[0]
    x = torch.randn(9, 9, 6, requires_grad=True)
    bands = BandMetadata("synthetic", (2, 5, 9, 14), (430., 525., 670., 810.), "nm", "verified",
                         (True, True, False, True))
    wavelengths = torch.tensor(bands.wavelengths)
    options = dict(wavelengths=wavelengths, wavelength_unit="nm", band_metadata=bands, gsd_m=1.5)
    routed = []
    filter_at_scale = layer._filter

    def record_filter(features, dilation):
        result = filter_at_scale(features, dilation)
        routed.append(result.detach())
        return result

    with patch.object(layer, "_filter", side_effect=record_filter), patch.object(
            model.backbone, "forward_stages", wraps=model.backbone.forward_stages) as stages:
        before = forward(model, x, **options)
        cnn_input, regions, assignment, support = stages.call_args.args[:4]
        assert tuple(assignment.shape) == (x.shape[0] * x.shape[1], regions.shape[0])
        assert tuple(support.shape) == (regions.shape[0],) * 2
        changed = forward(model, x, **{**options, "gsd_m": 5.})
    paths = torch.stack(routed[:3], dim=1)
    assert torch.equal(paths, torch.stack(routed[3:], dim=1))
    native_cnn = before[-1]["multiscale_cnn"]["weights"]
    native_graph = before[-1]["multiscale_graph"]["weights"]
    assert tuple(native_cnn.shape) == (1, 3) and tuple(native_graph.shape) == (2,)
    torch.testing.assert_close(native_cnn.sum(1), torch.ones(1))
    torch.testing.assert_close(native_graph.sum(0), torch.ones(()))
    assert before[-1]["multiscale_graph"]["nnz"] == changed[-1]["multiscale_graph"]["nnz"]
    condition_gap = [max_gap(before[-1][kind]["weights"], changed[-1][kind]["weights"])
                     for kind in ("multiscale_cnn", "multiscale_graph")]
    head_gap = [max_gap(left, right) for left, right in zip(before[:3], changed[:3], strict=True)]
    assert min(condition_gap + head_gap) > 1e-5
    gradients = gradient_norms(sum(logits.square().mean() for logits in before[:3]), x,
                               layer.depth_conv.weight, layer.condition_selector.weight,
                               model.backbone.range_metadata.weight)

    mean = model_with_mode("mean")
    missing, unexpected = mean.load_state_dict(model.state_dict(), strict=False)
    assert not missing and unexpected
    with torch.no_grad():
        fallback = forward(model, x, wavelengths=wavelengths, wavelength_unit="nm",
                           band_metadata=replace(bands, wavelength_quality="approximate"))
        absent = forward(model, x, wavelengths=wavelengths, wavelength_unit="nm")
        mean_output = forward(mean, x, wavelengths=wavelengths, wavelength_unit="nm")
    for result in (fallback, absent):
        assert all(torch.equal(a, b) for a, b in zip(result[:3], mean_output[:3], strict=True))
        torch.testing.assert_close(result[-1]["multiscale_cnn"]["weights"], torch.full((1, 3), 1 / 3))
        torch.testing.assert_close(result[-1]["multiscale_graph"]["weights"], torch.full((2,), 1 / 2))

    cfg = model.export_config()
    restored = ConditionalMultiscaleVCASAHGCN(cfg["class_counts"], **cfg["backbone_kwargs"]).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        recovered = forward(restored, x, **options)
    assert all(torch.equal(a, b) for a, b in zip(before[:3], recovered[:3], strict=True))

    # A batch-capable WP07 layer has a per-sample content score. The public model
    # above takes one HWC scene per call, so independent scene calls are its API.
    content = model_with_mode("content").backbone.CNN_Branch[0]
    stage = cnn_input.permute(2, 0, 1).detach().unsqueeze(0)
    with torch.no_grad():
        native_batch_gap = max_gap(content(stage, "xuzhou"),
                                   content(torch.cat((stage, stage + 3)), "xuzhou")[:1])
    assert native_batch_gap < 2e-6

    attention = attention_class(paths.shape[2], num_paths=3, attn_channels=8).eval()
    plus = torch.cat((paths, paths + 3)).requires_grad_()
    minus = torch.cat((paths, paths - 3))
    weights = attention(plus)
    assert tuple(weights.shape) == (2, 3, paths.shape[2], 1, 1)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
    eval_gap = max(max_gap(weights[:1], attention(paths)), max_gap(weights[:1], attention(minus)[:1]))
    inter_sample_gap = max_gap(weights[:1], weights[1:])
    scalar_error_floor = float(((weights.max(2).values - weights.min(2).values).max() / 2).detach())
    assert eval_gap < 1e-6 and inter_sample_gap > 1e-4 and scalar_error_floor > 1e-4
    gradients_timm = gradient_norms((plus * weights).sum(1).square().mean(), plus,
                                     attention.fc_reduce.weight, attention.fc_select.weight)
    # Forward-only diagnostic of upstream BatchNorm behavior; no optimizer.
    train_plus = deepcopy(attention).train()
    train_minus = deepcopy(attention).train()
    train_gap = max_gap(train_plus(plus)[:1], train_minus(minus)[:1])
    assert train_gap > 1e-4
    singleton = rejects(ValueError, lambda: deepcopy(attention).train()(paths))
    graph_paths = torch.stack((regions, regions), dim=0).unsqueeze(0)
    graph_rank_rejection = rejects(IndexError, lambda: attention_class(
        regions.shape[1], num_paths=2, attn_channels=8).eval()(graph_paths))
    graph_path_rejection = rejects(AssertionError, lambda: attention(graph_paths))
    return dict(native_cnn_paths=list(paths.shape), native_graph_tokens=list(regions.shape),
                native_assignment_shape=list(assignment.shape), native_graph_support_nnz=before[-1]["multiscale_graph"]["nnz"],
                native_selector_shapes=[list(native_cnn.shape), list(native_graph.shape)],
                native_condition_weight_max_delta=condition_gap, native_head_max_delta=head_gap,
                native_same_input_paths_exact=True, native_missing_or_approximate_matches_mean=True,
                native_strict_reload_exact=True, native_gradient_norms=gradients,
                native_cnn_content_batch_companion_max_delta=native_batch_gap,
                timm_weight_shape=list(weights.shape), timm_eval_companion_max_delta=eval_gap,
                timm_eval_between_samples_max_delta=inter_sample_gap,
                timm_scene_scalar_max_error_lower_bound=scalar_error_floor, timm_gradient_norms=gradients_timm,
                timm_training_mode_companion_max_delta=train_gap, timm_training_mode_singleton_error=singleton,
                timm_graph_rank_error=graph_rank_rejection, timm_graph_path_count_error=graph_path_rejection)


def physical_waves(bands):
    """Accept only the physical metadata for the exact sampled spectral view."""
    if (not isinstance(bands, BandMetadata) or bands.wavelength_unit != "nm"
            or bands.wavelength_quality != "verified" or not all(bands.valid)):
        raise ValueError("Expected an already-sampled view with verified physical wavelengths in nm")
    return torch.tensor(bands.wavelengths, dtype=torch.float32)


def dofa_probe(source):
    torch.manual_seed(2026)
    before_import = torch.get_rng_state()
    scope = {"__name__": "_pinned_dofa_cpu_probe"}
    with torch.random.fork_rng(devices=[]):
        exec(compile(source, DOFA_LAYER, "exec"), scope)
        import_seed = torch.initial_seed()
        assert import_seed == 1234 and not torch.equal(before_import, torch.get_rng_state())
    assert torch.equal(before_import, torch.get_rng_state())
    position = scope["get_1d_sincos_pos_embed_from_grid_torch"]
    patch_model = scope["Dynamic_MLP_OFA"]
    config = dict(wv_planes=16, kernel_size=3, embed_dim=8)
    with torch.random.fork_rng(devices=[]):
        original = patch_model(**config).eval()
        after_constructor = torch.get_rng_state()
        assert torch.initial_seed() == 2026 and not torch.equal(before_import, after_constructor)
        independently_initialized = patch_model(**config).eval()
    assert torch.equal(before_import, torch.get_rng_state())

    bands = BandMetadata("synthetic", (2, 5, 9, 14, 24), (510., 680., 840., 1240., 1640.),
                         "nm", "verified", (True, False, True, False, True))
    rng = np.random.default_rng(2026)
    cube = rng.standard_normal((9, 9, len(bands.band_ids)), dtype=np.float32)
    coordinates = np.stack(np.mgrid[:9, :9], axis=-1).astype(np.float32) / 8
    observation = PartitionObservation("val", cube, coordinates, np.arange(81).reshape(9, 9), "synthetic-plan")
    view, record = sample(observation, bands, {"mode": "none"})
    recovered_view = replay(observation, bands, record)
    assert record["selected_positions"] == [0, 2, 4] and record["selected_band_ids"] == [2, 9, 24]
    assert np.array_equal(view.observation.spectral, recovered_view.observation.spectral)
    assert view.bands.fingerprint == recovered_view.bands.fingerprint

    x = torch.tensor(view.observation.spectral)
    image = x.permute(2, 0, 1).unsqueeze(0).requires_grad_()
    nm = physical_waves(view.bands)
    micrometres = nm / 1000
    correct, encoded = original(image, micrometres)
    assert correct.shape == (1, 9, 8) and encoded.shape == (3, 16)
    torch.testing.assert_close(position(16, nm), position(16, micrometres * 1000), rtol=0, atol=2e-4)
    grads = gradient_norms(correct.square().mean(), image, original.fclayer.w1.weight,
                           original.weight_generator.fc_weight.weight)
    with torch.no_grad():
        wrong_scale, wrong_encoding = original(image, nm)
        prefix, _ = original(image, torch.tensor(bands.wavelengths[:3]) / 1000)
        perm = (2, 0, 1)
        reordered_meta = view.bands.subset(perm)
        reordered, reordered_encoding = original(image[:, perm], physical_waves(reordered_meta) / 1000)
        mismatch, _ = original(image, physical_waves(reordered_meta) / 1000)
        torch.testing.assert_close(reordered, correct, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reordered_encoding, encoded[list(perm)], rtol=1e-5, atol=1e-6)

        initial_gap = max_gap(correct, independently_initialized(image, micrometres)[0])
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        rng_before_load = torch.get_rng_state()
        independently_initialized.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        assert torch.equal(rng_before_load, torch.get_rng_state())
        loaded, loaded_encoding = independently_initialized(image, micrometres)
        assert torch.equal(correct, loaded) and torch.equal(encoded, loaded_encoding)

    wrong_unit_gap, prefix_gap, mismatch_gap = (max_gap(correct, result)
                                                for result in (wrong_scale, prefix, mismatch))
    assert min(initial_gap, wrong_unit_gap, prefix_gap, mismatch_gap) > 1e-4
    rejects(RuntimeError, lambda: original(image, micrometres[:-1]))
    for unknown in (None, bands, replace(view.bands, wavelength_quality="approximate")):
        rejects(ValueError, lambda: physical_waves(unknown))

    # Exercise the existing VCA independently on the exact same spectral view.
    vca_model = model_with_mode("metadata")
    vca_input = torch.cat((x, torch.tensor(coordinates)), -1)
    vca_calls = []
    adapter = vca_model.backbone.adapter

    def observe_adapter(*args, **kwargs):
        adapted, trace = actual_forward(*args, **{**kwargs, "return_attention": True})
        vca_calls.append((list(adapted.shape), trace["wavelength_source"], trace["position_source"]))
        return adapted

    actual_forward = adapter.forward
    with torch.no_grad(), patch.object(adapter, "forward", side_effect=observe_adapter):
        physical = forward(vca_model, vca_input, wavelengths=nm, wavelength_unit="nm", band_metadata=view.bands)
        fallback = forward(vca_model, vca_input)
    assert vca_calls[0][1:] == ("provided", "wavelength_metadata")
    assert vca_calls[1][1:] == ("index_fallback", "normalized_index")
    assert min(max_gap(a, b) for a, b in zip(physical[:3], fallback[:3], strict=True)) > 1e-5
    assert vca_calls[0][0] != list(correct.shape)
    return dict(selected_positions=record["selected_positions"], selected_original_band_ids=record["selected_band_ids"],
                sampled_metadata_sha256=view.bands.fingerprint, replay_exact=True, patch_shape=list(correct.shape),
                encoding_shape=list(encoded.shape), gradient_norms=grads, wrong_unit_patch_max_delta=wrong_unit_gap,
                wrong_unit_encoding_max_delta=max_gap(encoded, wrong_encoding), wrong_prefix_patch_max_delta=prefix_gap,
                matched_permutation_patch_max_delta=max_gap(correct, reordered),
                mismatched_permutation_patch_max_delta=mismatch_gap, missing_wavelengths_rejected=True,
                partial_wavelengths_rejected=True, approximate_or_unfiltered_metadata_rejected=True,
                import_seed=import_seed, import_rng_restored=True, constructor_consumed_rng=True,
                constructor_seed_unchanged=True, constructor_rng_restored=True, fresh_state_max_delta=initial_gap,
                strict_reload_exact=True, load_rng_unchanged=True, vca_calls=vca_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--timm-root", required=True, type=Path)
    parser.add_argument("--dofa-root", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "linux" or not __debug__ or torch.cuda.is_available():
        raise RuntimeError("Requires Linux, assertions enabled, and CPU-only execution")
    if git(ROOT, "rev-parse", "HEAD").decode().strip() != args.expected_commit or git(ROOT, "status", "--porcelain"):
        raise RuntimeError("Expected a clean checkout at the exact candidate commit")
    torch.set_num_threads(1)
    timm, timm_source = source_files(args.timm_root, "huggingface/pytorch-image-models", (TIMM_LAYER, TIMM_TRACE))
    dofa, dofa_source = source_files(args.dofa_root, "zhu-xlab/DOFA", (DOFA_LAYER,))
    receipt = dict(status="passed", sha=args.expected_commit, torch=torch.__version__, numpy=np.__version__,
                   python=sys.version.split()[0], sources=[timm_source, dofa_source],
                   scale=scale_probe(timm_attention(timm)), dofa=dofa_probe(dofa[DOFA_LAYER]),
                   real_data_reads=0, query_reads=0, optimizer_updates=0)
    assert not git(ROOT, "status", "--porcelain")
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

