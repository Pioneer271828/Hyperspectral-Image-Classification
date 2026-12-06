"""Native two-branch recovery for the registered controlled WP10 factorial."""

from copy import deepcopy
from time import perf_counter_ns

import torch
from torch.nn.functional import one_hot

from compression.g4_cnn_stage1 import ANCHOR, _mapped_geometry
from compression.g4_compact_precision import (
    ARMS, CLASSES, LAYER, SCENE, Tile, calibrate, calibration_plan, calibration_state, complete_scan, forward, state_pin,
)
from joint_training import _tree_fingerprint
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from model.task_losses import probability_loss_components
from monitoring.dependency_groups import HEADS
from research_runtime import digest, hash_file, tensor_hash
from target_training import read_rows, save_tensor_mapping


SEEDS = (64, 512, 2048)
REMOVED = (2, 95, 126)
ALIGN16_REMOVED = (2, 10, 18, 26, 34, 42, 50, 58, 66, 74, 82, 90, 95, 103, 115, 126)
PROFILES = {"default": REMOVED, "align16": ALIGN16_REMOVED}
UPDATES = 12
VALIDATE_AT = (1, 4, 7, 10, 12)
FIT_ROLES = ("controlled-training", "controlled-selection", "controlled-guard", "controlled-report")


def resolve_removed(removed=None, profile=None):
    """Resolve explicit channel-removal indices while preserving default REMOVED=(2, 95, 126)."""
    if removed is not None and profile is not None:
        raise ValueError("Specify either removed channels or a named compaction profile, not both")
    if profile is not None:
        if profile not in PROFILES:
            raise ValueError(f"Unknown compaction profile: {profile}")
        return PROFILES[profile]
    if removed is None:
        return REMOVED
    if isinstance(removed, str):
        parts = [item.strip() for item in removed.split(",") if item.strip()]
        if not parts:
            raise ValueError("Empty --removed-channels specification")
        try:
            values = tuple(int(item) for item in parts)
        except ValueError as exc:
            raise ValueError("Removed channel indices must be integers") from exc
    else:
        values = tuple(removed)
    if (not values or len(set(values)) != len(values)
            or any(type(index) is not int or not 0 <= index < 128 for index in values)
            or len(values) >= 128):
        raise ValueError("Unique stage-1 removed channels in [0, 127] with at least one retained channel required")
    return values


def fixture():
    """Disjoint tiles and independent noise per role. Class 3 has three pixels per tile."""
    prototypes = torch.tensor([[1.3, .5, -1.2, .7, -.3, -.6, -.8, .4],
                               [-1.1, .6, 1.4, -.6, .4, .8, -.1, -.3],
                               [.8, -1.5, .6, -.9, 1.3, -.7, 1.5, -1.]])
    yr, xr = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    roles = {}
    for group, (role, count) in enumerate(zip(FIT_ROLES, (4, 2, 2, 3), strict=True)):
        tiles = []
        for slot in range(count):
            offset = group * 7 + slot
            labels = (xr + 2 * yr + offset).div(4, rounding_mode="floor").remainder(2) + 1
            labels[(xr == (offset + 2) % 12) & (yr < 3)] = 3
            generator = torch.Generator().manual_seed(41017 + offset)
            noise = torch.randn(12, 12, 8, generator=generator)
            image = prototypes[labels - 1] + .35 * noise + ((xr - yr) / 100)[:, :, None]
            tiles.append(Tile(f"{role}-{slot}", role, image, labels.flatten()))
        roles[role] = tuple(tiles)
    if len({row.pin()[2] for items in roles.values() for row in items}) != 11:
        raise ValueError("Controlled role observations must be disjoint")
    return roles


def dense_initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MultiDatasetVCASAHGCN({SCENE: len(CLASSES)}, norm_type="domain_bn",
                                    latent_channels=8, adapter_embed_dim=8, locality_window=None,
                                    graph_mode="learned", learned_assignment_dim=8).eval()
    model.backbone.adapter.cache_attention = False
    return model


def compact_initial(dense, removed=REMOVED):
    compact, retained, axes = _mapped_geometry(dense, removed)
    compact.backbone.adapter.cache_attention = False
    return compact, retained, axes


def gradient_equivalence(dense, compact, retained, axes, tile, removed=REMOVED):
    """Compare native probabilities and the retained FP32 gradient to a masked oracle."""
    removed = resolve_removed(removed)
    dense, compact = deepcopy(dense), deepcopy(compact)
    mask = torch.ones(1, 128, 1, 1)
    mask[:, list(removed)] = 0
    hook = dense.get_submodule(ANCHOR).register_forward_hook(lambda _module, _args, row: row * mask)
    try:
        original = forward(dense, tile)
        shortened = forward(compact, tile)
    finally:
        hook.remove()
    probabilities = {}
    for head, a, b in zip(HEADS, original, shortened, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        probabilities[head] = float((a - b).detach().abs().max())
    targets = one_hot(tile.labels - 1, len(CLASSES)).float()
    for outputs in (original, shortened):
        probability_loss_components(outputs, targets, torch.ones_like(targets))["total"].backward()
    source = dict(dense.named_parameters())
    mapped = dict(axes)
    differences = {}
    for name, value in compact.named_parameters():
        ref = source[name].grad
        if ref is None and value.grad is None:
            continue
        if name in mapped:
            ref = ref.index_select(mapped[name], torch.tensor(retained))
        torch.testing.assert_close(value.grad, ref, rtol=1e-4, atol=3e-6)
        differences[name] = float((value.grad - ref).abs().max())
    pointwise = LAYER + ".weight"
    if torch.count_nonzero(source[pointwise].grad[list(removed)]) or not differences.keys() >= {pointwise}:
        raise ValueError("Removed CNN axes must be unobservable through the masked oracle")
    return dict(max_abs_probability=probabilities, max_abs_retained_gradient=max(differences.values()),
                compared_parameter_tensors=len(differences))


def optimizer_for(model):
    heads = list(model.heads.parameters()) + list(model.hgnn_heads.parameters()) + list(model.cnn_heads.parameters())
    return torch.optim.Adam([dict(params=model.backbone.parameters(), lr=5e-5),
                             dict(params=heads, lr=5e-4)], weight_decay=0.)


def recover(model, arm, roles, schedule, output):
    train, selection = (roles[key] for key in FIT_ROLES[:2])
    labels = torch.cat([row.labels for row in selection])
    optimizer = optimizer_for(model)
    template = deepcopy(model)
    first = model.get_submodule(LAYER)
    parameter_name = LAYER + (".layer.weight" if arm.low_bit else ".weight")
    initial = first.layer.weight.detach().clone() if arm.low_bit else first.weight.detach().clone()
    history, trace = [], []
    best = None
    output.mkdir()
    started = perf_counter_ns()
    for steps, index in enumerate(schedule, 1):
        model.train()
        tile = train[index]
        targets = one_hot(tile.labels - 1, len(CLASSES)).float()
        optimizer.zero_grad(set_to_none=True)
        outputs = forward(model, tile)
        loss = probability_loss_components(outputs, targets, torch.ones_like(targets))["total"]
        loss.backward()
        params = {key: item for key, item in model.named_parameters() if item.grad is not None}
        prefixes = ("backbone.HGNN_Branch.", "backbone.learnable_graph.", LAYER, "heads.", "hgnn_heads.", "cnn_heads.")
        if (not torch.isfinite(loss) or any(not torch.isfinite(item.grad).all() for item in params.values())
                or any(not any(key.startswith(prefix) and bool(item.grad.count_nonzero())
                               for key, item in params.items()) for prefix in prefixes)):
            raise ValueError("All native branches, learned graph and heads require finite active gradients")
        optimizer.step()
        trace.append(dict(step=steps, tile=tile.key, loss=float(loss.detach()),
                          active_parameters=sum(item.numel() for item in params.values()),
                          nonzero_gradients=sum(int(item.grad.count_nonzero()) for item in params.values())))
        if steps in VALIDATE_AT:
            probabilities = complete_scan(model.eval(), selection)
            score, _ = read_rows(probabilities, labels - 1, len(CLASSES))
            nll = score["fused"]["nll"]
            history.append(dict(step=steps, fused_nll=nll))
            if best is None or nll < best["fused_nll"]:
                best = dict(history[-1], weights=deepcopy(model.state_dict()),
                            probabilities=[tensor_hash(v) for v in probabilities])
        if steps == UPDATES // 2:
            cursor_path = output / "cursor.pt"
            cursor = dict(step=steps, model=model.state_dict(), optimizer=optimizer.state_dict())
            save_tensor_mapping(cursor, cursor_path)
            loaded = torch.load(cursor_path, map_location="cpu", weights_only=True)
            model = deepcopy(template)
            model.load_state_dict(loaded["model"], strict=True)
            optimizer = optimizer_for(model)
            optimizer.load_state_dict(loaded["optimizer"])
            if (loaded["step"] != steps or state_pin(model) != digest({k: tensor_hash(v) for k, v in cursor["model"].items()})
                    or _tree_fingerprint(optimizer.state_dict()) != _tree_fingerprint(cursor["optimizer"])):
                raise ValueError("Recovery cursor failed strict independent reload")
    weight = model.get_parameter(parameter_name)
    actual_steps = int(optimizer.state[weight]["step"])
    if len(trace) != UPDATES or actual_steps != UPDATES or torch.equal(weight, initial):
        raise ValueError("Native pointwise kernel did not execute the full optimizer budget")
    file = output / "selected.pt"
    save_tensor_mapping(best.pop("weights"), file)
    selected = deepcopy(template).eval()
    selected.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    if [tensor_hash(v) for v in complete_scan(selected, selection)] != best["probabilities"]:
        raise ValueError("Selected arm failed exact native three-head reload")
    return selected, dict(trace=trace, selection=history, selected_step=best["step"],
                          selected_fused_nll=best["fused_nll"], selected_probability_sha256=best["probabilities"],
                          recovery_ms=(perf_counter_ns() - started) / 1e6,
                          selected_state_sha256=state_pin(selected), selected_file_sha256=hash_file(file),
                          selected_file_bytes=file.stat().st_size, recovery_cursor_sha256=hash_file(cursor_path),
                          pointwise_updates=actual_steps, parameters=sum(p.numel() for p in selected.parameters()))


def recover_factorial(seed, roles, output, removed=REMOVED):
    removed = resolve_removed(removed)
    dense = dense_initial(seed)
    compact, retained, axes = compact_initial(dense, removed)
    expected = state_pin(dense), state_pin(compact)
    train = roles[FIT_ROLES[0]]
    schedule = list(range(len(train))) * (UPDATES // len(train))
    result, models, calibration = {}, {}, {}
    for arm in ARMS:
        model = compact if arm.compact else dense
        plan = scales = None
        if arm.low_bit:
            plan = calibration_plan(model, arm, removed, train)
            initial = calibrate(model, arm, removed, train, plan, expected_sha256=digest(plan))
            scales = calibration_state(initial, arm, removed, plan)
        else:
            initial = deepcopy(model)
        selected, details = recover(initial, arm, roles, schedule, output / arm.name)
        if arm.low_bit and calibration_state(selected, arm, removed, plan) != scales:
            raise ValueError("Recovery changed the train-only frozen calibration")
        models[arm.name] = selected
        calibration[arm.name] = plan, scales
        result[arm.name] = dict(details, calibration=plan, calibration_sha256=scales,
                                mapped_initial_state_sha256=expected[int(arm.compact)])
    if (state_pin(dense), state_pin(compact)) != expected:
        raise ValueError("The four arms shared mutable initialization")
    return models, calibration, dict(arms=result, removed=list(removed), compact_width=128 - len(removed),
                                     retained=retained, affected_axes=axes,
                                     budget=UPDATES, selection_steps=VALIDATE_AT, schedule=schedule,
                                     gradient_equivalence=gradient_equivalence(dense, compact, retained, axes, train[0], removed=removed))
