"""Verify authorized crops and replay fixed-graph development inputs."""

from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import torch

from createGraph.rdSLIC import LDA_SLIC
from joint_baseline import NAMES, graph_random_state
from joint_graph_aux_study import COUNTS, pinned, valid_sha
from model.VCASAHGCN import dense_assignment_to_sparse_tensor
from research_runtime import external_directory, hash_file, tensor_hash
from train_vca_multidataset import build_spatial_index


ROLE = "independent_development"
EXCLUSIONS = ("old_selection", "old_development", "formal_query")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def owned_file(root, relative):
    path = root / relative
    require(path.is_file() and path.resolve() == path and path.is_relative_to(root),
            f"Expected a regular, unaliased released file: {relative}")
    return path


def released_tensor(path, expected):
    require(valid_sha(expected) and hash_file(path) == expected, f"Changed released bytes: {path.name}")
    value = torch.load(path, map_location="cpu", weights_only=True)
    require(hash_file(path) == expected, f"Released bytes changed while reading: {path.name}")
    return value


def authorization(root, approval_sha, plan, plan_sha, train_root, provenance):
    root = external_directory(Path(root))
    approval = pinned(owned_file(root, "authorization.json"), approval_sha)
    expected = dict(schema="wp12_graph_aux_development_authority_v1", role=ROLE,
                    scope="synthetic" if plan["profile"] == "engineering" else "custodian_development",
                    plan_sha256=plan_sha, train_release_sha256=provenance["release_sha256"])
    require(set(approval) == set(expected) | {"window_sha256"}
            and all(approval[k] == v for k, v in expected.items()), "Wrong scoring authority or role")
    if plan["profile"] == "full":
        train_approval = pinned(owned_file(train_root, "independent-approval.json"),
                                provenance["independent_approval_sha256"])
        require(train_approval["window_release_sha256"] == approval["window_sha256"],
                "Scoring authority differs from the registered training approval")
    record = pinned(owned_file(root, "windows.json"), approval["window_sha256"])
    require(set(record) == {"schema", "role", "plan_sha256", "train_payload_sha256", "scenes"}
            and record["schema"] == "wp12_graph_aux_development_windows_v1" and record["role"] == ROLE
            and record["plan_sha256"] == plan_sha
            and record["train_payload_sha256"] == provenance["payload_sha256"]
            and tuple(record["scenes"]) == NAMES, "Window roster or binding differs")
    return root, approval["window_sha256"], record["scenes"]


def box(value, shape):
    require(isinstance(value, list) and len(value) == 4 and all(type(v) is int for v in value),
            "Expected an integer raster rectangle")
    top, bottom, left, right = value
    require(0 <= top < bottom <= shape[0] and 0 <= left < right <= shape[1],
            "Raster rectangle exceeds its registered grid")
    return bottom - top, right - left


def gap(a, b):
    return max(b[0] - a[1], a[0] - b[1], b[2] - a[3], a[2] - b[3])


def geometry(row, train, minimum_gap):
    fields = {"grid_id", "grid_shape", "train_box", "development_box", "exclusions",
              "class_ids", "points", "class_support", "observations_sha256", "labels_sha256", "graph"}
    require(set(row) == fields and isinstance(row["grid_id"], str) and row["grid_id"].strip(),
            "Expected registered source raster and complete window roster")
    shape = row["grid_shape"]
    require(isinstance(shape, list) and len(shape) == 2 and all(type(v) is int and v > 0 for v in shape),
            "Invalid source raster shape")
    train_box, development = row["train_box"], row["development_box"]
    require(box(train_box, shape) == (train["height"], train["width"]),
            "Train rectangle differs from the actual exposed train/selection tensor")
    hw = box(development, shape)
    require(min(hw) >= 2 and gap(train_box, development) >= minimum_gap,
            "Development observations cross the train/selection spatial buffer")
    excluded = row["exclusions"]
    require(set(excluded) == set(EXCLUSIONS) and all(isinstance(v, list) and v for v in excluded.values()),
            "Historical selection, development and formal query footprints are required")
    for role, rectangles in excluded.items():
        for rectangle in rectangles:
            box(rectangle, shape)
            require(gap(rectangle, development) >= minimum_gap
                    and (role != "formal_query" or gap(rectangle, train_box) >= 0),
                    f"Released observation leaks into an excluded {role} footprint")
    points = row["points"]
    require(isinstance(points, list) and all(type(p) is int and 0 <= p < shape[0] * shape[1] for p in points)
            and points == sorted(set(points)), "Duplicate or noncanonical development point IDs")
    top, bottom, left, right = development
    local = []
    for pixel in points:
        y, x = divmod(pixel, shape[1])
        require(top <= y < bottom and left <= x < right, "Development point lies outside its crop")
        local.append((y - top) * hw[1] + x - left)
    return hw, torch.tensor(local, dtype=torch.int64)


def normalization(train, development):
    low, high = train.min(), train.max()
    shift = -low if low < 0 else 0
    denominator = max((high + shift) - (low + shift), 1e-12)
    normalized = []
    for crop in (train, development):
        h, w = crop.shape[:2]
        spectral = ((crop + shift) - (low + shift)) / denominator
        normalized.append(torch.from_numpy(np.concatenate(
            (spectral, build_spatial_index(h, w)), axis=2).astype(np.float32)))
    return normalized, {"minimum": float(low), "maximum": float(high)}


def fixed_graph(projected, scale, seed):
    # Original graph builder on a single crop. Labels have already been applied
    # to the training projection. The SLIC / hypergraph receives no labels.
    previous = np.random.get_state()
    try:
        np.random.seed(seed)
        with graph_random_state(seed):
            generator = LDA_SLIC(projected, np.zeros(projected.shape[:2]), projected.shape[-1])
            assignment, _, adjacency, _ = generator.SLIC_Process(projected, scale=scale)
    finally:
        np.random.set_state(previous)
    q = dense_assignment_to_sparse_tensor(assignment, "cpu")
    a = torch.from_numpy(adjacency.astype(np.float32))
    require(q.shape[1] > 1 and a.shape == (q.shape[1], q.shape[1]) and torch.isfinite(a).all(),
            "Invalid or degenerate crop-local fixed graph")
    return q, a


def reconstruct(observations, item, scale):
    require(set(observations) == {"train", ROLE}, "Unexpected observation roles or label fields")
    raw_train, raw_dev = (observations[role] for role in ("train", ROLE))
    require(all(torch.is_tensor(v) and v.dtype == torch.float32 and v.ndim == 3
                and v.shape[-1] == item["bands"] and torch.isfinite(v).all() for v in (raw_train, raw_dev)),
            "Invalid or different released spectral axis")
    require(tuple(raw_train.shape[:2]) == (item["height"], item["width"]),
            "Released training observation shape differs")
    require(not torch.equal(raw_train, raw_dev), "Development observation repeats the training observation")
    train, dev = raw_train.numpy(), raw_dev.numpy()
    inputs, moments = normalization(train, dev)
    labels = item["train_samples_gt"].numpy()
    selected = labels > 0
    samples = train.reshape(-1, item["bands"])
    projection = LinearDiscriminantAnalysis().fit(samples[selected], labels[selected] - 1)
    graphs = []
    for crop in (train, dev):
        embeddings = projection.transform(crop.reshape(-1, item["bands"])).reshape(*crop.shape[:2], -1)
        graphs.append(fixed_graph(embeddings, scale, item["seed"]))
    return inputs, graphs, moments


def verify_windows(root, rows, items, plan, rules):
    windows = {}
    grids = set()
    config = plan["cases"][0]["settings"]["config"]["data"]
    for scene in NAMES:
        row, train = rows[scene], items[scene]
        hw, local = geometry(row, train, rules["spatial_buffer_pixels"])
        scale = config["pavia_superpixel_scale" if scene == "paviaU" else "superpixel_scale"]
        classes = COUNTS[scene]
        require(row["grid_id"] not in grids and row["class_ids"] == list(range(1, classes + 1))
                and all(type(v) is int for v in row["class_ids"])
                and type(train["seed"]) is int and 0 <= train["seed"] < 2**32
                and train["superpixel_scale"] == scale, "Wrong class order, repeated raster or fixed graph settings")
        grids.add(row["grid_id"])
        support = row["class_support"]
        require(isinstance(support, list) and len(support) == classes
                and all(type(v) is int and v >= 0 for v in support) and sum(support) == len(local),
                "Declared denominators differ from the authorized point roster")
        require(valid_sha(row["labels_sha256"]), "Independent label payload is not pinned")
        observations = released_tensor(owned_file(root, f"{scene}-observations.pt"), row["observations_sha256"])
        require(isinstance(observations, dict) and set(observations) == {"train", ROLE}
                and torch.is_tensor(observations[ROLE]) and observations[ROLE].shape[:2] == hw,
                "Actual development observation geometry differs")
        inputs, graphs, moments = reconstruct(observations, train, scale)
        train_inputs, dev_inputs = inputs
        (train_q, train_a), (dev_q, dev_a) = graphs
        graph = {role: {"Q": tensor_hash(q), "A": tensor_hash(a)}
                 for role, (q, a) in zip(("train", ROLE), graphs, strict=True)}
        require(torch.equal(train_inputs, train["net_input"]),
                "Actual training preprocessing cannot be reproduced from the isolated crop")
        require(row["graph"] == graph and graph["train"] == {"Q": tensor_hash(train["Q"]),
                                                             "A": tensor_hash(train["A"])},
                "Fixed graph bytes do not replay independently inside the authorized footprints")
        dev = dict(net_input=dev_inputs, Q=dev_q, A=dev_a, wavelengths=train["wavelengths"],
                   fwhm=train["fwhm"], superpixel_scale=scale)
        windows[scene] = dict(item=dev, local=local, row=row, preprocessing=moments,
                              input_sha256=tensor_hash(dev_inputs), graph=graph)
    return windows


def read_confirmed_labels(root, windows):
    """Open only pinned development label vectors after all input and freeze checks."""
    truth = {}
    for scene, window in windows.items():
        row = window["row"]
        payload = released_tensor(owned_file(root, f"{scene}-development-labels.pt"), row["labels_sha256"])
        require(isinstance(payload, dict) and set(payload) == {"role", "class_ids", "points", "labels"}
                and payload["role"] == ROLE and payload["class_ids"] == row["class_ids"]
                and payload["points"] == row["points"], "Label custody role, class order or exact point order differs")
        labels = payload["labels"]
        classes = COUNTS[scene]
        require(torch.is_tensor(labels) and labels.dtype == torch.int64
                and labels.shape == (len(window["local"]),)
                and torch.all((labels >= 1) & (labels <= classes)), "Invalid authorized development labels")
        require(torch.bincount(labels, minlength=classes + 1)[1:].tolist() == row["class_support"],
                "Observed class denominators differ from the locked roster")
        truth[scene] = labels
    return truth
