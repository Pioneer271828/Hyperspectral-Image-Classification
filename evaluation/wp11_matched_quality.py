"""Score the frozen WP11 routes on their original, released devval centers."""

import json

import torch

from evaluation.classification_metrics import classification_metrics
from evaluation.wp11_released_stream import comparison_roster, publication
from inference.wp11_call_budget import authenticated, pin_named, require
from research_runtime import tensor_hash
from transfer.development_training import validate
from transfer.registered_development import _released_record


VIEWS = ("stride1", "stride2", "stride4", "range_le1000nm")
CLASS_IDS = list(range(1, 10))


def original_devval(setup):
    path, pin = pin_named(setup["protected"], "development.json")
    require(pin == comparison_roster()["development_sha256"], "Foreign development role in the model archive")
    manifest = json.loads(authenticated(path, pin))
    require(manifest["dataset"] == "xuzhou" and manifest["version"] == 1
            and manifest["excluded"] == "all_non_development_observations_and_original_GT",
            "The scoring package must be the original development-only release")
    record, plan = manifest["record"], manifest["plan"]
    _released_record(record)
    validate(record, plan)
    require(record["classes"] == CLASS_IDS, "Wrong class axis")
    support = record["validation_support"]
    tiles = {str(row["id"]): row["box"] for row in record["roles"] if row["role"] == "devval"}
    requests = setup["requests"]
    bindings = {(row["band"], str(row["parent"])) for row in requests}
    require(len(requests) == len(bindings) == 20 and bindings == {(band, key) for band in VIEWS for key in tiles},
            "Requests must cover the five original development blocks and four frozen views")
    masks = {}
    for key, (y0, y1, x0, x1) in tiles.items():
        width = x1 - x0
        positions, labels = [], []
        for index, label in zip(support["indices"], support["labels"], strict=True):
            y, x = divmod(index, plan["shape"][1])
            if y0 <= y < y1 and x0 <= x < x1:
                positions.append((y - y0) * width + x - x0)
                labels.append(label)
        masks[key] = (torch.tensor(positions, dtype=torch.int64), torch.tensor(labels, dtype=torch.int64),
                      (y1 - y0) * width)
    require(sum(len(values[0]) for values in masks.values()) == 45, "Wrong original devval population")
    return masks


def probabilities(journal, seq, endpoint):
    packet = torch.load(journal / f"{seq:012}.result.pt", map_location="cpu", weights_only=True)
    predicted = packet["predictions"]
    require(packet["record"]["heads"] == endpoint["heads"] == [tensor_hash(h) for h in predicted]
            and packet["record"]["seq"] == seq and packet["record"]["status"] == "published",
            "Prediction bytes differ from the completed deployment receipt")
    return predicted


def metrics(truth, prediction):
    row = classification_metrics(truth.numpy(), prediction.numpy(), CLASS_IDS)
    matrix = row["confusion_matrix"]
    correct = [matrix[i][i] for i in range(len(CLASS_IDS))]
    support = [r["support"] for r in row["per_class"]]
    require(support == [5] * 9, "Each view must retain the same original five labels per class")
    return dict(oa=row["oa"], aa=row["aa"], per_class_correct=correct, per_class_support=support,
                per_class_recall=[r["recall"] for r in row["per_class"]], confusion=matrix)


def score(case, setup, lanes, *, masks=None):
    """Compare fused forecasts per view and preserve the exact frozen route endpoint."""
    masks = original_devval(setup) if masks is None else masks
    binding = publication(case)
    originals = {
        lane: json.loads(authenticated(case / f"round-0-{lane}.json", binding[f"archived_{lane}_sha256"]))
        for lane in ("full", "light")
    }
    require(all(row["classification_scope"] == "existing devval only" and row["input_hash"] == setup["input_hash"]
                for row in originals.values()), "Archived metrics have a foreign role or population")
    views = {band: {"truth": [], "full": [], "light": [], "direct": []} for band in VIEWS}
    for seq, request in enumerate(setup["requests"]):
        tensors = {name: probabilities(directory, seq, rows[seq]) for name, (directory, rows) in lanes.items()}
        events = {name: rows[seq] for name, (_, rows) in lanes.items()}
        require(len({row["input_sha256"] for row in events.values()}) == 1,
                "Deployment lanes used a different input")
        endpoint = events["direct"]["route"]
        require(endpoint in ("full", "light") and len(tensors[endpoint]) == len(tensors["direct"])
                and all(torch.equal(a, b) for a, b in zip(tensors[endpoint], tensors["direct"], strict=True)),
                "Direct execution changed the selected frozen endpoint")
        index, truth, pixels = masks[str(request["parent"])]
        view = views[request["band"]]
        view["truth"].append(truth)
        for arm, predicted in tensors.items():
            require(tuple(predicted[0].shape) == (pixels, len(CLASS_IDS)), "Frozen output does not match devval geometry")
            view[arm].append(predicted[0][index].argmax(dim=1) + 1)
    scores = {}
    for band, values in views.items():
        truth, full, light, direct = (torch.cat(values[k]) for k in ("truth", "full", "light", "direct"))
        measured = {name: metrics(truth, guess) for name, guess in (("full", full), ("light", light), ("direct", direct))}
        differences = []
        a, b = full == truth, direct == truth
        for cls in CLASS_IDS:
            member = truth == cls
            gained = int((member & b & ~a).sum())
            lost = int((member & a & ~b).sum())
            require(gained - lost == measured["direct"]["per_class_correct"][cls-1] -
                    measured["full"]["per_class_correct"][cls-1], "Paired counts differ from confusion totals")
            differences.append(dict(class_id=cls, support=int(member.sum()), gained_correct=gained, lost_correct=lost,
                                    full_correct=int((member & a).sum()), routed_correct=int((member & b).sum())))
        scores[band] = dict(measured, paired_classes=differences,
                            full_legacy_confusion_equal=measured["full"]["confusion"] == originals["full"]["metrics"][band]["confusion"],
                            light_legacy_confusion_equal=measured["light"]["confusion"] == originals["light"]["metrics"][band]["confusion"])
    return dict(scope="original_existing_devval_only", scored_unique_points=45, band_views=len(VIEWS),
                deployment_protection="requires_independent_confirmation",
                lowest_observed_class_support=5, output_head="fused_only_on_light_route", views=scores,
                new_labels_read=0, raw_gt_reads=0, query_reads=0, optimizer_updates=0)
