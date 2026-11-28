"""Register and replay an authenticated, frozen WP06/WP08 donor intervention."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import wp06_frozen_donor as donor
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_released_points import bind
from transfer.native_released_preflight import open_bank
from transfer.native_released_real import ReleasedBankValidation, registered_case
from transfer.native_scale_observation import from_bank


PROTOCOL = ROOT / "docs/references/wp06-wp08-frozen-donor-protocol.json"
PAVIA_ROLES = "c61a2b0223fdefb6debbcf4a809168c7aec7ae0d1ee73b57f441f81fe6995fee"
PAVIA_ROLE_INDEX = "8c5d0528b2a9b0f59d2ecc10994f590b82764b3c6bc43b74ecc346a1f8ed2f37"
PAVIA_MODEL = dict(latent_channels=64, adapter_embed_dim=32, norm_type="group_norm", graph_mode="learned",
                   alph=.8, region_residual_mode="none", coverage_mode="none", interaction_mode="none")
PAVIA_ALTERNATIVES = ("low_weight", "random:64", "random:512", "random:2048")
HEADS = donor.HEADS
require = donor.require


def validate_data(data, sha):
    require(hashlib.sha256(data).hexdigest() == sha, "Original member differs from its pinned SHA-256")
    return data


def checked(path, sha):
    return validate_data(path.read_bytes(), sha)


def unpack_member(source, name, sha=None):
    part = source.getmember(name)
    require(part.isfile() and part.size <= 16_000_000, "A bounded original member is required")
    content = source.extractfile(part).read()
    return content if sha is None else validate_data(content, sha)


def csv_at(path, sha):
    return list(csv.DictReader(io.StringIO(checked(path, sha).decode())))


def outputs(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


@dataclass(frozen=True)
class Scene:
    dataset: str
    bank: object
    rows: tuple
    models: dict
    identity: dict


def pavia(project, sources, seeds):
    runs = project / "runs"
    archive = project / "backups/paper-a-three-scene-source-20261127"
    publication = {"path": str(runs / "wp02-paviau-bank-nov18.json"), "sha256": sources["publication"]}
    bank, _, _ = open_bank(runs, "paviaU", publication=publication)
    require(bank.pin["sha256"] == sources["bank"], "Current PaviaU bank is outside the approved release")
    rows = tuple(r for r in bank.role_rows("devval") if r["samples"])

    role_archive = archive / "roles.tar.gz"
    require(hash_file(role_archive) == PAVIA_ROLES, "Prior regional intervention role archive changed")
    with tarfile.open(role_archive) as original:
        roles = json.loads(unpack_member(original, "index.json", PAVIA_ROLE_INDEX))
    historical = roles["releases"]["paviaU"]
    prior = [row for row in historical["release"]["rows"] if row["role"] == "devval" and row["samples"]]
    identity = lambda row: (row["id"], row["box"], row["samples"])
    require(list(map(identity, rows)) == list(map(identity, prior)) and len(rows) == 17,
            "Prior frozen deletion and current released point roster differ")
    for row in rows:
        old = roles["files"][f"paviaU/tile-{row['id']}.npy"]["sha256"]
        actual = bank.members[row["id"]]["content"]["npy_sha256"]
        require(old == actual, "Published tile values differ from the old deletion input")

    capsule = archive / "PaviaU-capsule.tar.gz"
    require(hash_file(capsule) == sources["capsule"], "Original PaviaU source capsule differs")
    models = {}
    with tarfile.open(capsule) as evidence:
        index = json.loads(unpack_member(evidence, "index.json", sources["archive_index"]))
        for seed in seeds:
            name = f"paviaU-s{seed}-native"
            step = index["cases"][name]["selected"]
            require(step == sources["selected"], "Wrong selected PaviaU endpoint")
            pin = index["files"][f"execution/{name}/stages/{step:06d}/state.pt"]["sha256"]
            require(pin == sources["previous_selected_checkpoints"][str(seed)],
                    "Checkpoint differs from the historical portable restoration")
            data = unpack_member(evidence, "objects/" + pin, pin)
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            with torch.random.fork_rng(devices=[]):
                model = MultiDatasetVCASAHGCN({"paviaU": 9}, **PAVIA_MODEL)
            model.load_state_dict(state["model"], strict=True)
            model.backbone.adapter.cache_attention = False
            models[seed] = model.eval().requires_grad_(False), {"checkpoint": pin, "step": step}
    return Scene("paviaU", bank, rows, models, dict(authority=sources["publication"], bank=sources["bank"],
                 old_roles_index=PAVIA_ROLE_INDEX, original_points_and_block_bytes_exact=True))


def xuzhou(project, preflight, sources, seeds):
    runs = project / "runs"
    original = json.loads(checked(preflight, sources["preflight"]))
    require(original["graph_scale"] == sources["graph_scale"] and original["labels_added"] == 0,
            "Original scale-16 release metadata differs")
    case = registered_case(original, "xuzhou/64/1/radius1", engineering=False)
    validation = ReleasedBankValidation(runs, original, case)
    bank, _, _ = open_bank(runs, "xuzhou")
    require(bank.pin == original["bank"] and bank.pin["sha256"] == sources["bank"],
            "Original scale-16 authority differs")
    rows = tuple(r for r in bank.role_rows("devval") if r["samples"])
    roster = digest(sorted(point for row in rows for point in row["samples"]))
    require(roster == original["point_set"]["devval"], "Scale-16 roster differs from current development points")
    models = {}
    for seed in seeds:
        capsule = project / f"backups/wp07-scale16-fixed-radius-live-20261128/xuzhou-{seed}-1-radius1.tar.gz"
        require(hash_file(capsule) == sources["checkpoint_archives"][str(seed)], "Original scale-16 endpoint changed")
        with tarfile.open(capsule) as memory:
            resume = json.loads(unpack_member(memory, "resume.json"))
            spec = json.loads(unpack_member(memory, "registration.json", resume["registration"]["sha256"]))
            raw = unpack_member(memory, "resume.pt", resume["checkpoint"]["sha256"])
        packet = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        step = packet["selected"]["step"]
        require(spec["arm"] == "radius1" and spec["seed"] == seed and spec["bank"] == bank.pin
                and spec["registered_graph_scale"] == sources["graph_scale"]
                and spec["point_set"] == original["point_set"] and spec["factor"] == 1
                and packet["registration"] == digest(spec)
                and step == resume["selected"] == sources["selected"], "Wrong scale-16 frozen case")
        model = validation.model_factory(validation.baseline(seed), "radius1", spec["module_seed"])
        model.load_state_dict(packet["selected"]["state"], strict=True)
        require(state_hash(model) == resume["state"], "Original scale-16 selected state differs")
        models[seed] = model.eval().requires_grad_(False), dict(checkpoint=resume["checkpoint"]["sha256"],
                                                              step=step, state=resume["state"])
    return Scene("xuzhou", bank, rows, models, dict(authority=sources["preflight"], bank=sources["bank"],
                original_points_exact=True))


def old_scales(paths, source):
    heads = csv_at(paths / "heads.csv", source["history_scale_heads"])
    audit = json.loads(checked(paths / "case-audit.json", source["history_scale_cases"]))
    cases = {row["case"]: row for row in audit["cases"]}
    result = []
    for seed in (64, 512, 2048):
        one, two = [cases[f"xuzhou/{seed}/1/radius{radius}"] for radius in (1, 2)]
        require(one["initial_state"] == two["initial_state"], "Archived radius variants lack a shared initialization")
        per = [dict(seed=seed, head=h["head"], arm=h["arm"], n=int(h["n"]), correct=int(h["correct"]),
                    selected_step=int(h["selected_step"])) for h in heads
               if int(h["seed"]) == seed and h["band"] == "full"]
        require(len(per) == 6 and all(r["n"] == 45 for r in per), "Archived radius denominators differ")
        result.extend(per)
    return result


def old_deletion(paths, source):
    graph = csv_at(paths / "graph-and-cost.csv", source["history_deletion"])
    heads = csv_at(paths / "three-heads.csv", source["history_deletion_baseline"])
    seen = defaultdict(dict)
    for row in graph:
        key = int(row["seed"]), row["unit"]
        require(row["arm"] not in seen[key], "Duplicate historical deletion arm")
        seen[key][row["arm"]] = row["status"]
    strict = {key for key, arms in seen.items() if all(arms.get(name) == "strict" for name in PAVIA_ALTERNATIVES)}
    require(len(seen) == 51 and len(strict) == 25, "Wrong historical strict subset")
    totals = {(int(row["seed"]), row["head"]): int(row["correct"]) for row in heads if row["arm"] == "none"}
    require(len(totals) == 9, "Wrong historical original head denominators")
    return strict, totals


def observed_row(index, label, cell, layer, geometry, tape, protocol):
    planned = donor.match(cell, tape[0], geometry, protocol["matching"])
    known = tape[1]
    if planned["reason"] == "qualified":
        reachable, unreachable, common = planned["regions"]
        def unanimous(region):
            labels = known.get(region, {})
            return next(iter(labels)) if len(labels) == 1 else None
        planned["supported_classes"] = [unanimous(region) for region in (reachable, unreachable, common)]
    return dict(index=index, label=int(label), cell=cell, selection=planned,
                baseline=layer.logits[:, cell].tolist())


def planned_block(block):
    return dict(**{key: value for key, value in block.items() if key != "rows"},
                rows=[{key: value for key, value in row.items() if key not in ("baseline", "arms", "controls", "dose")}
                      for row in block["rows"]])


def experiment(args, protocol, commit, plan):
    sources = protocol["sources"]
    seeds = protocol["seeds"]
    project = args.project.resolve(strict=True)
    strict, pavia_history = old_deletion(args.prior_deletion, sources["paviaU"])
    scale = old_scales(args.prior_scale, sources["xuzhou"])
    published = (pavia(project, sources["paviaU"], seeds), xuzhou(project, args.preflight, sources["xuzhou"], seeds))
    current, private = {}, []
    expected_blocks = None if plan is None else {
        (item["scene"], item["seed"], item["unit"]): item for item in plan["registrations"]}
    for scene in published:
        current[scene.dataset] = scene.identity
        require(Counter(k for row in scene.rows for _, k in row["samples"]) == dict.fromkeys(range(1, 10), 5),
                "Expected only the fixed 45 points with five per known class")
        for seed, (model, state) in scene.models.items():
            before = state_hash(model)
            original_totals = Counter()
            for ordinal, row in enumerate(scene.rows, 1):
                scene.bank.verify_authority(scene.bank.pin)
                actual, row = from_bank(scene.bank, "devval", row["id"], VIEWS["full"], 1, commit)
                points = bind(actual, row, commit, "devval")
                labels = [label for _, label in points.points]
                released = sum((list(other["samples"]) for other in scene.rows[:ordinal-1]), [])
                indices = range(len(released), len(released) + len(labels))
                layer = donor.capture(model, actual, commit, sources[scene.dataset]["graph_scale"])
                shape = actual.lattice.shape
                geometry = donor.graph_geometry(layer, shape)
                support = donor.classify_support(points.cells, labels, geometry[2])
                records = []
                for idx, label, cell in zip(indices, labels, points.cells, strict=True):
                    record = observed_row(idx, label, int(cell), layer, geometry, (shape, support), protocol)
                    original_totals.update(head for head, vector in zip(HEADS, record["baseline"], strict=True)
                                           if np.argmax(vector)+1 == label)
                    records.append(record)
                block = dict(scene=scene.dataset, seed=seed, unit=ordinal,
                             legacy_strict=scene.dataset == "paviaU" and (seed, f"t{ordinal:02d}") in strict,
                             checkpoint=state, observation=actual.receipt["observation"],
                             fingerprint=donor.fingerprint(model, layer), rows=records)
                if expected_blocks is not None:
                    require(planned_block(block) == expected_blocks.get((scene.dataset, seed, ordinal)),
                            "Site or source differs from pre-scoring registration")
                    for item in records:
                        if item["selection"]["reason"] == "qualified":
                            item["arms"], item["controls"], item["dose"] = donor.intervention(
                                model, scene.dataset, layer, item["cell"], item["selection"],
                                protocol["controls"]["closed_and_no_path_absolute_logit_tolerance"])
                private.append(block)
            require(state_hash(model) == before, "Read-only verification changed checkpoint tensors")
            expected = (pavia_history if scene.dataset == "paviaU" else
                        {(r["seed"],r["head"]):r["correct"] for r in scale if r["arm"] == "radius1"})
            require(all(original_totals[head] == expected[seed, head] for head in HEADS),
                    f"{scene.dataset} seed {seed} original predictions diverge from the approved archive")
    return current, private, scale


def design(records, identity, protocol, commit):
    plans = []
    coverage = defaultdict(Counter)
    for row in records:
        points = planned_block(row)
        plans.append(points)
        scope = f"{row['scene']}/{row['seed']}"
        coverage[scope].update(point["selection"]["reason"] for point in points["rows"])
    return dict(commit=commit, protocol=digest(protocol), scenes=identity, registrations=plans,
                coverage=coverage, real_updates=0, query_reads=0, raw_gt_reads=0)


def summarize(records, identity, scale, cfg):
    rows = defaultdict(list)
    for block in records:
        for point in block["rows"]:
            attached = dict(point, unit=block["unit"], legacy_strict=block["legacy_strict"])
            rows[block["scene"], block["seed"]].append(attached)
    reports = []
    for (scene, seed), all_points in sorted(rows.items()):
        eligible = [p for p in all_points if p["selection"]["reason"] == "qualified"]
        support = Counter(p["selection"]["reason"] for p in all_points)
        segments = {"qualified": eligible}
        for label in cfg["sources"][scene]["focus"]:
            segments[f"class_{label}"] = [p for p in eligible if p["label"] == label]
        if scene == "paviaU":
            segments["historical_strict_overlap"] = [p for p in eligible if p["legacy_strict"]]
        controls = {name: max((p["controls"][name] for p in eligible), default=None)
                    for name in ("unreachable","closed_replacement","local_sham")}
        features = []
        for label, points in segments.items():
            n = len(points)
            blocks = len({p["unit"] for p in points})
            semantic = [p for p in points if p["selection"]["supported_classes"][0] == p["label"]
                        and p["selection"]["supported_classes"][2] not in (None,p["label"])]
            row = dict(segment=label, count=n, blocks=blocks, knowledge_support=len(semantic),
                       knowledge_blocks=len({p["unit"] for p in semantic}), heads={})
            for hi, head in enumerate(HEADS):
                stats = row["heads"][head] = {}
                for arm, ref in donor.CONTRASTS.items():
                    if not n:
                        stats[arm] = None
                        continue
                    pre, post = [np.array([p["arms"][a][hi] for p in points]) for a in (ref, arm)]
                    y = np.array([p["label"] - 1 for p in points])
                    before, after = pre.argmax(1), post.argmax(1)
                    base_ok, test_ok = before == y, after == y
                    ind = np.arange(n)
                    pre_other, post_other = pre.copy(), post.copy()
                    pre_other[ind,y] = post_other[ind,y] = -np.inf
                    margin_delta = post[ind,y] - post_other.max(1) - pre[ind,y] + pre_other.max(1)
                    diff = np.abs(pre-post).max(1)
                    stats[arm] = dict(correct_before=int(base_ok.sum()), correct_after=int(test_ok.sum()),
                        improved=int((~base_ok&test_ok).sum()), harmed=int((base_ok&~test_ok).sum()),
                        net_correct=int(test_ok.sum()-base_ok.sum()), decision_changes=int((before!=after).sum()),
                        max_abs_logit_change=float(diff.max()), zero_response=int((diff==0).sum()),
                        mean_correct_margin_delta=float(margin_delta.mean()))
                if semantic:
                    select = {p["index"] for p in semantic}
                    semantic_mask = np.array([p["index"] in select for p in points])
                    here = np.array([p["arms"]["reachable"][hi] for p in points])
                    start = np.array([p["arms"]["original"][hi] for p in points])
                    cls = np.array([p["label"]-1 for p in points])
                    stats["supported_contradiction"] = dict(
                        drops=int((semantic_mask & (start.argmax(1)==cls) & (here.argmax(1)!=cls)).sum()),
                        mean_true_logit_change=float((here[np.arange(n),cls] - start[np.arange(n),cls])[semantic_mask].mean()))
            features.append(row)
        reports.append(dict(scene=scene, seed=seed, total=len(all_points), reasons=support,
                            control_max=controls, segments=features))
    return dict(scene_binding=identity, cases=reports, old_scale_results=scale,
                old_deletion_comparison="same checkpoint, original devval release + labeled block membership; deletion metrics remain separate",
                real_updates=0, query_reads=0, raw_gt_reads=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "evaluate"))
    for name in ("project","preflight","prior-deletion","prior-scale","out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--expected-commit", required=True)
    p.add_argument("--plan", nargs=2, metavar=("PATH","SHA256"))
    args = p.parse_args()
    require((args.plan is None) == (args.mode == "register"), "Evaluate requires the original immutable plan SHA")
    code = code_snapshot()
    require_frozen_code(code)
    require(sys.platform == "linux" and not torch.cuda.is_available() and args.expected_commit == code["commit"],
            "Use the registered CPU checkout")
    folder = external_directory(args.out)
    require(folder.is_relative_to(Path("/dev/shm")) and not folder.exists(), "Choose a new LXC tmpfs directory")
    protocol = json.loads(PROTOCOL.read_bytes())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.plan:
        plan = json.loads(checked(Path(args.plan[0]), args.plan[1]))
        require(plan["commit"] == code["commit"] and plan["protocol"] == digest(protocol),
                "The plan is bound to another final source")
    else:
        plan = None
    with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen inference only")):
        scenes, records, scale = experiment(args, protocol, code["commit"], plan)
    contract = design(records, scenes, protocol, code["commit"])
    if plan is not None:
        require(contract == plan, "Reconstructed selection or exact source identity differs")
    require_frozen_code(code)
    folder.mkdir()
    if plan is None:
        outputs(folder / "plan.json", contract)
        outputs(folder / "coverage.json", contract["coverage"])
        print(json.dumps(contract["coverage"], sort_keys=True))
    else:
        outputs(folder / "private.json", records)
        outputs(folder / "summary.json", summarize(records, scenes, scale, protocol))
        print(json.dumps(dict(commit=code["commit"], qualified=sum(x.get("qualified", 0) for x in contract["coverage"].values()),
                              sets=len(contract["coverage"]), real_updates=0), sort_keys=True))


if __name__ == "__main__":
    main()
