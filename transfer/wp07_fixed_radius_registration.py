"""Prepare the single Xuzhou factor-one scale-16 fixed-radius pair without optimizer authority."""
from copy import deepcopy

from transfer.development_block_probe import VIEWS
from transfer.native_released_real import FIXED_RADIUS_DESIGN, FIXED_RADII
from transfer.native_scale_campaign import read

SEEDS = (64, 512, 2048)
POINTS_PER_CLASS = [10] * 9
PLANNED_STEPS = 62
PAIRED_DEVICE = "GPU-0c958696-3721-4009-628f-befb0ef9b867"
PARENT_SHA = {
    "xuzhou": "bab1f7881873fe8aef0c50646a32c384a70536b6dff68647450e5ba4dc490238",
    "whu-honghu": "aeb32b1f9c972f7f92b93ee9e7faf3d09ede498064d32b5f2a5d9157cde1103a",
}


def require(check, message):
    if not check:
        raise ValueError(message)


def original_input(root, parent, scene):
    require(parent["sha256"] == PARENT_SHA[scene], "Not the pinned original development release")
    receipt = read(parent, root)
    require(receipt["scene"] == scene and receipt["status"] == "preflight_only"
            and receipt["draft"]["authorized_for_training"] is False and receipt["query_accessed"] is False
            and receipt["raw_gt_loaded"] is False, "Original development receipt scope differs")
    return receipt


def draft_from(original, parent):
    """Reuse the original phase calendar, release and order. Never mint an execution proof."""
    require(original["scene"] == "xuzhou" and parent["sha256"] == PARENT_SHA["xuzhou"],
            "Only the fixed Xuzhou cohort has a 372-step draft")
    entry = deepcopy(original)
    chosen = [row for row in original["draft"]["cases"] if
              (row["factor"], row["arm"]) == (1, "off")]
    require(len(chosen) == 3, "Original training schedules differ")
    rows = [dict(row, id=f"xuzhou/{row['model_seed']}/1/{arm}", arm=arm)
            for row in chosen for arm in FIXED_RADII]
    entry.update(design=FIXED_RADIUS_DESIGN, graph_scale=16, paired_device=PAIRED_DEVICE, original_preflight=parent)
    entry["views"] = [{k: v for k, v in row.items()
                       if k not in ("graphs", "initial_head_loss_equivalence_checks")}
                      for row in entry["views"] if row["factor"] == 1]
    entry["counts"] = {key: count for key, count in entry["counts"].items() if key.endswith("/1")}
    entry.pop("forward_median_seconds", None)
    entry["draft"] = dict(cases=rows, planned_updates=372, status="NOT_RUN", authorized_for_training=False,
                          fixed_devval=original["draft"]["fixed_devval"],
                          checkpoint_selection=original["draft"]["checkpoint_selection"])
    validate_real_draft(entry)
    return entry


def validate_real_draft(receipt):
    draft = receipt["draft"]
    cases = {row["id"]: row for row in draft["cases"]}
    require(len(cases) == len(draft["cases"]) == 6 and draft["planned_updates"] == 372
            and draft["authorized_for_training"] is False and receipt.get("paired_device") == PAIRED_DEVICE
            and receipt.get("original_preflight", {}).get("sha256") == PARENT_SHA["xuzhou"],
            "The six-case draft or shared physical device changed")
    for seed in SEEDS:
        arms = [cases.get(f"xuzhou/{seed}/1/{arm}") for arm in FIXED_RADII]
        require(all(arms), "The radius pair is incomplete")
        require({k:v for k,v in arms[0].items() if k not in ("id", "arm")} ==
                {k:v for k,v in arms[1].items() if k not in ("id", "arm")},
                "A paired schedule changed beyond its radius")
        row = arms[0]
        require(row["factor"] == 1 and row["model_seed"] == seed and row["planned_updates"] == PLANNED_STEPS
                and row["events"] == [0, 31, 62] and row["actual_updates"] == 0
                and row["train_exposures_per_class"] == POINTS_PER_CLASS and len(row["schedule"]) == PLANNED_STEPS
                and {event["band"] for event in row["schedule"]} == set(VIEWS), "Training budget or exposure changed")


def validate_parent(root, draft):
    parent = draft["original_preflight"]
    expected = draft_from(original_input(root, parent, "xuzhou"), parent)
    require(draft == expected, "Fixed-radius development receipt differs from the pinned original release")
