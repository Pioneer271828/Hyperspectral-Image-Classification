"""Read-only parity audit for the original spatial training observation paths."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import torch

from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code
from scripts.audit_wp02_real_role_isolation import bounded_io, preview, require
from transfer.development_block_probe import VIEWS
from transfer.native_released_preflight import open_bank, target_head_baseline
from transfer.native_scale_observation import forward, from_bank, head_hashes
from transfer.spatial_multiscale import initialize


OBSERVATION_PRODUCER = "wp02-bounded-retained-band-parity-v1"


def study(root, publication, scene):
    start = perf_counter()
    bank, _, intake = open_bank(root, scene, publication=publication)
    provider = preview(bank, root, scene, OBSERVATION_PRODUCER)
    model = initialize(target_head_baseline(intake.baseline, scene, 64), "off", 7385)
    graph_scale = 50 if scene == "paviaU" else 100
    train = bank.role_rows("devtrain")
    labeled = [row for row in train if row["samples"]]
    reads, routes = [], {}
    with bounded_io(bank, reads), torch.no_grad():
        for route, names in (("sparse", tuple(VIEWS)), ("coverage", ("central_gap", "matched_dispersed"))):
            for name in names:
                content, forward_rows, warm_hits = [], [], 0
                rows = train if route == "sparse" else labeled
                for row in rows:
                    event = dict(tile=row["id"], band=name, factor=1)
                    if route == "sparse":
                        actual, _ = from_bank(bank, "devtrain", row["id"], VIEWS[name], 1, OBSERVATION_PRODUCER)
                    else:
                        actual, labels, targets = provider.materialize("devtrain", event, OBSERVATION_PRODUCER)
                        saved = len(reads)
                        again, again_labels, again_targets = provider.materialize("devtrain", event, OBSERVATION_PRODUCER)
                        require((again is actual and again_labels is labels and again_targets is targets)
                                and saved == len(reads), "Warm retrieval reopened or changed the registered observation")
                        warm_hits += 1
                    receipt = actual.verify(OBSERVATION_PRODUCER,"devtrain")
                    content.append({key: receipt[key] for key in ("spectral", "coords", "bands", "observation", "namespace")})
                    if row["samples"]:
                        out, graph = forward(model, actual, OBSERVATION_PRODUCER, "devtrain", graph_scale=graph_scale)
                        forward_rows.append({"q": graph["q"], "a0": graph["a0"], "heads": head_hashes(out, actual)})
                routes[f"{route}/{name}"] = dict(observations=len(content), forwards=len(forward_rows),
                    warm_hits=warm_hits, points=sum(len(row["samples"]) for row in rows),
                    point_count_histogram=dict(Counter(str(len(row["samples"])) for row in rows)),
                    bands=len(actual.view.bands.band_ids), observations_sha256=digest(content),
                    graph_and_heads_sha256=digest(forward_rows))
    return dict(scene=scene, routes=routes, authorized_reads=len(reads),
                raw_gt_reads=0, query_reads=0, optimizer_updates=0,
                seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--pavia-publication", nargs=2, required=True, metavar=("PATH","SHA256"))
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit, "Unexpected source commit")
    root = args.runs.resolve(strict=True)
    raw = root.parent / "datasets"

    def prohibit_raw(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            require(not Path(os.fsdecode(args[0])).resolve().is_relative_to(raw), "Raw data open refused")

    sys.addaudithook(prohibit_raw)
    torch.set_num_threads(1)
    rows = [study(root, None, "xuzhou"),
            study(root, dict(zip(("path", "sha256"), args.pavia_publication, strict=True)), "paviaU")]
    print(json.dumps(dict(commit=code["commit"], scenes=rows), sort_keys=True))


if __name__ == "__main__":
    main()
