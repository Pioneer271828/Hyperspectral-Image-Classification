"""Project the frozen delivery records into a version-bound OSS reuse matrix."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "docs/references/oss-reuse-evidence-20261128.json"
STATUS = "docs/architecture/current-status.json"
NAVIGATION = "docs/architecture/module-map.json"
OSS = "docs/references"
REVISION = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")
WORK_PACKAGE = re.compile(r"WP(?:0[1-9]|1[0-2])(?!\d)")
LOCAL_FILE = re.compile(r"(?:[\w.-]+/)*[\w.-]+\.(?:py|json|sh|ya?ml|toml)\b")
TEST_MODULE = re.compile(r"\b(test_\w+)\b")
USER_PATH = re.compile(r"(?:[A-Za-z]:[/\\](?:Users[/\\][^/\\\s]+|E2E_VCA)|/home/[^/\s]+)[^\s`，；，）]*")
HARDWARE_ID = re.compile(r"\bGPU-[0-9a-fA-F-]{32,36}\b")


def git(*args, input_text=None):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, input=input_text, encoding="utf-8",
    )


def document(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def sorted_unique(values):
    return sorted(set(values))


def redact(text):
    # Keep the scientific boundary without copying machine paths or device IDs.
    return HARDWARE_ID.sub("[device ID]", USER_PATH.sub("[local path]", text))


def report_symbols(report, files):
    if report not in files:
        return [], []
    text = (ROOT / report).read_text(encoding="utf-8-sig")
    found = sorted_unique(
        [m.lstrip("./") for m in LOCAL_FILE.findall(text)]
        + [f"tests/{name}.py" for name in TEST_MODULE.findall(text)]
    )
    tests = [p for p in found if p in files and p.startswith("tests/")]
    paths = [
        p for p in found if p in files and not p.startswith(("tests/", "docs/", "research/"))
    ]
    return paths, tests


def existing_paths(paths, files):
    return [path for path in paths if path.rstrip("/") in files]


def source_state(entry):
    if entry.get("outcome") in {"license_blocked", "license_restricted"}:
        return "permission_unconfirmed_or_restricted"
    if entry.get("outcome") == "diagnostic_only_failed_numeric":
        return "executed_negative"
    if entry.get("upstream_executed") not in (None, False, "not_run"):
        return "isolated_execution"
    if entry.get("outcome") in {"incompatible_environment", "different_duty"}:
        return "reviewed_incompatible"
    if entry.get("commit"):
        return "source_reviewed"
    return "source_unconfirmed"


def candidate_catalog(closeout, priority, initial, earlier_inventory, config):
    records = []
    pri = {entry["repository"]: entry for entry in priority["priority"]}
    for entry in closeout["entries"]:
        repository = entry["repository"]
        earlier = pri.get(repository, {})
        # These four source records preserve the exact OSS-A pins and file scope.
        license_info = earlier.get("license") or {
            "path": entry.get("license_path"), "value": entry.get("license"),
            "scope": entry.get("license_text_evidence"),
        }
        files = earlier.get("files") or entry.get("remote_files_sha256", {})
        file_names = set(files) | set(entry.get("connector_git_blobs") or {})
        state = source_state(entry)
        if earlier.get("used") and earlier.get("executed") is not False:
            state = "isolated_execution"
        records.append(dict(
            repository=repository, revision=earlier.get("sha") or entry.get("commit"),
            review_state=state, decision=entry["outcome"], boundary=entry["decision"],
            paper=earlier.get("paper") or entry.get("paper"),
            association=earlier.get("officiality") or entry.get("association"),
            license=license_info, reviewed_paths=sorted(file_names),
            tested_entrypoints=entry.get("tests_named_in_fixed_tree", []),
            executed=earlier.get("used") or entry.get("upstream_executed", "not_run"),
            source_record=f"{OSS}/oss-a-priority-source-review.json" if earlier
            else f"{OSS}/oss-c-source-closeout.json",
            report_evidence="historical_source_review_and_any_explicit_isolated_execution",
        ))

    completed = {record["repository"] for record in records}
    for entry in initial["entries"]:
        if entry["repository"] in completed:
            continue
        records.append(dict(
            repository=entry["repository"], revision=entry.get("commit"),
            review_state="initial_inventory_only", decision="uninvestigated",
            boundary=entry["reason"],
            license={"path": entry.get("license_path"), "metadata_label": entry.get("license_api_label")},
            reviewed_paths=[], executed=False,
            source_record=f"{OSS}/completed-module-oss-review-20261113.json",
            report_evidence="historical_search_only",
        ))

    # Earlier research searches can explain why a source was never eligible.
    for entry in earlier_inventory["entries"]:
        if entry["id"] in completed:
            continue
        revision = entry.get("verified_commit")
        related = {
            "low_rank": ["LR"], "dynamic_routing": ["DY"], "early_exit": ["DY"],
            "quantization_early_exit": ["DY", "PTQ"], "curriculum": ["CUR"],
        }.get(entry["topic"], [])
        records.append(dict(
            repository=entry["id"], revision=revision,
            review_state="older_inventory" if revision else "source_unconfirmed",
            decision="reference_only" if revision else "uninvestigated",
            boundary=entry["reuse_boundary"], paper=entry.get("paper"), association=entry["kind"], families=related,
            license={"path": entry.get("license_path"), "spdx": entry.get("license_spdx"),
                     "scope": entry.get("license_scope")},
            reviewed_paths=[entry["readme_path"]] if entry.get("readme_path") else [],
            executed=entry["code_run"],
            source_record=f"{OSS}/research-code-inventory.json",
            report_evidence=entry["status"],
        ))

    # Later records extend prior scopes. Preserve earlier negative results and
    # version boundaries rather than replacing rows by repository name.
    for row in config["source_updates"]:
        records.append(dict(
            repository=row["repository"], revision=row["commit"],
            review_state=("executed_negative" if row["decision"] == "incompatible_environment"
                          else "reviewed_incompatible" if row["decision"] == "incompatible_role"
                          else "bounded_project_comparison"),
            decision=row["decision"], boundary=row["scope"],
            license={"path": row["license_path"], "spdx": row["license"]},
            reviewed_paths=row["files"], families=row["families"],
            source_record=row["receipt"],
            report_evidence="historical_scoped_evidence",
        ))
    for audit in config["integrated_audits"]:
        for repository in audit["upstream"]:
            original = next(row for row in records if row["repository"] == repository)
            audit_families = {
                "zhu-xlab/DOFA": ["M1", "M2"], "huggingface/pytorch-image-models": ["E2", "M7"],
            }.get(repository, audit["families"])
            records.append(dict(
                repository=repository, revision=original["revision"],
                review_state="independent_project_formula" if audit["id"] == "mita-region" else "bounded_project_comparison",
                decision=("optional_oracle" if repository == "zhu-xlab/DOFA"
                          else "reviewed_incompatible" if repository == "huggingface/pytorch-image-models"
                          else audit["decision"]),
                boundary=audit["evidence"], license=original["license"],
                reviewed_paths=original["reviewed_paths"],
                families=audit_families, source_record=CONFIG,
                audit_id=audit["id"], report_evidence=audit["scope"],
            ))
    return records


def family_keys(identifier, allowed):
    matches = re.findall(r"(?<![A-Za-z0-9])(?:M[1-8]|E[0-4][abc]?|C[01]|CUR|MON|MASK|LR|TQ|DY|PTQ|QAT)(?![A-Za-z0-9])", identifier)
    extra = []
    if "INT8" in identifier:
        extra.extend(("PTQ", "QAT"))
    if identifier.startswith(("E4-G4", "G4", "P4")):
        extra.append("E4a")
    if identifier.startswith(("BG-",)):
        extra.extend(("M3", "M5"))
    if identifier.startswith(("BN-", "BASE-", "NUM-")):
        extra.extend(("C0", "E0"))
    if identifier == "baseline":
        extra.append("C0")
    return sorted_unique(family for family in matches + extra if family in allowed)


def navigation_rows(index, old_index, families, files):
    prior = {row["id"]: row["family"] for row in old_index["navigation"]}
    result = []
    for key in ("modules", "experiment_gates"):
        for row in index[key]:
            identifier = row["id"]
            old_family = prior.get(identifier)
            matched = [old_family] if old_family in families else family_keys(identifier, families)
            paths = row.get("paths", [])
            tests = row.get("tests", [])
            usable_paths = existing_paths(paths, files)
            usable_tests = existing_paths(tests, files)
            result.append(dict(
                id=identifier, kind=key, families=matched, guide=row.get("guide"),
                paths=usable_paths, indexed_tests=usable_tests,
                unresolved_paths=sorted_unique(set(paths + tests) - set(usable_paths + usable_tests)),
                indexed_state=row.get("status"), index_tested_commit=row.get("tested_commit"),
            ))
    return result


def evidence_scopes(state, evidence, remaining):
    # Terms are navigation hints, while the linked report remains the evidence.
    combined = " ".join((state, evidence, remaining))
    scopes = []
    if any(term in combined for term in ("真实", "开发块", "真实集", "Xuzhou", "HongHu", "PaviaU")):
        scopes.append("real_scope_mentioned")
    if any(term in combined for term in ("合成", "synthetic", "夹具")):
        scopes.append("synthetic_scope_mentioned")
    return scopes or ["scope_in_linked_report"]


def ledger_rows(status, old_index, packages, nav_rows, families, catalog, files):
    historical = {(row["id"], row["report"]): row for row in old_index["ledger"]}
    result = []
    for ordinal, row in enumerate(status["modules"], 1):
        identifier = row["id"]
        report = row["report"]
        old = historical.get((identifier, report))
        roles = old["implementations"] if old else []
        wp_ids = sorted_unique(WORK_PACKAGE.findall(identifier))
        wp_rows = [packages[key] for key in wp_ids]
        direct_families = sorted_unique(role["family"] for role in roles) or family_keys(identifier, families)
        nearby_families = sorted_unique(f for wp in wp_rows for f in wp["families"])
        if not (direct_families or nearby_families):
            require(identifier.startswith("OSS-") or identifier == "仓库整合最终审查",
                    f"Unmapped delivery record {ordinal}: {identifier}")
            direct_families = ["C0"]
        effective_families = direct_families or nearby_families
        nav_matches = [nav for nav in nav_rows if set(nav["families"]) & set(effective_families)]
        own_paths, own_tests = report_symbols(report, files)
        fallback_paths = sorted_unique([p for wp in wp_rows for p in wp["paths"]]
                                       + [p for nav in nav_matches if nav["kind"] == "modules" for p in nav["paths"]])
        fallback_tests = sorted_unique([p for wp in wp_rows for p in wp["tests"]]
                                       + [p for nav in nav_matches if nav["kind"] == "modules" for p in nav["indexed_tests"]])
        evidence = row.get("evidence", "")
        remaining = row.get("remaining", "")
        candidates = sorted_unique(repo for family in effective_families for repo in families[family]["candidates"])
        candidate_refs = [source["id"] for source in catalog
                          if (set(source["families"]) & set(effective_families) if source.get("families")
                              else source["repository"] in candidates)]
        result.append(dict(
            ordinal=ordinal, id=identifier, state=row["state"],
            report=report, report_present=report in files, work_packages=wp_ids,
            mapping_basis=("oss_a_exact_record" if old else "delivery_id" if direct_families else "work_package_navigation"),
            families=effective_families, duties=[role["duty"] for role in roles],
            related_navigation_ids=[nav["id"] for nav in nav_matches if nav["kind"] == "modules"],
            entry_paths=own_paths or fallback_paths,
            entry_basis="paths_referenced_in_report" if own_paths else "module_navigation",
            report_named_tests=own_tests, related_test_entries=fallback_tests,
            reported_commit_tokens=sorted_unique(REVISION.findall(evidence)),
            historical_tested_revisions=old["recorded_tested_revisions"] if old else [],
            historical_scope_hints=evidence_scopes(row["state"], evidence, remaining),
            historical_evidence=redact(evidence), remaining=redact(remaining),
            candidate_ids=candidate_refs,
            reuse_decision="retain_existing_production_contract",
        ))
    return result


def matrix(head, config):
    old = document(f"{OSS}/oss-a-module-crosswalk.json")
    closeout = document(f"{OSS}/oss-c-source-closeout.json")
    priority = document(f"{OSS}/oss-a-priority-source-review.json")
    initial = document(f"{OSS}/completed-module-oss-review-20261113.json")
    earlier_inventory = document(f"{OSS}/research-code-inventory.json")
    paths = set(git("ls-files", "-z").split("\0")) - {""}
    directories = {p.as_posix() for path in paths for p in Path(path).parents if p != Path(".")}
    files_or_dirs = paths | directories
    families = {row["family"]: dict(row) for row in closeout["families"]}
    packages = {row["id"]: row for row in config["work_packages"]}
    for family in families.values():
        family["decision_now"] = "retain_native_contract_pending_any_compatible_independent_acceptance"
        family["additional_reference_files"] = config["family_reference_records"].get(family["family"], [])
        require(set(family["additional_reference_files"]) <= paths, f"Missing review file for {family['family']}")
    for later in config["source_updates"]:
        for family in later["families"]:
            candidates = families[family]["candidates"]
            if later["repository"] not in candidates:
                candidates.append(later["repository"])
    for audit in config["integrated_audits"]:
        for family in audit["families"]:
            for repository in audit["upstream"]:
                if repository not in families[family]["candidates"]:
                    # The joint scale/wave package spans two unrelated upstream roles.
                    if repository == "zhu-xlab/DOFA" and family in {"E2", "M7"}:
                        continue
                    if repository == "huggingface/pytorch-image-models" and family in {"M1", "M2"}:
                        continue
                    families[family]["candidates"].append(repository)
    catalog = candidate_catalog(closeout, priority, initial, earlier_inventory, config)
    for ordinal, row in enumerate(catalog, 1):
        row["id"] = f"source-{ordinal:02d}"

    for row in packages.values():
        require(set(row["paths"] + row["tests"]) <= paths, f"Missing package path: {row['id']}")
        require(set(row["families"]) <= families.keys(), f"Unknown family: {row['id']}")
    for row in config["integrated_audits"]:
        for path in row["paths"]:
            require(git("rev-parse", f"{head}:{path}").strip() == git("rev-parse", f"{row['commit']}:{path}").strip(),
                    f"Audit blob differs from accepted input: {path}")
        git("merge-base", "--is-ancestor", row["commit"], head)
    require({row["repository"] for row in catalog} >= {
        repository for family in families.values() for repository in family["candidates"]
    }, "A family references an unregistered source")
    for row in catalog:
        require(row["source_record"] in paths, f"Missing evidence pointer for {row['repository']}")

    index = document(NAVIGATION)
    status = document(STATUS)
    navigation = navigation_rows(index, old, families, files_or_dirs)
    ledger = ledger_rows(status, old, packages, navigation, families, catalog, paths)
    require(len({(row["id"], row["report"]) for row in ledger}) == len(ledger), "Duplicate delivery record")
    require(all(row["report_present"] and row["entry_paths"] for row in ledger), "Missing delivery report or entry")
    coverage = dict(ledger_rows=len(ledger), explicit_record_matches=sum(row["mapping_basis"] == "oss_a_exact_record" for row in ledger),
                    indexed_modules=len(index["modules"]), indexed_experiment_gates=len(index["experiment_gates"]),
                    prospective_entries=len(index["research_candidates"]), families=len(families), work_packages=len(packages),
                    source_evidence_rows=len(catalog), unique_upstream_repositories=len({row["repository"] for row in catalog}),
                    integrated_audits=len(config["integrated_audits"]),
                    rows_with_report_named_tests=sum(bool(row["report_named_tests"]) for row in ledger),
                    rows_with_report_named_entries=sum(row["entry_basis"] == "paths_referenced_in_report" for row in ledger),
                    rows_without_related_tests=sum(not (row["report_named_tests"] or row["related_test_entries"]) for row in ledger))
    return dict(
        schema=1, candidate=head, base=config["base"], coverage=coverage,
        input_hashes={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                      for p in sorted_unique([CONFIG, STATUS, NAVIGATION, *config["reviewed_prior"]]
                                             + [p for fs in config["family_reference_records"].values() for p in fs])},
        scope_notes=[
            "Status records preserve their original state and remaining work. Real/synthetic labels are mention flags.",
            "Paths and test entries are navigational pointers by default. They do not count as tests rerun for this matrix.",
            "Historical revision tokens are reported references; frozen test roles remain documented in the original report.",
            "No production replacement or new research result is inferred from the number of records.",
        ],
        families=list(families.values()), work_packages=list(packages.values()), source_evidence=catalog,
        integrated_audits=config["integrated_audits"], ledger=ledger, navigation=navigation,
        prospective=index["research_candidates"], candidate_selection=config["new_adaptation"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    require(sys.platform == "linux", "Run the matrix projection in the authorized Linux training container")
    head = git("rev-parse", "HEAD").strip()
    require(head == args.expected_commit and not git("status", "--porcelain"), "Expected clean candidate")
    config = document(CONFIG)
    git("merge-base", "--is-ancestor", config["base"], head)
    result = matrix(head, config)
    require(not git("status", "--porcelain"), "Checkout changed")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
