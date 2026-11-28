# Hyperspectral Image Classification

Research code for a VCA spectral adapter and CNN/HGCN dual-branch backbone.
The three research axes are region–pixel complementarity, cross-sensor adaptation,
and pruning/quantization, all with accuracy as the primary objective.

Primary Windows workspace: **`F:/E2E_VCA`**, branch **`codex/f-drive-primary`**. Read the [project handoff](research/项目开发交接_20261105.md) and [current status JSON](docs/architecture/current-status.json) before continuing. Historical pauses and native reload failures remain documented for their named versions; use the current status and latest user instructions for the active queue. Local original files are preserved outside Git as described in the [migration record](docs/guides/f-drive-primary.md).

## Current entry points

- [Current status](research/当前搭建状态与审查整改清单_20261102.md): the single human-readable status table, generated from [current-status.json](docs/architecture/current-status.json).
- [Delivery and branch guide](docs/guides/current-baseline.md): exact branch roles, integration boundaries and remote validation.
- [Module map](docs/architecture/module-map.json): code and test navigation; historical notes are evidence for their named versions.
- [Module OSS reuse decisions](docs/guides/module-reuse-decisions.md)
- [Native development Bank and coverage CLI](docs/guides/native-coverage-release.md)
- [WP12 real results and independent release review](docs/guides/wp12-real-release.md)
- [WP11 deployment cost and routing](docs/guides/wp11-deployment-cost.md)
- [Research master plan](research/研究内容整合与详细搭建测试计划_2026-10-28.md), [implementation plan](research/模块化搭建与测试消融实施计划_2026-10-28.md), and [mandatory scope](research/全量研究模块必测清单_20261104.md): design and experiment requirements.
- [Remaining scope and acceptance principles](research/研究内容整合与详细搭建测试计划_2026-10-28.md#remaining-scope-20261110) and [12 work packages](research/模块化搭建与测试消融实施计划_2026-10-28.md#remaining-plan-20261110): the 2026-11-10 planning revision. This documentation update does not resume implementation or training; execution state remains in the current status JSON.
- [Contributing](CONTRIBUTING.md) and [execution rules](AGENTS.md).

## Obtain the reviewed integration

```bash
git clone --branch main https://github.com/Pioneer271828/Hyperspectral-Image-Classification.git hsi
cd hsi
git status --short --branch
git rev-parse HEAD
```

Use `main` for reviewed batches after they merge. `codex/f-drive-primary` is
the retained day-to-day development branch and can have work in progress.
Use full history: several regression fixtures read immutable historical commits.
For a reported result, pin its tested SHA or immutable experiment tag instead of
using the latest branch tip. Branch and merge status must be read from the current
status and the corresponding PR; historical statements that main has not received
the integration or the VCA repair are not a current merge checklist. A merge does
not establish real-data accuracy or deployment speed acceptance.

## Validate remotely

All Python, dependency installation, checks and training run in the authorized
LXC via `ssh -p 1222 lbx@10.69.37.243`. As requested on 2026-11-09, use this endpoint
without trying `rmvision`. Windows is used for editing, reading files, Git and
SSH/SCP. Reuse the documented environment; see the [remote guide](docs/guides/remote-validation.md).

In a clean remote checkout, using its existing Python environment:

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/check_repository.py --expected-commit "$(git rev-parse HEAD)"
python -m unittest discover -s tests -v
MON3B_DEVICE=cuda python -m unittest discover -s tests -p test_monitoring_interventions.py -v
REPAIR_DEVICE=cuda python -m unittest discover -s tests -p test_vca_release_compatibility.py -v
```

[Automatic acceptance](.github/workflows/remote-validation.yml) targets a dedicated
self-hosted Linux training-container runner. Runner registration is pending;
workflow presence is not a successful CI run. It installs no dependencies, starts
no real-data training and uses no dataset or SSH secrets. Focused GPU acceptance
is an explicit manual dispatch option.

## Research evidence and boundaries

Results and remaining work live in the current status table. A module can be
implemented and tested while its accuracy hypothesis fails. Joint seen-scene
accuracy, few-shot transductive adaptation and strict unseen-sensor generalization
are separate claims. Dataset identities, label budgets, graph context, source
checkpoints, seeds, selection rules and numerical amendments belong to each
frozen experiment record.

Read the [current status JSON](docs/architecture/current-status.json) and the
corresponding integration PR for the scope, tested commit and evidence of each
delivery. Frozen experiment tags, producer checkouts and baseline model,
training and data defaults retain their registered identities.

Datasets, weights and raw run artifacts are stored outside checkouts and are not
shipped in Git. No compression or speed improvement follows merely from masks,
synthetic tests or theoretical operation counts.
