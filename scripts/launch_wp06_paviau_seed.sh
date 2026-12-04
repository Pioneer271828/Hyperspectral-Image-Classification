#!/usr/bin/env bash
# Invoke from the frozen production checkout, passing a single independent release.
set -euo pipefail
seed=${1:?seed required}
approval_sha=${2:?reviewer-issued approval digest required}
case "$seed" in 64|512|2048) ;; *) exit 2 ;; esac
producer=84faa03ab413324b337d3fd1f525fbda451afde4
plan_sha=f4a197f27acb0c65b2ed42fdec52b3d475698a7063f04d32858b7baf67a32d35
runs=/home/lbx/hsi-pioneer271828/runs
root=$runs/wp06-paviau-compact-20261204
dest=$root/paviaU-$seed
plan=$root/plan-compact-binned.json
approval=$root/approval-seed$seed.json
python=/home/lbx/hsi-pioneer271828/envs/hsi/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=GPU-b8dd997d-95e3-69ed-1952-e420e98bd236
test "$(git rev-parse HEAD)" = "$producer"
test -z "$(git status --porcelain --untracked-files=all)"
printf '%s  %s\n' "$plan_sha" "$plan" "$approval_sha" "$approval" \
    85896caf9fe15aba7d24ae67a85ef1a26148cbc4676ce8e3a7a87a8a372336d6 "$runs/wp08-compact-v4-2417-20261202/proposal.json" | sha256sum -c -
exec 9>"$root/wp06-queue.lock"
flock -n 9 || { echo "WP06 queue in use" >&2; exit 1; }
if [[ -f "$dest/independent.json" ]]; then
    echo "Independent audit already exists for $seed" >&2
    exit 1
fi
if [[ "$seed" != 64 ]]; then test -s "$root/paviaU-64/independent.json"; fi
cli=("$python" -B scripts/run_wp06_fixed_masks.py --runs "$runs" --expected-commit "$producer")
common=(--compact-journal --plan "$plan" "$plan_sha" --approval "$approval" "$approval_sha" --group "paviaU/$seed" --out "$dest")
for norm in retained fixed_row_mass; do
    for arm in full important low_weight random_67242 random_67243; do
        place=$dest/$norm/$arm
        if [[ -f "$place/completed.json" ]]; then continue; fi
        for phase in prefix resume completed; do
            case "$phase" in
                prefix) goal=30 ;;
                resume|completed) goal=150 ;;
            esac
            if [[ "$phase" != completed && -f "$(printf '%s/compact-%04d.json' "$place" "$goal")" ]]; then continue; fi
            echo "$seed $norm $arm $phase"
            result=$("${cli[@]}" stage "${common[@]}" --arm "$arm" --normalization "$norm" --phase "$phase")
            echo "$result"
            "$python" -c 'import json,sys; r=json.loads(sys.argv[1]); sys.exit(int(r.get("status")=="waiting_storage" or r["cursor"]!=int(sys.argv[2]) or (sys.argv[3]=="completed" and r["updates"]!=0)))' "$result" "$goal" "$phase"
        done
    done
done
"${cli[@]}" audit "${common[@]}"
sha256sum "$dest/independent.json"
