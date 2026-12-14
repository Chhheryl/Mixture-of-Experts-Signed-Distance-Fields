#!/bin/sh
# Full Thingi10K comparison of routers x Person A's expert banks at the final
# protocol (10,000 steps, 3 seeds, surface metrics). Tangent-plane and global-MLP
# results come from results/thingi10k_subset/final_10k.csv.
#
# Phase 1: a3 on all 10 meshes. Phase 2: a1 and a2 (about 10x the cost).
# Each bank uses the learning rate chosen on validation MAE by
# scripts/select_expert_lr.py (results/tuning/expert_lr_choice.json).
# One single-threaded process per (bank, mesh), JOBS at a time.
set -e
JOBS=${JOBS:-10}
OUT=results/thingi10k_subset/experts_10k
mkdir -p "$OUT"
ROUTERS="distance learned distance_modulated anchor_kernel"

lr_for() {
  python -c "import json; print(json.load(open('results/tuning/expert_lr_choice.json'))['choice']['$1'])"
}

run_bank() {
  bank=$1
  lr=$(lr_for "$bank")
  echo "$(date) start $bank (expert lr $lr)"
  for mesh in data/thingi10k_subset/meshes/*.stl; do
    slug=$(basename "$mesh" .stl)
    name="${bank}_${slug}"
    printf '%s\0' "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train_router_comparisons.py \
--mesh $mesh --methods $ROUTERS --experts $bank --expert-learning-rate $lr --shape-metrics \
--experiment-name experts_${bank}_10k --output $OUT/$name.csv \
--linear-output $OUT/${name}_linear.csv --curves-output $OUT/${name}_curves.csv \
> $OUT/$name.log 2>&1"
  done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' _
  echo "$(date) done $bank"
}

run_bank a3
# a1 and a2 together, so all JOBS slots stay busy.
lr1=$(lr_for a1); lr2=$(lr_for a2)
echo "$(date) start a1 (expert lr $lr1) and a2 (expert lr $lr2)"
for bank in a1 a2; do
  lr=$(lr_for "$bank")
  for mesh in data/thingi10k_subset/meshes/*.stl; do
    slug=$(basename "$mesh" .stl)
    name="${bank}_${slug}"
    printf '%s\0' "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train_router_comparisons.py \
--mesh $mesh --methods $ROUTERS --experts $bank --expert-learning-rate $lr --shape-metrics \
--experiment-name experts_${bank}_10k --output $OUT/$name.csv \
--linear-output $OUT/${name}_linear.csv --curves-output $OUT/${name}_curves.csv \
> $OUT/$name.log 2>&1"
  done
done | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' _
echo "$(date) done a1 a2"
