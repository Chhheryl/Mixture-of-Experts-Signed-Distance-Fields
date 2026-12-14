#!/bin/sh
# ShapeNet airplane comparison (data/shapenet_subset, 10 meshes from
# scripts/prepare_shapenet.py) at the final protocol: 10,000 steps, 3 seeds,
# surface metrics. Expert learning rates are the Thingi10K choices
# (results/tuning/expert_lr_choice.json); they were not re-tuned on ShapeNet.
#
# PHASE=base: global MLPs + every router with tangent planes and with a3
#             (the final_10k method set, plus a3).
# PHASE=mlp:  a1 and a2 with the distance, learned, distance-modulated and
#             anchor-kernel routers.
# One single-threaded process per (mesh, seed[, bank]); finished runs are skipped.
set -e
PHASE=${PHASE:-base}
JOBS=${JOBS:-4}
SEEDS=${SEEDS:-"0 1 2"}
OUT=results/shapenet_subset
mkdir -p "$OUT"

lr_for() {
  python -c "import json; print(json.load(open('results/tuning/expert_lr_choice.json'))['choice']['$1'])"
}

emit() {  # name, extra arguments
  name=$1; shift
  [ -f "$OUT/$name.csv" ] && return 0
  printf '%s\0' "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train_router_comparisons.py \
$* --shape-metrics --output $OUT/$name.csv --linear-output $OUT/${name}_linear.csv \
--curves-output $OUT/${name}_curves.csv > $OUT/$name.log 2>&1"
}

commands() {
  for mesh in data/shapenet_subset/meshes/*.obj; do
    slug=$(basename "$mesh" .obj)
    for seed in $SEEDS; do
      if [ "$PHASE" = base ]; then
        emit "base_${slug}_seed${seed}" --mesh "$mesh" --seeds "$seed" \
          --experts tangent a3 --expert-learning-rate "$(lr_for a3)" \
          --experiment-name shapenet_base_10k
      else
        for bank in a1 a2; do
          emit "${bank}_${slug}_seed${seed}" --mesh "$mesh" --seeds "$seed" \
            --methods distance learned distance_modulated anchor_kernel \
            --experts "$bank" --expert-learning-rate "$(lr_for "$bank")" \
            --experiment-name "shapenet_${bank}_10k"
        done
      fi
    done
  done
}

echo "$(date) start ShapeNet phase $PHASE"
commands | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' _
echo "$(date) done ShapeNet phase $PHASE"
