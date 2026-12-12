#!/bin/sh
# Global-MLP learning-rate x steps search on 3 Thingi meshes (seed 0).
# Selection uses the final validation MAE in the *_curves.csv files only.
set -e
MESHES="data/thingi10k_subset/meshes/105685_105685.stl data/thingi10k_subset/meshes/46579_46579.stl data/thingi10k_subset/meshes/73464_73464.stl"
mkdir -p results/tuning
for lr in 3e-4 1e-3 3e-3; do
  for steps in 3000 10000; do
    name="baseline_lr${lr}_s${steps}"
    python scripts/train_router_comparisons.py --mesh $MESHES --seeds 0 \
      --methods global_mlp global_mlp_small --learning-rate "$lr" --steps "$steps" \
      --eval-interval 250 --experiment-name "$name" \
      --output "results/tuning/$name.csv" --linear-output "results/tuning/${name}_linear.csv" \
      --curves-output "results/tuning/${name}_curves.csv"
  done
done
