#!/bin/sh
# Expert-bank learning-rate check for Person A's a1-a3 experts at the final
# 10k-step budget: 3 Thingi meshes, seed 0, distance and anchor-kernel routers.
# Selection uses the final validation MAE in the *_curves.csv files only.
# One process per (lr, mesh), single-threaded, run in parallel.
mkdir -p results/tuning
for lr in 1e-3 3e-3 1e-2; do
  for mesh in 105685 46579 73464; do
    name="expert_lr${lr}_${mesh}"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/train_router_comparisons.py \
      --mesh "data/thingi10k_subset/meshes/${mesh}_${mesh}.stl" --seeds 0 \
      --methods distance anchor_kernel --experts a1 a2 a3 \
      --expert-learning-rate "$lr" --timing-repeats 3 --timing-warmup 1 \
      --experiment-name "$name" \
      --output "results/tuning/$name.csv" --linear-output "results/tuning/${name}_linear.csv" \
      --curves-output "results/tuning/${name}_curves.csv" > "results/tuning/$name.log" 2>&1 &
  done
done
wait
