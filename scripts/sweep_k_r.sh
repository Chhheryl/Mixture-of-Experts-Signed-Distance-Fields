#!/bin/sh
# K sweep (R=256) and R sweep (K=64) on the analytic sphere, 3 seeds.
set -e
run() { python scripts/train_router_comparisons.py --experiment-name "$1" \
  --methods distance learned anchor_kernel --expert-count "$2" --anchor-count "$3" \
  --output "results/sweeps/$1.csv" --linear-output "results/sweeps/$1_linear.csv" \
  --curves-output "results/sweeps/$1_curves.csv"; }
for K in 16 32 64 128 256 512; do run "sweepK_K${K}_R256" "$K" 256; done
for R in 16 64 1024; do run "sweepR_K64_R${R}" 64 "$R"; done
