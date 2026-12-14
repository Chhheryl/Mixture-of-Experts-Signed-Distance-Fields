#!/bin/sh
# Task: close the anchor kernel's gap at large K. One factor at a time vs the
# balanced anchor kernel (random init, R=256, balance 0.1), 3 seeds, on the
# sphere and 3 Thingi meshes. Usage: scripts/sweep_anchor_gap.sh [parallel_jobs]
JOBS=${1:-4}
MESHES="data/thingi10k_subset/meshes/105685_105685.stl data/thingi10k_subset/meshes/46579_46579.stl data/thingi10k_subset/meshes/73464_73464.stl"
mkdir -p results/anchor_gap
for K in 64 256 512; do
  for variant in base distill fps r1k r2k bal03 bal3; do
    case $variant in
      base)    flags="--methods anchor_kernel" ;;
      distill) flags="--methods anchor_kernel_distill" ;;
      fps)     flags="--methods anchor_kernel --anchor-init fps" ;;
      r1k)     flags="--methods anchor_kernel --anchors-per-expert 1" ;;
      r2k)     flags="--methods anchor_kernel --anchors-per-expert 2" ;;
      bal03)   flags="--methods anchor_kernel --balance-weight 0.03" ;;
      bal3)    flags="--methods anchor_kernel --balance-weight 0.3" ;;
    esac
    for data in sphere thingi3; do
      name="gap_${variant}_K${K}_${data}"
      mesh=""; [ "$data" = thingi3 ] && mesh="--mesh $MESHES"
      echo "python scripts/train_router_comparisons.py $mesh --expert-count $K $flags --experiment-name $name --output results/anchor_gap/$name.csv --linear-output results/anchor_gap/${name}_linear.csv --curves-output results/anchor_gap/${name}_curves.csv > results/anchor_gap/$name.log 2>&1"
    done
  done
done | tr '\n' '\0' | xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1"' _
