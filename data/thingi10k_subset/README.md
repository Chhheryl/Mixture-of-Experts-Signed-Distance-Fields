# Thingi10K mesh subset

Selected from Thingi10K metadata revision `v1.5.0`. Selection filters: Creative Commons license, metadata `solid`, one component, zero recorded self-intersections, closed/PWN flags, and 100-20,000 faces. At most one file per Thingiverse object was kept. Mesh files were independently loaded with Trimesh and retained only when watertight and single-component. The manifest records IDs, per-item license, source link, validation, and mesh size.

The source dataset is [Thingi10K](https://github.com/Thingi10K/Thingi10K), with pinned metadata and files from revision `v1.5.0`. Its metadata and filtering interface document geometry, license, and quality fields; each model has an individual license. Retain the attribution and share-alike terms listed in `manifest.csv`. Cite Zhou and Jacobson, *Thingi10K: A Dataset of 10,000 3D-Printing Models*, arXiv:1605.04797.

## Training evaluation

This subset was evaluated with fixed query/surface splits and seeds `0, 1, 2`, 100 training steps, batch size 128, 1,024 sampled surface points, 2,048 training queries, 512 validation queries, 512 test queries, 64 experts, and top-16 sparse routing. The same generated splits, expert locations, loss weights, and minibatch schedule were shared across methods for each object/seed.

Results are in `results/thingi10k_subset/`. The summary averages 30 object/seed runs per method. Mean test MAE was 0.123 for the global MLP, 0.136 for distance routing, 0.256 for distance-modulated routing, 0.187 for KD-tree learned routing, and 0.338 for dense learned routing. Spatial-cell learned routing had the same MAE as KD-tree in this subset but much higher CPU latency (about 81.6 ms mean), so it is not competitive with the current implementation. These are development-scale results, not final five-seed claims; surface reconstruction metrics are not included yet.
