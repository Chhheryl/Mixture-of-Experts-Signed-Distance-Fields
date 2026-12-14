"""Select, watertight-ify and normalize a fixed ShapeNetCore subset.

Usage (after extracting ShapeNetCore v1 or v2 yourself):

    python scripts/prepare_shapenet.py --source /path/to/ShapeNetCore.v2 \
        --output data/shapenet_subset

Supports both layouts:
    v1: <synset>/<model_id>/model.obj
    v2: <synset>/<model_id>/models/model_normalized.obj

Watertighting: ``moe_sdf.watertight.make_watertight`` (voxel flood fill +
marching cubes; see that module). Meshes are saved unit-sphere normalized, the
same convention ``load_mesh_samples`` applies, and are re-checked by loading them
back with Trimesh. A manifest CSV records every attempted model, including
failures, so the subset is reproducible.
"""
import argparse
import csv
import json
from pathlib import Path
import random

CATEGORIES = {
    "airplane": "02691156",
    "car": "02958343",
    "chair": "03001627",
    "lamp": "03636649",
    "table": "04379243",
}
MESH_NAMES = ("models/model_normalized.obj", "model.obj")


def find_models(source: Path, synset: str):
    folder = source / synset
    if not folder.is_dir():
        return []
    models = []
    for model_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        for name in MESH_NAMES:
            if (model_dir / name).is_file():
                models.append((model_dir.name, model_dir / name))
                break
    return models


def load_any_mesh(path: Path):
    import trimesh

    loaded = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("no triangles")
    return loaded


def prepare(paths, output: Path, resolution: int, band: float, seed: int,
            method: str = "winding"):
    """Watertight-ify ``[(category, synset, model_id, path), ...]``; return manifest rows."""
    import trimesh
    from moe_sdf.watertight import make_watertight, normalize_mesh

    mesh_dir = output / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for category, synset, model_id, path in paths:
        row = {"category": category, "synset": synset, "model_id": model_id,
               "source": str(path), "status": "failed", "error": "",
               "input_faces": "", "input_watertight": "", "output_faces": "",
               "watertight": False, "offset": "", "resolution": resolution,
               "method": method,
               "file": ""}
        try:
            result = make_watertight(load_any_mesh(path), resolution=resolution,
                                     band=band, seed=seed, method=method)
            mesh = normalize_mesh(result.mesh)
            target = mesh_dir / f"{synset}_{model_id}.obj"
            mesh.export(target)
            reloaded = trimesh.load_mesh(target, process=True)
            ok = bool(reloaded.is_watertight) and reloaded.split(only_watertight=False).__len__() == 1
            row.update(status="ok" if ok else "not_watertight",
                       input_faces=result.input_faces,
                       input_watertight=result.input_watertight,
                       output_faces=len(reloaded.faces), watertight=ok,
                       offset=result.offset, file=str(target))
        except Exception as exc:  # recorded in the manifest, never silently dropped
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"{category:9s} {model_id[:16]:16s} {row['status']}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="extracted ShapeNetCore root containing synset folders")
    parser.add_argument("--output", type=Path, default=Path("data/shapenet_subset"))
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES),
                        choices=sorted(CATEGORIES))
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--band", type=float, default=1.0,
                        help="wall thickness / surface offset, in voxels")
    parser.add_argument("--method", choices=["winding", "floodfill"], default="winding",
                        help="inside/outside test (winding needs: pip install libigl)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    selected = []
    for category in args.categories:
        synset = CATEGORIES[category]
        models = find_models(args.source, synset)
        if not models:
            raise SystemExit(f"no models found for {category} ({synset}) under {args.source}")
        # Shuffle the sorted list with a fixed seed; spare candidates replace
        # failures so each category still reaches --per-category when possible.
        rng.shuffle(models)
        selected.append((category, synset, models))

    rows = []
    for category, synset, models in selected:
        done = 0
        for model_id, path in models:
            if done == args.per_category:
                break
            row = prepare([(category, synset, model_id, path)], args.output,
                          args.resolution, args.band, args.seed,
                          args.method)[0]
            rows.append(row)
            done += row["status"] == "ok"
        if done < args.per_category:
            print(f"warning: only {done} usable {category} meshes")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "settings.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        indent=2) + "\n")
    print(f"Wrote {manifest}: {sum(r['status'] == 'ok' for r in rows)} usable meshes")


if __name__ == "__main__":
    main()
