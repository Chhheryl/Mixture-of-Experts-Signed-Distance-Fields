"""Fetch a small, deterministic, metadata-filtered Thingi10K mesh subset."""
import argparse
import csv
import io
from pathlib import Path
import urllib.request

import trimesh


BASE = "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0"
METADATA_FILES = [
    "metadata/geometry_data.csv",
    "metadata/contextual_data.csv",
    "metadata/input_summary.csv",
]


def fetch_bytes(url):
    request = urllib.request.Request(url, headers={"User-Agent": "moe-sdf-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def rows_from_bytes(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def candidates_for_subset(metadata):
    geometry_rows = metadata["metadata/geometry_data.csv"]
    context_rows = metadata["metadata/contextual_data.csv"]
    summary_rows = metadata["metadata/input_summary.csv"]
    geometry = {row["file_id"]: row for row in geometry_rows}
    context = {row["Thing ID"]: row for row in context_rows}
    eligible = []
    for summary in summary_rows:
        geo = geometry.get(summary["ID"])
        ctx = context.get(summary["Thing ID"], {})
        if geo is None:
            continue
        if geo.get("solid") != "1" or geo.get("num_connected_components") != "1":
            continue
        if geo.get("num_self_intersections") != "0":
            continue
        license_name = ctx.get("License", "")
        if "creative commons" not in license_name.lower():
            continue
        if summary.get("Closed", "").upper() != "TRUE":
            continue
        if summary.get("Single Component", "").upper() != "TRUE":
            continue
        if summary.get("PWN", "").upper() != "TRUE":
            continue
        if int(geo.get("num_faces") or 0) < 100 or int(geo.get("num_faces") or 0) > 20_000:
            continue
        eligible.append({**summary, **ctx, **geo})

    # Keep at most one version/file from each Thingiverse object.
    first_per_thing = {}
    for row in sorted(eligible, key=lambda item: int(item["ID"])):
        first_per_thing.setdefault(row["Thing ID"], row)
    return sorted(first_per_thing.values(), key=lambda item: int(item["ID"]))


def spread_select(candidates, count):
    if len(candidates) < count:
        raise RuntimeError(f"Only {len(candidates)} eligible distinct objects; need {count}")
    if count == 1:
        first = [candidates[len(candidates) // 2]]
    else:
        indices = [round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)]
        first = [candidates[index] for index in indices]
    chosen_ids = {row["ID"] for row in first}
    return first + [row for row in candidates if row["ID"] not in chosen_ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("data/thingi10k_subset"))
    args = parser.parse_args()
    metadata_dir = args.output / "metadata"
    mesh_dir = args.output / "meshes"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}
    for relative_path in METADATA_FILES:
        destination = metadata_dir / Path(relative_path).name
        if not destination.exists():
            destination.write_bytes(fetch_bytes(f"{BASE}/{relative_path}"))
        metadata[relative_path] = rows_from_bytes(destination.read_bytes())
    pool = candidates_for_subset(metadata)
    selected = spread_select(pool, min(args.count, len(pool)))

    accepted, used_things = [], set()
    for row in selected:
        if len(accepted) >= args.count:
            break
        file_id, thing_id = row["ID"], row["Thing ID"]
        if thing_id in used_things:
            continue
        source_extension = Path(row["Link"].split("?")[0]).suffix.lower()
        filename = f"{file_id}{source_extension}"
        destination = mesh_dir / f"{file_id}_{filename}"
        if not destination.exists():
            try:
                destination.write_bytes(fetch_bytes(f"{BASE}/raw_meshes/{filename}"))
            except Exception as exc:
                print(f"Skipping {file_id}: download failed ({exc})")
                continue
        try:
            mesh = trimesh.load_mesh(destination, process=True)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight:
                print(f"Skipping {file_id}: downloaded mesh is not watertight")
                destination.unlink(missing_ok=True)
                continue
            if len(mesh.split(only_watertight=False)) != 1:
                print(f"Skipping {file_id}: mesh has multiple components")
                destination.unlink(missing_ok=True)
                continue
        except Exception as exc:
            print(f"Skipping {file_id}: mesh validation failed ({exc})")
            destination.unlink(missing_ok=True)
            continue
        accepted.append({
            "file_id": file_id,
            "thing_id": thing_id,
            "mesh_path": str(destination),
            "license": row.get("License", ""),
            "category": row.get("Category", ""),
            "name": row.get("Name", ""),
            "metadata_revision": "v1.5.0",
            "metadata_solid": row.get("solid", ""),
            "metadata_components": row.get("num_connected_components", ""),
            "metadata_self_intersections": row.get("num_self_intersections", ""),
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "watertight": mesh.is_watertight,
            "source_url": row["Link"],
        })
        used_things.add(thing_id)

    if len(accepted) != args.count:
        raise RuntimeError(f"Validated {len(accepted)} meshes; requested {args.count}")
    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(accepted[0]))
        writer.writeheader()
        writer.writerows(accepted)
    (args.output / "README.md").write_text(
        "# Thingi10K mesh subset\n\n"
        "Selected from Thingi10K metadata revision `v1.5.0`. Selection filters: "
        "Creative Commons license, metadata `solid`, one component, zero recorded "
        "self-intersections, closed/PWN flags, and 100-20,000 faces. At most one "
        "file per Thingiverse object was kept. Mesh files were independently loaded "
        "with Trimesh and retained only when watertight and single-component. "
        "The manifest records IDs, per-item license, source link, validation, and mesh size.\n\n"
        "The dataset is distributed under per-model licenses; retain the attribution "
        "and share-alike terms listed in `manifest.csv`. Cite Zhou and Jacobson, "
        "Thingi10K (2016), arXiv:1605.04797.\n"
    )
    print(f"Selected {len(accepted)} validated meshes from {len(pool)} eligible objects")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
