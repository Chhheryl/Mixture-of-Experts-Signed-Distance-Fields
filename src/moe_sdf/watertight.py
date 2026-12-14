"""Make arbitrary triangle meshes watertight for SDF supervision.

Method:

1. Normalize the mesh to the unit sphere (same convention as ``load_mesh_samples``)
   and make face orientation consistent where possible.
2. Approximate the unsigned distance ``d`` to the surface on a ``resolution^3``
   grid, using a KD-tree over dense surface samples.
3. Decide inside/outside per voxel:
   - ``method="winding"`` (default, needs ``pip install libigl``): generalized
     winding number ``|w| > 0.5`` (Jacobson et al. 2013; fast approximation of
     Barill et al. 2018). Robust to holes, gaps and triangle soups.
   - ``method="floodfill"``: voxels within ``band`` voxels of the surface are walls;
     the exterior is flood-filled from the grid border. Only holes narrower than
     the wall band are sealed; larger holes leak and turn solids into shells.
4. Run marching cubes on the signed field ``-d`` (inside) / ``+d`` (outside) at
   level ``band * voxel``, keep the largest connected component, and verify
   that it is watertight.

The result is an offset surface about ``band`` voxels outside the original
geometry, so thin parts are thickened by that amount. Report ``offset`` with any
results that use these meshes.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WatertightResult:
    mesh: object  # trimesh.Trimesh
    watertight: bool
    input_faces: int
    output_faces: int
    input_watertight: bool
    offset: float
    resolution: int


def normalize_mesh(mesh):
    """Center the bounding box and scale so the farthest vertex has norm 1."""
    import trimesh

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    centered = vertices - center
    scale = max(np.linalg.norm(centered, axis=1).max(), np.finfo(np.float64).eps)
    return trimesh.Trimesh(vertices=centered / scale, faces=np.asarray(mesh.faces),
                           process=False)


def make_watertight(mesh, resolution: int = 128, band: float = 1.0,
                    surface_samples: int = 500_000, seed: int = 0,
                    method: str = "winding") -> WatertightResult:
    import trimesh
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    if resolution < 16:
        raise ValueError("resolution must be at least 16")
    if method not in ("winding", "floodfill"):
        raise ValueError("method must be 'winding' or 'floodfill'")
    input_watertight = bool(mesh.is_watertight)
    input_faces = len(mesh.faces)
    mesh = normalize_mesh(mesh)
    trimesh.repair.fix_winding(mesh)
    extent = 1.1
    axis = np.linspace(-extent, extent, resolution)
    voxel = axis[1] - axis[0]
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    samples, _ = trimesh.sample.sample_surface(mesh, surface_samples,
                                               seed=np.random.default_rng(seed))
    distance = cKDTree(samples).query(grid, workers=-1)[0].reshape((resolution,) * 3)

    if method == "winding":
        try:
            import igl
        except ImportError as exc:
            raise ImportError("method='winding' needs: pip install libigl") from exc
        winding = igl.fast_winding_number(
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.int64), grid)
        inside = (np.abs(winding) > 0.5).reshape((resolution,) * 3)
    else:
        walls = distance <= band * voxel
        labels, _ = ndimage.label(~walls)
        border = np.unique(np.concatenate([
            labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
            labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel(),
        ]))
        inside = ~np.isin(labels, border[border > 0])
    signed = np.where(inside, -distance, distance)
    level = band * voxel
    if signed.min() >= level or signed.max() <= level:
        raise ValueError("no closed surface found; try a higher resolution")
    vertices, faces, _, _ = marching_cubes(signed, level=level, spacing=(voxel,) * 3,
                                           gradient_direction="ascent")
    result = trimesh.Trimesh(vertices=vertices - extent, faces=faces, process=True)
    components = result.split(only_watertight=False)
    if len(components) > 1:
        result = max(components, key=lambda part: len(part.faces))
    trimesh.repair.fix_normals(result)
    return WatertightResult(result, bool(result.is_watertight), input_faces,
                            len(result.faces), input_watertight, float(level), resolution)
