"""
Voronoi partition helpers shared by the clustering and TILAnno scripts,
so both methods turn a foreground mask into instances the same way.
"""

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon
from skimage import draw, measure, morphology
from skimage.segmentation import expand_labels

from instance_metrics import remap_label

DEFAULT_VOR_DISKS = [morphology.disk(1), morphology.disk(2)]


def voronoi_finite_polygons_2d(vor, radius=None):
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = np.ptp(vor.points, axis=0).max() * 5

    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]
        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            norm = np.linalg.norm(t)
            if norm == 0:
                continue
            t /= norm
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius
            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        vs = np.asarray([new_vertices[v] for v in new_region])
        if vs.size == 0:
            continue
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = np.array(new_region)[np.argsort(angles)]
        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)


def poly2mask(vertex_row_coords, vertex_col_coords, shape):
    fill_row_coords, fill_col_coords = draw.polygon(vertex_row_coords, vertex_col_coords, shape)
    mask = np.zeros(shape, dtype=bool)
    mask[fill_row_coords, fill_col_coords] = True
    return mask


def create_voronoi_label(image_shape, points, DISKS=None):
    """
    H x W x 3 uint8 label: channel 0 = Voronoi cell boundaries,
    channel 1 = dilated seed points. Points are (x, y).
    Returns (label_vor, created).
    """
    if DISKS is None:
        DISKS = DEFAULT_VOR_DISKS
    h, w = image_shape
    empty = np.zeros((h, w, 3), dtype=np.uint8)

    if len(points) < 2:
        return empty, False

    points_xy = np.unique(np.asarray(points), axis=0)
    if points_xy.shape[0] < 2:
        return empty, False

    try:
        vor = Voronoi(points_xy)
    except Exception as e:
        print(f"Voronoi computation failed: {e}")
        return empty, False

    try:
        regions, vertices = voronoi_finite_polygons_2d(vor, radius=max(h, w) * 5)
    except Exception as e:
        print(f"Voronoi finite polygons failed: {e}")
        return empty, False

    box = Polygon([(0, 0), (0, h), (w, h), (w, 0)])
    edges = np.zeros((h, w), dtype=bool)

    for region in regions:
        if len(region) == 0:
            continue
        poly = Polygon(vertices[region]).intersection(box)
        if poly.is_empty or poly.exterior is None:
            continue
        poly_coords = np.array(poly.exterior.coords)
        if poly_coords.shape[0] < 3:
            continue
        mask = poly2mask(poly_coords[:, 1], poly_coords[:, 0], (h, w))
        edges |= mask & (~morphology.erosion(mask, DISKS[0]))

    label_point = np.zeros((h, w), dtype=np.uint8)
    for x, y in points:
        if 0 <= y < h and 0 <= x < w:
            label_point[y, x] = 255
    label_point_dilated = morphology.dilation(label_point, DISKS[1])

    label_vor = np.zeros((h, w, 3), dtype=np.uint8)
    label_vor[:, :, 0] = morphology.closing(edges, DISKS[0]).astype(np.uint8) * 255
    label_vor[:, :, 1] = (label_point_dilated > 0).astype(np.uint8) * 255
    return label_vor, True


def split_by_voronoi(mask: np.ndarray, boundary: np.ndarray, regrow: int = 3) -> np.ndarray:
    """
    Instance map from a foreground mask cut along Voronoi boundaries.

    Pixels on the boundary are removed, the remaining foreground is labelled
    (8-connectivity), and the cut pixels are given back to the nearest
    instance (up to `regrow` px) so the instance map covers the same
    foreground as `mask`. Fragments without a seed are kept as instances.
    """
    mask = np.asarray(mask).astype(bool)
    inst = measure.label(mask & ~np.asarray(boundary).astype(bool), connectivity=2)
    inst = expand_labels(inst, distance=regrow)
    inst[~mask] = 0
    return remap_label(inst)


def voronoi_instances(mask: np.ndarray, points) -> np.ndarray:
    """Convenience wrapper: build the Voronoi partition of `points` and split `mask`."""
    label_vor, created = create_voronoi_label(mask.shape, points)
    boundary = label_vor[:, :, 0] > 0 if created else np.zeros(mask.shape, bool)
    return split_by_voronoi(mask, boundary)
