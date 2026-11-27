"""
Point-supervised k-means clustering pseudo-labels.

Pixels are clustered (k = 3) on colour plus distance to the nearest seed
point, optionally with an extra per-pixel map (e.g. an FVI uncertainty map).
The cluster that overlaps the points most is taken as nuclei and refined
inside each point's Voronoi cell.

Mask modes:
    cluster          clustering mask plus a radius-r disc at any point it misses
    cluster_no_disk  clustering mask only
    disk             radius-r discs at the points only
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from skimage import measure, morphology, draw
from sklearn.cluster import MiniBatchKMeans

MODES = ('cluster', 'cluster_no_disk', 'disk')
DISKS = [morphology.disk(d) for d in (1, 2, 5, 7, 10)]


def point_raster(points, h, w):
    """uint8 image with 255 at each in-bounds (x, y) point."""
    label_point = np.zeros((h, w), dtype=np.uint8)
    for x, y in points:
        if 0 <= y < h and 0 <= x < w:
            label_point[y, x] = 255
    return label_point


def cluster_nuclei(image, points, label_vor, aux_map=None):
    """
    Returns (nuclei, background), both H x W bool.

    image     : H x W x 3 RGB image
    points    : (x, y) seed points
    label_vor : output of voronoi_utils.create_voronoi_label
    aux_map   : optional H x W map in [0, 1] added as an extra feature
    """
    h, w, _ = image.shape
    label_point = point_raster(points, h, w)

    dist = np.clip(distance_transform_edt(255 - label_point).reshape(-1, 1), 0, 20)
    color = image.reshape(-1, 3).astype(float) / 10
    embeddings = np.concatenate((color, dist), axis=1)
    if aux_map is not None:
        embeddings = np.concatenate((embeddings, aux_map.reshape(-1, 1) * 20.0), axis=1)

    kmeans = MiniBatchKMeans(n_clusters=3, random_state=0, batch_size=4096, n_init=2).fit(embeddings)
    clusters = np.reshape(kmeans.labels_, (h, w))

    # Nuclei: the cluster covering most points. Background: of the other two,
    # the one covering least of the area around the points.
    overlap = [np.sum((clusters == i) * (label_point > 0)) for i in range(3)]
    nuclei_idx = np.argmax(overlap) if np.any(overlap) else 0
    others = [i for i in range(3) if i != nuclei_idx]
    near_points = morphology.binary_dilation(label_point, DISKS[2])
    overlap_bg = [np.sum((clusters == i) * near_points) for i in others]
    background = clusters == others[np.argmin(overlap_bg)]

    # Refine the nuclei cluster separately inside each Voronoi cell
    initial = morphology.remove_small_objects(measure.label(clusters == nuclei_idx), 30)
    nuclei = np.zeros((h, w), dtype=bool)

    if np.any(label_vor[:, :, 0] == 0):
        cells = morphology.dilation(measure.label(label_vor[:, :, 0] == 0), DISKS[2])
    else:
        cells = np.ones((h, w), dtype=int)

    for ci in np.unique(cells):
        if ci == 0:
            continue
        nucleus = (cells == ci) & initial
        if np.any(nucleus):
            filled = binary_fill_holes(morphology.binary_dilation(nucleus, DISKS[2]))
            nuclei |= morphology.binary_erosion(filled, DISKS[3])

    return nuclei, background


def add_disks(nuclei, points, radius):
    """Draw a radius-r disc at every point not already covered (in place)."""
    h, w = nuclei.shape
    for x, y in points:
        if 0 <= y < h and 0 <= x < w and not nuclei[y, x]:
            rr, cc = draw.disk((y, x), radius=radius, shape=nuclei.shape)
            nuclei[rr, cc] = True
    return nuclei


def build_mask(mode, nuclei, points, radius):
    """Final H x W bool mask for one mode, from the clustering mask `nuclei`."""
    if mode == 'cluster':
        return add_disks(nuclei.copy(), points, radius)
    if mode == 'cluster_no_disk':
        return nuclei.copy()
    if mode == 'disk':
        return add_disks(np.zeros_like(nuclei), points, radius)
    raise ValueError(f"Unknown mode '{mode}', expected one of {MODES}")
