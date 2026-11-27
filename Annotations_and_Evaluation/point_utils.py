"""
Shared helpers for the point-supervision scripts: finding and reading
annotations, turning them into seed points, thinning and jittering the
points, and writing masks safely.

Seed protocol, used by every script so the methods are directly comparable:
    - seed points are the centroids of the GT instances, as (x, y) ints
    - for every image and every setting, a fresh
      np.random.default_rng(RNG_SEED) shuffles the points and the first
      max(1, int(n * lp)) are kept, then jitter (if any) is applied
    - so at a given lp every method starts from exactly the same points, and
      the points kept at a smaller lp are a subset of those kept at a larger lp
"""

import os
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import regionprops

from instance_metrics import load_gt_instances

RNG_SEED = 42
ANNOTATION_EXTS = ('.png', '.npy')


def find_annotation(ann_dir, stem):
    """Return the annotation for an image, <stem>.png then <stem>.npy, or None."""
    for ext in ANNOTATION_EXTS:
        path = Path(ann_dir) / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def load_seeds(ann_path):
    """(x, y) centroids of the instances in a .png or .npy annotation."""
    inst = load_gt_instances(ann_path)
    return [(int(p.centroid[1]), int(p.centroid[0])) for p in regionprops(inst)]


def ablate_points(points, lp, h, w, jitter_range=0.0, jitter_min=0.0, seed=RNG_SEED):
    """
    Keep a proportion lp of the points, then move each by a random radial
    jitter of length in [jitter_min, jitter_min + jitter_range], clamped to
    the image. Uses a fresh RNG each call (see the seed protocol above).
    """
    rng = np.random.default_rng(seed)
    points = [(int(x), int(y)) for x, y in points]
    num_keep = max(1, int(len(points) * lp))
    rng.shuffle(points)
    selected = points[:num_keep]

    if jitter_range == 0.0 and jitter_min == 0.0:
        return selected

    jittered = []
    for x, y in selected:
        theta = rng.uniform(0.0, 2.0 * np.pi)
        r = rng.uniform(jitter_min, jitter_min + jitter_range)
        x = int(np.clip(x + int(round(r * np.cos(theta))), 0, w - 1))
        y = int(np.clip(y + int(round(r * np.sin(theta))), 0, h - 1))
        jittered.append((x, y))
    return jittered


def load_aux_map(aux_dir, stem):
    """Optional extra map for an image (e.g. an FVI uncertainty map) scaled to [0, 1], or None."""
    if aux_dir is None:
        return None
    path = Path(aux_dir) / f"{stem}.png"
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


def save_png(path, arr):
    """Write via a temp file and rename, so an interrupted run never leaves a
    half-written mask that a later run would skip as already done."""
    path = str(path)
    tmp = path[:-4] + ".tmp.png"
    if not cv2.imwrite(tmp, arr):
        raise IOError(f"could not write {path}")
    os.replace(tmp, path)
