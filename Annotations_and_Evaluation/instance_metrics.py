"""
Instance-level segmentation metrics shared by the sweep and ablation scripts.

Metrics follow the HoVer-Net reference implementations (Graham et al., 2019):
    AJI   - Aggregated Jaccard Index (Kumar et al., 2017); each GT instance is
            paired with its max-IoU prediction, a prediction may be reused.
    AJI+  - AJI with one-to-one (Hungarian) matching, so over-segmentation
            is not double-counted.
    DQ    - detection quality = F1 of instances matched at IoU > 0.5
    SQ    - segmentation quality = mean IoU of those matched pairs
    PQ    - panoptic quality = DQ * SQ

All functions take integer instance maps (0 = background). Per-image values are
returned; the scripts average them over images (HoVer-Net / CPM17 convention).
"""

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.measure import label as sk_label
from skimage.segmentation import watershed

INSTANCE_METRIC_KEYS = ('aji', 'aji_plus', 'dq', 'sq', 'pq', 'n_true', 'n_pred')


# ---------------------------------------------------------------------------
# Instance-map helpers
# ---------------------------------------------------------------------------

def remap_label(inst: np.ndarray) -> np.ndarray:
    """Relabel to consecutive ids 1..N. Values <= 0 are background."""
    inst = np.asarray(inst)
    out = np.zeros(inst.shape, dtype=np.int32)
    fg = inst > 0
    if not fg.any():
        return out
    ids = np.unique(inst[fg])
    out[fg] = np.searchsorted(ids, inst[fg]) + 1
    return out


def load_gt_instances(path) -> np.ndarray:
    """
    Load a GT instance map (.png/.tif/.npy). Multi-channel PNGs use channel 0,
    matching extract_centroids_from_instance_map. Binary masks are split into
    connected components (instance metrics are then only approximate).
    """
    path = Path(path)
    if path.suffix == '.npy':
        data = np.load(path, allow_pickle=True)
        if data.shape == () and isinstance(data.item(), dict):
            data = data.item()['inst_map']
        inst = np.asarray(data)
    else:
        # IMREAD_UNCHANGED keeps 16-bit instance ids intact
        inst = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if inst is None:
            raise ValueError(f"Could not read GT mask {path}")
    if inst.ndim == 3:
        inst = inst[:, :, 0]
    if len(np.unique(inst)) <= 2:
        inst = sk_label(inst > 0, connectivity=1)
    return remap_label(inst)


def mask_to_instances(mask: np.ndarray, points=None, mode: str = 'cc') -> np.ndarray:
    """
    Turn a binary foreground mask into an instance map.

    mode='cc'    : connected components (raw output, touching nuclei merge).
    mode='seeds' : marker-controlled watershed on the distance transform using
                   the (x, y) seed points; foreground with no seed keeps its own
                   connected-component label so no predicted pixels are lost.
    """
    mask = np.asarray(mask).astype(bool)
    if mode == 'cc' or points is None or len(points) == 0:
        return remap_label(sk_label(mask, connectivity=1))
    if mode != 'seeds':
        raise ValueError(f"Unknown instance mode '{mode}'")

    h, w = mask.shape
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (x, y) in enumerate(points, 1):
        x, y = int(x), int(y)
        if 0 <= y < h and 0 <= x < w and mask[y, x]:
            markers[y, x] = i

    dist = ndi.distance_transform_edt(mask)
    inst = watershed(-dist, markers, mask=mask)

    rest = mask & (inst == 0)
    if rest.any():
        cc = sk_label(rest, connectivity=1)
        inst[rest] = cc[rest] + inst.max()
    return remap_label(inst)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _pairwise(true: np.ndarray, pred: np.ndarray):
    """Areas, pairwise intersections, unions and IoUs (true x pred)."""
    n_t, n_p = int(true.max()), int(pred.max())
    area_t = np.bincount(true.ravel(), minlength=n_t + 1)[1:].astype(np.int64)
    area_p = np.bincount(pred.ravel(), minlength=n_p + 1)[1:].astype(np.int64)

    if n_t and n_p:
        both = (true > 0) & (pred > 0)
        code = true[both].astype(np.int64) * (n_p + 1) + pred[both]
        inter = np.bincount(code, minlength=(n_t + 1) * (n_p + 1))
        inter = inter.reshape(n_t + 1, n_p + 1)[1:, 1:].astype(np.int64)
    else:
        inter = np.zeros((n_t, n_p), dtype=np.int64)

    union = area_t[:, None] + area_p[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros(inter.shape, float), where=union > 0)
    return area_t, area_p, inter, union, iou


def compute_instance_metrics(true_inst: np.ndarray, pred_inst: np.ndarray,
                             match_iou: float = 0.5) -> dict:
    """AJI, AJI+, DQ, SQ, PQ plus instance counts for one image."""
    true = remap_label(true_inst)
    pred = remap_label(pred_inst)
    area_t, area_p, inter, union, iou = _pairwise(true, pred)
    n_t, n_p = len(area_t), len(area_p)

    out = {'n_true': float(n_t), 'n_pred': float(n_p)}
    if n_t == 0 and n_p == 0:
        out.update(aji=np.nan, aji_plus=np.nan, dq=np.nan, sq=np.nan, pq=np.nan)
        return out
    if n_t == 0 or n_p == 0:
        out.update(aji=0.0, aji_plus=0.0, dq=0.0, sq=0.0, pq=0.0)
        return out

    # --- AJI: each GT paired with its max-IoU prediction (reuse allowed) ---
    best = np.argmax(iou, axis=1)
    best_iou = iou[np.arange(n_t), best]
    paired_t = np.flatnonzero(best_iou > 0)
    paired_p = best[paired_t]
    a_inter = inter[paired_t, paired_p].sum()
    a_union = union[paired_t, paired_p].sum()
    unpaired_t = np.setdiff1d(np.arange(n_t), paired_t)
    unpaired_p = np.setdiff1d(np.arange(n_p), np.unique(paired_p))
    a_union += area_t[unpaired_t].sum() + area_p[unpaired_p].sum()
    aji = a_inter / a_union if a_union > 0 else 0.0

    # --- AJI+: one-to-one Hungarian matching on IoU ---
    rows, cols = linear_sum_assignment(-iou)
    keep = iou[rows, cols] > 0
    rows, cols = rows[keep], cols[keep]
    p_inter = inter[rows, cols].sum()
    p_union = union[rows, cols].sum()
    p_union += area_t[np.setdiff1d(np.arange(n_t), rows)].sum()
    p_union += area_p[np.setdiff1d(np.arange(n_p), cols)].sum()
    aji_plus = p_inter / p_union if p_union > 0 else 0.0

    # --- PQ: pairs with IoU > 0.5 are unique by construction ---
    if match_iou >= 0.5:
        t_idx, p_idx = np.nonzero(iou > match_iou)
    else:  # below 0.5 matches are not unique; fall back to Hungarian
        r, c = linear_sum_assignment(-iou)
        sel = iou[r, c] > match_iou
        t_idx, p_idx = r[sel], c[sel]
    tp = len(t_idx)
    fp, fn = n_p - tp, n_t - tp
    dq = tp / (tp + 0.5 * fp + 0.5 * fn)
    sq = float(iou[t_idx, p_idx].sum() / tp) if tp else 0.0

    out.update(aji=float(aji), aji_plus=float(aji_plus),
               dq=float(dq), sq=sq, pq=float(dq * sq))
    return out
