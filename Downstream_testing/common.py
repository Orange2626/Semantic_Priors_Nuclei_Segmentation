"""
Shared code for the downstream nuclei benchmark: dataset locations, mask
loading, nuclei selection, training targets, post-processing and metrics.
Used by train.py, convert_to_nnunet.py, eval_nnunet.py and reeval_all.py so
every model is trained on identical labels and scored identically.

Supervision modes (--mode):
    default      GT instances (foreground + 1 px boundaries)
    uncertainty  FVI uncertainty map, max-normalised and thresholded at 0.5
    cluster      clustering pseudo-labels      (<split>/cluster_labels{suffix}/)
    points       disc pseudo-labels            (<split>/cluster_labels_points{suffix}/)
    TIL          TILAnno pseudo-labels         (<split>/TILAnnos{suffix}/)
Weak modes have no boundary target (the boundary channel is all zero).

Label settings: full (all nuclei), 50 (suffix _50, lp = 0.5), 10 (suffix _10, lp = 0.1).

Nuclei selection (select_nuclei) is the same rule the pseudo-label scripts
and the FVI dataloader use, so at a given lp the GT baseline, the
pseudo-labels and FVI all start from the same nuclei:
    instances in increasing id order, shuffled by a fresh
    np.random.default_rng(42), first max(1, int(n * lp)) kept.

Expected layout of each dataset root:
    <root>/train_val_test_split.json      {"train": [...], "val": [...], "test": [...]}
    <root>/{train,test}/images/<name>.png
    <root>/{train,test}/masks/<name>.png or <name>.npy   (instance maps, 0 = background)
    <root>/train/<weak folders>/...        (see the modes above)
"""

import os
import glob

import cv2
import numpy as np
from scipy import ndimage

# -------------------------------------------------------------
# Locations
# -------------------------------------------------------------
DATASET_ROOTS = {
    'cpm17':   'DATA_LOCATION',  # input: cpm17 dataset root (layout above)
    'Lizard':  'DATA_LOCATION',  # input: Lizard dataset root
    'PanNuke': 'DATA_LOCATION',  # input: PanNuke dataset root
}
OUTPUT_ROOT = 'DATA_LOCATION'    # output: folder where the evaluation_* result folders are written

DATASETS = ['cpm17', 'Lizard', 'PanNuke']
MODES = ['default', 'uncertainty', 'cluster', 'points', 'TIL']
WEAK_FOLDERS = {
    'uncertainty': 'uncertainty',
    'cluster':     'cluster_labels',
    'points':      'cluster_labels_points',
    'TIL':         'TILAnnos',
}
# label setting -> (folder suffix, label proportion)
LABELS = {'full': ('', 1.0), '50': ('_50', 0.5), '10': ('_10', 0.1)}
RNG_SEED = 42


def label_setting(use_50, use_10):
    """'full', '50' or '10' from the --use_50 / --use_10 flags."""
    if use_50 and use_10:
        raise ValueError('--use_50 and --use_10 are mutually exclusive')
    return '50' if use_50 else '10' if use_10 else 'full'


def eval_folder_name(dataset, arch, mode, label, seed):
    """evaluation_{dataset}[_{arch}]_{mode}{suffix}_seed{seed}; UNet++ has no arch tag."""
    arch_tag = '' if arch == 'unetpp' else f'_{arch}'
    return f"evaluation_{dataset}{arch_tag}_{mode}{LABELS[label][0]}_seed{seed}"


def split_dir(root, split):
    """Folder holding a split's files. Val images may live in train/ (the JSON
    does the split), so fall back to train/ when there is no val/images."""
    d = os.path.join(root, split)
    return d if os.path.isdir(os.path.join(d, 'images')) else os.path.join(root, 'train')


# -------------------------------------------------------------
# Loading
# -------------------------------------------------------------
def load_mask_file(file_path):
    """Instance map (int32, 2-D) from <name>.png, or <name>.npy if the png is absent.
    A .npy may hold a plain array or a dict with 'inst_map'; 3-D maps use channel 0."""
    if not os.path.exists(file_path):
        file_path = os.path.splitext(file_path)[0] + '.npy'
    if file_path.endswith('.npy'):
        data = np.load(file_path, allow_pickle=True)
        if data.shape == () and isinstance(data.item(), dict):
            data = data.item()['inst_map']
        mask = np.asarray(data)
    elif file_path.endswith('.png'):
        mask = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask file at: {file_path}")
    else:
        raise ValueError(f"Unsupported mask format: {file_path}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.int32)


def instance_map(mask):
    """Binary masks (at most 2 values) are split into 4-connected components;
    instance maps are returned unchanged."""
    mask = np.asarray(mask)
    if len(np.unique(mask)) <= 2:
        return ndimage.label(mask > 0)[0].astype(np.int32)
    return mask.astype(np.int32)


def find_matching_file(directory, base):
    """<base>.png if present, else the single <base>_* file, else the (missing) <base>.png path."""
    exact = os.path.join(directory, base + '.png')
    if os.path.exists(exact):
        return exact
    matches = sorted(glob.glob(os.path.join(directory, f"{base}_*")))
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous weak label for {base} in {directory}: "
                           f"{[os.path.basename(m) for m in matches]}")
    return matches[0] if matches else exact


# -------------------------------------------------------------
# Nuclei selection and training targets
# -------------------------------------------------------------
def select_nuclei(inst, lp, seed=RNG_SEED):
    """Ids of the nuclei kept at label proportion lp (see the module docstring)."""
    ids = np.unique(inst)
    ids = ids[ids != 0]
    if len(ids) == 0:
        return ids
    order = list(range(len(ids)))
    np.random.default_rng(seed).shuffle(order)
    return ids[order[:max(1, int(len(ids) * lp))]]


def build_target(split_path, fname, mode, label, train=True):
    """
    (foreground, boundary) float32 targets for one image.

    Train: GT nuclei chosen by select_nuclei, drawn as foreground + 1 px contours;
    weak modes replace the foreground with the weak map from the matching
    <folder>{suffix} directory and zero the boundary. A missing weak label is an error.
    Not train (val/test): all GT nuclei, whatever the mode.
    """
    suffix, lp = LABELS[label]
    inst = instance_map(load_mask_file(os.path.join(split_path, 'masks', fname)))
    h, w = inst.shape
    fg = np.zeros((h, w), dtype=np.float32)
    boundary = np.zeros((h, w), dtype=np.uint8)

    if train:
        ids = select_nuclei(inst, lp)
    else:
        ids = np.unique(inst)
        ids = ids[ids != 0]
    for i_id in ids:
        cell = (inst == i_id).astype(np.uint8)
        fg[cell > 0] = 1.0
        contours, _ = cv2.findContours(cell, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(boundary, contours, -1, 1, thickness=1)
    boundary = boundary.astype(np.float32)

    if train and mode != 'default':
        weak_dir = os.path.join(split_path, WEAK_FOLDERS[mode] + suffix)
        base = os.path.splitext(fname)[0]
        weak_path = os.path.join(weak_dir, fname) if mode == 'uncertainty' else find_matching_file(weak_dir, base)
        if not os.path.exists(weak_path):
            raise FileNotFoundError(f"Missing {mode} label for {fname}: {weak_path}")
        if mode == 'uncertainty':
            weak = cv2.imread(weak_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
            fg = (weak / (weak.max() + 1e-7) > 0.5).astype(np.float32)
        else:
            weak = cv2.imread(weak_path)[:, :, 1]   # green channel (grey masks: any channel)
            fg = (weak > 0).astype(np.float32)
        boundary = np.zeros_like(fg)

    return fg, boundary


# -------------------------------------------------------------
# Post-processing and metrics
# -------------------------------------------------------------
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def predict_instances(fg_prob, boundary_prob, threshold=0.5):
    """
    Threshold both maps, take interiors (foreground minus boundary) as instances,
    then grow each instance by 1 px within the predicted foreground.
    Returns (fg_pred uint8, instance map int32).
    """
    fg_pred = (fg_prob > threshold).astype(np.uint8)
    boundary_pred = (boundary_prob > threshold).astype(np.uint8)
    interior = np.maximum(0, fg_pred.astype(np.int32) - boundary_pred.astype(np.int32)).astype(np.uint8)
    _, instances = cv2.connectedComponents(interior)

    allowed = np.logical_and(cv2.dilate((instances > 0).astype(np.uint8), _KERNEL), fg_pred)
    grown = np.zeros_like(instances)
    for p_id in np.unique(instances):
        if p_id == 0:
            continue
        cell = (instances == p_id).astype(np.uint8)
        dilated = np.logical_and(cv2.dilate(cell, _KERNEL), allowed)
        grown[(cell > 0) | (dilated & (grown == 0))] = p_id
    return fg_pred, grown


class Scores:
    """Pixel Dice and instance precision / recall / F1 (IoU > 0.5), pooled over a test set."""

    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.pixel_tp = self.pixel_fp = self.pixel_fn = 0

    def add(self, fg_pred, pred_instances, true_instances):
        true_fg = true_instances > 0
        self.pixel_tp += int(np.logical_and(fg_pred == 1, true_fg).sum())
        self.pixel_fp += int(np.logical_and(fg_pred == 1, ~true_fg).sum())
        self.pixel_fn += int(np.logical_and(fg_pred == 0, true_fg).sum())

        true_ids = np.unique(true_instances); true_ids = true_ids[true_ids != 0]
        pred_ids = np.unique(pred_instances); pred_ids = pred_ids[pred_ids != 0]
        matched = set()
        for t_id in true_ids:
            t_mask = true_instances == t_id
            for p_id in np.unique(pred_instances[t_mask]):
                if p_id == 0:
                    continue
                p_mask = pred_instances == p_id
                union = np.logical_or(t_mask, p_mask).sum()
                if union > 0 and np.logical_and(t_mask, p_mask).sum() / union > 0.5:
                    self.tp += 1
                    matched.add(p_id)
                    break
            else:
                self.fn += 1
        self.fp += len(pred_ids) - len(matched)

    def summary(self):
        d = 2 * self.pixel_tp + self.pixel_fp + self.pixel_fn
        pixel_dsc = 2 * self.pixel_tp / d if d > 0 else 0.0
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        return {'Pixel DSC': pixel_dsc, 'Instance Precision': precision,
                'Instance Recall': recall, 'Instance F1': f1}


def write_results(out_dir, header, scores):
    """Print the metrics and write <out_dir>/results.txt (parsed by reeval_all.py)."""
    metrics = scores.summary()
    print("\n" + "=" * 50)
    for k, v in header.items():
        print(f"{k:<20}: {v}")
    for k, v in metrics.items():
        print(f"{k:<20}: {v:.4f}")
    print("=" * 50)
    path = os.path.join(out_dir, 'results.txt')
    with open(path, 'w') as f:
        for k, v in header.items():
            f.write(f"{k:<9}: {v}\n")
        for k, v in metrics.items():
            f.write(f"{k:<19}: {v:.4f}\n")
    print(f"Results saved to: {path}")


def save_comparison(path, image, true_instances, fg_pred, title):
    """Image | GT instances | predicted foreground, side by side."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    true_ids = np.unique(true_instances); true_ids = true_ids[true_ids != 0]
    colors = np.random.default_rng(42).integers(40, 255, size=(len(true_ids) + 1, 3))
    gt_color = np.zeros_like(image)
    for k, t_id in enumerate(true_ids):
        gt_color[true_instances == t_id] = colors[k]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, t in zip(axes, (image, gt_color, fg_pred), (title, "Ground Truth Instances", "Predicted Mask")):
        ax.imshow(im)
        ax.set_title(t)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
