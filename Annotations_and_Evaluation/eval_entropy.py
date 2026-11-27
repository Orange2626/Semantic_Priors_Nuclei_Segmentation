"""
Evaluate FVI output maps against GT masks.

For each results folder (as written by run_fvi_seg.py: results_<exp_name>/
with uncertainty/ and fg_prob/ subfolders of per-image PNGs), each map is
scored against the GT foreground and the per-image scores are averaged:

    calibration : ECE over the pooled pixels of all maps
    ranking     : average precision (AP), threshold-free
    thresholded : accuracy, precision, recall, IoU, Dice, F1

Thresholds (threshold_mode):
    'fixed'     : one threshold for every image (default 0.5)
    'best'      : per-image oracle threshold that maximises Dice
    'mean_best' : find the per-image best thresholds, then rerun every image
                  at their mean

Each map is divided by its own maximum before scoring, so its brightest pixel
is 1.0. ECE is therefore the calibration of these max-normalised maps, not of
the model's raw probabilities.
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score

from instance_metrics import load_gt_instances
from point_utils import find_annotation

THRESHOLD_MODES = ('fixed', 'best', 'mean_best')

# Results folder naming: results_<dataset>_<mode>_<epochs>_<radius>_<lp>_seed<N>_out
# e.g. results_Lizard_random_60E_r3_lp0.75_seed1_out
SEED_PATTERN = r'_seed(\d+)'


# ---------------------------------------------------------------------------
# Per-image metrics
# ---------------------------------------------------------------------------

def best_dice_threshold(gt_bin, score, num_thresholds=200):
    """Threshold on `score` (swept between its min and max) that maximises Dice with gt_bin."""
    best_dice, best_t = 0.0, None
    gt_sum = gt_bin.sum()
    thresholds = np.linspace(score.min(), score.max(), num_thresholds)
    for t in thresholds:
        pred = score >= t
        denom = pred.sum() + gt_sum
        dice = 2.0 * np.logical_and(pred, gt_bin).sum() / denom if denom > 0 else 0.0
        if dice > best_dice:
            best_dice, best_t = dice, t
    return thresholds[0] if best_t is None else best_t


def map_metrics(prob_map, gt_bin, threshold):
    """AP plus thresholded pixel metrics for one map."""
    binary = prob_map >= threshold
    tp = np.count_nonzero(binary & gt_bin)
    fp = np.count_nonzero(binary & ~gt_bin)
    tn = np.count_nonzero(~binary & ~gt_bin)
    fn = np.count_nonzero(~binary & gt_bin)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    ap = average_precision_score(gt_bin.astype(np.uint8).ravel(), prob_map.astype(np.float32).ravel())

    return {
        "AP": ap,
        "accuracy": (tp + tn) / (tp + fp + tn + fn),
        "precision": precision,
        "recall": recall,
        "IoU": tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0,
        "Dice": (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0,
        "F1 Score": (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0.0,
    }


def pixel_wise_calibration(prob_map, gt_bin, num_bins=10):
    """Per-bin accuracy, mean confidence and pixel count, for equal-width bins on [0, 1]."""
    prob_flat = prob_map.ravel()
    gt_flat = gt_bin.ravel().astype(np.float32)

    bin_edges = np.linspace(0, 1, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_ids = np.clip(np.digitize(prob_flat, bin_edges) - 1, 0, num_bins - 1)

    counts = np.bincount(bin_ids, minlength=num_bins).astype(np.float64)
    acc_sum = np.bincount(bin_ids, weights=gt_flat, minlength=num_bins)
    conf_sum = np.bincount(bin_ids, weights=prob_flat, minlength=num_bins)

    valid = counts > 0
    accuracy = np.where(valid, acc_sum / np.maximum(counts, 1), 0.0)
    confidence = np.where(valid, conf_sum / np.maximum(counts, 1), 0.0)
    return bin_centers, accuracy, confidence, counts


# ---------------------------------------------------------------------------
# Worker: one map
# ---------------------------------------------------------------------------

def load_pair(filename, map_dir, gt_dir):
    """(max-normalised map, GT foreground) for one image, or None if either is missing."""
    prob_map = cv2.imread(os.path.join(map_dir, filename), cv2.IMREAD_GRAYSCALE)
    if prob_map is None:
        return None
    gt_path = find_annotation(gt_dir, os.path.splitext(filename)[0])
    if gt_path is None:
        return None

    prob_map = prob_map.astype(np.float64)
    if prob_map.max() > 0:
        prob_map /= prob_map.max()

    gt = load_gt_instances(gt_path)
    if gt.shape != prob_map.shape:
        gt = cv2.resize(gt, (prob_map.shape[1], prob_map.shape[0]), interpolation=cv2.INTER_NEAREST)
    return prob_map, gt > 0


def process_map(filename, map_dir, gt_dir, num_bins, threshold):
    """Scores for one map. threshold=None uses the per-image best-Dice threshold."""
    pair = load_pair(filename, map_dir, gt_dir)
    if pair is None:
        return None
    prob_map, gt_bin = pair

    _, accuracy, confidence, counts = pixel_wise_calibration(prob_map, gt_bin, num_bins)
    if threshold is None:
        threshold = best_dice_threshold(gt_bin, prob_map)
    metrics = map_metrics(prob_map, gt_bin, threshold)
    return accuracy, confidence, counts, metrics, threshold


# ---------------------------------------------------------------------------
# One folder of maps
# ---------------------------------------------------------------------------

def evaluate_map_dir(map_dir, gt_dir, threshold_mode='fixed', threshold=0.5,
                     subset_size=None, num_bins=10, max_workers=8, verbose=True):
    """
    Mean metrics and ECE for every map in map_dir. Returns (ece, mean_metrics),
    or (None, {}) if nothing could be evaluated. mean_metrics includes the
    threshold used ('threshold', the mean of the per-image thresholds for 'best').
    """
    if threshold_mode not in THRESHOLD_MODES:
        raise ValueError(f"Unknown threshold_mode '{threshold_mode}', expected one of {THRESHOLD_MODES}")

    if threshold_mode == 'mean_best':
        _, best = evaluate_map_dir(map_dir, gt_dir, 'best', subset_size=subset_size,
                                   num_bins=num_bins, max_workers=max_workers, verbose=False)
        if not best:
            return None, {}
        print(f"  Rerunning at mean best threshold: {best['threshold']:.4f}")
        return evaluate_map_dir(map_dir, gt_dir, 'fixed', threshold=best['threshold'],
                                subset_size=subset_size, num_bins=num_bins, max_workers=max_workers)

    filenames = sorted(f for f in os.listdir(map_dir) if f.endswith(('.png', '.jpg')))
    if subset_size is not None:
        filenames = filenames[:subset_size]

    worker = partial(process_map, map_dir=map_dir, gt_dir=gt_dir, num_bins=num_bins,
                     threshold=threshold if threshold_mode == 'fixed' else None)

    all_accuracy = np.zeros(num_bins)
    all_confidence = np.zeros(num_bins)
    all_counts = np.zeros(num_bins)
    per_image, thresholds = [], []

    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        for result in exe.map(worker, filenames, chunksize=32):
            if result is None:
                continue
            accuracy, confidence, counts, metrics, t = result
            all_accuracy += accuracy * counts
            all_confidence += confidence * counts
            all_counts += counts
            per_image.append(metrics)
            thresholds.append(t)

    if not per_image:
        print("  No results, check paths.")
        return None, {}

    valid = all_counts > 0
    all_accuracy[valid] /= all_counts[valid]
    all_confidence[valid] /= all_counts[valid]
    ece = np.sum((all_counts[valid] / np.sum(all_counts))
                 * np.abs(all_accuracy[valid] - all_confidence[valid]))

    mean_metrics = {k: np.mean([m[k] for m in per_image]) for k in per_image[0]}
    mean_metrics["threshold"] = float(np.mean(thresholds))
    mean_metrics["n_images"] = len(per_image)
    if len(per_image) < len(filenames):
        print(f"  {len(filenames) - len(per_image)} map(s) skipped: unreadable or no matching GT")

    if verbose:
        print("  Mean metrics across all maps:")
        for metric, value in mean_metrics.items():
            print(f"    {metric}: {value:.4f}")
        print(f"    ECE: {ece:.4f}")
    return ece, mean_metrics


# ---------------------------------------------------------------------------
# A folder of results folders
# ---------------------------------------------------------------------------

def select_one_per_config(subdirs, seed_pattern=SEED_PATTERN):
    """
    Keep one folder per config (the lowest seed). The config key is the folder
    name with the seed token removed; folders without one are kept as they are.
    """
    chosen = {}  # config key -> (seed, folder name)
    for d in subdirs:
        m = re.search(seed_pattern, d)
        seed = int(m.group(1)) if m else -1
        key = re.sub(seed_pattern, '', d)
        if key not in chosen or seed < chosen[key][0]:
            chosen[key] = (seed, d)

    kept = sorted(name for _, name in chosen.values())
    print(f"One run per config: keeping {len(kept)} folder(s), skipping {len(subdirs) - len(kept)} other seed(s).")
    for d in kept:
        print(f"  keep: {d}")
    return kept


def evaluate_results_folder(folder_path, gt_dir, output_excel, threshold_mode='fixed',
                            threshold=0.5, map_types=('uncertainty', 'fg_prob'),
                            one_per_config=True, seed_pattern=SEED_PATTERN,
                            subset_size=None, num_bins=10, max_workers=8):
    """
    Evaluate every results folder under folder_path and write one Excel row
    per folder, with columns <map_type>_<metric> for each map type.

    one_per_config=True (the default) keeps only the lowest seed of each
    config (see select_one_per_config); set it to False to evaluate every seed.
    """
    subdirs = sorted(d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d)))
    if one_per_config:
        subdirs = select_one_per_config(subdirs, seed_pattern)

    prefixes = {'uncertainty': 'unc', 'fg_prob': 'prob'}
    rows = []
    for run_dir in subdirs:
        row = {"folder_name": run_dir}
        for map_type in map_types:
            map_dir = os.path.join(folder_path, run_dir, map_type)
            if not os.path.isdir(map_dir):
                continue
            print(f"\nEvaluating {map_type} for: {run_dir}")
            ece, mean_metrics = evaluate_map_dir(
                map_dir, gt_dir, threshold_mode=threshold_mode, threshold=threshold,
                subset_size=subset_size, num_bins=num_bins, max_workers=max_workers)
            if ece is None:
                continue
            prefix = prefixes.get(map_type, map_type)
            row[f"{prefix}_ECE"] = ece
            for metric, val in mean_metrics.items():
                row[f"{prefix}_{metric}"] = val
        if len(row) > 1:
            rows.append(row)

    if not rows:
        print("\nNo valid folders found to evaluate.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    first = [c for c in ["folder_name", "unc_ECE", "prob_ECE"] if c in df.columns]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_excel(output_excel, index=False)
    print(f"\nAll results saved to {output_excel}")
    return df


# ---------------------------------------------------------------------------
# Plotting (for interactive use)
# ---------------------------------------------------------------------------

def plot_calibration_curve(accuracy, confidence):
    """Reliability diagram from pixel_wise_calibration's accuracy and confidence."""
    valid = accuracy > 0
    max_accuracy = np.round(np.max(accuracy), 2)

    plt.figure()
    plt.axhline(y=max_accuracy, color='r', linestyle='--', label='Max Accuracy', alpha=0.5)
    plt.plot(confidence[valid], accuracy[valid], marker='o', label='Calibration Curve')
    plt.plot([0, 1], [0, 1], linestyle='-', color='gray', label='Perfect Calibration', alpha=0.5)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    for spine in ('top', 'right', 'left'):
        plt.gca().spines[spine].set_visible(False)
    plt.xlabel('Normalised map value')
    plt.ylabel('Accuracy')
    plt.yticks(list(plt.yticks()[0]) + [max_accuracy])
    plt.title('Pixel-wise Calibration Curve')
    plt.legend(frameon=False)
    plt.show()


def visualise_thresholds(prob_map, gt_bin, image=None, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """3 x 3 grid of the map thresholded at each value, over the image (with GT contours) or the GT."""
    plt.figure(figsize=(12, 8))
    gt = gt_bin.astype(np.float32)
    for i, thresh in enumerate(thresholds):
        plt.subplot(3, 3, i + 1)
        binary = (prob_map >= thresh).astype(np.float32)
        if image is not None:
            overlay = image.copy().astype(np.float32) / 255.0
            overlay[:, :, 0] = np.clip(overlay[:, :, 0] + binary * 0.5, 0, 1)
            contours, _ = cv2.findContours((gt * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (0, 1, 0), 2)
        else:
            overlay = np.stack([binary, gt, binary * gt], axis=-1)
        plt.imshow(overlay)
        plt.title(f'Threshold: {thresh}')
        plt.axis('off')
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    evaluate_results_folder(
        folder_path='DATA_LOCATION',   # input: folder containing the results_* folders written by run_fvi_seg.py
        gt_dir='DATA_LOCATION',        # input: folder of test-set GT masks (<image>.png or <image>.npy)
        output_excel='DATA_LOCATION',  # output: path of the Excel file to write (.xlsx)
        threshold_mode='fixed',        # 'fixed', 'best' or 'mean_best'
        one_per_config=True,           # True -> only the lowest seed of each config; False -> every seed
        max_workers=8,
    )
