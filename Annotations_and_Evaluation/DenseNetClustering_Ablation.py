"""
Point-supervised clustering pseudo-label ablation over label proportion (lp),
seed jitter, fallback disc radius and mask mode.

Modes (see clustering.py): 'cluster', 'cluster_no_disk', 'disk'.

Seed points follow the shared protocol in point_utils.py, so at a given lp
(with no jitter) they are identical to those used by the TILAnno scripts.

Reported metrics
    pixel    : Dice, precision, recall
    instance : AJI, AJI+, DQ, SQ, PQ (see instance_metrics.py)

Instances come from the Voronoi split of each mask (voronoi_utils.split_by_voronoi),
the same split the TILAnno sweep uses by default.

Output: <out_dir>/ablation_summary.csv and <out_dir>/ablation_per_image.csv,
and, with save_labels=True, overlays and instance maps in <out_dir>/cluster_labels/.
"""

import os
import csv
import itertools
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from skimage import morphology
from tqdm import tqdm

from clustering import DISKS, MODES, build_mask, cluster_nuclei, point_raster
from instance_metrics import compute_instance_metrics, load_gt_instances
from point_utils import RNG_SEED, ablate_points, find_annotation, load_aux_map, load_seeds
from voronoi_utils import create_voronoi_label, split_by_voronoi

PIXEL_METRICS = ['dice', 'precision', 'recall']
INSTANCE_METRICS = ['aji', 'aji_plus', 'dq', 'sq', 'pq']
COUNT_METRICS = ['n_true', 'n_pred']
ALL_METRICS = PIXEL_METRICS + INSTANCE_METRICS + COUNT_METRICS
METRIC_LABELS = {
    'dice': 'Dice', 'precision': 'Prec', 'recall': 'Rec',
    'aji': 'AJI', 'aji_plus': 'AJI+', 'dq': 'DQ', 'sq': 'SQ', 'pq': 'PQ',
    'n_true': 'N_true', 'n_pred': 'N_pred',
}
CONFIG_FIELDS = ['lp', 'jitter_min', 'jitter_range', 'radius', 'mode']


# ---------------------------------------------------------------------------
# Evaluation and saving
# ---------------------------------------------------------------------------

def evaluate_segmentation(pred, gt):
    """Pixel-level Dice, precision and recall."""
    p, g = pred > 0, gt > 0
    tp = np.sum(p & g)
    return {'dice': 2 * tp / (np.sum(p) + np.sum(g) + 1e-5),
            'precision': tp / (np.sum(p) + 1e-5),
            'recall': tp / (np.sum(g) + 1e-5)}


def save_label(mask, background, points, cfg, out_dir, name, pred_inst):
    """Overlay (green = nuclei, red = background away from the points) plus the instance map."""
    lp, jmin, jrng, r, mode = cfg
    stem = f"{name}_{mode}_LP{lp}_Jmin{jmin}_Jrng{jrng}_R{r}"
    h, w = mask.shape
    far_from_points = morphology.dilation(point_raster(points, h, w), DISKS[4]) == 0
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[mask] = [0, 255, 0]
    overlay[background & ~mask & far_from_points] = [0, 0, 255]
    cv2.imwrite(str(out_dir / f"{stem}_cluster.png"), overlay)
    cv2.imwrite(str(out_dir / f"{stem}_inst.png"), pred_inst.astype(np.uint16))


# ---------------------------------------------------------------------------
# Worker: one image, every configuration
# ---------------------------------------------------------------------------

def process_image(args):
    img_path, ann_dir, aux_dir, label_dir, grid, rng_seed = args
    name = img_path.stem

    ann_path = find_annotation(ann_dir, name)
    if ann_path is None:
        return None
    image = cv2.imread(str(img_path))
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = image.shape[:2]

    gt_inst = load_gt_instances(ann_path)
    seeds = load_seeds(ann_path)
    aux_map = load_aux_map(aux_dir, name)
    needs_clustering = any(m != 'disk' for m in grid['modes'])

    results = {}
    for lp, jmin, jrng in itertools.product(grid['lps'], grid['jitter_mins'], grid['jitter_ranges']):
        points = ablate_points(seeds, lp, H, W, jitter_range=jrng, jitter_min=jmin, seed=rng_seed)
        label_vor, _ = create_voronoi_label((H, W), points)
        boundary = label_vor[:, :, 0] > 0
        if needs_clustering:
            nuclei, background = cluster_nuclei(image, points, label_vor, aux_map=aux_map)
        else:
            nuclei = background = np.zeros((H, W), dtype=bool)

        for r, mode in itertools.product(grid['radii'], grid['modes']):
            cfg = (lp, jmin, jrng, r, mode)
            mask = build_mask(mode, nuclei, points, r)
            pred_inst = split_by_voronoi(mask, boundary)
            results[cfg] = {**evaluate_segmentation(mask, gt_inst > 0),
                            **compute_instance_metrics(gt_inst, pred_inst)}
            if label_dir is not None:
                save_label(mask, background, points, cfg, label_dir, name, pred_inst)

    return name, results


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_ablation(img_dir, ann_dir, out_dir, lps, radii, modes=('cluster',),
                 jitter_mins=(0,), jitter_ranges=(0,), aux_dir=None,
                 save_labels=False, max_workers=None, rng_seed=RNG_SEED):
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}', expected one of {MODES}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_dir = out_dir / "cluster_labels" if save_labels else None
    if label_dir is not None:
        label_dir.mkdir(parents=True, exist_ok=True)

    grid = {'lps': lps, 'jitter_mins': jitter_mins, 'jitter_ranges': jitter_ranges,
            'radii': radii, 'modes': modes}
    configs = list(itertools.product(lps, jitter_mins, jitter_ranges, radii, modes))

    img_files = sorted(Path(img_dir).glob("*.png"))
    args = [(p, ann_dir, aux_dir, label_dir, grid, rng_seed) for p in img_files]

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_image, a) for a in args]
        for f in tqdm(as_completed(futures), total=len(futures)):
            res = f.result()
            if res is not None:
                results.append(res)

    if not results:
        print("No images processed.")
        return None

    results.sort(key=lambda x: x[0])
    names = [n for n, _ in results]
    # stacked[m] has shape (n_images, n_configs)
    stacked = {m: np.array([[res[cfg][m] for cfg in configs] for _, res in results], dtype=float)
               for m in ALL_METRICS}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN columns
        mean = {m: np.nanmean(stacked[m], axis=0) for m in ALL_METRICS}
        std = {m: np.nanstd(stacked[m], axis=0) for m in ALL_METRICS}
    n_valid = np.sum(np.isfinite(stacked['dice']), axis=0)

    # Console table
    report = PIXEL_METRICS + INSTANCE_METRICS
    head = (f"{'Mode':>15} {'LP':>5} {'Jmin':>5} {'Jrng':>5} {'R':>3} {'N':>4} | "
            + " ".join(f"{METRIC_LABELS[m]:>15}" for m in report) + f" | {'N_pred/N_true':>13}")
    print(f"\nResults for {img_dir}  (mean ± std over images)")
    print(head)
    print("-" * len(head))
    for k, (lp, jmin, jrng, r, mode) in enumerate(configs):
        cells = " ".join(f"{mean[m][k]:>7.4f}±{std[m][k]:<7.4f}" for m in report)
        counts = f"{mean['n_pred'][k]:.1f}/{mean['n_true'][k]:.1f}"
        print(f"{mode:>15} {lp:>5} {jmin:>5} {jrng:>5} {r:>3} {n_valid[k]:>4} | {cells} | {counts:>13}")

    # CSVs
    summary_csv = out_dir / "ablation_summary.csv"
    with open(summary_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(CONFIG_FIELDS + ["n_images"]
                    + [f"{s}_{m}" for m in ALL_METRICS for s in ("mean", "std")])
        for k, cfg in enumerate(configs):
            row = list(cfg) + [int(n_valid[k])]
            for m in ALL_METRICS:
                row += [f"{mean[m][k]:.6f}", f"{std[m][k]:.6f}"]
            wr.writerow(row)

    per_image_csv = out_dir / "ablation_per_image.csv"
    with open(per_image_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image"] + CONFIG_FIELDS + ALL_METRICS)
        for i, name in enumerate(names):
            for k, cfg in enumerate(configs):
                wr.writerow([name] + list(cfg) + [f"{stacked[m][i, k]:.6f}" for m in ALL_METRICS])

    print(f"\nSaved {summary_csv}\nSaved {per_image_csv}")
    return names, configs, stacked


if __name__ == "__main__":
    run_ablation(
        img_dir='DATA_LOCATION',  # input: folder of test images (<image>.png)
        ann_dir='DATA_LOCATION',  # input: folder of GT instance masks, used for the seed points and for scoring (<image>.png or <image>.npy)
        aux_dir=None,             # input (optional): folder of FVI uncertainty maps (<image>.png) used as an extra clustering feature, or None
        out_dir='DATA_LOCATION',  # output: folder for the summary and per-image CSVs
        lps=[0.1, 0.25, 0.5, 0.75, 1.0],
        radii=[10],
        modes=('cluster', 'cluster_no_disk', 'disk'),
        jitter_mins=[0],
        jitter_ranges=[0],
        save_labels=False,
        max_workers=os.cpu_count(),
    )
