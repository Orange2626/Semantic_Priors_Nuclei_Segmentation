#!/usr/bin/env python
"""
Re-evaluate every evaluation_* folder (UNet++, UNet, nnU-Net) against the GT
test masks and write all results to one CSV (plus a mean/std summary).

Folder names give dataset / architecture / mode / label setting / seed:
    evaluation_{dataset}_{mode}{_50|_10}_seed{N}            -> UNet++
    evaluation_{dataset}_unet_{mode}{_50|_10}_seed{N}       -> UNet
    evaluation_{dataset}_nnunet_{mode}{_50|_10}_seed{N}     -> nnU-Net
The label setting goes in the label_pct column: 100 (no suffix), 50 (_50) or 10 (_10).
use_50 / use_10 are kept as boolean columns for existing analysis code.

Metrics, from each folder's preds/ (foreground probability, uint8 = prob*255):

  Pixel level (foreground vs GT foreground, pooled over the test set):
    pixel_dsc, pixel_precision, pixel_recall

  Pixel level, per image then averaged over images (HoVer-Net convention,
  what most nuclei papers report as "Dice"):
    pixel_dsc_img
    Images with no GT and no predicted foreground are skipped (Dice is
    undefined there); images with no GT but some predicted foreground score 0.
    pixel_dsc pools pixels over the set, so large crowded images dominate it;
    pixel_dsc_img weights every image equally, so sparse images with false
    positives pull it down. The two can differ by several points.

  Oracle instance level (rough instance numbers, NOT a real instance method):
    One point per GT nucleus (the most interior pixel of the nucleus). The
    predicted foreground is split into Voronoi cells around those points, so
    each cell becomes one predicted instance. Instances are matched to GT at
    IoU > 0.5 (as in train.py) -> oracle_precision, oracle_recall, oracle_f1.
    Because the oracle knows where every GT nucleus is, this is an upper bound
    on what a point-seeded split of the foreground could achieve; it mainly
    reflects how well the foreground shape fits each nucleus.
    Images with no GT nuclei: every predicted connected component is an FP.

    On the same oracle instances (standard definitions, as in HoVer-Net):
      oracle_dq  = TP / (TP + FP/2 + FN/2)              (IoU > 0.5 matching)
      oracle_sq  = mean IoU of the matched pairs
      oracle_pq  = DQ * SQ
      oracle_aji = Aggregated Jaccard Index (Kumar et al.): each GT nucleus is
                   paired with its highest-IoU prediction; unpaired predictions
                   are added to the union.
    These four are computed per image and averaged over images (HoVer-Net
    convention). Images with no GT nuclei and no predictions are skipped
    (the metrics are undefined there); images with no GT but some predictions
    score 0. oracle_pq_pooled pools TP/FP/FN and IoUs over the whole test set
    instead (CoNIC / Lizard convention), which weights crowded images more.

Usage:
    python reeval_all.py <folder of evaluation_* folders> [<another folder> ...] \
        --out <results.csv> --workers 8
GT locations come from common.DATASET_ROOTS (override with --dataset_root NAME=PATH).
"""
import os
import re
import json
import argparse
from multiprocessing import Pool

import numpy as np
import cv2
from scipy import ndimage

from common import DATASET_ROOTS, load_mask_file

ARCH_NAMES = {None: 'unetpp', 'unet': 'unet', 'nnunet': 'nnunet'}
FOLDER_RE = re.compile(
    r'^evaluation_(?P<dataset>cpm17|Lizard|PanNuke)'
    r'(?:_(?P<arch>unet|nnunet))?'
    r'_(?P<mode>default|uncertainty|cluster|points|TIL)'
    r'(?:_(?P<pct>50|10))?_seed(?P<seed>\d+)$')


def gt_points(true_instances):
    """One point per GT nucleus: its most interior pixel (always inside the nucleus,
    unlike the centroid of a non-convex shape). Returns ids and (row, col) arrays."""
    ids = np.unique(true_instances)
    ids = ids[ids != 0]
    rows, cols = [], []
    objs = ndimage.find_objects(true_instances)   # objs[k-1] = bounding box of label k
    for i_id in ids:
        sl = objs[i_id - 1]
        crop = np.pad(true_instances[sl] == i_id, 1)
        dist = ndimage.distance_transform_edt(crop)
        r, c = np.unravel_index(np.argmax(dist), dist.shape)
        rows.append(sl[0].start + r - 1)
        cols.append(sl[1].start + c - 1)
    return ids, np.array(rows, dtype=int), np.array(cols, dtype=int)


def oracle_instances(fg_pred, true_instances):
    """Split predicted foreground into Voronoi cells around GT nucleus points."""
    ids, rows, cols = gt_points(true_instances)
    if len(ids) == 0:
        _, comps = cv2.connectedComponents(fg_pred.astype(np.uint8))
        return comps
    seeds = np.zeros(true_instances.shape, dtype=np.int32)
    seeds[rows, cols] = np.arange(1, len(ids) + 1)
    # nearest seed for every pixel
    _, (ri, ci) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    cells = seeds[ri, ci]
    return np.where(fg_pred > 0, cells, 0)


def instance_stats(true_instances, pred_instances):
    """All instance metrics for one image from a single GT x prediction overlap table.

    Returns a dict with
      tp, fp, fn   : IoU > 0.5 matching (same counting as the train.py loop; IoU > 0.5
                     links each GT nucleus to at most one prediction and vice versa)
      iou_sum      : sum of IoUs of the matched pairs (for SQ / PQ)
      aji_c, aji_u : AJI numerator / denominator (Kumar et al.)
    """
    t_vals, t_lab = np.unique(true_instances, return_inverse=True)
    p_vals, p_lab = np.unique(pred_instances, return_inverse=True)
    t_lab = t_lab.ravel(); p_lab = p_lab.ravel()
    n_t, n_p = len(t_vals), len(p_vals)
    inter_all = np.bincount(t_lab * n_p + p_lab, minlength=n_t * n_p).reshape(n_t, n_p)
    t_fg, p_fg = t_vals != 0, p_vals != 0
    t_area = inter_all.sum(1)[t_fg]                     # GT nucleus areas
    p_area = inter_all.sum(0)[p_fg]                     # prediction areas
    inter = inter_all[np.ix_(t_fg, p_fg)].astype(np.int64)
    union = t_area[:, None] + p_area[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(union > 0, inter / union, 0.0)

    # PQ family
    hit = iou > 0.5
    tp = int(hit.any(1).sum())
    fp = int(len(p_area)) - int(hit.any(0).sum())
    fn = int(len(t_area)) - tp
    iou_sum = float(iou[hit].sum())

    # AJI: each GT nucleus -> its highest-IoU prediction (if it overlaps any)
    aji_c = aji_u = 0
    used = np.zeros(len(p_area), dtype=bool)
    for g in range(len(t_area)):
        if len(p_area) and inter[g].max() > 0:
            j = int(np.argmax(iou[g]))
            aji_c += int(inter[g, j])
            aji_u += int(union[g, j])
            used[j] = True
        else:
            aji_u += int(t_area[g])
    aji_u += int(p_area[~used].sum())
    return dict(tp=tp, fp=fp, fn=fn, iou_sum=iou_sum, aji_c=aji_c, aji_u=aji_u)


def match_instances(true_instances, pred_instances):
    s = instance_stats(true_instances, pred_instances)
    return s['tp'], s['fp'], s['fn']


def pq_terms(tp, fp, fn, iou_sum):
    dq = safe_div(tp, tp + 0.5 * fp + 0.5 * fn)
    sq = safe_div(iou_sum, tp)
    return dq, sq, dq * sq


def parse_orig_dsc(path):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.split(':')[0].strip() == 'Pixel DSC':
                    try:
                        return float(line.split(':', 1)[1])
                    except ValueError:
                        pass
    return np.nan


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def evaluate_folder(task):
    folder, meta, dataset_root, threshold = task
    with open(os.path.join(dataset_root, 'train_val_test_split.json')) as f:
        test_files = json.load(f)['test']
    mask_dir = os.path.join(dataset_root, 'test', 'masks')
    pred_dir = os.path.join(folder, 'preds')

    ptp = pfp = pfn = 0
    otp = ofp = ofn = 0
    o_iou_sum = 0.0
    per_image = []          # (dq, sq, pq, aji) for images where they are defined
    per_image_dsc = []      # pixel Dice per image, where defined
    n_done = n_missing = 0
    for fname in test_files:
        fg_prob = cv2.imread(os.path.join(pred_dir, fname), cv2.IMREAD_GRAYSCALE)
        if fg_prob is None:
            n_missing += 1
            continue
        true_instances = load_mask_file(os.path.join(mask_dir, fname))
        if fg_prob.shape != true_instances.shape:
            raise ValueError(f"{folder}: pred {fg_prob.shape} vs GT {true_instances.shape} for {fname}")

        fg_pred = (fg_prob / 255.0 > threshold).astype(np.uint8)
        true_fg = true_instances > 0
        itp = int(np.logical_and(fg_pred == 1, true_fg).sum())
        ifp = int(np.logical_and(fg_pred == 1, ~true_fg).sum())
        ifn = int(np.logical_and(fg_pred == 0, true_fg).sum())
        ptp += itp; pfp += ifp; pfn += ifn
        if itp + ifp + ifn > 0:                  # skip images with no GT and no predicted fg
            per_image_dsc.append(2 * itp / (2 * itp + ifp + ifn))

        s = instance_stats(true_instances, oracle_instances(fg_pred, true_instances))
        otp += s['tp']; ofp += s['fp']; ofn += s['fn']; o_iou_sum += s['iou_sum']
        if s['tp'] + s['fp'] + s['fn'] > 0:      # skip images with no GT and no predictions
            per_image.append((*pq_terms(s['tp'], s['fp'], s['fn'], s['iou_sum']),
                              safe_div(s['aji_c'], s['aji_u'])))
        n_done += 1

    o_prec, o_rec = safe_div(otp, otp + ofp), safe_div(otp, otp + ofn)
    img_means = np.mean(per_image, axis=0) if per_image else np.zeros(4)
    _, _, pq_pooled = pq_terms(otp, ofp, ofn, o_iou_sum)
    row = dict(meta)
    row.update(
        folder=os.path.basename(folder), n_images=n_done, n_missing=n_missing,
        pixel_dsc=safe_div(2 * ptp, 2 * ptp + pfp + pfn),
        pixel_dsc_img=float(np.mean(per_image_dsc)) if per_image_dsc else 0.0,
        n_images_dsc=len(per_image_dsc),
        pixel_precision=safe_div(ptp, ptp + pfp),
        pixel_recall=safe_div(ptp, ptp + pfn),
        oracle_precision=o_prec, oracle_recall=o_rec,
        oracle_f1=safe_div(2 * o_prec * o_rec, o_prec + o_rec),
        oracle_dq=img_means[0], oracle_sq=img_means[1], oracle_pq=img_means[2], oracle_aji=img_means[3],
        oracle_pq_pooled=pq_pooled,
        oracle_tp=otp, oracle_fp=ofp, oracle_fn=ofn, n_images_instance=len(per_image),
        orig_pixel_dsc=parse_orig_dsc(os.path.join(folder, 'results.txt')),
        path=folder,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description='Re-evaluate all evaluation_* folders into one CSV')
    parser.add_argument('roots', nargs='+', help='Folder(s) containing evaluation_* folders')
    parser.add_argument('--out', default='all_results.csv')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--dataset_root', action='append', default=[], metavar='NAME=PATH',
                        help='Override a GT dataset root, e.g. --dataset_root cpm17=/path/to/cpm17_FVI_ready')
    args = parser.parse_args()

    import pandas as pd

    roots = dict(DATASET_ROOTS)
    for item in args.dataset_root:
        name, path = item.split('=', 1)
        roots[name] = path

    tasks, skipped = [], []
    for root in args.roots:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isdir(path) or not name.startswith('evaluation_'):
                continue
            m = FOLDER_RE.match(name)
            if not m or not os.path.isdir(os.path.join(path, 'preds')):
                skipped.append(name)
                continue
            pct = int(m['pct'] or 100)
            meta = dict(arch=ARCH_NAMES[m['arch']], dataset=m['dataset'], mode=m['mode'],
                        label_pct=pct, use_50=(pct == 50), use_10=(pct == 10),
                        seed=int(m['seed']))
            tasks.append((path, meta, roots[m['dataset']], args.threshold))

    print(f"Found {len(tasks)} evaluation folders" + (f", skipped {len(skipped)}: {skipped}" if skipped else ""))
    if not tasks:
        return

    rows = []
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(evaluate_folder, tasks), 1):
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {row['folder']}: DSC {row['pixel_dsc']:.4f} (img {row['pixel_dsc_img']:.4f})  "
                  f"P {row['pixel_precision']:.4f}  R {row['pixel_recall']:.4f}  oracle F1 {row['oracle_f1']:.4f}  PQ {row['oracle_pq']:.4f}  AJI {row['oracle_aji']:.4f}")

    keys = ['arch', 'dataset', 'mode', 'label_pct', 'seed']
    df = pd.DataFrame(rows).sort_values(keys, ascending=[True, True, True, False, True]).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"\nPer-run results : {args.out}")

    metrics = ['pixel_dsc', 'pixel_dsc_img', 'pixel_precision', 'pixel_recall', 'oracle_precision', 'oracle_recall', 'oracle_f1',
               'oracle_dq', 'oracle_sq', 'oracle_pq', 'oracle_aji', 'oracle_pq_pooled']
    summary = df.groupby(keys[:-1])[metrics].agg(['mean', 'std'])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, 'n_seeds', df.groupby(keys[:-1]).size())
    summary_path = os.path.splitext(args.out)[0] + '_summary.csv'
    summary.reset_index().to_csv(summary_path, index=False)
    print(f"Mean/std (seeds): {summary_path}")

    diff = (df['pixel_dsc'] - df['orig_pixel_dsc']).abs()
    if diff.notna().any():
        worst = df.loc[diff.idxmax(), 'folder']
        print(f"Max |re-eval DSC - results.txt DSC|: {diff.max():.4f} ({worst}). preds are saved as 8-bit, "
              f"so pixels with probability in (0.5, 0.502] flip to background; this only matters "
              f"for models with many pixels close to 0.5 (e.g. undertrained runs).")
    if (df['n_missing'] > 0).any():
        print("WARNING: some folders are missing predictions:\n" +
              df.loc[df['n_missing'] > 0, ['folder', 'n_images', 'n_missing']].to_string(index=False))


if __name__ == '__main__':
    main()