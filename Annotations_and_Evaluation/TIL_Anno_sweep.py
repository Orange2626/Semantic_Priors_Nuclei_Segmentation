"""
TILAnno parameter sweep with evaluation.

Runs TILAnno for every combination of D (nucleus diameter), lp (label
proportion) and jitter_max over each dataset, scores every image, and writes
per-image scores plus summary statistics to an Excel workbook.

Seed points follow the shared protocol in point_utils.py, so at a given lp
they are identical to those used by the clustering scripts.

Reported metrics
    pixel    : DSC, precision, recall
    instance : AJI, AJI+, DQ, SQ, PQ (see instance_metrics.py)

TILAnno outputs a binary mask; instances are taken from it with instance_mode:
    'voronoi' : cut along the Voronoi partition of the seed points, as in the
                clustering scripts, so the methods differ only in their
                foreground masks (default)
    'cc'      : connected components of the mask (raw output)
    'seeds'   : marker-controlled watershed from the seed points
"""

import os
import glob
import itertools
import multiprocessing
import concurrent.futures

import cv2
import numpy as np
from tqdm import tqdm
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from LI_AnnoFastv2 import load_grey, tilanno_mask
from instance_metrics import compute_instance_metrics, load_gt_instances, mask_to_instances
from point_utils import RNG_SEED, ablate_points, find_annotation, load_seeds
from voronoi_utils import voronoi_instances


PIXEL_METRICS = ['dsc', 'precision', 'recall']
INSTANCE_METRICS = ['aji', 'aji_plus', 'dq', 'sq', 'pq']
METRICS = PIXEL_METRICS + INSTANCE_METRICS
COUNT_METRICS = ['n_true', 'n_pred']
METRIC_LABELS = {
    'dsc': 'DSC', 'precision': 'Precision', 'recall': 'Recall',
    'aji': 'AJI', 'aji_plus': 'AJI+', 'dq': 'DQ', 'sq': 'SQ', 'pq': 'PQ',
    'n_true': 'N True', 'n_pred': 'N Pred',
}


def combo_key_of(D, lp, jitter_max):
    return f"D={D}_lp={lp:.2f}_jmax={jitter_max:.1f}"


# ---------------------------------------------------------------------------
# Pixel-level metrics
# ---------------------------------------------------------------------------

def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Pixel-level DSC, precision and recall between two binary masks."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    dsc = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return {'dsc': float(dsc), 'precision': float(precision), 'recall': float(recall)}


# ---------------------------------------------------------------------------
# Worker: one image, one parameter combination
# ---------------------------------------------------------------------------

def process_image(img_path, ann_dir, a):
    """Run TILAnno on one image and return (name, metrics or error message, ok)."""
    name = os.path.basename(img_path)
    try:
        ann_path = find_annotation(ann_dir, os.path.splitext(name)[0])
        if ann_path is None:
            return name, "No .png or .npy annotation, image skipped", False
        seeds = load_seeds(ann_path)
        if len(seeds) == 0:
            return name, "No seeds found, image skipped", False

        Img = load_grey(img_path)
        h, w = Img.shape
        points = ablate_points(seeds, a['lp'], h, w, jitter_range=a['jitter_max'], seed=a['rng_seed'])

        mask = tilanno_mask(Img, points, a['D'], **a['tilanno'])
        if a['instance_mode'] == 'voronoi':
            pred_inst = voronoi_instances(mask, points)
        else:
            pred_inst = mask_to_instances(mask, points=points, mode=a['instance_mode'])

        gt_inst = load_gt_instances(ann_path)
        metrics = compute_metrics(mask, gt_inst > 0)
        metrics.update(compute_instance_metrics(gt_inst, pred_inst))

        if a['save_subdir']:
            os.makedirs(a['save_subdir'], exist_ok=True)
            out_name = os.path.splitext(name)[0] + '.png'
            cv2.imwrite(os.path.join(a['save_subdir'], out_name), pred_inst.astype(np.uint16))

        return name, metrics, True

    except Exception as e:
        return name, f"Error: {e}", False


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _finite(vals):
    return np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)


def _agg_mean(vals):
    a = _finite(vals)
    return float(a.mean()) if a.size else None


def _agg_std(vals):
    a = _finite(vals)
    return float(a.std()) if a.size else None


def _clean(v):
    """openpyxl writes NaN as an invalid cell, so use blanks instead."""
    if v is None:
        return None
    try:
        return None if not np.isfinite(v) else float(v)
    except TypeError:
        return v


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep(datasets, D_values, lp_values, jitter_max_values, output_xlsx,
              save_dir=None, instance_mode='voronoi', pattern='*.png',
              num_workers=None, rng_seed=RNG_SEED, **tilanno_params):
    """
    datasets      : {name: {'img_dir': ..., 'ann_dir': ...}}
    output_xlsx   : Excel file to write
    save_dir      : if set, predicted instance maps are saved to
                    <save_dir>/<dataset>/<combo>/<image>.png (uint16)
    tilanno_params: overrides for tilanno_mask (timestep, iter_outer, ...)
    """
    num_workers = num_workers or max(1, multiprocessing.cpu_count() - 1)
    param_combos = list(itertools.product(D_values, lp_values, jitter_max_values))

    print(f"Parameter combinations : {len(param_combos)}")
    print(f"Datasets               : {list(datasets.keys())}")
    print(f"Instance mode          : {instance_mode}")
    print(f"Workers                : {num_workers}")
    print("=" * 50)

    # results[dataset][combo_key] = {'scores': {image: metrics}, 'errors': [...]}
    results = {ds: {} for ds in datasets}

    for D, lp, jitter_max in param_combos:
        combo_key = combo_key_of(D, lp, jitter_max)
        print(f"\n>>> {combo_key}")

        for ds_name, paths in datasets.items():
            img_paths = sorted(glob.glob(os.path.join(paths['img_dir'], pattern)))
            if not img_paths:
                print(f"  [{ds_name}] No images found, skipping.")
                results[ds_name][combo_key] = {'scores': {}, 'errors': []}
                continue

            args = {
                'D': D, 'lp': lp, 'jitter_max': jitter_max, 'rng_seed': rng_seed,
                'instance_mode': instance_mode, 'tilanno': tilanno_params,
                'save_subdir': os.path.join(save_dir, ds_name, combo_key) if save_dir else None,
            }
            scores, errors = {}, []

            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
                futures = [ex.submit(process_image, p, paths['ann_dir'], args) for p in img_paths]
                for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                                desc=f"  {ds_name}", unit="img", leave=False):
                    try:
                        name, val, ok = fut.result()
                        if ok:
                            scores[name] = val
                        else:
                            errors.append((name, val))
                    except Exception as e:
                        errors.append(('unknown', str(e)))

            if scores:
                sc = list(scores.values())

                def _fmt(m):
                    v = _agg_mean([s[m] for s in sc])
                    return f"{METRIC_LABELS[m]}=" + ("n/a" if v is None else f"{v:.4f}")
                summary = "  ".join(_fmt(m) for m in ['dsc', 'aji', 'aji_plus', 'pq'])
                print(f"  [{ds_name}] n={len(scores)}  {summary}"
                      + (f"  errors={len(errors)}" if errors else ""))
            results[ds_name][combo_key] = {'scores': scores, 'errors': errors}

    write_excel(results, datasets, param_combos, instance_mode, output_xlsx)
    return results


# ---------------------------------------------------------------------------
# Excel output
# ---------------------------------------------------------------------------

def write_excel(results, datasets, param_combos, instance_mode, output_xlsx):
    """Summary sheet plus one sheet per dataset per metric (images x combos, with Mean/Std/Min/Max rows)."""
    wb = Workbook()
    wb.remove(wb.active)

    hdr_font = Font(name='Arial', bold=True, color='FFFFFF', size=10)
    hdr_fill = PatternFill('solid', start_color='1F4E79')
    alt_fill = PatternFill('solid', start_color='D6E4F0')
    agg_fill = PatternFill('solid', start_color='E2EFDA')
    center   = Alignment(horizontal='center', vertical='center')
    left     = Alignment(horizontal='left',   vertical='center')
    thin     = Side(style='thin', color='BFBFBF')
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_header(cell):
        cell.font = hdr_font; cell.fill = hdr_fill
        cell.alignment = center; cell.border = border

    def style_cell(cell, alternate=False, num_fmt=None):
        cell.font = Font(name='Arial', size=10)
        cell.alignment = center; cell.border = border
        if alternate: cell.fill = alt_fill
        if num_fmt:   cell.number_format = num_fmt

    def style_agg(cell, num_fmt=None):
        cell.font = Font(name='Arial', bold=True, size=10)
        cell.fill = agg_fill; cell.alignment = center; cell.border = border
        if num_fmt: cell.number_format = num_fmt

    combo_keys = [combo_key_of(*c) for c in param_combos]

    # Summary sheet
    summary_ws = wb.create_sheet('Summary')
    summary_ws.freeze_panes = 'B2'

    s_headers = ['Dataset', 'D', 'lp', 'Jitter Max', 'Instance Mode', 'N Images']
    fmts      = [None, '0', '0.00', '0.0', None, '0']
    for m in METRICS:
        s_headers += [f'Mean {METRIC_LABELS[m]}', f'Std {METRIC_LABELS[m]}']
        fmts      += ['0.0000', '0.0000']
    for m in COUNT_METRICS:
        s_headers.append(f'Mean {METRIC_LABELS[m]}')
        fmts.append('0.0')
    s_headers.append('Errors')
    fmts.append('0')

    for col, h in enumerate(s_headers, 1):
        style_header(summary_ws.cell(row=1, column=col, value=h))
        summary_ws.column_dimensions[get_column_letter(col)].width = max(8, len(h) + 3)
    summary_ws.column_dimensions['A'].width = 18
    summary_ws.auto_filter.ref = f"A1:{get_column_letter(len(s_headers))}1"

    summary_row = 2
    for ds_name in datasets:
        for (D, lp, jitter_max), ck in zip(param_combos, combo_keys):
            entry = results[ds_name].get(ck, {'scores': {}, 'errors': []})
            sc = list(entry['scores'].values())
            alt = (summary_row % 2 == 0)

            row_data = [ds_name, D, lp, jitter_max, instance_mode, len(sc)]
            for m in METRICS:
                vals = [v.get(m) for v in sc]
                row_data += [_agg_mean(vals), _agg_std(vals)]
            for m in COUNT_METRICS:
                row_data.append(_agg_mean([v.get(m) for v in sc]))
            row_data.append(len(entry['errors']))

            for col, (val, fmt) in enumerate(zip(row_data, fmts), 1):
                c = summary_ws.cell(row=summary_row, column=col, value=_clean(val))
                style_cell(c, alternate=alt, num_fmt=fmt)
                if col == 1: c.alignment = left
            summary_row += 1

    # Per-dataset sheets, one per metric
    for ds_name in datasets:
        all_images = sorted({
            img for ck in results[ds_name] for img in results[ds_name][ck]['scores']
        })
        n_data = len(all_images)

        for metric in METRICS:
            ws = wb.create_sheet(f"{ds_name[:20]}_{metric}"[:31])
            ws.freeze_panes = 'B2'

            style_header(ws.cell(row=1, column=1, value='Image'))
            ws.column_dimensions['A'].width = 30
            for col, ck in enumerate(combo_keys, 2):
                style_header(ws.cell(row=1, column=col, value=ck))
                ws.column_dimensions[get_column_letter(col)].width = 22

            for row, img_name in enumerate(all_images, 2):
                alt = (row % 2 == 0)
                c = ws.cell(row=row, column=1, value=img_name)
                style_cell(c, alternate=alt); c.alignment = left
                for col, ck in enumerate(combo_keys, 2):
                    img_metrics = results[ds_name].get(ck, {}).get('scores', {}).get(img_name)
                    val = _clean(img_metrics.get(metric)) if img_metrics else None
                    style_cell(ws.cell(row=row, column=col, value=val),
                               alternate=alt, num_fmt='0.0000')

            agg = [('Mean', 'AVERAGE'), ('Std', 'STDEV'), ('Min', 'MIN'), ('Max', 'MAX')]
            for i, (label, fn) in enumerate(agg):
                agg_row = n_data + 2 + i
                c = ws.cell(row=agg_row, column=1, value=label)
                style_agg(c); c.alignment = left
                for col in range(2, len(combo_keys) + 2):
                    L = get_column_letter(col)
                    style_agg(ws.cell(row=agg_row, column=col,
                                      value=f'={fn}({L}2:{L}{n_data + 1})'),
                              num_fmt='0.0000')

    wb.save(output_xlsx)
    print(f"\nResults saved to {output_xlsx}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    multiprocessing.freeze_support()

    DATASETS = {
        'cpm17': {
            'img_dir': 'DATA_LOCATION',  # input: folder of test images (<image>.png)
            'ann_dir': 'DATA_LOCATION',  # input: folder of GT instance masks (<image>.png or <image>.npy)
        },
        'PanNuke': {
            'img_dir': 'DATA_LOCATION',  # input: folder of test images
            'ann_dir': 'DATA_LOCATION',  # input: folder of GT instance masks
        },
        'Lizard': {
            'img_dir': 'DATA_LOCATION',  # input: folder of test images
            'ann_dir': 'DATA_LOCATION',  # input: folder of GT instance masks
        },
    }

    run_sweep(
        datasets=DATASETS,
        D_values=[20],
        lp_values=[0.1],
        jitter_max_values=[0.0],
        output_xlsx='DATA_LOCATION',  # output: path of the Excel workbook to write (.xlsx)
        save_dir=None,                # output (optional): folder for predicted instance maps, or None
        instance_mode='voronoi',
    )
