"""
Point-supervised clustering pseudo-labels: save the predicted nuclei masks
for each label proportion (lp) and each mask mode, with no evaluation.

Modes (see clustering.py): 'cluster', 'cluster_no_disk', 'disk'.

Seed points follow the shared protocol in point_utils.py, so at a given lp
they are identical to those used by the TILAnno scripts.

Output: <save_dir>/<dataset>/<mode>/lp=<lp>_r=<r>/<image>.png
    binary mask (0/255, uint8), or, with save_instances=True, the
    Voronoi-split instance map (uint16, 0 = background).
    Images with no nuclei get an all-zero mask, so every image has a label file.
    Masks that already exist are skipped, so an interrupted run can be resumed.
"""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from tqdm import tqdm

from clustering import MODES, cluster_nuclei, build_mask
from point_utils import RNG_SEED, ablate_points, find_annotation, load_aux_map, load_seeds, save_png
from voronoi_utils import create_voronoi_label, split_by_voronoi


def process_image(args):
    """All lps and modes for one image. Returns (name, status); status None means written."""
    img_path, ann_dir, aux_dir, out_root, lps, modes, radius, save_instances, rng_seed = args
    name = img_path.stem

    def out_path(mode, lp):
        return out_root / mode / f"lp={lp:.2f}_r={radius}" / f"{name}.png"

    lps = [lp for lp in lps if not all(out_path(m, lp).exists() for m in modes)]
    if not lps:
        return name, "exists"

    ann_path = find_annotation(ann_dir, name)
    if ann_path is None:
        return name, "no .png or .npy annotation, skipped"

    image = cv2.imread(str(img_path))
    if image is None:
        return name, "could not read image, skipped"
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = image.shape[:2]
    aux_map = load_aux_map(aux_dir, name)

    try:
        seeds = load_seeds(ann_path)
    except Exception as e:
        return name, f"could not read annotation {ann_path.name}: {e}"

    if len(seeds) == 0:
        blank = np.zeros((H, W), dtype=np.uint16 if save_instances else np.uint8)
        for lp in lps:
            for mode in modes:
                p = out_path(mode, lp)
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    save_png(p, blank)
        return name, "blank"

    try:
        for lp in lps:
            points = ablate_points(seeds, lp, H, W, seed=rng_seed)
            label_vor, _ = create_voronoi_label((H, W), points)
            # Clustering is only needed by the cluster modes
            if any(m != 'disk' for m in modes):
                nuclei, _ = cluster_nuclei(image, points, label_vor, aux_map=aux_map)
            else:
                nuclei = np.zeros((H, W), dtype=bool)

            for mode in modes:
                p = out_path(mode, lp)
                if p.exists():
                    continue
                mask = build_mask(mode, nuclei, points, radius)
                p.parent.mkdir(parents=True, exist_ok=True)
                if save_instances:
                    save_png(p, split_by_voronoi(mask, label_vor[:, :, 0] > 0).astype(np.uint16))
                else:
                    save_png(p, mask.astype(np.uint8) * 255)
    except Exception as e:
        return name, f"error: {e}"

    return name, None


def run(datasets, save_dir, lps, modes=('cluster', 'disk'), radius=10,
        save_instances=False, max_workers=None, rng_seed=RNG_SEED):
    """
    datasets : {name: {'img_dir': ..., 'ann_dir': ..., 'aux_dir': ... or None}}
    save_dir : root output folder
    modes    : any of clustering.MODES
    """
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}', expected one of {MODES}")

    for ds_name, paths in datasets.items():
        img_files = sorted(Path(paths['img_dir']).glob("*.png"))
        if not img_files:
            print(f"[{ds_name}] no images found, skipping")
            continue
        out_root = Path(save_dir) / ds_name

        args = [(p, paths['ann_dir'], paths.get('aux_dir'), out_root, lps, modes,
                 radius, save_instances, rng_seed) for p in img_files]

        failed, n_blank, n_exist = [], 0, 0
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(process_image, a) for a in args]
            for f in tqdm(as_completed(futs), total=len(futs), desc=ds_name, unit="img"):
                name, status = f.result()
                if status == "blank":
                    n_blank += 1
                elif status == "exists":
                    n_exist += 1
                elif status:
                    failed.append((name, status))

        n_new = len(img_files) - len(failed) - n_exist
        print(f"[{ds_name}] {n_new} images written ({n_blank} blank, no nuclei), "
              f"{n_exist} already done, {len(failed)} failed "
              f"x {len(lps)} lps x {len(modes)} modes -> {out_root}")
        for name, err in failed:
            print(f"    {name}: {err}")


if __name__ == "__main__":
    DATASETS = {
        'Lizard': {
            'img_dir': 'DATA_LOCATION',  # input: folder of training images (<image>.png)
            'ann_dir': 'DATA_LOCATION',  # input: folder of GT instance masks the seed points come from (<image>.png or <image>.npy)
            'aux_dir': None,             # input (optional): folder of FVI uncertainty maps (<image>.png) used as an extra clustering feature, or None
        },
    }

    run(
        datasets=DATASETS,
        save_dir='DATA_LOCATION',  # output: root folder for the masks (<save_dir>/<dataset>/<mode>/lp=.._r=../)
        lps=[0.1],
        modes=('cluster', 'disk'),
        radius=10,
        save_instances=False,      # True -> uint16 Voronoi-split instance maps
        max_workers=os.cpu_count(),
    )
