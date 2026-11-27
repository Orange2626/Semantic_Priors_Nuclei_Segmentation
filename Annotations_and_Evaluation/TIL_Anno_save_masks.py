"""
Run TILAnno over a sweep of (D, lp, jitter_max) and save the predicted
masks, with no evaluation.

Seed points follow the shared protocol in point_utils.py, so at a given lp
they are identical to those used by the clustering scripts.

Output: <save_dir>/<dataset>/D=.._lp=.._jmax=../<image>.png
    binary mask (0/255, uint8), or, with save_instances=True, an instance
    map (uint16, 0 = background) split by instance_mode.
    Images with no nuclei get an all-zero mask, so every image has a label file.
    Masks that already exist are skipped, so an interrupted run can be resumed.
"""

import os
import glob
import itertools
import multiprocessing
import concurrent.futures

import numpy as np
from tqdm import tqdm

from LI_AnnoFastv2 import load_grey, tilanno_mask
from instance_metrics import mask_to_instances
from point_utils import RNG_SEED, ablate_points, find_annotation, load_seeds, save_png
from voronoi_utils import voronoi_instances


def combo_key_of(D, lp, jitter_max):
    return f"D={D}_lp={lp:.2f}_jmax={jitter_max:.1f}"


def process_image(img_path, ann_dir, out_dir, a):
    """Make and save the mask for one image. Returns (name, status); status None means written."""
    name = os.path.basename(img_path)
    stem = os.path.splitext(name)[0]
    out_path = os.path.join(out_dir, stem + '.png')
    if os.path.exists(out_path):
        return name, "exists"

    try:
        ann_path = find_annotation(ann_dir, stem)
        if ann_path is None:
            return name, "no .png or .npy annotation, skipped"
        seeds = load_seeds(ann_path)

        Img = load_grey(img_path)
        h, w = Img.shape
        if len(seeds) == 0:
            blank = np.zeros((h, w), dtype=np.uint16 if a['save_instances'] else np.uint8)
            save_png(out_path, blank)
            return name, "blank"

        points = ablate_points(seeds, a['lp'], h, w, jitter_range=a['jitter_max'], seed=a['rng_seed'])
        mask = tilanno_mask(Img, points, a['D'], **a['tilanno'])

        if a['save_instances']:
            if a['instance_mode'] == 'voronoi':
                inst = voronoi_instances(mask, points)
            else:
                inst = mask_to_instances(mask, points=points, mode=a['instance_mode'])
            save_png(out_path, inst.astype(np.uint16))
        else:
            save_png(out_path, mask.astype(np.uint8) * 255)
        return name, None

    except Exception as e:
        return name, f"error: {e}"


def run(datasets, save_dir, D_values, lp_values, jitter_max_values,
        save_instances=False, instance_mode='voronoi', pattern='*.png',
        num_workers=None, rng_seed=RNG_SEED, **tilanno_params):
    """
    datasets      : {name: {'img_dir': ..., 'ann_dir': ...}}
    save_dir      : root output folder
    tilanno_params: overrides for tilanno_mask (timestep, iter_outer, ...)
    """
    num_workers = num_workers or max(1, multiprocessing.cpu_count() - 1)

    for D, lp, jmax in itertools.product(D_values, lp_values, jitter_max_values):
        combo = combo_key_of(D, lp, jmax)
        args = {'D': D, 'lp': lp, 'jitter_max': jmax, 'rng_seed': rng_seed,
                'save_instances': save_instances, 'instance_mode': instance_mode,
                'tilanno': tilanno_params}

        for ds_name, paths in datasets.items():
            img_paths = sorted(glob.glob(os.path.join(paths['img_dir'], pattern)))
            if not img_paths:
                print(f"[{ds_name}] no images found, skipping")
                continue
            out_dir = os.path.join(save_dir, ds_name, combo)
            os.makedirs(out_dir, exist_ok=True)

            failed, n_blank, n_exist = [], 0, 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
                futs = [ex.submit(process_image, p, paths['ann_dir'], out_dir, args) for p in img_paths]
                for f in tqdm(concurrent.futures.as_completed(futs), total=len(futs),
                              desc=f"{ds_name} {combo}", unit="img"):
                    name, status = f.result()
                    if status == "blank":
                        n_blank += 1
                    elif status == "exists":
                        n_exist += 1
                    elif status:
                        failed.append((name, status))

            n_new = len(img_paths) - len(failed) - n_exist
            print(f"[{ds_name}] {combo}: {n_new} written ({n_blank} blank, no nuclei), "
                  f"{n_exist} already done, {len(failed)} failed -> {out_dir}")
            for name, err in failed:
                print(f"    {name}: {err}")


if __name__ == '__main__':
    multiprocessing.freeze_support()

    DATASETS = {
        'Lizard': {
            'img_dir': 'DATA_LOCATION',  # input: folder of training images (<image>.png)
            'ann_dir': 'DATA_LOCATION',  # input: folder of GT instance masks the seed points come from (<image>.png or <image>.npy)
        },
    }

    run(
        datasets=DATASETS,
        save_dir='DATA_LOCATION',  # output: root folder for the masks (<save_dir>/<dataset>/<combo>/)
        D_values=[20],
        lp_values=[0.1],
        jitter_max_values=[0.0],
        save_instances=False,      # True -> uint16 instance maps instead of binary masks
    )
