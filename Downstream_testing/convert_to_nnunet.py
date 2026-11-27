#!/usr/bin/env python
"""
Convert the nuclei datasets into nnU-Net v2 raw datasets, one per
(dataset, mode, label setting): 15 per source dataset, 45 in total.

Training labels are built by common.build_target, exactly as for train.py.
The two overlapping targets are encoded as one label map
(0 = background, 1 = interior, 2 = boundary) and declared as nnU-Net regions:
    nucleus  = {1, 2}  -> the foreground channel
    boundary = {2}     -> the boundary channel
so nnU-Net trains the same two sigmoid outputs as the smp models.

Images are written once per source dataset to a shared folder and symlinked
into each variant. Val labels are always full GT; they are only for nnU-Net's
own monitoring, and predictions use checkpoint_final. Test images go to
imagesTs. Case identifiers are "<split>_<basename>".

Dataset ids (with --id_base 500):
    full / 50 : id_base + 10 * dataset + mode (+ 5 for 50)   cpm17 510-519, Lizard 520-529, PanNuke 530-539
    10        : id_base + 40 + 10 * dataset + mode            cpm17 550-554, Lizard 560-564, PanNuke 570-574
    (dataset: cpm17 1, Lizard 2, PanNuke 3; mode: index in common.MODES)

Workflow (nnUNet_raw, nnUNet_preprocessed and nnUNet_results must be set):
    1. python convert_to_nnunet.py --shared_root <folder for shared images>
    2. nnUNetv2_plan_and_preprocess -d <ids> -pl nnUNetPlannerResEncM -c 2d --verify_dataset_integrity
    3. python convert_to_nnunet.py --install_splits
         copies each dataset's splits_final.json into nnUNet_preprocessed. Without
         it nnU-Net builds its own 5-fold split over train + val, so weak-label runs
         would train on full-GT val images.
    4. nnUNetv2_train <id> 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs
    5. nnUNetv2_predict -i $nnUNet_raw/<name>/imagesTs -o <pred_dir> -d <id> -c 2d -f 0 \\
           -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs -chk checkpoint_final.pth --save_probabilities
    6. python eval_nnunet.py --dataset ... --mode ... --pred_dir <pred_dir> [--use_50 | --use_10] --seed <run>
    Use a separate nnUNet_results folder per repeat so runs don't overwrite each other.
"""
import os
import json
import shutil
import argparse
from multiprocessing import Pool

import numpy as np
import cv2

from common import DATASET_ROOTS, DATASETS, MODES, LABELS, build_target, split_dir


# -------------------------------------------------------------
# Naming
# -------------------------------------------------------------
def dataset_id(id_base, dataset, mode, label):
    ds, m = DATASETS.index(dataset) + 1, MODES.index(mode)
    if label == '10':
        return id_base + 40 + 10 * ds + m
    return id_base + 10 * ds + m + (5 if label == '50' else 0)


def dataset_name(id_base, dataset, mode, label):
    return f"Dataset{dataset_id(id_base, dataset, mode, label):03d}_{dataset}_{mode}{LABELS[label][0]}"


def case_id(split, fname):
    return f"{split}_{os.path.splitext(fname)[0]}"


# -------------------------------------------------------------
# Workers
# -------------------------------------------------------------
def write_image(task):
    src, dst = task
    if os.path.exists(dst):
        return
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image not found: {src}")
    cv2.imwrite(dst, img)


def write_label(task):
    split_path, fname, mode, label, train, out_path = task
    fg, boundary = build_target(split_path, fname, mode, label, train=train)
    lab = np.zeros(fg.shape, dtype=np.uint8)
    lab[fg > 0] = 1
    lab[boundary > 0] = 2
    cv2.imwrite(out_path, lab)


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


# -------------------------------------------------------------
# Conversion
# -------------------------------------------------------------
def convert_dataset(dataset, root, raw_root, shared_root, id_base, pool, labels):
    with open(os.path.join(root, 'train_val_test_split.json')) as f:
        splits = json.load(f)
    for split in ('train', 'val', 'test'):
        print(f"[{dataset}] {split}: {len(splits[split])} files from {split_dir(root, split)}")

    shared = os.path.abspath(os.path.join(shared_root, dataset))
    os.makedirs(shared, exist_ok=True)
    img_tasks = [(os.path.join(split_dir(root, split), 'images', fn),
                  os.path.join(shared, case_id(split, fn) + '_0000.png'))
                 for split in ('train', 'val', 'test') for fn in splits[split]]
    print(f"[{dataset}] writing {len(img_tasks)} shared images -> {shared}")
    pool.map(write_image, img_tasks, chunksize=32)

    for label in labels:
        for mode in MODES:
            name = dataset_name(id_base, dataset, mode, label)
            out = os.path.join(raw_root, name)
            for sub in ('imagesTr', 'labelsTr', 'imagesTs'):
                os.makedirs(os.path.join(out, sub), exist_ok=True)

            for split, sub in (('train', 'imagesTr'), ('val', 'imagesTr'), ('test', 'imagesTs')):
                for fn in splits[split]:
                    cid = case_id(split, fn) + '_0000.png'
                    link(os.path.join(shared, cid), os.path.join(out, sub, cid))

            tasks = [(split_dir(root, 'train'), fn, mode, label, True,
                      os.path.join(out, 'labelsTr', case_id('train', fn) + '.png')) for fn in splits['train']]
            tasks += [(split_dir(root, 'val'), fn, 'default', 'full', False,
                       os.path.join(out, 'labelsTr', case_id('val', fn) + '.png')) for fn in splits['val']]
            pool.map(write_label, tasks, chunksize=16)

            n_train, n_val = len(splits['train']), len(splits['val'])
            dataset_json = {
                "name": name,
                "description": f"{dataset} nuclei, supervision={mode}{LABELS[label][0]}",
                "channel_names": {"0": "R", "1": "G", "2": "B"},
                "labels": {"background": 0, "nucleus": [1, 2], "boundary": [2]},
                "regions_class_order": [1, 2],
                "numTraining": n_train + n_val,
                "file_ending": ".png",
                "overwrite_image_reader_writer": "NaturalImage2DIO",
            }
            with open(os.path.join(out, 'dataset.json'), 'w') as f:
                json.dump(dataset_json, f, indent=2)

            split_list = [{"train": [case_id('train', fn) for fn in splits['train']],
                           "val": [case_id('val', fn) for fn in splits['val']]}]
            with open(os.path.join(out, 'splits_final.json'), 'w') as f:
                json.dump(split_list, f, indent=2)

            print(f"[{dataset}] {name}: {n_train} train + {n_val} val labels, "
                  f"{len(splits['test'])} test images (lp={LABELS[label][1]})")


def install_splits(raw_root, preprocessed_root, datasets, labels, id_base):
    """Copy splits_final.json from each raw dataset into nnUNet_preprocessed."""
    for dataset in datasets:
        for label in labels:
            for mode in MODES:
                name = dataset_name(id_base, dataset, mode, label)
                src = os.path.join(raw_root, name, 'splits_final.json')
                dst_dir = os.path.join(preprocessed_root, name)
                if not os.path.isdir(dst_dir):
                    print(f"  {name}: not preprocessed yet, skipped")
                    continue
                shutil.copy(src, os.path.join(dst_dir, 'splits_final.json'))
                print(f"  {name}: splits_final.json installed")


def main():
    parser = argparse.ArgumentParser(description='Convert the nuclei datasets to nnU-Net v2 raw format')
    parser.add_argument('--dataset', default='all', choices=DATASETS + ['all'])
    parser.add_argument('--root', default=None, help='Override the dataset root (single --dataset only)')
    parser.add_argument('--raw_root', default=os.environ.get('nnUNet_raw'))
    parser.add_argument('--preprocessed_root', default=os.environ.get('nnUNet_preprocessed'))
    parser.add_argument('--shared_root', default=os.environ.get('NNUNET_SHARED_IMAGES'),
                        help='Folder for the images shared by every variant')
    parser.add_argument('--id_base', type=int, default=500)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--labels', nargs='+', default=list(LABELS), choices=list(LABELS),
                        help='Label settings to build (default: full 50 10)')
    parser.add_argument('--install_splits', action='store_true',
                        help='After nnUNetv2_plan_and_preprocess: copy splits_final.json into nnUNet_preprocessed')
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    if not args.raw_root:
        parser.error('Set nnUNet_raw or pass --raw_root')

    if args.install_splits:
        if not args.preprocessed_root:
            parser.error('Set nnUNet_preprocessed or pass --preprocessed_root')
        install_splits(args.raw_root, args.preprocessed_root, datasets, args.labels, args.id_base)
        return

    if not args.shared_root:
        parser.error('Set NNUNET_SHARED_IMAGES or pass --shared_root')
    if args.root and len(datasets) != 1:
        parser.error('--root needs a single --dataset')
    with Pool(args.workers) as pool:
        for ds in datasets:
            convert_dataset(ds, args.root or DATASET_ROOTS[ds], args.raw_root,
                            args.shared_root, args.id_base, pool, args.labels)


if __name__ == '__main__':
    main()
