#!/usr/bin/env python
"""
Evaluate nnU-Net test predictions with the same post-processing and metrics
as train.py (common.predict_instances and common.Scores), so the numbers are
directly comparable to the smp runs.

Reads the sigmoid region probabilities nnU-Net saves with --save_probabilities
(channel 0 = nucleus/foreground, channel 1 = boundary).

Output: <out_root>/evaluation_{dataset}_nnunet_{mode}{suffix}_seed{seed}/
    with preds/, visuals/ and results.txt as written by train.py.
"""
import os
import json
import argparse

import cv2
import numpy as np

from common import (DATASET_ROOTS, OUTPUT_ROOT, MODES, eval_folder_name, label_setting,
                    load_mask_file, predict_instances, save_comparison, Scores, write_results)


def load_probs(pred_dir, fname, target_shape):
    cid = 'test_' + os.path.splitext(fname)[0]
    probs = np.load(os.path.join(pred_dir, cid + '.npz'))['probabilities']
    probs = probs.reshape(probs.shape[0], *probs.shape[-2:])   # (C, 1, H, W) -> (C, H, W)
    if probs.shape[0] == 3:                                    # drop a background channel if present
        probs = probs[1:]
    if probs.shape[0] != 2:
        raise ValueError(f"Expected 2 region channels, got {probs.shape} for {cid}")
    if probs.shape[1:] != tuple(target_shape):
        raise ValueError(f"Prediction shape {probs.shape[1:]} != mask shape {target_shape} for {cid}")
    return probs.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Evaluate nnU-Net predictions with the train.py metrics')
    parser.add_argument('--dataset', required=True, choices=list(DATASET_ROOTS))
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--use_50', action='store_true')
    parser.add_argument('--use_10', action='store_true')
    parser.add_argument('--seed', type=int, default=0, help='Run index (nnU-Net has no seed flag)')
    parser.add_argument('--pred_dir', required=True, help='nnUNetv2_predict output folder')
    parser.add_argument('--trainer', default='nnUNetTrainer_250epochs', help='Recorded in results.txt')
    parser.add_argument('--root', default=None, help='Override the dataset root in common.DATASET_ROOTS')
    parser.add_argument('--out_root', default=OUTPUT_ROOT, help='Folder for the evaluation_* output folder')
    parser.add_argument('--no_vis', action='store_true', help='Skip the per-image comparison figures')
    args = parser.parse_args()
    try:
        label = label_setting(args.use_50, args.use_10)
    except ValueError as e:
        parser.error(str(e))

    root = args.root or DATASET_ROOTS[args.dataset]
    with open(os.path.join(root, 'train_val_test_split.json')) as f:
        test_files = json.load(f)['test']
    img_dir = os.path.join(root, 'test', 'images')
    mask_dir = os.path.join(root, 'test', 'masks')

    out_dir = os.path.join(args.out_root, eval_folder_name(args.dataset, 'nnunet', args.mode, label, args.seed))
    os.makedirs(os.path.join(out_dir, 'preds'), exist_ok=True)
    if not args.no_vis:
        os.makedirs(os.path.join(out_dir, 'visuals'), exist_ok=True)

    scores = Scores()
    print(f"Evaluating {len(test_files)} test images from {args.pred_dir}")
    for fname in test_files:
        true_instances = load_mask_file(os.path.join(mask_dir, fname))
        probs = load_probs(args.pred_dir, fname, true_instances.shape)
        fg_pred, pred_instances = predict_instances(probs[0], probs[1])
        cv2.imwrite(os.path.join(out_dir, 'preds', fname), (probs[0] * 255).astype(np.uint8))
        scores.add(fg_pred, pred_instances, true_instances)

        if not args.no_vis:
            image = cv2.cvtColor(cv2.imread(os.path.join(img_dir, fname)), cv2.COLOR_BGR2RGB)
            save_comparison(os.path.join(out_dir, 'visuals', os.path.splitext(fname)[0] + '_compare.png'),
                            image, true_instances, fg_pred, f"Image: {fname}")

    write_results(out_dir, {'Dataset': args.dataset, 'Arch': 'nnunet',
                            'Mode': f"{args.mode}{'' if label == 'full' else '_' + label}",
                            'Seed': args.seed, 'Trainer': args.trainer}, scores)


if __name__ == '__main__':
    main()
