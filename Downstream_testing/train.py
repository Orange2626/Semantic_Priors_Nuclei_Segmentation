"""
Train a UNet++ or UNet (ResNet34 encoder, ImageNet weights) on one
supervision mode and label setting, then evaluate it on the full-GT test set.

The model predicts two sigmoid maps, foreground and boundary, trained with
BCE + Dice. Instances are interiors (foreground minus boundary) grown back by
1 px; see common.py for targets, post-processing and metrics.

Output: <out_root>/evaluation_{dataset}[_unet]_{mode}{suffix}_seed{seed}/
    preds/<name>.png      foreground probability (uint8, prob * 255)
    visuals/              image / GT / prediction comparisons (unless --no_vis)
    results.txt           pixel DSC and instance precision / recall / F1

Example:
    python train.py --dataset cpm17 --mode cluster --arch unetpp --use_10 --seed 0
"""

import os
import json
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

from common import (DATASET_ROOTS, OUTPUT_ROOT, DATASETS, MODES, build_target, eval_folder_name,
                    label_setting, load_mask_file, predict_instances, save_comparison, Scores,
                    write_results)

EPOCHS = {'cpm17': 100, 'PanNuke': 20, 'Lizard': 10}
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
MODEL_CLASSES = {'unetpp': smp.UnetPlusPlus, 'unet': smp.Unet}


class DownstreamDataset(Dataset):
    """Images with (foreground, boundary) targets; weak supervision on train only."""

    def __init__(self, root, split, mode='default', label='full', transform=None):
        with open(os.path.join(root, 'train_val_test_split.json')) as f:
            self.filenames = json.load(f)[split]
        self.split_path = os.path.join(root, split)
        self.img_dir = os.path.join(self.split_path, 'images')
        self.mask_dir = os.path.join(self.split_path, 'masks')
        self.train = split == 'train'
        self.mode, self.label, self.transform = mode, label, transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        image = cv2.imread(os.path.join(self.img_dir, fname))
        if image is None:
            raise FileNotFoundError(f"Image not found: {os.path.join(self.img_dir, fname)}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)

        fg, boundary = build_target(self.split_path, fname, self.mode, self.label, train=self.train)
        target = np.stack([fg, boundary], axis=-1)
        if self.transform:
            out = self.transform(image=image, mask=target)
            image, target = out['image'], out['mask']
        return image, target


def main():
    parser = argparse.ArgumentParser(description='Downstream training on GT or weak supervision')
    parser.add_argument('--mode', default='default', choices=MODES, help='Training supervision mode')
    parser.add_argument('--dataset', default='Lizard', choices=DATASETS)
    parser.add_argument('--arch', default='unetpp', choices=list(MODEL_CLASSES),
                        help='Decoder architecture (encoder is ResNet34 for both)')
    parser.add_argument('--use_50', action='store_true', help='Use the _50 label setting (lp = 0.5)')
    parser.add_argument('--use_10', action='store_true', help='Use the _10 label setting (lp = 0.1)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=None, help='Default: per dataset (cpm17 100, PanNuke 20, Lizard 10)')
    parser.add_argument('--root', default=None, help='Override the dataset root in common.DATASET_ROOTS')
    parser.add_argument('--out_root', default=OUTPUT_ROOT, help='Folder for the evaluation_* output folder')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no_vis', action='store_true', help='Skip the per-image comparison figures')
    args = parser.parse_args()
    try:
        label = label_setting(args.use_50, args.use_10)
    except ValueError as e:
        parser.error(str(e))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root = args.root or DATASET_ROOTS[args.dataset]
    epochs = args.epochs or EPOCHS[args.dataset]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = os.path.join(args.out_root, eval_folder_name(args.dataset, args.arch, args.mode, label, args.seed))
    os.makedirs(os.path.join(out_dir, 'preds'), exist_ok=True)
    if not args.no_vis:
        os.makedirs(os.path.join(out_dir, 'visuals'), exist_ok=True)

    print(f"Dataset : {args.dataset}\nArch    : {args.arch}\nMode    : {args.mode}\n"
          f"Labels  : {label}\nOutput  : {out_dir}\nDevice  : {device}")

    normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train_tf = A.Compose([normalize, A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), ToTensorV2()])
    test_tf = A.Compose([normalize, ToTensorV2()])
    train_set = DownstreamDataset(root, 'train', args.mode, label, transform=train_tf)
    test_set = DownstreamDataset(root, 'test', transform=test_tf)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.workers)

    model = MODEL_CLASSES[args.arch](encoder_name='resnet34', encoder_weights='imagenet',
                                     in_channels=3, classes=2, activation=None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params  : {n_params / 1e6:.2f}M")

    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Training
    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device).permute(0, 3, 1, 2)
            optimizer.zero_grad()
            outputs = model(images)
            loss = bce(outputs, targets) + dice(outputs, targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * images.size(0)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {total / len(train_set):.4f}")

    # Evaluation on the full GT test set
    model.eval()
    scores = Scores()
    print("\nEvaluating on test set...")
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(test_loader):
            probs = torch.sigmoid(model(images.to(device))).cpu().numpy()
            for i in range(images.size(0)):
                fname = test_set.filenames[batch_idx * BATCH_SIZE + i]
                fg_pred, pred_instances = predict_instances(probs[i, 0], probs[i, 1])
                cv2.imwrite(os.path.join(out_dir, 'preds', fname), (probs[i, 0] * 255).astype(np.uint8))

                true_instances = load_mask_file(os.path.join(test_set.mask_dir, fname))
                scores.add(fg_pred, pred_instances, true_instances)

                if not args.no_vis:
                    image = cv2.cvtColor(cv2.imread(os.path.join(test_set.img_dir, fname)), cv2.COLOR_BGR2RGB)
                    save_comparison(os.path.join(out_dir, 'visuals', os.path.splitext(fname)[0] + '_compare.png'),
                                    image, true_instances, fg_pred, f"Image: {fname}")

    write_results(out_dir, {'Dataset': args.dataset, 'Arch': args.arch, 'Mode': f"{args.mode}{'' if label == 'full' else '_' + label}",
                            'Seed': args.seed, 'Epochs': epochs, 'Params': f"{n_params / 1e6:.2f}M"}, scores)


if __name__ == '__main__':
    main()
