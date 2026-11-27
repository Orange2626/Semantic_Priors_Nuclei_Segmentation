"""
    Pre-processing utils for CamVid dataset.
    ported from: https://github.com/wjmaddox/swa_gaussian
"""

import os
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
from torchvision.datasets.folder import default_loader
from pathlib import Path
import json
import random

from skimage.draw import disk
import re

def _filename_key(path):
    """
    Extract identifying prefix from a filename.

    Examples:
        1_training.png       -> ("1",)
        1_manual.png         -> ("1",)
        1_A_1.png            -> ("1", "A", "1")
        1_A_1_y0_x0.png      -> ("1", "A", "1")
    """
    stem = Path(path).stem
    parts = stem.split("_")

    # Remove coordinate suffixes like y0_x0
    while len(parts) >= 2:
        if re.fullmatch(r"[xy]\d+", parts[-1]):
            parts.pop()
        else:
            break

    # Remove known annotation suffixes
    suffixes = {
        "training",
        "test",
        "manual",
        "manual1",
        "manual2",
        "mask",
        "frangi",
        "gt",
        "label",
        "_y0_x0"
    }

    while parts and parts[-1].lower() in suffixes:
        parts.pop()

    return tuple(parts)


def find_best_matching_file(target_path, search_dir, extensions=None):
    """
    Find the file with the same identifying prefix.

    Robust to:
        image_training.png
        image_manual.png
        image_A_1_y0_x0.png
        different file extensions
    """
    target_key = _filename_key(target_path)

    matches = []

    for candidate in Path(search_dir).iterdir():
        if not candidate.is_file():
            continue

        if extensions and candidate.suffix.lower() not in extensions:
            continue

        if _filename_key(candidate) == target_key:
            matches.append(candidate)

    if len(matches) == 1:
        return str(matches[0])

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No match found for {Path(target_path).name} in {search_dir}"
        )

    raise RuntimeError(
        f"Multiple matches found for {Path(target_path).name}: "
        f"{[m.name for m in matches]}"
    )

IMG_EXTENSIONS = [".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif"]
# The following two functions are copied from https://github.com/pytorch/vision/blob/master/torchvision/datasets/folder.py
def has_file_allowed_extension(filename, extensions):
    """Checks if a file is an allowed extension.
    Args:
        filename (string): path to a file
        extensions (iterable of strings): extensions to consider (lowercase)
    Returns:
        bool: True if the filename ends with one of given extensions
    """
    filename_lower = filename.lower()
    return any(filename_lower.endswith(ext) for ext in extensions)

def is_image_file(filename):
    """Checks if a file is an allowed image extension.
    Args:
        filename (string): path to a file
    Returns:
        bool: True if the filename ends with a known image extension
    """
    return has_file_allowed_extension(filename, IMG_EXTENSIONS)

def _fps_subsample(instances, num_keep, rng):
    """
    Farthest point sampling over normalised point coordinates.
    Returns a subset of num_keep instances maximally spread in image space.
    Random initialisation ensures different seeds yield different results.
    """
    if len(instances) <= num_keep:
        return instances

    coords = np.array([pt for _, pt in instances], dtype=np.float32)  # (N, 2)
    N = len(coords)
    selected_idx = [int(rng.integers(0, N))]  # random start
    min_dists = np.full(N, np.inf)

    while len(selected_idx) < num_keep:
        last = coords[selected_idx[-1]]
        dists = np.sum((coords - last) ** 2, axis=1)
        min_dists = np.minimum(min_dists, dists)
        selected_idx.append(int(np.argmax(min_dists)))

    return [instances[i] for i in selected_idx]

def _poisson_like_sample_mask(mask, num_points, rng, candidate_pool=5000):

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
 
    N = len(xs)
    if N > candidate_pool:
        idx = rng.choice(N, size=candidate_pool, replace=False)
        ys, xs = ys[idx], xs[idx]
        N = candidate_pool
 
    coords = np.stack([xs, ys], axis=1).astype(np.float32)  # (N, 2) as (x, y)
    num_points = min(num_points, N)
 
    selected_idx = [int(rng.integers(0, N))]
    min_dists = np.full(N, np.inf)
 
    while len(selected_idx) < num_points:
        last = coords[selected_idx[-1]]
        dists = np.sum((coords - last) ** 2, axis=1)
        min_dists = np.minimum(min_dists, dists)
        selected_idx.append(int(np.argmax(min_dists)))
 
    return coords[selected_idx]
 
def _random_sample_mask(mask, num_points, rng):

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
 
    N = len(xs)
    num_points = min(num_points, N)
    idx = rng.choice(N, size=num_points, replace=False)
    return np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)

classes = [
    "Sky",
    "Building",
    "Column-Pole",
    "Road",
    "Sidewalk",
    "Tree",
    "Sign-Symbol",
    "Fence",
    "Car",
    "Pedestrain",
    "Bicyclist",
    "Void",
]

# can't verify below?
# https://github.com/yandex/segnet-torch/blob/master/datasets/camvid-gen.lua
""" class_weight = torch.FloatTensor([
    0.58872014284134, 0.51052379608154, 2.6966278553009,
    0.45021694898605, 1.1785038709641, 0.77028578519821, 2.4782588481903,
    2.5273461341858, 1.0122526884079, 3.2375309467316, 4.1312313079834, 0]) """
class_weight = torch.FloatTensor(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
)

mean = [0.41189489566336, 0.4251328133025, 0.4326707089857]
std = [0.27413549931506, 0.28506257482912, 0.28284674400252]

class_color = [
    (128, 128, 128),
    (128, 0, 0),
    (192, 192, 128),
    (128, 64, 128),
    (0, 0, 192),
    (128, 128, 0),
    (192, 128, 128),
    (64, 64, 128),
    (64, 0, 128),
    (64, 64, 0),
    (0, 128, 192),
    (0, 0, 0),
]


def extract_centroids_from_mask(mask):
    """
    Extract centroid locations from an instance segmentation mask.

    Parameters
    ----------
    mask : np.ndarray
        2D instance mask where:
            0 = background
            1..N = instance IDs

    Returns
    -------
    dict
        {
            "instance_id": [[x_norm, y_norm]],
            ...
        }
    """

    H, W = mask.shape

    centroids = {}

    instance_ids = np.unique(mask)
    instance_ids = instance_ids[instance_ids != 0]  # remove background

    for instance_id in instance_ids:

        ys, xs = np.where(mask == instance_id)

        if len(xs) == 0:
            continue

        # centroid in pixel coordinates
        cx = xs.mean()
        cy = ys.mean()

        # normalize to [0,1]
        x_norm = float(cx / W)
        y_norm = float(cy / H)

        centroids[str(int(instance_id))] = [[x_norm, y_norm]]

    return centroids

NUCLEI_SEED = 42


def instance_map(mask):
    """Channel 0 of a 3-D mask; binary masks (at most 2 values) split into 4-connected components."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if len(np.unique(mask)) <= 2:
        from scipy import ndimage
        return ndimage.label(mask > 0)[0]
    return mask


def select_nuclei(inst, lp, seed=NUCLEI_SEED):
    """
    Ids of the nuclei kept at label proportion lp: instances in increasing id
    order, shuffled by a fresh np.random.default_rng(seed), first
    max(1, int(n * lp)) kept. The same rule as the pseudo-label scripts and the
    downstream benchmark, so all of them keep the same nuclei at a given lp.
    """
    ids = np.unique(inst)
    ids = ids[ids != 0]
    if len(ids) == 0:
        return ids
    order = list(range(len(ids)))
    np.random.default_rng(seed).shuffle(order)
    return ids[order[:max(1, int(len(ids) * lp))]]


def _make_dataset(dir):
    images = []
    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                item = path
                images.append(item)
    return images


class LabelTensorToPILImage(object):
    def __call__(self, label):
        label = label.unsqueeze(0)
        colored_label = torch.zeros(3, label.size(1), label.size(2)).byte()
        for i, color in enumerate(class_color):
            mask = label.eq(i)
            for j in range(3):
                colored_label[j].masked_fill_(mask, color[j])
        npimg = colored_label.numpy()
        npimg = np.transpose(npimg, (1, 2, 0))
        mode = None
        if npimg.shape[2] == 1:
            npimg = npimg[:, :, 0]
            mode = "L"

        return Image.fromarray(npimg, mode=mode)


class CamVid(data.Dataset):
    def __init__(
        self,
        root,
        split="train",
        joint_transform=None,
        transform=None,
        target_transform=None,
        download=False,
        loader=default_loader,
    ):
        self.root = root
        # self.root = Path(root)

        assert split in ("train", "val", "test")
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.joint_transform = joint_transform
        self.loader = loader
        self.class_weight = class_weight
        self.classes = classes
        self.mean = mean
        self.std = std

        if download:
            self.download()

        # print(type(self.root))
        self.imgs = _make_dataset(os.path.join(self.root, self.split))

    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.loader(path)
        target = Image.open(path.replace(self.split, self.split + "annot"))

        if self.joint_transform is not None:
            img, target = self.joint_transform(img, target)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        # print(img.size(), target.size())
        return img, target, path, target

    def __len__(self):
        return len(self.imgs)

    def download(self):
        # TODO: please download the dataset from
        # https://github.com/alexgkendall/SegNet-Tutorial/tree/master/CamVid
        raise NotImplementedError    

class Other(data.Dataset):
    def __init__(
        self,
        args,
        root,
        split="train",
        joint_transform=None,
        transform=None,
        target_transform=None,
        loader=default_loader,
    ):
        self.root = root
        # self.root = Path(root)

        assert split in ("train", "val", "test")
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.joint_transform = joint_transform
        self.loader = loader
        self.class_weight = class_weight
        self.classes = args.classes
        self.mean = mean
        self.std = std
        self.radius = args.radius
        self.jitter_min = args.jitter_min
        self.jitter_range = args.jitter_range
        self.datadir = args.datadir
        self.lp = args.lp
        self.centroid = args.centroid
        self.base_seed = args.randseed
        self.spatial_subsample = args.spatial_subsample
        self.random_points = getattr(args, 'random_points', False)
        if self.centroid and self.random_points:
            raise ValueError('--centroid and --random_points are mutually exclusive')

        file_paths = open(os.path.join(args.datadir, args.json))
        file_paths = json.load(file_paths)[split]

        # print(type(self.root))
        self.imgs = file_paths#_make_dataset(os.path.join(self.root, self.split))

    def __getitem__(self, index):
        path = self.imgs[index]

        point_dir_name = "point_annotations"
        
        if self.split == "test":
            imdir = os.path.join(self.datadir, "test", "images")
            maskdir = os.path.join(self.datadir, "test", "masks")
            pointsdir = os.path.join(self.datadir, "test", point_dir_name)
        else:
            imdir = os.path.join(self.datadir, "train", "images")
            maskdir = os.path.join(self.datadir, "train", "masks")
            pointsdir = os.path.join(self.datadir, "train", point_dir_name)

        impath = os.path.join(imdir, path)
        maskpath = os.path.join(maskdir, path)
        pointspath = os.path.join(pointsdir, path.replace(".png", ".json"))


        img = self.loader(impath)

        # Load GT target
        try:
            target = np.array(Image.open(maskpath))
        except:
            target = np.load(maskpath.replace('.png', '.npy'))

        gt_mask = np.copy(target)

        inst = instance_map(gt_mask)
        centroids = extract_centroids_from_mask(inst)

        target = (target > 0).astype(np.uint8)
        target = Image.fromarray(target)

        
        
        H, W = np.array(target).shape

        if self.split == "train":
            rng = random.Random(self.base_seed + int(index))
            rng_np = np.random.default_rng(self.base_seed + int(index))

            if self.centroid:
                candidates = [(int(iid), (int(pts[0][1] * H), int(pts[0][0] * W)))
                              for iid, pts in centroids.items()]
            elif self.random_points:
                candidates = []
                for iid in np.unique(inst):
                    if iid == 0:
                        continue
                    ys, xs = np.nonzero(inst == iid)
                    k = int(rng_np.integers(len(ys)))
                    candidates.append((int(iid), (int(ys[k]), int(xs[k]))))
            else:
                if not os.path.exists(pointspath):
                    raise FileNotFoundError(f"No point annotation for {path}: {pointspath} "
                                            "(use --centroid or --random_points to place points from the GT instances)")
                with open(pointspath, 'r') as f:
                    point_data = json.load(f)
                candidates = [(iid, (int(pt[0] * W), int(pt[1] * H)))
                              for iid, pts in point_data.items() for pt in pts if len(pt) == 2]

            if self.spatial_subsample:
                num_keep = max(1, int(len(candidates) * self.lp))
                selected_instances = _fps_subsample(candidates, num_keep, rng_np)
            else:
                kept = {int(i) for i in select_nuclei(inst, self.lp)}
                try:
                    selected_instances = [(iid, pt) for iid, pt in candidates if int(iid) in kept]
                except ValueError:
                    raise ValueError(f"Point annotation keys in {pointspath} are not GT instance ids; "
                                     "use --centroid or --random_points, or key the annotations by instance id")

            point_mask = np.zeros((H, W), dtype=np.uint8)
            for instance_id, (row, col) in selected_instances:
                if self.jitter_range > 0:
                    theta = rng.uniform(0.0, 2.0 * np.pi)
                    r = rng.uniform(self.jitter_min, self.jitter_min + self.jitter_range)
                    col += int(round(r * np.cos(theta)))
                    row += int(round(r * np.sin(theta)))
                row = int(np.clip(row, 0, H - 1))
                col = int(np.clip(col, 0, W - 1))
                rr, cc = disk((row, col), radius=self.radius, shape=(H, W))
                point_mask[rr, cc] = 1

            target = Image.fromarray(point_mask)

        if self.joint_transform is not None:
            img, target = self.joint_transform(img, target)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        # --- FIX: Standardize types before returning to avoid collation errors ---
        if isinstance(target, torch.Tensor):
            target = target.long()

        if isinstance(gt_mask, np.ndarray):
            gt_mask = torch.from_numpy(gt_mask).long()
        elif isinstance(gt_mask, torch.Tensor):
            gt_mask = gt_mask.long()

        return img, target, path, gt_mask

    def __len__(self):
        return len(self.imgs)
