git commit -m "Add caching functionality for GTSRB images" 
"""Decode + resize every GTSRB image once, save to disk, and serve from RAM."""
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


def load_or_build_cache(train_samples: list, test_samples: list, cache_file: str, size: int = 64):
    """Returns (train_imgs, test_imgs) as uint8 arrays of shape (N, size, size, 3)."""
    cache_file = Path(cache_file)
    if cache_file.exists():
        d = np.load(cache_file)
        return d["train"], d["test"]

    # Same op as T.Resize((size, size)) on a PIL image: PIL bilinear resize.
    def load(samples):
        return np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
                         for p, _ in samples])

    print("Building image cache (one time only)...")
    train_imgs, test_imgs = load(train_samples), load(test_samples)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, train=train_imgs, test=test_imgs)
    return train_imgs, test_imgs


class CachedGTSRBDataset(Dataset):
    """Same interface as GTSRBDataset, but reads pre-resized images from RAM."""

    def __init__(self, imgs, targets, transform=None, class_transforms=None):
        self.imgs = imgs
        self.targets = [int(y) for y in targets]
        self.transform = transform
        self.class_transforms = class_transforms

    def set_class_transforms(self, class_transforms):
        self.class_transforms = class_transforms

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        img, y = Image.fromarray(self.imgs[i]), self.targets[i]
        if self.class_transforms is not None and y in self.class_transforms:
            img = self.class_transforms[y](img)
        elif self.transform is not None:
            img = self.transform(img)
        return img, y
