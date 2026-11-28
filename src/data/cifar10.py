"""Fixed stratified split; test data is never returned to training."""
import hashlib

import numpy as np
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor


def stratified_split(targets, seed=42):
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in range(10):
        indices = np.flatnonzero(targets == label)
        if len(indices) != 5000:
            raise ValueError('Expected 5,000 official training images per class')
        rng.shuffle(indices)
        val.extend(indices[:500])
        train.extend(indices[500:])
    train, val = np.array(train, dtype=np.int64), np.array(val, dtype=np.int64)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def load_train_val(root, seed=42, download=False):
    dataset = CIFAR10(root, train=True, transform=ToTensor(), download=download)
    train_idx, val_idx = stratified_split(dataset.targets, seed)
    return Subset(dataset, train_idx.tolist()), Subset(dataset, val_idx.tolist())


def load_test(root):
    """Only for integrity checks in stage 1, and final evaluation later."""
    return CIFAR10(root, train=False, transform=ToTensor(), download=False)


def split_summary(train, val, seed=42):
    labels = np.asarray(train.dataset.targets)
    return {
        'seed': seed,
        'classes': train.dataset.classes,
        'preprocessing': 'ToTensor only; uint8 / 255; no augmentation',
        'train_count': len(train), 'validation_count': len(val),
        'train_class_counts': np.bincount(labels[train.indices], minlength=10).tolist(),
        'validation_class_counts': np.bincount(labels[val.indices], minlength=10).tolist(),
        'train_indices_sha256': hashlib.sha256(np.array(train.indices, dtype='<i8').tobytes()).hexdigest(),
        'validation_indices_sha256': hashlib.sha256(np.array(val.indices, dtype='<i8').tobytes()).hexdigest(),
    }
