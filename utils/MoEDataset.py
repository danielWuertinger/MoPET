import random
from collections import defaultdict
from typing import Any, Counter

import numpy as np
import torch
from dotenv import load_dotenv
from medmnistc.augmentation import AugMedMNISTC
from medmnistc.corruptions.registry import CORRUPTIONS_DS
from torch.utils.data import Dataset, Subset
from torchvision import transforms

from utils.config import cfg, load_config, merge_config
from utils.data import get_datasets, get_task, get_dataset_size


def count_classes(dataset):
    if hasattr(dataset, "targets"):
        labels = dataset.targets
    elif hasattr(dataset, "labels"):
        labels = dataset.labels
    else:
        labels = [dataset[i][1] for i in range(len(dataset))]

    processed = []

    for label in labels:
        if isinstance(label, torch.Tensor):
            label = label.item()
        elif isinstance(label, np.ndarray):
            label = label.item()   # <-- this fixes your case

        processed.append(int(label))

    return dict(sorted(Counter(processed).items()))
def make_balanced_subset(dataset, n, seed=None):
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    # ---- Extract labels ----
    labels = []
    for i in range(len(dataset)):
        label = dataset[i][1]

        if isinstance(label, torch.Tensor):
            label = label.item()
        elif isinstance(label, np.ndarray):
            label = label.item()

        labels.append(int(label))

    # ---- Build class → indices ----
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        class_to_indices[label].append(idx)

    classes = list(class_to_indices.keys())
    num_classes = len(classes)

    if n > len(dataset):
        raise ValueError("Requested more samples than dataset size.")

    # ---- First allocation (equal split) ----
    base_quota = n // num_classes
    selected_indices = []
    class_taken = {}
    remaining_n = n

    for cls in classes:
        available = class_to_indices[cls]
        take = min(base_quota, len(available))

        chosen = random.sample(available, take)
        selected_indices.extend(chosen)

        class_taken[cls] = take
        remaining_n -= take

    # ---- Redistribute remainder evenly ----
    while remaining_n > 0:
        made_progress = False

        for cls in classes:
            available_total = len(class_to_indices[cls])
            already_taken = class_taken[cls]

            if already_taken < available_total and remaining_n > 0:
                remaining_pool = list(
                    set(class_to_indices[cls]) - set(selected_indices)
                )

                if remaining_pool:
                    chosen = random.choice(remaining_pool)
                    selected_indices.append(chosen)
                    class_taken[cls] += 1
                    remaining_n -= 1
                    made_progress = True

        if not made_progress:
            break  # No more samples available anywhere

    # Safety check
    assert len(selected_indices) == n, \
        f"Could only sample {len(selected_indices)} out of {n}"

    return Subset(dataset, selected_indices)


class MoEDataset(Dataset):

    def __init__(self, dataset_names: list["str"], partition: str, mean: Any, std: Any, add_resize: bool = None, add_corruptions: bool = None, resolution: int = -1, use_original_test_val: bool = False):

        self.datasets = {}
        self.ds_map = {
            i: dataset_name for i, dataset_name in enumerate(dataset_names)
        }
        self.partition = partition
        self.epoch = 0
        dataset_sizes = [get_dataset_size(dataset_name)[partition] for dataset_name in dataset_names]
        self.len_per_ds = min(dataset_sizes)
        if partition == "train":
            self.length = self.len_per_ds * len(dataset_names)
        else:
            self.length = sum(dataset_sizes)
        self.num_datasets = len(dataset_names)

        self.ds_lengths = {
            ds_idx: get_dataset_size(ds_name)[partition]
            for ds_idx, ds_name in self.ds_map.items()
        }

        for i, dataset_name in enumerate(dataset_names):
            ds = get_datasets(
                partition=partition,
                mean=mean,
                std=std,
                resolution=resolution,
                dataset_name=dataset_name,
                add_resize=add_resize,
                add_corruptions=add_corruptions
            )

            self.datasets[i] = ds


    def __getitem__(self, item):

        if self.partition == "train":
            ds_idx = item % self.num_datasets
            img_idx = item // self.num_datasets
            img_idx = (self.epoch * self.len_per_ds + img_idx) % self.ds_lengths[ds_idx]
        else:
            acc = 0
            ds_idx = 0
            for idx, ds_len  in self.ds_lengths.items():
                if item < acc + ds_len:
                    ds_idx = idx
                    img_idx = item - acc
                    break
                acc += ds_len


        img, label = self.datasets[ds_idx][img_idx]

        return img, label, ds_idx #self.ds_map[ds_idx]

    def __len__(self):
        return self.length

    def next_epoch(self):
        self.epoch += 1

if __name__ == "__main__":
    load_dotenv()
    load_config()
    update_resolution_dict = {
        "dataset": {
            "name": "BreastMNIST",
            "resolution": 224
        },

    }
    merge_config(update_resolution_dict)
    moeds = MoEDataset(dataset_names=[
            "BreastMNIST",
            "RetinaMNIST",
            "PneumoniaMNIST"
        ],
                       partition="val",
                       mean=[0.1,0.1,0.1],
                       std=[0.1,0.1,0.1],
                       add_resize=False,
                       add_corruptions=False,
                       resolution=224)
    counter = 0
    print(len(moeds))
    for a in range(len(moeds)):
        moeds[a]
    print(counter)