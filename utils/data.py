from typing import Tuple
import os
import torch
from medmnistc.augmentation import AugMedMNISTC
from medmnistc.corruptions.registry import CORRUPTIONS_DS
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, TensorDataset, Subset
import medmnist
from medmnist import INFO
from torchvision import transforms
from utils.config import merge_config, cfg


def get_datasets(partition: str, mean: list[float], std: list[float], resolution: int = -1, dataset_name: str = None, add_resize: bool = None, add_corruptions: bool=None):

    resolution = resolution if resolution != -1 else cfg["dataset"]["resolution"]
    total_padding = max(0, 224 - resolution)
    padding_left, padding_top = total_padding // 2, total_padding // 2
    padding_right, padding_bottom = total_padding - padding_left, total_padding - padding_top

    dataset_name = dataset_name if dataset_name is not None else cfg["dataset"]["name"]

    add_corruptions = add_corruptions if add_corruptions is not None else cfg["dataset"].get("add_corruptions")

    train_corruptions = CORRUPTIONS_DS[dataset_name.lower()]


    add_resize = add_resize if add_resize is not None else "dinov3" in cfg["architecture"]
    transform_list = []

    if add_corruptions:
        assert resolution == 224, "Corruptions are only supported for resolution 224x224!"
        transform_list.append(AugMedMNISTC(train_corruptions=train_corruptions))

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.Pad((padding_left, padding_top, padding_right, padding_bottom),
                       fill=0, padding_mode='constant'),
    ])

    if add_resize:
        transform_list.append(transforms.Resize((256, 256)))


    transform = transforms.Compose(transform_list)

    info = INFO[dataset_name.lower()]

    task = get_task(dataset_name)
    if cfg["dataset"].get("task", "") != task:
        update_dict = {
            "dataset": {
                "task": task
            }
        }
        merge_config(update_dict)


    dataset_class = getattr(medmnist, info["python_class"])
    dataset =  dataset_class(split=partition, download=True, size=int(resolution), transform=transform, as_rgb=True)
    ratio = cfg["dataset"].get("ratio", 1.0)
    if ratio != 1.0:
        length = len(dataset)
        subset_len = int(length * ratio)
        indices = list(range(subset_len))
        dataset = Subset(dataset, indices)
    return dataset

def get_task(name: str = None):
    if not name:
        name = cfg["dataset"]["name"]
    return INFO[name.lower()]["task"]

def get_dataset_names():
    return [name for name in INFO.keys() if not "3d" in name]

def get_resolutions():
    return [28, 64, 128, 224]

def get_num_classes(dataset: str = None):
    if not dataset:
        dataset = cfg["dataset"]["name"]

    return len(INFO[dataset.lower()]["label"])

def get_dataset_size(dataset_name: str) -> dict[str, int]:
    return INFO[dataset_name.lower()]["n_samples"]

def get_dataloader(dataset: Dataset, shuffle: bool) -> DataLoader[Tuple[Tensor, Tensor]]:
    #Tuple consists of (images, labels)
    return DataLoader(dataset,
                      batch_size=cfg["train"]["batch_size"],
                      shuffle=shuffle)
