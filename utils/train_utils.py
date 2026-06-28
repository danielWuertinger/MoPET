import os
from copy import deepcopy

import optuna
import torch
import wandb
from torch import nn
import torch.optim as optim
from torch.optim import lr_scheduler, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.load_model import load_model
from utils.config import cfg
from utils.data import get_datasets, get_dataloader, get_task
from utils.save import load_state


def get_optimizer(model):
    optimizer_dict = deepcopy(cfg["train"]["optimizer"])
    optimizer_type = optimizer_dict.pop("type")

    optim_class = getattr(optim, optimizer_type)
    optimizer = optim_class(params=model.parameters(), **optimizer_dict)

    #some schedulers need initial_lr to compute the updated lr
    for param_group in optimizer.param_groups:
        if 'initial_lr' not in param_group:
            param_group['initial_lr'] = param_group['lr']
    return optimizer

class NoScheduler:
    def __init__(self):
        pass

    def step(self, value=None):
        pass


def get_scheduler(optimizer):
    scheduler_dict = deepcopy(cfg["train"]["scheduler"])
    scheduler_type = scheduler_dict.pop("type")
    scheduler_class = getattr(lr_scheduler, scheduler_type)
    scheduler = scheduler_class(optimizer=optimizer, **scheduler_dict)
    return scheduler
