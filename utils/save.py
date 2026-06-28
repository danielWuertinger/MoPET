from datetime import datetime
import os

import yaml
from omegaconf import open_dict, OmegaConf
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from models.load_model import load_model
from utils.config import cfg
import torch
from torch import nn



def get_output_path():

    if cfg.get("save_path",None):
        return cfg["save_path"]
    #if training is resumed -> load corresponding output dir in config
    elif cfg["train"].get("resume", False):
        resume_dir = cfg["train"]["resume_dir"]
        cfg["train"]["resume_dir"] = resume_dir
        return resume_dir


    architecture = cfg["architecture"]
    finetuning_strategy = cfg["finetuning"]["strategy"]
    dataset = cfg["dataset"]["name"] + "_" + str(cfg["dataset"]["resolution"])
    start_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    
    save_path = os.path.join(os.environ.get("SAVE_DIR", "output"), architecture, finetuning_strategy, dataset, start_time)
    cfg["save_path"] = save_path

    os.makedirs(save_path, exist_ok=True)
    return save_path

def save_state(model: nn.Module = None, optimizer: Optimizer = None, scheduler: _LRScheduler = None, tag: str = "", save_path: str = None):

    if not save_path:
        save_path = get_output_path()

    #save config file only once
    if not os.path.exists(os.path.join(save_path, "config.yaml")):
        with open(os.path.join(save_path, "config.yaml"), "w") as f:
            yaml.dump(cfg, f)

    if model:
        if isinstance(model, PeftModel):
            state_dict = get_peft_model_state_dict(model)
        else:
            state_dict = {
                name: param.detach().cpu()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
        torch.save(state_dict, os.path.join(save_path, f"{tag}_model.pth"))

    if optimizer:
        torch.save(optimizer.state_dict(), os.path.join(save_path, f"{tag}_optimizer.pth"))

    if scheduler:
        torch.save(scheduler.state_dict(), os.path.join(save_path, f"{tag}_scheduler.pth"))


def load_state(model: nn.Module = None, optimizer: Optimizer = None, scheduler: _LRScheduler = None, tag: str = "last_epoch", params_dir: str = None):

    assert params_dir is not None, "No directory specified to load parameters!"

    if model:
        state_dict = torch.load(os.path.join(params_dir, f"{tag}_model.pth"))
        if isinstance(model, PeftModel):
            set_peft_model_state_dict(model, state_dict)
        else:
            model.load_state_dict(state_dict, strict=False)

    if optimizer:
        optimizer.load_state_dict(torch.load(os.path.join(params_dir, f"{tag}_optimizer.pth")))

    if scheduler:
        scheduler.load_state_dict(torch.load(os.path.join(params_dir, f"{tag}_scheduler.pth")))

    return model, optimizer, scheduler



