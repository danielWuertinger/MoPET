
import os
from copy import deepcopy

import timm
from peft import LoraConfig, FourierFTConfig, BOFTConfig, get_peft_model
from torch import nn
from torch.nn import LayerNorm

from models.AdaptFormer import AdaptMLP
from models.MoPET import MoPETModule
from utils.config import cfg
from utils.data import get_num_classes

def apply_finetuning(model, ft_config):

    ft_config = ft_config if ft_config is not None else deepcopy(cfg["finetuning"])
    finetuning_strategy = ft_config.pop("strategy")

    if finetuning_strategy == "endToEnd":
        return model

    elif finetuning_strategy == "linearProbing":
        for param in model.parameters():
            param.requires_grad = False

        # unfreeze classification head
        for param in model.head.parameters():
            param.requires_grad = True

        return model

    elif finetuning_strategy == "AdaptFormer":


        #no peft implementation
        # print_model_layers_full(model)
        #turn off all gradients
        modules_to_save = ft_config.pop("modules_to_save")


        for name, module in model.named_modules():
            requires_grad = False
            if name in modules_to_save:
                requires_grad = True
            for param in module.parameters():
                param.requires_grad = requires_grad


        layer_norm_pre_mlp = None
        for name, module in model.named_modules():

            if "." in name:
                parent_name = name.rsplit(".", 1)[0]
                child_name = name.rsplit(".", 1)[1]
                parent = dict(model.named_modules())[parent_name]

            else:
                parent = model
                child_name = name

            if isinstance(module, LayerNorm):
                layer_norm_pre_mlp = module
            elif name.endswith("mlp"):
                #frozen mlp. apply adaptformer
                #authors apply adaptformer in parallel to layernorm and mlp
                assert layer_norm_pre_mlp is not None
                frozen_layers = nn.Sequential(layer_norm_pre_mlp, module)
                in_features = -1
                for submodule in module.modules():
                    if isinstance(submodule, nn.Linear):
                        in_features = submodule.in_features
                        break
                assert in_features != -1

                ft_config["d_model"] = in_features
                new_layer = AdaptMLP(frozen_layers, ft_config)
                parent.add_module(child_name, new_layer)
            else:
                layer_norm_pre_mlp = None

        return model

    elif finetuning_strategy == "MoPET":

        return MoPETModule(foundation_model=model)

    else:

        config_map = {
            "LoRA": LoraConfig,
            "FourierFT": FourierFTConfig,
            "BOFT": BOFTConfig
        }

        if not finetuning_strategy in config_map:
            raise Exception(f"Finetuning strategy {finetuning_strategy} is not implemented!")

        config_class = config_map[finetuning_strategy]

        peft_config = config_class(**ft_config)

        return get_peft_model(model=model, peft_config=peft_config)


def load_model(arc: str = None, ft_config: dict[str, str] = None, num_classes: int = -1):

    architecture = arc if arc is not None else cfg["architecture"]
    num_classes = num_classes if num_classes != -1 else get_num_classes()

    model = timm.create_model(architecture, pretrained=True, num_classes=num_classes)

    return apply_finetuning(model, ft_config)


