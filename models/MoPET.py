import peft.tuners.lora
import torch
from dotenv import load_dotenv
from medmnist.evaluator import getACC, getAUC
from peft.tuners.fourierft import FourierFTLinear
from torch import nn
from utils.config import load_config, cfg
from utils.data import get_num_classes, get_task

import torch.nn.functional as F
import torch
from peft.tuners.boft.layer import Linear as BOFTLinear

class LinearTopKGating(nn.Module):
    def __init__(self, input_dim, num_experts, k=2, noisy=True):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.noisy = noisy

        # g(x) = Wx
        self.gate = nn.Linear(input_dim, num_experts, bias=False)

    def forward(self, x):
        """
        x: (B, D)

        Returns:
            gates: (B, num_experts)  # sparse softmax weights
            topk_indices: (B, k)
        """

        # 1. Linear projection
        logits = self.gate(x)  # (B, num_experts)

        # 2. Add noise for exploration (optional)
        if self.noisy and self.training:
            noise = torch.randn_like(logits)
            logits = logits + noise
        return logits

class MoEModule(nn.Module):


    def __init__(self, pretrained_linear: nn.Linear, adapter_name:str = "default"):
        super().__init__()

        mopet_dict = cfg["finetuning"]

        self.num_experts = sum(mopet_dict["experts"].values())
        self.top_k = mopet_dict["top_k"]

        in_dim = pretrained_linear.in_features

        # ---- Create experts ----
        self.experts = nn.ModuleList()
        for expert_name, count in mopet_dict["experts"].items():
            expert_dict = mopet_dict[expert_name]
            for _ in range(count):
                match expert_name:
                    case "LoRA":
                        expert = peft.tuners.lora.Linear(base_layer=pretrained_linear,adapter_name=adapter_name, **expert_dict)
                    case "BOFT":
                        expert = BOFTLinear(base_layer=pretrained_linear, adapter_name=adapter_name, **expert_dict)
                    case "FourierFT":
                        expert = FourierFTLinear(base_layer=pretrained_linear, adapter_name=adapter_name, **expert_dict)
                    case _:
                        raise ValueError(f"Expert {expert_name} not supported!")

                self.experts.append(expert)


        # ---- Controller ----
        self.controller = LinearTopKGating(input_dim=in_dim, num_experts=self.num_experts, k=self.top_k, noisy=cfg["finetuning"].get("add_controller_noise", False))

        self._aux_loss = 0.0

    def forward(self, x):
        """
        x: (B, T, D)
        returns: (B, T, 3D)
        """
        B, T, D = x.shape

        # ---- Gating ----
        logits = self.controller(x)  # (B, T, E)

        topk_vals, topk_idx = torch.topk(
            logits, self.top_k, dim=-1
        )  # (B, T, k)

        # Softmax over top-k only
        topk_weights = F.softmax(topk_vals, dim=-1)  # (B, T, k)

        # ---- Prepare output tensor ----
        output = torch.zeros(
            B, T, 3 * D,
            device=x.device,
            dtype=x.dtype
        )
        expert_outputs = []
        # ---- Sparse Expert Routing ----
        for expert_id, expert in enumerate(self.experts):

            # mask tokens routed to this expert
            mask = (topk_idx == expert_id)  # (B, T, k)

            if not mask.any():
                continue

            # get positions of routed tokens
            b_idx, t_idx, k_idx = mask.nonzero(as_tuple=True)

            routed_x = x[b_idx, t_idx]  # (N, D)
            expert_out = expert(routed_x)  # (N, 3D)

            weights = topk_weights[b_idx, t_idx, k_idx].unsqueeze(-1)

            output[b_idx, t_idx] += expert_out * weights
            expert_outputs.append(expert_out)

        self._aux_loss =  self.load_balancing_loss(logits, topk_idx) #+ self.ortho_loss_expert_outputs(expert_outputs)

        return output

    def load_balancing_loss(self, logits, topk_idx):
        """
        logits: (B, T, E)
        topk_idx: (B, T, k)
        """

        B, T, E = logits.shape
        k = topk_idx.shape[-1]

        # ----- Importance (soft probability mass) -----
        probs = torch.softmax(logits, dim=-1)  # (B, T, E)
        importance = probs.mean(dim=(0, 1))  # (E,)

        # ----- Load (hard routing count) -----
        one_hot = F.one_hot(topk_idx, num_classes=E)  # (B, T, k, E)
        load = one_hot.sum(dim=(0, 1, 2)).float()  # (E,)
        load = load / (B * T * k)

        # ----- Switch-style loss -----
        loss = E * torch.sum(importance * load)

        return loss

    def get_aux_loss(self):
        return self._aux_loss



def apply_moe_peft(model: nn.Module):

    for name, module in list(model.named_modules()):

        if not name.endswith("qkv"):
            continue

        # ---- Find parent ----
        if "." in name:
            parent_name = name.rsplit(".", 1)[0]
            child_name = name.rsplit(".", 1)[1]
            parent = dict(model.named_modules())[parent_name]
        else:
            parent = model
            child_name = name

        old_linear = module

        # ---- Create MoE wrapper ----
        moe_layer = MoEModule(pretrained_linear=old_linear)

        # ---- Replace layer ----
        setattr(parent, child_name, moe_layer)

    return model

class MultiTaskClassifier(nn.Module):
    def __init__(self, datasets: list[str], input_dim):
        super().__init__()
        self.classifiers = nn.ModuleList()
        for dataset in datasets:
            self.classifiers.append(nn.Linear(in_features=input_dim, out_features=get_num_classes(dataset)))

    def forward(self, x, dataset_ids):
        """
        x: (B, D)
        task_ids: (B,)
        """
        B = x.size(0)
        device = x.device

        # find max num_classes in the batch
        max_classes = max(self.classifiers[task].out_features for task in torch.unique(dataset_ids))

        # create padded output tensor
        output = torch.full((B, max_classes), fill_value=-1e9, device=device, dtype=x.dtype)

        for task in torch.unique(dataset_ids):
            mask = dataset_ids == task
            idx = mask.nonzero(as_tuple=True)[0]

            logits = self.classifiers[task](x[idx])
            C = logits.size(1)
            output[idx, :C] = logits

        return output



class MoPETModule(nn.Module):
    def __init__(self, foundation_model: nn.Module):
        super().__init__()
        model = foundation_model
        model.head = nn.Identity()

        for param in model.parameters():
            param.requires_grad = False
        self.model = apply_moe_peft(model)
        self.default_cfg = foundation_model.default_cfg

        dataset_list = cfg["finetuning"]["dataset_list"]

        self.head = MultiTaskClassifier(datasets=dataset_list, input_dim=768)

    def forward(self, x, dataset_ids):

        features = self.model(x)
        return self.head(features,dataset_ids)

    def get_aux_loss(self):
        aux_loss = 0.0

        for module in self.model.modules():
            if isinstance(module, MoEModule):
                aux_loss += module.get_aux_loss()

        return aux_loss




