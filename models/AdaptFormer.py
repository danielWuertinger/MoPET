import math

import torch
from torch import nn

from utils import config
from utils.statistics import get_trainable_parameters

"""
This class adapted from https://github.com/ShoufaChen/AdaptFormer
"""
class AdaptMLP(nn.Module):
    def __init__(self, frozen_layers: nn.Module, adapter_config: dict):
        """
        :param frozen_module: module, initialized with weitghts. adaptformer is computed in parallel
        """

        super().__init__()
        self.frozen_layers = frozen_layers
        self.adapter = Adapter(**adapter_config)


    def forward(self, x):
        x_mlp = self.frozen_layers(x)
        return x_mlp + self.adapter(x)


class Adapter(nn.Module):
    def __init__(self,
                 d_model=None,
                 bottleneck=64,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="0.1",
                 adapter_layernorm_option="in",
                 add_residual=False):
        """

        :param config:
        :param d_model: dimension of input vector
        :param bottleneck:
        :param dropout:
        :param init_option:
        :param adapter_scalar:
        :param adapter_layernorm_option:
        """
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)

        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual and self.add_residual:
            output = up + residual
        else:
            output = up

        return output