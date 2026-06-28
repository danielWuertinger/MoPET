from torch import nn


def print_trainable_parameters(model):
    trainable, total, percent = get_trainable_parameters(model)
    print(f"Trainable params: {trainable:,} / {total:,} ({percent:.2f}%)")

def get_trainable_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    percent = 100 * trainable / total
    return trainable, total, percent

def print_model_layers_full(module: nn.Module):
    for name, child in module.named_modules():
        print(f"{name}: {module.get_submodule(name).__class__.__name__}")


def print_model_layers(module, indent=0):
    prefix = " " * indent
    print(f"{prefix}{module.__class__.__name__}")

    for name, child in module._modules.items():  # use _modules to preserve attribute names
        print(f"{prefix}  ({name}):")
        print_model_layers(child, indent + 4)