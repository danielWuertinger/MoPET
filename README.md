# Training & Finetuning Guide

This project uses **Hydra** for configuration management, allowing flexible experimentation via config files or command-line overrides.

---

## 🚀 Getting Started

You can control training behavior in two ways:

### 1. Modify Config Files (Default Values)

All default settings are defined in the `config.yaml` (and related config files).  
You can directly edit these to set your baseline experiment setup.

---

### 2. Use Hydra Overrides

You can override any config parameter directly from the command line using:

    python train.py key=value

---

## 📦 Dataset Configuration Examples

Override dataset parameters at runtime:

    python train.py +dataset.name=BreastMNIST +dataset.resolution=224



---

## 🧠 Finetuning Methods

### Use a Different Finetuning Method

    python train.py finetuning=BOFT

### Override Parameters of a Finetuning Method

    python train.py finetuning=BOFT finetuning.boft_block_size=16

You can combine multiple overrides:

    python train.py finetuning=BOFT finetuning.boft_block_size=16 dataset.name=BreastMNIST


---

## 🔬 MoPET Training

To train using **MoPET**, use:

    python train_mopet.py

Overrides work the same way:

    python train_mopet.py dataset.name=BreastMNIST finetuning=BOFT

---

## 💾 Output Directory

The output directory is controlled via the environment variable:

    export SAVE_DIR=/path/to/output

- If `SAVE_DIR` is **not set**, outputs will be saved in the ./output
- The directory will be created automatically if it does not exist

---

## 📊 Saved Outputs

Each run will save:

- Model checkpoint of the **best epoch**
- Model checkpoint of the **latest epoch**
- Training metrics
- A plot of training progress

---

## 🧩 Model Naming (timm)

Models are loaded via `timm`, so names must match available model identifiers.

Examples:

    vit_base_patch16_224.dino
    vit_base_patch16_clip_224
    vit_base_patch16_dinov3.lvd1689m

Make sure the model name you specify is valid within `timm`.

---

## ⚠️ Notes & Tips

- Use `+` prefix (e.g. `+dataset.name=...`) if the key does not already exist in the config
- Overrides are **space-separated**, not comma-separated
- Hydra merges overrides on top of defaults — last value wins

---

## 🔗 References

This project builds upon the following open-source libraries:

- [timm](https://github.com/huggingface/pytorch-image-models) – PyTorch image models, including pretrained Vision Transformers  
- [peft](https://github.com/huggingface/peft) – Parameter-Efficient Fine-Tuning methods  
- [accelerate](https://github.com/huggingface/accelerate) – Simplified multi-GPU / distributed training  
- [adaptformer](https://github.com/ShoufaChen/AdaptFormer) – AdaptFormer: Parameter-efficient transfer learning for vision transformers  