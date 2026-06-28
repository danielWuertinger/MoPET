import json
from datetime import datetime

import matplotlib.pyplot as plt
from collections import defaultdict
import os
from PIL import Image
from utils.logger import get_logger


class MetricsPlotter:
    """
    Tracks and plots training metrics over epochs.
    Expected metrics per epoch:
        {
            "train/loss": ...,
            "train/acc": ...,
            "val/loss": ...,
            "val/acc": ...,
            ...
        }
    """
    def __init__(self, save_dir="plots"):
        self.history = defaultdict(list)
        self.epochs = set()
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history_path = os.path.join(save_dir, "plot_metrics.json")
        self.logger = get_logger(name="plotter")
        

    def update(self, metrics: dict, epoch: int):
        """Add metrics for a given epoch."""
        self.epochs.add(epoch)
        for k, v in metrics.items():
            self.history[k].append(v)

    def plot(self, plot_name: str = "metrics.png", show=False):

        
        """Plot all tracked metrics (train/val pairs on the same axes)."""
        if not self.history:
            self.logger.warning("Nothing to plot")
            return

        # Collect unique metric names (without partition prefix)
        metric_types = sorted(set(k.split("/")[-1] for k in self.history.keys()))
        num_metrics = len(metric_types)

        fig, axes = plt.subplots(1, num_metrics, figsize=(6 * num_metrics, 5))

        if num_metrics == 1:
            axes = [axes]
        epochs_list = sorted(self.epochs)
        for ax, metric_name in zip(axes, metric_types):
            # Plot train and val for each metric if available
            for partition in ["train", "val", "test"]:
                key = f"{partition}/{metric_name}"
                if key in self.history:
                    ax.plot(epochs_list, self.history[key], label=partition)

            ax.set_title(metric_name.capitalize())
            ax.set_xlabel("Epoch")
            ax.set_ylabel(metric_name)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, plot_name)
        self.last_save_path = save_path
        plt.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    def save(self):
        """Save metrics history to JSON."""
        data = {
            "epochs": sorted(self.epochs),
            "history": self.history,
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        # Convert defaultdict to normal dict for JSON serialization
        with open(self.history_path, "w") as f:
            json.dump({k: list(v) for k, v in data.items()}, f, indent=2)
        self.logger.debug(f"Metrics saved to: {self.history_path}")

    def _load_history(self):
        """Load history if it exists."""
        try:
            with open(self.history_path, "r") as f:
                data = json.load(f)
            self.epochs = set(data["epochs"])
            self.history = defaultdict(list, data["history"])
            self.logger.debug(f"Loaded existing metrics from: {self.history_path}")
        except Exception as e:
            self.logger.debug(f"Could not load existing metrics: {e}")

    def get_current_img_as_array(self) -> Image:
        return Image.open(self.last_save_path)
        
        