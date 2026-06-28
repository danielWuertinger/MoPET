import numpy as np
from medmnist.evaluator import getACC, getAUC

from utils.data import get_num_classes


def compute_per_task_metrics(y_true, y_pred, ds_ids, datasets):
    """
    Compute per-task accuracy, AUC, and predicted labels from padded predictions.

    Args:
        y_true: np.ndarray of shape (N,)  - true labels
        y_pred: np.ndarray of shape (N, C_max) - padded logits
        ds_ids: np.ndarray of shape (N,) - dataset/task id per sample
        num_classes_per_task: dict mapping task_id -> number of classes
        getACC: function(y_true, y_score, task) -> accuracy
        getAUC: function(y_true, y_score, task) -> auc

    Returns:
        metrics: dict of task_id -> {"accuracy": float, "auc": float, "preds": np.ndarray}
        preds: np.ndarray of shape (N,) - predicted labels
    """

    metrics = {}
    N = y_true.shape[0]
    preds = np.zeros(N, dtype=np.int64)

    for task_id in np.unique(ds_ids):
        mask = ds_ids == task_id
        if not mask.any():
            continue

        idx = np.where(mask)[0]
        C = get_num_classes(datasets[task_id])

        # slice only valid logits for this task
        task_y_pred = y_pred[idx, :C]
        task_y_true = y_true[idx]

        # compute predicted labels
        task_preds = task_y_pred.argmax(axis=-1)
        preds[idx] = task_preds

        # compute metrics
        accuracy = getACC(y_true=task_y_true, y_score=task_y_pred, task=task_id)
        auc = getAUC(y_true=task_y_true, y_score=task_y_pred, task=task_id)

        metrics[task_id] = {
            "accuracy": accuracy,
            "auc": auc,
            # "preds": task_preds
        }

    return metrics, preds

def pad_and_concatenate_preds(y_pred_list, ds_ids_list, num_classes_per_task, pad_value=-1e9):
    """
    Pads per-sample predictions to max number of classes per batch and concatenates.

    Args:
        y_pred_list: list of np.ndarray (B_i, C_i)
        ds_ids_list: list of np.ndarray (B_i,)
        num_classes_per_task: dict mapping task_id -> num_classes
        pad_value: value to fill padding (so it won't affect argmax)

    Returns:
        y_pred_padded: np.ndarray of shape (N, max_classes)
        ds_ids_concat: np.ndarray of shape (N,)
    """
    # find max number of classes in the batch
    all_task_ids = np.concatenate(ds_ids_list, axis=0)
    max_classes = max(num_classes_per_task[task] for task in np.unique(all_task_ids))

    y_pred_padded_list = []
    for preds, ds_ids in zip(y_pred_list, ds_ids_list):
        B = preds.shape[0]
        padded = np.full((B, max_classes), pad_value, dtype=preds.dtype)
        for task_id in np.unique(ds_ids):
            mask = ds_ids == task_id
            C = num_classes_per_task[task_id]
            padded[mask, :C] = preds[mask, :C]
        y_pred_padded_list.append(padded)

    y_pred_padded = np.concatenate(y_pred_padded_list, axis=0)
    ds_ids_concat = np.concatenate(ds_ids_list, axis=0)
    return y_pred_padded, ds_ids_concat