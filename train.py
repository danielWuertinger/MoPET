import os
import sys
import time

import numpy as np
import optuna
import torch
from dotenv import load_dotenv
from medmnist.evaluator import getACC, getAUC
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader
from models.load_model import load_model
from utils.config import load_config, get_cfg_string, cfg
from utils.data import get_datasets, get_dataloader, get_task
from utils.logger import get_logger, log_metrics
from utils.plot import MetricsPlotter
from utils.save import save_state, load_state, get_output_path
from utils.train_utils import get_optimizer, get_scheduler
from utils.statistics import get_trainable_parameters
import json
from utils.logger import setup_root_logger
import logging


def train_loop(model: nn.Module,
               dataloaders: dict[str, DataLoader],
               optimizer: Optimizer,
               scheduler: _LRScheduler,
               criterion: nn.Module,
               prediction: nn.Module,
               start_epoch: int,
               end_epoch: int,
               trial: optuna.Trial = None) -> float:

    start_training = time.time()
    patience_counter = 0
    best_val_loss = torch.inf
    patience = cfg["train"]["patience"]
    logger = get_logger("train")
    plot_name = "metrics.png"
    if trial:
        logger.info(f"Starting Trial {trial.number}")
        plot_name = f"metrics_trial_{trial.number}.png"

    logger.info(get_cfg_string())
    logger.info(get_trainable_parameters(model))
    plotter = MetricsPlotter(save_dir=get_output_path())

    for epoch in range(start_epoch, end_epoch):

        logger.info('Epoch {}/{}'.format(epoch, end_epoch - 1))
        logger.info('-' * 10)
        #
        # training
        #
        logger.info('-' * 10 + 'Start training' + '-' * 10)
        start_train_epoch = time.time()
        train_metrics = run_epoch(
            dataloader=dataloaders["train"],
            model=model,
            criterion=criterion,
            prediction=prediction,
            optimizer=optimizer,
            partition="train",
        )

        train_duration = time.time() - start_train_epoch
        log_metrics(
            metrics=train_metrics,
            duration=train_duration,
            epoch=epoch,
            partition="Training",
            logger=logger)

        #
        # validation
        #
        logger.info('-' * 10 + 'Start validation' + '-' * 10)
        start_val_epoch = time.time()
        val_metrics = run_epoch(
            dataloader=dataloaders["val"],
            model=model,
            criterion=criterion,
            prediction=prediction,
            optimizer=optimizer,
            partition="val"
        )

        val_duration = time.time() - start_val_epoch
        log_metrics(
            metrics=val_metrics,
            duration=val_duration,
            epoch=epoch,
            partition="Validation",
            logger=logger)

        val_loss = val_metrics["val/loss"]

        plotter.update(train_metrics, epoch)
        plotter.update(val_metrics, epoch)

        plotter.plot(plot_name)

        # save current parameters
        save_state(model=model, optimizer=optimizer, scheduler=scheduler, tag="last_epoch")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            logger.info(f"New best Validation-Loss: {best_val_loss}")
            # save best parameters
            save_state(model=model, optimizer=optimizer, scheduler=scheduler, tag="best_parameters")

        if trial:
            trial.report(val_loss, step=epoch)

            if trial.should_prune():
                # save
                raise optuna.exceptions.TrialPruned()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping!")
                break

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(metrics=val_loss, epoch=epoch)
        elif scheduler:
            scheduler.step(epoch=epoch)


    time_elapsed = time.time() - start_training
    logger.info('Training complete in {:.0f}h {:.0f}m {:.0f}s'
                .format(time_elapsed // 3600, (time_elapsed // 60) % 60, time_elapsed % 60))

    #
    # test
    #
    logger.info('-' * 10 + 'Start Testing' + '-' * 10)
    start_test_epoch = time.time()
    test_metrics = run_epoch(
        dataloader=dataloaders["test"],
        model=model,
        criterion=criterion,
        prediction=prediction,
        optimizer=optimizer,
        partition="test",
    )
    test_duration = time.time() - start_test_epoch
    log_metrics(
        metrics=test_metrics,
        duration=test_duration,
        epoch=-1,
        partition="Test",
        logger=logger)

    #
    # best test
    #
    logger.info('-' * 10 + 'Start Testing (best val parameters)' + '-' * 10)
    model, _, _ = load_state(model=model, tag="best_parameters", params_dir=get_output_path())
    start_test_epoch = time.time()
    best_test_metrics = run_epoch(
        dataloader=dataloaders["test"],
        model=model,
        criterion=criterion,
        prediction=prediction,
        optimizer=optimizer,
        partition="test",
    )
    best_test_duration = time.time() - start_test_epoch
    log_metrics(
        metrics=best_test_metrics,
        duration=best_test_duration,
        epoch=-1,
        partition="Best Test",
        logger=logger)

    trainable, total, percentage = get_trainable_parameters(model)
    train_metrics = {
        "stopped_epoch": epoch,
        "end_epoch": end_epoch,
        "val_loss": val_metrics["val/loss"],
        "val_acc": val_metrics["val/acc"],
        "val_auc": val_metrics["val/auc"],
        "test_loss": test_metrics["test/loss"],
        "test_acc": test_metrics["test/acc"],
        "test_auc": test_metrics["test/auc"],
        "best_test_loss": best_test_metrics["test/loss"],
        "best_test_acc": best_test_metrics["test/acc"],
        "best_test_auc": best_test_metrics["test/auc"],
        "trainable_params": trainable,
        "total_params": total,
        "percentage": percentage,
        "duration": time_elapsed
    }

    with open(os.path.join(get_output_path(), "train_metrics.json"), "w") as file:
        json.dump(train_metrics, file)

    return best_val_loss


def run_epoch(dataloader: DataLoader,
              model: nn.Module,
              criterion: nn.Module,
              prediction: nn.Module,
              optimizer: Optimizer,
              partition: str):
    """

    :param dataloader:
    :param model:
    :param loss:
    :param optimizer:
    :param partition:
    :return:
    """

    is_training = partition == "train"
    if is_training:
        model.train()
    else:
        model.eval()

    running_los = 0.0
    device = cfg["device"]
    y_true = []
    y_pred = []

    task = get_task()
    for i, (images, labels) in enumerate(dataloader):

        images = images.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images)

            if task == 'multi-label, binary-class':
                labels = labels.to(torch.float32).to(device)
                loss = criterion(outputs, labels)
                predictions = prediction(outputs).to(device)

            else:
                labels = torch.squeeze(labels, 1).long().to(device)
                loss = criterion(outputs, labels)
                predictions = prediction(outputs).to(device)
                labels = labels.float().resize_(len(labels), 1)

            running_los += loss.item()

            if is_training:
                loss.backward()
                optimizer.step()

            y_true.append(labels.detach().cpu().numpy())
            y_pred.append(predictions.detach().cpu().numpy())

    y_true = np.concatenate(y_true, 0)
    y_pred = np.concatenate(y_pred, 0)

    accuracy = getACC(y_true=y_true, y_score=y_pred, task=task)
    auc = getAUC(y_true=y_true, y_score=y_pred, task=task)

    metric = {
        f"{partition}/loss": running_los / len(dataloader),
        f"{partition}/acc": accuracy,
        f"{partition}/auc": auc,
    }
    return metric


def prepare_and_start_training(trial: optuna.trial.Trial = None):
    setup_root_logger(log_file=os.path.join(get_output_path(), "output.log"), level=logging.INFO, reset=True)

    device = cfg["device"]

    torch.manual_seed(cfg.get("seed", 73))

    model = load_model()
    model = model.to(device)

    optimizer = get_optimizer(model)
    scheduler = get_scheduler(optimizer)

    start_epoch = 0

    if cfg["train"].get("resume", False):
        model, optimizer, scheduler = load_state(model=model, optimizer=optimizer, scheduler=scheduler,
                                                 params_dir=cfg["train"]["resume_dir"])
        start_epoch = cfg["train"].get("start_epoch", 0)

    datasets = {
        x: get_datasets(partition=x, mean=model.default_cfg["mean"], std=model.default_cfg["std"]) for x in
        ["train", "val", "test"]
    }

    dataloaders = {
        x: get_dataloader(datasets[x], shuffle=(x == "train")) for x in ["train", "val", "test"]
    }

    if get_task() == "multi-label, binary-class":
        criterion = nn.BCEWithLogitsLoss().to(device)
        prediction = nn.Sigmoid()
    else:
        criterion = nn.CrossEntropyLoss().to(device)
        prediction = nn.Softmax(dim=1)


    val_loss = train_loop(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        dataloaders=dataloaders,
        criterion=criterion,
        prediction=prediction,
        start_epoch=start_epoch,
        end_epoch=cfg["train"]["end_epochs"],
        trial=trial
    )

    return val_loss
if __name__ == "__main__":
    load_dotenv()
    load_config(overrides=sys.argv[1:])
    setup_root_logger(log_file=os.path.join(get_output_path(), "output.log"), level=logging.DEBUG)
    prepare_and_start_training()

    


