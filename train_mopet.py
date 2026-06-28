import json
import logging
import os
import time
from accelerate import Accelerator
import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.utils.data import DataLoader
from models.load_model import load_model
from utils.MoEDataset import MoEDataset
from utils.config import cfg, get_cfg_string, load_config, merge_config
from utils.data import get_num_classes
from utils.logger import setup_root_logger, log_metrics, get_logger
from utils.mopet_utils import pad_and_concatenate_preds, compute_per_task_metrics
from utils.plot import MetricsPlotter
from utils.save import get_output_path, save_state
from utils.statistics import print_trainable_parameters




def run_epoch_train(dataloader, model, criterion, prediction, optimizer, scheduler, partition, datasets, accelerator):
    is_training = partition == "train"
    if is_training:
        assert optimizer is not None, "Optimizer may not be None if partition is 'train'!"
        model.train()
    else:
        model.eval()

    running_los = 0.0
    device = cfg["device"]
    y_true = []
    y_pred = []
    ds_ids = []
    for batch in dataloader:
        with accelerator.accumulate(model):
            images, labels, dataset_ids = batch

            outputs = model(images, dataset_ids)
            labels = torch.squeeze(labels, 1).long()  # .to(device)
            loss = criterion(outputs, labels)
            loss += 0.05 * model.get_aux_loss()

            accelerator.backward(loss)
            running_los += loss.item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            predictions = prediction(outputs).to(device)
            labels = labels.float().resize_(len(labels), 1)
            y_true.append(labels.detach().cpu().numpy())
            y_pred.append(predictions.detach().cpu().numpy())
            ds_ids.append(dataset_ids.detach().cpu().numpy())

    y_true = np.concatenate(y_true, 0)

    num_classes_dict = {
        i: get_num_classes(dataset) for i, dataset in enumerate(datasets)
    }
    y_pred, ds_ids = pad_and_concatenate_preds(y_pred_list=y_pred, ds_ids_list=ds_ids,
                                               num_classes_per_task=num_classes_dict)
    metrics, _ = compute_per_task_metrics(y_true, y_pred, ds_ids, datasets)
    metrics["loss"] = running_los / len(dataloader)
    return metrics


def run_epoch(dataloader, model, criterion, prediction, optimizer, partition, datasets):
    is_training = partition == "train"
    if is_training:
        assert optimizer is not None, "Optimizer may not be None if partition is 'train'!"
        model.train()
    else:
        model.eval()

    running_los = 0.0
    device = cfg["device"]
    y_true = []
    y_pred = []
    ds_ids = []
    lambda_loss = cfg["finetuning"]["lambda"]

    for i, (images, labels, dataset_ids) in enumerate(dataloader):

        images = images.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images, dataset_ids)

            labels = torch.squeeze(labels, 1).long().to(device)
            loss = criterion(outputs, labels)
            predictions = prediction(outputs).to(device)
            labels = labels.float().resize_(len(labels), 1)

            running_los += loss.item()
            running_los += 0.05 * model.get_aux_loss()

            if is_training:
                loss.backward()
                optimizer.step()

            y_true.append(labels.detach().cpu().numpy())
            y_pred.append(predictions.detach().cpu().numpy())
            ds_ids.append(dataset_ids.detach().cpu().numpy())

    y_true = np.concatenate(y_true, 0)

    num_classes_dict = {
        i: get_num_classes(dataset) for i, dataset in enumerate(datasets)
    }
    y_pred, ds_ids = pad_and_concatenate_preds(y_pred_list=y_pred, ds_ids_list=ds_ids,
                                               num_classes_per_task=num_classes_dict)
    metrics, _ = compute_per_task_metrics(y_true, y_pred, ds_ids, datasets)
    metrics["loss"] = running_los / len(dataloader)
    return metrics


def train_loop(model, optimizer, scheduler, criterions, predictions, dataloaders, datasets, accelerator,
               train_dataloader):
    patience_counter = 0
    patience = 10
    best_val_loss = torch.inf
    end_epoch = 75
    logger = get_logger("train")
    logger.info(get_cfg_string())
    start_training = time.time()
    best_val_metrics = {}
    for epoch in range(0, end_epoch):
        logger.info('Epoch {}/{}'.format(epoch, end_epoch - 1))
        logger.info('-' * 10)

        logger.info('-' * 10 + 'Start training' + '-' * 10)
        start_train_epoch = time.time()
        train_metrics = run_epoch_train(
            dataloader=train_dataloader,
            model=model,
            criterion=criterions,
            prediction=predictions,
            optimizer=optimizer,
            partition="train",
            datasets=datasets,
            accelerator=accelerator
        )
        train_duration = time.time() - start_train_epoch
        log_metrics(
            metrics=train_metrics,
            duration=train_duration,
            epoch=epoch,
            partition="Training",
            logger=logger)

        logger.info('-' * 10 + 'Start validation' + '-' * 10)
        start_val_epoch = time.time()
        val_metrics = run_epoch(
            dataloader=dataloaders["val"],
            model=model,
            criterion=criterions,
            prediction=predictions,
            optimizer=optimizer,
            partition="val",
            datasets=datasets,
        )

        val_duration = time.time() - start_val_epoch
        log_metrics(
            metrics=val_metrics,
            duration=val_duration,
            epoch=epoch,
            partition="Validation",
            logger=logger)

        val_loss = val_metrics["loss"]

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_val_metrics = val_metrics
            logger.info(f"New best Validation-Loss: {best_val_loss}")
            torch.save(model.state_dict(), "best_params.pth")

            start_test_epoch = time.time()
            best_test_metrics = run_epoch(
                dataloader=dataloaders["test"],
                model=model,
                criterion=criterions,
                prediction=predictions,
                optimizer=optimizer,
                partition="test",
                datasets=datasets
            )
            best_test_duration = time.time() - start_test_epoch

            log_metrics(
                metrics=best_test_metrics,
                duration=best_test_duration,
                epoch=-1,
                partition="Best Test",
                logger=logger)

        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info("Early stopping!")
            break

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        train_dataloader.dataset.next_epoch()


    time_elapsed = time.time() - start_training
    logger.info('Training complete in {:.0f}h {:.0f}m {:.0f}s'
                .format(time_elapsed // 3600, (time_elapsed // 60) % 60, time_elapsed % 60))

    #
    # test
    #
    logger.info('-' * 10 + 'Start Testing' + '-' * 10)

    model.load_state_dict(torch.load(os.path.join(get_output_path(), "best_params.pth")))
    start_test_epoch = time.time()
    best_test_metrics = run_epoch(
        dataloader=dataloaders["test"],
        model=model,
        criterion=criterions,
        prediction=predictions,
        optimizer=optimizer,
        partition="test",
        datasets=datasets,
    )
    best_test_duration = time.time() - start_test_epoch

    log_metrics(
        metrics=best_test_metrics,
        duration=best_test_duration,
        epoch=-1,
        partition="Best Test",
        logger=logger)

    train_metrics = {
        "stopped_epoch": epoch,
        "end_epoch": end_epoch,
        "val_metrics": val_metrics,
        "best_val_metrics": best_val_metrics,
        "best_test_metrics": best_test_metrics,
        "duration": time_elapsed
    }

    with open(os.path.join(get_output_path(), "train_metrics.json"), "w") as file:
        json.dump(train_metrics, file)


if __name__ == "__main__":
    load_dotenv()
    load_config(overrides=["finetuning=MoPET"])
    moe_dict = cfg["moe"]
    dataset_list = moe_dict["dataset_list"]
    update_resolution_dict = {
        "dataset": {
            "name": "_".join(dataset_list),
            "resolution": 224
        },
    }
    merge_config(update_resolution_dict)

    setup_root_logger(log_file=os.path.join(get_output_path(), "output.log"), level=logging.DEBUG)
    save_state()
    device = cfg["device"]

    moe_model = load_model(num_classes=2).to(device)
    print_trainable_parameters(moe_model)
    optimizer = torch.optim.Adam(
        params=moe_model.parameters(),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(T_max=75, optimizer=optimizer)
    criterions = nn.CrossEntropyLoss().to(device)
    prediction = nn.Softmax(dim=1)

    datasets = {
        x: MoEDataset(dataset_names=dataset_list,
                      partition=x,
                      mean=moe_model.default_cfg["mean"],
                      std=moe_model.default_cfg["std"],
                      add_resize=True,
                      add_corruptions=False,
                      resolution=224,
                      use_original_test_val=True)
        for x in ["train", "test", "val"]
    }

    dataloaders = {
        x: DataLoader(datasets[x],
                      batch_size=cfg["train"]["batch_size"],
                      shuffle=(x == "train"))
        for x in ["train", "test", "val"]
    }
    moe_model = moe_model.to(device)
    accelerator = Accelerator(gradient_accumulation_steps=8)
    model, optimizer, training_dataloader, scheduler = accelerator.prepare(moe_model, optimizer, dataloaders["train"],
                                                                           scheduler)

    train_loop(model=moe_model,
               optimizer=optimizer,
               scheduler=scheduler,
               criterions=criterions,
               predictions=prediction,
               dataloaders=dataloaders,
               datasets=dataset_list,
               accelerator=accelerator,
               train_dataloader=training_dataloader)