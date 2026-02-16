import numpy as np
import torch
import time
import logging
import os
from tqdm import tqdm

import torch.nn.functional as F
from torch_scatter import scatter, scatter_mean, scatter_sum
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.utils.epoch import is_eval_epoch, is_ckpt_epoch
from torch_geometric.utils import degree
from torch_geometric.graphgym.loader import index2mask
from torch_geometric.graphgym.checkpoint import load_ckpt, save_ckpt, clean_ckpt

from torch_geometric.graphgym.register import register_train

from graphgps.loss.subtoken_prediction_loss import subtoken_cross_entropy
from graphgps.utils import cfg_to_dict, flatten_dict, make_wandb_name


def train_epoch(logger, dataset, model, optimizer, scheduler, run=None, cur_epoch=None):
    model.train()
    optimizer.zero_grad()
    time_start = time.time()

    data = dataset.to(torch.device(cfg.device))
    if cfg.dataset.use_cc:
        data.node_label_index = data.cc_train_mask
    else:
        data.node_label_index = data.train_mask

    pred, true = model(data)

    if cfg.model.type in ["drew_gcn"]:
        A = lambda k: data.edge_index[:, data.edge_attr == k]
        deg = degree(A(1)[1], num_nodes=data.x.size(0))
    else:
        deg = degree(data.edge_index[1], num_nodes=data.x.size(0))

    # degs_split = deg[data.node_label_index]
    # high_idx = np.where(degs_split.cpu() >= cfg.dataset.threshold)[0]
    # high_degs_mask = index2mask(high_idx, data.node_label_index.sum().item())
    # low_idx = np.where(degs_split.cpu() < cfg.dataset.threshold)[0]
    # low_degs_mask = index2mask(low_idx, data.node_label_index.sum().item())

    loss, pred_score = compute_loss(pred, true)
    _true = true.detach().to("cpu", non_blocking=True)
    _pred = pred_score.detach().to("cpu", non_blocking=True)
    # deg_masks = [high_degs_mask, low_degs_mask]
    # low_deg_loss = F.nll_loss(pred_score[low_degs_mask], true[low_degs_mask])
    # high_deg_loss = F.nll_loss(pred_score[high_degs_mask], true[high_degs_mask])
    # extra_stats = {
    #     "low_deg_loss": low_deg_loss.detach().cpu().item(),
    #     "high_deg_loss": high_deg_loss.detach().cpu().item(),
    # }

    loss.backward()

    if cfg.optim.clip_grad_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # type: ignore

    # if run is not None:
    #     if cfg.model.type in ["drew_gcn"]:
    #         for layer_id in range(cfg.gnn.layers_mp):
    #             run.log(
    #                 {
    #                     f"model/grad_norm_{layer_id}": model.gnn_layers[layer_id]
    #                     .gnn_layer_khop.lin.weight.grad.norm()
    #                     .item()
    #                 },
    #                 step=cur_epoch,
    #             )
    #             run.log(
    #                 {
    #                     f"model/layer_norm_{layer_id}": model.gnn_layers[layer_id]
    #                     .gnn_layer_khop.lin.weight.norm()
    #                     .item()
    #                 },
    #                 step=cur_epoch,
    #             )
    #     else:
    #         for layer_id in range(cfg.gnn.layers_mp):
    #             run.log(
    #                 {
    #                     f"model/grad_norm_{layer_id}": model.gnn_layers[layer_id]
    #                     .model.lin.weight.grad.norm()
    #                     .item()
    #                 },
    #                 step=cur_epoch,
    #             )
    #             run.log(
    #                 {
    #                     f"model/layer_norm_{layer_id}": model.gnn_layers[layer_id]
    #                     .model.lin.weight.norm()
    #                     .item()
    #                 },
    #                 step=cur_epoch,
    #             )
 
    optimizer.step()
    optimizer.zero_grad()
    if hasattr(scheduler, "get_last_lr"):
        sched_get_last_lr = scheduler.get_last_lr()
    else:
        sched_get_last_lr = [group["lr"] for group in scheduler.optimizer.param_groups]

    logger.update_stats(
        true=_true,
        pred=_pred,
        loss=loss.detach().cpu().item(),
        lr=sched_get_last_lr[0],
        time_used=time.time() - time_start,
        params=cfg.params,
        dataset_name=cfg.dataset.name,
    )
    logger.deg_stats(data, "train")

    time_start = time.time()


@torch.no_grad()
def eval_epoch(logger, dataset, model, split="val", epoch=None):
    model.eval()
    time_start = time.time()
    data = dataset.to(torch.device(cfg.device))
    if split == "val":
        if cfg.dataset.use_cc:
            data.node_label_index = data.cc_val_mask
        else:
            data.node_label_index = data.val_mask
    else:
        if cfg.dataset.use_cc:
            data.node_label_index = data.cc_test_mask
        else:
            data.node_label_index = data.test_mask
    # breakpoint()
    pred, true = model(data)
    
    # if cfg.model.type in ["drew_gcn"]:
    # A = lambda k: data.edge_index[:, data.edge_attr == k]
    # deg = degree(A(1)[0], num_nodes=data.x.size(0))
    # else:
    # deg = degre e(data.edge_index[0], num_nodes=data.x.size(0))
    # degs_split = deg[data.node_label_index]
    # high_idx = np.where(degs_split.cpu() >= cfg.dataset.threshold)[0]
    # high_degs_mask = torch.zeros_like(degs_split).bool()
    # high_degs_mask[high_idx] = True
    #
    # low_idx = np.where(degs_split.cpu() < cfg.dataset.threshold)[0]
    # low_degs_mask = torch.zeros_like(degs_split).bool()
    # low_degs_mask[low_idx] = True

    loss, pred_score = compute_loss(pred, true)
    _true = true.detach().to("cpu", non_blocking=True)
    _pred = pred_score.detach().to("cpu", non_blocking=True)
    # deg_masks = [high_degs_mask, low_degs_mask]
    # low_deg_loss = F.nll_loss(pred_score[low_degs_mask], true[low_degs_mask])
    # high_deg_loss = F.nll_loss(pred_score[high_degs_mask], true[high_degs_mask])
    # extra_stats = {
    #     "low_deg_loss": low_deg_loss.detach().cpu().item(),
    #     "high_deg_loss": high_deg_loss.detach().cpu().item(),
    # }
    logger.update_stats(
        true=_true,
        pred=_pred,
        loss=loss.detach().cpu().item(),
        lr=0,
        time_used=time.time() - time_start,
        params=cfg.params,
        dataset_name=cfg.dataset.name,
    )
    logger.deg_stats(data, split)
    if split == "test":
        # if epoch == 20:
        #     logger.evaluate_fairness(_pred, data, data.group1)
        #     breakpoint()
        logger.evaluate_fairness(_pred, data, data.group1)
        logger.evaluate_fairness(_pred, data, data.group2)
    time_start = time.time()


import inspect
 

def get_num_graphs(loader):
    num = 0
    for l in loader:
        num += l.y.shape[0]
    return num


def custom_train(loggers, loaders, model, optimizer, scheduler):
    """
    Customized training pipeline.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: PyTorch optimizer
        scheduler: PyTorch learning rate scheduler

    """
    start_epoch = 0
    if cfg.train.auto_resume:
        start_epoch = load_ckpt(model, optimizer, scheduler)
    if start_epoch == cfg.optim.max_epoch:
        logging.info("Checkpoint found, Task already done")
    else:
        logging.info("Start from epoch {}".format(start_epoch))

    if cfg.wandb.use:
        try:
            import wandb
        except:
            raise ImportError("WandB is not installed.")
        if cfg.wandb.name == "":
            wandb_name = make_wandb_name(cfg)
        else:
            wandb_name = cfg.wandb.name
        run = wandb.init(
            entity=cfg.wandb.entity, project=cfg.wandb.project, name=wandb_name
        )
        run.config.update(cfg_to_dict(cfg))
    else:
        run = None

    num_splits = len(loggers)
    split_names = ["val", "test"]
    full_epoch_times = []
    perf = [[] for _ in range(num_splits)]

    for cur_epoch in range(start_epoch, cfg.optim.max_epoch):
        start_time = time.perf_counter()
        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler, run, cur_epoch)
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        if is_eval_epoch(cur_epoch):
            for i in range(1, num_splits):
                eval_epoch(loggers[i], loaders[0], model, split=split_names[i - 1], epoch=cur_epoch)
                perf[i].append(loggers[i].write_epoch(cur_epoch))
        else:
            for i in range(1, num_splits):
                perf[i].append(perf[i][-1])

        val_perf = perf[1]
        test_perf = perf[2]
        if cfg.optim.scheduler == "reduce_on_plateau":
            scheduler.step(val_perf[-1]["loss"])
        else:
            scheduler.step()
        full_epoch_times.append(time.perf_counter() - start_time)
        if is_ckpt_epoch(cur_epoch):
            save_ckpt(model, optimizer, scheduler, cur_epoch)

        if cfg.wandb.use:
            run.log(flatten_dict(perf), step=cur_epoch)

        # Log current best stats on eval epoch.
        if is_eval_epoch(cur_epoch):
            best_epoch = np.array([vp["loss"] for vp in val_perf]).argmin()
            # best_epoch = np.array([tp["loss"] for tp in test_perf]).argmin()
            best_train = best_val = best_test = ""
            if cfg.metric_best != "auto":
                # Select again based on val perf of `cfg.metric_best`.
                m = cfg.metric_best
                best_epoch = getattr(
                    np.array([vp[m] for vp in val_perf]), cfg.metric_agg
                )()
                # best_epoch = getattr(
                #     np.array([tp[m] for tp in test_perf]), cfg.metric_agg
                # )()
                if m in perf[0][best_epoch]:
                    best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
                else:
                    # Note: For some datasets it is too expensive to compute
                    # the main metric on the training set.
                    best_train = f"train_{m}: {0:.4f}"
                best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
                best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

                if cfg.wandb.use:
                    bstats = {"best/epoch": best_epoch}
                    for i, s in enumerate(["train", "val", "test"]):
                        bstats[f"best/{s}_loss"] = perf[i][best_epoch]["loss"]
                        if m in perf[i][best_epoch]:
                            bstats[f"best/{s}_{m}"] = perf[i][best_epoch][m]
                            run.summary[f"best_{s}_perf"] = perf[i][best_epoch][m]
                        for x in ["hits@1", "hits@3", "hits@10", "mrr"]:
                            if x in perf[i][best_epoch]:
                                bstats[f"best/{s}_{x}"] = perf[i][best_epoch][x]
                    run.log(bstats, step=cur_epoch)
                    run.summary["full_epoch_time_avg"] = np.mean(full_epoch_times)
                    run.summary["full_epoch_time_sum"] = np.sum(full_epoch_times)
            logging.info(
                f"Current run: {cfg.run_dir}\n"
                f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                f"(avg {np.mean(full_epoch_times):.1f}s) | "
                f"Best so far: epoch {best_epoch}\t"
                f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}\t"
            )
            if hasattr(model, "trf_layers"):
                # Log SAN's gamma parameter values if they are trainable.
                for li, gtl in enumerate(model.trf_layers):
                    if (
                        torch.is_tensor(gtl.attention.gamma)
                        and gtl.attention.gamma.requires_grad
                    ):
                        logging.info(
                            f"    {gtl.__class__.__name__} {li}: "
                            f"gamma={gtl.attention.gamma.item()}"
                        )
            # Save the best model for this epoch
            if cur_epoch == best_epoch:
                best_model_path = os.path.join(
                    cfg.run_dir,
                    f"{cfg.model.type}_{cfg.dataset.name}_l{cfg.gnn.layers_mp}_best.pt",
                )
                torch.save(model.state_dict(), best_model_path)
                logging.info(
                    f"Best model saved at epoch {cur_epoch} to {best_model_path}"
                )
    logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")

    # data = loaders[0]
    # deg = degree(data.edge_index[0], num_nodes=data.x.size(0))
    # out, label = model(data)
    # pred = F.log_softmax(out, dim=1)
    # err = -pred[range(label.size(0)), label]

    # err_by_deg = torch.zeros(int(deg.max()) + 1, device=deg.device)
    # count_by_deg = torch.zeros(int(deg.max()) + 1, device=deg.device)

    # scatter_mean(err[data.test_mask], deg[data.test_mask].long(), out=err_by_deg)
    # scatter_sum(torch.ones_like(data.y)[data.test_mask].float(), deg[data.test_mask].long(), out=count_by_deg)

    # loss_by_deg = err_by_deg[count_by_deg > 0].tolist()
    #        pred = pred.argmax(dim=-1)
    #        err = (pred != data.y).float()

    # torch.save(model.state_dict(), os.path.join(cfg.run_dir, "model.pt"))

    for logger in loggers:
        logger.close()
    if cfg.train.ckpt_clean:
        clean_ckpt()
    # close wandb
    if cfg.wandb.use:
        run.finish()
        run = None

    logging.info("Task done, results saved in {}".format(cfg.run_dir))


register_train("custom", custom_train)
