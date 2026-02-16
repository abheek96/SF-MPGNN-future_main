import logging
import time
import statistics
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import stats
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.metrics import r2_score
from torch_geometric.graphgym import get_current_gpu_usage
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.logger import infer_task, Logger
from torch_geometric.graphgym.utils.io import dict_to_json, dict_to_tb
from torchmetrics.functional import auroc
import torch.nn.functional as F

import graphgps.metrics_ogb as metrics_ogb
from graphgps.metric_wrapper import MetricWrapper

from typing import Optional
from torch_geometric.utils import degree
from torch_geometric.graphgym.loss import compute_loss

torchmetrics_task_type = { 
    'classification_multi': 'multiclass',
    'classification_binary': 'binary',
    'classification_multilabel': 'multilabel'
}

class CustomLogger(Logger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Whether to run comparison tests of alternative score implementations.
        self.test_scores = False
        self.deg_masks = []

    # basic properties
    def basic(self):
        stats = {
            "loss": round(self._loss / self._size_current, max(8, cfg.round)),
            "lr": round(self._lr, max(8, cfg.round)),
            "params": self._params,
            "time_iter": round(self.time_iter(), cfg.round),
        }
        gpu_memory = get_current_gpu_usage()
        if gpu_memory > 0:
            stats["gpu_memory"] = gpu_memory
        return stats

        
    def _get_acc_stats(self, degs_split):
        acc_by_deg = {}

        labels = self._true[-1].numpy()
        output = F.softmax(self._pred[-1], dim=1)
        output = torch.argmax(output, dim=1).numpy()

        for i in degs_split.unique():
            deg_idx = torch.where(degs_split == i)[0].cpu()
            acc_by_deg[int(i.item())] = (output[deg_idx] == labels[deg_idx]).mean().item()
        
        g_mean = np.mean(list(acc_by_deg.values())).item()
        bias = np.var(list(acc_by_deg.values())).item()
        
        return g_mean, bias
    

    def _get_loss_stats(self, degs_split):
        loss_by_deg = {}
        for i in degs_split.unique():
            deg_idx = torch.where(degs_split == i)[0].cpu()
            loss_by_deg[int(i.item())] = compute_loss(self._pred[-1][deg_idx], self._true[-1][deg_idx])[0].item()
        mean_loss_deg = [loss for loss in loss_by_deg.values()]
        
        return mean_loss_deg, np.var(mean_loss_deg).item()
        

    def compute_deg(self, data):
        if cfg.model.type in ["drew_gcn"]:
            A = lambda k: data.edge_index[:, data.edge_attr == k]
            deg = degree(A(1)[1], num_nodes=data.x.size(0))
        else:
            deg = degree(data.edge_index[1], num_nodes=data.x.size(0))
        return deg

    #TODO: add support for handling shuffled/random nodes
    def deg_stats(self, data, stage):
        if stage == "train":
            data.node_label_mask = data.cc_train_mask
        elif stage == "val":
            data.node_label_mask = data.cc_val_mask
        else:
            data.node_label_mask = data.cc_test_mask

        data.node_label_index = torch.where(data.node_label_mask)[0]
        deg = self.compute_deg(data)
        degs_split = deg[data.node_label_index]
        
        mean_loss, bias_loss = self._get_loss_stats(degs_split)
        gmean_acc, bias_acc = self._get_acc_stats(degs_split)

        self._res_deg_stats = {
            "mean_loss_deg": mean_loss,
            "bias_loss_deg": bias_loss,
            "gmean_acc": gmean_acc,
            "bias_acc": bias_acc,
        }

    def evaluate_fairness(self, pred, data, groups):
        
        def fair_metric(ptile):
            groups = np.copy(data_groups)
            # groups = -1

            # mask 2 groups
            idx_s0 = np.where(data_groups <= ptile[1])[0]
            idx_s1 = np.where(data_groups > ptile[1])[0]

            SP = []
            EO = []

            for i in range(data.y.max()+1):
                # SP
                p_i0 = np.where(pred[idx_s0] == i)[0]
                p_i1 = np.where(pred[idx_s1] == i)[0]

                sp = abs((p_i0.shape[0]/idx_s0.shape[0]) - (p_i1.shape[0]/idx_s1.shape[0]))
                SP.append(sp)

                # EO
                p_y0 = np.where(labels[idx_s0] == i)[0]
                p_y1 = np.where(labels[idx_s1] == i)[0]

                temp0 = pred[idx_s0]
                temp1 = pred[idx_s1]

                p_iy0 = np.where(temp0[p_y0] == i)[0]
                p_iy1 = np.where(temp1[p_y1] == i)[0]

                if p_y0.shape[0] == 0 or p_y1.shape[0] == 0:
                    eo = 0
                else:
                    eo = abs((p_iy0.shape[0]/p_y0.shape[0]) - (p_iy1.shape[0]/p_y1.shape[0]))
                EO.append(eo)

                #print(p_iy0.shape, p_y0.shape)
                #print(p_iy1.shape, p_y1.shape)

            '''
            degree = data.degree[data.idx_test].cpu().detach().numpy()
            mean_degree = np.mean(degree)
            #K = mean_degree * self.k
            R = np.where(degree < mean_degree, 0, 1)

            acc_idx_s0 = np.where(R == 0)[0]
            acc_idx_s1 = np.where(R == 1)[0]
            '''
            #group accuracy
            head_acc = accuracy_score(labels[idx_s0], pred[idx_s0])
            head_macf = f1_score(labels[idx_s0], pred[idx_s0], average='macro')

            tail_acc = accuracy_score(labels[idx_s1], pred[idx_s1])
            tail_macf = f1_score(labels[idx_s1], pred[idx_s1], average='macro')

            return np.asarray(SP)*100, np.asarray(EO)*100, head_acc*100, tail_acc*100, head_macf*100, tail_macf*100
        
        idx_test = np.where(data.node_label_mask.cpu().numpy())[0]
        data_groups = groups[idx_test]
        
        pred = torch.argmax(pred, dim=1)
        labels = data.y[idx_test].cpu()
        np.set_printoptions(precision=3, suppress=True)

        # Equal group: 20, 30
        portion = [20] #30 
        output = []
    
        for por in portion:
            ptile = np.percentile(data_groups, [por, 100-por])
            sp, eo, h_acc, t_acc, h_macf, t_macf = fair_metric(ptile)

            logging.info('{:d} split: Mean SP={:.2f}, Mean EO={:.2f}' \
                .format(por, np.mean(sp), np.mean(eo)))
            logging.info('Head Acc: {:.4f}, Tail Acc: {:.4f}'.format(h_acc, t_acc))

            output = [np.mean(sp), np.mean(eo), h_acc, t_acc, h_macf, t_macf]

        self._fairness_stats = {
            "mean_sp": output[0],
            "mean_eo": output[1],
            "head_acc": output[2],
            "tail_acc": output[3],
            "head_macf": output[4],
            "tail_macf": output[5],
        }
        # return output

    # task properties
    def classification_binary(self):
        true = torch.cat(self._true).squeeze(-1)
        pred_score = torch.cat(self._pred)
        pred_int = self._get_pred_int(pred_score)

        if (
            true.shape[0] < 1e7
        ):  # AUROC computation for very large datasets is too slow.
            # TorchMetrics AUROC on GPU if available.
            auroc_score = auroc(
                pred_score.to(torch.device(cfg.device)),
                true.to(torch.device(cfg.device)),
                pos_label=1,
            )
            if self.test_scores:
                # SK-learn version.
                try:
                    r_a_score = roc_auc_score(
                        true.cpu().numpy(), pred_score.cpu().numpy()
                    )
                except ValueError:
                    r_a_score = 0.0
                assert np.isclose(float(auroc_score), r_a_score)
        else:
            auroc_score = 0.0

        reformat = lambda x: round(float(x), cfg.round)
        return {
            "accuracy": reformat(accuracy_score(true, pred_int)),
            "precision": reformat(precision_score(true, pred_int)),
            "recall": reformat(recall_score(true, pred_int)),
            "f1": reformat(f1_score(true, pred_int)),
            "auc": reformat(auroc_score),
        }

    def classification_multi(self, true, pred):
        true, pred_score = torch.cat(true), torch.cat(pred)
        pred_int = self._get_pred_int(pred_score)
        reformat = lambda x: round(float(x), cfg.round)

        res_all = {
                f"accuracy": reformat(accuracy_score(true, pred_int)),
                f"f1": reformat(
                    f1_score(true, pred_int, average="macro", zero_division=0)
                ),
            }
        
        if self._high_deg_mask is not None:
            res_high_deg = {
                f"accuracy-high_deg": reformat(accuracy_score(true[self._high_deg_mask], pred_int[self._high_deg_mask])),
                f"f1-high_deg": reformat(
                    f1_score(true[self._high_deg_mask], pred_int[self._high_deg_mask], average="macro", zero_division=0)
                ),}

            res_low_deg = {
                f"accuracy-low_deg": reformat(accuracy_score(true[self._low_deg_mask], pred_int[self._low_deg_mask])),
                f"f1-low_deg": reformat(
                    f1_score(true[self._low_deg_mask], pred_int[self._low_deg_mask], average="macro", zero_division=0)
                ),
            }
        else:
            res_high_deg = {}
            res_low_deg = {}

        res = {**res_all, **res_high_deg, **res_low_deg}

        if true.shape[0] < 1e7:
            # AUROC computation for very large datasets runs out of memory.
            # TorchMetrics AUROC on GPU is much faster than sklearn for large ds
            res_all["auc"] = reformat(
                auroc(
                    pred_score.to(torch.device(cfg.device)),
                    true.to(torch.device(cfg.device)).squeeze(),
                    task=torchmetrics_task_type[self.task_type],
                    num_classes=pred_score.shape[1],
                    average="macro",
                )
            )

            if self.test_scores:
                # SK-learn version.
                sk_auc = reformat(
                    roc_auc_score(true, pred.exp(), average="macro", multi_class="ovr")
                )
                assert np.isclose(sk_auc, res_all["auc"])

        return res

    def classification_multilabel(self):
        true, pred_score = torch.cat(self._true), torch.cat(self._pred)
        reformat = lambda x: round(float(x), cfg.round)

        # Send to GPU to speed up TorchMetrics if possible.
        true = true.to(torch.device(cfg.device))
        pred_score = pred_score.to(torch.device(cfg.device))
        acc = MetricWrapper(metric='accuracy',
                            target_nan_mask='ignore-mean-label',
                            threshold=0.,
                            cast_to_int=True)
        ap = MetricWrapper(metric='averageprecision',
                           target_nan_mask='ignore-mean-label',
                           pos_label=1,
                           cast_to_int=True)
        auroc = MetricWrapper(metric='auroc',
                              target_nan_mask='ignore-mean-label',
                              pos_label=1,
                              cast_to_int=True)
        results = {
            "accuracy": reformat(acc(pred_score, true)),
            "ap": reformat(ap(pred_score, true)),
            "auc": reformat(auroc(pred_score, true)),
        }

        if self.test_scores:
            # Compute metric by OGB Evaluator methods.
            true = true.cpu().numpy()
            pred_score = pred_score.cpu().numpy()
            ogb = {
                "accuracy": reformat(
                    metrics_ogb.eval_acc(true, (pred_score > 0.0).astype(int))["acc"]
                ),
                "ap": reformat(metrics_ogb.eval_ap(true, pred_score)["ap"]),
                "auc": reformat(metrics_ogb.eval_rocauc(true, pred_score)["rocauc"]),
            }
            assert np.isclose(ogb["accuracy"], results["accuracy"])
            assert np.isclose(ogb["ap"], results["ap"])
            assert np.isclose(ogb["auc"], results["auc"])

        return results

    def subtoken_prediction(self):
        from ogb.graphproppred import Evaluator

        evaluator = Evaluator("ogbg-code2")

        seq_ref_list = []
        seq_pred_list = []
        for seq_pred, seq_ref in zip(self._pred, self._true):
            seq_ref_list.extend(seq_ref)
            seq_pred_list.extend(seq_pred)

        input_dict = {"seq_ref": seq_ref_list, "seq_pred": seq_pred_list}
        result = evaluator.eval(input_dict)
        result["f1"] = result["F1"]
        del result["F1"]
        return result

    def regression(self):
        true, pred = torch.cat(self._true), torch.cat(self._pred)
        reformat = lambda x: round(float(x), cfg.round)
        out = {
            "mae": reformat(mean_absolute_error(true, pred)),
            "r2": reformat(r2_score(true, pred, multioutput="uniform_average")),
            "spearmanr": reformat(
                eval_spearmanr(true.numpy(), pred.numpy())["spearmanr"]
            ),
            "mse": reformat(mean_squared_error(true, pred)),
            "rmse": reformat(mean_squared_error(true, pred, squared=False)),
        }
        mae_per_task = mean_absolute_error(true, pred, multioutput="raw_values").round(
            decimals=cfg.round
        )
        if not cfg.dataset.regression_targets:
            for i, mae in enumerate(mae_per_task):
                out[f"mae_task_%02d" % i] = float(mae)
        else:
            for i, mae in enumerate(mae_per_task):
                out["%02d_%s_mae" % (i, cfg.dataset.regression_targets[i])] = float(mae)
        return out

    def update_stats(
        self,
        true,
        pred,
        loss,
        lr,
        time_used,
        params,
        deg_masks:Optional[tuple] = None,
        dataset_name=None,
        **kwargs,
    ):
        if dataset_name == "ogbg-code2":
            assert true["y_arr"].shape[1] == len(pred)  # max_seq_len (5)
            assert true["y_arr"].shape[0] == pred[0].shape[0]  # batch size
            batch_size = true["y_arr"].shape[0]

            # Decode the predicted sequence tokens, so we don't need to store
            # the logits that take significant memory.
            from graphgps.loader.ogbg_code2_utils import idx2vocab, decode_arr_to_seq

            arr_to_seq = lambda arr: decode_arr_to_seq(arr, idx2vocab)
            mat = []
            for i in range(len(pred)):
                mat.append(torch.argmax(pred[i].detach(), dim=1).view(-1, 1))
            mat = torch.cat(mat, dim=1)
            seq_pred = [arr_to_seq(arr) for arr in mat]
            seq_ref = [true["y"][i] for i in range(len(true["y"]))]
            pred = seq_pred
            true = seq_ref
        else:
            assert true.shape[0] == pred.shape[0]
            batch_size = true.shape[0]
        self._iter += 1
        self._true.append(true)
        self._pred.append(pred)
        self._size_current += batch_size
        self._loss += loss * batch_size
        self._lr = lr
        self._params = params
        self._time_used += time_used
        self._time_total += time_used

        if deg_masks is not None:
            self._high_deg_mask = deg_masks[0]
            self._low_deg_mask = deg_masks[1]
        else:
            self._high_deg_mask = None
            self._low_deg_mask = None

        for key, val in kwargs.items():
            if key not in self._custom_stats:
                self._custom_stats[key] = val * batch_size
            else:
                self._custom_stats[key] += val * batch_size


    def write_epoch(self, cur_epoch):
        start_time = time.perf_counter()
        basic_stats = self.basic()
        # self._true, self._pred = torch.cat(self._true), torch.cat(self._pred)
        if self.task_type == "regression":
            task_stats = self.regression()
        elif self.task_type == "classification_binary":
            task_stats = self.classification_binary()
        elif self.task_type == "classification_multi":
            task_stats = self.classification_multi(true=self._true, pred=self._pred)
            # fair_stats = self._fairness_stats
        elif self.task_type == "classification_multilabel":
            task_stats = self.classification_multilabel()
        elif self.task_type == "subtoken_prediction":
            task_stats = self.subtoken_prediction()
        else:
            raise ValueError("Task has to be regression or classification")
 

        epoch_stats = {
            "epoch": cur_epoch,
            "time_epoch": round(self._time_used, cfg.round),
        }
        eta_stats = {
            "eta": round(self.eta(cur_epoch), cfg.round),
            "eta_hours": round(self.eta(cur_epoch) / 3600, cfg.round),
        }
        custom_stats = self.custom()

        if self.name == "train":
            stats = {
                **epoch_stats,
                **eta_stats,
                **basic_stats,
                **task_stats,
                **custom_stats,
            }
        else:
            stats = {
                **epoch_stats,
                **basic_stats,
                **task_stats,
                **custom_stats,
            }
        # print
        logging.info("{}: {}".format(self.name, stats))
        # json
        dict_to_json(stats, "{}/stats.json".format(self.out_dir))
        # tensorboard
        if cfg.tensorboard_each_run:
            dict_to_tb(stats, self.tb_writer, cur_epoch)
        self.reset()
        if cur_epoch < 3:
            logging.info(
                f"...computing epoch stats took: "
                f"{time.perf_counter() - start_time:.2f}s"
            )
        return stats


def create_logger():
    """
    Create logger for the experiment

    Returns: List of logger objects

    """
    loggers = []
    names = ["train", "val", "test"]
    for i, dataset in enumerate(range(cfg.share.num_splits)):
        loggers.append(CustomLogger(name=names[i], task_type=infer_task()))
    return loggers


def eval_spearmanr(y_true, y_pred):
    """Compute Spearman Rho averaged across tasks."""
    res_list = []

    if y_true.ndim == 1:
        res_list.append(stats.spearmanr(y_true, y_pred)[0])
    else:
        for i in range(y_true.shape[1]):
            # ignore nan values
            is_labeled = ~np.isnan(y_true[:, i])
            res_list.append(
                stats.spearmanr(y_true[is_labeled, i], y_pred[is_labeled, i])[0]
            )

    return {"spearmanr": sum(res_list) / len(res_list)}
