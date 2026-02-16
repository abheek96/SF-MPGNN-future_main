import datetime
import os
import torch
import logging
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

import torch.nn.functional as F
from torch_geometric.utils import degree, to_networkx
from torch_geometric.graphgym.loader import index2mask

import graphgps  # noqa, register custom modules

from torch_geometric.graphgym.cmd_args import parse_args
from torch_geometric.graphgym.config import (cfg, dump_cfg,
                                             set_cfg, load_cfg,
                                             makedirs_rm_exist)
from torch_geometric.graphgym.loader import create_loader, load_dataset
from torch_geometric.graphgym.logger import set_printing
try:
    from torch_geometric.graphgym.optim import create_optimizer, \
        create_scheduler, OptimizerConfig, SchedulerConfig
except:
    from torch_geometric.graphgym.optimizer import create_optimizer, \
        create_scheduler, OptimizerConfig, SchedulerConfig
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.train import train
from torch_geometric.graphgym.utils.agg_runs import agg_runs
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_geometric.graphgym.utils.device import auto_select_device
from torch_geometric.graphgym.register import train_dict
from torch_geometric import seed_everything
from graphgps.drew_utils import custom_set_out_dir
from param_calcs import set_d_fixed_params

from graphgps.finetuning import load_pretrained_model_cfg, \
    init_model_from_pretrained
from graphgps.logger import create_logger
import seaborn as sns

# import warnings
# warnings.filterwarnings("ignore", message="Can't initialize NVML")

def new_optimizer_config(cfg):
    return OptimizerConfig(optimizer=cfg.optim.optimizer,
                           base_lr=cfg.optim.base_lr,
                           weight_decay=cfg.optim.weight_decay,
                           momentum=cfg.optim.momentum)


def new_scheduler_config(cfg):
    return SchedulerConfig(scheduler=cfg.optim.scheduler,
                           steps=cfg.optim.steps, lr_decay=cfg.optim.lr_decay,
                           max_epoch=cfg.optim.max_epoch)


def custom_set_run_dir(cfg, run_id):
    """Custom output directory naming for each experiment run.

    Args:
        cfg (CfgNode): Configuration node
        run_id (int): Main for-loop iter id (the random seed or dataset split)
    """
    cfg.run_dir = os.path.join(cfg.out_dir, str(run_id))
    # Make output directory
    if cfg.train.auto_resume:
        os.makedirs(cfg.run_dir, exist_ok=True)
    else:
        makedirs_rm_exist(cfg.run_dir)


def run_loop_settings():
    """Create main loop execution settings based on the current cfg.

    Configures the main execution loop to run in one of two modes:
    1. 'multi-seed' - Reproduces default behaviour of GraphGym when
        args.repeats controls how many times the experiment run is repeated.
        Each iteration is executed with a random seed set to an increment from
        the previous one, starting at initial cfg.seed.
    2. 'multi-split' - Executes the experiment run over multiple dataset splits,
        these can be multiple CV splits or multiple standard splits. The random
        seed is reset to the initial cfg.seed value for each run iteration.

    Returns:
        List of run IDs for each loop iteration
        List of rng seeds to loop over
        List of dataset split indices to loop over
    """
    if len(cfg.run_multiple_splits) == 0:
        # 'multi-seed' run mode
        num_iterations = args.repeat
        seeds = [cfg.seed + x for x in range(num_iterations)]
        split_indices = [cfg.dataset.split_index] * num_iterations
        run_ids = seeds
    else:
        # 'multi-split' run mode
        if args.repeat != 1:
            raise NotImplementedError("Running multiple repeats of multiple "
                                      "splits in one run is not supported.")
        num_iterations = len(cfg.run_multiple_splits)
        seeds = [cfg.seed] * num_iterations
        split_indices = cfg.run_multiple_splits
        run_ids = split_indices
    return run_ids, seeds, split_indices


def get_accuracy_deg(deg_split, pred_cc, true_cc):
    """Calculate accuracy for a given degree."""
    acc_deg = {}
    for d in deg_split.unique():
        deg_idx = torch.where((deg_split == d))[0].cpu()
        # deg_idx = torch.where((deg == d) & dataset._data.cc_test_mask)[0].cpu()
        acc_deg.update({d.item():(pred_cc[deg_idx] == true_cc[deg_idx]).mean()})
    return acc_deg
   

def plot_accuracy_vs_degree(dataset, pred, true):
    data = dataset._data.to(device=cfg.device)

    # data.edge_index = data.edge_index[:, data.edge_attr == 1]
    deg = degree(data.edge_index[1], data.x.size(0), dtype=data.x.dtype)
    deg_split = deg[data.node_label_index]
    true_cc = true.cpu().numpy()
    pred = F.softmax(pred, dim=1)
    pred_cc = torch.argmax(pred, dim=1).cpu().numpy()
    acc_deg = get_accuracy_deg(deg_split, pred_cc, true_cc)
    sorted_deg_acc = sorted(acc_deg.items())
    x = [k for k, v in sorted_deg_acc]
    y = [v.item() for k, v in sorted_deg_acc]

    # coefficients = np.polyfit(x, y, 1)  # Linear fit (degree 1)
    # slope, intercept = coefficients
    # regression_line = np.polyval(coefficients, x)
    # logging.info(f"[*] Accuracy vs Degree data points: {list(zip(x, y))}")
    
    sns.set(style="whitegrid", context="talk", palette="deep")
    plt.figure(figsize=(16, 9))
    plt.scatter(x, y, edgecolors='k', s=120, alpha=0.8)
    plt.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    if cfg.model.type in ['drew_gcn']:
        model_name = 'Rewired GCN'
    elif cfg.model.type in ['gcn']:
        model_name = 'GCN'
    else:
        model_name = cfg.model.type
        
    if cfg.dataset.split_type == 'public':
        split_name = 'public-split'
    else:
        split_name = 'random-split'        

        
    if cfg.gnn.residual:
        plt.title(f'{model_name} - ({cfg.gnn.layers_mp} hops) with residual on {cfg.dataset.name}\nAccuracy vs Degree', fontsize=20, pad=20)
    else:
        plt.title(f'{model_name} - ({cfg.gnn.layers_mp} hops) on {cfg.dataset.name}\nAccuracy vs Degree ({split_name})', fontsize=20, pad=20)
    plt.xlabel('Degree', fontsize=18, labelpad=12)
    plt.ylabel('Accuracy', fontsize=18, labelpad=12)
    # plt.legend(loc='center right', fontsize=16, frameon=True)
    plt.tight_layout()

    if cfg.dataset.use_cc:
        filename = f"acc_vs_deg-{cfg.model.type}_hops-{cfg.gnn.layers_mp}_{cfg.dataset.name}_CC_RUNID-{seed}-{split_name}.png"
    else:
        filename = f"acc_vs_deg-{cfg.model.type}_low{(cfg.dataset.threshold)}_{cfg.gnn.layers_mp}_{cfg.dataset.name}_RUNID-{seed}.png"
    save_path = os.path.join(cfg.out_dir, filename)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

    return x, y

def plot_labelwise_accuracy(dataset, save_path=None):
    """Plot label-wise accuracy of the model on the test data as a scatter plot."""
    data = dataset._data.to(device=cfg.device)
    breakpoint()
    # Load the best model checkpoint before plotting
    best_model_path = os.path.join(cfg.run_dir, f"{cfg.model.type}_{cfg.dataset.name}_l{cfg.gnn.layers_mp}_best.pt")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=cfg.device))
        model.eval()
        logging.info(f"[*] Loaded best model from {best_model_path}")
    else:
        logging.warning(f"[W] Best model checkpoint not found at {best_model_path}, using current model weights.")
    if cfg.dataset.use_cc:
        data.node_label_index = data.cc_test_mask
    else:
        data.node_label_index = data.test_mask
    model.eval()
    with torch.no_grad():
        if cfg.nu != 0:
            pred, true = model(data)
            pred = F.softmax(pred, dim=1)
            pred_labels = torch.argmax(pred, dim=1).to('cpu')
        else:
            data.edge_index = data.edge_index[:, data.edge_attr == 1]
            pred, true = model(data)
            pred_labels = torch.argmax(pred, dim=1).to('cpu')
    labels = data.y[data.node_label_index].cpu()
    unique_labels = torch.unique(labels)
    accs = []
    label_ids = []
    for label in unique_labels:
        idx = (labels == label)
        if idx.sum() > 0:
            acc = (pred_labels[idx] == labels[idx]).float().mean().item()
            accs.append(acc)
            label_ids.append(label.item())
    plt.figure(figsize=(max(6, 0.8*len(label_ids)), 6))
    plt.scatter(label_ids, accs, s=120, c='tab:blue', edgecolors='k', alpha=0.85)
    plt.plot(label_ids, accs, linestyle='--', color='tab:blue', alpha=0.5)
    plt.xlabel('Class Label', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.ylim(0, 1)
    plt.xticks(label_ids, [str(l) for l in label_ids], fontsize=12)
    plt.yticks(fontsize=12)
    plt.title('Label-wise Accuracy on Test Data', fontsize=16, pad=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_path is None:
        save_path = f"figures/labelwise_accuracy_{cfg.model.type}_{cfg.dataset.name}_test_scatter.png"
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_accuracy_vs_labelled_distance(dataset, pred, true):
    """Plot accuracy vs. labelled distance as a boxplot."""
    data = dataset._data.to(device=cfg.device)
    
    idx_test = torch.where(data.cc_test_mask)[0]
    map_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(idx_test.tolist())}

    true_cc = true.cpu().numpy()
    pred = F.softmax(pred, dim=1)
    pred_cc = torch.argmax(pred, dim=1).cpu().numpy()
    
    # breakpoint()
    labels = data.y[data.node_label_index].cpu()
    
    accs_lbl = {}

    for i, delta in enumerate(set(data.crt_dist.values())):
        idx_nodes = torch.tensor([k for k, v in data.crt_dist.items() if v == delta], device=cfg.device)
        idx_nodes_split = torch.tensor([map_idx[k.item()] for k in idx_nodes if k.item() in map_idx], device=cfg.device) # map it back to only test nodes in cc 
        

        pred_idx = pred[idx_nodes_split]
        true_idx = true[idx_nodes_split]
        pred_idx = F.softmax(pred_idx, dim=1)
        pred_labels = torch.argmax(pred_idx, dim=1).to('cpu')
        labels = true_idx.cpu()

        accs_lbl.update({delta: (pred_labels == labels).float().mean().item()})
        

    # Plot labelled distance vs accuracy
    plt.figure(figsize=(10, 6))
    lbl_vals = sorted(accs_lbl.keys())
    lbl_accs = [accs_lbl[l] for l in lbl_vals]
    plt.scatter(lbl_vals, lbl_accs, s=100, edgecolors='k', alpha=0.7)
    plt.xlabel('Labelled Distance', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.title('Accuracy vs Labelled Distance', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(cfg.out_dir, 'acc_vs_labelled_distance.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    return accs_lbl


def acc_drop_vs_amp_dmp(dataset, pred, true):
    """Plot accuracy drop vs AMP/DMP coefficients."""
    data = dataset._data.to(device=cfg.device)

    idx_test = torch.where(data.cc_test_mask)[0]
    # breakpoint()
    map_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(idx_test.tolist())}
    deg = degree(
            data.edge_index[1], data.x.size(0), dtype=data.x.dtype
        )
    deg_split = deg[data.node_label_index]
    idx_high_deg = torch.where(deg_split > cfg.dataset.threshold)[0]
    idx_low_deg = torch.where(deg_split <= cfg.dataset.threshold)[0]
    # idx_high_deg = torch.where((deg_split > cfg.dataset.threshold) & torch.isin(idx_test, torch.arange(data.num_nodes, device='cuda:1')))[0]
    # idx_low_deg = torch.where((deg_split <= cfg.dataset.threshold) & torch.isin(idx_test, torch.arange(data.num_nodes, device='cuda:1')))[0]

    amp_coeff = set(data.dict_amp.values())
    
    accs_amp = {}
    # acc_low_deg_amp = {}
    # acc_high_deg_amp = {}

    
    for i, alpha in enumerate(amp_coeff):
        idx_nodes = torch.tensor([k for k, v in data.dict_amp.items() if v == alpha], device='cuda:1')
        idx_nodes_split = torch.tensor([map_idx[k.item()] for k in idx_nodes if k.item() in map_idx], device='cuda:1') # map it back to only test nodes in cc
        if idx_nodes_split.numel() == 0:
            continue
        
        # low_deg_alpha = torch.isin(idx_nodes_split, idx_low_deg)
        # low_deg_nodes = idx_nodes_split[low_deg_alpha]

        # breakpoint()
        # high_deg_alpha = torch.isin(idx_nodes_split, idx_high_deg)
        # high_deg_nodes = idx_nodes_split[high_deg_alpha]

        # pred_high_deg = pred[high_deg_nodes]
        # true_high_deg = true[high_deg_nodes]
        # pred_high_deg = F.softmax(pred_high_deg, dim=1)
        # pred_labels_high_deg = torch.argmax(pred_high_deg, dim=1).to('cpu')
        # labels_high_deg = true_high_deg.cpu()
        # acc_high_deg_amp.update({alpha: (pred_labels_high_deg == labels_high_deg).float().mean().item()})
        
        # pred_low_deg = pred[low_deg_nodes]
        # true_low_deg = true[low_deg_nodes]
        # pred_low_deg = F.softmax(pred_low_deg, dim=1)
        # pred_labels_low_deg = torch.argmax(pred_low_deg, dim=1).to('cpu')
        # labels_low_deg = true_low_deg.cpu()
        # acc_low_deg_amp.update({alpha: (pred_labels_low_deg == labels_low_deg).float().mean().item()})
    
        pred_idx = pred[idx_nodes_split]
        true_idx = true[idx_nodes_split]
        pred_idx = F.softmax(pred_idx, dim=1)
        pred_labels = torch.argmax(pred_idx, dim=1).to('cpu')
        labels = true_idx.cpu()
        accs_amp.update({alpha: (pred_labels == labels).float().mean().item()})
        # breakpoint()

    accs_dmp = {}
    # acc_low_deg_dmp = {}
    # acc_high_deg_dmp = {}
    
    for i, delta in enumerate(set(data.dict_dmp.values())):
        idx_nodes = torch.tensor([k for k, v in data.dict_dmp.items() if v == delta], device='cuda:1')
        idx_nodes_split = torch.tensor([map_idx[k.item()] for k in idx_nodes if k.item() in map_idx], device='cuda:1') # map it back to only test nodes in cc

        if idx_nodes_split.numel() == 0:
            continue

        # low_deg_dmp = torch.isin(idx_nodes_split, idx_low_deg)
        # low_deg_nodes = idx_nodes_split[low_deg_dmp]
        
        # high_deg_dmp = torch.isin(idx_nodes_split, idx_high_deg)
        # high_deg_nodes = idx_nodes_split[high_deg_dmp]

        # pred_high_deg = pred[high_deg_nodes]
        # true_high_deg = true[high_deg_nodes]
        # pred_high_deg = F.softmax(pred_high_deg, dim=1)
        # pred_labels_high_deg = torch.argmax(pred_high_deg, dim=1).to('cpu')
        # labels_high_deg = true_high_deg.cpu()
        # acc_high_deg_dmp.update({delta: (pred_labels_high_deg == labels_high_deg).float().mean().item()})
        
        # pred_low_deg = pred[low_deg_nodes]
        # true_low_deg = true[low_deg_nodes]
        # pred_low_deg = F.softmax(pred_low_deg, dim=1)
        # pred_labels_low_deg = torch.argmax(pred_low_deg, dim=1).to('cpu')
        # labels_low_deg = true_low_deg.cpu()
        # acc_low_deg_dmp.update({delta: (pred_labels_low_deg == labels_low_deg).float().mean().item()})
        pred_idx = pred[idx_nodes_split]
        true_idx = true[idx_nodes_split]
        pred_idx = F.softmax(pred_idx, dim=1)
        pred_labels = torch.argmax(pred_idx, dim=1).to('cpu')
        labels = true_idx.cpu()
        accs_dmp.update({delta: (pred_labels == labels).float().mean().item()})

    # Plot AMP coefficients vs accuracy
    plt.figure(figsize=(10, 6))
    amp_vals = sorted(accs_amp.keys())
    amp_accs = [accs_amp[a] for a in amp_vals]
    plt.scatter(amp_vals, amp_accs, s=100, edgecolors='k', alpha=0.7)
    plt.xlabel('AMP Values', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.title('Accuracy vs AMP Coefficient', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    amp_save_path = os.path.join(cfg.out_dir, 'acc_vs_amp.png')
    plt.savefig(amp_save_path, dpi=200, bbox_inches='tight')
    plt.close()

    # Plot DMP coefficients vs accuracy
    plt.figure(figsize=(10, 6))
    dmp_vals = sorted(accs_dmp.keys())
    dmp_accs = [accs_dmp[d] for d in dmp_vals]
    plt.scatter(dmp_vals, dmp_accs, s=100, edgecolors='k', alpha=0.7)
    plt.xlabel('DMP Values', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.title('Accuracy vs DMP Coefficient', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    dmp_save_path = os.path.join(cfg.out_dir, 'acc_vs_dmp.png')
    plt.savefig(dmp_save_path, dpi=200, bbox_inches='tight')
    plt.close()
    # breakpoint()
    
    return accs_amp, accs_dmp
    
def plot_accuracy_vs_totoro(dataset, pred, true):
    data = dataset._data.to(device=cfg.device)

    totoro_vals = list(data.nghbr_totoro.values())
    totoro_vals = torch.tensor(totoro_vals, device=cfg.device)

    breakpoint()
    idx_totoro = torch.where(totoro_vals != -1)[0]
    hist, bins = np.histogram(sorted(list(totoro_vals[idx_totoro].cpu())), bins='auto')

    idx_test = torch.where(data.cc_test_mask)[0]
    map_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(idx_test.tolist())}
    breakpoint()
    # Get node indices for each bin
    node_indices_per_bin = {}
    for i in range(len(bins) - 1):
        bin_mask = (np.array(list(totoro_vals.cpu())) >= bins[i]) & (np.array(list(totoro_vals.cpu())) < bins[i + 1])
        node_indices_per_bin[f"bin_{i}"] = np.array([k for k, mask in zip(data.nghbr_totoro.keys(), bin_mask) if mask])
        # keys = node_indices_per_bin[f"bin_{i}"]
        # node_vals = [data.nghbr_totoro[k.item()] for k in keys]

    acc_totoro = {}
    for i in range(len(bins) - 1):
        breakpoint()
        keys = node_indices_per_bin[f"bin_{i}"]
        idx_nodes = torch.tensor([k for k in keys], device=cfg.device)
        idx_nodes_split = torch.tensor([map_idx[k.item()] for k in idx_nodes if k.item() in map_idx], device=cfg.device) # map it back to only test nodes in cc 
        if idx_nodes_split.numel() == 0:
            continue
        pred_idx = pred[idx_nodes_split]
        true_idx = true[idx_nodes_split]
        pred_idx = F.softmax(pred_idx, dim=1)
        pred_labels = torch.argmax(pred_idx, dim=1).to('cpu')
        labels = true_idx.cpu()
        bin_center = (bins[i] + bins[i + 1]) / 2
        acc_totoro.update({bin_center.item(): (pred_labels == labels).float().mean().item()})
    

    plt.figure(figsize=(10, 6))
    plt.hist(sorted(list(totoro_vals)), bins=bins, edgecolor='black', alpha=0.7)
    plt.xlabel('Totoro Values', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    plt.title('Distribution of Neighbour Totoro Values', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    totoro_save_path = os.path.join(cfg.out_dir, 'totoro_distribution.png')
    plt.savefig(totoro_save_path, dpi=200, bbox_inches='tight')
    plt.close()


    breakpoint()


if __name__ == '__main__':
    # Load cmd line args
    args = parse_args()
    # Load config file
    set_cfg(cfg)
    cfg.set_new_allowed(True) # HINT: Has to be set after set_cfg 
    cfg.run_dir = cfg.out_dir # prevents error when loading config.yaml file generated from run
    load_cfg(cfg, args)
    set_d_fixed_params(cfg)
    custom_set_out_dir(cfg, args.cfg_file, cfg.name_tag)
    dump_cfg(cfg)
    # Set Pytorch environment
    torch.set_num_threads(cfg.num_threads)

    acc_deg_all_runs = {}
    acc_amp_all_runs = {}
    acc_dmp_all_runs = {}
    acc_lbl_all_runs = {}

    # Repeat for multiple experiment runs
    for run_id, seed, split_index in zip(*run_loop_settings()):
        # Set configurations for each run
        custom_set_run_dir(cfg, run_id)
        set_printing()
        cfg.dataset.split_index = split_index
        cfg.seed = seed
        cfg.run_id = run_id
        # auto_select_device() #TODO: fix driver mismatch 
        
        if cfg.train.finetune:
            cfg = load_pretrained_model_cfg(cfg)
        logging.info(f"[*] Run ID {run_id}: seed={cfg.seed}, "
                     f"split_index={cfg.dataset.split_index}")
        logging.info(f"    Starting now: {datetime.datetime.now()}")
        # Set machine learning pipeline
        
        # dataset  = load_dataset()
        loaders = create_loader()
        dataset = loaders[0].dataset
        loggers = create_logger()
        # breakpoint()
        seed_everything(cfg.seed)

        model = create_model()
        if "GraphGymModule" in (str(type(model))): #HACK: Avoid GraphGymModule from new graphgym version
            model = model.model
        # Load pretrained model if needed
        if cfg.train.finetune:
            model = init_model_from_pretrained(model, cfg.train.finetune,
                                               cfg.train.freeze_pretrained)
        optimizer = create_optimizer(model.parameters(),
                                     new_optimizer_config(cfg))
        scheduler = create_scheduler(optimizer, new_scheduler_config(cfg))
        # Print model info
        logging.info(model)
        logging.info(cfg)
        cfg.params = params_count(model)
        logging.info('Num parameters: {}'.format(cfg.params))
        # Start training
        if cfg.train.mode == 'standard':
            if cfg.wandb.use:
                logging.warning("[W] WandB logging is not supported with the "
                                "default train.mode, set it to `custom`")
            train(loggers, loaders, model, optimizer, scheduler)
        else:
            # train_dict[cfg.train.mode](loggers, loaders, model, optimizer,
            #                            scheduler)            
            train_dict[cfg.train.mode](loggers, dataset, model, optimizer,
                                       scheduler)
        
        # Load the best model checkpoint before plotting
        best_model_path = os.path.join(cfg.run_dir, f"{cfg.model.type}_{cfg.dataset.name}_l{cfg.gnn.layers_mp}_best.pt")
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=cfg.device))
            model.eval()
            logging.info(f"[*] Loaded best model from {best_model_path}")
        else:
            logging.warning(f"[W] Best model checkpoint not found at {best_model_path}, using current model weights.")

        if cfg.dataset.use_cc:
            dataset._data.node_label_index = dataset._data.cc_test_mask
        else:
            dataset._data.node_label_index = dataset._data.test_mask
        pred, true = model(dataset._data.to(device=cfg.device))

        if cfg.plot_acc_vs_amp_dmp:
            logging.info(f"[*] Plotting accuracy vs AMP/DMP for {cfg.dataset.name}")    
            accs_amp, accs_dmp = acc_drop_vs_amp_dmp(dataset, pred, true)
            
            if run_id == 0:
                dict_init_amp = {k: [] for k, v in accs_amp.items()}
                dict_init_dmp = {k: [] for k, v in accs_dmp.items()}
                acc_amp_all_runs.update(dict_init_amp)
                acc_dmp_all_runs.update(dict_init_dmp)
                
            for k in acc_amp_all_runs.keys():
                acc_amp_all_runs[k].append(accs_amp[k])
            for k in acc_dmp_all_runs.keys():
                acc_dmp_all_runs[k].append(accs_dmp[k])
            
            def plot_acc_amp_dmp_box(acc_amp_all_runs, acc_dmp_all_runs, cfg, save_path=None):
                """Plot AMP and DMP accuracy boxplots side by side in a single figure."""
                amp_keys = sorted(acc_amp_all_runs.keys())
                amp_data = [acc_amp_all_runs[k] for k in amp_keys]
                dmp_keys = sorted(acc_dmp_all_runs.keys())
                dmp_data = [acc_dmp_all_runs[k] for k in dmp_keys]
                
                sns.set(style="whitegrid", context="talk", palette="deep")
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(16, 1.6 * max(len(amp_keys), len(dmp_keys))), 6))
                
                # Plot AMP boxplot
                bp1 = ax1.boxplot(amp_data, labels=[str(k) for k in amp_keys],
                                   patch_artist=True, widths=0.6,
                                   medianprops=dict(color='darkred', linewidth=2.5),
                                   boxprops=dict(linewidth=1.5),
                                   whiskerprops=dict(linewidth=1.5),
                                   capprops=dict(linewidth=1.5))
                for box in bp1['boxes']:
                    box.set(facecolor='lightblue', alpha=0.8, edgecolor='navy', linewidth=1.5)
                
                for i, k in enumerate(amp_keys):
                    y = amp_data[i]
                    x = np.random.normal(i + 1, 0.04, size=len(y))
                    ax1.scatter(x, y, alpha=0.5, s=50, color='navy', edgecolors='none')
                
                ax1.set_xlabel('AMP Coefficient', fontsize=13, fontweight='bold')
                ax1.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
                ax1.set_title(f'Accuracy vs AMP', fontsize=14, fontweight='bold')
                ax1.set_ylim(-0.05, 1.05)
                ax1.tick_params(axis='x', rotation=45, labelsize=10)
                ax1.tick_params(axis='y', labelsize=11)
                ax1.grid(axis='y', alpha=0.3, linestyle='--')
                
                # Plot DMP boxplot
                bp2 = ax2.boxplot(dmp_data, labels=[str(k) for k in dmp_keys],
                                   patch_artist=True, widths=0.6,
                                   medianprops=dict(color='darkred', linewidth=2.5),
                                   boxprops=dict(linewidth=1.5),
                                   whiskerprops=dict(linewidth=1.5),
                                   capprops=dict(linewidth=1.5))
                for box in bp2['boxes']:
                    box.set(facecolor='lightgreen', alpha=0.8, edgecolor='darkgreen', linewidth=1.5)
                
                for i, k in enumerate(dmp_keys):
                    y = dmp_data[i]
                    x = np.random.normal(i + 1, 0.04, size=len(y))
                    ax2.scatter(x, y, alpha=0.5, s=50, color='darkgreen', edgecolors='none')
                
                ax2.set_xlabel('DMP Coefficient', fontsize=13, fontweight='bold')
                ax2.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
                ax2.set_title(f'Accuracy vs DMP', fontsize=14, fontweight='bold')
                ax2.set_ylim(-0.05, 1.05)
                ax2.tick_params(axis='x', rotation=45, labelsize=10)
                ax2.tick_params(axis='y', labelsize=11)
                ax2.grid(axis='y', alpha=0.3, linestyle='--')
                
                if cfg.dataset.split_type == 'public':
                        split_name = 'public-split'
                else:
                        split_name = 'random-split'

                fig.suptitle(f'Accuracy vs AMP/DMP on {cfg.dataset.name} [{split_name}]', fontsize=16, fontweight='bold', y=1.00)
                plt.tight_layout()
                
                combined_path = os.path.join(cfg.out_dir, f'acc_vs_amp_dmp_{split_name}.png')
                plt.savefig(combined_path, dpi=200, bbox_inches='tight')
                plt.close()

        plot_accuracy_vs_totoro(dataset, pred, true)
        if cfg.plot_acc_vs_deg:
            logging.info(f"[*] Plotting accuracy vs degree for {cfg.dataset.name}")
            deg_vals, acc_vals = plot_accuracy_vs_degree(dataset, pred, true)
            
            if run_id == 0:
                dict_init = {k: [] for k in deg_vals}
                acc_deg_all_runs.update(dict_init)
            
            # acc_deg_all_runs = (deg_vals, acc_vals)
            for i, k in enumerate(acc_deg_all_runs.keys()):
                acc_deg_all_runs[k].append(acc_vals[i])
            
            def plot_acc_deg_box(acc_deg_all_runs, cfg, save_path=None):
            # Sort degrees numerically and collect lists of accuracies
                degrees = sorted(acc_deg_all_runs.keys())
                data = [acc_deg_all_runs[d] for d in degrees]

                sns.set(style="whitegrid", context="talk", palette="deep")
                plt.figure(figsize=(max(12, 0.8 * len(degrees)), 7))
                bp = plt.boxplot(data, labels=[str(d) for d in degrees],
                         patch_artist=True, widths=0.6,
                         medianprops=dict(color='darkred', linewidth=2.5),
                         boxprops=dict(linewidth=1.5),
                         whiskerprops=dict(linewidth=1.5),
                         capprops=dict(linewidth=1.5))
                # style boxes with better visibility
                for box in bp['boxes']:
                    box.set(facecolor='lightblue', alpha=0.75, edgecolor='navy', linewidth=1.5)

                # Add individual points with jitter for visibilityc
                for i, d in enumerate(degrees):
                    y = data[i]
                    x = np.random.normal(i + 1, 0.04, size=len(y))
                    plt.scatter(x, y, alpha=0.4, s=50, color='navy', edgecolors='none')

                plt.xlabel('Degree', fontsize=14, fontweight='bold')
                plt.ylabel('Accuracy', fontsize=14, fontweight='bold')
                layers = getattr(cfg.gnn, 'gnn_layers', getattr(cfg.gnn, 'layers_mp', '?'))
                if cfg.dataset.split_type == 'public':
                        split_name = 'public-split'
                else:
                        split_name = 'random-split'
                plt.title(f'Accuracy vs. Degree for GCN {cfg.gnn.layers_mp}-hops on {cfg.dataset.name} [{split_name}]', fontsize=16, fontweight='bold')
                plt.ylim(-0.05, 1.05)
                plt.xticks(rotation=45, fontsize=11)
                plt.yticks(fontsize=12)
                plt.grid(axis='y', alpha=0.3, linestyle='--')
                plt.tight_layout()
                if save_path is None:
                    save_path = os.path.join(cfg.run_dir, f'acc_vs_deg_box_gcn{layers}_{cfg.dataset.name}-{split_name}.png')
                plt.savefig(save_path, dpi=200, bbox_inches='tight')
                plt.close()
    
        if cfg.plot_acc_vs_labelled_distance:
            logging.info(f"[*] Plotting accuracy vs labelled distance for {cfg.dataset.name}")
            accs_lbl = plot_accuracy_vs_labelled_distance(dataset, pred, true)
            
            if run_id == 0:
                dict_init_lbl = {k: [] for k, v in accs_lbl.items()}
                acc_lbl_all_runs.update(dict_init_lbl)
            for k in acc_lbl_all_runs.keys():
                acc_lbl_all_runs[k].append(accs_lbl[k])

            def plot_acc_lbl_box(acc_lbl_all_runs, cfg, save_path=None):
                # Sort labelled distances numerically and collect lists of accuracies
                lbl_distances = sorted(acc_lbl_all_runs.keys())
                data = [acc_lbl_all_runs[d] for d in lbl_distances]

                sns.set(style="whitegrid", context="talk", palette="deep")
                plt.figure(figsize=(max(12, 0.8 * len(lbl_distances)), 7))
                bp = plt.boxplot(data, labels=[str(d) for d in lbl_distances],
                         patch_artist=True, widths=0.6,
                         medianprops=dict(color='darkred', linewidth=2.5),
                         boxprops=dict(linewidth=1.5),
                         whiskerprops=dict(linewidth=1.5),
                         capprops=dict(linewidth=1.5))
                # style boxes with better visibility
                for box in bp['boxes']:
                    box.set(facecolor='lightgreen', alpha=0.75, edgecolor='darkgreen', linewidth=1.5)

                # Add individual points with jitter for visibility
                for i, d in enumerate(lbl_distances):
                    y = data[i]
                    x = np.random.normal(i + 1, 0.04, size=len(y))
                    plt.scatter(x, y, alpha=0.4, s=50, color='darkgreen', edgecolors='none')

                plt.xlabel('Labelled Distance', fontsize=14, fontweight='bold')
                plt.ylabel('Accuracy', fontsize=14, fontweight='bold')
                layers = getattr(cfg.gnn, 'gnn_layers', getattr(cfg.gnn, 'layers_mp', '?'))
                if cfg.dataset.split_type == 'public':
                        split_name = 'public-split'
                else:
                        split_name = 'random-split'
                plt.title(f'Accuracy vs. Labelled Distance for GCN {cfg.gnn.layers_mp}-hops on {cfg.dataset.name} [{split_name}]', fontsize=16, fontweight='bold')
                plt.ylim(-0.05, 1.05)
                plt.xticks(rotation=45, fontsize=11)
                plt.yticks(fontsize=12)
                plt.grid(axis='y', alpha=0.3, linestyle='--')
                plt.tight_layout()
            
                if save_path is None:
                    save_path = os.path.join(cfg.out_dir, f'acc_vs_labelled_distance_box_gcn{layers}_{cfg.dataset.name}-{split_name}.png')
                plt.savefig(save_path, dpi=200, bbox_inches='tight')
                plt.close()
        # breakpoint()        
        if cfg.plot_labelwise_acc:
            logging.info(f"[*] Plotting label-wise accuracy for {cfg.dataset.name}")
            plot_labelwise_accuracy(dataset)

    # breakpoint()
    plot_acc_lbl_box(acc_lbl_all_runs, cfg)
    plot_acc_amp_dmp_box(acc_amp_all_runs, acc_dmp_all_runs, cfg)
    plot_acc_deg_box(acc_deg_all_runs, cfg)

    # Aggregate results from different seeds
    agg_runs(cfg.out_dir, cfg.metric_best)

    # When being launched in batch mode, mark a yaml as done
    if args.mark_done:
        os.rename(args.cfg_file, '{}_done'.format(args.cfg_file))
    logging.info(f"[*] All done: {datetime.datetime.now()}")
