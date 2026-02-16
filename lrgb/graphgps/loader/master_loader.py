import logging
import os
import os.path as osp
from os.path import join, exists
import time
from functools import partial
from itertools import chain

from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from scipy.stats import pearsonr, spearmanr

import math
import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch import Tensor
import torch.nn.functional as F
import torch_geometric.transforms as T
from numpy.random import default_rng
from ogb.graphproppred import PygGraphPropPredDataset
from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch_geometric.data import Data
from torch_geometric.utils import degree
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.utils import add_self_loops as add_self_loops_fn
from torch_geometric.datasets import (
    Planetoid,
    WikipediaNetwork,
)

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loader import load_pyg, load_ogb, set_dataset_attr, index2mask
try: 
    index2mask([0, 1], 3)
except AttributeError: 
    logging.warning("index2mask in new graphgym not backwards compatible")
    def index2mask(indices: list, size: int):
        mask = torch.zeros(size, dtype=torch.bool)
        mask[indices] = 1 
        return mask

from torch_geometric.graphgym.register import register_loader
from torch_geometric.utils.convert import to_networkx

from torch_scatter import scatter_add

from graphgps.loader.dataset.ring_transfer import RingTransferDataset
from graphgps.loader.split_generator import prepare_splits, set_dataset_splits
from graphgps.transform.posenc_stats import compute_posenc_stats
from graphgps.transform.transforms import (
    pre_transform_in_memory,
    typecast_x,
    concat_x_and_pos,
    clip_graphs_to_size,
)
from graphgps.drew_utils import get_edge_labels
from graphgps.make_k_hop_edges import make_k_hop_edges
from tqdm import tqdm
from torch_geometric.loader.neighbor_loader import NeighborLoader


 
def log_loaded_dataset(dataset, format, name):
    logging.info(f"[*] Loaded dataset '{name}' from '{format}':")
    logging.info(f"  {dataset.data}")
    logging.info(f"  undirected: {dataset[0].is_undirected()}")
    logging.info(f"  num graphs: {len(dataset)}")

    total_num_nodes = 0
    if hasattr(dataset.data, "num_nodes"):
        total_num_nodes = dataset.data.num_nodes
    elif hasattr(dataset.data, "x"):
        total_num_nodes = dataset.data.x.size(0)
    logging.info(f"  avg num_nodes/graph: " f"{total_num_nodes // len(dataset)}")
    logging.info(f"  num node features: {dataset.num_node_features}")
    logging.info(f"  num edge features: {dataset.num_edge_features}")
    if hasattr(dataset, "num_tasks"):
        logging.info(f"  num tasks: {dataset.num_tasks}")

    if hasattr(dataset.data, "y") and dataset.data.y is not None:
        if isinstance(dataset.data.y, list):
            # A special case for ogbg-code2 dataset.
            logging.info(f"  num classes: n/a")
        elif dataset.data.y.numel() == dataset.data.y.size(
            0
        ) and torch.is_floating_point(dataset.data.y):
            logging.info(f"  num classes: (appears to be a regression task)")
        else:
            logging.info(f"  num classes: {dataset.num_classes}")
    elif hasattr(dataset.data, "train_edge_label") or hasattr(
        dataset.data, "edge_label"
    ):
        # Edge/link prediction task.
        if hasattr(dataset.data, "train_edge_label"):
            labels = dataset.data.train_edge_label  # Transductive link task
        else:
            labels = dataset.data.edge_label  # Inductive link task
        if labels.numel() == labels.size(0) and torch.is_floating_point(labels):
            logging.info(f"  num edge classes: (probably a regression task)")
        else:
            logging.info(f"  num edge classes: {len(torch.unique(labels))}")

    ## Show distribution of graph sizes.
    # graph_sizes = [d.num_nodes if hasattr d, 'num_nodes') else d.x.shape[0]
    #                for d in dataset]
    # hist, bin_edges = np.histogram(np.array(graph_sizes), bins=10)
    # logging.info(f'   Graph size distribution:')
    # logging.info(f'     mean: {np.mean(graph_sizes)}')
    # for i, (start, end) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
    #     logging.info(
    #         f'     bin {i}: [{start:.2f}, {end:.2f}]: '
    #         f'{hist[i]} ({hist[i] / hist.sum() * 100:.2f}%)'
    #     )


def get_str_info(adj, hop):
        str_info = np.linalg.matrix_power(adj, hop)
        return np.sum(str_info, axis=1)     

def to_nx_graph(edge_index: Tensor, to_undirected: bool = False):
        
        if to_undirected:
            G = nx.Graph()
        else:
            G = nx.DiGraph()
        
        G.add_nodes_from(range(edge_index.unique().size(0)))

        for i, (u, v) in enumerate(edge_index.t().tolist()):
            if to_undirected and v > u:
                continue


            G.add_edge(u, v)

        return G

# def add_remaining_self_loops(self,
#     edge_index: Tensor, edge_attr: OptTensor = None,
#     fill_value: Union[float, Tensor, str] = None,
#     num_nodes: Optional[int] = None) -> Tuple[Tensor, OptTensor]:
#     """Adds self-loops to the given edge indices"""
    
#     loop_index = torch.arange(0, num_nodes, dtype=torch.long, device=edge_index.device)
    
#     mask = edge_index[0] != edge_index[1]
#     loop_index = loop_index.unsqueeze(0).repeat(2, 1)

#     if edge_attr is not None:
#         if fill_value is None:
#             loop_attr = edge_attr.new_full((num_nodes, ) + edge_attr.size()[1:], 1.)

#         elif isinstance(fill_value, float):
#             loop_attr = edge_attr.new_full((num_nodes, ) + edge_attr.size()[1:],
#                                             fill_value)
#         else:
#             raise AttributeError("No valid 'fill_value' provided")

#         inv_mask = ~mask
#         loop_attr[edge_index[0][inv_mask]] = edge_attr[inv_mask]

#         edge_attr = torch.cat([edge_attr[mask], loop_attr], dim=0)

#     edge_index = torch.cat([edge_index[:, mask], loop_index], dim=1)
#     return edge_index, edge_attr

def compute_ppr(dataset):
    #HINT: maybe use the gcn_norm function from gcn_conv.py to directly compute A_tilde
    data = dataset._data
    data.num_classes = data.y.max().item() + 1
    edge_index = data.edge_index
    
    #TODO: Add support for connected components later
    # edge_index_cc = [ei for ei in A(1).t() if ei[1].item() in torch.where(data.cc_mask)[0]]
    # edge_index_cc = torch.as_tensor(
    #     list(map(lambda x: x.tolist(), edge_index_cc))).t()
    
    # Reset the values in edge_index to be consecutive starting from 0
    # unique_nodes = torch.unique(edge_index_cc)
    unique_nodes = torch.unique(edge_index)
    num_nodes = unique_nodes.shape[0]
    
    # node_id_map = {old.item(): new for new, old in enumerate(unique_nodes)}
    # edge_index = edge_index_cc.clone()
    # for i in range(edge_index.size(1)):
    #     edge_index[0, i] = node_id_map[edge_index[0, i].item()]
    #     edge_index[1, i] = node_id_map[edge_index[1, i].item()]

    nx_graph = to_nx_graph(edge_index=edge_index, to_undirected=True)
    
    fill_value = 1.0
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
    edge_index, tmp_edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes
        )
    assert tmp_edge_weight is not None
    edge_weight = tmp_edge_weight
    row, col = edge_index[0], edge_index[1]
    
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    deg_copy = deg.clone()
    deg_inv_sqrt = deg_copy.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)
    
    A_tilde = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    A_tilde = torch.sparse_coo_tensor(
            edge_index, A_tilde, size=(num_nodes, num_nodes)
    ).to_dense()

    alpha = cfg.dataset.alpha
    I = torch.eye(num_nodes).to(A_tilde)
    
    return alpha * torch.inverse(I - (1-alpha) * A_tilde), A_tilde, deg-1 # removing self loops


def compute_lps(dataset):
    data = dataset._data
    P, _, deg = compute_ppr(dataset)
        
    train_label_idx = np.where(data.train_mask)[0]
    train_label_mask = index2mask(train_label_idx, P.size(1))
    train_label_mask = train_label_mask.reshape([-1, 1]).float()
    lps = torch.mm(P, train_label_mask).squeeze()

    dataset._data.lps = lps
    


def deg_vs_label(dataset, save_path=None):
    """Plot degree distribution of nodes in each class label for each split as separate boxplots."""
    split = ['train', 'val', 'test']
    split_colors = sns.color_palette('pastel', n_colors=3)
    split_masks = [dataset._data.train_mask, dataset._data.val_mask, dataset._data.test_mask]
    deg = degree(dataset._data.edge_index[1], dataset._data.x.size(0), dtype=dataset._data.x.dtype)
    labels = dataset._data.y
    unique_labels = torch.unique(labels)
    label_names = [str(label.item()) for label in unique_labels]
    for i, (split_name, mask) in enumerate(zip(split, split_masks)):
        data = [deg[(labels == label) & mask].cpu().numpy() for label in unique_labels]
        widths = [len(d) for d in data]
        max_width = max(widths) if max(widths) > 0 else 1
        norm_widths = [w / max_width * 0.7 for w in widths]  # scale to max width 0.7
        fig, ax = plt.subplots(figsize=(2*len(unique_labels), 6))
        bplot = ax.boxplot(data, widths=norm_widths, patch_artist=True, showcaps=True, showmeans=False, meanline=False)
        for patch in bplot['boxes']:
            patch.set_facecolor(split_colors[i])
        ax.set_xticks(range(1, len(label_names)+1))
        ax.set_xticklabels(label_names)
        ax.set_xlabel('Class Label')
        ax.set_ylabel('Node Degree')
        ax.set_title(f'Degree Distribution by Class Label ({split_name} split, Width ∝ Cardinality)')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        if save_path is None:
            save_path_split = f"figures/deg_vs_label-{cfg.dataset.dir}_{cfg.dataset.name}_{split_name}.png"
        else:
            save_path_split = save_path.replace('.png', f'_{split_name}.png')
        plt.savefig(save_path_split, bbox_inches='tight')
        plt.close(fig)


def set_rewire_idx(dataset):
    # dataset.data.edge_index = dataset.data.edge_index[:, dataset.data.edge_attr == 1]
    nx_graph = to_networkx(dataset._data, to_undirected=True, remove_self_loops=True)
    connected_comps = {
        i: list(v) for i, v in enumerate(sorted(nx.connected_components(nx_graph)))
    }
    max_key = max(connected_comps, key=lambda k: len(connected_comps[k]))
    cc_list = sorted(nx.connected_components(nx_graph))
    
    logging.info(f'No. of connected components: {len(connected_comps)}')
    logging.info(f'Size of the largest connected component: {len(connected_comps[max_key])}')

    deg = degree(
        dataset._data.edge_index[1], dataset._data.x.size(0), dtype=dataset._data.x.dtype
    )
    train_idx = np.where(dataset._data.train_mask)[0]
    test_idx = np.where(dataset._data.test_mask)[0]

    cc_idx = torch.as_tensor([i for i in connected_comps[max_key]])
    
    if cfg.dataset.split_type == 'random':
        g = torch.Generator().manual_seed(cfg.dataset.split_seed)
        # breakpoint()
        cc_idx_shuffled = cc_idx[torch.randperm(cc_idx.size(0), generator=g)]

        num_classes = dataset._data.y.unique().size(0)

        cc_train_mask = torch.zeros(dataset._data.num_nodes, dtype=torch.bool)
        cc_val_mask = torch.zeros(dataset._data.num_nodes, dtype=torch.bool)
        cc_test_mask = torch.zeros(dataset._data.num_nodes, dtype=torch.bool)

        for c in range(num_classes):
            class_idx = [i.item() for i in cc_idx_shuffled if dataset._data.y[i] == c]
            cc_train_mask[class_idx[:cfg.dataset.num_train_per_class]] = True


        remaining = (~cc_train_mask).nonzero(as_tuple=False).view(-1)
        remaining_idx_cc = [i.item() for i in remaining if i.item() in cc_idx_shuffled.tolist()]

        cc_val_mask[remaining_idx_cc[:cfg.dataset.num_val]] = True
        cc_test_mask[remaining_idx_cc[cfg.dataset.num_val:cfg.dataset.num_val + cfg.dataset.num_test]] = True

        dataset._data.cc_train_mask = cc_train_mask
        dataset._data.cc_val_mask = cc_val_mask
        dataset._data.cc_test_mask = cc_test_mask

    else:
        dataset._data.cc_mask = index2mask(cc_idx.tolist(), dataset._data.num_nodes)

        cc_train_idx = [i for i in np.where(dataset._data.train_mask)[0] if i not in connected_comps[max_key]]
        dataset._data.cc_train_mask = index2mask(list(set(np.where(dataset._data.train_mask)[0]) - set(cc_train_idx)), dataset._data.num_nodes)

        cc_test_idx = [i for i in np.where(dataset._data.test_mask)[0] if i not in connected_comps[max_key]]
        cc_test_mask = index2mask(list(set(np.where(dataset._data.test_mask)[0]) - set(cc_test_idx)), dataset._data.num_nodes)
        dataset._data.cc_test_mask = cc_test_mask

    # if not cfg.dataset.use_cc:
    #     test_idx = np.random.choice(test_idx, size=cc_test_mask.sum().item(), replace=False) #TODO: may need to ensure deg[test_nodes_non_cc].max() == deg[test_nodes_cc].max() for random splits
    #     dataset.data.test_mask = index2mask(test_idx, dataset.data.num_nodes)
    
        cc_val_idx = [i for i in np.where(dataset._data.val_mask)[0] if i not in connected_comps[max_key]]
        dataset._data.cc_val_mask = index2mask(list(set(np.where(dataset._data.val_mask)[0]) - set(cc_val_idx)), dataset._data.num_nodes)

    rewire_idx = set(np.where(dataset._data.cc_test_mask)[0]) | set(np.where(dataset._data.cc_val_mask)[0])
    rewire_mask = index2mask(list(rewire_idx), dataset._data.num_nodes)  

    low_idx = [i for i in np.where(rewire_mask)[0] if deg[i] <= cfg.dataset.threshold]
    low_idx_mask = index2mask(low_idx, dataset._data.num_nodes)
    dataset._data.rewire_mask = low_idx_mask

    # assert deg[dataset.data.rewire_mask].max() <= cfg.dataset.threshold

    def train_nodes_cc(cc_list, train_idx):
        c = 0
        ks = []
        for k, i in enumerate(cc_list):
            if set(i).intersection(set(train_idx)):
                print(f"\nConnected component {k+1}. Size: {len(i)}")
                print(f'No. of training nodes: {len(set(i).intersection(set(train_idx)))}')
                print(f'Degrees of the training nodes: {[deg[j].item() for j in set(i).intersection(set(train_idx))]}')
                if len(i) > 2 and len(i) < len(cc_list[0]):
                    print(f'Degrees of the rest of the nodes: {[deg[j].item() for j in i if j not in set(i).intersection(set(train_idx))]}')
                c += len(set(i).intersection(set(train_idx)))
                ks.append(k)
                if c == len(train_idx):
                    print(f"Found all the training nodes until connected component {k+1}")
                    break

        cc_no_train = [j for j in range(len(cc_list)) if j not in ks]

    def test_nodes_cc(cc_list, test_idx):
        c = 0
        ks = []
        for k, i in enumerate(cc_list):
            if set(i).intersection(set(test_idx)):
                print(f"\nConnected component {k+1}. Size: {len(i)}")
                print(f'No. of testing nodes: {len(set(i).intersection(set(test_idx)))}')
                print(f'Degrees of the testing nodes: {[deg[j].item() for j in set(i).intersection(set(test_idx))]}')
                if len(i) > 2 and len(i) < len(cc_list[0]):
                    print(f'Degrees of the rest of the nodes: {[deg[j].item() for j in i if j not in set(i).intersection(set(test_idx))]}')
                c += len(set(i).intersection(set(test_idx)))
                ks.append(k)
                if c == len(test_idx):
                    print(f"Found all the testing nodes until connected component {k+1}")
                    break



def make_rewired_edges(dataset):
    A = lambda k: dataset.data.edge_index[:, dataset.data.edge_attr == k]  # k-hop adj matrix
    filedir = join(cfg.dataset.dir, 
                   f"{cfg.dataset.threshold}_deg_rewired_indices")
    if not exists(filedir):
        os.makedirs(filedir)
    name = cfg.dataset.name

    idx = np.where(dataset.data.rewire_mask)[0]
    for k in range(2, cfg.gnn.layers_mp+1): 
        filepath = join(filedir, f"{name}_k={k}.pt")
        ei_k_hop = [ei for ei in A(k).t() if ei[1].item() in idx]
        ei_k_hop = torch.as_tensor(
            list(map(lambda x: x.tolist(), ei_k_hop)), device=cfg.device).t()
        if not exists(filepath):
                print("Saving rewired edge indices for k=%d to %s..." % (k, filepath))
                torch.save(ei_k_hop, filepath)

def make_deg_groups(dataset, n_groups=2):
        data = dataset._data
        deg = degree(
            data.edge_index[1], data.x.size(0), dtype=data.x.dtype
        )
        from torch_geometric.utils import to_dense_adj
        adj = to_dense_adj(data.edge_index).squeeze(0).cpu().numpy()
        
        dataset._data.group1 = get_str_info(adj, hop=1)
        dataset._data.group2 = get_str_info(adj, hop=2)
        
        max_degree = deg.max().item()

        dataset._data.deg_labels = deg / max_degree

def labelled_distance(dataset, split='test'):
    
    data = dataset._data
    lbl_dist = {}
    crt_dist = {}
    
    if split == 'test':
        idx = torch.where(data.cc_test_mask)[0]
    else:
        idx = torch.where(data.cc_val_mask)[0]

    train_idx = torch.where(data.cc_train_mask)[0]
    train_idx = list(map(lambda x: x.item(), train_idx))

    for i in idx:
            node_mask = torch.as_tensor([False] * dataset._data.num_nodes)
            node_mask[i] = True
            K = 100000
            for k in range(1, K+1):
                loader = NeighborLoader(
                    data=dataset._data,
                    num_neighbors=[-1] * k,
                    batch_size=1,
                    input_nodes=node_mask,
                )
                batch = next(iter(loader))
                k_hop_nodes = list(map(lambda x: x.item(), batch.n_id[1:]))

                if bool(set(k_hop_nodes) & set(train_idx)):
                    if lbl_dist.get(i.item(), None) is not None:
                        print(f"Warning: overwriting existing distance for node {i}")
                        if data.y[i] in data.y[list(set(k_hop_nodes) & set(train_idx))]:
                            crt_dist.update({i.item(): k})
                            print(f"Node {i} is {k}-hop away from the 'correct' labelled node")
                            break
                    else:        
                        print(f"Node {i} is {k}-hop away from any training node")
                        lbl_dist.update({i.item(): k})
                        if data.y[i] in data.y[list(set(k_hop_nodes) & set(train_idx))]:
                            crt_dist.update({i.item(): k})
                            print(f"Node {i} is {k}-hop away from the 'correct' labelled node")
                            break
                    
                else:
                    continue

    amp_unique = list(set(data.dict_amp.values()))
    dmp_unique = list(set(data.dict_dmp.values()))

    data.crt_dist = crt_dist

    crt_dist_list = []

    for k in amp_unique:
        nodes = [n for n in crt_dist.keys() if data.dict_amp[n] == k]
        dist_list = [lbl_dist[n] for n in nodes]
        crt_dist_list.append([crt_dist[n] for n in nodes])

    # Create boxplot: crt_dist_list vs amp_unique
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(amp_unique) * 0.8), 6))

    ax.boxplot(crt_dist_list, labels=[str(k) for k in amp_unique], patch_artist=True, showfliers=False)
    ax.set_xlabel("AMP Coefficient")
    ax.set_ylabel("# Hops to self-labelled node")

    model_name = cfg.model.type if hasattr(cfg, "model") and hasattr(cfg.model, "type") else "model"
    dataset_name = cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset"
    split_type = cfg.dataset.split_type if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "split_type") else "split"
    ax.set_title(f"Label distance vs. AMP - {model_name} - {dataset_name} - {split_type}")

    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()

    out_fname = f"{cfg.out_dir}"+f"{dataset_name}_label_distance_vs_amp_boxplot.png"
    try:
        plt.savefig(out_fname, bbox_inches="tight", dpi=150)
    except Exception as e:
        logging.warning(f"Failed to save boxplot to {out_fname}: {e}")
    plt.close(fig)

    # Create boxplot: crt_dist_list vs dmp_unique
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(dmp_unique) * 0.8), 6))

    crt_dist_list_dmp = []
    for k in dmp_unique:
        nodes = [n for n in crt_dist.keys() if data.dict_dmp[n] == k]
        crt_dist_list_dmp.append([crt_dist[n] for n in nodes])

    ax.boxplot(crt_dist_list_dmp, labels=[str(k) for k in dmp_unique], patch_artist=True, showfliers=False)
    ax.set_xlabel("DMP Coefficient")
    ax.set_ylabel("# Hops to self-labelled node")

    model_name = cfg.model.type if hasattr(cfg, "model") and hasattr(cfg.model, "type") else "model"
    dataset_name = cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset"
    split_type = cfg.dataset.split_type if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "split_type") else "split"
    ax.set_title(f"Label distance vs. DMP - {model_name} - {dataset_name} - {split_type}")

    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()

    out_fname = f"{cfg.out_dir}"+f"{dataset_name}_label_distance_vs_dmp_boxplot.png"
    try:
        plt.savefig(out_fname, bbox_inches="tight", dpi=150)
    except Exception as e:
        logging.warning(f"Failed to save boxplot to {out_fname}: {e}")
    plt.close(fig)

    # breakpoint()
    deg = degree(
        data.edge_index[1], data.x.size(0), dtype=data.x.dtype
    )

    deg_unique = deg[idx].unique()
    deg_dst = {}
    
    crt_dist_values = set(crt_dist.values())

    for k in deg_unique:
        # nodes = torch.where(deg == d)[0]
        # nodes = list(map(lambda x: x.item(), nodes))
        dist_list = [lbl_dist[n] for n in lbl_dist.keys() if deg[n] == k]
        crt_dist_list = [crt_dist[n] for n in crt_dist.keys() if deg[n] == k]
        deg_dst.update({k.item(): [dist_list, crt_dist_list]})
    # breakpoint()
    
    # Build paired boxplot data: for each degree key we have two lists
    degree_keys = deg_dst.keys()
    paired_group1 = []  # lbl_dist
    paired_group2 = []  # crt_dist
    degree_labels = []

    for d in degree_keys:
        vals = deg_dst.get(d, None)
        if not vals or len(vals) < 2:
            # Ensure we have two lists; if missing, treat as empty
            continue
        list_lbl, list_crt = vals[0], vals[1]
        # skip if both empty
        if (not list_lbl) and (not list_crt):
            continue
        # ensure python lists of numbers
        list_lbl = list(map(float, list_lbl)) if list_lbl is not None else []
        list_crt = list(map(float, list_crt)) if list_crt is not None else []

        paired_group1.append(list_lbl)
        paired_group2.append(list_crt)
        degree_labels.append(str(d))
    
    # If nothing to plot, continue without error
    if paired_group1:
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=(max(6, len(degree_labels) * 0.8), 6))

        # positions: two boxplots per degree
        n = len(degree_labels)
        base_pos = np.arange(n) * 3.0  # spacing between degree groups
        width = 0.6
        pos1 = base_pos - width / 2
        pos2 = base_pos + width / 2

        b1 = ax.boxplot(
            paired_group1,
            positions=pos1,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )
        b2 = ax.boxplot(
            paired_group2,
            positions=pos2,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )

        # color the boxes distinctly
        color1 = sns.color_palette("pastel")[0]
        color2 = sns.color_palette("pastel")[1]
        for patch in b1["boxes"]:
            patch.set_facecolor(color1)
        for patch in b2["boxes"]:
            patch.set_facecolor(color2)

        # set x ticks in the middle of the pair
        ax.set_xticks(base_pos)
        ax.set_xticklabels(degree_labels, rotation=45)
        ax.set_xlabel("Degree")
        ax.set_ylabel("Distance to nearest training node (hops)")
        ax.set_title("Labelled distance by Degree (paired: lbl_dist vs crt_dist)")
        ax.legend(
            [b1["boxes"][0], b2["boxes"][0]],
            ["lbl_dist", "crt_dist"],
            loc="upper right",
        )
        plt.tight_layout()

        # save paired boxplot
        name = getattr(
            dataset,
            "name",
            cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset",
        )
        out_fname_pairs = f"{name}_deg_labelled_distance_paired_boxplots.png"
        try:
            plt.savefig(out_fname_pairs, bbox_inches="tight")
        except Exception as e:
            logging.warning(f"Failed to save paired boxplot to {out_fname_pairs}: {e}")
        plt.close(fig)

    if paired_group1 and paired_group2:
        # Recreate a combined figure that shows both b1 and b2 together (side-by-side per degree)
        fig2, ax2 = plt.subplots(figsize=(max(6, len(degree_labels) * 0.8), 6))

        n = len(degree_labels)
        base_pos = np.arange(n) * 3.0
        width = 0.6
        pos1 = base_pos - width / 2
        pos2 = base_pos + width / 2

        b1_comb = ax2.boxplot(
            paired_group1,
            positions=pos1,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )
        b2_comb = ax2.boxplot(
            paired_group2,
            positions=pos2,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )

        for patch in b1_comb["boxes"]:
            patch.set_facecolor(color1)
        for patch in b2_comb["boxes"]:
            patch.set_facecolor(color2)

        ax2.set_xticks(base_pos)
        ax2.set_xticklabels(degree_labels, rotation=45)
        ax2.set_xlabel("Degree")
        ax2.set_ylabel("Distance to nearest training node (hops)")
        ax2.set_title(f"Labelled distance by Degree (paired: lbl_dist vs crt_dist) - {name}")
        ax2.legend(
            [b1_comb["boxes"][0], b2_comb["boxes"][0]],
            ["lbl_dist", "crt_dist"],
            loc="upper right",
        )
        plt.tight_layout()
        # breakpoint()
        out_fname_combined = f"{name}_deg_labelled_distance_b1_b2_together.png"
        try:
            plt.savefig(out_fname_combined, bbox_inches="tight")
        except Exception as e:
            logging.warning(f"Failed to save combined paired boxplot to {out_fname_combined}: {e}")
        plt.close(fig2)

    # For downstream single-boxplot logic below, combine the two lists per degree
    # into a single list so the existing code can still produce an aggregate boxplot.
    for d in list(deg_dst.keys()):
        vals = deg_dst.get(d, None)
        if not vals or len(vals) < 2:
            deg_dst[d] = vals if vals else []
        else:
            # concatenate the two lists
            combined = []
            if vals[0]:
                combined.extend(list(map(float, vals[0])))
            if vals[1]:
                combined.extend(list(map(float, vals[1])))
            deg_dst[d] = combined
    
    # Filter out empty groups and sort by degree
    degrees_sorted = deg_dst.keys()
    labels = []
    box_data = []
    for d in degrees_sorted:
        vals = deg_dst[d]
        if not vals:
            continue
        # ensure numeric list
        vals = list(map(float, vals))
        box_data.append(vals)
        # format label as int if possible
        try:
            lab = int(d) if float(d).is_integer() else d
        except Exception:
            lab = d
        labels.append(str(lab))

    # if not box_data:
    #     logging.warning("All degree groups are empty, nothing to plot.")
    #     return

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 6))
    ax.boxplot(box_data, labels=labels, patch_artist=True, showfliers=False)
    ax.set_xlabel("Degree")
    ax.set_ylabel("Distance to nearest training node (hops)")
    name = getattr(dataset, "name", cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset")
    ax.set_title(f"Labelled distance by Degree - {name} (n={len(box_data)})")
    plt.xticks(rotation=45)
    plt.tight_layout()
    # breakpoint()

    # Save plot to working directory
    out_fname = f"{name}_deg_labelled_distance_boxplot.png"
    try:
        plt.savefig(out_fname, bbox_inches="tight")
    except Exception as e:
        logging.warning(f"Failed to save boxplot to {out_fname}: {e}")
    plt.close(fig)

def get_train_class_indices(y, n_class, train_mask):
    train_class_indices = {}
    for c in range(n_class):
        train_class_indices[c] = torch.where((y == c) & train_mask)[0].tolist()
    return train_class_indices


def eval_imb_ratio(dataset):
    data = dataset._data

    classes, train_class_counts = torch.unique(data.y[data.cc_train_mask], return_counts=True)
    _, val_class_counts = data.y[data.val_mask].unique(return_counts=True)
    _, test_class_counts = data.y[data.test_mask].unique(return_counts=True)
    n_class = len(classes)
    n_node = data.x.shape[0]
    n_feat = data.x.shape[1]
    n_edge = data.edge_index.shape[1]
    data.train_class_indices = get_train_class_indices(data.y, n_class, data.train_mask)
    
    if torch.all(train_class_counts == train_class_counts.min()):
        tail_class = None
    else:
        tail_classes = torch.where(train_class_counts == train_class_counts.min())[0].tolist()
    
    imb_ratio = train_class_counts.max().item() // train_class_counts.min().item()
    logging.info(f"Number of classes: {n_class}")
    logging.info(f"Number of nodes: {n_node}")
    logging.info(f"Number of features: {n_feat}")
    logging.info(f"Number of edges: {n_edge}")
    logging.info(f"Train class counts: {train_class_counts.tolist()}")
    logging.info(f"Val class counts: {val_class_counts.tolist()}")
    logging.info(f"Test class counts: {test_class_counts.tolist()}")
    logging.info(f"Train class indices: {data.train_class_indices}")
    logging.info(f"Imbalance ratio: {imb_ratio}")
    if tail_classes is not None:
        logging.info(f"Tail classes: {tail_classes}")
    else:
        logging.info(f"No tail class, all classes have equal representation in training set.")
    


def plot_generalized_degree_distribution(dataset):
    data = dataset._data
    from torch_geometric.utils import to_dense_adj
    adj = to_dense_adj(data.edge_index).squeeze(0).cpu().numpy()
    
    deg1 = get_str_info(adj, hop=1)
    deg2 = get_str_info(adj, hop=2)

    min_deg1 = int(deg1.min().item())
    max_deg1 = int(deg1.max().item())

    min_deg2 = int(deg2.min().item())
    max_deg2 = int(deg2.max().item())
    # breakpoint()
    hist1, bin_edges1 = np.histogram(np.array(deg1), bins=range(min_deg1, max_deg1 + 2))
    hist2, bin_edges2 = np.histogram(np.array(deg2), bins=range(min_deg2, max_deg2 + 2))
    
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    x1 = bin_edges1[:-1]
    x2 = bin_edges2[:-1]
    w1 = np.diff(bin_edges1)
    w2 = np.diff(bin_edges2)

    # Left: 1-hop histogram
    axs[0].bar(x1, hist1, width=w1, align="edge", alpha=0.8, label="1-hop", color="C0")
    axs[0].set_xlabel("Degree")
    axs[0].set_ylabel("Count")
    axs[0].set_title("1-hop Generalized Degree Distribution")
    axs[0].grid(axis="y", linestyle="--", alpha=0.4)
    axs[0].legend()

    # Right: 2-hop histogram
    axs[1].bar(x2, hist2, width=w2, align="edge", alpha=0.8, label="2-hop", color="C1")
    axs[1].set_xlabel("Degree")
    axs[1].set_title("2-hop Generalized Degree Distribution")
    axs[1].grid(axis="y", linestyle="--", alpha=0.4)
    axs[1].legend()

    name = getattr(
        dataset,
        "name",
        cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset",
    )
    fig.suptitle(f"Generalized Degree Distribution - {name}", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    out_fname = f"{name}_generalized_degree_distribution.png"
    try:
        plt.savefig(out_fname, bbox_inches="tight")
        # breakpoint()
    except Exception as e:
        logging.warning(f"Failed to save generalized degree distribution to {out_fname}: {e}")
    plt.close(fig)


def label_deg_groups(dataset, split=None):
    data = dataset._data
    deg = degree(
        data.edge_index[1], data.x.size(0), dtype=data.x.dtype
    )
    if split == 'train':
        deg = deg[data.train_mask]
        data.y = data.y[data.train_mask]
    elif split == 'val':
        deg = deg[data.val_mask]
        data.y = data.y[data.val_mask]
    elif split == 'test':
        deg = deg[data.test_mask]
        data.y = data.y[data.test_mask]

    min_deg = int(deg.min().item())
    max_deg = int(deg.max().item())
    
    # TODO: also include support for train/val/test splits
    idx_deg_groups = []
    label_deg_groups = {}

    for i, v in enumerate(deg.unique()):
        idx_deg_groups.append(torch.where(deg == v)[0])
        label_deg_groups.update({v.item():data.y[idx_deg_groups[i]].tolist()})

    x = list(label_deg_groups.keys())    
    y = list(label_deg_groups.values())
    list_y = []
    
    x = list(map(lambda x: int(x), x))
    rows = [[]]*len(x)

    df = pd.DataFrame(columns=['Degree']+['Class'+str(i) for i in range(7)])

    for i in range(len(x)):
        class_dict = {key: 0 for key in range(7)}
        unique, counts = np.unique(y[i], return_counts=True)
        unique = list(map(lambda x: x.item(), unique))
        counts = list(map(lambda x: x.item(), counts))
        # breakpoint()
        y_dict = dict(zip(unique, counts))
        class_dict.update(y_dict)
        list_y.append(class_dict)
        key = x[i]
        rows[i] = {key: list(list_y[j].values()) for j in range(len(list_y))}

    
    df['Degree'] = x
    for i in range(7):
        df['Class'+str(i)] = [rows[j][x[j]][i] for j in range(len(rows))]
    
    name = getattr(dataset, "name", cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset")
    split_name = split if split is not None else "all"
    n = len(deg)
    title = f"Stacked Bar Graph by Degree - {name} - {split_name} (n={n})"
    import plotly.graph_objects as go

    # Identify class columns dynamically (fallback to Class0..Class6 if not present)
    class_cols = [c for c in df.columns if c.startswith("Class")]
    if not class_cols:
        class_cols = [f"Class{i}" for i in range(7) if f"Class{i}" in df.columns]

    x = df["Degree"]

    customdata = df[class_cols].values  # used to show full cardinality per degree in hover

    fig = go.Figure()
    # add one trace per class (stacked)
    for idx, col in enumerate(class_cols):
        # build hovertemplate to show this class count and full breakdown for the degree
        breakdown_lines = "<br>".join([f"{c}: %{{customdata[{j}]}}" for j, c in enumerate(class_cols)])
        hovertemplate = (
            "Degree: %{x}<br>"
            f"Class: {col}<br>"
            "Count: %{y}<br><br>"
            f"{breakdown_lines}"
            "<extra></extra>"
        )
        fig.add_trace(
            go.Bar(
                x=x,
                y=df[col],
                name=col,
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    fig.update_layout(
        barmode="stack",
        title=title,
        xaxis_title="Degree",
        yaxis_title="Count",
        legend_title="Class",
        template="simple_white",
    )
    # breakpoint()
    # save interactive html for close inspection; optionally try to save a static image if supported
    filename_html = f"{name}_{split_name}_deg_vs_label_stackedbar_n{n}.html"
    fig.write_html(filename_html)

    try:
        filename_png = f"{name}_{split_name}_deg_vs_label_stackedbar_n{n}.png"
        fig.write_image(filename_png)  # requires kaleido/orca
    except Exception:
        pass

def index2dense(edge_index,nnode=2708):

    indx = edge_index.numpy()
    adj = np.zeros((nnode,nnode),dtype = 'int8')
    adj[(indx[0],indx[1])]=1
    new_adj = torch.from_numpy(adj).float()
    return new_adj

#return the ReNode Weight
def get_renode_weight(data):

    ppr_matrix = data.Pi  #personlized pagerank
    gpr_matrix = torch.tensor(data.gpr).float() #class-accumulated personlized pagerank

    base_w  = cfg.dataset.rn_base_weight
    scale_w = cfg.dataset.rn_scale_weight
    nnode = ppr_matrix.size(0)
    unlabel_mask = data.train_mask.int().ne(1)#unlabled node

    #computing the Totoro values for labeled nodes
    gpr_sum = torch.sum(gpr_matrix,dim=1)
    gpr_rn  = gpr_sum.unsqueeze(1) - gpr_matrix
    rn_matrix = torch.mm(ppr_matrix,gpr_rn)

    label_matrix = F.one_hot(data.y,gpr_matrix.size(1)).float() 
    label_matrix[unlabel_mask] = 0

    rn_matrix = torch.sum(rn_matrix * label_matrix,dim=1)
    rn_matrix[unlabel_mask] = rn_matrix.max() + 99 #exclude the influence of unlabeled node
    
    #computing the ReNode Weight
    train_size    = torch.sum(data.train_mask.int()).item()
    totoro_list   = rn_matrix.tolist()

    id2totoro     = {i:totoro_list[i] for i in range(len(totoro_list))}
    sorted_totoro = sorted(id2totoro.items(),key=lambda x:x[1],reverse=False)
    
    id2rank       = {sorted_totoro[i][0]:i for i in range(nnode)}
    totoro_rank   = [id2rank[i] for i in range(nnode)]
    
    rn_weight = [(base_w + 0.5 * scale_w * (1 + math.cos(x*1.0*math.pi/(train_size-1)))) for x in totoro_rank]
    rn_weight = torch.from_numpy(np.array(rn_weight)).type(torch.FloatTensor)
    rn_weight = rn_weight * data.train_mask.float()
   
    return totoro_list, rn_weight

def get_totoro_values(dataset):
    data = dataset._data
    pr_prob = 1 - cfg.dataset.pagerank_prob
    A = index2dense(data.edge_index,data.num_nodes)
    A_hat   = A.to(cfg.device) + torch.eye(A.size(0)).to(cfg.device) # add self-loop
    D       = torch.diag(torch.sum(A_hat,1))
    D       = D.inverse().sqrt()
    A_hat   = torch.mm(torch.mm(D, A_hat), D)
    data.Pi = pr_prob * ((torch.eye(A.size(0)).to(cfg.device) - (1 - pr_prob) * A_hat).inverse())
    data.Pi = data.Pi.cpu()

    num_classes = data.y.unique().size(0)

    data.train_class_indices = get_train_class_indices(data.y, num_classes, data.train_mask)

    # calculating the ReNode Weight
    gpr_matrix = [] # the class-level influence distribution
    for iter_c in range(num_classes):
        iter_Pi = data.Pi[torch.tensor(data.train_class_indices[iter_c]).long()] # the influence distribution of labeled nodes in class c given by PPR
        iter_gpr = torch.mean(iter_Pi,dim=0).squeeze()
        gpr_matrix.append(iter_gpr)

    temp_gpr = torch.stack(gpr_matrix,dim=0)
    temp_gpr = temp_gpr.transpose(0,1)
    data.gpr = temp_gpr # influence distribution on each node from each class
    
    totoro_vals, _ =  get_renode_weight(data) #ReNode Weight
    data.totoro_values = torch.as_tensor(totoro_vals, dtype=torch.float)
    check = data.totoro_values[data.train_mask]

def aggregate_totoro_values(dataset):
    data = dataset._data
    idx = torch.where(data.cc_test_mask)[0]
    train_idx = torch.where(data.cc_train_mask)[0]
    train_idx = list(map(lambda x: x.item(), train_idx))
    nghbr_totoro = {}

    for i in idx:
            # if i in [1732, 1741, 1761]:
            #     breakpoint()
            node_mask = torch.as_tensor([False] * dataset._data.num_nodes)
            node_mask[i] = True
        
            for k in range(1, 3):
                loader = NeighborLoader(
                    data=data,
                    num_neighbors=[-1] * k,
                    batch_size=1,
                    input_nodes=node_mask,
                )
                batch = next(iter(loader))
                k_hop_nodes = list(map(lambda x: x.item(), batch.n_id[1:]))

                intersect_nodes = list(set(k_hop_nodes) & set(train_idx))
                intersect_nodes = torch.as_tensor(intersect_nodes)
                if len(intersect_nodes) > 0:
                    crt_lbl_idx = torch.where(data.y[intersect_nodes] == data.y[i])[0]
                    incrt_lbl_idx = torch.where(data.y[intersect_nodes] != data.y[i])[0]

                    # ratio_crt_totoro = (len(crt_lbl_idx) / (len(incrt_lbl_idx) + len(crt_lbl_idx))) * 100

                    # if len(crt_lbl_idx) > 0:

                    global_node_idx_crt = intersect_nodes[crt_lbl_idx]
                    global_node_idx_incrt = intersect_nodes[incrt_lbl_idx]
                    crt_totoro = data.totoro_values[global_node_idx_crt].sum()
                    total_totoro = crt_totoro + data.totoro_values[global_node_idx_incrt].sum()
                    ratio_crt_totoro = crt_totoro / total_totoro
                    nghbr_totoro.update({i.item(): round(ratio_crt_totoro.item(), 4)})
                    # nghbr_totoro.update({i.item(): round(data.totoro_values[global_node_idx].mean().item(),5)})

                    # totoro_vals = data.totoro_values[intersect_nodes]
                    # nghbr_totoro.update({i.item(): totoro_vals.mean().item()})
                    
                    # print(f"Node {i} has {len(intersect_nodes)} training neighbors at {k}-hop with Totoro values: {totoro_vals.tolist()}")
                    break
                else:
                    if k == 2:
                        nghbr_totoro.update({i.item(): -1})
                    continue

    #scale the totoro values
    totoro_min    = min(nghbr_totoro.values())
    totoro_max    = max(nghbr_totoro.values())
    scale          = totoro_max - totoro_min + 1e-8

    # for k in nghbr_totoro.keys():
    #     nghbr_totoro[k] = round((nghbr_totoro[k] - totoro_min) / scale, 3)
        
    data.nghbr_totoro = nghbr_totoro

def degree_vs_totoro(dataset):
    data = dataset._data
    deg = degree(
        data.edge_index[1], data.x.size(0), dtype=data.x.dtype
    )
    deg_list = []
    totoro_list = []
    
    deg_split = deg[data.cc_test_mask]
    deg_unique = deg_split.unique()

    deg_totoro = {}

    for deg_idx in deg_unique:
        nodes = torch.where((deg == deg_idx) & data.cc_test_mask)[0]
        totoro_vals = [data.nghbr_totoro[n.item()] for n in nodes if n.item() in data.nghbr_totoro]
        if len(totoro_vals) > 0:
            avg_totoro = sum(totoro_vals) / len(totoro_vals)
            deg_list.append(deg_idx.item())
            totoro_list.append(avg_totoro)
            deg_totoro.update({deg_idx.item(): totoro_vals})

    # Create boxplot for degree vs totoro values
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(max(6, len(deg_totoro) * 0.6), 6))
    
    deg_keys = sorted(deg_totoro.keys())
    box_data = [deg_totoro[d] for d in deg_keys]
    labels = [str(int(d)) for d in deg_keys]
    
    ax.boxplot(box_data, labels=labels, patch_artist=True, showfliers=False)
    ax.set_xlabel("Degree")
    ax.set_ylabel("Totoro Value")
    ax.set_title("Degree vs Totoro Values")
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    name = cfg.out_dir
    out_fname = f"{name}_degree_vs_totoro_boxplot.png"
    try:
        plt.savefig(out_fname, bbox_inches="tight", dpi=150)
    except Exception as e:
        logging.warning(f"Failed to save degree vs totoro boxplot to {out_fname}: {e}")
    plt.close(fig)
    breakpoint()


def plot_degree_distribution_train(dataset, save_path=None):
    data = dataset._data

    # Degrees for training nodes in largest connected component
    deg = degree(data.edge_index[1], data.x.size(0), dtype=data.x.dtype)
    if not hasattr(data, "cc_train_mask"):
        logging.warning("No cc_train_mask found on dataset; using train_mask instead.")
        mask = data.train_mask
    else:
        mask = data.cc_train_mask

    deg_train = deg[mask]
    if deg_train.numel() == 0:
        logging.warning("No training nodes found for degree distribution plot; skipping.")
        return

    # Convert to numpy ints for histogramming
    deg_train_np = deg_train.cpu().numpy().astype(int)

    # Integer bins for degree histogram
    min_deg = int(deg_train_np.min())
    max_deg = int(deg_train_np.max())

    # If there are too many distinct degree values, limit ticks and bin display
    bins = range(min_deg, max_deg + 2)  # inclusive integer bins
    hist, bin_edges = np.histogram(deg_train_np, bins=bins)
    x = bin_edges[:-1]
    w = np.diff(bin_edges)

    # Styling and layout
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    color = sns.color_palette("muted")[1]
    bars = ax.bar(x, hist, width=w, align="edge", color=color, edgecolor="k", alpha=0.9)

    # Compute and draw summary statistics
    mean_val = float(deg_train_np.mean())
    median_val = float(np.median(deg_train_np))
    n = deg_train_np.size
    ax.axvline(mean_val, color="C1", linestyle="--", linewidth=1.8, label=f"Mean = {mean_val:.2f}")
    ax.axvline(median_val, color="C2", linestyle="-.", linewidth=1.6, label=f"Median = {median_val:.2f}")

    # Add cumulative percentage on secondary axis
    ax2 = ax.twinx()
    cumperc = np.cumsum(hist) / hist.sum() * 100.0
    # Plot cumulative as a step at bin centers
    centers = x + w / 2.0
    ax2.plot(centers, cumperc, color="C3", marker="o", linestyle="-", linewidth=1.6, label="Cumulative %")
    ax2.set_ylabel("Cumulative (%)")

    # Annotate bar counts for readability if not too many bars
    max_annot = 40
    if len(bars) <= max_annot:
        for bar in bars:
            h = int(bar.get_height())
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + max(1, 0.01 * hist.max()),
                    str(h),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    # Ticks and labels
    # Show integer ticks but avoid overcrowding
    if len(x) <= 30:
        ax.set_xticks(x + 0.0)
    else:
        # show a subset of ticks
        step = max(1, len(x) // 20)
        ax.set_xticks(x[::step])
    ax.set_xlabel("Degree")
    ax.set_ylabel("Count")
    name = getattr(
        dataset,
        "name",
        cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset",
    )
    ax.set_title(f"Degree Distribution of Training Nodes - {name} (n={n})")

    # Stats box
    stats_text = f"N = {n}\nmin = {min_deg}\nmax = {max_deg}\nmean = {mean_val:.2f}\nmedian = {median_val:.2f}"
    ax.text(
        0.98,
        0.95,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )

    # Legends and grid
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    if lines or lines2:
        ax.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    out_fname = f"{name}_degree_distribution_train.png"
    out_fname_svg = f"{name}_degree_distribution_train.svg"
    try:
        plt.savefig(out_fname, bbox_inches="tight", dpi=150)
        plt.savefig(out_fname_svg, bbox_inches="tight")
    except Exception as e:
        logging.warning(f"Failed to save degree distribution to {out_fname}: {e}")
    plt.close(fig)

def index_to_adj(
    x, edge_index, add_self_loop=False, remove_self_loop=False, sparse=False
):
    from torch_geometric.utils import to_dense_adj
    
    assert not (add_self_loop == True and remove_self_loop == True)
    num_nodes = len(x)
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].bool()
    if add_self_loop:
        adj.fill_diagonal_(True)
    if remove_self_loop:
        adj.fill_diagonal_(False)
    if sparse:
        adj = adj.to_sparse()
    return adj

def get_node_neighbor_het_rate(y, adj):
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    y = y.to(adj.device)
    y_tile = torch.tile(y, (len(y), 1))
    ngb_label_mat = (adj * y_tile).float()
    ngb_label_mat[adj == 0] = torch.nan
    node_ngb_consis = (ngb_label_mat == y_tile.T).sum(axis=1) / adj.sum(axis=1)
    node_ngb_consis = node_ngb_consis.nan_to_num(0)  # handle 0 degree nodes
    node_ngb_het = 1 - node_ngb_consis
    return node_ngb_het


def get_node_amp(data, threshold=0.3, verbose=False):
    adj = index_to_adj(data.x, data.edge_index, add_self_loop=False)
    node_het = get_node_neighbor_het_rate(data.y, adj)
    node_amp = node_het > threshold
     
    if verbose:
        print(f"Avg Node Heterogeneity: {node_het.mean()}")
        print(f"Threshold: {threshold}")
        print(f"Counts Node AMP: {torch.tensor(node_amp).unique(return_counts=True)}")

    cc_test_idx = torch.where(data.cc_test_mask)[0].tolist()
    data.dict_amp = {idx: round(node_het[idx].item(), 3) for idx in cc_test_idx}
    # node_amp_test = node_het[data.cc_test_mask]

    # return node_amp



def get_node_dmp(data, test_mask, verbose=False):
    from torch_geometric.utils import k_hop_subgraph, mask_to_index, index_to_mask

    y = data.y.cpu().numpy()
    label_idx = mask_to_index(test_mask).cpu().numpy()

    node_nearest_label = np.full(len(y), -1)
    node_nearest_label[label_idx] = y[label_idx]

    n_update = len(label_idx)

    for num_hop in range(1, 10):
        for node in label_idx:
            nbs, _, _, _ = k_hop_subgraph(
                node_idx=int(node),
                num_hops=num_hop,
                edge_index=data.edge_index,
                num_nodes=data.num_nodes,
            )
            nbs = nbs.cpu().numpy()
            nb_mask = (
                index_to_mask(torch.tensor(nbs), size=data.num_nodes).cpu().numpy()
            )

            unvisit_mask = node_nearest_label == -1
            node_nearest_label[unvisit_mask & nb_mask] = y[node]

            n_update += unvisit_mask.sum()
    
    node_dmp = node_nearest_label != y

    # data.dict_dmp = {idx.item(): int(node_dmp[idx]) for idx in label_idx}

    if verbose:
        print(torch.tensor(node_nearest_label).unique(return_counts=True))
        print(torch.tensor(node_dmp).unique(return_counts=True))

    return node_dmp


def plot_amp_dmp_vs_degree(dataset):
    data = dataset._data
    
    dict_amp = data.dict_amp
    dict_dmp = data.dict_dmp
    idx_nodes = list(dict_amp.keys())
    idx_nodes = torch.as_tensor(idx_nodes)
    deg = degree(
            data.edge_index[1], data.x.size(0), dtype=data.x.dtype
        )
    deg_unique = deg[idx_nodes].unique()
    idx_high_deg = torch.where((deg > cfg.dataset.threshold) & torch.isin(torch.arange(data.num_nodes), idx_nodes))[0]
    idx_low_deg = torch.where((deg <= cfg.dataset.threshold) & torch.isin(torch.arange(data.num_nodes), idx_nodes))[0]
    
    plot_amp = {}
    plot_dmp = {}
    
    for i in set(dict_amp.values()):
        deg_key = []
        for k in dict_amp.keys():
            if (dict_amp[k] == i):
                deg_key.append(deg[k].item())
        unique, counts = np.unique(deg_key, return_counts=True)
        unique = list(map(lambda x: x.item(), unique))
        counts = list(map(lambda x: x.item(), counts))
        plot_amp.update({i: [list(set(deg_key)), dict(zip(unique, counts))]})

    for i in set(dict_dmp.values()):
        deg_key = []
        for k in dict_dmp.keys():
            if (dict_dmp[k] == i):
                deg_key.append(deg[k].item())
        unique, counts = np.unique(deg_key, return_counts=True)
        unique = list(map(lambda x: x.item(), unique))
        counts = list(map(lambda x: x.item(), counts))
    
        plot_dmp.update({i: [list(set(deg_key)), dict(zip(unique, counts))]})

    # Create boxplots for plot_amp and plot_dmp
    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot AMP
    amp_keys = sorted(plot_amp.keys())
    amp_data = [plot_amp[k][0] for k in amp_keys]
    amp_labels = [str(k) for k in amp_keys]
    
    dmp_keys = sorted(plot_dmp.keys())
    dmp_data = [plot_dmp[k][0] for k in dmp_keys]
    dmp_labels = [str(k) for k in dmp_keys]
    
    # Adjust figure size based on number of keys
    max_keys = max(len(amp_keys), len(dmp_keys))
    fig_width = max(12, max_keys * 0.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_width, 6))
    
    ax1.boxplot(amp_data, labels=amp_labels, patch_artist=True, showfliers=False)
    ax1.set_xlabel(f"AMP Coefficient ({cfg.dataset.amp_dmp_coeff})")
    ax1.set_ylabel("Degree")
    ax1.set_title("Degree Distribution by AMP Coefficient")
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    ax1.tick_params(axis='x', rotation=45)

    ax2.boxplot(dmp_data, labels=dmp_labels, patch_artist=True, showfliers=False)
    ax2.set_xlabel(f"DMP Coefficient ({cfg.dataset.amp_dmp_coeff})")
    ax2.set_ylabel("Degree")
    ax2.set_title("Degree Distribution by DMP Coefficient")
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    ax2.tick_params(axis='x', rotation=45)
    
    if cfg.dataset.split_type == 'public':
        split_name = 'public-split'
    else:
        split_name = 'random-split'

    name = cfg.out_dir
    plt.tight_layout()
    out_fname = f"{name}_amp_dmp_vs_degree-{split_name}.png"
    try:
        plt.savefig(out_fname, bbox_inches='tight', dpi=150)
    except Exception as e:
        logging.warning(f"Failed to save AMP/DMP boxplots to {out_fname}: {e}")
    plt.close(fig)

    

    #NOTE: plotting the counts of high-degree and low-degree nodes for each AMP and DMP coefficient
    # for i in set(dict_amp.values()):
    #     amp_high_deg, amp_low_deg = [], []
    #     for j in dict_amp.keys():
    #         if (dict_amp[j] == i) & (j in idx_high_deg):
    #             amp_high_deg.append(j)
    #         elif (dict_amp[j] == i) & (j in idx_low_deg):
    #             amp_low_deg.append(j)
    #         else:
    #             continue
    #     plot_amp.update({i: [len(amp_high_deg), len(amp_low_deg)]})
    
    # for i in set(dict_dmp.values()):
    #     dmp_high_deg, dmp_low_deg = [], []
    #     for j in dict_dmp.keys():
    #         if (dict_dmp[j] == i) & (j in idx_high_deg):
    #             dmp_high_deg.append(j)
    #         elif (dict_dmp[j] == i) & (j in idx_low_deg):
    #             dmp_low_deg.append(j)
    #         else:
    #             continue
    #     plot_dmp.update({i: [len(dmp_high_deg), len(dmp_low_deg)]})
    
    
    # for d in deg_unique:
    #     nodes = torch.where((deg == d) & torch.isin(torch.arange(data.num_nodes), idx_nodes))[0]
    #     nodes = list(map(lambda x: x.item(), nodes))
    #     amp_list = [dict_amp[n] for n in nodes]
    #     dmp_list = [dict_dmp[n] for n in nodes]
    #     dict_amp.update({int(d): amp_list})
    #     dict_dmp.update({int(d): dmp_list})
    # Prepare and plot stacked proportional bar charts for AMP and DMP
    # name = getattr(
    #     dataset,
    #     "name",
    #     cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset",
    # )
    # def plot_stacked_prop(dct, title_prefix, out_fname_base):
    #     """
    #     dct: mapping key -> [count_high_deg, count_low_deg]
    #     Plots stacked proportions as percentages, annotates absolute counts only.
    #     """
    #     if not dct:
    #         logging.warning(f"No data for {title_prefix}, skipping plot.")
    #         return
    #     # Sort keys: numeric ascending, treat inf as last
    #     def sort_key(k):
    #         try:
    #             if k == float("inf"):
    #                 return (float("inf"),)
    #             return (float(k),)
    #         except Exception:
    #             # fallback to string ordering
    #             return (str(k),)
    #     keys = sorted(dct.keys(), key=sort_key)
    #     highs = np.array([dct[k][0] for k in keys], dtype=float)
    #     lows = np.array([dct[k][1] for k in keys], dtype=float)
    #     totals = highs + lows
    #     # avoid division by zero => proportions 0 when totals==0
    #     prop_high = np.where(totals > 0, highs / totals, 0.0)
    #     prop_low = np.where(totals > 0, lows / totals, 0.0)
    #     # convert to percentage
    #     pct_high = prop_high * 100.0
    #     pct_low = prop_low * 100.0
    #     x = np.arange(len(keys))
    #     sns.set_style("whitegrid")
    #     # Figure size scales with number of keys but bounded reasonably
    #     width_per_key = 0.7
    #     fig_w = max(8, len(keys) * width_per_key)
    #     fig_h = 6
    #     fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    #     palette = sns.color_palette("muted")
    #     color_low = palette[0]
    #     color_high = palette[1]
    #     bar_width = 0.6
    #     bars_low = ax.bar(x, pct_low, color=color_low, label="Low-deg (%)", width=bar_width, edgecolor="k", alpha=0.9)
    #     bars_high = ax.bar(x, pct_high, bottom=pct_low, color=color_high, label="High-deg (%)", width=bar_width, edgecolor="k", alpha=0.9)
    #     # X tick labels: format keys, show ∞ for inf
    #     def fmt_key(k):
    #         if k == float("inf"):
    #             return "∞"
    #         return str(k)
    #     xtick_labels = [fmt_key(k) for k in keys]
    #     ax.set_xticks(x)
    #     ax.set_xticklabels(xtick_labels, rotation=40, ha="right")
    #     # Y-axis as percentage with ticks at sensible intervals
    #     ax.set_ylim(0, 100)
    #     yticks = np.arange(0, 101, 10)
    #     ax.set_yticks(yticks)
    #     ax.set_ylabel("Proportion (%)")
    #     ax.set_xlabel(f"AMP Coefficient: {getattr(cfg.dataset, 'amp_dmp_coeff', 'n/a')}" if "AMP" in title_prefix else f"DMP Coefficient : {getattr(cfg.dataset, 'amp_dmp_coeff', 'n/a')}")
    #     ax.set_title(f"{title_prefix}", fontsize=12)
    #     # Add grid
    #     ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    #     # Place legend outside plot on the right to avoid overlapping the last bar
    #     # leave room on the right for the legend
    #     fig.subplots_adjust(right=0.72, top=0.92)
    #     # Build legend and include degree threshold entry
    #     try:
    #         handles, labels = ax.get_legend_handles_labels()
    #         thresh_label = f"Degree threshold: {getattr(cfg.dataset, 'threshold', 'n/a')}"
    #         thresh_patch = Patch(facecolor="white", edgecolor="none", label=thresh_label)
    #         ax.legend(handles + [thresh_patch], labels + [thresh_label], loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0, frameon=True)
    #     except Exception:
    #         ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0, frameon=True)
    #     # Annotate each stacked bar with absolute totals above the bar only.
    #     for i, (b_low, b_high, h_cnt, l_cnt, tot) in enumerate(
    #         zip(bars_low, bars_high, highs, lows, totals)
    #     ):
    #         # place annotation slightly above the stacked bar but avoid exceeding axis top
    #         y_val = pct_low[i] + pct_high[i] + 2.5  # slight offset above the bar
    #         y_val = min(y_val, 98.0)  # keep inside plot area to avoid overlaps with legend/top
    #         ax.text(
    #             b_low.get_x() + b_low.get_width() / 2.0,
    #             y_val,
    #             f"n={int(tot)}",
    #             ha="center",
    #             va="bottom",
    #             fontsize=7,
    #             color="black",
    #         )
    #     # Reduce clutter: if many keys, reduce x tick label fontsize
    #     if len(keys) > 20:
    #         for lbl in ax.get_xticklabels():
    #             lbl.set_fontsize(7)
    #     plt.tight_layout()
    #     # Save both png and svg for quality/scalability
    #     out_png = out_fname_base if out_fname_base.endswith(".png") else out_fname_base + ".png"
    #     out_svg = out_png.replace(".png", ".svg")
    #     try:
    #         plt.savefig(out_png, bbox_inches="tight", dpi=180)
    #         plt.savefig(out_svg, bbox_inches="tight")
    #     except Exception as e:
    #         logging.warning(f"Failed to save {out_png}/{out_svg}: {e}")
    #     plt.close(fig)
    # plot_stacked_prop(plot_amp, "Distribution of AMP coefficient", f"{name}_amp_prop_stackedbar.png")
    # plot_stacked_prop(plot_dmp, "Distribution of DMP coefficient", f"{name}_dmp_prop_stackedbar.png")

def compute_amp_dmp(node_idx, cur_hop_idx, dict_amp, dict_dmp, idx_train, data):
    self_label = data.y[node_idx].item()
    num_nonself_labels = torch.where(data.y[cur_hop_idx] != self_label)[0].shape[0]
    num_self_labels = torch.where(data.y[cur_hop_idx] == self_label)[0].shape[0]  #- 1 #exclude the node itself
    
    if num_self_labels == 0:
        dict_amp.update({node_idx.item(): float('inf')})
    elif num_nonself_labels > 0:
        dict_amp.update({node_idx.item() : round(num_nonself_labels / num_self_labels)})
    else:
        dict_amp.update({node_idx.item(): 0})
    
    idx_true_cur_hop = torch.where(torch.isin(cur_hop_idx, idx_train))[0]
    idx_cur_train = cur_hop_idx[idx_true_cur_hop]
    if len(idx_cur_train) > 0:
        notself_label_cnt = torch.where(data.y[node_idx] != data.y[idx_cur_train])[0].shape[0]
        if notself_label_cnt == len(idx_cur_train):
            dict_dmp.update({node_idx.item(): 1})
        else:
            dict_dmp.update({node_idx.item(): 0})
    else:
        dict_dmp.update({node_idx.item(): 0}) # What if no training nodes in k-hop neighborhood? DMP=0 or undefined?

    return dict_amp, dict_dmp

def eval_amp_dmp(K, dataset):
    data = dataset._data
    idx_train = torch.where(data.cc_train_mask)[0]
    idx_val = torch.where(data.cc_val_mask)[0]
    idx_test = torch.where(data.cc_test_mask)[0]

    # idx_nodes = torch.cat((idx_train, idx_val, idx_test), dim=0)
    idx_nodes = idx_test
    dict_amp, dict_dmp = {}, {}
    
    for i in idx_nodes:
        k_hop_nodes = []
        node_mask = torch.as_tensor([False] * dataset._data.num_nodes)
        node_mask[i] = True
        for k in range(1, K+1):
            loader = NeighborLoader(
                data=dataset._data,
                num_neighbors=[-1] * k,
                batch_size=1,    
                input_nodes=node_mask,
            )
            batch = next(iter(loader))
            cur_hop_idx = list(map(lambda x: x.item(), batch.n_id[1:]))
    
            if cfg.dataset.use_khop_exclusive:
                if k > 1:
                    k_hop_nodes[-1] = k_hop_nodes[-1].tolist()
                cur_hop_idx = list(set(cur_hop_idx) - set(list(chain.from_iterable(k_hop_nodes))))
                cur_hop_idx = torch.tensor(cur_hop_idx)
                k_hop_nodes.append(cur_hop_idx)

                if k == K:
                    dict_amp, dict_dmp = compute_amp_dmp(i, cur_hop_idx, dict_amp, dict_dmp, idx_train, data)
            else:
                if k == K:
                    cur_hop_idx = torch.tensor(cur_hop_idx)
                    dict_amp, dict_dmp = compute_amp_dmp(i, cur_hop_idx, dict_amp, dict_dmp, idx_train, data)

    dataset._data.dict_amp = dict_amp
    dataset._data.dict_dmp = dict_dmp

    # plot_amp_dmp_vs_degree(dataset) 
    
            
def plot_totoro_distribution(dataset):
    data = dataset._data
    train_idx = torch.where(data.cc_train_mask)[0]
    test_idx = torch.where(data.cc_test_mask)[0]

    if train_idx.numel() == 0:
        logging.warning("No training nodes in connected component; skipping totoro/degree plot.")
        return

    totoro_vals = np.asarray(data.totoro_vals)
    
    # Degrees for the same training nodes
    deg = degree(data.edge_index[1], data.x.size(0), dtype=data.x.dtype)
    deg_train = deg[train_idx].cpu().numpy()
    deg_test = deg[test_idx].cpu().numpy()

    unique_deg = np.unique(deg_train)
    # unique_deg = np.unique(deg)
    # unique_deg = np.unique(deg_test)

    dict_deg_totoro = {int(d): [] for d in unique_deg}
    
    for i in unique_deg:
        idx = np.where((deg == i) & data.cc_train_mask)[0]
        # idx = np.where(deg == i)[0]
        # idx = np.where((deg == i) & data.cc_test_mask)[0]
        dict_deg_totoro[int(i)] = totoro_vals[idx].tolist()

    # Prepare degree-sorted data for boxplot
    items = sorted(dict_deg_totoro.items(), key=lambda x: int(x[0]))
    labels = []
    box_data = []
    for deg, vals in items:
        if vals and len(vals) > 0:
            box_data.append([float(x) for x in vals])
            labels.append(str(deg))
    # breakpoint()
    if not box_data:
        logging.warning("dict_deg_totoro is empty or contains no values; skipping totoro boxplot.")
    else:
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 6))
        ax.boxplot(box_data, labels=labels, patch_artist=True, showfliers=False)
        ax.set_xlabel("Degree")
        ax.set_ylabel("Totoro value")
        ax.set_title("Degree-wise totoro values (train nodes)")
        plt.xticks(rotation=45)
        plt.tight_layout()

        name = getattr(
            dataset,
            "name",
            cfg.dataset.name if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "name") else "dataset",
        )
        out_fname = f"{name}_degree_wise_totoro_boxplot.png"
        try:
            plt.savefig(out_fname, bbox_inches="tight", dpi=150)
        except Exception as e:
            logging.warning(f"Failed to save totoro boxplot to {out_fname}: {e}")
        plt.close(fig)

    

def load_dataset_master(format, name, dataset_dir):
    """
    Master loader that controls loading of all datasets, overshadowing execution
    of any default GraphGym dataset loader. Default GraphGym dataset loader are
    instead called from this function, the format keywords `PyG` and `OGB` are
    reserved for these default GraphGym loaders.

    Custom transforms and dataset splitting is applied to each loaded dataset.

    Args:
        format: dataset format name that identifies Dataset class
        name: dataset name to select from the class identified by `format`
        dataset_dir: path where to store the processed dataset

    Returns:
        PyG dataset object with applied perturbation transforms and data splits
    """
    if format.startswith("PyG-"):
        pyg_dataset_id = format.split("-", 1)[1]
        dataset_dir = osp.join(dataset_dir, pyg_dataset_id)

        if pyg_dataset_id == "Planetoid":
            dataset = Planetoid(dataset_dir, name)

 
        elif pyg_dataset_id == "WikipediaNetwork":
            if name == "crocodile":
                raise NotImplementedError(f"crocodile not implemented yet")
            dataset = WikipediaNetwork(dataset_dir, name)

        else:
            raise ValueError(f"Unexpected PyG Dataset identifier: {format}")

    # GraphGym default loader for Pytorch Geometric datasets
    elif format == "PyG":
        dataset = load_pyg(name, dataset_dir)

    elif format == "synthetic":
        if name == "RingTransfer":
            dataset = RingTransferDataset(
                num_graphs=cfg.ring_dataset.num_graphs,
                num_nodes=cfg.ring_dataset.num_nodes,
                num_classes=cfg.ring_dataset.num_classes,
            )
        else:
            ValueError(f"Unknown data format/name: {format}, {name}")
    else:
        raise ValueError(f"Unknown data format: {format}")

    if cfg.sdrf.use:
        from gdl.data import SDRFDataset

        tmp = SDRFDataset(max_steps=5)
        dataset = tmp.process()

    multi_hop_stages = [
        "sp_gnn",
        "drew_gnn",
        "k_gnn",
    ]
    multi_hop_models = ["drew_gated_gnn", "drew_gin", "drew_gcn"]
    use_drew = any(
        [
            (cfg.gnn.stage_type in multi_hop_stages),
            ("delay" in cfg.gnn.stage_type),
            (cfg.model.type in multi_hop_models),
        ]
    )

    if cfg.use_edge_labels:
        edge_labels = get_edge_labels(dataset)
        is_edge_str = "_edge_types"
        edge_types = [
            int(torch.unique(edge_labels)[i])
            for i in range(len(torch.unique(edge_labels)))
        ]
        n_digits = len(str(max(edge_types)))
        cfg.edge_types = [str(i).zfill(n_digits) for i in edge_types]
    else:
        edge_labels = None
        is_edge_str = ""
    if use_drew:
        k_max = min(cfg.gnn.layers_mp, cfg.k_max)
        set_rewire_idx(dataset)
        # deg_vs_label(dataset)
        # breakpoint()
        # compute_ppr(dataset)
        # compute_lps(dataset)
        dataset = make_k_hop_edges(dataset, k_max, format, name)
        make_rewired_edges(dataset)
        logging.info(f" No. of low-degree nodes to rewire: {dataset.data.rewire_mask.sum()}")
    else:
        set_rewire_idx(dataset)
        # deg_vs_label(dataset)
    
    
    # label_deg_groups(dataset, split='train')
    # plot_generalized_degree_distribution(dataset)
    
    eval_amp_dmp(cfg.dataset.amp_dmp_coeff, dataset)
    # labelled_distance(dataset)
    # breakpoint()
    # eval_imb_ratio(dataset)
    get_totoro_values(dataset)
    aggregate_totoro_values(dataset)
    degree_vs_totoro(dataset)
    # plot_totoro_distribution(dataset)
    # plot_degree_distribution_train(dataset)
    
    make_deg_groups(dataset)
    log_loaded_dataset(dataset, format, name)

    # Precompute necessary statistics for positional encodings.
    pe_enabled_list = []
    for key, pecfg in cfg.items():
        if key.startswith("posenc_") and pecfg.enable:
            pe_name = key.split("_", 1)[1]
            pe_enabled_list.append(pe_name)
            if hasattr(pecfg, "kernel"):
                # Generate kernel times if functional snippet is set.
                if pecfg.kernel.times_func:
                    pecfg.kernel.times = list(eval(pecfg.kernel.times_func))
                logging.info(
                    f"Parsed {pe_name} PE kernel times / steps: "
                    f"{pecfg.kernel.times}"
                )
    if pe_enabled_list:
        start = time.perf_counter()
        logging.info(
            f"Precomputing Positional Encoding statistics: "
            f"{pe_enabled_list} for all graphs..."
        )
        # Estimate directedness based on 10 graphs to save time.
        is_undirected = all(d.is_undirected() for d in dataset[:10])
        logging.info(f"  ...estimated to be undirected: {is_undirected}")
        pre_transform_in_memory(
            dataset,
            partial(
                compute_posenc_stats,
                pe_types=pe_enabled_list,
                is_undirected=is_undirected,
                cfg=cfg,
            ),
            show_progress=True,
        )
        elapsed = time.perf_counter() - start
        timestr = (
            time.strftime("%H:%M:%S", time.gmtime(elapsed)) + f"{elapsed:.2f}"[-3:]
        )
        logging.info(f"Done! Took {timestr}")

    # Set standard dataset train/val/test splits
    if hasattr(dataset, "split_idxs"):
        set_dataset_splits(dataset, dataset.split_idxs)
        delattr(dataset, "split_idxs")

    # Verify or generate dataset train/val/test splits
    prepare_splits(dataset)

    # Precompute in-degree histogram if needed for PNAConv.
    if cfg.gt.layer_type.startswith("PNAConv") and len(cfg.gt.pna_degrees) == 0:
        cfg.gt.pna_degrees = compute_indegree_histogram(
            dataset[dataset.data["train_graph_index"]]
        )

    return dataset


register_loader("custom_master_loader", load_dataset_master)


def compute_indegree_histogram(dataset):
    """Compute histogram of in-degree of nodes needed for PNAConv.

    Args:
        dataset: PyG Dataset object

    Returns:
        List where i-th value is the number of nodes with in-degree equal to `i`
    """
    from torch_geometric.utils import degree
    
    deg = torch.zeros(1000, dtype=torch.long)
    max_degree = 0
    for data in dataset:
        d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
        max_degree = max(max_degree, d.max().item())
        deg += torch.bincount(d, minlength=deg.numel())
    return deg.numpy().tolist()[: max_degree + 1]




def join_dataset_splits(datasets):
    """Join train, val, test datasets into one dataset object.

    Args:
        datasets: list of 3 PyG datasets to merge

    Returns:
        joint dataset with `split_idxs` property storing the split indices
    """
    assert len(datasets) == 3, "Expecting train, val, test datasets"
    n1, n2, n3 = len(datasets[0]), len(datasets[1]), len(datasets[2])
    data_list = (
        [datasets[0].get(i) for i in range(n1)]
        + [datasets[1].get(i) for i in range(n2)]
        + [datasets[2].get(i) for i in range(n3)]
    )

    datasets[0]._indices = None
    datasets[0]._data_list = data_list
    datasets[0].data, datasets[0].slices = datasets[0].collate(data_list)
    split_idxs = [
        list(range(n1)),
        list(range(n1, n1 + n2)),
        list(range(n1 + n2, n1 + n2 + n3)),
    ]
    datasets[0].split_idxs = split_idxs

    return datasets[0]



def digl_tf_wrapper(f):
    """For DIGL transformation; skipping over graphs with no edges"""

    def wrapper(x):
        if x.edge_index.shape[-1] == 0:
            print("Edgeless graph skipped.")
            if x.edge_attr is None:
                x = Data(
                    edge_index=x.edge_index,
                    x=x.x,
                    edge_index_labeled=x.edge_index_labeled,
                    edge_label=x.edge_label,
                    edge_attr=torch.tensor([]),
                )
            return x
        else:
            return f(x)

    return wrapper

