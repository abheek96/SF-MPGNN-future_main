import torch
import numpy as np
from torch_geometric.utils import to_dense_adj, dense_to_sparse
from tqdm import tqdm
from torch_geometric.graphgym.config import cfg
import os
from os.path import join, exists
from torch_geometric.data import Data
from torch_geometric.loader.neighbor_loader import NeighborLoader
from itertools import chain


def make_k_hop_edges(dataset, K, format, name):
    print(
        "Stage type %s, model type %s, using %d-hops"
        % (cfg.gnn.stage_type, cfg.model.type, K)
    )
    # get k-hop edge amended dataset - either load or make it
    filedir = join(cfg.dataset.dir, "k_hop_indices")
    if not exists(filedir):
        os.makedirs(filedir)
    
    if format == "PyG":
        extra = ""
        file_exists = [
            exists(join(filedir, f"{name}_k={k}.pt")) for k in range(1, K + 1)
        ]  # list of K bools
        if not all(file_exists):  # checks all files are there
            last_nonexistent_file = (
                max(loc for loc, val in enumerate(file_exists) if val == False) + 1
            )
            print(
                "Edge index file(s) not found for %s_k=%02d (or lower); making file(s) now..."
                % (name, last_nonexistent_file)
            )
            compute_k_hop_edges(
                dataset, K, filedir, format, name
            )  # if they don't, make them

    # load files
    all_graphs, labels = [], []
    print("Loading k-hop data files...")
    for k in tqdm(range(1, K + 1)):
        if format == "PyG":
            filepath = join(filedir, f"{name}_k={k}.pt")
            idx_khop = torch.load(filepath, weights_only=False)
            idx_khop = torch.as_tensor(idx_khop)
            # idx_khop = torch.as_tensor(idx_khop.transpose())
            labels.append([1 * k] * idx_khop.shape[-1])
            if k == 1:
                edge_idx = dataset.data.edge_index
                continue
            edge_idx = torch.cat((edge_idx, idx_khop), dim=1)

            
    labels = list(chain.from_iterable(labels))
    labels = torch.tensor(labels, dtype=torch.long)
    dataset.data.edge_index = edge_idx
    dataset.data.edge_attr = labels

    return dataset


def compute_k_hop_edges(dataset, K, filedir, format, name, extra=""):
    """take regular dataset, save k-hop edges"""
    # we're saving a list of k-hop edge indices
    edge_indices = dataset.data.edge_index
    if format == "PyG":
        k_hop_idx = [[]] * K
        for i in range(dataset._data.num_nodes):
            # if K == 3:
            #     if i > 2222:
            #         breakpoint()
            k_hop_nodes = []
            node_mask = torch.as_tensor([False] * dataset._data.num_nodes)
            node_mask[i] = True
            for k in range(1, K + 1):
                loader = NeighborLoader(
                    data=dataset._data,
                    num_neighbors=[-1] * k,
                    batch_size=1,
                    input_nodes=node_mask,
                )
                batch = next(iter(loader))
                
                if k == 1:
                    hop_idx = batch.n_id[1:].tolist()
                    k_hop_nodes.append(hop_idx)
                    continue
                
                # TODO: select top k k-hop nodes with the highest lps
                
                # HINT: If a node is not part of one of the largest CC, it will not have any k-hop neighbors
                # if  batch.n_id[1:].tolist() == k_hop_nodes[0]: # k_hop_nodes[0] is the 1-hop neighbors, K-hop nodes start at index 1 of batch.n_id
                if not batch.n_id[len(list(chain.from_iterable(k_hop_nodes)))+1:].tolist():
                    # breakpoint()
                    print(
                        "Node %d has no %d-hop neighbors, skipping..." % (i, k)
                    )
                    continue
                else:
                    hop_idx = batch.n_id[len(list(chain.from_iterable(k_hop_nodes)))+1:].tolist()

                if cfg.dataset.rewire_lps:
                    if len(hop_idx) > 2:
                        hop_lps = [hop_idx[i] for i in torch.topk(dataset._data.lps[hop_idx], 2)[1]]
                        hop_idx = hop_lps

                k_hop_nodes.append(
                    [
                        i
                        for i in hop_idx
                        if i not in list(chain.from_iterable(k_hop_nodes))
                    ]
                )
            
            for k in range(K):
                k_hop_idx[k] = k_hop_idx[k] + [
                    list(x)
                    for x in list(zip([i] * len(k_hop_nodes[k]), k_hop_nodes[k]))
                ]
                if len(k_hop_nodes) == k + 1:
                    break
        k_hop_idx = [np.asarray(item).transpose() for item in k_hop_idx]

        for k, ei_k in enumerate(k_hop_idx, 1):
            filepath = join(filedir, f"{name}_k={k}.pt")
            if not exists(filepath):
                print("Saving edge indices for k=%d to %s..." % (k, filepath))
                torch.save(ei_k, filepath)
