from typing import Optional, Tuple, Union

import torch
from torch import Tensor
import logging
import numpy as np
import networkx as nx
from torch_geometric.utils import to_networkx

from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch_geometric.graphgym.loader import load_dataset
from torch_geometric.graphgym.cmd_args import parse_args
from torch_geometric.graphgym.config import (cfg, dump_cfg,
                                             set_cfg, load_cfg)
from torch_geometric import seed_everything
from graphgps.loader import master_loader
from torch_scatter import scatter_add
from torch_geometric.graphgym.loader import index2mask
import numpy as np
import matplotlib.pyplot as plt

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

class StructureMetrics(object):
    def __init__(self, alpha=0.1):
        super(StructureMetrics, self).__init__()
        self.alpha = alpha

    def add_remaining_self_loops(self,
        edge_index: Tensor, edge_attr: OptTensor = None,
        fill_value: Union[float, Tensor, str] = None,
        num_nodes: Optional[int] = None) -> Tuple[Tensor, OptTensor]:
        """Adds self-loops to the given edge indices"""
        
        loop_index = torch.arange(0, num_nodes, dtype=torch.long, device=edge_index.device)
        
        mask = edge_index[0] != edge_index[1]
        loop_index = loop_index.unsqueeze(0).repeat(2, 1)
    
        if edge_attr is not None:
            if fill_value is None:
                loop_attr = edge_attr.new_full((num_nodes, ) + edge_attr.size()[1:], 1.)
    
            elif isinstance(fill_value, float):
                loop_attr = edge_attr.new_full((num_nodes, ) + edge_attr.size()[1:],
                                                fill_value)
            else:
                raise AttributeError("No valid 'fill_value' provided")
    
            inv_mask = ~mask
            loop_attr[edge_index[0][inv_mask]] = edge_attr[inv_mask]
    
            edge_attr = torch.cat([edge_attr[mask], loop_attr], dim=0)
    
        edge_index = torch.cat([edge_index[:, mask], loop_index], dim=1)
        return edge_index, edge_attr
    
    def process_data(self):
        self.data = load_dataset().data

        A = lambda k: self.data.edge_index[:, self.data.edge_attr == k]  # k-hop adj matrix
        
        self.data.num_classes = self.data.y.max().item() + 1
        edge_index_cc = [ei for ei in A(1).t() if ei[1].item() in torch.where(self.data.cc_mask)[0]]
        self.edge_index_cc = torch.as_tensor(
            list(map(lambda x: x.tolist(), edge_index_cc))).t()
        
        # Reset the values in edge_index to be consecutive starting from 0
        unique_nodes = torch.unique(self.edge_index_cc)
        self.num_nodes = unique_nodes.shape[0]
        node_id_map = {old.item(): new for new, old in enumerate(unique_nodes)}

        edge_index = self.edge_index_cc.clone()
        for i in range(edge_index.size(1)):
            edge_index[0, i] = node_id_map[edge_index[0, i].item()]
            edge_index[1, i] = node_id_map[edge_index[1, i].item()]
        
        self.nx_graph = to_nx_graph(edge_index=edge_index, to_undirected=True)
        
        fill_value = 1.0
        edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
        edge_index, tmp_edge_weight = self.add_remaining_self_loops(
                edge_index, edge_weight, fill_value, self.num_nodes
            )
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight

        row, col = edge_index[0], edge_index[1]
        
        self.deg = scatter_add(edge_weight, col, dim=0, dim_size=self.num_nodes)
        deg_copy = self.deg.clone()
        deg_inv_sqrt = deg_copy.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)
        
        A_tilde = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        self.A_tilde = torch.sparse_coo_tensor(
                edge_index, A_tilde, size=(self.num_nodes, self.num_nodes)
        ).to_dense()
        
        
    def compute_ppr(self):
        alpha = self.alpha
        A_tilde = self.A_tilde
        I = torch.eye(self.num_nodes).to(A_tilde)
    
        return alpha * torch.inverse(I - (1-alpha) * A_tilde)


    def compute_closeness_centrality(self):
        # Compute the closeness centrality for each node
        closeness_centrality = nx.closeness_centrality(self.nx_graph)

        deg = self.deg - 1 # removing self loops

        cc_dict = {}
        deg_list = []
        cc_test_idx = np.where(self.data.cc_test_mask)[0]
        unique_nodes = torch.unique(self.edge_index_cc)
        node_id_map = {old.item(): new for new, old in enumerate(unique_nodes)}
        mapped_cc_test_idx = [node_id_map[idx] for idx in cc_test_idx if idx in node_id_map]
        
        for n, d in enumerate(deg.unique()):
            deg_list.append([i for i in mapped_cc_test_idx if deg[i] == d])
            if deg_list[n] == []:
                continue
            # lps_dict.update({d.item():lps[deg_list[n]].squeeze().sum().item()})
            cc_dict.update({d.item():[closeness_centrality[key] for key in deg_list[n]]}) 

        degrees = list(cc_dict.keys())
        cc_values = list(cc_dict.values())

        # Sort degrees and corresponding lps_values for better visualization
        sorted_pairs = sorted(zip(degrees, cc_values), key=lambda x: x[0])
        sorted_degrees, sorted_cc_values = zip(*sorted_pairs)

        # Convert tensors to numpy arrays for boxplot
        cc_values_np = [v.cpu().numpy() if isinstance(v, torch.Tensor) else np.array(v) for v in sorted_cc_values]

        plt.figure(figsize=(max(8, len(sorted_degrees) * 0.7), 6))
        box = plt.boxplot(
            cc_values_np,
            positions=sorted_degrees,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color='black', linewidth=2),
            boxprops=dict(facecolor='#1f77b4', alpha=0.6),
        )
        plt.xticks(sorted_degrees, rotation=45, fontsize=10)
        plt.xlabel('Node Degree', fontsize=14)
        plt.ylabel(f'Closeness Centrality_{cfg.dataset.name}', fontsize=14)
        plt.title('CC Distribution by Node Degree', fontsize=16)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout(pad=2)
        plt.savefig(f'figures/cc_by_degree_boxplot_{cfg.dataset.name}.png', dpi=200)
        plt.close()


    def compute_eigen_centrality(self):
        centrality = nx.eigenvector_centrality(self.nx_graph)
        breakpoint()
        deg = self.deg - 1 # removing self loops

    def compute_spd(self):
        nx_graph = to_networkx(to_undirected=True, remove_self_loops=True)
        breakpoint()
        spd = dict(nx.all_pairs_shortest_path_length(nx_graph))
    
    def compute_lps(self):
        # data, A_tilde, deg, edge_index_cc = self.get_data()
        P = self.compute_ppr()
        
        deg = self.deg - 1 # removing self loops

        train_label_idx = np.where(self.data.cc_train_mask)[0]
        train_label_mask = index2mask(train_label_idx, P.size(1))
        train_label_mask = train_label_mask.reshape([-1, 1]).float()

        lps = torch.mm(P, train_label_mask)

        cc_test_idx = np.where(self.data.cc_test_mask)[0]
        # Map cc_test_idx to new node indices using node_id_map from get_data()
        unique_nodes = torch.unique(self.edge_index_cc)
        node_id_map = {old.item(): new for new, old in enumerate(unique_nodes)}
        mapped_cc_test_idx = [node_id_map[idx] for idx in cc_test_idx if idx in node_id_map]
        
        lps_dict = {}
        deg_list = []
        # breakpoint()
        for n, d in enumerate(deg.unique()):
            deg_list.append([i for i in mapped_cc_test_idx if deg[i] == d])
            if deg_list[n] == []:
                continue
            # lps_dict.update({d.item():lps[deg_list[n]].squeeze().sum().item()})
            lps_dict.update({d.item():lps[deg_list[n]].squeeze()})
            # lps_dict[d.item()] = lps_dict[d.item()] / max(1, len(deg_list[n]))
    
        degrees = list(lps_dict.keys())
        lps_values = list(lps_dict.values())

        # Determine the full range of degrees
        min_degree = int(min(degrees))
        max_degree = int(max(degrees))
        full_degrees = list(range(min_degree, max_degree + 1))

        # Prepare lps_values for all degrees in the range, using empty lists for missing degrees
        lps_values_full = []
        for d in full_degrees:
            if d in lps_dict:
                v = lps_dict[d]
                arr = v.cpu().numpy() if isinstance(v, torch.Tensor) else np.array(v)
                lps_values_full.append(arr)
            else:
                lps_values_full.append(np.array([]))  # empty for missing degree

        # Limit the figure width to a reasonable maximum (e.g., 16 inches)
        fig_width = min(16, max(8, len(full_degrees) * 0.5))
        plt.figure(figsize=(fig_width, 6))
        box = plt.boxplot(
            lps_values_full,
            positions=full_degrees,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color='black', linewidth=2),
            boxprops=dict(facecolor='#1f77b4', alpha=0.6),
        )
        plt.xticks(full_degrees, rotation=45, fontsize=10)
        plt.xlabel('Node Degree', fontsize=14)
        plt.ylabel('LPS', fontsize=14)
        plt.title(f'LPS Distribution by Node Degree {cfg.dataset.name}', fontsize=16)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout(pad=2)
        plt.savefig(f'figures/lps_by_degree_boxplot_{cfg.dataset.name}.png', dpi=200)
        plt.close()

        return lps
    

if __name__ == '__main__':
    args = parse_args()
    # Load config file
    set_cfg(cfg)
    cfg.run_dir = cfg.out_dir # prevents error when loading config.yaml file generated from run
    load_cfg(cfg, args)
    dump_cfg(cfg)
    seed_everything(cfg.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    sm = StructureMetrics(alpha=0.1)
    sm.process_data()
    # ec = sm.compute_eigen_centrality()
    lps = sm.compute_lps()
    cc = sm.compute_closeness_centrality()
