import torch
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import (register_node_encoder,
                                               register_edge_encoder)
import torch_geometric.nn as pyg_nn
"""
=== Description of the Cora dataset === 
Each graph is a tuple (x, edge_attr, edge_index, y)
Shape of x : [num_nodes, 1433]
Shape of edge_index : [2, num_edges]
Shape of y : [num_nodes]
"""

# TODO: Add support for other datasets
Cora_node_input_dim = 1433

class CoraNodeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.dim_in = Cora_node_input_dim
        # TODO: Introduce a config for this (cfg.gnn.node_encoder_type)
        if cfg.model.type == 'drew_gcn':
            self.encoder = pyg_nn.GCNConv(self.dim_in, emb_dim)
        else:
            self.encoder = torch.nn.Linear(self.dim_in, emb_dim)
        breakpoint()
        self.encoder = torch.nn.Linear(self.dim_in, emb_dim)

    def forward(self, batch):
        # if cfg.model.type == 'drew_gcn':
        #     # breakpoint()
        #     A = lambda k: batch.edge_index[:, batch.edge_attr == k]  # k-hop adj matrix
        #     # For DRew-GCN, we use GCNConv which expects edge_index
        #     batch.x = self.encoder(batch.x, A(1))
        # else:
        #     batch.x = self.encoder(batch.x)
        batch.x = self.encoder(batch.x)

        return batch

register_node_encoder('CoraNode', CoraNodeEncoder)
