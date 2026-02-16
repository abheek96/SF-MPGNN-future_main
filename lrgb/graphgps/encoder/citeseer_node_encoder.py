import torch
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import (register_node_encoder,
                                               register_edge_encoder)

"""
=== Description of the Cora dataset === 
Each graph is a tuple (x, edge_attr, edge_index, y)
Shape of x : [num_nodes, 3703]
Shape of edge_index : [2, num_edges]
Shape of y : [num_nodes]
"""

CiteSeer_node_input_dim = 3703

class CiteSeerNodeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.encoder = torch.nn.Linear(CiteSeer_node_input_dim, emb_dim)

    def forward(self, batch):
        batch.x = self.encoder(batch.x)

        return batch

register_node_encoder('CiteSeerNode', CiteSeerNodeEncoder)
