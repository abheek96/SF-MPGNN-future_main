import torch.nn as nn

from torch_geometric.graphgym.register import register_head


class NodeHead(nn.Module):
    '''Head of GNN, node prediction'''
    def __init__(self, dim_in, dim_out):
        super(NodeHead, self).__init__()
        self.layer_post_mp = nn.Linear(dim_in, dim_out, bias=True)

    def _apply_index(self, batch):
        return batch.x[batch.node_label_index], \
                batch.y[batch.node_label_index]
        # if batch.node_label_index.shape[0] == batch.node_label.shape[0]:
        #     return batch.x[batch.node_label_index], batch.node_label
        # else:
        #     return batch.x[batch.node_label_index], \
        #         batch.node_label[batch.node_label_index]

    def forward(self, batch):
        batch.x = self.layer_post_mp(batch.x)
        pred, label = self._apply_index(batch)
        return pred, label


register_head('node_head', NodeHead)
