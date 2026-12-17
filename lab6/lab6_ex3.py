import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv  # GCNConv = Graph Convolutional Network convolution layer
from torch_geometric.utils.convert import from_scipy_sparse_matrix
from sklearn.metrics import roc_auc_score

torch.manual_seed(0)

d = sio.loadmat("ACM.mat")
X = torch.tensor(d["Attributes"].toarray(), dtype=torch.float32)
A = torch.tensor(d["Network"].toarray(), dtype=torch.float32)
y = d["Label"].ravel()
edge_index, _ = from_scipy_sparse_matrix(d["Network"])


class Encoder(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.c1 = GCNConv(d_in, 128)
        self.c2 = GCNConv(128, 64)

    def forward(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        return F.relu(self.c2(h, edge_index))


class AttrDecoder(nn.Module):
    def __init__(self, d_out):
        super().__init__()
        self.c1 = GCNConv(64, 128)
        self.c2 = GCNConv(128, d_out)

    def forward(self, z, edge_index):
        h = F.relu(self.c1(z, edge_index))
        return self.c2(h, edge_index)


class StructDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = GCNConv(64, 64)

    def forward(self, z, edge_index):
        z = F.relu(self.c1(z, edge_index))
        return z @ z.T


# Graph AutoEncoder
class GAE(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.enc = Encoder(d_in)
        self.attr_dec = AttrDecoder(d_in)
        self.struct_dec = StructDecoder()

    def forward(self, x, edge_index):
        z = self.enc(x, edge_index)
        return self.attr_dec(z, edge_index), self.struct_dec(z, edge_index)


def loss_fn(X, X_hat, A, A_hat, alpha=0.8):
    return alpha * ((X - X_hat) ** 2).sum() + (1 - alpha) * ((A - A_hat) ** 2).sum()


def node_scores(X, X_hat, A, A_hat, alpha=0.8):
    return alpha * ((X - X_hat) ** 2).sum(1) + (1 - alpha) * ((A - A_hat) ** 2).sum(1)


model = GAE(X.shape[1])
opt = torch.optim.Adam(model.parameters(), lr=0.004)

for epoch in range(11):
    opt.zero_grad()
    X_hat, A_hat = model(X, edge_index)
    loss = loss_fn(X, X_hat, A, A_hat)
    loss.backward()
    opt.step()
    if epoch % 5 == 0:
        with torch.no_grad():
            s = node_scores(X, X_hat, A, A_hat)
            print(f"epoch {epoch}; loss {loss.item()}; ROC AUC {roc_auc_score(y, s)}", flush=True)
