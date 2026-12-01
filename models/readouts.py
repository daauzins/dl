"""Readout heads: map molecule embeddings [batch, in_dim] to predictions [batch, n_targets].

To add a head, write a class taking (in_dim, n_targets, **options), register it in
READOUTS and add conf/readout/<name>.yaml. Use it with e.g. readout=<name>."""
import torch
from torch import nn



class LinearReadout(nn.Module):
    def __init__(self, in_dim, n_targets):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_targets)

    def forward(self, x):
        return self.linear(x)


class MLPReadout(nn.Module):
    """num_layers Linear layers (including the output layer) with ReLU and dropout."""

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)

class per_task(nn.Module):
    def __init__(self,in_dim,n_targets):
        super().__init__()
        self.all = nn.Sequential(nn.Linear(in_dim,512),nn.ReLU(),nn.Dropout(0.1))
        self.per_task = nn.ModuleList()
        for i in range(n_targets):
            per_task_mlp = nn.Sequential(nn.LazyLinear(512),nn.ReLU(),nn.Linear(512,1),nn.Dropout(0.1))
            self.per_task.append(per_task_mlp)

    def forward(self,x):
        output_all = self.all(x)
        output = []
        for i in range(len(self.per_task)):
            mlp = self.per_task[i]
            out = mlp(output_all)
            output.append(out)
        return torch.cat(output, dim=-1)

class Deeper_readout(nn.Module):
    def  __init__(self,in_dim,n_targets):
        super().__init__()
        self.one = nn.Sequential(nn.Linear(in_dim,512),nn.ReLU(),nn.Dropout(0.1))
        self.two = nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(0.1))
        self.three = nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(0.1))
        self.four = nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(0.1))
        self.five = nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(0.1))
        self.six = nn.Sequential(nn.Linear(512,n_targets))

    def forward(self,x):
        x = self.one(x)
        x = self.two(x)
        x = self.three(x)
        x = self.four(x)
        x = self.five(x)
        x  = self.six(x)
        return x

READOUTS = {'linear': LinearReadout, 'mlp': MLPReadout, 'per_task': per_task, 'deep': Deeper_readout}


def build_readout(cfg, in_dim, n_targets):
    options = {k: v for k, v in cfg.items() if k != 'type'}
    return READOUTS[cfg.type](in_dim, n_targets, **options)
