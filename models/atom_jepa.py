"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout
import random
from pathlib import Path

class Conformers(Dataset):
    def __init__(self, frame, folder, targets,random=False,all_conf = False):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        self.rnd=random
        self.all_conf = all_conf
    def __len__(self):
        if self.all_conf == True:
            return len(self.frame)*10
        else:
            return len(self.frame)

    def __getitem__(self, i):
        
        if self.all_conf == True:
            j = i// len(self.frame)
            i = i%len(self.frame)
            key =self.frame.iloc[i].key
            folder_loc = Path(f'/work3/s264025/ex_3/dtu-cyp-project/10_conformers/{j}/{key}.npz')
        elif self.rnd == True:
            key = self.frame.iloc[i].key
            j = random.randint(0,9)
            folder_loc = Path(f'/work3/s264025/ex_3/dtu-cyp-project/10_conformers/{j}/{key}.npz')
        else:
            key = self.frame.iloc[i].key
            folder_loc = self.folder / f'{key}.npz'
        with np.load(folder_loc) as d:
            return {'atomic_numbers': torch.tensor(d['z'], dtype=torch.long),
                    'node_coordinates': torch.tensor(d['pos'], dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)
        self.init_weights = []
        for weight in self.encoder.parameters():
            self.init_weights.append(weight.detach().clone())
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        all_conf = self.cfg.get('all_conf',False)
        rnd = shuffle and not all_conf
        All_conf = shuffle and all_conf
        return DataLoader(Conformers(frame, self.folder, targets,rnd,All_conf), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
    def l2sp(self):
        loss=0.0
        weights = list(self.encoder.parameters())
        for i in range(len(weights)):
            delta=abs(weights[i] -self.init_weights[i]).flatten()
            loss = loss + (1/2*delta @ delta)
        return loss