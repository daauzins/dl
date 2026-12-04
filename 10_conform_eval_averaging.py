#!/work3/s264025/ex_3/dtu-cyp-project/.venv/bin/python
from pathlib import Path
import pandas as pd
from finetune import predict
import numpy as np
import hydra
import torch
from models import MODELS
from prepare_data import REG

best_conf = Path('/work3/s264025/ex_3/dtu-cyp-project/runs/regression/atom_jepa/2026-12-04_06-57-59_best')
big_file = torch.load(best_conf/'best.pt',map_location='cpu')
model = MODELS['atom_jepa'](pd.Series(big_file['config']['model']),pd.Series(big_file['config']['readout']),4,Path('data'),'cpu')
model.load_state_dict(big_file['model'])
valid = pd.read_csv("data/regression/val.csv")
mean = big_file['mean'].to('cpu')
std = big_file['std'].to('cpu')


preds = []
for i in range(10):
    model.folder = Path(f'/work3/s264025/ex_3/dtu-cyp-project/10_conformers/{i}',)
    pred = predict(model,model.loader(valid,REG,32),'regression',mean,std)
    preds.append(pred)

average = sum(preds)/10
for i in range(4):
    old = (np.nanmean(abs(valid[REG[i]] - preds[0][:,i])))
    new = (np.nanmean(abs(valid[REG[i]] - average[:,i])))
    print("old value with one conformer:",old)
    print("new value with 10 conformer average",new)