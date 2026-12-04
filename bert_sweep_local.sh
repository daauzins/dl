#!/bin/bash
T=classification
E=train.epochs=50

for LR in 1.0e-2 1.0e-3 1.0e-4 1.0e-5 5.0e-5 1.0e-6 5.0e-6 1.0e-7; do
    python finetune.py model=bert task=$T device=cpu $E model.readout_lr=$LR
done

for WD in 1.0e-2 1.0e-3 1.0e-4 1.0e-5 1.0e-6 1.0e-7; do
    python finetune.py model=bert task=$T device=cpu $E train.weight_decay=$WD
done

for OUT in mlp per_task deep linear; do
    python finetune.py model=bert task=$T device=cpu $E readout=$OUT
done