#!/bin/bash
T=regression
E=train.epochs=500

for LR in 5.0e-7; do
    python finetune.py model=bert task=$T device=cpu $E model.readout_lr=$LR
done

