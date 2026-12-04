#!/bin/bash
T=regression
E=train.epochs=500

bsub -J "lr_low" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$T,OVERRIDES=model.readout_lr=1.0e-7 train.epochs=700" < finetune.sh

for LR in 1.0e-5 5.0e-6 1.0e-6; do
    bsub -J "lr_$LR" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$T,OVERRIDES=model.readout_lr=$LR $E" < finetune.sh  
done

