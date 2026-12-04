#!/bin/bash

for TASK in regression; do
    for LR in 2.0e-6 3.0e-6 4.0e-6 5.0e-6 6.0e-6 7.0e-6 8.0e-6 9.0e-6 2.0e-4 3.0e-4 4.0e-4 5.0e-4 6.0e-4 7.0e-4 8.0e-4 9.0e-4; do
        bsub -J "lr_$LR" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=model.readout_lr=$LR" < finetune.sh
    done

    for BS in 66 70 74 78 82 86 90 94 98; do
        bsub -J "bs_$BS" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=train.batch_size=$BS" < finetune.sh
    done
done