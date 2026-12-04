#!/bin/bash

for TASK in regression classification; do
    for LR in 1.0e-2 1.0e-3 5.0e-3 1.0e-4 5.0e-4 1.0e-5 5.0e-5 1.0e-6 5.0e-6 1.0e-7; do
        bsub -J "lr_$LR" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=model.readout_lr=$LR" < finetune.sh
    done

    for BS in 8 16 32 48 64 80 100 120; do
        bsub -J "bs_$BS" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=train.batch_size=$BS" < finetune.sh
    done

    for WD in 1.0e-1 5.0e-1 1.0e-2 5.0e-2 1.0e-3 5.0e-3 1.0e-4 5.0e-4 1.0e-5 5.0e-5 1.0e-6 5.0e-6 1.0e-7 5.0e-7; do
        bsub  -J "wd_$WD" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=train.weight_decay=$WD" < finetune.sh
    done

    for Out in mlp per_task deep linear; do
        bsub -J "readout_$Out" -o outputs/mlp_%J.out -e outputs/mlp_%J.err -env "all,TASK=$TASK,OVERRIDES=readout=$Out" < finetune.sh
    done
done