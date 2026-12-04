#!/bin/bash
mkdir -p outputs
M=atom_jepa
E=train.epochs=20

for T in regression classification; do
    P=${T:0:3}

    # --- conformers x L2-SP (the 2x2) ---
    bsub -J "${P}_rnd" -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
         -env "all,MODEL=$M,TASK=$T,OVERRIDES=$E" < finetune.sh

    bsub -J "${P}_rnd_l2sp" -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
         -env "all,MODEL=$M,TASK=$T,OVERRIDES=$E model.l2sp=true" < finetune.sh

    bsub -J "${P}_all" -W 24:00 -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
         -env "all,MODEL=$M,TASK=$T,OVERRIDES=train.epochs=5 model.all_conf=true" < finetune.sh

    bsub -J "${P}_all_l2sp" -W 24:00 -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
         -env "all,MODEL=$M,TASK=$T,OVERRIDES=train.epochs=5 model.all_conf=true model.l2sp=true" < finetune.sh

    # --- readout heads ---
    for OUT in mlp per_task deep linear; do
        bsub -J "${P}_ro_$OUT" -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
             -env "all,MODEL=$M,TASK=$T,OVERRIDES=$E readout=$OUT" < finetune.sh
    done

    # --- readout learning rate ---
    for RLR in 1.0e-2 1.0e-3 1.0e-4; do
        bsub -J "${P}_rlr_$RLR" -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
             -env "all,MODEL=$M,TASK=$T,OVERRIDES=$E model.readout_lr=$RLR" < finetune.sh
    done

    # --- encoder learning rate ---
    for ELR in 1.0e-5 5.0e-5 2.0e-4; do
        bsub -J "${P}_elr_$ELR" -o outputs/jepa_%J.out -e outputs/jepa_%J.err \
             -env "all,MODEL=$M,TASK=$T,OVERRIDES=$E model.encoder_lr=$ELR" < finetune.sh
    done


done