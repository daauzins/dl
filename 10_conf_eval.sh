#!/work3/s264025/ex_3/dtu-cyp-project/.venv/bin/python
#!/bin/bash
#BSUB -q gpuv100
#BSUB -J 10_conf_averaging
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/eval_%J.out
#BSUB -e outputs/eval_%J.err



chmod +x 10_conform_eval_averaging.py
./10_conform_eval_averaging.py