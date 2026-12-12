#!/bin/bash
#SBATCH -J mcrs-bert              # job name (shows in squeue)
#SBATCH -o logs/%x.%j.out         # printed output; %x = job name, %j = job ID
#SBATCH -e logs/%x.%j.err         # error messages
#SBATCH -p gpu-a100-small         # queue
#SBATCH -N 1                      # number of nodes
#SBATCH -n 1                      # number of tasks
#SBATCH -t 04:00:00               # time limit; the job is killed when it runs out
#SBATCH -A IRI26037         # allocation name from /usr/local/etc/taccinfo

cd $WORK/music-crs-baselines
source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache

nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

python run_inference_devset.py --tid llama1b_bert_devset_ls6 --batch_size 16
