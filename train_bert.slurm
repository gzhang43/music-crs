#!/bin/bash
#SBATCH -J bert-ft-tags10
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A IRI26037

# Run from the music-crs-baselines folder:
#   TAGS=5 sbatch -J bert-ft-tags5 train_bert_tags.slurm

TAGS=${TAGS:-0}

source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache

echo "Training with up to $TAGS tags per track -> $WORK/bert-ft-tags$TAGS"
nvidia-smi
python finetune_bert.py \
    --config config/llama1b_bert_devset_ls6.yaml \
    --output_dir $WORK/bert-ft-tags$TAGS \
    --epochs 2 --batch_size 64 --max_length 256 \
    --item_tags $TAGS
