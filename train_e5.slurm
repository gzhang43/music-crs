#!/bin/bash
#SBATCH -J train-e5
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -A IRI26037

# Fine-tune E5 (e5-base-v2), with the option of adding tags to each song's text.
# A simpler train_e5.slurm: same training and folder names, without its SIZE and LOGQ options.
#   TAGS=5       each song's text also lists up to 5 tags (default 0)
#   HN=1         hard negatives per query (default 0)
#   HN_SOURCE    where the hard negatives come from:
#                  model   songs that E5 wrongly ranks high (default). Picked by the E5 trained with
#                          the same TAGS and no hard negatives, so train that one first
#                  artist  other songs by the correct song's artist
#                  both    half of each, so use HN=2 or more
#   LEAVE_OUT=1/5  don't train on part 1 of 5 of the sessions, so the reranker can use them
#   OVERWRITE=1  replace a model that is already there (otherwise the job stops)
#
# Run from the music-crs-baselines folder:
#   sbatch train_e5_model.slurm              -> $WORK/e5-ft/best
#   TAGS=5 sbatch train_e5_model.slurm       -> $WORK/e5-ft-tags5/best
#   HN=1 sbatch train_e5_model.slurm         -> $WORK/e5-ft-hn1/best
#   TAGS=5 HN=1 sbatch train_e5_model.slurm  -> $WORK/e5-ft-tags5-hn1/best
#   HN=1 HN_SOURCE=artist sbatch train_e5_model.slurm  -> $WORK/e5-ft-hnartist1/best
#   HN=1 LEAVE_OUT=1/5 sbatch train_e5_model.slurm     -> $WORK/e5-ft-hn1-fold1of5/best (for run_rerank.slurm)
# Then run it on the devset with run_e5.slurm, using the same TAGS, HN and HN_SOURCE.

TAGS=${TAGS:-0}
HN=${HN:-0}
HN_SOURCE=${HN_SOURCE:-model}
LEAVE_OUT=${LEAVE_OUT:-}
OVERWRITE=${OVERWRITE:-0}
[[ -z $LEAVE_OUT || $LEAVE_OUT =~ ^[1-9]/[2-9]$ ]] || { echo "LEAVE_OUT must be like 1/5"; exit 1; }
[[ $TAGS =~ ^[0-9]+$ ]] || { echo "TAGS must be a whole number, e.g. TAGS=5"; exit 1; }
[[ $HN =~ ^[0-9]+$ ]] || { echo "HN must be a whole number, e.g. HN=1"; exit 1; }
case $HN_SOURCE in
    model)  HN_TAG=hn ;;
    artist) HN_TAG=hnartist ;;
    both)   HN_TAG=hnboth ;;
    *) echo "HN_SOURCE must be model, artist or both"; exit 1 ;;
esac
[ "$HN_SOURCE" != model ] && [ "$HN" -eq 0 ] && { echo "HN_SOURCE=$HN_SOURCE needs HN too, e.g. HN=1"; exit 1; }

START=$WORK/e5-left               # untrained E5 that keeps the newest messages
OUT=$WORK/e5-ft
[ "$TAGS" -gt 0 ] && OUT=$OUT-tags$TAGS
EXTRA=""
if [ "$HN" -gt 0 ]; then
    EXTRA="--hard_negatives $HN --hn_source $HN_SOURCE"
    if [ "$HN_SOURCE" != artist ]; then
        MINER=$OUT/best           # picks the model's hard negatives
        if [ ! -f "$MINER/config.json" ]; then
            [ "$TAGS" -gt 0 ] && FIRST="TAGS=$TAGS sbatch" || FIRST="sbatch"
            echo "Missing $MINER, which picks the hard negatives. Train it first: $FIRST train_e5_model.slurm"
            exit 1
        fi
        EXTRA="$EXTRA --hn_model $MINER"
    fi
    OUT=$OUT-$HN_TAG$HN
fi
if [ -n "$LEAVE_OUT" ]; then
    EXTRA="$EXTRA --leave_out $LEAVE_OUT"
    OUT=$OUT-fold${LEAVE_OUT/\//of}
fi

[ -f "$START/config.json" ] || { echo "Missing $START. Run first: python make_left_bert.py --model intfloat/e5-base-v2 --output_dir \$WORK/e5-left"; exit 1; }
if [ -e "$OUT/best" ] && [ "$OVERWRITE" = 0 ]; then
    echo "$OUT/best already exists, so nothing was trained. Add OVERWRITE=1 to replace it."
    exit 1
fi

source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache

echo "Training E5 with up to $TAGS tags per song and $HN hard negatives per query (source: $HN_SOURCE)${LEAVE_OUT:+, leaving out part $LEAVE_OUT of the sessions} -> $OUT"
nvidia-smi
python finetune_bert.py \
    --config config/llama1b_bert_devset_ls6.yaml \
    --model "$START" \
    --output_dir "$OUT" \
    --epochs 2 --batch_size 64 --max_length 256 \
    --item_tags $TAGS \
    --query_prefix "query: " --item_prefix "passage: " $EXTRA
