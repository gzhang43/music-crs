#!/bin/bash
#SBATCH -J mcrs-e5
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -A IRI26037

# Devset inference with e5-base-v2 / e5-large-v2 in the baseline's BERT retriever.
#   VARIANT=base  untrained e5 ($WORK/e5-left: left truncation, 256 tokens)  -> run e5base
#   VARIANT=ft    fine-tuned e5 from train_e5.slurm (default)                  -> run e5ft
#   TAGS=5        tracks indexed with up to 5 tags (must match training)       -> e5fttags5
#   HN=1          trained with 1 hard negative per query (train_e5.slurm HN=1)  -> e5fthn1
#   HN_SOURCE=artist|both  with HN: which hard negatives it was trained with    -> e5fthnartist1 / e5fthnboth2
#   LOGQ=1        trained with the logQ correction (train_e5.slurm LOGQ=1)    -> e5ftlogq1 / e5fthn1logq1
#   ONEDIR=1      trained with the one-directional loss (train_e5_onedir.slurm) -> e5ftonedir / e5fthn1onedir
#   SIZE=large    e5-large-v2 instead of base                -> e5largebase / e5largeft[tags5]

VARIANT=${VARIANT:-ft}
TAGS=${TAGS:-0}
SIZE=${SIZE:-base}
HN=${HN:-0}
LOGQ=${LOGQ:-0}
ONEDIR=${ONEDIR:-0}
HN_SOURCE=${HN_SOURCE:-model}
case $HN_SOURCE in model) HN_TAG=hn ;; artist) HN_TAG=hnartist ;; both) HN_TAG=hnboth ;;
    *) echo "HN_SOURCE must be model, artist or both"; exit 1 ;; esac
case $SIZE in
    base)  NAME=e5 ;;
    large) NAME=e5large ;;
    *) echo "SIZE must be base or large"; exit 1 ;;
esac
if [ "$VARIANT" = base ]; then
    MODEL=$WORK/$NAME-left; RUN=${NAME}base
else
    if [ "$TAGS" -gt 0 ]; then MODEL=$WORK/$NAME-ft-tags$TAGS/best; else MODEL=$WORK/$NAME-ft/best; fi
    RUN=${NAME}ft
fi
[ "$TAGS" -gt 0 ] && RUN=${RUN}tags$TAGS
if [ "$HN" -gt 0 ]; then
    [ "$VARIANT" = base ] && { echo "HN only applies to VARIANT=ft"; exit 1; }
    MODEL=${MODEL%/best}-$HN_TAG$HN/best; RUN=${RUN}$HN_TAG$HN
fi
if [ "$LOGQ" != 0 ]; then
    [ "$VARIANT" = base ] && { echo "LOGQ only applies to VARIANT=ft"; exit 1; }
    MODEL=${MODEL%/best}-logq$LOGQ/best; RUN=${RUN}logq$LOGQ
fi
if [ "$ONEDIR" != 0 ]; then
    [ "$VARIANT" = base ] && { echo "ONEDIR only applies to VARIANT=ft"; exit 1; }
    MODEL=${MODEL%/best}-onedir/best; RUN=${RUN}onedir
fi
TID=llama1b_${RUN}_devset_ls6

[ -f $MODEL/config.json ] || { echo "Missing model $MODEL"; exit 1; }
[ -f config/$TID.yaml ] || { echo "Missing config/$TID.yaml; run: cp config/llama1b_bert_devset_ls6.yaml config/$TID.yaml"; exit 1; }
grep -q BERT_QUERY_PREFIX mcrs/retrieval_modules/bert.py || { echo "bert.py lacks prefix support; run: python patch_bert_prefix.py"; exit 1; }

source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache

export BERT_MODEL_NAME=$MODEL
export BERT_MAX_LENGTH=256              # same as finetune_bert.py --max_length
export BERT_ITEM_TAGS=$TAGS             # same as finetune_bert.py --item_tags
export BERT_QUERY_PREFIX="query: "      # same as finetune_bert.py --query_prefix
export BERT_ITEM_PREFIX="passage: "     # same as finetune_bert.py --item_prefix

echo "Inference run $TID: model $MODEL, up to $TAGS tags, prefixes '$BERT_QUERY_PREFIX' / '$BERT_ITEM_PREFIX'"
python run_inference_devset.py --tid $TID --batch_size 16
