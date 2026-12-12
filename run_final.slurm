#!/bin/bash
#SBATCH -J mcrs-final
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A IRI26037

SET=${SET:-devset}
LABEL=${LABEL:-e5fthn1}
MODEL=${MODEL:-$WORK/e5-ft-hn1/best}
TAGS=${TAGS:-0}
LASTFM=${LASTFM:-0}
OOF=${OOF:-0}
GRID=${GRID:-0}
[[ $OOF =~ ^[0-5]$ ]] || { echo "OOF must be 1 (one fold model) or 5 (all five)"; exit 1; }
NAME=$LABEL
[ "$GRID" != 0 ] && NAME=${NAME}grid
[ "$OOF" = 1 ] && NAME=${NAME}oof
[[ $OOF =~ ^[2-5]$ ]] && NAME=${NAME}oof$OOF
[ "$LASTFM" != 0 ] && NAME=${NAME}lastfm
RERANKER=exp/reranker/$NAME
TID=llama1b_${NAME}final_${SET}_ls6
BASE=config/llama1b_bert_devset_ls6.yaml

case $SET in
    devset) ;;
    blindset_A) DATA=talkpl-ai/TalkPlayData-Challenge-Blind-A ;;
    blindset_B) DATA=talkpl-ai/TalkPlayData-Challenge-Blind-B ;;
    *) echo "SET must be devset, blindset_A or blindset_B"; exit 1 ;;
esac
[ -f $MODEL/config.json ] || { echo "Missing model $MODEL"; exit 1; }
[ -f $RERANKER/reranker.txt ] || { echo "Missing $RERANKER/reranker.txt; train it with run_rerank.slurm first"; exit 1; }
grep -q BERT_RERANKER mcrs/retrieval_modules/bert.py || { echo "Run first: python patch_bert_rerank.py"; exit 1; }

# the config is the usual one, with the blind set swapped in if needed
if [ $SET = devset ]; then
    cp $BASE config/$TID.yaml
else
    sed "s#^test_dataset_name:.*#test_dataset_name: \"$DATA\"#" $BASE > config/$TID.yaml
fi

source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache
python -c "import lightgbm" || { echo "LightGBM doesn't load. On a login node, run: uv pip install lightgbm"; exit 1; }

export BERT_MODEL_NAME=$MODEL
export BERT_MAX_LENGTH=256              # same as finetune_bert.py --max_length
export BERT_ITEM_TAGS=$TAGS             # same as finetune_bert.py --item_tags
export BERT_QUERY_PREFIX="query: "      # same as finetune_bert.py --query_prefix
export BERT_ITEM_PREFIX="passage: "     # same as finetune_bert.py --item_prefix
export BERT_RERANKER=$RERANKER

echo "Run $TID: $MODEL + $RERANKER + Llama on $SET"
if [ $SET = devset ]; then
    python run_inference_devset.py --tid $TID --batch_size 16 || exit 1
else
    python run_inference_blindset.py --tid $TID --eval_dataset $SET --batch_size 16 || exit 1
fi
