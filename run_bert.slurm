#!/bin/bash
#SBATCH -J mcrs-bert
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A IRI26037

# Devset inference with any fine-tuned BERT (songs and Llama replies, no reranking).
#   TAGS=5       
#   MODEL=path   the model's folder
#   RUN=name

TAGS=${TAGS:-0}
[[ $TAGS =~ ^[0-9]+$ ]] || { echo "TAGS must be a whole number, e.g. TAGS=5"; exit 1; }

if [ -z "$MODEL" ]; then  # the usual models and run names
    if [ "$TAGS" -gt 0 ]; then
        MODEL=$WORK/bert-ft-tags$TAGS/best; RUN=${RUN:-berttags$TAGS}
    else
        MODEL=$WORK/bert-ft/best; RUN=${RUN:-bertft}
    fi
fi
MODEL=${MODEL%/}
[ ! -f "$MODEL/config.json" ] && [ -f "$MODEL/best/config.json" ] && MODEL=$MODEL/best
[ -f "$MODEL/config.json" ] || { echo "Missing model $MODEL"; exit 1; }
if [ -z "$RUN" ]; then
    RUN=$(basename "${MODEL%/best}" | tr -cd 'A-Za-z0-9')
    RUN=${RUN/bertfttags/berttags}  # same names as the other scripts
    [ "$TAGS" -gt 0 ] && [[ $RUN != *tags* ]] && RUN=${RUN}tags$TAGS
fi
TID=llama1b_${RUN}_devset_ls6

grep -q BERT_MODEL_NAME mcrs/retrieval_modules/bert.py || { echo "Run first: python patch_bert.py"; exit 1; }
[ "$TAGS" -eq 0 ] || grep -q BERT_ITEM_TAGS mcrs/retrieval_modules/bert.py || { echo "Run first: python patch_bert_tags.py"; exit 1; }
[ -f "config/$TID.yaml" ] || cp config/llama1b_bert_devset_ls6.yaml "config/$TID.yaml" || exit 1

source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache

# check the settings against training (finetune_bert.py saves them next to best/)
python - "$MODEL" "$TAGS" <<'PY' || exit 1
import json, os, sys
path = os.path.join(os.path.dirname(sys.argv[1]), "metrics.json")
trained = json.load(open(path))["args"] if os.path.exists(path) else {}
tags = trained.get("item_tags", 0)
if trained and tags != int(sys.argv[2]):
    print(f"WARNING: this model was trained with {tags} tags, but TAGS={sys.argv[2]}")
if trained.get("query_prefix"):
    sys.exit("This model was trained with prefixes, so it's probably E5; use run_e5.slurm")
if trained.get("max_length", 256) != 256:
    print(f"WARNING: this model was trained with {trained['max_length']} tokens, but this job uses 256")
PY

export BERT_MODEL_NAME=$MODEL
export BERT_MAX_LENGTH=256        # same as finetune_bert.py --max_length
export BERT_ITEM_TAGS=$TAGS       # same as finetune_bert.py --item_tags
export BERT_QUERY_PREFIX=""       # plain BERT: no prefixes
export BERT_ITEM_PREFIX=""
unset BERT_RERANKER               # the reranker only works with the E5 it was trained on

echo "Run $TID: model $MODEL, up to $TAGS tags"
python run_inference_devset.py --tid $TID --batch_size 16

