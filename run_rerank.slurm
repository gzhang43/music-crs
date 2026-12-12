#!/bin/bash
#SBATCH -J rerank
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -A IRI26037

LABEL=${LABEL:-e5fthn1}
MODEL=${MODEL:-$WORK/e5-ft-hn1/best}
TAGS=${TAGS:-0}
FORCE=${FORCE:-0}
LASTFM=${LASTFM:-0}
CURVE=${CURVE:-0}
GRID=${GRID:-0}
NOFILTER=${NOFILTER:-0}
OOF=${OOF:-}
[ "$OOF" = 0 ] && OOF=""

[ -f $MODEL/config.json ] || { echo "Missing model $MODEL"; exit 1; }
[ "$LASTFM" = 0 ] || [ -f lastfm_listeners.csv ] || { echo "Missing lastfm_listeners.csv"; exit 1; }
source $SCRATCH/envs/mcrs/bin/activate
export HF_HOME=$SCRATCH/hf-cache
python -c "import lightgbm" || { echo "LightGBM doesn't load. On a login node, run: uv pip install lightgbm"; exit 1; }

EXTRA=""
[ "$FORCE" != 0 ] && EXTRA="--force"
[ "$LASTFM" != 0 ] && EXTRA="$EXTRA --lastfm lastfm_listeners.csv"
[ "$CURVE" != 0 ] && EXTRA="$EXTRA --learning_curve 60 120 180 240"
[ "$NOFILTER" != 0 ] && EXTRA="$EXTRA --no_filter"
[ "$GRID" != 0 ] && EXTRA="$EXTRA --leaves 7 15 31 --min_leaf 20 50 100"
if [ -n "$OOF" ]; then
    EXTRA="$EXTRA --fold_models"
    for K in $OOF; do
        FOLD=${MODEL%/best}-fold${K}of5
        [ -f $FOLD/metrics.json ] && [ -f $FOLD/best/config.json ] || { echo "Missing $FOLD (or its training isn't finished)"; exit 1; }
        EXTRA="$EXTRA $FOLD/best"
    done
fi
python rerank.py --model $MODEL --label $LABEL --item_tags $TAGS $EXTRA
