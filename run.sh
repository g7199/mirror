#!/usr/bin/env bash
# Reproduce Table 2 -- recovery of a poisoned recommender from a REAL detector's flags --
# and write it to table2.txt. This runs the actual experiment end to end.
#
#   bash run.sh                                   # full: 8 datasets x 5 seeds, 3 families
#   DATASETS="ml100k ciao" SEEDS=0,1 bash run.sh  # quick subset
#   CURE_DEVICE=cpu bash run.sh                   # no GPU (graph/seq are slower on CPU)
set -e
cd "$(dirname "$0")"
export CURE_DEVICE="${CURE_DEVICE:-cuda}"
export MU_MODE=poisoned
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DS="${DATASETS:-ml100k ml1m ciao yelp_phoenix goodreads_comics amazon_vg23 amazon_instr amazon_office}"
SD="${SEEDS:-0,1,2,3,4}"
CSV="$(echo $DS | tr ' ' ',')"
mkdir -p results

echo "[0/4] training clean (gold) MF references ..."
for d in $DS; do
  [ -f "results/gold_${d}.npz" ] || python3 -c "import run_full; run_full.train_gold('$d')"
done

echo "[1/4] MF deployment (baselines) ..."
DATASETS="$CSV" SEEDS="$SD" OUT=real2_mf.json python3 run_real2.py
echo "[2/4] MF deployment (MIRROR) ..."
DATASETS="$CSV" SEEDS="$SD" OUT=real7_mf.json python3 run_real7.py
echo "[3/4] LightGCN deployment ..."
for d in $DS; do GA_DS="$d" GA_SEEDS="$SD" python3 run_gcn_deploy.py; done
echo "[4/4] SASRec deployment ..."
for d in $DS; do SA_DS="$d" SA_SEEDS="$SD" python3 run_seq_deploy.py; done

echo; echo "=== Table 2 -> table2.txt ==="
python3 make_table2.py | tee table2.txt
