#!/usr/bin/env bash
# Run the experiments behind every table, figure and in-text number of the paper.
#
#   bash run_all.sh            # everything
#   bash run_all.sh table2     # one stage: table2 | table3 | table4 | text
#   DATASETS="ml100k ciao" bash run_all.sh table3      # a subset of the eight corpora
#
# Outputs go to results/. Then build the tables, figures and numbers with
#   python3 make_table2.py; python3 make_table3.py; python3 make_table4.py
#   python3 make_figures.py; python3 make_numbers.py
# (prefix with RES=paper_results to rebuild them from the outputs behind the paper).
#
# One protocol everywhere: the deployable global mean (MU_MODE=poisoned), T=20 rounds
# with no convergence test (MIRROR_ROUNDS=20, MF_STOP=0), the deployed channel
# (LATENT_RANK=0), 5 seeds (3 for the MF rows of Table 4), rho in {.25,.5,.75,1}.
set -e
cd "$(dirname "$0")"
export CURE_DEVICE="${CURE_DEVICE:-cuda}" MU_MODE=poisoned
export MIRROR_ROUNDS=20 LATENT_RANK=0 MF_STOP=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EIGHT="ml100k ml1m ciao yelp_phoenix goodreads_comics amazon_vg23 amazon_instr amazon_office"
HELDOUT="epinions movietweetings bookcrossing"      # MF only (held-out / confirmation)
DS="${DATASETS:-$EIGHT}"
CSV="$(echo $DS | tr ' ' ',')"
STAGE="${1:-all}"
mkdir -p results
want(){ [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
gold(){ for d in "$@"; do [ -f "results/gold_${d}.npz" ] || python3 -c "import run_full; run_full.train_gold('$d')"; done; }

gold $DS

if want table2; then   # Table 2: recovery from a trained detector
  DATASETS="$CSV" OUT=real2_mf.json python3 run_real2.py          # MF: baselines
  DATASETS="$CSV" OUT=real7_mf.json python3 run_real7.py          # MF: MIRROR
  for d in $DS; do GA_DS="$d" python3 run_gcn_deploy.py; done     # LightGCN
  for d in $DS; do SA_DS="$d" python3 run_seq_deploy.py; done     # SASRec
fi

if want table3; then   # Table 3, Figures 2-3: controlled identification
  for d in $DS; do DATASETS="$d" OUT="mfns_$d.json" python3 run_mirror_final.py; done
  DATASETS="$CSV" OUT=ssd_mf.json python3 run_ssd.py              # MF: SSD / Potion
  DATASETS="$CSV" OUT=neggrad_mf.json python3 run_neggrad.py      # MF: NegGrad+
  for d in $DS; do GA_DS="$d" python3 run_gcn_all.py; done        # LightGCN, all methods
  for d in $DS; do SA_DS="$d" python3 run_seq_all.py; done        # SASRec, all methods
fi

if want table4; then   # Table 4: cumulative ablation, with and without the constraint
  for d in $DS; do LM_DS="$d" python3 run_ladder_mf.py; done
  for d in $DS; do LG_DS="$d" python3 run_ladder_gcn.py; done
  for d in $DS; do LD_DS="$d" python3 run_ladder.py; done
fi

if want text; then     # numbers quoted in the text only
  gold $HELDOUT
  # held-out and confirmation datasets, same MF protocol as Table 3
  for d in $HELDOUT; do DATASETS="$d" OUT="mfns_$d.json" python3 run_mirror_final.py; done
  # robustness: target participation, detector-aware decoys, global-mean ablation
  PT_DATASETS=ml100k,ml1m,amazon_vg23 OUT=participation.json python3 run_participation.py
  DECOY_DATASETS=ml100k,amazon_vg23 OUT=decoy.json python3 run_decoy.py
  MU_DATASETS=ml1m,ml100k,amazon_vg23,amazon_instr,amazon_office OUT=mu_ablation.json python3 run_mu_ablation.py
  # further MF baselines at rho=0.5: relabeling rules, SISA-style sharding, signed-HT
  # with per-item shrinkage, IFRU, and the fully matched signed pipeline
  DATASETS="$CSV" OUT=relabel.json python3 run_relabel.py
  DATASETS="$CSV" OUT=receraser.json python3 run_receraser.py
  DATASETS="$CSV" OUT=round2fix.json python3 run_round2fix.py
  DATASETS="$CSV" RHOS=0.5 SKIP_ITER3=1 DAMP=10 CGMAX=80 OUT=ifru.json python3 run_if.py
  MT_DATASETS=ml1m,ml100k,yelp_phoenix,goodreads_comics,amazon_vg23,amazon_instr,amazon_office \
    OUT=matched.json python3 run_matched.py
  # SASRec: constrained vs unconstrained reflection against warm-started retraining
  for d in $DS; do
    SR_DS="$d" SR_SEEDS=0,1,2,3,4 SR_RHOS=0.25,0.5,0.75 SR_ARMS=label_cov,label \
      SR_ROUNDS=20 SR_STOP=0 SR_OUT="sasrec_${d}_chan.json" python3 run_sasrec.py
  done
  gold ml20m
  OUT=scale.json python3 run_scale.py                             # ML-20M
  python3 test_ncf_signed.py                                      # NeuMF, ML-1M
  # Sections 4.3-4.4: empirical-Bayes weights (footnote) and the two SASRec diagnostics
  EST_DS=ml100k,amazon_instr,ml1m python3 test_estimators.py
  DE_DS=amazon_instr,ciao DE_SEEDS=0 python3 diag_delta_e.py | tee results/diag_delta_e.log
  TR_DS=amazon_instr TR_SEED=0 python3 diag_trace.py | tee results/diag_trace.log
fi
echo "done: stage $STAGE"
