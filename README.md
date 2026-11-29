# MIRROR — Recovering Poisoned Recommenders under Partial Identification

Code, experiment drivers, and raw run outputs for every table, figure, and number in
the experiments section of the paper.

MIRROR recovers a poisoned recommender from the flags of a detector that catches only
part of the fake profiles. It down-weights each flagged interaction and re-injects a
mirror copy, whose label is reflected through the model's current prediction, at a
positive inverse-propensity weight, so the model's own trainer can be reused. It is
instantiated for matrix factorization (ALS), LightGCN (BPR), and SASRec (CE).

## Setup

```bash
pip install -r requirements.txt      # numpy, torch, scikit-learn, scipy, matplotlib
```

Datasets are **not** included. Place one pre-built split per dataset under `data/` as
`<name>_split.npz`; see [`data/README.md`](data/README.md) for the format and sources.

## Rebuild the paper's tables, figures, and numbers (seconds, no GPU)

`paper_results/` holds the raw outputs of the runs behind the paper. Each builder
recomputes its table or figure from them:

```bash
RES=paper_results python3 make_table2.py     # Table 2  (trained detector, end to end)
RES=paper_results python3 make_table3.py     # Table 3  (controlled identification, rho = 0.5)
RES=paper_results python3 make_table4.py     # Table 4  (cumulative ablation)
RES=paper_results python3 make_figures.py    # Figures 2 and 3 (+ the plotted values)
RES=paper_results python3 make_numbers.py    # every number quoted in the text of Section 6
```

`make_numbers.py` prints each number next to the sentence it belongs to (trained-detector
analysis, robustness and scale, held-out and family-level statistics, baselines,
ablation text, cross-loss text).

## Re-run the experiments

```bash
bash run_all.sh            # everything, outputs in results/
bash run_all.sh table2     # one stage: table2 | table3 | table4 | text
DATASETS="ml100k ciao" bash run_all.sh table3     # a subset of the corpora
```

then run the same builders without `RES=` (they read `results/` by default).
`bash run.sh` is kept as the short entry point for Table 2 only.

| paper item | builder | drivers (stage of `run_all.sh`) | raw outputs |
|---|---|---|---|
| Table 2 | `make_table2.py` | `run_real2.py`, `run_real7.py`, `run_gcn_deploy.py`, `run_seq_deploy.py` (`table2`) | `real2_mf.json`, `real7_mf.json`, `gcn_deploy_<ds>.json`, `seq_deploy_<ds>.json` |
| Table 3, Figures 2–3 | `make_table3.py`, `make_figures.py` | `run_mirror_final.py`, `run_ssd.py`, `run_neggrad.py`, `run_gcn_all.py`, `run_seq_all.py` (`table3`) | `mfns_<ds>.json`, `ssd_mf.json`, `neggrad_mf.json`, `gcn_<ds>_all.json`, `sasrec_<ds>_all.json` |
| Table 4 | `make_table4.py` | `run_ladder_mf.py`, `run_ladder_gcn.py`, `run_ladder.py` (`table4`) | `laddermf_<ds>.json`, `laddergcn_<ds>.json`, `ladder_<ds>.json` |
| held-out and confirmation datasets, family-level statistics | `make_numbers.py` | `run_mirror_final.py` on `epinions`, `movietweetings`, `bookcrossing` (`text`) | `mfns_<ds>.json` |
| robustness (target participation, decoys), global-mean ablation | `make_numbers.py` | `run_participation.py`, `run_decoy.py`, `run_mu_ablation.py` (`text`) | `participation.json`, `decoy.json`, `mu_ablation.json` |
| further MF baselines (relabeling rules, SISA-style sharding, signed-HT with shrinkage, matched signed pipeline; IFRU) | `make_numbers.py` | `run_relabel.py`, `run_receraser.py`, `run_round2fix.py`, `run_matched.py`, `run_if.py` (`text`) | `relabel.json`, `receraser.json`, `round2fix.json`, `matched.json` (`ifru.json` is not shipped: no IFRU number is quoted) |
| SASRec constraint statistics | `make_numbers.py` | `run_sasrec.py` with `SR_ARMS=label_cov,label` (`text`) | `sasrec_<ds>_chan.json` |
| ML-20M scale check | `make_numbers.py` | `run_scale.py` (`text`) | `scale.json` |
| NeuMF divergence | `make_numbers.py` | `test_ncf_signed.py` (`text`) | `ncf_signed_ml1m.json` |
| Sections 4.3–4.4: empirical-Bayes weights (footnote), SASRec embedding and logit diagnostics | `make_numbers.py` | `test_estimators.py`, `diag_delta_e.py`, `diag_trace.py` (`text`) | `estimators.json`, `diag_delta_e.log`, `diag_trace.log` |

### Protocol

One protocol is used everywhere and is set at the top of `run_all.sh`: the deployable
global mean (`MU_MODE=poisoned`), `T = 20` rounds with no convergence test
(`MIRROR_ROUNDS=20`, `MF_STOP=0`), the deployed channel (`LATENT_RANK=0`), 3% injected
fake users, 5 seeds (3 for the MF rows of Table 4), and `rho` in {0.25, 0.5, 0.75, 1}.

### Metrics

- **dc** — rank distance of the target to the clean model (lower is better; 0 = fully undone).
- **overlap** — top-10 list overlap with the clean model (higher = recommendations preserved).
- **net** — `(1 - dc / dc_no-repair) * overlap`: from pooled means in Tables 2 and 3; in
  Table 4 it is computed per run against the panel's no-repair dc and averaged, and the
  `±` is its standard error over runs (`paperlib.net_runs`).

### Notes

- Runs are seeded. Re-running the MF experiments (exact ALS, float32 on GPU) reproduces
  the shipped per-run outputs to about 1e-3 or better; the LightGCN and SASRec
  experiments can differ somewhat more across GPUs and library versions.
- A GPU is recommended. On one RTX 3090, one corpus through every driver of the
  `table2` and `table3` stages takes about half a day, most of it in the SASRec runs;
  the MF drivers take minutes per corpus (Epinions is the slowest and needs about
  15 GB of GPU memory per worker; set `WORKERS=1` if memory is short).

## Datasets

MovieLens-100K/1M, CiaoDVD, Yelp, Goodreads-Comics, and Amazon Reviews 2023 (Video
Games, Musical Instruments, Office Products), 10-core, for all three model families;
Epinions, MovieTweetings, Book-Crossing, and MovieLens-20M for the MF-only evaluations.
