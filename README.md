# MIRROR — Recovering Poisoned Recommenders under Partial Identification

Reproduces the paper's headline result (**Table 2**): recovering a poisoned
recommender from the flags of a **real, operator-trained detector** — not an oracle.

The pipeline per cell is: an adversary injects fake profiles that promote a target item;
an operator trains its own shilling-attack detector (a logistic classifier on the
standard profile features) and deploys it; the live attacker obfuscates its profiles, so
the flags carry **both misses and false positives**; and every recovery method — retrain,
NegGrad+, SSD, Potion, signed-HT, and **MIRROR** — consumes the *same* flags. MIRROR
estimates the missed rate from the attack's own footprint and weights each flag by the
detector's posterior, then reflects each flagged interaction back as positive-weight
training data.

## Setup

```bash
pip install -r requirements.txt      # numpy, torch, scikit-learn, scipy
```

Datasets are **not** included. Place one pre-built split per dataset under `data/` as
`<name>_split.npz`; see [`data/README.md`](data/README.md) for the format and sources.

## Run

```bash
bash run.sh
```

This runs the deployment experiment end to end (MF, LightGCN, SASRec × 8 datasets × 5
seeds × 4 attacks with a real detector) and writes the result to **`table2.txt`**.

A GPU is recommended (the graph and sequential families are heavy). Options:

```bash
DATASETS="ml100k ciao" SEEDS=0,1 bash run.sh   # quick subset
CURE_DEVICE=cpu bash run.sh                     # no GPU
```

## Output

`table2.txt` prints three panels (one per model family), each cell **dc / overlap**:

- **dc** — rank distance of the target to the clean model (lower is better; 0 = fully undone).
- **overlap** — top-10 list overlap with the clean model (higher = recommendations preserved).
- **net** — fraction of the target's displacement undone, times the overlap kept.

MIRROR attains the best `net` on all three families.

## Datasets

MovieLens-100K/1M, CiaoDVD, Yelp, Goodreads-Comics, and Amazon Reviews 2023
(Video Games, Musical Instruments, Office Products), 10-core.
