"""Cumulative ablation: start from the bare reflection and switch on one component at
a time, so each row shows what that component buys. No signed arm here -- that belongs
in the main comparison, where the two methods are compared as designed.

  reflection            one warm pass at the unshrunk weight, the correction already
                        confined to the channel of Sec. 4 -- that confinement is part
                        of the construction, not an add-on
  + shrinkage           the per-item count-shrunk weight a_i
  + iteration           the reflection point refreshed over 20 rounds  (= MIRROR)
  (no channel)          negative control: the deployed method, constraint lifted
"""
import json, os
import numpy as np, torch
from data import load_split
from sasrec import (SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec,
                    topk_overlap_sasrec, DEV)
from run_sasrec import make_fake_seqs, MAXLEN, D, FRAC_FAKE

DS = os.environ.get("LD_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("LD_SEEDS", "0,1,2,3,4").split(",")]
RHOS = [float(x) for x in os.environ.get("LD_RHOS", "0.25,0.5,0.75").split(",")]
EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
OUT = os.environ.get("LD_OUT", "ladder_%s.json" % DS)

# The reflection is defined as the correction placed in the coordinates the genuine
# population reads (Sec. 4); the channel is part of the construction, not an add-on.
# The unconstrained variant is kept as a negative control, not as a rung.
FULL = [("reflection",     dict(mode="label_cov", n_rounds=1,  ft_epochs=80, per_item_shrink=False)),
        ("+ shrinkage",    dict(mode="label_cov", n_rounds=1,  ft_epochs=80, per_item_shrink=True)),
        ("+ iteration",    dict(mode="label_cov", n_rounds=20, ft_epochs=4,  per_item_shrink=True))]
# same three rungs with the channel constraint lifted, so the table reads as a grid
FREE = [(n + " (free)", dict(kw, mode="label")) for n, kw in FULL]
LADDER = {"full": FULL, "free": FREE, "both": FULL + FREE}[os.environ.get("LD_ARM", "both")]

rows = []
s = load_split(DS); NG, NI = int(s["n_users"]), int(s["n_items"])
seqs_gen = build_seqs(s["train_u"], s["train_i"], NG, MAXLEN)
test_items = [int(x) for x in s["test_i"]]
cnt = np.bincount(s["train_i"], minlength=NI); pop = np.argsort(-cnt)[:200]
g = SASRec(NI, MAXLEN, D).to(DEV)
train_sasrec(g, seqs_gen, NI, np.random.default_rng(0), epochs=EPOCHS)
for seed in SEEDS:
    rng = np.random.default_rng(1000 + seed)
    target = int(rng.choice(np.where((cnt >= 10) & (cnt <= 100))[0]))
    nf = round(FRAC_FAKE * NG)
    seqs_all = seqs_gen + make_fake_seqs(rng, nf, target, pop)
    pm = SASRec(NI, MAXLEN, D).to(DEV)
    train_sasrec(pm, seqs_all, NI, np.random.default_rng(seed), epochs=EPOCHS)
    _, grf, _, _ = eval_sasrec(g, seqs_gen, target, test_items, NI)

    def rec(name, m, rho):
        _, rf, _, _ = eval_sasrec(m, seqs_gen, target, test_items, NI)
        ov = topk_overlap_sasrec(m, g, seqs_gen)
        print(f"   rho={rho} {name:<16} dc {abs(rf-grf):.3f}  ov {ov:.3f}", flush=True)
        rows.append({"dataset": DS, "seed": seed, "rho": rho, "method": name,
                     "dc": float(abs(rf - grf)), "overlap": float(ov)})
        json.dump(rows, open("results/" + OUT, "w"), indent=2)

    rec("poisoned", pm, None)
    for rho in RHOS:
        nid = int(round(rho * nf))
        caught = np.zeros(len(seqs_all), bool); caught[NG:NG + nid] = True
        if not caught.any():
            continue
        for name, kw in LADDER:
            rec(name, mirror_sasrec(pm, seqs_all, caught, NI, nid / nf,
                                    np.random.default_rng(seed), score_stop=False, **kw), rho)
print("LADDER_DONE")
