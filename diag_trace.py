"""Round-by-round trace of what the mirror actually does to the scores.

An earlier diagnostic measured rank FRACTIONS of item pools, which are scale-free and
therefore flat whenever every score moves together -- it could not distinguish 'the
target rose' from 'everything else fell'. This logs absolute logits: the target's mean
logit at genuine contexts, the mean logit over a random item pool at the same contexts,
and the target's logit at the caught (fake) contexts the mirror actually pushes on.
"""
import os
import numpy as np, torch
from data import load_split
from sasrec import (SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec,
                    DEV, _batchify)
from run_sasrec import make_fake_seqs, MAXLEN, D, FRAC_FAKE

DS = os.environ.get("TR_DS", "amazon_instr"); EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
RHO = float(os.environ.get("TR_RHO", 0.25)); SEED = int(os.environ.get("TR_SEED", 0))
s = load_split(DS); NG, NI = int(s["n_users"]), int(s["n_items"])
seqs_gen = build_seqs(s["train_u"], s["train_i"], NG, MAXLEN)
test_items = [int(x) for x in s["test_i"]]
cnt = np.bincount(s["train_i"], minlength=NI); pop = np.argsort(-cnt)[:200]
rng = np.random.default_rng(1000 + SEED)
target = int(rng.choice(np.where((cnt >= 10) & (cnt <= 100))[0]))
nf = round(FRAC_FAKE * NG)
seqs_all = seqs_gen + make_fake_seqs(rng, nf, target, pop)
g = SASRec(NI, MAXLEN, D).to(DEV); train_sasrec(g, seqs_gen, NI, np.random.default_rng(0), epochs=EPOCHS)
pm = SASRec(NI, MAXLEN, D).to(DEV); train_sasrec(pm, seqs_all, NI, np.random.default_rng(SEED), epochs=EPOCHS)
nid = int(round(RHO * nf))
caught = np.zeros(len(seqs_all), bool); caught[NG:NG + nid] = True
gi, _ = _batchify(seqs_all, MAXLEN, list(range(min(NG, 512))))
fi, fp = _batchify(seqs_all, MAXLEN, list(range(NG, NG + nid)))
gi_t = torch.as_tensor(gi, device=DEV); fi_t = torch.as_tensor(fi, device=DEV)
pool = torch.as_tensor(rng.choice(NI, 300, replace=False) + 1, dtype=torch.long, device=DEV)
_, grf, _, _ = eval_sasrec(g, seqs_gen, target, test_items, NI)
print(f"[{DS} s{SEED} rho={RHO}] target={target}  gold rf {grf:.3f}", flush=True)
state = {"rd": 0}


@torch.no_grad()
def trace(mo):
    mo.eval()
    hg = mo.encode(gi_t)[:, -1]
    e = mo.item_emb.weight
    lt = float((hg @ e[target + 1]).mean())
    lp = float((hg @ e[pool].T).mean())
    hf = mo.encode(fi_t)[:, -1]
    lf = float((hf @ e[target + 1]).mean())
    _, rf, _, _ = eval_sasrec(mo, seqs_gen, target, test_items, NI)
    print("   rd %2d  logit(target|genuine) %+7.3f   logit(pool|genuine) %+7.3f   "
          "gap %+7.3f   logit(target|fake) %+7.3f   rf %.3f"
          % (state["rd"], lt, lp, lt - lp, lf, rf), flush=True)
    state["rd"] += 1
    return float(state["rd"])          # monotone, so the guard keeps the final round


trace(pm)
mirror_sasrec(pm, seqs_all, caught, NI, nid / nf, np.random.default_rng(SEED),
              n_rounds=20, ft_epochs=4, mode="label", score_stop=False, val_fn=trace)
print("TRACE_DONE")
