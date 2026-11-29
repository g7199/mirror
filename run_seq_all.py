"""Every method on the sequential instance, identical cells, both metrics: dc and
top-K overlap with the clean model. Mirrors run_gcn_all.py so the two panels of the
main table are built the same way."""
import json, os
import numpy as np, torch
import torch.nn as nn
from data import load_split
from sasrec import (SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec,
                    topk_overlap_sasrec, DEV, _batchify)
from run_sasrec import make_fake_seqs, MAXLEN, D, FRAC_FAKE
from baselines_torch import neggrad, ssd, potion

DS = os.environ.get("SA_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("SA_SEEDS", "0,1,2,3,4").split(",")]
RHOS = [float(x) for x in os.environ.get("SA_RHOS", "0.25,0.5,0.75,1.0").split(",")]
EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
OUT = os.environ.get("SA_OUT", "sasrec_%s_all.json" % DS)


def make_loss(seqs, ids, n_items):
    def f(m, rng, batch=128):
        pick = [ids[j] for j in rng.permutation(len(ids))[:batch]]
        inp, pos = _batchify(seqs, m.maxlen, pick)
        inp = torch.as_tensor(inp, device=DEV); pos = torch.as_tensor(pos, device=DEV)
        neg = torch.as_tensor(rng.integers(1, n_items + 1, size=pos.shape), device=DEV)
        h = m.encode(inp)
        lp = (h * m.item_emb(pos)).sum(-1); ln = (h * m.item_emb(neg)).sum(-1)
        mask = (pos != 0).float()
        bl = nn.functional.binary_cross_entropy_with_logits
        return (((bl(lp, torch.ones_like(lp), reduction="none")
                  + bl(ln, torch.zeros_like(ln), reduction="none")) * mask).sum()
                / mask.sum().clamp_min(1))
    return f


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
        ret = [i for i in range(len(seqs_all)) if not caught[i] and len(seqs_all[i]) >= 2]
        cau = [i for i in range(len(seqs_all)) if caught[i] and len(seqs_all[i]) >= 2]
        if not cau:
            continue
        rm = SASRec(NI, MAXLEN, D).to(DEV)
        train_sasrec(rm, [seqs_all[i] for i in ret], NI, np.random.default_rng(seed), epochs=EPOCHS)
        rec("retrain-partial", rm, rho)
        lr_ = make_loss(seqs_all, ret, NI); lf_ = make_loss(seqs_all, cau, NI)
        ci, cp = _batchify(seqs_all, MAXLEN, cau)
        cin = torch.as_tensor(ci, device=DEV); cpo = torch.as_tensor(cp, device=DEV)
        cmask = (cpo != 0)

        def ff(m, _r=np.random.default_rng(seed)):
            with torch.no_grad():
                m.eval(); h = m.encode(cin)
                neg = torch.as_tensor(_r.integers(1, NI + 1, size=cp.shape), device=DEV)
                sp = (h * m.item_emb(cpo)).sum(-1); sn = (h * m.item_emb(neg)).sum(-1)
                m.train()
                return float(((sp > sn) & cmask).sum() / cmask.sum().clamp_min(1))

        rec("NegGrad+", neggrad(pm, lr_, lf_, np.random.default_rng(seed), epochs=40, lr=1e-3), rho)
        rec("SSD", ssd(pm, lr_, lf_, np.random.default_rng(seed)), rho)
        rec("Potion", potion(pm, lr_, lf_, np.random.default_rng(seed), ff), rho)
        # naive: one warm refit with the caught positives carrying a negative weight
        rec("signed-HT naive", mirror_sasrec(pm, seqs_all, caught, NI, nid / nf,
                                       np.random.default_rng(seed), n_rounds=1, ft_epochs=80,
                                       mode="signed", score_stop=False), rho)
        # matched: the full pipeline with the reflection swapped for the signed loss
        rec("signed-HT (matched)", mirror_sasrec(pm, seqs_all, caught, NI, nid / nf,
                                                 np.random.default_rng(seed), n_rounds=20,
                                                 ft_epochs=4, mode="signed", score_stop=False), rho)
        rec("MIRROR", mirror_sasrec(pm, seqs_all, caught, NI, nid / nf,
                                    np.random.default_rng(seed), n_rounds=20, ft_epochs=4,
                                    mode="label_cov", score_stop=False), rho)
print("SEQALL_DONE")
