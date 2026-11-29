"""Where does the correction go?  Decompose the change in the caught items' embeddings
into the subspace spanned by genuine users' context vectors and its complement.

f = h . e, so a correction that moves e INSIDE the genuine-context subspace changes what
genuine users see; one that moves it outside can satisfy the caught contexts while
leaving genuine scores untouched.  Two readings:
  small |delta e| overall            -> the correction never reached the item at all
  large |delta e|, mostly OUTSIDE    -> it reached the item but in a direction genuine
                                        users cannot read
"""
import os
import numpy as np, torch
from data import load_split
from sasrec import (SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec,
                    DEV, _batchify)
from run_sasrec import make_fake_seqs, MAXLEN, D, FRAC_FAKE

DSS = os.environ.get("DE_DS", "amazon_instr,ciao").split(",")
SEEDS = [int(x) for x in os.environ.get("DE_SEEDS", "0,1").split(",")]
RHO = float(os.environ.get("DE_RHO", 0.25))
EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
MODE = os.environ.get("DE_MODE", "label_item")

for ds in DSS:
    s = load_split(ds); NG, NI = int(s["n_users"]), int(s["n_items"])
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
        nid = int(round(RHO * nf))
        caught = np.zeros(len(seqs_all), bool); caught[NG:NG + nid] = True
        mm = mirror_sasrec(pm, seqs_all, caught, NI, nid / nf, np.random.default_rng(seed),
                           n_rounds=20, ft_epochs=4, mode=MODE, score_stop=False)
        _, mrf, _, _ = eval_sasrec(mm, seqs_gen, target, test_items, NI)
        with torch.no_grad():
            gi, _ = _batchify(seqs_all, MAXLEN, list(range(min(NG, 1024))))
            H = pm.encode(torch.as_tensor(gi, device=DEV))[:, -1]          # genuine contexts
            # orthonormal basis of the genuine-context subspace, keeping 95% of its energy
            U, S, _ = torch.linalg.svd(H - H.mean(0, keepdim=True), full_matrices=False)
            k = int((torch.cumsum(S ** 2, 0) / (S ** 2).sum() < 0.95).sum().item()) + 1
            B = torch.linalg.svd(H, full_matrices=False)[2][:k]            # (k, d) row space
            cp = _batchify(seqs_all, MAXLEN, [i for i in range(len(seqs_all)) if caught[i]])[1]
            items = torch.as_tensor(np.unique(cp[cp != 0]), dtype=torch.long, device=DEV)
            de = (mm.item_emb.weight[items] - pm.item_emb.weight[items])
            inside = de @ B.T @ B
            fi = (inside.norm(dim=1) ** 2).sum().sqrt()
            fo = ((de - inside).norm(dim=1) ** 2).sum().sqrt()
            e0 = (pm.item_emb.weight[items].norm(dim=1) ** 2).sum().sqrt()
            dt = (mm.item_emb.weight[target + 1] - pm.item_emb.weight[target + 1])
            dti = dt @ B.T @ B
        print("[%s s%d] k=%d  |de|/|e| %.3f   inside %.1f%%  outside %.1f%%   "
              "| target: |de| %.3f inside %.1f%%   dc %.3f (gold rf %.3f -> %.3f)"
              % (ds, seed, k, float((fi**2+fo**2).sqrt()/e0), 100*float(fi**2/(fi**2+fo**2)),
                 100*float(fo**2/(fi**2+fo**2)), float(dt.norm()),
                 100*float((dti.norm()/max(dt.norm(),1e-9))**2), abs(mrf-grf), grf, mrf),
              flush=True)
print("DELTA_E_DONE")
