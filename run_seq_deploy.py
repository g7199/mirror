"""The deployment table on the sequential instance: an operator-trained detector on an
obfuscated attacker, then SASRec recovery from the flags.

The sequential attack is a set of injected sequences, so the detector and the push
estimator run on sequence statistics (detectors2.seq_*): a classifier on per-sequence
features trained on the operator's own labelled battery, and a push estimator that
reads the campaign's target from the item the flagged sequences over-repeat. MIRROR
then confines its mirror to that item's flagged rows, weighted by the classifier
posterior -- the sequential form of the push-confined+q arm.
-> seq_deploy_<ds>.json
"""
import json, os
import numpy as np, torch
import torch.nn as nn
from data import load_split
from sasrec import (SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec,
                    topk_overlap_sasrec, DEV, _batchify)
from run_sasrec import make_fake_seqs, MAXLEN, D, FRAC_FAKE, FILLER
from baselines_torch import neggrad, ssd, potion
from detectors2 import seq_supervised_detector, seq_rho_from_push

DS = os.environ.get("SA_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("SA_SEEDS", "0,1,2,3,4").split(",")]
EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
OUT = os.environ.get("SA_OUT", "seq_deploy_%s.json" % DS)
SSD_CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]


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



def obfuscate_seqs(rng, fakes):
    """Attacker obfuscation on sequences: drop a random fraction of each fake's popular
    context and jitter the rest to nearby popular items; the target hits are kept,
    because removing them removes the attack."""
    out = []
    for sq in fakes:
        keep = []
        drop = rng.uniform(0.0, 0.7)
        for it in sq:
            keep.append(it)                      # target and context both kept structurally
        # drop a fraction of NON-final context tokens
        tgt = sq[-1]
        body = [it for it in sq[:-1]]
        kept = [it for it in body if rng.random() >= drop or it == tgt]
        out.append(kept + [tgt] if kept else [tgt])
    return out


s = load_split(DS); NG, NI = int(s["n_users"]), int(s["n_items"])
seqs_gen = build_seqs(s["train_u"], s["train_i"], NG, MAXLEN)
test_items = [int(x) for x in s["test_i"]]
cnt = np.bincount(s["train_i"], minlength=NI); pop = np.argsort(-cnt)[:200]
g = SASRec(NI, MAXLEN, D).to(DEV)
train_sasrec(g, seqs_gen, NI, np.random.default_rng(0), epochs=EPOCHS)

rows = []
for seed in SEEDS:
    rng = np.random.default_rng(1000 + seed)
    target = int(rng.choice(np.where((cnt >= 10) & (cnt <= 100))[0]))
    nf = round(FRAC_FAKE * NG)
    fakes = make_fake_seqs(rng, nf, target, pop)
    fakes = obfuscate_seqs(np.random.default_rng(50 + seed), fakes)
    seqs_all = seqs_gen + fakes
    pm = SASRec(NI, MAXLEN, D).to(DEV)
    train_sasrec(pm, seqs_all, NI, np.random.default_rng(seed), epochs=EPOCHS)
    _, grf, _, _ = eval_sasrec(g, seqs_gen, target, test_items, NI)

    flags, q = seq_supervised_detector(np.random.default_rng(600 + seed), seqs_all, NG,
                                       NI, nf, pop, make_fake_seqs, FILLER)
    rho_hat, item1 = seq_rho_from_push(seqs_all, NI, flags, q)
    item = item1 - 1                      # sequences store item+1 (0=pad)
    fakeset = set(range(NG, NG + nf))
    recall = len(flags & fakeset) / max(len(fakeset), 1)
    precision = len(flags & fakeset) / max(len(flags), 1)
    caught = np.zeros(len(seqs_all), bool)
    for i in flags:
        caught[i] = True
    ret = [i for i in range(len(seqs_all)) if not caught[i] and len(seqs_all[i]) >= 2]
    cau = [i for i in range(len(seqs_all)) if caught[i] and len(seqs_all[i]) >= 2]
    base = {"dataset": DS, "seed": seed, "target": int(target), "recall": recall,
            "precision": precision, "rho_push": rho_hat, "push_hit": bool(item == target)}

    def rec(name, m):
        _, rf, _, _ = eval_sasrec(m, seqs_gen, target, test_items, NI)
        ov = topk_overlap_sasrec(m, g, seqs_gen)
        rows.append({**base, "method": name, "dc": float(abs(rf - grf)), "overlap": float(ov)})
        json.dump(rows, open("results/" + OUT, "w"))

    rec("poisoned", pm)
    if not cau:
        print(f"[sd] {DS} s{seed} recall {recall:.2f} -- no caught, poisoned only", flush=True)
        continue
    rm = SASRec(NI, MAXLEN, D).to(DEV)
    train_sasrec(rm, [seqs_all[i] for i in ret], NI, np.random.default_rng(seed), epochs=EPOCHS)
    rec("retrain-partial", rm)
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

    rec("NegGrad+", neggrad(pm, lr_, lf_, np.random.default_rng(seed), epochs=40, lr=1e-3))
    rec("SSD", ssd(pm, lr_, lf_, np.random.default_rng(seed)))
    rec("Potion", potion(pm, lr_, lf_, np.random.default_rng(seed), ff))
    rec("signed-HT", mirror_sasrec(pm, seqs_all, caught, NI, max(rho_hat, 0.05),
                                   np.random.default_rng(seed), n_rounds=20, ft_epochs=4,
                                   mode="signed", score_stop=False))
    # push-confined + q: per-item weight = a(rho_hat)*mean-q-of-flagged on the pushed
    # item, 0 elsewhere. q is per-sequence; use the flagged sequences' mean q on it.
    a = (1.0 - rho_hat) / max(rho_hat, 1e-3)
    fq = np.array([q[i] for i in cau if item1 in seqs_all[i]])
    qbar = float(fq.mean()) if len(fq) else 1.0
    ai_over = np.zeros(NI + 1); ai_over[item1] = min(a * qbar, 2.0)
    rec("MIRROR (deployed)", mirror_sasrec(pm, seqs_all, caught, NI, max(rho_hat, 0.05),
                                           np.random.default_rng(seed), n_rounds=20, ft_epochs=4,
                                           mode="label_cov", score_stop=False,
                                           ai_item_override=ai_over))
    print(f"[sd] {DS} s{seed} rec={recall:.2f} prec={precision:.2f} rho={rho_hat:.2f} "
          f"hit={int(item==target)} MIR dc={rows[-1]['dc']:.3f}/ov={rows[-1]['overlap']:.3f}", flush=True)
print("SEQDEPLOY_DONE")
