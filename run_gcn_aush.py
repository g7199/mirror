"""AUSH on the graph instance, so the GAN attack is not an MF-only datapoint.

AUSH emits explicit (user, item, rating) profiles. The graph instance reads the same
corpora through the >=4 threshold that turns genuine ratings into edges, so the fake
profiles are converted the same way and nothing about the attack is reinterpreted --
which is why the graph can take AUSH as-is and the sequential instance cannot (a rating
profile carries no order, and inventing one would be our attack, not theirs).

Everything downstream is run_gcn_all's protocol verbatim: same methods, same seeds,
same rho grid, same budget.
"""
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from data import load_split
from run_gcn import seen_sets, train, FRAC_FAKE
from aush import train_aush, generate_aush_profiles, R_MAX
from lightgcn import (target_rank_frac_gcn, topk_overlap_gcn, mirror_bpr_recover,
                      signed_adj_recover, DEVICE)
from baselines_torch import neggrad, ssd, potion

DS = os.environ.get("GA_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("GA_SEEDS", "0,1,2,3,4").split(",")]
RHOS = [float(x) for x in os.environ.get("GA_RHOS", "0.25,0.5,0.75,1.0").split(",")]
EP = int(os.environ.get("EP", 60))
R_MIR = int(os.environ.get("R_MIR", 20))
FILLER = int(os.environ.get("FILLER", 64))
OUT = os.environ.get("GA_OUT", "gcnaush_%s_all.json" % DS)


def make_loss(A, edges, n_items):
    """Weighted BPR closure over a fixed edge set, as run_gcn_all builds it."""
    def f(m, rng, batch=1024):
        if len(edges) == 0:
            return torch.zeros((), device=DEVICE, requires_grad=True)
        p = rng.integers(0, len(edges), size=min(batch, len(edges)))
        u = torch.as_tensor(edges[p, 0], dtype=torch.long, device=DEVICE)
        i = torch.as_tensor(edges[p, 1], dtype=torch.long, device=DEVICE)
        j = torch.as_tensor(rng.integers(0, n_items, size=len(p)), dtype=torch.long, device=DEVICE)
        eu, ei = m.propagate(A)
        return F.softplus(-((eu[u] * (ei[i] - ei[j])).sum(-1))).mean()
    return f

s = load_split(DS)
NG, NI = int(s["n_users"]), int(s["n_items"])
THRESH = 4.0 if float(s["train_r"].max()) > 1.5 else 0.5
pos = s["train_r"] >= THRESH
gui = np.stack([s["train_u"][pos], s["train_i"][pos]], 1).astype(np.int64)
cnt = np.bincount(gui[:, 1], minlength=NI)
gseen = seen_sets(gui, NG)
gm, gA = train(NG, NI, gui, np.random.default_rng(0), EP)

rows = []
for seed in SEEDS:
    rng = np.random.default_rng(1000 + seed)
    # same eligibility pool as the classical attacks, on the implicit counts
    target = int(rng.choice(np.where((cnt >= 5) & (cnt <= 40))[0]))
    nf = round(FRAC_FAKE * NG)
    G, selected, by_user, users_ok, X, fsz = train_aush(
        rng, NG, NI, s["train_u"], s["train_i"], s["train_r"], target,
        n_selected=30, filler_size=FILLER, epochs=120)
    fu, fi, fr = generate_aush_profiles(rng, G, selected, by_user, users_ok, X, nf,
                                        target, fsz, NG)
    keep = fr >= THRESH                       # the same threshold the genuine side gets
    fui = np.stack([fu[keep] + NG, fi[keep]], 1).astype(np.int64)
    pui = np.concatenate([gui, fui], 0)
    ntot = NG + nf
    pm, pA = train(ntot, NI, pui, np.random.default_rng(seed), EP)
    pstate = {k: v.clone() for k, v in pm.state_dict().items()}
    grf = target_rank_frac_gcn(gm, gA, target, NG, gseen)

    def rec(name, model, A, rho):
        d = abs(target_rank_frac_gcn(model, A, target, NG, gseen) - grf)
        o = topk_overlap_gcn(model, A, gm, gA, NG, gseen)
        print(f"   rho={rho} {name:<16} dc {d:.3f}  ov {o:.3f}", flush=True)
        rows.append({"dataset": DS, "attack": "aush", "seed": seed, "rho": rho,
                     "method": name, "dc": float(d), "overlap": float(o)})
        json.dump(rows, open("results/" + OUT, "w"), indent=2)

    rec("poisoned", pm, pA, None)
    fake_users = np.unique(fui[:, 0])
    for rho in RHOS:
        nid = int(round(rho * len(fake_users)))
        idset = set(fake_users[:nid].tolist())
        is_id = np.zeros(len(pui), bool)
        is_id[len(gui):] = [u in idset for u in pui[len(gui):, 0]]
        rm, rA = train(ntot, NI, pui[~is_id], np.random.default_rng(seed), EP)
        rec("retrain-partial", rm, rA, rho)
        lr_ = make_loss(pA, pui[~is_id], NI); lf_ = make_loss(pA, pui[is_id], NI)
        ce = pui[is_id]

        def ff(m, _r=np.random.default_rng(seed)):
            with torch.no_grad():
                p = _r.integers(0, len(ce), size=min(2048, len(ce)))
                u = torch.as_tensor(ce[p, 0], dtype=torch.long, device=DEVICE)
                i_ = torch.as_tensor(ce[p, 1], dtype=torch.long, device=DEVICE)
                j = torch.as_tensor(_r.integers(0, NI, size=len(p)), dtype=torch.long, device=DEVICE)
                eu, ei = m.propagate(pA)
                return float(((eu[u] * (ei[i_] - ei[j])).sum(-1) > 0).float().mean())

        rec("NegGrad+", neggrad(pm, lr_, lf_, np.random.default_rng(seed), epochs=40, lr=1e-3), pA, rho)
        rec("SSD", ssd(pm, lr_, lf_, np.random.default_rng(seed)), pA, rho)
        rec("Potion", potion(pm, lr_, lf_, np.random.default_rng(seed), ff), pA, rho)
        w = np.ones(len(pui), dtype=np.float32); w[is_id] = rho - 1.0
        nm_, nA = train(ntot, NI, pui, np.random.default_rng(seed), EP, weights=w, warm=pstate)
        rec("signed-HT (loss only)", nm_, nA, rho)
        sm, sA = signed_adj_recover(pstate, ntot, NI, pui, is_id, rho,
                                    np.random.default_rng(seed), n_rounds=R_MIR,
                                    ft_epochs=max(EP // R_MIR, 1), signed_loss=True,
                                    adj_mode="signed")
        rec("signed-HT", sm, sA, rho)
        mm, mA = mirror_bpr_recover(pstate, ntot, NI, pui, is_id, rho,
                                    np.random.default_rng(seed), n_rounds=R_MIR,
                                    ft_epochs=max(EP // R_MIR, 1), mode="label_cov",
                                    adj_mode="delete", score_stop=False)
        rec("MIRROR", mm, mA, rho)
print("GCNAUSH_DONE")
