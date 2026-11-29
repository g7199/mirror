"""Every method on the graph instance, evaluated on identical cells with both metrics:
dc (did the target come back to where the clean model puts it) and top-K overlap with
the clean model (did the recommender survive). Trains gold and poisoned once per cell
and shares them, so all rows see exactly the same model and target."""
import json, os
import numpy as np, torch
import torch.nn.functional as F
from run_gcn import load_implicit, make_fakes, seen_sets, train, FRAC_FAKE
from lightgcn import (target_rank_frac_gcn, topk_overlap_gcn, mirror_bpr_recover,
                      signed_adj_recover, DEVICE)
from baselines_torch import neggrad, ssd, potion

DS = os.environ.get("GA_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("GA_SEEDS", "0,1,2,3,4").split(",")]
RHOS = [float(x) for x in os.environ.get("GA_RHOS", "0.25,0.5,0.75,1.0").split(",")]
EP = int(os.environ.get("EP", 60))
R_MIR = int(os.environ.get("R_MIR", 20))
OUT = os.environ.get("GA_OUT", "gcn_%s_all.json" % DS)


def make_loss(A, edges, n_items):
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


rows = []
s, NG, NI, gui, cnt = load_implicit(DS)
gseen = seen_sets(gui, NG)
gm, gA = train(NG, NI, gui, np.random.default_rng(0), EP)
for seed in SEEDS:
    rng = np.random.default_rng(1000 + seed)
    target = int(rng.choice(np.where((cnt >= 5) & (cnt <= 40))[0]))
    nf = round(FRAC_FAKE * NG)
    fakes = make_fakes(rng, NI, target, nf, cnt)
    pui = np.concatenate([gui, np.stack([fakes[:, 0] + NG, fakes[:, 1]], 1)], 0)
    ntot = NG + nf
    pm, pA = train(ntot, NI, pui, np.random.default_rng(seed), EP)
    pstate = {k: v.clone() for k, v in pm.state_dict().items()}
    grf = target_rank_frac_gcn(gm, gA, target, NG, gseen)

    def rec(name, model, A, rho):
        d = abs(target_rank_frac_gcn(model, A, target, NG, gseen) - grf)
        o = topk_overlap_gcn(model, A, gm, gA, NG, gseen)
        print(f"   rho={rho} {name:<16} dc {d:.3f}  ov {o:.3f}", flush=True)
        rows.append({"dataset": DS, "seed": seed, "rho": rho, "method": name,
                     "dc": float(d), "overlap": float(o)})
        json.dump(rows, open("results/" + OUT, "w"), indent=2)

    rec("poisoned", pm, pA, None)
    for rho in RHOS:
        nid = int(round(rho * nf))
        idu = set((np.arange(nf)[:nid] + NG).tolist())
        is_id = np.zeros(len(pui), bool)
        is_id[len(gui):] = [u in idu for u in pui[len(gui):, 0]]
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
        # (a) the naive realization: put the HT weight, negative, straight into the
        #     trainer and warm-refit once. This is what "just use the HT weights" means.
        w = np.ones(len(pui), dtype=np.float32); w[is_id] = rho - 1.0
        nm_, nA = train(ntot, NI, pui, np.random.default_rng(seed), EP, weights=w, warm=pstate)
        rec("signed-HT (loss only)", nm_, nA, rho)   # supplement only
        # (b) the same estimand given MIRROR's entire pipeline, reflection swapped for
        #     the signed loss: the control that isolates the reflection itself.
        # The faithful graph realisation of the HT correction: the caught edges enter
        # message passing at weight -a_i, which is what "put the negative weight in the
        # model" means for a propagator. Giving it the 1-rho conduit instead would be
        # handing it the channel constraint of Sec. 4, i.e. our design, not its own.
        sm, sA = signed_adj_recover(pstate, ntot, NI, pui, is_id, rho, np.random.default_rng(seed),
                                    n_rounds=R_MIR, ft_epochs=max(EP // R_MIR, 1),
                                    signed_loss=True, adj_mode="signed")
        rec("signed-HT", sm, sA, rho)
        mm, mA = mirror_bpr_recover(pstate, ntot, NI, pui, is_id, rho, np.random.default_rng(seed),
                                    n_rounds=R_MIR, ft_epochs=max(EP // R_MIR, 1),
                                    mode="label_cov", adj_mode="delete", score_stop=False)
        rec("MIRROR", mm, mA, rho)
print("GCNALL_DONE")
