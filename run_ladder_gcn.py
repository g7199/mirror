"""The same cumulative ablation on the graph instance, so all three panels of the
ladder read alike.

  reflection    one warm pass at the unshrunk weight; the caught edge leaves the
                adjacency, as on every other instance
  + shrinkage   the per-item count-shrunk weight a_i
  + iteration   the reflection point refreshed over 20 rounds  (= MIRROR)

The second arm keeps the caught edge in the adjacency at weight 1-rho (adj_mode=
"conduit"), which was the deployed setting until the ladder measured it: leaving the
edge in means the poison keeps propagating and each round reflects against a poisoned
propagation, so the error compounds. Total epoch budget is held at EP for every rung,
exactly as in the other two ladders.
"""
import json, os
import numpy as np
from run_gcn import load_implicit, make_fakes, seen_sets, train, FRAC_FAKE
from lightgcn import target_rank_frac_gcn, topk_overlap_gcn, mirror_bpr_recover

DS = os.environ.get("LG_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("LG_SEEDS", "0,1,2,3,4").split(",")]
RHOS = [float(x) for x in os.environ.get("LG_RHOS", "0.25,0.5,0.75").split(",")]
EP = int(os.environ.get("EP", 60))
OUT = os.environ.get("LG_OUT", "laddergcn_%s.json" % DS)

FULL = [("reflection",  dict(n_rounds=1,  ft_epochs=EP,          per_item_shrink=False)),
        ("+ shrinkage", dict(n_rounds=1,  ft_epochs=EP,          per_item_shrink=True)),
        ("+ iteration", dict(n_rounds=20, ft_epochs=max(EP // 20, 1), per_item_shrink=True))]
# the channel-lifted arm: score the mirror at h_u instead of C h_u, i.e. C = I
FREE = [(n + " (free)", dict(kw, mode="label")) for n, kw in FULL]
LADDER = {"full": FULL, "free": FREE, "both": FULL + FREE}[os.environ.get("LD_ARM", "both")]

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
        print(f"   rho={rho} {name:<22} dc {d:.3f}  ov {o:.3f}", flush=True)
        rows.append({"dataset": DS, "seed": seed, "rho": rho, "method": name,
                     "dc": float(d), "overlap": float(o)})
        json.dump(rows, open("results/" + OUT, "w"), indent=2)

    rec("poisoned", pm, pA, None)
    for rho in RHOS:
        nid = int(round(rho * nf))
        idu = set((np.arange(nf)[:nid] + NG).tolist())
        is_id = np.zeros(len(pui), bool)
        is_id[len(gui):] = [u in idu for u in pui[len(gui):, 0]]
        for name, kw in LADDER:
            kw = dict(kw)
            kw.setdefault("adj_mode", "delete")
            kw.setdefault("mode", "label_cov")
            m, A = mirror_bpr_recover(pstate, ntot, NI, pui, is_id, rho,
                                      np.random.default_rng(seed),
                                      score_stop=False, **kw)
            rec(name, m, A, rho)
print("LADDERGCN_DONE")
