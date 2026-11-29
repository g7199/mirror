"""The same cumulative ablation on the MF instance, so the two ladders read alike.

  reflection    one round, unshrunk weight, caught rows dropped, full latent channel
  + channel     the caught row enters the item solve through phi_u = [1;0] only
  + shrinkage   the per-item count-shrunk weight a_i
  + iteration   20 rounds, each an exact block re-solve  (= MIRROR)
"""
import json, os
import numpy as np, torch
import run_full as RF
from model import BiasedMF, train_als
from recovery import mirror_recover

DS = os.environ.get("LM_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("LM_SEEDS", "0,1,2").split(",")]
RHOS = [float(x) for x in os.environ.get("LM_RHOS", "0.25,0.5,0.75").split(",")]
ATTACKS = os.environ.get("LM_ATTACKS", "random,average,bandwagon,segment").split(",")
OUT = os.environ.get("LM_OUT", "laddermf_%s.json" % DS)
FULL = [("reflection",   dict(n_rounds=1,  per_item_shrink=False, latent_rank=0)),
        ("+ shrinkage",  dict(n_rounds=1,  per_item_shrink=True,  latent_rank=0)),
        ("+ iteration",  dict(n_rounds=20, per_item_shrink=True,  latent_rank=0))]
FREE = [(n + " (free)", dict(kw, latent_rank=None)) for n, kw in FULL]
LADDER = {"full": FULL, "free": FREE, "both": FULL + FREE}[os.environ.get("LD_ARM", "both")]
RF._init(DS)
rows = []
for attack in ATTACKS:
    for seed in SEEDS:
        tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
        mu_dep = float(np.asarray(tr, dtype=np.float64).mean())
        pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
        train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
        gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)
        RF.TGT_SEEN = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
        with torch.no_grad():
            RF.GTP_TEST = gm.predict(RF.TEST_U, RF.TEST_I)
            gSm = RF._masked_scores(gm)
            srng = np.random.default_rng(9 + seed)
            RF.SAMPLE_UTOPK = torch.as_tensor(srng.choice(RF.NG, size=min(400, RF.NG), replace=False),
                                              dtype=torch.long, device=gSm.device)
            RF.GOLD_TOPK = torch.topk(gSm[RF.SAMPLE_UTOPK], 10, dim=1).indices.tolist()
            idxs = srng.choice(len(RF.S["test_u"]), size=min(3000, len(RF.S["test_u"])), replace=False)
            RF.SAMPLE_U = torch.as_tensor(RF.S["test_u"][idxs], dtype=torch.long, device=gSm.device)
            RF.SAMPLE_I = torch.as_tensor(RF.S["test_i"][idxs], dtype=torch.long, device=gSm.device)
            RF.GTP_SAMPLE = gm.predict(RF.SAMPLE_U, RF.SAMPLE_I)
        grf = RF.fast_all_metrics(gm, target)["target_rankfrac"]

        def rec(name, m, rho):
            met = RF.fast_all_metrics(m, target)
            d = abs(met["target_rankfrac"] - grf)
            print(f"   {attack} s{seed} rho={rho} {name:<14} dc {d:.3f} ov {met['topk_overlap_gold']:.3f}",
                  flush=True)
            rows.append({"dataset": DS, "attack": attack, "seed": seed, "rho": rho,
                         "method": name, "dc": float(d),
                         "overlap": float(met["topk_overlap_gold"])})
            json.dump(rows, open("results/" + OUT, "w"), indent=2)

        rec("poisoned", pm, None)
        for rho in RHOS:
            nid = int(round(rho * nf))
            idset = set(int(x) for x in fake_ids[:nid])
            is_id = np.array([u in idset for u in tu])
            for name, kw in LADDER:
                m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho, RF.LAM, RF.NI, RF.K,
                                         seed=seed, n_gen=RF.NG, inner_iter=8,
                                         score_stop=False, **kw)
                rec(name, m, rho)
print("LADDERMF_DONE")
