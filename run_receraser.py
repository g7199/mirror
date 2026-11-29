"""RecEraser / SISA sharding baseline on the 5 datasets at rho=0.5.
Recovers the target metric + top-K overlap with the clean model (utility)."""
import json, os
import numpy as np
import torch
import run_full as RF
from receraser import receraser_recover, receraser_faithful_recover, target_metrics
from model import DEV

import os
DATASETS = os.environ.get("DATASETS", "ml1m,ml100k,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [0, 1, 2, 3, 4]
ATTACKS = ["random", "average", "bandwagon", "segment"]


def overlap_with_gold(rec_scores, gold_model, NG, train_rows_gen, K=10, n_sample=400, seed=0):
    """Jaccard top-K overlap of RecEraser's genuine-user lists with the clean model."""
    rng = np.random.default_rng(seed)
    users = rng.choice(NG, size=min(n_sample, NG), replace=False)
    rec = rec_scores.clone(); ru, ri = train_rows_gen
    rec[ru, ri] = -float("inf")
    with torch.no_grad():
        gsc = (gold_model.mu + gold_model.bu[:NG, None] + gold_model.bi[None, :]
               + gold_model.P[:NG] @ gold_model.Q.T)
        gsc[ru, ri] = -float("inf")
        tot = 0.0
        for u in users:
            a = set(torch.topk(rec[u], K).indices.tolist())
            b = set(torch.topk(gsc[u], K).indices.tolist())
            tot += len(a & b) / len(a | b)
    return tot / len(users)


def main():
    rows = []
    for ds in DATASETS:
        RF._init(ds); S = RF.S; NG = RF.NG; NI = RF.NI; MU = RF.MU
        from model import BiasedMF
        gm = BiasedMF(NG, NI, RF.K, RF.LAM, MU); gm.load_flat(RF.GOLD)
        ru = torch.as_tensor(S["train_u"][S["train_u"] < NG], dtype=torch.long, device=DEV)
        ri = torch.as_tensor(S["train_i"][S["train_u"] < NG], dtype=torch.long, device=DEV)
        for att in ATTACKS:
            for seed in SEEDS:
                tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(att, seed)
                mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" else float(np.asarray(tr, dtype=np.float64).mean())
                tgt_seen = np.array([target in RF.TBU.get(u, ()) for u in range(NG)])
                idrng = np.random.default_rng(7000 + 100 * seed + 50)
                n_id = max(1, int(round(0.5 * nf)))
                idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
                ARM = os.environ.get("ARM", "random")
                _fn = receraser_faithful_recover if ARM == "faithful" else receraser_recover
                rec, _pois = _fn(tu, ti, tr, ntot, NI, NG, fake_ids, idf,
                                               RF.K, RF.LAM, mu_dep, RF.NIT_RETRAIN, seed=seed)
                rf, hr = target_metrics(rec, target, RF.SEEN_CNT, tgt_seen, (ru, ri))
                ov = overlap_with_gold(rec, gm, NG, (ru, ri), seed=seed)
                rows.append({"dataset": ds, "attack": att, "seed": seed, "rho": 0.5,
                             "method": ("receraser_faithful" if ARM == "faithful" else "receraser"), "target": int(target),
                             "target_hr10": hr, "target_rankfrac": rf, "topk_overlap_gold": ov})
            print(f"[receraser] {ds} {att} done", flush=True)
    json.dump(rows, open(os.path.join(RF.RESULTS, os.environ.get("OUT", "receraser.json")), "w"), indent=2)
    print(f"[done] {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
