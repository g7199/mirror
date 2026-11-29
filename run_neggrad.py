"""NegGrad gradient-ascent unlearning baseline across the 5 datasets at rho=0.5."""
import json, os
import numpy as np
import run_full as RF
from model import BiasedMF, train_als
from neggrad import neggrad_recover

import os
DATASETS = os.environ.get("DATASETS",
    "ml1m,ml100k,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [0, 1, 2, 3, 4]
ATTACKS = ["random", "average", "bandwagon", "segment"]
LR, EPOCHS, ALPHA = 0.001, 20, 1.0


def main():
    rows = []
    for ds in DATASETS:
        RF._init(ds)
        for att in ATTACKS:
            for seed in SEEDS:
                tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(att, seed)
                mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" else float(np.asarray(tr, dtype=np.float64).mean())
                pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
                train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
                gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)  # gold keeps genuine mu
                RF.TGT_SEEN = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
                import run_aush as RA; RA.set_cell_caches(gm, target, seed)
                idrng = np.random.default_rng(7000 + 100 * seed + 50)
                n_id = max(1, int(round(0.5 * nf)))
                idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
                is_id = np.array([u in idf for u in tu])
                m, t = neggrad_recover(pm, tu, ti, tr, is_id, RF.LAM, RF.NI, RF.K,
                                       epochs=EPOCHS, lr=LR, alpha=ALPHA, seed=seed)
                mm = RF.fast_all_metrics(m, target)
                rows.append({"dataset": ds, "attack": att, "seed": seed, "rho": 0.5,
                             "method": "neggrad", "target": int(target), "t_recover": t, **mm})
            print(f"[neggrad] {ds} {att} done", flush=True)
    json.dump(rows, open(os.path.join(RF.RESULTS, os.environ.get("OUT","neggrad.json")), "w"), indent=2)
    print(f"[done] {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
