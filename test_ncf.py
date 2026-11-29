"""Neural-generality test: does MIRROR remove the attack on NeuMF (a deep pointwise
recommender, no closed form) with the identical data-transformation recipe?
Trains clean + poisoned NeuMF, MIRROR-recovers, reports target HR@10 + top-K overlap."""
import os, numpy as np, torch
import run_full as RF
from model import DEV
from ncf import NeuMF, train_ncf, mirror_recover_ncf, _fit
import copy

DS = os.environ.get("NCF_DS", "ml100k")
ATTACKS = os.environ.get("NCF_ATT", "average,bandwagon,segment").split(",")
SEEDS = [int(x) for x in os.environ.get("NCF_SEEDS", "0,1,2").split(",")]
RHOS = [0.5]
EPOCHS = int(os.environ.get("NCF_EPOCHS", 25))
K = 16


def full_scores(model, NG, NI):
    model.eval()
    us = torch.arange(NG, device=DEV)
    out = torch.empty(NG, NI, device=DEV)
    with torch.no_grad():
        for s in range(0, NI, 512):
            e = min(s + 512, NI)
            items = torch.arange(s, e, device=DEV)
            uu = us.repeat_interleave(e - s); ii = items.repeat(NG)
            out[:, s:e] = model(uu, ii).view(NG, e - s)
    model.train()
    return out


def metrics(model, target, NG, NI, TBU, seen_cnt):
    """Returns (target HR@10, target rankfrac, held-out NDCG@10, test RMSE). Utility uses
    the model's OWN held-out ranking quality (NDCG) + RMSE -- overlap-with-gold is
    meaningless for SGD-trained NeuMF (independent runs share ~10% of top-K)."""
    sc = full_scores(model, NG, NI)
    for u, items in TBU.items():
        if u < NG:
            sc[u, list(items)] = -1e9
    tv = sc[:, target]
    seen_t = torch.tensor([target in TBU.get(u, ()) for u in range(NG)], device=DEV)
    greater = (sc > tv[:, None]).sum(1)
    keep = ~seen_t
    hr10 = float(((greater < 10) & keep).sum() / keep.sum())
    rf = float((greater.double() / torch.tensor(np.maximum(NI - seen_cnt, 1), device=DEV))[keep].mean())
    # held-out NDCG@10 (leave-one-out): rank each test item among the user's unseen items
    tu = torch.as_tensor(RF.S["test_u"], dtype=torch.long, device=DEV)
    ti = torch.as_tensor(RF.S["test_i"], dtype=torch.long, device=DEV)
    m = tu < NG; tu, ti = tu[m], ti[m]
    ts = sc[tu, ti]
    rank = (sc[tu] > ts[:, None]).sum(1)
    hit = (rank < 10).double()
    ndcg = float((hit / torch.log2(rank.double() + 2)).mean())
    with torch.no_grad():
        tr = torch.as_tensor(RF.S["test_r"], dtype=torch.float32, device=DEV)[m]
        rmse = float(torch.sqrt(torch.mean((model(tu, ti) - tr) ** 2)))
    return hr10, rf, ndcg, rmse


def main():
    RF._init(DS)
    NG, NI = RF.NG, RF.NI
    seen_cnt = RF.SEEN_CNT
    # clean/gold NeuMF once (reference for target HR@10 = attack-free level)
    print(f"== NeuMF MIRROR test | {DS} | epochs={EPOCHS} ==", flush=True)
    gold = train_ncf(NG, NI, RF.S["train_u"], RF.S["train_i"], RF.S["train_r"], K, RF.MU, epochs=EPOCHS, seed=0)
    for attack in ATTACKS:
        rows = {"poisoned": [], "mirror": [], "retrain_partial": [], "gold": []}
        for seed in SEEDS:
            tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
            pm = train_ncf(ntot, NI, tu, ti, tr, K, RF.MU, epochs=EPOCHS, seed=seed)
            rows["gold"].append(metrics(gold, target, NG, NI, RF.TBU, seen_cnt))
            for rho in RHOS:
                idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
                n_id = max(1, int(round(rho * nf)))
                id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
                is_id = np.array([u in id_fakes for u in tu]); rho_eff = n_id / nf
                mm, _ = mirror_recover_ncf(pm, ntot, NI, tu, ti, tr, is_id, rho_eff, K, RF.MU,
                                           n_rounds=5, ft_epochs=3, seed=seed)
                keep = ~is_id
                rp = copy.deepcopy(pm)
                _fit(rp, tu[keep], ti[keep], tr[keep], epochs=max(6, EPOCHS // 3), lr=1e-3, seed=seed)
                rows["poisoned"].append(metrics(pm, target, NG, NI, RF.TBU, seen_cnt))
                rows["mirror"].append(metrics(mm, target, NG, NI, RF.TBU, seen_cnt))
                rows["retrain_partial"].append(metrics(rp, target, NG, NI, RF.TBU, seen_cnt))
        print(f"\n[{attack}]  (mean over {len(SEEDS)} seeds, rho=0.5)")
        for m in ["poisoned", "retrain_partial", "mirror", "gold"]:
            a = np.array(rows[m])
            print(f"  {m:16s} tgtHR@10={a[:,0].mean():.3f} tgt_rf={a[:,1].mean():.3f} NDCG@10={a[:,2].mean():.3f} testRMSE={a[:,3].mean():.3f}", flush=True)
        import json
        _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"ncf_{DS}.json")
        # accumulate across attacks WITHIN this run only; never merge a stale file
        # from a previous run (that once duplicated every cell -> mixed-pool means)
        global _SEEN_OUT
        try:
            _SEEN_OUT
        except NameError:
            _SEEN_OUT = True
            _prev = []
        else:
            _prev = json.load(open(_p)) if os.path.exists(_p) else []
        for m in ["poisoned", "retrain_partial", "mirror", "gold"]:
            for s_i, (h, rf, nd, rm) in enumerate(rows[m]):
                _prev.append({"dataset": DS, "attack": attack, "seed": SEEDS[s_i % len(SEEDS)],
                              "method": m, "rho": 0.5, "tgt_hr10": h, "tgt_rf": rf,
                              "ndcg10": nd, "test_rmse": rm})
        json.dump(_prev, open(_p, "w"), indent=2)


if __name__ == "__main__":
    main()
