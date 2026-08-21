"""Deployment, second design: an operator-trained detector against obfuscated attacks.

The operator trains its own classifier on a labelled battery of the published attack
types (random, average, bandwagon, segment; clean profiles, Williams-style features)
and deploys it. The live attacker obfuscates -- drops a random fraction of each fake's
filler and jitters the rest (Williams et al. 2007), keeping only the push on the
target -- and AUSH stays entirely outside the battery. Measured on the probe this
yields recall 0.02-1.0 and precision 0.24-0.74 across cells: the partial-identification
regime, produced by the attacker rather than assumed.

Arms (all on the identical flag set):
  retrain-partial / NegGrad+ / SSD grid / Potion / signed-HT (rho 0.5)
  MIRROR rho=0.5              the fixed deployed weight
  MIRROR rho=rho_val          the classifier's held-out battery recall (0.95-ish;
                              over-credits under obfuscation -> errs upward, Sec. 5)
  MIRROR rho=0.5 + q-hat      classifier probability as the poison posterior:
                              originals at 1-q, mirrors at a*q  (the S6.5 device with
                              the detector's own calibrated score)
-> real2_mf.json
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

import run_full as RF
from model import BiasedMF, train_als, target_rank_frac, topk_overlap_with_gold
from recovery import mirror_recover, cure_recover
from neggrad import neggrad_recover
from ssd import ssd_recover
from run_real_mf import build, AUSH_DS
from detectors2 import supervised_detector

OUT = os.environ.get("OUT", "real2_mf.json")
DATASETS = os.environ.get("DATASETS",
    "ml100k,ml1m,ciao,yelp_phoenix,goodreads_comics,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
SSD_CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]
CAP = 2.0


def obfuscate(rng, tu, ti, tr, fake_ids):
    """Attacker-side obfuscation: per fake, drop a random fraction of the filler and
    jitter what remains; the maximum-rating push on the target is kept, because
    removing it would remove the attack."""
    fake = set(int(x) for x in fake_ids)
    keep = np.ones(len(tu), bool)
    tr2 = tr.copy().astype(np.float64)
    lo, hi = float(tr.min()), float(tr.max())
    for u in fake:
        rows = np.where(tu == u)[0]
        vmax = tr[rows].max()
        drop = rng.uniform(0.0, 0.7)
        for r in rows:
            if tr[r] == vmax:
                continue
            if rng.random() < drop:
                keep[r] = False
            else:
                tr2[r] = float(np.clip(tr2[r] + rng.normal(0, 0.7), lo, hi))
    return tu[keep], ti[keep], tr2[keep]


def run_cell(ds, attack, seed):
    tu0, ti0, tr0, ntot, fake_ids, target, nf = build(ds, attack, seed)
    tu, ti, tr = obfuscate(np.random.default_rng(50 + seed), tu0, ti0, tr0, fake_ids)
    mu_dep = float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
    gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)
    gseen = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
    RF.TGT_SEEN = gseen
    grf = target_rank_frac(gm, target, RF.NG, RF.SEEN_CNT, gseen)
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])

    flags, rho_val, q = supervised_detector(np.random.default_rng(600 + seed),
                                            tu, ti, tr, ntot, RF.NI, nf)
    fake = set(int(x) for x in fake_ids)
    recall = len(flags & fake) / max(len(fake), 1)
    precision = len(flags & fake) / max(len(flags), 1)
    is_id = np.array([u in flags for u in tu])
    keep = ~is_id
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target),
            "recall": recall, "precision": precision, "n_flagged": len(flags),
            "rho_val": rho_val}

    def met(m):
        return {"dc": float(abs(target_rank_frac(m, target, RF.NG, RF.SEEN_CNT, gseen) - grf)),
                "overlap": float(topk_overlap_with_gold(m, gm, RF.NG, RF.TBU, K=10, n_sample=400))}

    rows = [{**base, "method": "poisoned", **met(pm)}]
    rmod = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
              n_iter=RF.NIT_RETRAIN, warm_start=pm.flat().clone())
    rows.append({**base, "method": "retrain-partial", **met(rmod)})
    m, _ = neggrad_recover(pm, tu, ti, tr, is_id, RF.LAM, RF.NI, RF.K,
                           epochs=20, lr=1e-3, alpha=1.0, seed=seed)
    rows.append({**base, "method": "NegGrad+", **met(m)})
    for (al, be) in SSD_CONFIGS:
        m, _ = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=al, beta=be, n_steps=1)
        rows.append({**base, "method": "SSD", "alpha": al, "beta": be, **met(m)})
    m, _ = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=0.1, beta=0.1, n_steps=5)
    rows.append({**base, "method": "Potion", **met(m)})
    smod, _, _ = cure_recover(pm, tu, ti, tr, is_id, 0.5, 1.0, RF.LAM, RF.NI, RF.K,
                              RF.NIT_NEUT, latent_rank=0, seed=seed)
    rows.append({**base, "method": "signed-HT", **met(smod)})
    for tag, rh in (("MIRROR (rho=0.5)", 0.5), ("MIRROR (rho=val)", rho_val)):
        m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rh, RF.LAM, RF.NI, RF.K,
                                 n_rounds=20, inner_iter=8, seed=seed, val=val,
                                 val_tol=0.02, per_item_shrink=True, latent_rank=0,
                                 score_stop=False, n_gen=RF.NG)
        rows.append({**base, "method": tag, **met(m)})
    # q-hat arm: originals of flagged rows at 1-q, appended mirrors at min(a q, CAP)
    sel = is_id
    tu2 = np.concatenate([tu, tu[sel]]); ti2 = np.concatenate([ti, ti[sel]])
    tr2 = np.concatenate([tr, tr[sel]])
    is_id2 = np.concatenate([np.zeros(len(tu), bool), np.ones(int(sel.sum()), bool)])
    w_base = np.ones(len(tu2)); w_base[:len(tu)][sel] = 1.0 - q[tu[sel]]
    a = 1.0                                            # (1-0.5)/0.5
    w_id = np.zeros(len(tu2)); w_id[is_id2] = np.minimum(a * q[tu2[is_id2]], CAP)
    m, _, _ = mirror_recover(pm, tu2, ti2, tr2, is_id2, 0.5, RF.LAM, RF.NI, RF.K,
                             n_rounds=20, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=False, score_stop=False,
                             w_id_override=w_id, w_base=w_base, latent_rank=0, n_gen=RF.NG)
    rows.append({**base, "method": "MIRROR (q-hat)", **met(m)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[r2] {a[0]} {a[1]} s{a[2]} {time.time()-t0:.0f}s "
          f"recall={r[0]['recall']:.2f} prec={r[0]['precision']:.2f}", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, OUT)
    for ds in DATASETS:
        atts = ["random", "average", "bandwagon", "segment"] + (["aush"] if ds in AUSH_DS else [])
        cells = [(ds, a, s) for a in atts for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} done, {len(allr)} rows", flush=True)
    print("REAL2_DONE", flush=True)


if __name__ == "__main__":
    main()
