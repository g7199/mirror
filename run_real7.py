"""The deployed arm: every dial estimated by the operator, none fixed by us.

Same cells, same obfuscated attacks, same classifier flags as run_real2 (identical rng
chains), so its rows merge with real2's baselines. One arm:

  MIRROR (deployed)   rho-hat from the pushed item's excess max-mass (rho_from_push),
                      mirrors at min(a(rho-hat) * q_u, 2), originals at 1 - q_u
-> real3_mf.json
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

import run_full as RF
from model import BiasedMF, train_als, target_rank_frac, topk_overlap_with_gold
from recovery import mirror_recover
from run_real_mf import build, AUSH_DS
from run_real2 import obfuscate
from detectors2 import supervised_detector, rho_from_push2

OUT = os.environ.get("OUT", "real7_mf.json")
DATASETS = os.environ.get("DATASETS",
    "ml100k,ml1m,ciao,yelp_phoenix,goodreads_comics,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
CAP = 2.0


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
    rho_hat, item = rho_from_push2(tu, ti, tr, ntot, RF.NI, flags, q)
    is_id = np.array([u in flags for u in tu])
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target),
            "recall": recall, "precision": precision, "rho_push": rho_hat,
            "push_item": int(item), "push_hit": bool(item == target)}

    # push-confined: mirrors only on the flagged rows OF THE ESTIMATED PUSH ITEM.
    # The estimator names the campaign's target; the correction is then confined to
    # it, which is the channel constraint made deployment-concrete. False-positive
    # exposure is bounded to that one item by construction, so the q-discount that
    # was needed when every row was mirrored is not needed here.
    fmask = np.zeros(ntot, bool); fmask[list(flags)] = True
    sel = fmask[tu] & (ti == item)
    tu2 = np.concatenate([tu, tu[sel]]); ti2 = np.concatenate([ti, ti[sel]])
    tr2 = np.concatenate([tr, tr[sel]])
    is_id2 = np.concatenate([np.zeros(len(tu), bool), np.ones(int(sel.sum()), bool)])
    w_base = np.ones(len(tu2)); w_base[:len(tu)][sel] = 1.0 - q[tu[sel]]
    a = (1.0 - rho_hat) / max(rho_hat, 1e-3)
    w_id = np.zeros(len(tu2)); w_id[is_id2] = np.minimum(a * q[tu2[is_id2]], CAP)
    m, _, _ = mirror_recover(pm, tu2, ti2, tr2, is_id2, rho_hat, RF.LAM, RF.NI, RF.K,
                             n_rounds=20, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=False, score_stop=False,
                             w_id_override=w_id, w_base=w_base, latent_rank=0, n_gen=RF.NG)
    return [{**base, "method": "MIRROR (push-confined+q)",
             "dc": float(abs(target_rank_frac(m, target, RF.NG, RF.SEEN_CNT, gseen) - grf)),
             "overlap": float(topk_overlap_with_gold(m, gm, RF.NG, RF.TBU, K=10, n_sample=400))}]


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[r7] {a[0]} {a[1]} s{a[2]} {time.time()-t0:.0f}s rho={r[0]['rho_push']:.2f} "
          f"hit={int(r[0]['push_hit'])} dc={r[0]['dc']:.2f} ov={r[0]['overlap']:.2f}", flush=True)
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
    print("REAL7_DONE", flush=True)


if __name__ == "__main__":
    main()
