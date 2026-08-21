"""What recall does a real detector actually achieve on these attacks?

The rho grid in the paper is a design choice; this measures where on that grid a
deployed detector would land. Three unsupervised signals, each flagging as many users
as there are fakes (the budget a defender would set if it knew the injection rate --
generous, since it does not):
  RDMA        rating deviation from mean agreement (Chirita et al. 2005)
  LenEnt      profile length minus rating entropy -- a simple degree/self-similarity
              style score, included to show what a naive statistic gives here
  TVD         total variation between a profile's rating histogram and the corpus
Recall is the fraction of injected fake users the flag set contains.
"""
import os
import numpy as np
import run_full as RF
from recovery import rdma_scores

ATTACKS = os.environ.get("DT_ATTACKS", "random,average,bandwagon,segment").split(",")
DSS = os.environ.get("DT_DS", "ml1m,ml100k,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [int(x) for x in os.environ.get("DT_SEEDS", "0,1,2").split(",")]


def degsad(n_users, tu, ti, tr, n_items):
    """Length plus rating-entropy: shilling profiles are long and low-entropy."""
    cnt = np.bincount(tu, minlength=n_users).astype(np.float64)
    ent = np.zeros(n_users)
    order = np.argsort(tu, kind="stable")
    u_s, r_s = tu[order], tr[order]
    start = 0
    for u in range(n_users):
        k = int(cnt[u])
        if k:
            v, c = np.unique(r_s[start:start + k], return_counts=True)
            p = c / k
            ent[u] = -(p * np.log(p + 1e-12)).sum()
        start += k
    return cnt / max(cnt.mean(), 1) - ent


def tvd(n_users, tu, tr):
    vals = np.unique(tr)
    glob = np.array([(tr == v).mean() for v in vals])
    out = np.zeros(n_users)
    order = np.argsort(tu, kind="stable")
    u_s, r_s = tu[order], tr[order]
    cnt = np.bincount(tu, minlength=n_users)
    start = 0
    for u in range(n_users):
        k = int(cnt[u])
        if k:
            p = np.array([(r_s[start:start + k] == v).mean() for v in vals])
            out[u] = 0.5 * np.abs(p - glob).sum()
        start += k
    return out


if __name__ == "__main__":
    print("%-14s %-10s %8s %8s %8s" % ("dataset", "attack", "RDMA", "LenEnt", "TVD"))
    agg = {k: [] for k in ("RDMA", "LenEnt", "TVD")}
    for ds in DSS:
        RF._init(ds)
        for attack in ATTACKS:
            rec = {k: [] for k in agg}
            for seed in SEEDS:
                tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
                fake = set(int(x) for x in fake_ids)
                for name, sc in (("RDMA", rdma_scores(ntot, tu, ti, tr, RF.NI)),
                                 ("LenEnt", degsad(ntot, tu, ti, tr, RF.NI)),
                                 ("TVD", tvd(ntot, tu, tr))):
                    flag = set(np.argsort(-sc)[:len(fake)].tolist())
                    rec[name].append(len(flag & fake) / max(len(fake), 1))
            print("%-14s %-10s %8.2f %8.2f %8.2f" % (ds, attack, np.mean(rec["RDMA"]),
                                                     np.mean(rec["LenEnt"]), np.mean(rec["TVD"])))
            for k in agg:
                agg[k] += rec[k]
    print("\npooled recall:  " + "   ".join("%s %.2f" % (k, np.mean(v)) for k, v in agg.items()))
