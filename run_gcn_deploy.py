"""The deployment table on the graph instance: same detector, same obfuscated attacks,
same push estimator as the MF deployment, then LightGCN recovery from the flags.

The detector and rho estimator run on the RATINGS (what the operator holds before the
>=4 threshold turns them into edges), so run_real2's supervised_detector and
rho_from_push2 apply unchanged. MIRROR then confines its mirror to the estimated push
item's flagged edges, weighted by the classifier posterior q -- the graph form of the
push-confined+q arm.
-> gcn_deploy_<ds>.json
"""
import json, os
import numpy as np
import torch, torch.nn.functional as F
from data import load_split
from run_gcn import seen_sets, train, FRAC_FAKE
from run_gcn_aush import make_loss
from run_real2 import obfuscate
from detectors2 import supervised_detector, rho_from_push2
from lightgcn import (target_rank_frac_gcn, topk_overlap_gcn, mirror_bpr_recover,
                      signed_adj_recover, DEVICE)
from baselines_torch import neggrad, ssd, potion
from attacks import choose_target as _ct, AttackConfig, generate_profiles, generate_segment_profiles

DS = os.environ.get("GA_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("GA_SEEDS", "0,1,2,3,4").split(",")]
EP = int(os.environ.get("EP", 60)); R_MIR = int(os.environ.get("R_MIR", 20))
FILLER = int(os.environ.get("FILLER", 64))
OUT = os.environ.get("GA_OUT", "gcn_deploy_%s.json" % DS)
SSD_CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]

s = load_split(DS)
NG, NI = int(s["n_users"]), int(s["n_items"])
THRESH = 4.0 if float(s["train_r"].max()) > 1.5 else 0.5


def ratings_to_edges(tu, ti, tr):
    keep = tr >= THRESH
    return np.stack([tu[keep], ti[keep]], 1).astype(np.int64)


def build_attack(attack, seed):
    """Classical/AUSH attack as EXPLICIT ratings (tu,ti,tr) on the genuine ratings, so
    the detector sees the same object it does on MF; obfuscated the same way."""
    rng = np.random.default_rng(1000 + seed)
    nf = round(FRAC_FAKE * NG)
    tu_g, ti_g, tr_g = s["train_u"], s["train_i"], s["train_r"]
    cnt = np.bincount(ti_g, minlength=NI)
    target = int(rng.choice(np.where((cnt >= 5) & (cnt <= 40))[0]))
    if attack == "segment":
        fu, fi, fr = generate_segment_profiles(rng, NI, tu_g, ti_g, tr_g, target, nf, FILLER)
    else:
        cfg = AttackConfig(kind=attack, n_fake=nf, filler_size=FILLER)
        fu, fi, fr = generate_profiles(cfg, rng, NI, ti_g, tr_g, target)
    fu = fu + NG
    tu = np.concatenate([tu_g, fu]); ti = np.concatenate([ti_g, fi])
    tr = np.concatenate([tr_g, fr.astype(tr_g.dtype)])
    ntot = NG + nf
    fake_ids = np.arange(NG, NG + nf)
    return tu, ti, tr, ntot, fake_ids, target, nf


gm, gA = train(NG, NI, ratings_to_edges(s["train_u"], s["train_i"], s["train_r"]),
               np.random.default_rng(0), EP)
gseen = seen_sets(gm and s and None or None, NG) if False else None
gseen = seen_sets(ratings_to_edges(s["train_u"], s["train_i"], s["train_r"]), NG)

rows = []
for seed in SEEDS:
    for attack in ["random", "average", "bandwagon", "segment"]:
        tu0, ti0, tr0, ntot, fake_ids, target, nf = build_attack(attack, seed)
        tu, ti, tr = obfuscate(np.random.default_rng(50 + seed), tu0, ti0, tr0, fake_ids)
        pui = ratings_to_edges(tu, ti, tr)
        pm, pA = train(ntot, NI, pui, np.random.default_rng(seed), EP)
        pstate = {k: v.clone() for k, v in pm.state_dict().items()}
        grf = target_rank_frac_gcn(gm, gA, target, NG, gseen)

        flags, rho_val, q = supervised_detector(np.random.default_rng(600 + seed),
                                                tu, ti, tr, ntot, NI, nf)
        rho_hat, item = rho_from_push2(tu, ti, tr, ntot, NI, flags, q)
        fake = set(int(x) for x in fake_ids)
        recall = len(flags & fake) / max(len(fake), 1)
        precision = len(flags & fake) / max(len(flags), 1)
        # edge-level flags: an edge is flagged if its user is flagged
        is_id = np.array([u in flags for u in pui[:, 0]])
        keep = ~is_id
        base = {"dataset": DS, "attack": attack, "seed": seed, "target": int(target),
                "recall": recall, "precision": precision, "rho_push": rho_hat,
                "push_hit": bool(item == target)}

        def rec(name, model, A):
            rows.append({**base, "method": name,
                         "dc": float(abs(target_rank_frac_gcn(model, A, target, NG, gseen) - grf)),
                         "overlap": float(topk_overlap_gcn(model, A, gm, gA, NG, gseen))})
            json.dump(rows, open("results/" + OUT, "w"))

        rec("poisoned", pm, pA)
        rm, rA = train(ntot, NI, pui[keep], np.random.default_rng(seed), EP)
        rec("retrain-partial", rm, rA)
        lr_ = make_loss(pA, pui[keep], NI); lf_ = make_loss(pA, pui[is_id], NI)
        ce = pui[is_id]

        def ff(m, _r=np.random.default_rng(seed)):
            with torch.no_grad():
                if len(ce) == 0:
                    return 0.0
                p = _r.integers(0, len(ce), size=min(2048, len(ce)))
                u = torch.as_tensor(ce[p, 0], dtype=torch.long, device=DEVICE)
                i_ = torch.as_tensor(ce[p, 1], dtype=torch.long, device=DEVICE)
                j = torch.as_tensor(_r.integers(0, NI, size=len(p)), dtype=torch.long, device=DEVICE)
                eu, ei = m.propagate(pA)
                return float(((eu[u] * (ei[i_] - ei[j])).sum(-1) > 0).float().mean())

        rec("NegGrad+", neggrad(pm, lr_, lf_, np.random.default_rng(seed), epochs=40, lr=1e-3), pA)
        rec("SSD", ssd(pm, lr_, lf_, np.random.default_rng(seed)), pA)
        rec("Potion", potion(pm, lr_, lf_, np.random.default_rng(seed), ff), pA)
        sm, sA = signed_adj_recover(pstate, ntot, NI, pui, is_id, max(rho_hat, 0.05),
                                    np.random.default_rng(seed), n_rounds=R_MIR,
                                    ft_epochs=max(EP // R_MIR, 1), signed_loss=True, adj_mode="signed")
        rec("signed-HT", sm, sA)
        # MIRROR, push-confined + q: per-caught-edge weight = a(rho_hat)*q on the pushed
        # item's flagged edges, 0 elsewhere.
        a = (1.0 - rho_hat) / max(rho_hat, 1e-3)
        cu = pui[is_id, 0]; ci = pui[is_id, 1]
        w_edge = np.where(ci == item, np.minimum(a * q[cu], 2.0), 0.0).astype(np.float32)
        w_edge = np.ascontiguousarray(w_edge, dtype=np.float32)
        mm, mA = mirror_bpr_recover(pstate, ntot, NI, pui, is_id, max(rho_hat, 0.05),
                                    np.random.default_rng(seed), n_rounds=R_MIR,
                                    ft_epochs=max(EP // R_MIR, 1), mode="label_cov",
                                    adj_mode="delete", score_stop=False, n_gen=NG,
                                    w_edge_override=w_edge)
        rec("MIRROR (deployed)", mm, mA)
        print(f"[gd] {DS} {attack} s{seed} rec={recall:.2f} prec={precision:.2f} "
              f"rho={rho_hat:.2f} MIR dc={rows[-1]['dc']:.2f}/ov={rows[-1]['overlap']:.2f}", flush=True)
print("GCNDEPLOY_DONE")
