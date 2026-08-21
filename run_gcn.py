"""Generality experiment driver: shilling attack + CURE recovery on LightGCN (ml100k,
implicit rating>=4). Compares gold / poisoned / retrain-partial / CURE-GCN across rho."""
import json, os, sys, numpy as np, torch
from data import load_split
from lightgcn import LightGCN, build_norm_adj, bpr_train, target_rank_frac_gcn, target_hr_gcn

torch.set_num_threads(int(os.environ.get("THREADS", 6)))
EP = int(os.environ.get("EP", 60)); EP_FT = int(os.environ.get("EP_FT", 60))  # FT budget = retrain budget (fair)
DIM, LAYERS = 32, 2
FRAC_FAKE, FILLER = 0.03, 32
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
RHOS = [0.25, 0.5, 0.75, 1.0]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load_implicit(ds="ml100k"):
    s = load_split(ds)
    ng, ni = int(s["n_users"]), int(s["n_items"])
    tr = s["train_u"], s["train_i"], s["train_r"]
    # native implicit (Gowalla check-ins, r all 1) -> every interaction positive;
    # explicit ratings -> threshold >=4 as the positive-feedback signal.
    thresh = 4.0 if float(s["train_r"].max()) > 1.5 else 0.5
    pos = s["train_r"] >= thresh
    ui = np.stack([s["train_u"][pos], s["train_i"][pos]], 1).astype(np.int64)
    # popularity for target choice: positive-interaction count
    cnt = np.bincount(ui[:, 1], minlength=ni)
    return s, ng, ni, ui, cnt


def make_fakes(rng, ni, target, n_fake, cnt):
    """Bandwagon-style graph attack: fake users link the target to POPULAR items, so
    message passing carries the promotion to genuine users via short popular paths."""
    us, is_ = [], []
    pop = np.argsort(-cnt)
    selected = [int(x) for x in pop[:FILLER] if x != target][:FILLER]
    sel = np.array(selected)
    for f in range(n_fake):
        items = np.concatenate([[target], sel])
        us.append(np.full(len(items), f)); is_.append(items)
    return np.stack([np.concatenate(us), np.concatenate(is_)], 1).astype(np.int64)


def seen_sets(ui, ng):
    seen = [set() for _ in range(ng)]
    for u, i in ui:
        if u < ng:
            seen[u].add(int(i))
    return seen


def train(ng, ni, ui, rng, epochs, weights=None, warm=None):
    from lightgcn import DEVICE
    A = build_norm_adj(ng, ni, ui)
    torch.manual_seed(int(rng.integers(1 << 31)))     # embedding init, from the cell's seed
    m = LightGCN(ng, ni, DIM, LAYERS).to(DEVICE)
    bpr_train(m, A, ui, ng, ni, rng, epochs=epochs, weights=weights, warm=warm)
    return m, A


DATASETS = os.environ.get("GCN_DATASETS", "ml100k").split(",")


def run_dataset(ds, rows):
    s, NG, NI, gui, cnt = load_implicit(ds)
    gseen = seen_sets(gui, NG)
    # gold (clean) once
    gm, gA = train(NG, NI, gui, np.random.default_rng(0), EP)
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        pool = np.where((cnt >= 5) & (cnt <= 40))[0]
        target = int(rng.choice(pool))
        nf = round(FRAC_FAKE * NG)
        fakes = make_fakes(rng, NI, target, nf, cnt)
        fakes_g = np.stack([fakes[:, 0] + NG, fakes[:, 1]], 1)      # shift fake user ids
        ntot = NG + nf
        pui = np.concatenate([gui, fakes_g], 0)
        pm, pA = train(ntot, NI, pui, np.random.default_rng(seed), EP)
        pstate = {k: v.clone() for k, v in pm.state_dict().items()}
        grf = target_rank_frac_gcn(gm, gA, target, NG, gseen)
        prf = target_rank_frac_gcn(pm, pA, target, NG, gseen)
        ghr = target_hr_gcn(gm, gA, target, NG, gseen); phr = target_hr_gcn(pm, pA, target, NG, gseen)
        base = {"dataset": ds, "seed": seed, "target": target, "gold_rankfrac": grf, "poisoned_rankfrac": prf,
                "gold_hr10": ghr, "poisoned_hr10": phr}
        print(f"[{ds} seed {seed}] target={target} gold rf={grf:.3f} hr={ghr:.3f} | pois rf={prf:.3f} hr={phr:.3f}", flush=True)
        fake_ids = np.arange(nf) + NG
        for rho in RHOS:
            idr = np.random.default_rng(700 + int(rho * 100)); nid = max(1, int(round(rho * nf)))
            idf = set(idr.choice(fake_ids, size=nid, replace=False).tolist())
            is_id_edge = np.array([u in idf for u in pui[:, 0]])
            re = nid / nf
            # retrain-partial: drop identified fake edges, retrain from scratch
            keep = ~is_id_edge
            rui = pui[keep]
            rm, rA = train(ntot, NI, rui, np.random.default_rng(seed), EP)
            rrf = target_rank_frac_gcn(rm, rA, target, NG, gseen); rhr = target_hr_gcn(rm, rA, target, NG, gseen)
            rows.append({**base, "rho": rho, "method": "retrain_partial", "rankfrac": rrf, "hr10": rhr})
            # CURE-GCN: keep poisoned graph, warm-start, weighted BPR FT (neg weight on identified fakes)
            w = np.ones(len(pui), dtype=np.float32); w[is_id_edge] = re * (1.0 - 1.0 / re)  # gamma=rho
            cm, _ = train(ntot, NI, pui, np.random.default_rng(seed), EP_FT, weights=w, warm=pstate)
            crf = target_rank_frac_gcn(cm, pA, target, NG, gseen); chr = target_hr_gcn(cm, pA, target, NG, gseen)
            rows.append({**base, "rho": rho, "method": "cure_gcn", "rankfrac": crf, "hr10": chr})
            print(f"  rho={rho:.2f} retrain rf={rrf:.3f} hr={rhr:.3f} | CURE-GCN rf={crf:.3f} hr={chr:.3f}", flush=True)


def main():
    rows = []
    for ds in DATASETS:
        print(f"=== LightGCN dataset {ds} ===", flush=True)
        run_dataset(ds, rows)
        json.dump(rows, open(os.path.join(RESULTS, "gcn.json"), "w"), indent=2)  # checkpoint
    print(f"[done] {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
