"""SASRec (Kang & McAuley, ICDM'18) + MIRROR recovery -- sequential generality.

SASRec: item+positional embeddings, causal self-attention blocks, BCE on
(positive next item, one sampled negative) per position -- the original objective.
Poison: injected fake SEQUENCES (popular-item context -> target), the sequential
form of profile injection; fake users own their sequences, so poison reaches
genuine users only through the shared ITEM embeddings.

MIRROR-SASRec is the same data-space recipe: delete each caught fake sequence and
re-inject its positive positions as REFLECTED logit targets,
    0.25 * a_i * (s - s_tilde)^2,   s_tilde = s_t - 2*(1 - sigma(s_t)),
at per-item-shrunk inverse-propensity weight a_i, warm fine-tune, re-reflect.
"""
import numpy as np
import torch
import torch.nn as nn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SASRec(nn.Module):
    def __init__(self, n_items, maxlen=50, d=64, n_blocks=2, n_heads=1, dropout=0.2):
        super().__init__()
        self.n_items, self.maxlen, self.d = n_items, maxlen, d
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)   # 1..n_items; 0=pad
        self.pos_emb = nn.Embedding(maxlen, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(d), "attn": nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True),
                "ln2": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d)),
            }))
        self.ln_f = nn.LayerNorm(d)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        # Context-independent per-item scalar. None during ordinary training, so the
        # deployed model is the standard one; recovery may switch it on (see
        # mode="label_bias" in mirror_sasrec).
        self.item_bias = None

    def encode(self, seq):
        """seq: (B, L) item ids (0=pad, items are 1-indexed). Returns (B, L, d)."""
        B, L = seq.shape
        x = self.item_emb(seq) * (self.d ** 0.5)
        x = x + self.pos_emb(torch.arange(L, device=seq.device))[None]
        x = self.drop(x)
        pad = seq == 0
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
        for b in self.blocks:
            h = b["ln1"](x)
            a, _ = b["attn"](h, h, h, attn_mask=causal, key_padding_mask=pad, need_weights=False)
            x = x + a
            x = x + b["ff"](b["ln2"](x))
            x = x.masked_fill(pad.unsqueeze(-1), 0.0)
        return self.ln_f(x)

    def pos_logits(self, seq, items):
        """logit of `items` (B, L) at each position's context."""
        h = self.encode(seq)
        s = (h * self.item_emb(items)).sum(-1)
        return s if self.item_bias is None else s + self.item_bias[items]


def build_seqs(train_u, train_i, n_users, maxlen):
    """Per-user time-ordered sequences (1-indexed items), truncated to last maxlen+1."""
    seqs = [[] for _ in range(n_users)]
    for u, i in zip(train_u.tolist(), train_i.tolist()):
        seqs[u].append(i + 1)
    return [s[-(maxlen + 1):] for s in seqs]


def _batchify(seqs, maxlen, idx):
    """inputs (B,L), positives (B,L) (0 where pad)."""
    B = len(idx)
    inp = np.zeros((B, maxlen), dtype=np.int64)
    pos = np.zeros((B, maxlen), dtype=np.int64)
    for b, ix in enumerate(idx):
        s = seqs[ix]
        x, y = s[:-1], s[1:]
        L = min(len(x), maxlen)
        inp[b, -L:] = x[-L:]
        pos[b, -L:] = y[-L:]
    return inp, pos


def train_sasrec(model, seqs, n_items, rng, epochs=200, lr=1e-3, batch=128, l2=1e-4):
    # Re-draw the parameters from the cell's seed: nn.Embedding was initialised off
    # torch's global RNG, which nothing seeded, so a run was not reproducible from the
    # seed the table reports.
    torch.manual_seed(int(rng.integers(1 << 31)))
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.padding_idx is not None:
                with torch.no_grad():
                    mod.weight[mod.padding_idx].zero_()
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=l2)
    ids = [i for i, s in enumerate(seqs) if len(s) >= 2]
    bce = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(ids))
        for s0 in range(0, len(ids), batch):
            bidx = [ids[j] for j in perm[s0:s0 + batch]]
            inp, pos = _batchify(seqs, model.maxlen, bidx)
            inp = torch.as_tensor(inp, device=DEV); pos = torch.as_tensor(pos, device=DEV)
            neg = torch.as_tensor(rng.integers(1, n_items + 1, size=pos.shape), device=DEV)
            h = model.encode(inp)
            lp = (h * model.item_emb(pos)).sum(-1)
            ln = (h * model.item_emb(neg)).sum(-1)
            mask = (pos != 0).float()
            loss = ((bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))) * mask).sum() / mask.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def mirror_sasrec(model, seqs_all, is_caught, n_items, rho_eff, rng, n_rounds=5,
                  ft_epochs=8, lr=1e-3, batch=128, per_item_shrink=True, mode="logit",
                  score_stop=False, conv_tol=0.02,
                  anchor="step", cap_contract=False, val_fn=None, ai_item_override=None,
                  from_scratch=False, reset_items=False, pop_correct=False):
    """MIRROR on SASRec: retained sequences train normally; caught sequences'
    positive positions become reflected targets at weight a_i.

    mode="logit" (legacy): quadratic surrogate around s_til = s_t - 2(1-p_t).
      Each round's step GROWS as p_t falls (positive feedback; the signed-CE
      objective is unbounded below), so fixed n_rounds can over-demote on
      sparse data.
    mode="label": LABEL reflection y_til = clip(2 p_t - 1, 0, 1) -- the exact
      CE analogue of the MF mirror r_til = 2 f - r. Same first-order force
      a_i (1 - p_t) at the reflection point, but the pull saturates as p
      falls (gradient a_i (p - y_til) <= a_i p -> 0), so the demotion has a
      bounded fixed point instead of a runaway.

    Three knobs address the over-correction seen where the injected profile is
    longer than a typical genuine history:
      anchor -- where the reflection point sits. "step" refreshes it every
        gradient step, "round" once per round, "init" fixes it at the deployed
        model's prediction. Reflecting about a moving point is a ratchet
        (p <- 2p-1 has its only fixed point at p=1, and it repels), so the
        anchor decides whether the iteration can run away at all.
      cap_contract -- cap a_i so the caught mass on an item cannot exceed the
        retained mass that has to pull back against it, which is the sequential
        reading of the block contraction condition.
      val_fn -- callable(model) -> held-out score, higher better. Evaluated
        after every round; the best round's weights are returned. Uses genuine
        held-out interactions only, never the clean model."""
    import copy
    if from_scratch:
        # The reflection is a statement about DATA, so consume it the way data is
        # consumed -- by fitting -- rather than by nudging an already-poisoned fit.
        # This is what makes the MF instance exact: every round there re-solves the
        # normal equations, so removing a caught contribution removes it exactly. A
        # warm-started gradient model instead keeps the poison baked into its
        # representation and can satisfy the mirror by memorising the caught
        # sequences. Starting fresh also makes the label self-consistent: at
        # initialisation sigma ~ 0.5, so y_til = 2 sigma - 1 ~ 0 and a caught positive
        # enters as exactly one unit of negative evidence, rising with the fit.
        m = SASRec(model.n_items, model.maxlen, model.d).to(DEV)
    else:
        m = copy.deepcopy(model)
    a = (1.0 - rho_eff) / rho_eff
    ret_ids = [i for i, (s, c) in enumerate(zip(seqs_all, is_caught)) if not c and len(s) >= 2]
    cau_ids = [i for i, (s, c) in enumerate(zip(seqs_all, is_caught)) if c and len(s) >= 2]
    # per-item shrink over caught positive labels
    cnt = np.zeros(n_items + 1)
    for ix in cau_ids:
        for it in seqs_all[ix][1:]:
            cnt[it] += 1
    ai_item = np.clip(a * (cnt - rho_eff) / np.maximum(cnt + 1.0 - rho_eff, 1e-9), 0.0, a) \
        if per_item_shrink else np.full(n_items + 1, a)
    if pop_correct:
        # Horvitz-Thompson reweights OBSERVATIONS. Under squared loss that is the same
        # as reweighting gradients, which is why the MF instance never sees this; under a
        # saturating loss it is not. The mirror force a_i (1 - sigma) is small exactly
        # where the attack has saturated the item and large on the unsaturated filler
        # items the attack uses as camouflage, so the correction lands mostly on the
        # camouflage. Matching the count-space equilibrium instead of the gradient gives
        # the caught mass an extra factor n_neg_i / n_ret_i: the item's sampled-negative
        # count over its retained positive count. Rare items get more weight, popular
        # camouflage far less.
        ret_cnt = np.zeros(n_items + 1)
        for ix in ret_ids:
            for it in seqs_all[ix][1:]:
                ret_cnt[it] += 1
        n_neg = ret_cnt.sum() / max(n_items, 1)          # uniform negative sampling
        ai_item = ai_item * n_neg / np.maximum(ret_cnt, 1.0)
    if cap_contract:
        ret_cnt = np.zeros(n_items + 1)
        for ix in ret_ids:
            for it in seqs_all[ix][1:]:
                ret_cnt[it] += 1
        ai_item = np.minimum(ai_item, ret_cnt / np.maximum(cnt, 1.0))
    if ai_item_override is not None:
        # deployment: per-item caught weight = operator estimate (a(rho_hat)*q on the
        # pushed item, 0 elsewhere). Index space is 1..n_items (0 = pad), matching cnt.
        ai_item = np.asarray(ai_item_override, dtype=np.float64)
    if reset_items and cau_ids:
        # The MF instance re-SOLVES each item block every round: the poisoned factor is
        # discarded, not used as an initialisation. Nudging a warm gradient model cannot
        # reproduce that -- the poison stays baked into the representation, and the
        # mirror can then be satisfied by memorising the caught sequences rather than by
        # moving what genuine users see. Poison reaches genuine users only through the
        # shared item embeddings, so discard exactly those rows and let the retained data
        # plus the mirror re-derive them. Encoder and untouched items stay warm, so this
        # costs no extra training -- it is not a retrain.
        hit = torch.as_tensor(np.where(cnt > 0)[0], dtype=torch.long, device=DEV)
        with torch.no_grad():
            m.item_emb.weight[hit] = torch.randn(len(hit), m.d, device=DEV) * 0.02
    ci, cp = _batchify(seqs_all, m.maxlen, cau_ids) if cau_ids else (None, None)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    if mode == "label_bias":
        # CHANNEL ENFORCEMENT. MF kills the taste coordinates of a caught row
        # (phi_u = [1;0]) so its correction can only enter a coordinate every user
        # reads; the graph instance keeps caught edges at weight 1-rho for the same
        # reason. The sequential model had no such constraint, so the correction could
        # be absorbed by parameters that only the caught contexts see. A per-item
        # scalar is the sequential form of that coordinate: it enters EVERY context
        # identically, so there is no local solution. It starts at zero, so the model
        # at round 0 is exactly the deployed one.
        m.item_bias = nn.Parameter(torch.zeros(n_items + 1, device=DEV))
    opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    m.train()
    prev_s = None
    rounds_run = 0
    y_anchor = None
    if cau_ids and anchor == "init":
        with torch.no_grad():
            s0 = m.pos_logits(torch.as_tensor(ci, device=DEV), torch.as_tensor(cp, device=DEV))
            y_anchor = torch.clamp(2.0 * torch.sigmoid(s0) - 1.0, 0.0, 1.0)
    best_val, best_state = None, None
    for rd in range(n_rounds):
        rounds_run = rd + 1
        if cau_ids:
            cinp = torch.as_tensor(ci, device=DEV); cpos = torch.as_tensor(cp, device=DEV)
            with torch.no_grad():
                s_t = m.pos_logits(cinp, cpos)
                if anchor == "round":
                    y_anchor = torch.clamp(2.0 * torch.sigmoid(s_t) - 1.0, 0.0, 1.0)
                if mode != "label":
                    s_til = s_t - 2.0 * (1.0 - torch.sigmoid(s_t))
            wai = torch.as_tensor(ai_item[cp], device=DEV, dtype=torch.float32)
            cmask = (cpos != 0).float()
            if mode in ("label_proj", "label_cov", "label_erank"):
                # DIRECTION ENFORCEMENT. Measured (diag_delta_e.py): on the corpora where
                # recovery fails, 44% of the target's embedding change lands outside the
                # subspace genuine contexts span, against 7% where it succeeds -- the
                # correction reaches the item but in a direction nobody reads. Since
                # f = h . e, the gradient on e is (force) * h, so replacing the caught
                # context h by its image under the genuine-context geometry puts the
                # whole correction inside the readable subspace while keeping its
                # magnitude. MF is the rank-one case of this (phi_u forced to e_1);
                # a per-item scalar is the rank-zero case.
                with torch.no_grad():
                    gs = [ret_ids[j] for j in rng.permutation(len(ret_ids))[:1024]]
                    gi, _ = _batchify(seqs_all, m.maxlen, gs)
                    Hg = m.encode(torch.as_tensor(gi, device=DEV))[:, -1]
                    if mode == "label_cov":
                        # soft: weight each direction by how much the unflagged contexts use it.
                        # Normalised by the top eigenvalue, so the strongest retained
                        # direction keeps full strength. No rank and no cutoff to pick.
                        Cg = (Hg.T @ Hg) / Hg.shape[0]
                        Cg = Cg / torch.linalg.eigvalsh(Cg.cpu()).max().to(Cg.device).clamp_min(1e-9)
                    else:
                        _, S, Vh = torch.linalg.svd(Hg, full_matrices=False)
                        p = (S ** 2) / (S ** 2).sum()
                        if mode == "label_erank":
                            # No cutoff to choose: the effective rank of the genuine
                            # context ensemble, exp(entropy of its spectrum), is how many
                            # directions those contexts actually occupy.
                            k = int(round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))))
                        else:
                            k = int((torch.cumsum(p, 0) < 0.95).sum()) + 1
                        k = max(1, min(k, Vh.shape[0]))
                        Cg = Vh[:k].T @ Vh[:k]
            if mode in ("label_mean", "label_both"):
                uniq, ucnt = np.unique(cp[cp != 0], return_counts=True)
                citems = torch.as_tensor(uniq, dtype=torch.long, device=DEV)
                wit = ai_item[uniq] * ucnt          # total caught weight carried by item
                witem = torch.as_tensor(wit, device=DEV, dtype=torch.float32)
                with torch.no_grad():
                    gsamp = [ret_ids[j] for j in rng.permutation(len(ret_ids))[:512]]
                    gi, _ = _batchify(seqs_all, m.maxlen, gsamp)
                    hbar = m.encode(torch.as_tensor(gi, device=DEV))[:, -1].mean(0)
        for ep in range(ft_epochs):
            perm = rng.permutation(len(ret_ids))
            nb = max(len(ret_ids) // batch, 1)
            for b in range(nb):
                bidx = [ret_ids[j] for j in perm[b * batch:(b + 1) * batch]]
                inp, pos = _batchify(seqs_all, m.maxlen, bidx)
                inp = torch.as_tensor(inp, device=DEV); pos = torch.as_tensor(pos, device=DEV)
                neg = torch.as_tensor(rng.integers(1, n_items + 1, size=pos.shape), device=DEV)
                h = m.encode(inp)
                lp = (h * m.item_emb(pos)).sum(-1)
                ln = (h * m.item_emb(neg)).sum(-1)
                if m.item_bias is not None:
                    lp = lp + m.item_bias[pos]
                    ln = ln + m.item_bias[neg]
                mask = (pos != 0).float()
                # SUM-consistent weighting: each caught position must enter the epoch
                # with total weight a_i on the same per-interaction scale as retained
                # positions (weight 1). The mirror set is visited every batch, so its
                # sum is divided by nb; both sums share the batch normalizer.
                loss = ((bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))) * mask).sum()
                if cau_ids:
                    # label_mean scores items at the mean genuine context, so it never
                    # needs the caught profiles' own forward pass
                    sm = None if mode in ("label_mean", "label_item", "label_both",
                                          "label_bias", "label_proj", "label_cov", "signed",
                                          "label_erank") \
                        else m.pos_logits(cinp, cpos)
                    if mode == "label":
                        # LIVE label reflection: refresh the reflection point every
                        # step (the CE analogue of MF's live mirror refresh) so the
                        # pull is always a_i (1-p) downward, never a clamp-back.
                        y_til = y_anchor if y_anchor is not None else \
                            torch.clamp(2.0 * torch.sigmoid(sm.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + (wai * bce(sm, y_til) * cmask).sum() / nb
                    elif mode in ("label_proj", "label_cov", "label_erank"):
                        with torch.no_grad():
                            hc = m.encode(cinp) @ Cg
                        s_p = (hc * m.item_emb(cpos)).sum(-1)
                        y_p = torch.clamp(2.0 * torch.sigmoid(s_p.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + (wai * bce(s_p, y_p) * cmask).sum() / nb
                    elif mode == "signed":
                        # SIGNED-HT BASELINE: put the HT weight back where the estimator
                        # says it belongs, on the caught term with a NEGATIVE sign. This
                        # is the edit MIRROR replaces; it is what an unconstrained
                        # Horvitz-Thompson correction does to a gradient trainer.
                        s_s = m.pos_logits(cinp, cpos)
                        loss = loss - (wai * bce(s_s, torch.ones_like(s_s)) * cmask).sum() / nb
                    elif mode == "label_bias":
                        with torch.no_grad():
                            base = (m.encode(cinp) * m.item_emb(cpos)).sum(-1)
                        s_b = base + m.item_bias[cpos]
                        y_b = torch.clamp(2.0 * torch.sigmoid(s_b.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + (wai * bce(s_b, y_b) * cmask).sum() / nb
                    elif mode == "label_item":
                        # The reflection point stays at the caught profile's own context
                        # (where sigma is high, so the mirror label exists), but the
                        # caught context is DETACHED: the correction can only land on the
                        # item embedding, which is what genuine users read. Without this
                        # the encoder can satisfy the constraint locally -- crushing the
                        # target's logit at fake contexts while genuine contexts recover
                        # it -- which is what the wrong-direction cells were doing. It is
                        # also what the other two instances already do: MF holds the
                        # caught row's features at [1;0], the graph model freezes the
                        # caught users' embedding rows.
                        with torch.no_grad():
                            hc = m.encode(cinp)
                        s_i = (hc * m.item_emb(cpos)).sum(-1)
                        y_i = torch.clamp(2.0 * torch.sigmoid(s_i.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + (wai * bce(s_i, y_i) * cmask).sum() / nb
                    elif mode == "label_both":
                        # Both evaluation points, each carrying half the caught mass, so
                        # the total inverse-propensity weight is unchanged. The caught
                        # context is precise but a sparse corpus lets the model satisfy
                        # it without moving what genuine users see; the mean genuine
                        # context cannot be evaded but is coarse and its label clips.
                        with torch.no_grad():
                            hc = m.encode(cinp)
                        s_i = (hc * m.item_emb(cpos)).sum(-1)
                        y_i = torch.clamp(2.0 * torch.sigmoid(s_i.detach()) - 1.0, 0.0, 1.0)
                        s_c = m.item_emb(citems) @ hbar
                        y_c = torch.clamp(2.0 * torch.sigmoid(s_c.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + 0.5 * (wai * bce(s_i, y_i) * cmask).sum() / nb \
                                    + 0.5 * (witem * bce(s_c, y_c)).sum() / nb
                    elif mode == "label_mean":
                        # DEPLOYED CHANNEL, sequential form. The MF instance lets a
                        # caught row enter the item solve only through phi_u = [1;0] --
                        # the average-user channel -- so its correction has no direction
                        # of its own. Here the analogue is to reflect at the mean genuine
                        # context h_bar instead of the fake profile's own context: the
                        # correction becomes a per-item shift, and cannot push the item
                        # along a direction that genuine users read with the opposite
                        # sign.
                        e_c = m.item_emb(citems)                       # (n_caught_items, d)
                        s_c = e_c @ hbar
                        y_c = torch.clamp(2.0 * torch.sigmoid(s_c.detach()) - 1.0, 0.0, 1.0)
                        loss = loss + (witem * bce(s_c, y_c)).sum() / nb
                    elif mode == "logit_live":
                        # SAME quadratic surrogate and SAME first-order force as
                        # "logit", but the reflection point is refreshed every step
                        # (as the label arm does) instead of frozen at round start.
                        s_live = sm.detach() - 2.0 * (1.0 - torch.sigmoid(sm.detach()))
                        loss = loss + (0.25 * wai * (sm - s_live) ** 2 * cmask).sum() / nb
                    else:
                        loss = loss + (0.25 * wai * (sm - s_til) ** 2 * cmask).sum() / nb
                loss = loss / mask.sum()
                opt.zero_grad(); loss.backward(); opt.step()
        # SAME stopping rule as the MF instance: end the round loop once the caught
        # positions' predictions stop moving, rather than on a fixed budget.
        if score_stop and cau_ids:
            with torch.no_grad():
                cur = torch.sigmoid(m.pos_logits(cinp, cpos)).detach()
            if prev_s is not None and float((cur - prev_s).abs().max()) < conv_tol:
                break
            prev_s = cur
        if val_fn is not None:
            v = float(val_fn(m)); m.train()
            if best_val is None or v > best_val:
                best_val = v
                best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
    if best_state is not None:
        m.load_state_dict(best_state)
    return m


@torch.no_grad()
def topk_overlap_sasrec(model, ref, seqs_gen, K=10, batch=256, max_users=1000):
    """Fraction of each genuine user's clean top-K list the recovered model keeps."""
    model.eval(); ref.eval()
    users = list(range(min(max_users, len(seqs_gen))))
    acc = []
    for s0 in range(0, len(users), batch):
        idx = users[s0:s0 + batch]
        inp = np.zeros((len(idx), model.maxlen), dtype=np.int64)
        for b, ix in enumerate(idx):
            sq = seqs_gen[ix][-model.maxlen:]
            inp[b, -len(sq):] = sq
        t = torch.as_tensor(inp, device=DEV)
        sa = model.encode(t)[:, -1] @ model.item_emb.weight.T
        sb = ref.encode(t)[:, -1] @ ref.item_emb.weight.T
        if model.item_bias is not None: sa = sa + model.item_bias[None]
        if ref.item_bias is not None: sb = sb + ref.item_bias[None]
        sa[:, 0] = -1e9; sb[:, 0] = -1e9
        for b, ix in enumerate(idx):
            seen = set(seqs_gen[ix])
            if seen:
                ii = torch.tensor(list(seen), dtype=torch.long, device=DEV)
                sa[b, ii] = -1e9; sb[b, ii] = -1e9
        a = sa.topk(K, 1).indices; c = sb.topk(K, 1).indices
        acc.append(((a.unsqueeze(2) == c.unsqueeze(1)).any(2).float().sum(1) / K).cpu().numpy())
    return float(np.concatenate(acc).mean())


@torch.no_grad()
def val_mrr_sasrec(model, seqs_gen, val_u, val_i, batch=256, max_users=2000):
    """Held-out mean reciprocal rank on genuine users' validation interactions.
    This is the only signal the guard is allowed to see -- genuine held-out data the
    operator already has. It never touches the clean model or the promoted target."""
    model.eval()
    pairs = [(int(u), int(i)) for u, i in zip(val_u, val_i) if int(u) < len(seqs_gen)]
    if not pairs:
        return 0.0
    if len(pairs) > max_users:
        step = len(pairs) // max_users + 1
        pairs = pairs[::step]
    W = model.item_emb.weight
    rr = []
    for s0 in range(0, len(pairs), batch):
        chunk = pairs[s0:s0 + batch]
        inp = np.zeros((len(chunk), model.maxlen), dtype=np.int64)
        for b, (u, _) in enumerate(chunk):
            s = seqs_gen[u][-model.maxlen:]
            inp[b, -len(s):] = s
        h = model.encode(torch.as_tensor(inp, device=DEV))[:, -1]
        sc = h @ W.T
        if model.item_bias is not None:
            sc = sc + model.item_bias[None]
        sc[:, 0] = -1e9
        for b, (u, it) in enumerate(chunk):
            row = sc[b].clone()
            seen = set(seqs_gen[u])
            if seen:
                row[torch.tensor(list(seen), dtype=torch.long, device=DEV)] = -1e9
            rank = int((row > row[it + 1]).sum().item()) + 1
            rr.append(1.0 / rank)
    return float(np.mean(rr))


@torch.no_grad()
def eval_sasrec(model, seqs_gen, target, test_items, n_items, K=10, batch=256):
    """Per genuine user: rank of (a) the promoted target and (b) the held-out test item,
    given the user's full train sequence as context. Returns (tgt_hr, tgt_rf, ndcg, hr)."""
    model.eval()
    n = len(seqs_gen)
    tgt_hits = []; tgt_rf = []; ndcg = []; hr = []
    W = model.item_emb.weight                                     # (n_items+1, d)
    for s0 in range(0, n, batch):
        idx = list(range(s0, min(s0 + batch, n)))
        inp = np.zeros((len(idx), model.maxlen), dtype=np.int64)
        for b, ix in enumerate(idx):
            s = seqs_gen[ix][-model.maxlen:]
            inp[b, -len(s):] = s
        inp = torch.as_tensor(inp, device=DEV)
        h = model.encode(inp)[:, -1]                              # (B, d) last context
        sc = h @ W.T                                              # (B, n_items+1)
        if model.item_bias is not None:
            sc = sc + model.item_bias[None]
        sc[:, 0] = -1e9
        for b, ix in enumerate(idx):
            seen = set(seqs_gen[ix])
            row = sc[b].clone()
            if seen:
                row[torch.tensor(list(seen), dtype=torch.long, device=DEV)] = -1e9
            tgt = target + 1
            if tgt not in seen:
                gr = int((row > row[tgt]).sum())
                tgt_hits.append(1.0 if gr < K else 0.0)
                tgt_rf.append(gr / max(n_items - len(seen), 1))
            ti = test_items[ix] + 1
            gr2 = int((row > row[ti]).sum())
            hr.append(1.0 if gr2 < K else 0.0)
            ndcg.append(1.0 / np.log2(gr2 + 2) if gr2 < K else 0.0)
    return float(np.mean(tgt_hits)), float(np.mean(tgt_rf)), float(np.mean(ndcg)), float(np.mean(hr))
