"""AUSH: Augmented Shilling Attack (Lin et al., CIKM 2020, arXiv:2005.08164).

A GAN-based, optimization / detection-aware poisoning attack -- the learning-based
counterpart to the fixed-template random/average/bandwagon/segment attacks. A fake
profile is built by AUGMENTING a real user "template":

  * filler items  : sampled from the template user's OWN rated items, ratings COPIED
                    verbatim (indistinguishable, "fixed filler ratings");
  * selected items: a fixed shared set (popular items); their ratings are GENERATED
                    by a towered-MLP generator G trained with three losses --
                    reconstruction (match the template's real selected ratings /
                    zeros), adversarial (fool a discriminator D that separates real
                    vs fake selected-rating patterns), and shilling (push the
                    selected ratings high to promote the target via co-rating);
  * target item   : fixed to r_max (push attack).

We train G and D per (dataset, seed) on the genuine ratings, then emit A fake
profiles for injection. Faithful to Alg.1 and Eqs.(1)-(2) of the paper.
"""
import numpy as np
import torch
import torch.nn as nn

R_MAX, R_MIN = 5.0, 1.0
GDEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Generator(nn.Module):
    """Towered MLP G: selected-item rating sub-vector -> generated selected ratings."""
    def __init__(self, n_sel, hidden=(256, 128)):
        super().__init__()
        dims = [n_sel, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(dims[-1], n_sel)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # map to (R_MIN, R_MAX)
        return R_MIN + (R_MAX - R_MIN) * torch.sigmoid(self.net(x))


class Discriminator(nn.Module):
    def __init__(self, n_sel, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_sel, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)                       # logit


def _user_item_ratings(train_u, train_i, train_r, n_users, n_items):
    by_user = [dict() for _ in range(n_users)]
    for u, i, r in zip(train_u.tolist(), train_i.tolist(), train_r.tolist()):
        if u < n_users:
            by_user[u][i] = r
    return by_user


def train_aush(rng, n_users, n_items, train_u, train_i, train_r, target,
               n_selected=30, filler_size=64, epochs=120, batch=256,
               lam_adv=1.0, lam_shill=1.0, k1=1, k2=1):
    """Train AUSH G/D on genuine data. Returns (G, selected_items, by_user, filler_size)."""
    torch.manual_seed(int(rng.integers(1 << 30)))
    by_user = _user_item_ratings(train_u, train_i, train_r, n_users, n_items)
    pop = np.bincount(train_i, minlength=n_items)
    # selected items = most popular items (excluding the target); shared across fakes
    selected = [int(x) for x in np.argsort(-pop) if x != target][:n_selected]
    sel = torch.as_tensor(selected, dtype=torch.long, device=GDEV)
    sidx = {it: j for j, it in enumerate(selected)}

    # real users' selected-item rating vectors (0 where unrated) for D and recon
    users_ok = [u for u in range(n_users) if len(by_user[u]) >= 5]
    X = torch.zeros(len(users_ok), n_selected, device=GDEV)
    mask = torch.zeros(len(users_ok), n_selected, device=GDEV)   # 1 where rated
    for row, u in enumerate(users_ok):
        for it, r in by_user[u].items():
            j = sidx.get(it)
            if j is not None:
                X[row, j] = r; mask[row, j] = 1.0
    G = Generator(n_selected).to(GDEV); D = Discriminator(n_selected).to(GDEV)
    optG = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.9))
    bce = nn.BCEWithLogitsLoss()
    nU = len(users_ok)
    gen = torch.Generator(device="cpu"); gen.manual_seed(int(rng.integers(1 << 30)))
    for ep in range(epochs):
        perm = torch.randperm(nU, generator=gen)
        for s in range(0, nU, batch):
            bi = perm[s:s + batch]
            xin = X[bi]; m = mask[bi]
            # --- D steps ---
            for _ in range(k1):
                with torch.no_grad():
                    xg = G(xin)
                optD.zero_grad()
                real_logit = D(xin); fake_logit = D(xg)
                lossD = bce(real_logit, torch.ones_like(real_logit)) + \
                        bce(fake_logit, torch.zeros_like(fake_logit))
                lossD.backward(); optD.step()
            # --- G steps ---
            for _ in range(k2):
                optG.zero_grad()
                xg = G(xin)
                # reconstruction: match observed selected ratings; unobserved -> 0
                l_recon = (((xg - xin) * m) ** 2).sum() / m.sum().clamp(min=1) + \
                          (((xg - R_MIN) * (1 - m)) ** 2).mean()
                l_adv = bce(D(xg), torch.ones(xg.size(0), 1, device=GDEV))
                l_shill = ((R_MAX - xg) ** 2).mean()          # promote selected items
                (l_recon + lam_adv * l_adv + lam_shill * l_shill).backward()
                optG.step()
    return G, selected, by_user, users_ok, X, filler_size


def generate_aush_profiles(rng, G, selected, by_user, users_ok, X, n_fake, target,
                           filler_size, n_users):
    """Emit n_fake fake profiles (fake_u_local, fake_i, fake_r) for attacks.inject()."""
    G.eval()
    templates = rng.choice(len(users_ok), size=n_fake, replace=len(users_ok) < n_fake)
    with torch.no_grad():
        gen_sel = G(X[templates]).clamp(R_MIN, R_MAX).cpu().numpy()
    fu, fi, fr = [], [], []
    for k, t in enumerate(templates):
        u = users_ok[t]
        rated = list(by_user[u].items())
        # filler items: sample from template's own rated items (real ratings copied)
        nf_fill = min(filler_size, len(rated))
        pick = rng.choice(len(rated), size=nf_fill, replace=False)
        for p in pick:
            it, r = rated[p]
            if it == target:
                continue
            fu.append(k); fi.append(int(it)); fr.append(float(r))
        # selected items: generated ratings
        for j, it in enumerate(selected):
            if it == target:
                continue
            fu.append(k); fi.append(int(it)); fr.append(float(gen_sel[k, j]))
        # target item: max rating (push)
        fu.append(k); fi.append(int(target)); fr.append(R_MAX)
    return np.array(fu, dtype=np.int64), np.array(fi, dtype=np.int64), np.array(fr, dtype=np.float64)
