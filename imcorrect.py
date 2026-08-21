"""IMCorrect (Recommendation Unlearning via Matrix Correction, arXiv:2307.15960),
faithfully implemented as a retraining-free, whitebox recovery baseline.

Mapping-based CF:  R_hat = R @ W,  W = item-item mapping (similarity) matrix.
We instantiate W with the paper's GF-CF choice (their Eq.3-5): a degree-normalized
truncated SVD of the interaction matrix,  U,S,V = svd_k(R_norm),  W = V V^T,
which is a standard, competitive linear item-CF (not a strawman).

Unlearning the identified fake profiles (the rho-fraction the detector caught):
  (1) interaction-matrix correction (Eq.16):   R_bar = R - R_tilde   (drop id rows)
  (2) mapping-matrix correction (Eq.20-23):
        c_i   = sum_u R_ui          (item popularity in poisoned R)
        cbar_i= sum_u R_tilde_ui     (identified-fake count on item i)
        W'    = W . diag( (c-cbar)/c )                       (Eq.20, down-weight)
        Wbar  = Vbar Vbar^T,  Vbar = svd_k(R_tilde)          (forget-set mapping)
        Wbar' = Wbar . diag( cbar/c )                        (Eq.22)
        W_tilde = W' - Wbar'                                 (Eq.23)
Prediction for a genuine user u (whose own row r_u is unchanged by removing fakes):
        r_hat_u = r_u @ W_tilde.

Crucially IMCorrect, like retrain-on-cleaned-data, only removes the *identified*
fakes; it has no mechanism to counteract the *unidentified* remainder, so under
partial identification (rho<1) the target stays promoted -- the same failure mode
CURE's Horvitz-Thompson debiasing is designed to fix. This is the head-to-head.
"""
import numpy as np
import torch

from model import DEV


def _binary_matrix(tu, ti, ntot, n_items, rows=None):
    """Sparse-ish dense binary interaction matrix restricted to `rows` (user ids)."""
    R = torch.zeros(ntot, n_items, device=DEV, dtype=torch.float32)
    if rows is None:
        R[torch.as_tensor(tu, dtype=torch.long, device=DEV),
          torch.as_tensor(ti, dtype=torch.long, device=DEV)] = 1.0
    else:
        mask = np.isin(tu, rows)
        R[torch.as_tensor(tu[mask], dtype=torch.long, device=DEV),
          torch.as_tensor(ti[mask], dtype=torch.long, device=DEV)] = 1.0
    return R


def _gfcf_factor(R, k):
    """Degree-normalized truncated right singular vectors V (n_items x k), the GF-CF
    ideal low-pass basis. W = V V^T is the mapping matrix in the normalized space."""
    du = R.sum(1).clamp(min=1).rsqrt()                 # user degree ^-1/2
    di = R.sum(0).clamp(min=1).rsqrt()                 # item degree ^-1/2
    Rn = (du[:, None] * R) * di[None, :]
    kk = int(min(k, min(Rn.shape) - 1))
    # truncated randomized SVD: top-kk right singular vectors (the GF-CF low-pass basis)
    _, _, V = torch.svd_lowrank(Rn, q=min(kk + 8, min(Rn.shape)), niter=4)
    V = V[:, :kk].contiguous()                         # (n_items, kk)
    return V, di


def _scores_genuine(R_gen_norm, V, colscale):
    """r_u @ (V V^T) . diag(colscale) for genuine users, low-rank (no n x n matrix)."""
    R_gen_norm = R_gen_norm.float()
    proj = (R_gen_norm @ V) @ V.T                      # (n_gen, n_items)
    return proj * colscale[None, :]


def imcorrect_recover(tu, ti, ntot, n_items, n_gen, id_fake_users, k=128):
    """Return per-genuine-user score matrix (n_gen x n_items) after IMCorrect
    unlearning of the identified fake users. Genuine rows are unchanged; the edit
    acts entirely through the corrected mapping matrix W_tilde."""
    R = _binary_matrix(tu, ti, ntot, n_items)          # poisoned interaction matrix
    V, di = _gfcf_factor(R, k)                          # W = V V^T (normalized space)
    R_id = _binary_matrix(tu, ti, ntot, n_items, rows=np.asarray(list(id_fake_users)))

    c = R.sum(0)                                        # item popularity (poisoned)
    cbar = R_id.sum(0)                                  # identified-fake item counts
    alpha = ((c - cbar) / c.clamp(min=1)).clamp(min=0)  # Eq.20 remaining fraction
    beta = (cbar / c.clamp(min=1)).clamp(min=0)         # Eq.22

    # genuine rows in the same normalized space (their own degree normalization)
    Rg = R[:n_gen]
    dug = Rg.sum(1).clamp(min=1).rsqrt()
    Rg_norm = (dug[:, None] * Rg) * di[None, :]         # di from full R (consistent W space)

    s1 = _scores_genuine(Rg_norm, V, alpha)            # R_bar V V^T diag(alpha)  (Eq.20)
    # forget-set mapping Wbar = Vbar Vbar^T
    Vbar, _ = _gfcf_factor(R_id + 1e-8, min(k, max(2, len(id_fake_users) - 1)))
    s2 = _scores_genuine(Rg_norm, Vbar, beta)          # Eq.22
    return (s1 - s2)                                    # R_hat_genuine via W_tilde (Eq.23)


def mapping_scores(tu, ti, ntot, n_items, n_gen, k=128):
    """Plain mapping-based CF scores (no correction) for a given interaction set --
    used to score the 'poisoned' and 'gold/clean' mapping-CF references."""
    R = _binary_matrix(tu, ti, ntot, n_items)
    V, di = _gfcf_factor(R, k)
    Rg = R[:n_gen]
    dug = Rg.sum(1).clamp(min=1).rsqrt()
    Rg_norm = (dug[:, None] * Rg) * di[None, :]
    return _scores_genuine(Rg_norm, V, torch.ones(n_items, device=DEV))


def target_metrics_from_scores(scores, target, seen_counts, tgt_seen_mask, train_rows_gen):
    """target rank-frac (mean fractional rank among unseen) + HR@10 for the target,
    over genuine users, from a score matrix. Masks each user's train items."""
    scores = scores.clone()
    # mask seen items
    ru, ri = train_rows_gen
    scores[ru, ri] = -float("inf")
    tv = scores[:, target]
    greater = (scores > tv[:, None]).sum(1).double()
    ncand = (scores.shape[1] - torch.as_tensor(seen_counts, device=scores.device)).clamp(min=1)
    frac = greater / ncand
    keep = ~torch.as_tensor(tgt_seen_mask, dtype=torch.bool, device=scores.device)
    rankfrac = float(frac[keep].mean())
    hr10 = float(((greater < 10) & keep).double().sum() / keep.double().sum())
    return rankfrac, hr10
