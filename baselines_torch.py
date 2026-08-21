"""NegGrad and SSD/Potion for any torch recommender, so the sequential and graph
instances can be compared against the same unlearning baselines as the MF instance
rather than against retraining alone.

Fidelity notes. SSD follows the official implementation (importance = mean squared
gradient; select where forget-importance exceeds alpha times full-data importance;
multiply by lambda*I_full/I_forget clamped at 1). Potion is *not* iterated SSD: it
replaces the squared importance by its L2-norm form (XLF, w=1) and searches the
selection weighting alpha upward until the model has stopped fitting the identified
poison (PTN). NegGrad here descends the retained loss while ascending the forget
loss, i.e. the NegGrad+ variant, which is the stronger of the two.

Both take closures instead of a model class:
    loss_retained(batch_rng) -> scalar loss on genuine + unidentified data
    loss_forget(batch_rng)   -> scalar loss on the identified fakes
which is all either method needs. NegGrad descends the first and ascends the second
(Graves et al. 2021). SSD scores each parameter's diagonal Fisher importance to the
forget set against its importance to the full data and dampens the ones the forget set
owns (Foster et al. AAAI'24); Potion iterates that (Schoepf et al. 2024).
"""
import copy
import torch


def neggrad(model, loss_retained, loss_forget, rng, epochs=40, lr=1e-3, alpha=1.0):
    m = copy.deepcopy(model)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        (loss_retained(m, rng) - alpha * loss_forget(m, rng)).backward()
        opt.step()
    return m


def _importance(m, loss_fn, rng, n_batches, w=2):
    """Parameter importance over n_batches draws. w=2 is SSD's squared gradient;
    w=1 is Potion's outlier-resistant XLF form."""
    f = {n: torch.zeros_like(p) for n, p in m.named_parameters() if p.requires_grad}
    for _ in range(n_batches):
        m.zero_grad()
        loss_fn(m, rng).backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                f[n] += p.grad.detach().abs() ** w
    for n in f:
        f[n] /= max(n_batches, 1)
    return f


def _dampen(model, i_s, i_d, alpha, beta):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n not in i_s:
                continue
            sel = i_s[n] > alpha * i_d[n]
            if sel.any():
                scale = torch.clamp(beta * i_d[n] / i_s[n].clamp_min(1e-12), max=1.0)
                p[sel] = (p * scale)[sel]
    m.zero_grad()
    return m


def ssd(model, loss_retained, loss_forget, rng, alpha=10.0, beta=1.0, n_batches=8):
    """Selective Synaptic Dampening, one pass at a fixed selection weighting."""
    i_s = _importance(model, loss_forget, rng, n_batches, w=2)
    i_d = _importance(model, loss_retained, rng, n_batches, w=2)
    return _dampen(model, i_s, i_d, alpha, beta)


def potion(model, loss_retained, loss_forget, rng, forget_fit, beta=1.0, n_batches=8,
           step=1.1, max_iter=40, buffer=1.2):
    """Potion: XLF importances (w=1) plus PTN search over the selection weighting.

    `forget_fit(m) -> [0,1]` measures how well the model still fits the identified
    poison (chance level 0.5 for a pairwise ranker). Following PTN, the search starts
    at a permissive selection weighting -- harsh dampening, poison certainly gone --
    and raises it by `step` until the model starts fitting the poison again, returning
    the gentlest setting that still unlearned. That is the "unlearning versus model
    protection" trade-off the method is built around.
    """
    i_s = _importance(model, loss_forget, rng, n_batches, w=1)
    i_d = _importance(model, loss_retained, rng, n_batches, w=1)
    alpha, best = 1e-3, None
    for _ in range(max_iter):
        cand = _dampen(model, i_s, i_d, alpha, beta)
        if forget_fit(cand) > 0.5 * buffer:
            break                            # poison is fit again: keep the previous
        best = cand
        alpha *= step
    return best if best is not None else _dampen(model, i_s, i_d, 1e-3, beta)
