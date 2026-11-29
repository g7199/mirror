"""Influence-function unlearning and the proposed neutralization step.

Given a poisoned model at optimum theta* of L (over the poisoned train set D),
removing a point set S yields the remaining objective L_{-S} = L - sum_{z in S} l_z.
A single Newton step from theta* on L_{-S} gives

    theta_{-S} ~= theta* + H^{-1} g_S ,   g_S = sum_{z in S} grad l_z(theta*),

with H = grad^2 L(theta*).  This is IF-UNLEARN.

PARTIAL IDENTIFICATION.  A detector flags only a fraction rho of the poison
users, so we observe S_hat (an approximately uniform rho-subsample of the full
poison set S_p).  Because every poison profile is i.i.d. from the same attack,
g_{S_p} ~= (1/rho) * g_{S_hat}  (an unbiased Horvitz-Thompson estimator of the
full poison gradient).  Hence

    IF-NEUTRALIZE:  theta ~= theta* + (1/rho) H^{-1} g_{S_hat} = theta* + (1/rho) * Delta,

where Delta = H^{-1} g_{S_hat} is exactly the IF-unlearn update on S_hat.  The
neutralization is therefore a rescaling of the same solved direction — a
parameter-space "counteractive" edit that cancels the *unidentified* poison too.
Both estimates share ONE conjugate-gradient solve.
"""

import numpy as np
import torch


def _data_loss(model, theta, u, i, r):
    nu, ni, k = model.n_users, model.n_items, model.k
    o = 0
    bu = theta[o:o + nu]; o += nu
    bi = theta[o:o + ni]; o += ni
    P = theta[o:o + nu * k].reshape(nu, k); o += nu * k
    Q = theta[o:o + ni * k].reshape(ni, k)
    pred = model.mu + bu[u] + bi[i] + (P[u] * Q[i]).sum(-1)
    return ((pred - r) ** 2).sum()


def full_objective(model, theta, u, i, r):
    data = _data_loss(model, theta, u, i, r)
    reg = model.lam * (theta * theta).sum()
    return data + reg


def grad_at(model, theta, u, i, r):
    theta = theta.detach().requires_grad_(True)
    L = full_objective(model, theta, u, i, r)
    (g,) = torch.autograd.grad(L, theta, create_graph=False)
    return g.detach()


def make_hvp(model, theta, u, i, r):
    """Returns hvp(v) = H v with H = grad^2 full_objective at theta (exact, autograd)."""
    theta = theta.detach().requires_grad_(True)
    L = full_objective(model, theta, u, i, r)
    (g,) = torch.autograd.grad(L, theta, create_graph=True)

    def hvp(v):
        (Hv,) = torch.autograd.grad(g, theta, grad_outputs=v, retain_graph=True)
        return Hv.detach()
    return hvp


def cg_solve(hvp, b, tol=1e-6, maxiter=500, damping=0.0):
    """Solve (H + damping I) x = b by conjugate gradients. Returns (x, info)."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = float(r @ r)
    b_norm = float(b @ b) ** 0.5
    hist = []
    for it in range(maxiter):
        Ap = hvp(p) + damping * p
        alpha = rs / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rs_new = float(r @ r)
        res = rs_new ** 0.5 / (b_norm + 1e-30)
        hist.append(res)
        if res < tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x, {"iters": it + 1, "final_res": res, "hist": hist}


def poison_gradient(model, theta, S_u, S_i, S_r):
    """g_S = sum_{z in S} grad l_z  =  grad of the data loss over S only (reg excluded)."""
    theta_ = theta.detach().requires_grad_(True)
    dev = theta.device
    Ldata = _data_loss(model, theta_, torch.as_tensor(S_u, dtype=torch.long, device=dev),
                       torch.as_tensor(S_i, dtype=torch.long, device=dev),
                       torch.as_tensor(S_r, dtype=theta.dtype, device=dev))
    (g,) = torch.autograd.grad(Ldata, theta_)
    return g.detach()


def iterative_neutralize(model, theta_star, train, S_hat, rho, damping, n_steps=3,
                         cg_tol=1e-6, cg_maxiter=300):
    """Newton iteration toward the cleaned optimum theta*(D\\S_p), using the
    Horvitz-Thompson estimate of the full poison gradient at each iterate:

        grad L_{-S_p}(theta_t) ~= grad L(theta_t) - (1/rho) * grad[sum_{S_hat} l](theta_t)
        theta_{t+1} = theta_t - (H_t + damping I)^{-1} * (that gradient)

    Step 0 (theta*=stationary, grad L(theta*)=0) reduces to the closed-form
    single-step neutralization; later steps re-linearize to overcome the
    group-effect under-correction of a single influence step.
    """
    _dev = theta_star.device
    tu, ti, tr = (torch.as_tensor(train[0], dtype=torch.long, device=_dev),
                  torch.as_tensor(train[1], dtype=torch.long, device=_dev),
                  torch.as_tensor(train[2], dtype=theta_star.dtype, device=_dev))
    theta = theta_star.clone()
    last = {}
    for t in range(n_steps):
        g_full = grad_at(model, theta, tu, ti, tr)
        g_hat = poison_gradient(model, theta, *S_hat)
        rhs = g_full - (1.0 / rho) * g_hat            # grad of remaining objective
        hvp = make_hvp(model, theta, tu, ti, tr)
        step, info = cg_solve(hvp, rhs, tol=cg_tol, maxiter=cg_maxiter, damping=damping)
        theta = theta - step
        last = {"iters": info["iters"], "res": info["final_res"], "rhs_norm": float(rhs.norm())}
    return theta, last


def influence_recover(model, theta_star, train, S_hat, rho, damping, cg_tol=1e-6, cg_maxiter=500):
    """Compute the shared Newton direction and return unlearn / neutralize params.

    train = (u,i,r) full poisoned train set;  S_hat = (u,i,r) identified poison subset.
    Returns dict with theta_unlearn, theta_neutralize, diagnostics.
    """
    tu, ti, tr = train
    _dev = theta_star.device
    g_hat = poison_gradient(model, theta_star, *S_hat)
    hvp = make_hvp(model, theta_star, torch.as_tensor(tu, dtype=torch.long, device=_dev),
                   torch.as_tensor(ti, dtype=torch.long, device=_dev),
                   torch.as_tensor(tr, dtype=theta_star.dtype, device=_dev))
    delta, info = cg_solve(hvp, g_hat, tol=cg_tol, maxiter=cg_maxiter, damping=damping)
    theta_unlearn = theta_star + delta
    theta_neutralize = theta_star + (1.0 / rho) * delta
    return {
        "theta_unlearn": theta_unlearn,
        "theta_neutralize": theta_neutralize,
        "cg_iters": info["iters"],
        "cg_res": info["final_res"],
        "delta_norm": float(delta.norm()),
        "ghat_norm": float(g_hat.norm()),
    }
