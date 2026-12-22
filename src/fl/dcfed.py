"""
DC-Fed local objectives: weighted local training for the Sensors rebuild.

The internally decomposed methods share this one training path and differ ONLY
in the per-sample weight vector (and the focal flag):

  fed_full / fed_detected : w_i = 1                      (ordinary CE)
  fed_classbal            : w_i = n / (C * n_{class(i)}) (inverse buffer freq)
  fed_focal               : w_i = 1, focal factor (1-p_t)^gamma, gamma=2
  dcfed (proposed)        : w_i = clip(1/max(p_hat_i, p_floor), w_max)
  oracle_ipw              : same clip, with the TRUE simulator p_i
  ipw_unclipped           : w_i = 1/max(p_hat_i, 1e-3), no cap (variance ablation)

External baselines need two things a per-sample weight cannot express, so the
trainer also accepts them:

  logit_offset  a per-class additive term on the logits, which is how logit
                adjustment shifts the decision threshold instead of reweighting
                the loss;
  ldam_margin   a per-class margin subtracted from the true-class logit, which
                is how a label-distribution-aware margin enlarges the decision
                boundary of the rare classes;
  gdro_lr       when positive, the objective becomes a group-distributionally
                robust one over the classes present in the buffer: group
                weights follow exponentiated gradient ascent on the per-class
                losses instead of being fixed in advance.

Weights are self-normalized over the drawn local training set
(w <- w * n / sum w), then each minibatch uses mean(w_i * loss_i); this keeps
the local objective the self-normalized weighted empirical risk.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def self_normalize(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    s = w.sum()
    if s <= 0:
        return np.ones_like(w)
    return w * (len(w) / s)


def local_train_weighted(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         w: np.ndarray, epochs: int, lr: float, batch_size: int,
                         device: str, focal_gamma: float = 0.0,
                         weight_decay: float = 1e-4, seed: int | None = None,
                         return_fit: bool = False, logit_offset=None,
                         ldam_margin=None, gdro_lr: float = 0.0,
                         num_classes: int | None = None):
    """One client's local update. Returns the updated state_dict (cpu).

    Plain SGD (no momentum): local momentum over a handful of minibatches
    amplifies non-IID client drift and destabilizes FedAvg here (verified:
    momentum 0.9 collapses the global model to single-class prediction)."""
    if seed is not None:
        torch.manual_seed(seed)
    local = deepcopy(model).to(device).train()
    opt = torch.optim.SGD(local.parameters(), lr=lr, momentum=0.0,
                          weight_decay=weight_decay)
    x = x.to(device); y = y.to(device)
    wt = torch.tensor(self_normalize(w), dtype=torch.float32, device=device)
    off = (None if logit_offset is None else
           torch.tensor(np.asarray(logit_offset, np.float32), device=device))
    mar = (None if ldam_margin is None else
           torch.tensor(np.asarray(ldam_margin, np.float32), device=device))
    nc = num_classes or int(y.max().item()) + 1
    # Group-DRO keeps one weight per class for the whole local update, so the
    # ascent on the group weights sees the same client that the descent on the
    # parameters does.
    q = (torch.ones(nc, dtype=torch.float32, device=device) / nc
         if gdro_lr > 0.0 else None)

    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for a in range(0, n, batch_size):
            idx = perm[a:a + batch_size]
            yb = y[idx]
            opt.zero_grad()
            logits = local(x[idx])
            if off is not None:
                logits = logits + off
            if mar is not None:
                logits = logits - F.one_hot(yb, nc).float() * mar[yb].unsqueeze(1)
            ce = F.cross_entropy(logits, yb, reduction="none")
            if focal_gamma > 0.0:
                pt = torch.softmax(logits, dim=1).gather(
                    1, yb.unsqueeze(1)).squeeze(1).clamp_(1e-6, 1.0)
                ce = (1.0 - pt).pow(focal_gamma) * ce
            if q is None:
                loss = (wt[idx] * ce).mean()
            else:
                # exponentiated-gradient ascent on the group weights, then a
                # descent step on the group-weighted risk
                per = torch.zeros(nc, dtype=ce.dtype, device=device)
                present = torch.zeros(nc, dtype=torch.bool, device=device)
                for c in torch.unique(yb):
                    m = yb == c
                    per[c] = (wt[idx][m] * ce[m]).mean()
                    present[c] = True
                with torch.no_grad():
                    q_new = q * torch.exp(gdro_lr * per.detach())
                    q_new = torch.where(present, q_new, q)
                    q = q_new / q_new.sum().clamp_min(1e-12)
                loss = (q * per).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local.parameters(), 5.0)
            opt.step()
    state = {k: v.detach().cpu() for k, v in local.state_dict().items()}
    if not return_fit:
        return state
    # Interpolation probe: how completely did this client fit its own buffer?
    # Importance weights can only steer the solution while the model still
    # misfits some of its training sample; once the local objective is driven
    # to (near) zero error every reweighting of it has the same minimizer, so
    # this fraction is the mechanism variable of the capacity study. eval()
    # disables dropout, so the probe draws no random numbers and leaves the
    # paired traces of the simulation untouched.
    local.eval()
    with torch.no_grad():
        fit = float((local(x).argmax(1) == y).float().mean().item())
    return state, fit


def fedavg(global_model: nn.Module, states: list[dict], counts: list[float]) -> None:
    """Sample-count FedAvg, w(t+1) = sum_k (|O_k| / sum|O_j|) w_k."""
    if not states:
        return
    w = np.asarray(counts, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    ref = global_model.state_dict()
    new_state = {}
    for key in ref.keys():
        if ref[key].dtype.is_floating_point:
            acc = torch.zeros_like(ref[key], dtype=torch.float64)
            for wi, st in zip(w, states):
                acc += float(wi) * st[key].to(ref[key].device, torch.float64)
            new_state[key] = acc.to(ref[key].dtype)
        else:
            new_state[key] = states[-1][key].to(ref[key].device)
    global_model.load_state_dict(new_state)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, device: str,
            batch_size: int = 1024) -> np.ndarray:
    model.eval().to(device)
    preds = []
    for a in range(0, x.shape[0], batch_size):
        logits = model(x[a:a + batch_size].to(device))
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=int)


@torch.no_grad()
def per_class_ce(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                 device: str, batch_size: int = 1024):
    """Predictions + per-class mean cross-entropy (latent balanced CE =
    unweighted mean of the per-class terms)."""
    model.eval().to(device)
    preds, losses = [], []
    for a in range(0, x.shape[0], batch_size):
        logits = model(x[a:a + batch_size].to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        losses.append(F.cross_entropy(logits, y[a:a + batch_size].to(device),
                                      reduction="none").cpu().numpy())
    pred = np.concatenate(preds)
    ce = np.concatenate(losses)
    yn = y.numpy()
    ce_c = [float(ce[yn == c].mean()) if (yn == c).any() else float("nan")
            for c in range(int(yn.max()) + 1)]
    return pred, ce_c
