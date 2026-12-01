"""
policy_core.py
==============
Shared machinery for the acquisition-policy experiments with the
partial-observation diffusion model (DiffusionModelLoc, trained in
train_sequential_observed.py with random observed subsets).

Contents
--------
* load_model / load_split         – checkpoint + data loading
* forward_batched                 – DiffusionModelLoc.forward with *per-sample*
                                    observed locations (B, k).  The original
                                    forward shares one `locs` vector across the
                                    batch, which forced batch_size=1 for any
                                    per-patient policy.
* sample_conditional              – DDPM ancestral sampling, M MC draws/patient
* acquisition scores              – variance, entropy, squared error (oracle)
* compute_population_order        – greedy population-level order on train data

Selection criteria are evaluated in dB space (inverse-scaled), so they are
comparable across locations whose scaler std differs.
"""

import math
import os
import time

import numpy as np
import pandas as pd
import torch

from ablation_models_diffusion_wa import DiffusionModelLoc, positional_encoding_td
from train_sequential_observed import (
    DATASETS,
    build_diffusion_schedule,
    choose_order,
    process_df,
)

# ─────────────────────────────────────────────────────────────────────────────
# Policies
# ─────────────────────────────────────────────────────────────────────────────
#   kind      : how the next location is chosen
#   criterion : score used by adaptive / population policies
POLICIES = {
    "random":           dict(kind="random",     criterion=None),
    "fixed":            dict(kind="fixed",      criterion=None),   # growing pattern, see growing_pattern_order
    "pop_variance":     dict(kind="population", criterion="variance"),
    "pop_entropy":      dict(kind="population", criterion="entropy"),
    "pop_rmse":         dict(kind="population", criterion="rmse"),
    "patient_variance": dict(kind="patient",    criterion="variance"),
    "patient_entropy":  dict(kind="patient",    criterion="entropy"),
}

ENTROPY_BIN_DB = 1.0          # perimetry is reported on an integer-dB grid
ENTROPY_RANGE_DB = (-45.0, 15.0)


# ─────────────────────────────────────────────────────────────────────────────
# Growing pattern (fixed clinical order)
# ─────────────────────────────────────────────────────────────────────────────

QUADRANT_ORDER = (0, 1, 2, 3)   # (+x,+y), (-x,+y), (-x,-y), (+x,-y): counter-clockwise


def growing_pattern_order(dataset, data_path):
    """
    Growing pattern: from the centre to the periphery, changing quadrant at
    every step. Locations are split into quadrants by angle and sorted by
    eccentricity (then angle) within each quadrant; the order then takes the
    next-closest location of each quadrant in turn (round-robin, empty
    quadrants skipped). Uses the dataset's VF coordinates (G pattern for bern,
    24-2 with blind-spot locations removed for wa), indices match the model's.
    """
    from train_sequential_observed import load_xy_coords
    x, y = load_xy_coords(dataset, data_path, DATASETS[dataset])
    x, y = np.asarray(x, float), np.asarray(y, float)
    ecc = np.hypot(x, y)
    ang = np.degrees(np.arctan2(y, x)) % 360.0
    quad = (ang // 90).astype(int)
    queues = {q: sorted(np.flatnonzero(quad == q), key=lambda i: (round(ecc[i], 3), ang[i]))
              for q in range(4)}
    order = []
    while any(queues.values()):
        for q in QUADRANT_ORDER:
            if queues[q]:
                order.append(int(queues[q].pop(0)))
    return order


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_scaler(dataset, data_path):
    cfg = DATASETS[dataset]
    return np.load(os.path.join(data_path, cfg["scaler_file"]), allow_pickle=True).item()


def load_split(dataset, n_vf, data_path, split="test", n_rows=0, seed=0, pop_file=""):
    """
    Returns (tensors, df) where tensors = (x_0..x_{n-1}, t_0..t_{n-1}) normalised
    as in training. For split='train' with n_rows>0, draws n_rows rows with
    distinct patient IDs where possible (the train file is augmented).
    """
    cfg = DATASETS[dataset]
    if pop_file:
        path = pop_file if os.path.isabs(pop_file) else os.path.join(data_path, pop_file)
    else:
        key = "test_files" if split == "test" else "train_files"
        path = os.path.join(data_path, cfg[key][f"{n_vf}vf"])
    df = pd.read_csv(path)
    if n_rows and n_rows < len(df):
        rng = np.random.default_rng(seed)
        if "ID" in df.columns and df["ID"].nunique() >= n_rows:
            first = df.iloc[rng.permutation(len(df))].drop_duplicates("ID")
            td = first[first.columns[first.columns.str.contains("TD_")]]
            first = first[np.isfinite(td.to_numpy(dtype=float)).all(1)]   # skip rows with missing TD
            df = first.iloc[:n_rows]
        else:
            td = df[df.columns[df.columns.str.contains("TD_")]]
            ok = np.flatnonzero(np.isfinite(td.to_numpy(dtype=float)).all(1))
            df = df.iloc[rng.choice(ok, n_rows, replace=False)]
        df = df.reset_index(drop=True)
    scaler = load_scaler(dataset, data_path)
    tensors = process_df(df, scaler, cfg, n_vf)
    finite = np.all([np.isfinite(t.numpy()).reshape(len(df), -1).all(1) for t in tensors], axis=0)
    if not finite.all():
        if split == "test":
            raise ValueError(f"{(~finite).sum()} test rows contain NaN/inf values: {path}")
        print(f"[load_split] dropping {(~finite).sum()} rows with NaN/inf values from {path}")
        keep = np.flatnonzero(finite)
        df = df.iloc[keep].reset_index(drop=True)
        tensors = tuple(t[keep] for t in tensors)
    return tensors, df, path


def load_model(checkpoint, dataset, n_vf, device, D=64, max_cond=2, layers=None):
    cfg = DATASETS[dataset]
    L = len(choose_order(dataset, cfg))
    ckpt = torch.load(checkpoint, map_location=device)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if layers is None:
        sa = [int(k.split(".")[1]) for k in sd if k.startswith("sa_blocks.")]
        layers = max(sa) + 1
    max_cond_eff = min(max_cond, n_vf - 1)
    model = DiffusionModelLoc(L=L, D=D, K=layers, max_cond=max_cond_eff).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    return model, L, max_cond_eff


def split_inputs(batch, max_cond):
    """Same semantics as train_sequential_observed.build_model_inputs."""
    n = len(batch) // 2
    xs, ts = list(batch[:n]), list(batch[n:])
    target, target_time = xs[-1], ts[-1]
    avail = n - 1
    use = min(max_cond, avail)
    cond_v = xs[avail - use:avail]
    cond_t = [target_time - t for t in ts[avail - use:avail]]
    dt_future = torch.zeros_like(target_time)
    return cond_v, cond_t, dt_future, target


# ─────────────────────────────────────────────────────────────────────────────
# Batched forward with per-sample observed locations
# ─────────────────────────────────────────────────────────────────────────────

def _pos(model, locs):
    """locs (k,) or (B, k) -> (1 or B, k, D). Matches PEBlock for 1-D input."""
    d_in = model.pos_enc.fc.in_features
    i = torch.arange(d_in // 2, device=locs.device)
    ang = locs.float().unsqueeze(-1) / (10000 ** (2 * i / d_in))
    pe = model.pos_enc.fc(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))
    return pe if pe.dim() == 3 else pe.unsqueeze(0)


def _encode(model, x, dt, pos):
    z = model.td_enc(positional_encoding_td(x, model.D * 2))
    return z + model.time_enc(dt).unsqueeze(1) + pos


def forward_batched(model, x_t, cond_v, cond_t, t_step, dt_future,
                    seen_vals=None, seen_locs=None, full_pos=None):
    """
    Equivalent to DiffusionModelLoc.forward, but the observed-location stream
    takes seen_locs of shape (B, k) so every sample may observe a different set.
    """
    if full_pos is None:
        full_pos = _pos(model, torch.arange(model.L, device=x_t.device))
    chunks = [_encode(model, v, dt, full_pos) for v, dt in zip(cond_v, cond_t)]
    if seen_locs is not None and seen_locs.shape[1] > 0:
        chunks.append(_encode(model, seen_vals, dt_future, _pos(model, seen_locs)))
    cond = torch.cat(chunks, dim=1)
    x = _encode(model, x_t, dt_future, full_pos)
    x = torch.cat([x, model.step_enc(t_step).unsqueeze(1)], dim=1)
    for sa, ca in zip(model.sa_blocks, model.ca_blocks):
        x = sa(x)
        x = x + ca(x, cond)
    x = x[:, :-1, :].permute(0, 2, 1).contiguous()
    return model.out(x).squeeze(1)


class Schedule:
    def __init__(self, num_steps, device):
        self.alphas, self.betas, self.cumalphas = build_diffusion_schedule(num_steps, device)
        self.T = self.cumalphas.shape[0]

    @property
    def nfe_per_draw(self):
        return self.T - 1


@torch.no_grad()
def sample_conditional(model, sched, cond_v, cond_t, dt_future, target,
                       seen_locs, num_mc, mc_chunk, amp=True):
    """
    cond_v/cond_t: lists of (B, L)/(B,), target: (B, L) normalised,
    seen_locs: (B, k) long or None.  Returns (B, num_mc, L) float32 on device.
    Observed values are taken from `target` (that is the measurement).
    """
    device = target.device
    B, L = target.shape
    full_pos = _pos(model, torch.arange(L, device=device))
    seen_vals = None
    if seen_locs is not None and seen_locs.shape[1] > 0:
        seen_vals = torch.gather(target, 1, seen_locs)
    else:
        seen_locs = None
    out = []
    done = 0
    while done < num_mc:
        r = min(mc_chunk, num_mc - done)
        rep = lambda t: t.repeat_interleave(r, dim=0)
        cv = [rep(v) for v in cond_v]
        ct = [rep(t) for t in cond_t]
        dtf = rep(dt_future)
        sv = rep(seen_vals) if seen_vals is not None else None
        sl = rep(seen_locs) if seen_locs is not None else None
        x_t = torch.randn(B * r, L, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            for s in range(sched.T - 1, 0, -1):
                a, ca, b = sched.alphas[s - 1], sched.cumalphas[s - 1], sched.betas[s - 1]
                tt = torch.full((B * r,), s, device=device, dtype=torch.long)
                eps = forward_batched(model, x_t, cv, ct, tt, dtf, sv, sl, full_pos)
                z = torch.randn_like(x_t) if s > 1 else torch.zeros_like(x_t)
                x_t = (x_t - (1 - a) / torch.sqrt(1 - ca) * eps) / torch.sqrt(a) + torch.sqrt(b) * z
        out.append(x_t.float().view(B, r, L))
        done += r
    return torch.cat(out, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Acquisition scores  (all in dB; higher = more informative)
# ─────────────────────────────────────────────────────────────────────────────

def to_db(x_norm, mean_t, scale_t):
    return x_norm * scale_t + mean_t


def score_variance(samples_db, target_db=None):
    return samples_db.var(dim=1, unbiased=True)                    # (B, L)


def score_entropy(samples_db, target_db=None):
    """Plug-in Shannon entropy (nats) of the MC marginal on a 1-dB grid.
    Non-parametric, so it departs from variance for skewed / bimodal /
    floor-clipped marginals. A 1e-6*variance term breaks ties."""
    lo, hi = ENTROPY_RANGE_DB
    nb = int(round((hi - lo) / ENTROPY_BIN_DB))
    B, M, L = samples_db.shape
    x = torch.nan_to_num(samples_db, nan=lo, posinf=hi, neginf=lo)
    idx = ((x - lo) / ENTROPY_BIN_DB).floor().clamp(0, nb - 1).long()
    counts = torch.zeros(B, L, nb, device=samples_db.device)
    counts.scatter_add_(2, idx.permute(0, 2, 1), torch.ones(B, L, M, device=samples_db.device))
    p = counts / M
    h = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    return h + 1e-6 * samples_db.var(dim=1)


def score_sq_error(samples_db, target_db):
    """Squared error of the MC-mean reconstruction (needs ground truth)."""
    return (samples_db.mean(dim=1) - target_db) ** 2


SCORE_FNS = {"variance": score_variance, "entropy": score_entropy, "rmse": score_sq_error}


def summarise(samples_db):
    """(B, M, L) -> dict of (B, L) float32 summaries kept for evaluation."""
    q = torch.quantile(samples_db, torch.tensor([0.05, 0.5, 0.95], device=samples_db.device), dim=1)
    return dict(mean=samples_db.mean(1), std=samples_db.std(1), q05=q[0], q50=q[1], q95=q[2])


# ─────────────────────────────────────────────────────────────────────────────
# Population-optimised order
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_population_order(model, sched, tensors, max_cond, criterion,
                             mean_t, scale_t, num_mc, mc_chunk, batch_size,
                             device, log=print):
    """
    Greedy population order: one sequence shared by every patient.
    At step j, with the already-chosen set S observed for *all* patients,
    sample the model for every patient, compute the criterion per patient and
    location from the predicted samples, aggregate over patients
      variance -> mean predictive variance
      entropy  -> mean predictive entropy
      rmse     -> sqrt(mean squared error of MC mean)  (uses train labels)
    and append argmax over unobserved locations.
    """
    n = tensors[0].shape[0]
    L = tensors[0].shape[1]
    order, history = [], np.full((L, L), np.nan, dtype=np.float32)
    t0 = time.time()
    for step in range(L):
        ts = time.time()
        acc = torch.zeros(L, device=device, dtype=torch.float64)
        for s in range(0, n, batch_size):
            batch = [t[s:s + batch_size].to(device) for t in tensors]
            cond_v, cond_t, dt_future, target = split_inputs(batch, max_cond)
            B = target.shape[0]
            seen = (torch.tensor(order, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                    if order else None)
            smp = to_db(sample_conditional(model, sched, cond_v, cond_t, dt_future, target,
                                           seen, num_mc, mc_chunk), mean_t, scale_t)
            sc = SCORE_FNS[criterion](smp, to_db(target, mean_t, scale_t))
            acc += sc.double().sum(0)
        agg = acc / n
        if criterion == "rmse":
            agg = agg.sqrt()
        agg = agg.float().cpu().numpy()
        if not np.all(np.isfinite(agg)):
            raise FloatingPointError(f"non-finite population {criterion} scores at step {step}: {agg}")
        history[step] = agg
        masked = agg.copy()
        masked[order] = -np.inf
        nxt = int(np.argmax(masked))
        order.append(nxt)
        log(f"[pop-{criterion}] step {step + 1:2d}/{L} -> loc {nxt:2d} "
            f"score={agg[nxt]:.4f}  ({time.time() - ts:.1f}s, total {time.time() - t0:.0f}s)")
    return np.asarray(order, dtype=np.int64), history, time.time() - t0
