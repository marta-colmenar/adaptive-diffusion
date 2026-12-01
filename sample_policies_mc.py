"""
sample_policies_mc.py
=====================
Sequential acquisition on the test set with the partial-observation diffusion
model.  For every patient and every budget k = 0..L the model is sampled with
the k locations chosen so far observed; the next location is then chosen by
the policy.

Policies (see policy_core.POLICIES)
  random            uniform random order, independent per patient
  fixed             growing pattern: centre -> periphery, changing quadrant every
                    step (policy_core.growing_pattern_order; G pattern / 24-2 grid)
  pop_variance      population-optimised fixed order  (max mean variance)
  pop_entropy       population-optimised fixed order  (max mean entropy)
  pop_rmse          population-optimised fixed order  (max population RMSE)
  patient_variance  per-patient adaptive: max predictive variance
  patient_entropy   per-patient adaptive: max predictive entropy

Population orders are computed from model predictions on a train subset
(not per test patient) and cached in <out>/pop_order_<criterion>.npz; if the
file is missing it is computed here first.

Output: <output_dir>/<dataset>_<n_vf>vf/<policy>_shard<i>of<S>.npz with
  index (N,), target_db (N,L), order (N,L),
  mean/std/q05/q50/q95 (N,L+1,L) in dB,
  thr_sampling_s / thr_select_s (n_batches, L+1), batch_sizes (n_batches,)
  lat_sampling_s / lat_select_s (n_lat, L+1)    – batch-size-1 latency
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from policy_core import (
    POLICIES, SCORE_FNS, Schedule, choose_order, DATASETS, compute_population_order, growing_pattern_order,
    load_model, load_scaler, load_split, sample_conditional, split_inputs,
    summarise, to_db,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def get_pop_order(args, model, sched, max_cond, mean_t, scale_t, device, out_dir):
    crit = POLICIES[args.policy]["criterion"]
    path = os.path.join(out_dir, f"pop_order_{crit}.npz")
    lock = path + ".lock"
    while True:
        if os.path.exists(path):
            d = np.load(path)
            print(f"Loaded population order ({crit}) from {path}")
            return d["order"].tolist()
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL)
            os.close(fd)
            break
        except FileExistsError:            # another shard is computing it
            time.sleep(30)
    try:
        tensors, df, src = load_split(args.dataset, args.n_vf, args.data_path, split="train",
                                      n_rows=args.pop_n, seed=args.seed, pop_file=args.pop_file)
        print(f"Population order ({crit}) on {len(df)} rows of {src}")
        order, hist, secs = compute_population_order(
            model, sched, tensors, max_cond, crit, mean_t, scale_t,
            args.pop_mc, args.mc_chunk, args.pop_batch, device)
        np.savez(path, order=order, score_history=hist, seconds=secs,
                 n_rows=len(df), num_mc=args.pop_mc, source=src,
                 nfe=len(order) * len(df) * args.pop_mc * sched.nfe_per_draw)
        print(f"Saved {path}  ({secs:.0f}s)")
        return order.tolist()
    finally:
        os.remove(lock)


def run_policy(args, batch, model, sched, max_cond, mean_t, scale_t, policy_order,
               global_idx, device, keep_samples=False):
    """Run the full k=0..L acquisition for one batch of patients."""
    pol = POLICIES[args.policy]
    cond_v, cond_t, dt_future, target = split_inputs(batch, max_cond)
    B, L = target.shape
    target_db = to_db(target, mean_t, scale_t)
    seen = torch.empty(B, 0, dtype=torch.long, device=device)
    unseen = torch.ones(B, L, dtype=torch.bool, device=device)
    if pol["kind"] == "random":
        perms = np.stack([np.random.default_rng(args.seed * 100003 + int(g)).permutation(L)
                          for g in global_idx])
        fixed = torch.as_tensor(perms, device=device)
    elif pol["kind"] in ("fixed", "population"):
        fixed = torch.as_tensor(policy_order, device=device).unsqueeze(0).expand(B, -1)
    summ = {k: torch.empty(B, L + 1, L, device=device) for k in ("mean", "std", "q05", "q50", "q95")}
    t_samp = np.zeros(L + 1)
    t_sel = np.zeros(L + 1)
    raw = [] if keep_samples else None
    for k in range(L + 1):
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        t0 = time.perf_counter()
        smp = to_db(sample_conditional(model, sched, cond_v, cond_t, dt_future, target,
                                       seen if k > 0 else None, args.num_mc, args.mc_chunk),
                    mean_t, scale_t)
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        t1 = time.perf_counter()
        for name, v in summarise(smp).items():
            summ[name][:, k] = v
        if raw is not None:
            raw.append(smp.cpu().numpy().astype(np.float16))
        if k == L:
            t_samp[k] = t1 - t0
            break
        # ---- choose location k+1 ----
        if pol["kind"] == "patient":
            score = SCORE_FNS[pol["criterion"]](smp, target_db)
            score = score.masked_fill(~unseen, -float("inf"))
            nxt = score.argmax(dim=1)
        else:
            nxt = fixed[:, k]
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        t2 = time.perf_counter()
        seen = torch.cat([seen, nxt.unsqueeze(1)], dim=1)
        unseen[torch.arange(B, device=device), nxt] = False
        t_samp[k] = t1 - t0
        t_sel[k] = t2 - t1
    out = {k: v.cpu().numpy().astype(np.float32) for k, v in summ.items()}
    out["order"] = seen.cpu().numpy()
    out["target_db"] = target_db.cpu().numpy().astype(np.float32)
    if raw is not None:
        out["samples"] = np.stack(raw, axis=1)     # (B, L+1, M, L) float16
    return out, t_samp, t_sel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["bern", "wa"])
    p.add_argument("--n_vf", type=int, default=3, choices=[3, 4])
    p.add_argument("--policy", required=True, choices=list(POLICIES))
    p.add_argument("--checkpoint", default="")
    p.add_argument("--data_path", default=os.path.join(HERE, "data_vf"))
    p.add_argument("--output_dir", default=os.path.join(HERE, "results_policies"))
    p.add_argument("--num_steps", type=int, default=52)
    p.add_argument("--num_mc", type=int, default=100)
    p.add_argument("--mc_chunk", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16, help="patients per batch")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--max_test_samples", type=int, default=0, help="0 = all (debug: small number)")
    p.add_argument("--latency_patients", type=int, default=20,
                   help="patients re-run at batch size 1 to measure per-decision latency (0 = skip)")
    p.add_argument("--save_samples", action="store_true", help="also store raw MC samples (float16, large)")
    p.add_argument("--seed", type=int, default=0)
    # population order
    p.add_argument("--pop_n", type=int, default=2000, help="train rows used for population order")
    p.add_argument("--pop_mc", type=int, default=50)
    p.add_argument("--pop_batch", type=int, default=64)
    p.add_argument("--pop_file", default="", help="override population data file (e.g. a val split)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = args.checkpoint or os.path.join(HERE, f"sequential_observed_{args.dataset}_{args.n_vf}vf.pth")
    out_dir = os.path.join(args.output_dir, f"{args.dataset}_{args.n_vf}vf")
    os.makedirs(out_dir, exist_ok=True)

    model, L, max_cond = load_model(ckpt, args.dataset, args.n_vf, device)
    sched = Schedule(args.num_steps, device)
    scaler = load_scaler(args.dataset, args.data_path)
    mean_t = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
    scale_t = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)

    kind = POLICIES[args.policy]["kind"]
    policy_order = None
    if kind == "fixed":
        policy_order = growing_pattern_order(args.dataset, args.data_path)
    elif kind == "population":
        policy_order = get_pop_order(args, model, sched, max_cond, mean_t, scale_t, device, out_dir)

    tensors, df, src = load_split(args.dataset, args.n_vf, args.data_path, split="test")
    n_all = tensors[0].shape[0] if not args.max_test_samples else min(args.max_test_samples, tensors[0].shape[0])
    bounds = np.linspace(0, n_all, args.n_shards + 1).astype(int)
    idx = np.arange(bounds[args.shard], bounds[args.shard + 1])
    print(f"policy={args.policy}  device={device}  ckpt={ckpt}")
    print(f"test={src}  shard {args.shard}/{args.n_shards}: {len(idx)} patients  L={L}  M={args.num_mc}")

    # ---- latency benchmark (batch size 1, first patients of shard 0) ----
    lat_s, lat_c = np.zeros((0, L + 1)), np.zeros((0, L + 1))
    if args.latency_patients and args.shard == 0:
        rows_s, rows_c = [], []
        warm = [t[idx[:1]].to(device) for t in tensors]
        run_policy(args, warm, model, sched, max_cond, mean_t, scale_t, policy_order, idx[:1], device)
        for g in idx[:args.latency_patients]:
            b = [t[g:g + 1].to(device) for t in tensors]
            _, ts, tc = run_policy(args, b, model, sched, max_cond, mean_t, scale_t,
                                   policy_order, [g], device)
            rows_s.append(ts)
            rows_c.append(tc)
        lat_s, lat_c = np.asarray(rows_s), np.asarray(rows_c)
        print(f"latency (bs=1): sampling {1e3 * np.median(lat_s[:, :L]):.0f} ms/decision, "
              f"selection {1e3 * np.median(lat_c[:, :L]):.2f} ms/decision")

    # ---- main batched run ----
    res = {k: [] for k in ("mean", "std", "q05", "q50", "q95", "order", "target_db")}
    if args.save_samples:
        res["samples"] = []
    thr_s, thr_c, bsz = [], [], []
    t0 = time.time()
    for s in range(0, len(idx), args.batch_size):
        gi = idx[s:s + args.batch_size]
        b = [t[gi].to(device) for t in tensors]
        out, ts, tc = run_policy(args, b, model, sched, max_cond, mean_t, scale_t,
                                 policy_order, gi, device, keep_samples=args.save_samples)
        for k in res:
            res[k].append(out[k])
        thr_s.append(ts)
        thr_c.append(tc)
        bsz.append(len(gi))
        done = s + len(gi)
        el = time.time() - t0
        print(f"{done}/{len(idx)} patients | {el:.0f}s | eta {el / done * (len(idx) - done):.0f}s", flush=True)

    res = {k: np.concatenate(v) for k, v in res.items()}
    fn = os.path.join(out_dir, f"{args.policy}_shard{args.shard}of{args.n_shards}.npz")
    np.savez(fn, index=idx, **res,
             thr_sampling_s=np.asarray(thr_s), thr_select_s=np.asarray(thr_c), batch_sizes=np.asarray(bsz),
             lat_sampling_s=lat_s, lat_select_s=lat_c,
             policy_order=np.asarray(policy_order if policy_order is not None else [], dtype=np.int64),
             config=json.dumps(dict(vars(args), checkpoint=ckpt, L=L, nfe_per_call=args.num_mc * sched.nfe_per_draw,
                                    gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")))
    print(f"Saved {fn}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
