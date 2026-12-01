"""
sors_baseline.py
================
SORS baseline (Kucur & Sznitman, Sequentially Optimized Reconstruction
Strategy), implemented as in sors.py (train_SORS / greedy_stage_selection):

  * reconstruction: ordinary least squares without intercept from the values
    measured so far in the *current* exam to the full field,
        X ≈ X[:, S] · D_S,   D_S = lstsq(X[:, S], X)
    (no previous visits, no standardisation; values in dB TD)
  * order: greedy forward selection on the training set; at each stage add the
    location that minimises the RMSE on the untested locations.

Least squares only needs the Gram matrix G = X'X, so for a set S
    D_S = G_SS^-1 G_S:,   SSE_j = G_jj - G_jS G_SS^-1 G_Sj
which reproduces sors.py exactly (checked with --check) and runs the full
greedy search over all training VFs in seconds.

k = 0 (nothing measured) is not defined in SORS and is stored as NaN, so its
curves start at k = 1.

Policies written (same file format as sample_policies_mc.py):
  sors_pop      SORS learned order + SORS dictionaries
  sors_growing  growing pattern order + SORS dictionaries for its prefixes
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from policy_core import growing_pattern_order
from train_sequential_observed import DATASETS, process_df

HERE = os.path.dirname(os.path.abspath(__file__))


def vfs_db(df, scaler, cfg, n_vf, visits):
    """TD fields in dB. visits='target' -> last visit only; 'all' -> every visit stacked."""
    t = process_df(df, scaler, cfg, n_vf)
    xs = [x.numpy().astype(np.float64) * scaler.scale_ + scaler.mean_ for x in t[:n_vf]]
    X = xs[-1] if visits == "target" else np.concatenate(xs, axis=0)
    return X[np.isfinite(X).all(1)]


class SORS:
    def __init__(self, X):
        self.n, self.L = X.shape
        self.G = X.T @ X
        self.mean = X.mean(0)

    def dictionary(self, S):
        S = np.asarray(S, dtype=int)
        return np.linalg.lstsq(self.G[np.ix_(S, S)], self.G[S], rcond=None)[0]       # (|S|, L)

    def untested_rmse(self, S):
        S = np.asarray(S, dtype=int)
        D = self.dictionary(S)
        sse = np.diag(self.G) - np.einsum("sj,sj->j", self.G[S], D)                  # residual SSE per column
        un = np.setdiff1d(np.arange(self.L), S)
        return np.sqrt(np.clip(sse[un], 0, None).sum() / (self.n * len(un)))

    def learn_order(self, log=print):
        order, left = [], list(range(self.L))
        while left:
            if len(left) == 1:
                best = left[0]
            else:
                scores = [self.untested_rmse(order + [c]) for c in left]
                best = left[int(np.argmin(scores))]
                log(f"[sors] stage {len(order) + 1:2d}/{self.L} -> loc {best:2d}  "
                    f"train untested RMSE {min(scores):.3f} dB")
            order.append(best)
            left.remove(best)
        return order

    def reconstruct(self, X, order):
        """(N, L+1, L): k=0 undefined (NaN; nothing measured), k>=1 X[:, order[:k]] @ D_k."""
        N = X.shape[0]
        out = np.empty((N, self.L + 1, self.L))
        out[:, 0] = np.nan                                  # SORS starts at k=1
        for k in range(1, self.L + 1):
            S = list(order[:k])
            out[:, k] = X[:, S] @ self.dictionary(S)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["bern", "wa"])
    ap.add_argument("--n_vf", type=int, default=3, choices=[3, 4])
    ap.add_argument("--data_path", default=os.path.join(HERE, "data_vf"))
    ap.add_argument("--output_dir", default=os.path.join(HERE, "results_policies"))
    ap.add_argument("--train_visits", choices=["target", "all"], default="target",
                    help="training VFs: the reconstructed (last) visit of each row, or all visits")
    ap.add_argument("--latency_patients", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="verify against sors.py on a subsample and exit")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    scaler = np.load(os.path.join(args.data_path, cfg["scaler_file"]), allow_pickle=True).item()
    out_dir = os.path.join(args.output_dir, f"{args.dataset}_{args.n_vf}vf")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    tr_path = os.path.join(args.data_path, cfg["train_files"][f"{args.n_vf}vf"])
    Xtr = vfs_db(pd.read_csv(tr_path, low_memory=False), scaler, cfg, args.n_vf, args.train_visits)
    df_te = pd.read_csv(os.path.join(args.data_path, cfg["test_files"][f"{args.n_vf}vf"]))
    Xte = vfs_db(df_te, scaler, cfg, args.n_vf, "target")
    if len(Xte) != len(df_te):
        raise ValueError("test set contains non-finite rows")
    L = Xtr.shape[1]
    print(f"train {tr_path}: {len(Xtr)} VFs ({args.train_visits}), L={L}  ({time.time() - t0:.0f}s)")

    if args.check:
        import sors
        sub = Xtr[rng.choice(len(Xtr), 3000, replace=False)]
        stages = 8
        ref_order, ref_dict = sors.greedy_stage_selection(sub, stages)
        ref_order2, _ = sors.train_SORS(sub, stages)
        m = SORS(sub)
        mine = []
        for _ in range(stages):
            left = [c for c in range(L) if c not in mine]
            mine.append(left[int(np.argmin([m.untested_rmse(mine + [c]) for c in left]))])
        print("greedy_stage_selection order:", ref_order)
        print("train_SORS order:            ", list(map(int, ref_order2)))
        print("this implementation:         ", mine)
        print("max |D - Dict| over stages:  ",
              max(np.abs(m.dictionary(ref_order[:s + 1]) - ref_dict[s]).max() for s in range(stages)))
        return

    t1 = time.time()
    model = SORS(Xtr)
    pop_order = model.learn_order()
    learn_secs = time.time() - t1
    orders = {"sors_pop": np.asarray(pop_order, dtype=np.int64),
              "sors_growing": np.asarray(growing_pattern_order(args.dataset, args.data_path), dtype=np.int64)}

    N = len(Xte)
    lat_idx = rng.choice(N, min(args.latency_patients, N), replace=False)
    for p, o in orders.items():
        ts = time.perf_counter()
        pred = model.reconstruct(Xte, o).astype(np.float32)
        for k in range(1, L + 1):                             # measured locations carry the measured value
            pred[:, k, o[:k]] = Xte[:, o[:k]]
        batch_s = time.perf_counter() - ts
        dicts = [None] + [model.dictionary(list(o[:k])) for k in range(1, L + 1)]
        lat = np.zeros((len(lat_idx), L + 1))
        for j, i in enumerate(lat_idx):                       # single-patient reconstruction latency
            for k in range(1, L + 1):
                ts = time.perf_counter()
                Xte[i:i + 1, o[:k]] @ dicts[k]
                lat[j, k] = time.perf_counter() - ts
        nan = np.full_like(pred, np.nan)
        cfg_out = dict(method="SORS", policy=p, num_mc="—", nfe_per_call="—", L=L, gpu="CPU",
                       offline_seconds=(time.time() - t1) if p == "sors_pop" else 0.0,
                       order_search_seconds=learn_secs if p == "sors_pop" else 0.0,
                       n_train_vfs=int(len(Xtr)), train_visits=args.train_visits,
                       k0="undefined (NaN): SORS starts at k=1")
        fn = os.path.join(out_dir, f"{p}_shard0of1.npz")
        np.savez(fn, index=np.arange(N), target_db=Xte.astype(np.float32), order=np.tile(o, (N, 1)),
                 mean=pred, std=nan, q05=nan, q50=pred, q95=nan,
                 thr_sampling_s=np.full((1, L + 1), batch_s / (L + 1)), thr_select_s=np.zeros((1, L + 1)),
                 batch_sizes=np.array([N]), lat_sampling_s=lat, lat_select_s=np.zeros_like(lat),
                 policy_order=o, config=json.dumps(cfg_out))
        print(f"{p}: saved {fn}")
    np.savez(os.path.join(out_dir, "sors_order.npz"), order=orders["sors_pop"], seconds=learn_secs,
             train_visits=args.train_visits, n_train_vfs=len(Xtr))
    print(f"SORS order: {pop_order}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
