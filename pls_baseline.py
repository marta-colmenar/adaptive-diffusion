"""
pls_baseline.py
===============
PLS reconstruction baseline for the acquisition-policy experiment (CPU only).

Reconstruction
  One PLS2 regression per measured set S (k = |S| = 0..L), trained on the
  training split. Inputs are the same information the diffusion model gets:
  the previous VFs (max_cond, normalised), the time gaps to them, and the
  values measured so far at S. Output: the full current VF.

Orders (policies)
  pls_fixed  growing pattern: centre -> periphery, changing quadrant every step
             (policy_core.growing_pattern_order; G pattern / 24-2 grid)
  pls_pop    population-optimised order learned for PLS: greedy forward
             selection; at each step add the location whose inclusion gives
             the lowest validation RMSE (dB, measured values plugged in) of the
             PLS reconstruction. Validation = held-out training patients (by ID);
             the test set is never used.

Number of PLS components is tuned on the validation split for every k; final
models are refit on all training rows (train + validation) with that choice.

Implementation: improved kernel PLS (Dayal & MacGregor 1997, algorithm 1).
X'X and X'Y are computed once on standardised data, so a model for any subset
S is fitted from sub-blocks in milliseconds. Matches sklearn PLSRegression
(scale=True) predictions (checked with --check).

Outputs (same format as sample_policies_mc.py, readable by analyze_policies.py):
  <output_dir>/<ds>_<nvf>vf/pls_fixed_shard0of1.npz, pls_pop_shard0of1.npz,
  pls_pop_order.npz (order, validation curves, timing)
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from train_sequential_observed import DATASETS, choose_order, process_df

HERE = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def to_arrays(df, scaler, cfg, n_vf, max_cond):
    """-> prior (n, max_cond*L), dts (n, max_cond), target (n, L), all normalised."""
    t = [x.numpy().astype(np.float64) for x in process_df(df, scaler, cfg, n_vf)]
    xs, ts = t[:n_vf], t[n_vf:]
    use = min(max_cond, n_vf - 1)
    cond = xs[n_vf - 1 - use:n_vf - 1]
    dts = [ts[-1] - ti for ti in ts[n_vf - 1 - use:n_vf - 1]]
    prior = np.concatenate(cond, axis=1)
    dts = np.stack(dts, axis=1)
    target = xs[-1]
    ok = np.isfinite(prior).all(1) & np.isfinite(dts).all(1) & np.isfinite(target).all(1)
    return prior, dts, target, ok


def features(prior, dts, target):
    """All candidate input columns: [prior VFs | dts | current-visit values]."""
    return np.concatenate([prior, dts, target], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Kernel PLS on precomputed moments
# ─────────────────────────────────────────────────────────────────────────────

class Moments:
    """Standardised cross-products of Z = [X_all] and Y over a set of rows."""

    def __init__(self, Z, Y, chunk=50000):
        self.n = Z.shape[0]
        self.zm, self.ym = Z.mean(0), Y.mean(0)
        self.zs, self.ys = Z.std(0, ddof=1), Y.std(0, ddof=1)
        self.zs[self.zs == 0] = 1.0
        self.ys[self.ys == 0] = 1.0
        P, L = Z.shape[1], Y.shape[1]
        self.XtX = np.zeros((P, P))
        self.XtY = np.zeros((P, L))
        for s in range(0, self.n, chunk):
            z = (Z[s:s + chunk] - self.zm) / self.zs
            y = (Y[s:s + chunk] - self.ym) / self.ys
            self.XtX += z.T @ z
            self.XtY += z.T @ y


def kernel_pls(XtX, XtY, n_comp):
    """Improved kernel PLS2. Returns coefficient stack B (n_comp, P, L) in
    standardised units, B[a] = model with a+1 components."""
    P, L = XtY.shape
    XtY = XtY.copy()
    R, Pm, Q, B = [], [], [], []
    acc = np.zeros((P, L))
    for a in range(min(n_comp, P)):
        if L == 1:
            w = XtY[:, 0].copy()
        else:
            ev, evec = np.linalg.eigh(XtY.T @ XtY)
            w = XtY @ evec[:, -1]
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            break
        w /= nw
        r = w.copy()
        for rj, pj in zip(R, Pm):
            r -= (pj @ w) * rj
        xr = XtX @ r
        tt = r @ xr
        if tt < 1e-12:
            break
        p = xr / tt
        q = (r @ XtY) / tt
        XtY -= tt * np.outer(p, q)
        R.append(r); Pm.append(p); Q.append(q)
        acc = acc + np.outer(r, q)
        B.append(acc.copy())
    return np.stack(B)


class PLSFamily:
    """Fits PLS models for arbitrary column subsets from shared moments."""

    def __init__(self, mom, n_base, max_comp):
        self.m, self.n_base, self.max_comp = mom, n_base, max_comp

    def cols(self, S):
        return np.r_[np.arange(self.n_base), self.n_base + np.asarray(S, dtype=int)]

    def fit(self, S):
        c = self.cols(S)
        return c, kernel_pls(self.m.XtX[np.ix_(c, c)], self.m.XtY[c], self.max_comp)

    def predict(self, Z, c, B):
        """Z: raw feature matrix with all columns. B: (A, |c|, L) or (|c|, L).
        Returns predictions in the original (normalised) Y units."""
        z = (Z[:, c] - self.m.zm[c]) / self.m.zs[c]
        if B.ndim == 2:
            return z @ B * self.m.ys + self.m.ym
        return np.einsum("np,apl->anl", z, B) * self.m.ys + self.m.ym


class ValMoments:
    """Cross-products of validation rows, standardised with the *training* moments,
    so validation SSE of any model is an exact quadratic form (no predictions)."""

    def __init__(self, Z, Y, mom, chunk=50000):
        self.n = Z.shape[0]
        P, L = Z.shape[1], Y.shape[1]
        self.ZZ, self.ZY, self.YY = np.zeros((P, P)), np.zeros((P, L)), np.zeros(L)
        for s in range(0, self.n, chunk):
            z = (Z[s:s + chunk] - mom.zm) / mom.zs
            y = (Y[s:s + chunk] - mom.ym) / mom.ys
            self.ZZ += z.T @ z
            self.ZY += z.T @ y
            self.YY += (y ** 2).sum(0)


def val_rmse_db(vm, c, B, S, w_db):
    """RMSE (dB) over all L locations with measured values plugged in (error 0),
    for every component count. B: (A, |c|, L). w_db: (L,) = (ys * scaler.scale_)^2."""
    G, H = vm.ZZ[np.ix_(c, c)], vm.ZY[c]
    quad = np.einsum("apl,apl->al", B, np.einsum("pq,aql->apl", G, B))
    cross = np.einsum("apl,pl->al", B, H)
    sse = np.clip(quad - 2 * cross + vm.YY, 0, None) * w_db
    if len(S):
        sse[:, np.asarray(S, dtype=int)] = 0.0
    return np.sqrt(sse.sum(1) / (vm.n * sse.shape[1]))


def rmse_db(pred_norm, target_norm, S, scale):
    """Per-component RMSE (dB) over all locations, measured values plugged in.
    pred_norm: (A, n, L) or (n, L)."""
    err = (pred_norm - target_norm) * scale
    if len(S):
        err[..., np.asarray(S, dtype=int)] = 0.0
    return np.sqrt((err ** 2).mean(axis=(-1, -2)))


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["bern", "wa"])
    ap.add_argument("--n_vf", type=int, default=3, choices=[3, 4])
    ap.add_argument("--max_cond", type=int, default=2)
    ap.add_argument("--data_path", default=os.path.join(HERE, "data_vf"))
    ap.add_argument("--output_dir", default=os.path.join(HERE, "results_policies"))
    ap.add_argument("--val_frac", type=float, default=0.15, help="fraction of training IDs held out")
    ap.add_argument("--max_comp", type=int, default=200,
                    help="max PLS components tried on validation (>= #features = no cap)")
    ap.add_argument("--latency_patients", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train_rows", type=int, default=0, help="debug: subsample training rows")
    ap.add_argument("--check", action="store_true", help="compare kernel PLS against sklearn and exit")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    scaler = np.load(os.path.join(args.data_path, cfg["scaler_file"]), allow_pickle=True).item()
    scale = scaler.scale_.astype(np.float64)
    mean = scaler.mean_.astype(np.float64)
    out_dir = os.path.join(args.output_dir, f"{args.dataset}_{args.n_vf}vf")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ── data ─────────────────────────────────────────────────────────────────
    t0 = time.time()
    tr_path = os.path.join(args.data_path, cfg["train_files"][f"{args.n_vf}vf"])
    te_path = os.path.join(args.data_path, cfg["test_files"][f"{args.n_vf}vf"])
    df_tr = pd.read_csv(tr_path, low_memory=False)
    if args.max_train_rows:
        df_tr = df_tr.iloc[rng.choice(len(df_tr), args.max_train_rows, replace=False)].reset_index(drop=True)
    df_te = pd.read_csv(te_path)
    prior, dts, tgt, ok = to_arrays(df_tr, scaler, cfg, args.n_vf, args.max_cond)
    ids = df_tr["ID"].astype(str).to_numpy()
    print(f"train {tr_path}: {len(df_tr)} rows, {len(np.unique(ids))} IDs, dropped {(~ok).sum()} non-finite rows "
          f"({time.time() - t0:.0f}s)")
    prior, dts, tgt, ids = prior[ok], dts[ok], tgt[ok], ids[ok]
    Z = features(prior, dts, tgt)
    n_base = prior.shape[1] + dts.shape[1]
    L = tgt.shape[1]

    uid = np.unique(ids)
    val_ids = set(rng.choice(uid, int(round(args.val_frac * len(uid))), replace=False))
    is_val = np.array([i in val_ids for i in ids])
    print(f"order/hyper-parameter split: {(~is_val).sum()} train rows ({len(uid) - len(val_ids)} IDs), "
          f"{is_val.sum()} val rows ({len(val_ids)} IDs)")

    pte, dte, yte, okte = to_arrays(df_te, scaler, cfg, args.n_vf, args.max_cond)
    if not okte.all():
        raise ValueError(f"{(~okte).sum()} test rows contain NaN/inf")
    Zte = features(pte, dte, yte)

    if args.check:
        from sklearn.cross_decomposition import PLSRegression
        sub = rng.choice(len(Z), min(20000, len(Z)), replace=False)
        S = choose_order(args.dataset, cfg)[:7]
        fam = PLSFamily(Moments(Z[sub], tgt[sub]), n_base, 10)
        c, B = fam.fit(S)
        mine = fam.predict(Zte, c, B[9])
        ref = PLSRegression(10, scale=True, tol=1e-14, max_iter=20000).fit(Z[sub][:, c], tgt[sub]).predict(Zte[:, c])
        print("max |kernel PLS - sklearn| (normalised units):", np.abs(mine - ref).max())
        # quadratic-form validation RMSE == direct computation
        vsub = rng.choice(len(Z), 5000, replace=False)
        vm = ValMoments(Z[vsub], tgt[vsub], fam.m)
        q = val_rmse_db(vm, c, B, S, (fam.m.ys * scale) ** 2)
        d = rmse_db(fam.predict(Z[vsub], c, B), tgt[vsub], S, scale)
        print("max |quadratic-form - direct| validation RMSE (dB):", np.abs(q - d).max())
        return

    # ── population order for PLS (greedy, validation RMSE) ──────────────────
    t1 = time.time()
    mom_tr = Moments(Z[~is_val], tgt[~is_val])
    fam_tr = PLSFamily(mom_tr, n_base, args.max_comp)
    vm = ValMoments(Z[is_val], tgt[is_val], mom_tr)
    w_db = (mom_tr.ys * scale) ** 2
    order, val_curve, best_comp = [], [], []
    c, B = fam_tr.fit([])
    r0 = val_rmse_db(vm, c, B, [], w_db)
    val_curve.append(r0.min()); best_comp.append(int(r0.argmin()) + 1)
    for step in range(L):
        best = (np.inf, None, None)
        for cand in range(L):
            if cand in order:
                continue
            S = order + [cand]
            c, B = fam_tr.fit(S)
            r = val_rmse_db(vm, c, B, S, w_db)
            if r.min() < best[0]:
                best = (r.min(), cand, int(r.argmin()) + 1)
        order.append(best[1]); val_curve.append(best[0]); best_comp.append(best[2])
        print(f"[pls-pop] step {step + 1:2d}/{L} -> loc {best[1]:2d}  val RMSE {best[0]:.3f} dB "
              f"(A={best[2]})  {time.time() - t1:.0f}s", flush=True)
    order_secs = time.time() - t1
    pop_order = np.asarray(order, dtype=np.int64)

    # ── components per k for any order (tuned on validation) ────────────────
    def tune(order_):
        comps, curve = [], []
        for k in range(L + 1):
            c, B = fam_tr.fit(order_[:k])
            # plug-in RMSE is 0 for every A once all locations are measured -> tune on raw prediction there
            r = val_rmse_db(vm, c, B, order_[:k] if k < L else [], w_db)
            comps.append(int(r.argmin()) + 1); curve.append(float(r.min()))
        return comps, curve

    from policy_core import growing_pattern_order
    fixed_order = np.asarray(growing_pattern_order(args.dataset, args.data_path), dtype=np.int64)
    orders = {"pls_fixed": fixed_order, "pls_pop": pop_order}
    tuned = {p: tune(list(o)) for p, o in orders.items()}

    # ── final models on all training rows, predict test ─────────────────────
    t2 = time.time()
    fam_all = PLSFamily(Moments(Z, tgt), n_base, args.max_comp)
    moments_secs = time.time() - t2
    N = len(yte)
    target_db = yte * scale + mean
    lat_idx = rng.choice(N, min(args.latency_patients, N), replace=False)
    for p, o in orders.items():
        comps = tuned[p][0]
        pred = np.empty((N, L + 1, L), dtype=np.float32)
        fit_s, pred_s = np.zeros(L + 1), np.zeros(L + 1)
        lat = np.zeros((len(lat_idx), L + 1))
        for k in range(L + 1):
            ts = time.perf_counter()
            c, B = fam_all.fit(list(o[:k]))
            Bk = B[min(comps[k], len(B)) - 1]
            fit_s[k] = time.perf_counter() - ts
            ts = time.perf_counter()
            pred[:, k] = (fam_all.predict(Zte, c, Bk) * scale + mean).astype(np.float32)
            if k:                                             # measured locations carry the measured value
                pred[:, k, o[:k]] = target_db[:, o[:k]]
            pred_s[k] = time.perf_counter() - ts
            for j, i in enumerate(lat_idx):           # single-patient reconstruction latency
                ts = time.perf_counter()
                fam_all.predict(Zte[i:i + 1], c, Bk)
                lat[j, k] = time.perf_counter() - ts
        nan = np.full_like(pred, np.nan)
        offline = moments_secs + fit_s.sum() + (order_secs if p == "pls_pop" else 0.0)
        cfg_out = dict(method="PLS", policy=p, num_mc="—", nfe_per_call="—", L=L,
                       gpu=f"CPU ({os.cpu_count()} cores)", n_components=comps, val_rmse_curve=tuned[p][1],
                       offline_seconds=offline, order_search_seconds=order_secs if p == "pls_pop" else 0.0,
                       n_train_rows=int(len(Z)), n_train_ids=int(len(uid)), val_frac=args.val_frac,
                       max_cond=args.max_cond, seed=args.seed)
        fn = os.path.join(out_dir, f"{p}_shard0of1.npz")
        np.savez(fn, index=np.arange(N), target_db=target_db.astype(np.float32),
                 order=np.tile(o, (N, 1)), mean=pred, std=nan, q05=nan, q50=pred, q95=nan,
                 thr_sampling_s=pred_s[None, :], thr_select_s=np.zeros((1, L + 1)), batch_sizes=np.array([N]),
                 lat_sampling_s=lat, lat_select_s=np.zeros_like(lat), policy_order=o, config=json.dumps(cfg_out))
        print(f"{p}: saved {fn}  | components per k: {comps[:6]}…{comps[-3:]}")

    np.savez(os.path.join(out_dir, "pls_pop_order.npz"), order=pop_order, val_rmse_curve=np.asarray(val_curve),
             best_components=np.asarray(best_comp), seconds=order_secs)
    print(f"PLS population order: {pop_order.tolist()}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
