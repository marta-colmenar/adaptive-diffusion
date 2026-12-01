"""
analyze_policies.py
===================
Metrics, statistics, tables and figures for the acquisition-policy experiment
(outputs of sample_policies_mc.py).

Reconstruction at budget k: MC-mean prediction with the k measured locations
replaced by their measured values (plug-in; disable with --no_plugin).

Per patient and k:  RMSE, MAE, MD error = |mean TD(pred) - mean TD(true)|,
                    sLV error = |SD TD(pred) - SD TD(true)|, each on three
                    location sets: all (plug-in field), measured (raw model
                    prediction at measured locations), unmeasured
                    (reconstructed); 90% interval coverage on unmeasured.
Summaries:  mean over test rows with 95% CI from a cluster bootstrap over
            patient IDs (rows from the same patient are not independent);
            area under the RMSE-vs-k curve (AUC, mean over k=1..L; SORS has no k=0);
            paired Wilcoxon signed-rank vs the fixed pattern on per-patient
            means, Holm-corrected.
Strata:     disease stage from the target visit's device MD, using the
            stage functions from compute_metrics_ablation.py.
Pointwise:  per-location MAE / RMSE maps at selected k, mean acquisition rank.
Cost:       per-decision latency (batch 1), model calls and NFEs for
            deployment, batched throughput, offline cost of population orders.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

from train_sequential_observed import DATASETS, load_xy_coords

HERE = os.path.dirname(os.path.abspath(__file__))


# ── stage classification (copied from compute_metrics_ablation.py, which runs
#    its analysis at import time and therefore cannot be imported) ─────────────
def classify_stage_wa(md):
    """Classify Washington dataset by mean deviation (MD) stage."""
    if md >= 0:
        return 0
    elif md < 0 and md >= -5:
        return 1
    elif md < -5 and md >= -12:
        return 2
    elif md < -12 and md >= -20:
        return 3
    elif md < -20:
        return 4


def classify_stage_bern(md):
    """Classify Bern dataset by mean deviation (MD) stage."""
    if md <= -0.8:
        return 0
    elif md > -0.8 and md <= 4.4:
        return 1
    elif md > 4.4 and md <= 9.5:
        return 2
    elif md > 9.5 and md <= 15.3:
        return 3
    elif md > 15.3 and md <= 23.1:
        return 4
    else:
        return 4


STAGE_FN = {"wa": classify_stage_wa, "bern": classify_stage_bern}


# ── policy styling: hue = criterion, dash = population vs patient ────────────
C_VAR, C_ENT, C_RMSE = "#2a78d6", "#eb6834", "#1baf7a"     # validated slots 1-3
C_RANDOM, C_FIXED = "#9a9993", "#2b2b29"
C_PLS = "#6250d6"                                         # slot 7 (violet); linear baselines carry markers
POLICY_ORDER = ["random", "fixed", "pop_variance", "pop_entropy", "pop_rmse",
                "patient_variance", "patient_entropy", "sors_growing", "sors_pop"]
PLS_POLICIES = {"sors_growing", "sors_pop", "pls_fixed", "pls_pop"}   # deterministic linear baselines


def policy_style(p, dataset):
    fixed_name = "G pattern" if dataset == "bern" else "24-2"
    return {
        "random":           ("Random",                    C_RANDOM, (0, (1, 1.5))),
        "fixed":            (f"Growing pattern ({fixed_name})", C_FIXED, "-"),
        "pop_variance":     ("Population · variance",     C_VAR,    (0, (5, 2))),
        "pop_entropy":      ("Population · entropy",      C_ENT,    (0, (5, 2))),
        "pop_rmse":         ("Population · RMSE",         C_RMSE,   (0, (5, 2))),
        "patient_variance": ("Patient · variance",        C_VAR,    "-"),
        "patient_entropy":  ("Patient · entropy",         C_ENT,    "-"),
        "sors_growing":     (f"SORS · growing pattern ({fixed_name})", C_PLS, "-"),
        "sors_pop":         ("SORS · learned order",      C_PLS,    (0, (5, 2))),
        "pls_fixed":        (f"PLS+prior · growing pattern ({fixed_name})", C_PLS, "-."),
        "pls_pop":          ("PLS+prior · learned order", C_PLS,    (0, (1, 1))),
    }[p]


def policy_marker(p):
    return "o" if p in PLS_POLICIES else None


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "lines.linewidth": 1.4, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ee", "#2a78d6", "#0d3b73"])

METRICS = [("rmse", "RMSE (dB)"), ("mae", "MAE (dB)"),
           ("md_err", "MD absolute error (dB)"), ("slv_err", "sLV absolute error (dB)")]


# ─────────────────────────────────────────────────────────────────────────────
def load_policy(run_dir, policy):
    files = sorted(glob.glob(os.path.join(run_dir, f"{policy}_shard*of*.npz")))
    if not files:
        return None
    parts = [dict(np.load(f, allow_pickle=False)) for f in files]
    n_sh = {int(f.split("of")[-1].split(".")[0]) for f in files}
    if len(n_sh) != 1 or len(files) != n_sh.pop():
        print(f"[skip] {policy}: incomplete or mixed shard sets: {files}")
        return None
    cat = lambda k: np.concatenate([p[k] for p in parts])
    idx = cat("index")
    srt = np.argsort(idx)
    d = {k: cat(k)[srt] for k in ("index", "target_db", "order", "mean", "q05", "q95", "std")}
    d["lat_sampling_s"] = np.concatenate([p["lat_sampling_s"] for p in parts if p["lat_sampling_s"].size] or [np.zeros((0, 1))])
    d["lat_select_s"] = np.concatenate([p["lat_select_s"] for p in parts if p["lat_select_s"].size] or [np.zeros((0, 1))])
    thr = [(p["thr_sampling_s"].sum() + p["thr_select_s"].sum(), p["batch_sizes"].sum()) for p in parts]
    d["thr_s_per_patient"] = sum(t for t, _ in thr) / sum(n for _, n in thr)
    d["config"] = json.loads(str(parts[0]["config"]))
    d["policy_order"] = parts[0]["policy_order"]
    return d


SUBSETS = [("all", "All locations"), ("measured", "Measured locations"),
           ("unmeasured", "Unmeasured (reconstructed) locations")]


def masked_metrics(est, t, mask):
    """RMSE, MAE, MD error, sLV error over the locations selected by mask (N, K+1, L).
    MD / sLV are the mean / SD of TD over those locations. NaN where the set is empty
    (sLV needs >= 2 locations)."""
    w = mask.astype(np.float64)
    tt = np.broadcast_to(t[:, None, :], est.shape)
    cnt = w.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = est - tt
        mp, mt = (w * est).sum(-1) / cnt, (w * tt).sum(-1) / cnt
        vp = (w * (est - mp[..., None]) ** 2).sum(-1) / (cnt - 1)
        vt = (w * (tt - mt[..., None]) ** 2).sum(-1) / (cnt - 1)
        out = dict(rmse=np.sqrt((w * e ** 2).sum(-1) / cnt), mae=(w * np.abs(e)).sum(-1) / cnt,
                   md_err=np.abs(mp - mt), slv_err=np.abs(np.sqrt(vp) - np.sqrt(vt)))
    out["slv_err"][cnt < 2] = np.nan
    for v in out.values():
        v[cnt == 0] = np.nan
    return out


def per_patient_metrics(d, plugin=True):
    """
    all        – full field; measured locations carry the measured value (plug-in)
    measured   – model prediction at the measured locations (raw MC mean; how well
                 the model reproduces what it was conditioned on)
    unmeasured – model prediction at the unmeasured (reconstructed) locations
    """
    t = d["target_db"]                       # (N, L)
    m = d["mean"]                            # (N, K+1, L)
    N, K1, L = m.shape
    rank = np.empty_like(d["order"])
    rank[np.arange(N)[:, None], d["order"]] = np.arange(L)[None, :]
    observed = rank[:, None, :] < np.arange(K1)[None, :, None]      # (N, K+1, L)
    est = np.where(observed, t[:, None, :], m) if plugin else m
    out = {}
    for name, e, msk in (("all", est, np.ones_like(observed)), ("measured", m, observed),
                         ("unmeasured", m, ~observed)):
        for mk, v in masked_metrics(e, t, msk).items():
            out[f"{mk}_{name}"] = v
        # curve area over k >= 1 for every method (SORS is undefined at k = 0);
        # unmeasured stops at k = L-1, where no unmeasured location is left
        out[f"auc_rmse_{name}"] = np.nanmean(out[f"rmse_{name}"][:, 1:] if name != "unmeasured"
                                             else out[f"rmse_{name}"][:, 1:-1], axis=1)
    un = ~observed
    with np.errstate(invalid="ignore", divide="ignore"):
        cnt = un.sum(-1)
        inside = (t[:, None, :] >= d["q05"]) & (t[:, None, :] <= d["q95"])
        out["coverage90_unmeasured"] = np.where(un, inside, 0).sum(-1) / cnt
        out["pred_sd_unmeasured"] = np.where(un, d["std"], 0).sum(-1) / cnt
        if np.isnan(d["q05"]).all():          # deterministic reconstruction (PLS): no intervals
            out["coverage90_unmeasured"][:] = np.nan
            out["pred_sd_unmeasured"][:] = np.nan
    return out, est, rank, observed


class ClusterBootstrap:
    """Mean over rows with CIs from resampling patient IDs."""

    def __init__(self, ids, n_boot=2000, seed=0):
        self.uid, self.inv = np.unique(ids, return_inverse=True)
        self.cnt = np.bincount(self.inv).astype(float)
        rng = np.random.default_rng(seed)
        G = len(self.uid)
        self.W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)]).astype(float)

    def _sums(self, x, mask):
        m = mask.reshape((-1,) + (1,) * (x.ndim - 1))
        valid = (~np.isnan(x)) & m
        G = len(self.uid)
        S = np.zeros((G,) + x.shape[1:])
        C = np.zeros((G,) + x.shape[1:])
        np.add.at(S, self.inv, np.where(valid, x, 0.0))
        np.add.at(C, self.inv, valid.astype(float))
        return S, C

    def __call__(self, x, mask=None):
        """x: (N,) or (N,K), NaN = not defined for that row. Returns mean, lo, hi."""
        mask = np.ones(len(x), bool) if mask is None else mask
        S, C = self._sums(x, mask)
        G = len(self.uid)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = S.sum(0) / C.sum(0)
            bs = (self.W @ S.reshape(G, -1)) / (self.W @ C.reshape(G, -1))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0) if bs.size else (bs, bs)
        return mean, np.reshape(lo, np.shape(mean)), np.reshape(hi, np.shape(mean))

    def per_patient(self, x):
        S, C = self._sums(x, np.ones(len(x), bool))
        with np.errstate(invalid="ignore", divide="ignore"):
            return S / C


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def fmt_ci(m, lo, hi, nd=2):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def save_table(df, path, caption=""):
    df.to_csv(path + ".csv", index=False)
    with open(path + ".tex", "w") as f:
        f.write(df.to_latex(index=False, escape=True, caption=caption or None))


def legend_handles(policies, dataset):
    return [Line2D([], [], color=policy_style(p, dataset)[1], ls=policy_style(p, dataset)[2],
                   marker=policy_marker(p), ms=3.5, mfc="white",
                   lw=1.6, label=policy_style(p, dataset)[0]) for p in policies]


def vf_map(ax, x, y, vals, cmap, vmin, vmax):
    """Visual-field map: one square per test location, side = 0.85 x nearest-neighbour spacing."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    xy = np.c_[x, y]
    dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) + np.eye(len(x)) * 1e9
    side = 0.85 * dist.min(1)
    pc = PatchCollection([Rectangle((xi - s / 2, yi - s / 2), s, s) for xi, yi, s in zip(x, y, side)],
                         cmap=cmap, edgecolor="#c9c8c2", linewidth=0.3)
    pc.set_array(np.asarray(vals))
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    pad = side.max()
    ax.set_xlim(x.min() - pad, x.max() + pad); ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return pc


def save_fig(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["bern", "wa"])
    ap.add_argument("--n_vf", type=int, default=3)
    ap.add_argument("--results_dir", default=os.path.join(HERE, "results_policies"))
    ap.add_argument("--data_path", default=os.path.join(HERE, "data_vf"))
    ap.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 15, 20, 30])
    ap.add_argument("--pointwise_ks", type=int, nargs="+", default=[0, 5, 10, 20])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--no_plugin", action="store_true")
    args = ap.parse_args()

    run_dir = os.path.join(args.results_dir, f"{args.dataset}_{args.n_vf}vf")
    out = os.path.join(run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    cfg = DATASETS[args.dataset]
    df = pd.read_csv(os.path.join(args.data_path, cfg["test_files"][f"{args.n_vf}vf"]))

    data = {}
    for p in POLICY_ORDER:
        d = load_policy(run_dir, p)
        if d is None:
            print(f"[skip] {p}: no outputs")
            continue
        data[p] = d
    if not data:
        raise SystemExit(f"No policy outputs in {run_dir}")
    pols = list(data)
    ref = data[pols[0]]
    for p in pols[1:]:
        assert np.array_equal(data[p]["index"], ref["index"]), f"{p}: different test rows"
        assert np.allclose(data[p]["target_db"], ref["target_db"], atol=1e-3), f"{p}: target mismatch"
    rows = ref["index"]
    dfr = df.iloc[rows].reset_index(drop=True)
    ids = dfr["ID"].to_numpy() if "ID" in dfr else np.arange(len(rows))
    md_col = f"MD_{args.n_vf - 1}"
    stage = dfr[md_col].apply(STAGE_FN[args.dataset]).astype(int).to_numpy()
    N, K1, L = ref["mean"].shape
    ks = np.arange(K1)
    boot = ClusterBootstrap(ids, args.n_boot)
    print(f"{len(pols)} policies, N={N} rows from {len(boot.uid)} patients, L={L}; stage from {md_col}: "
          f"{dict(zip(*np.unique(stage, return_counts=True)))}")

    M, EST, RANK, OBS = {}, {}, {}, {}
    for p in pols:
        M[p], EST[p], RANK[p], OBS[p] = per_patient_metrics(data[p], plugin=not args.no_plugin)
    stages = np.unique(stage)
    budgets = [b for b in args.budgets if b < K1]
    curve_keys = [f"{mk}_{ss}" for ss, _ in SUBSETS for mk, _ in METRICS] + \
                 ["coverage90_unmeasured", "pred_sd_unmeasured"]

    # ── per-k curves (long table) ────────────────────────────────────────────
    recs = []
    curves = {}
    for p in pols:
        for key in curve_keys:
            mk, ss = key.rsplit("_", 1)
            for s_ in ["all"] + list(stages):
                mask = np.ones(N, bool) if s_ == "all" else stage == s_
                mu, lo, hi = boot(M[p][key], mask)
                curves[(p, key, s_)] = (mu, lo, hi)
                recs += [dict(policy=p, location_set=ss, metric=mk, stage=s_ if s_ == "all" else int(s_),
                              n_rows=int(mask.sum()), k=k, mean=mu[k], ci_lo=lo[k], ci_hi=hi[k]) for k in ks]
    pd.DataFrame(recs).to_csv(os.path.join(out, "per_k_metrics_long.csv"), index=False)

    # ── tables: policy x location set, metrics at budgets + AUC ──────────────
    def table_rows(mask, extra):
        rows = []
        for ss, ss_lab in SUBSETS:
            for p in pols:
                row = dict(extra, **{"Locations": ss_lab.split(" (")[0], "Policy": policy_style(p, args.dataset)[0]})
                for mk, _ in METRICS:
                    for b in budgets:
                        mu, lo, hi = boot(M[p][f"{mk}_{ss}"][:, b], mask)
                        row[f"{mk.upper()}@{b}"] = fmt_ci(mu, lo, hi)
                mu, lo, hi = boot(M[p][f"auc_rmse_{ss}"], mask)
                row["RMSE AUC"] = fmt_ci(mu, lo, hi)
                rows.append(row)
        return rows

    tab = table_rows(np.ones(N, bool), {})
    save_table(pd.DataFrame(tab), os.path.join(out, "table_main"),
               "Reconstruction error (dB) at measurement budgets k on all, measured and unmeasured "
               "locations; mean [95% cluster-bootstrap CI].")
    sev = []
    for s_ in stages:
        sev += table_rows(stage == s_, {"Stage": int(s_), "n": int((stage == s_).sum())})
    save_table(pd.DataFrame(sev), os.path.join(out, "table_severity"),
               f"Reconstruction error by disease stage ({md_col}) and location set.")

    # ── paired statistics vs fixed pattern ───────────────────────────────────
    base = "fixed" if "fixed" in pols else pols[0]
    st = []
    for ss, _ in SUBSETS:
        for mk in ["auc_rmse"] + [f"rmse@{b}" for b in budgets]:
            if mk == "auc_rmse":
                get = lambda p, ss=ss: M[p][f"auc_rmse_{ss}"]
            else:
                get = lambda p, b=int(mk.split("@")[1]), ss=ss: M[p][f"rmse_{ss}"][:, b]
            bp = boot.per_patient(get(base))
            for p in pols:
                if p == base:
                    continue
                mu, lo, hi = boot(get(p) - get(base))
                pp = boot.per_patient(get(p))
                ok = ~(np.isnan(pp) | np.isnan(bp))
                pval = wilcoxon(pp[ok], bp[ok]).pvalue if np.any(pp[ok] != bp[ok]) else 1.0
                st.append(dict(location_set=ss, metric=mk, comparison=f"{p} - {base}", mean_diff_db=mu,
                               ci_lo=lo, ci_hi=hi, n_patients=int(ok.sum()), wilcoxon_p=pval))
    st = pd.DataFrame(st)
    st["p_holm"] = st.groupby(["location_set", "metric"])["wilcoxon_p"].transform(lambda v: holm(v.to_numpy()))
    st.to_csv(os.path.join(out, "table_stats_vs_fixed.csv"), index=False)

    # ── computational cost ───────────────────────────────────────────────────
    cost = []
    for p in pols:
        d, c = data[p], data[p]["config"]
        kind = "patient" if p.startswith("patient") else ("population" if p.startswith("pop") else p)
        lat = d["lat_sampling_s"][:, :L] + d["lat_select_s"][:, :L] if d["lat_sampling_s"].size else None
        rec_ms = 1e3 * np.median(d["lat_sampling_s"]) if d["lat_sampling_s"].size else np.nan
        row = dict(Method=c.get("method", "Diffusion"), Policy=policy_style(p, args.dataset)[0],
                   **{"MC draws": c["num_mc"], "NFE per model call": c["nfe_per_call"],
                      "Model calls per exam (deployment)": L if kind == "patient" else 1,
                      "Online decision latency (ms, bs=1, median [IQR])":
                          (f"{1e3*np.median(lat):.0f} [{1e3*np.percentile(lat,25):.0f}, {1e3*np.percentile(lat,75):.0f}]"
                           if kind == "patient" and lat is not None else "0 (look-up)"),
                      "Reconstruction call (ms, bs=1)": f"{rec_ms:.3g}" if np.isfinite(rec_ms) else "n/a",
                      "Batched compute time, all k (s/patient)": f"{d['thr_s_per_patient']:.3g}",
                      "Device": c.get("gpu", "")})
        if kind == "population":
            po = os.path.join(run_dir, f"pop_order_{p.split('_', 1)[1]}.npz")
            if os.path.exists(po):
                z = np.load(po)
                row["Offline cost (GPU h)"] = f"{float(z['seconds'])/3600:.2f}"
                row["Offline NFE"] = f"{float(z['nfe']):.2e}"
        if "offline_seconds" in c:             # linear baselines: fitting (+ order search)
            row["Offline cost (CPU h)"] = f"{c['offline_seconds']/3600:.3f}"
        cost.append(row)
    save_table(pd.DataFrame(cost), os.path.join(out, "table_cost"), "Computational cost per policy.")

    # ── figures ──────────────────────────────────────────────────────────────
    handles = legend_handles(pols, args.dataset)

    def draw(ax, p, mk, s="all"):
        lab, col, ls = policy_style(p, args.dataset)
        mu, lo, hi = curves[(p, mk, s)]
        ax.fill_between(ks, lo, hi, color=col, alpha=0.08, lw=0)
        ax.plot(ks, mu, color=col, ls=ls, marker=policy_marker(p), ms=3, mfc="white", markevery=6)

    fig, axes = plt.subplots(3, 4, figsize=(9.5, 6.6), sharex=True, sharey="col")   # same y-scale per metric
    for i, (ss, ss_lab) in enumerate(SUBSETS):
        for j, (mk, lab) in enumerate(METRICS):
            ax = axes[i, j]
            for p in pols:
                draw(ax, p, f"{mk}_{ss}")
            ax.grid(True, axis="y"); ax.set_xlim(0, L)
            if i == 0:
                ax.set_title(lab)
            if j == 0:
                ax.set_ylabel(f"{ss_lab.split(' (')[0]}\n(dB)")
            if i == 2:
                ax.set_xlabel("Measured locations k")
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    save_fig(fig, out, "fig_per_k")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    unc_pols = [p for p in pols if p not in PLS_POLICIES]      # linear baselines: no predictive distribution
    for p in unc_pols:
        draw(axes[0], p, "pred_sd_unmeasured")
        draw(axes[1], p, "coverage90_unmeasured")
    axes[0].set_ylabel("Mean predictive SD,\nunmeasured (dB)")
    axes[1].set_ylabel("90% interval coverage,\nunmeasured")
    axes[1].axhline(0.9, color="#52514e", lw=0.8, ls=":")
    for ax in axes:
        ax.set_xlabel("Measured locations k"); ax.grid(True, axis="y"); ax.set_xlim(0, L - 1)
    fig.legend(handles=legend_handles(unc_pols, args.dataset), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    save_fig(fig, out, "fig_uncertainty_calibration")

    for mk, lab in METRICS:
        fig, axes = plt.subplots(3, len(stages), figsize=(1.75 * len(stages) + 0.8, 6.2), sharex=True, sharey=True,
                                 squeeze=False)
        for i, (ss, ss_lab) in enumerate(SUBSETS):
            for j, s_ in enumerate(stages):
                ax = axes[i, j]
                for p in pols:
                    draw(ax, p, f"{mk}_{ss}", s_)
                ax.grid(True, axis="y"); ax.set_xlim(0, L)
                if i == 0:
                    ax.set_title(f"Stage {s_} (n={(stage == s_).sum()})")
                if i == 2:
                    ax.set_xlabel("k")
                if j == 0:
                    ax.set_ylabel(f"{ss_lab.split(' (')[0]}\n{lab}")
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.11))
        fig.tight_layout()
        save_fig(fig, out, f"fig_severity_{mk}")

    # pointwise maps: per location, error over all / measured / unmeasured patients at budget k
    x, y = load_xy_coords(args.dataset, args.data_path, cfg)
    pks = [k for k in args.pointwise_ks if k < K1]
    pw = {}
    pw_rows = []
    for p in pols:
        e_all = EST[p] - data[p]["target_db"][:, None, :]
        e_raw = data[p]["mean"] - data[p]["target_db"][:, None, :]
        for k in pks:
            obs = OBS[p][:, k]
            with np.errstate(invalid="ignore", divide="ignore"):
                sets = {"all": (e_all[:, k], np.ones_like(obs)), "measured": (e_raw[:, k], obs),
                        "unmeasured": (e_raw[:, k], ~obs)}
                stats = {}
                for ss, (e, msk) in sets.items():
                    n = msk.sum(0)
                    stats[ss] = (np.where(msk, np.abs(e), 0).sum(0) / n,
                                 np.sqrt(np.where(msk, e ** 2, 0).sum(0) / n), n)
                    pw[(p, k, ss)] = stats[ss][0]
            pw_rows += [dict(policy=p, k=k, location=j, x=x[j], y=y[j],
                             **{f"{m}_{ss}": stats[ss][i][j] for ss in sets for i, m in enumerate(["mae", "rmse", "n"])},
                             mean_acq_rank=RANK[p][:, j].mean() + 1) for j in range(L)]
    pd.DataFrame(pw_rows).to_csv(os.path.join(out, "pointwise_metrics.csv"), index=False)
    vmax = np.nanpercentile(np.concatenate([v for v in pw.values()]), 99)
    cmap = SEQ_CMAP.copy(); cmap.set_bad("#ffffff", 0.0)
    for ss, ss_lab in SUBSETS:
        kk = [k for k in pks if not (ss == "measured" and k == 0) and not (ss == "unmeasured" and k == L)]
        fig, axes = plt.subplots(len(pols), len(kk), figsize=(1.45 * len(kk) + 0.8, 1.45 * len(pols)), squeeze=False)
        for i, p in enumerate(pols):
            for j, k in enumerate(kk):
                ax = axes[i, j]
                sc = vf_map(ax, x, y, np.ma.masked_invalid(pw[(p, k, ss)]), cmap, 0, vmax)
                if i == 0:
                    ax.set_title(f"k = {k}")
                if j == 0:
                    ax.set_ylabel(policy_style(p, args.dataset)[0], fontsize=6.5)
        cb = fig.colorbar(sc, ax=axes, shrink=0.5, pad=0.02)
        cb.set_label(f"Pointwise MAE (dB), {ss_lab.lower()}")
        save_fig(fig, out, f"fig_pointwise_mae_{ss}")

    ncol = min(4, len(pols)); nrow = int(np.ceil(len(pols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.75 * ncol + 0.8, 1.9 * nrow), squeeze=False)
    for ax in axes.flat[len(pols):]:
        ax.set_visible(False)
    for ax, p in zip(axes.flat, pols):
        sc = vf_map(ax, x, y, RANK[p].mean(0) + 1, SEQ_CMAP.reversed(), 1, L)
        ax.set_title(policy_style(p, args.dataset)[0], fontsize=6.5)
    cb = fig.colorbar(sc, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label("Mean acquisition rank")
    cb.set_ticks([1, 20, 40, L]); cb.ax.invert_yaxis()
    save_fig(fig, out, "fig_acquisition_rank")

    # cost vs accuracy
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for p in pols:
        d = data[p]
        lab, col, ls = policy_style(p, args.dataset)
        mu, lo, hi = boot(M[p]["auc_rmse_all"])
        xs = d["thr_s_per_patient"]
        mk_ = "D" if p in PLS_POLICIES else ("o" if p.startswith("patient") else "s")
        ax.errorbar(xs, mu, yerr=[[mu - lo], [hi - mu]], color=col, marker=mk_,
                    mfc=col if not ("pop" in p) else "white", ms=6, lw=1, capsize=2)
        ax.annotate(lab, (xs, mu), xytext=(5, 2), textcoords="offset points", fontsize=6, color="#52514e")
    ax.set_xscale("log")
    ax.set_xlabel("Compute time for all k, batched (s / patient)\n(diffusion: GPU, SORS: CPU)")
    ax.set_ylabel("RMSE AUC, all locations (dB)")
    ax.grid(True, which="both", axis="both")
    fig.tight_layout()
    save_fig(fig, out, "fig_cost_accuracy")

    # console summary
    print(pd.DataFrame(tab)[["Locations", "Policy"] + [f"RMSE@{b}" for b in budgets] + ["RMSE AUC"]].to_string(index=False))
    print(pd.DataFrame(cost)[["Method", "Policy", "Online decision latency (ms, bs=1, median [IQR])",
                              "Reconstruction call (ms, bs=1)",
                              "Batched compute time, all k (s/patient)"]].to_string(index=False))
    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    main()
