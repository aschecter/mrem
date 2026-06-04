"""
Section 4 diagnostics: cluster bootstrap + MREM pilot.

Loads the cached choice_df from section4_outputs/ and produces:
  1. Cluster bootstrap by actor, separately for human-only and bot-only,
     using only the three legitimately identified predictors. Reports
     bootstrap mean, SD, and 95% percentile CI per coefficient and per
     group; saves a comparative density plot.
  2. Choice-only MREM pilot at K = 1, 2, 3, 4 on the same predictors.
     Reports BIC, posterior class assignments by bot/human label, and
     class-conditional coefficients.

Outputs:
  - section4_outputs/bootstrap_summary.csv
  - section4_outputs/bootstrap_dispersion.pdf / .png
  - section4_outputs/mrem_pilot_summary.csv
  - section4_outputs/mrem_class_by_label.csv
  - section4_outputs/mrem_pilot_classes.pdf / .png
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc

OUT_DIR = "section4_outputs"
SEED = 42
RIDGE = 1e-4
B_BOOT = 100               # bootstrap replicates per group
N_STARTS = 4               # MREM multi-start
MAX_EM_ITER = 80
EM_TOL = 1e-5
INIT_NOISE_SD = 0.25

# Three legitimately identified predictors only
LEGIT_PREDICTORS = [
    "actor_prior_on_target",
    "others_recent_on_target",
    "target_age_days",
]


# ---------------------------------------------------------------------
# Standardize and build CondLogit
# ---------------------------------------------------------------------

def fit_pooled_standardizer(choice_df, names):
    means = {n: float(choice_df[n].mean()) for n in names}
    sds = {n: max(float(choice_df[n].std()), 1e-12) for n in names}
    return means, sds


def standardize(choice_df, names, means, sds):
    X = np.zeros((len(choice_df), len(names)), dtype=float)
    for j, n in enumerate(names):
        X[:, j] = (choice_df[n].values - means[n]) / sds[n]
    return X


def build_clogit_with_X(choice_df, X, predictor_names):
    df = choice_df.copy().reset_index(drop=True)
    df["g"] = pd.Categorical(df["event_id"], ordered=True).codes
    sort_idx = np.argsort(df["g"].values, kind="mergesort")
    df = df.iloc[sort_idx].reset_index(drop=True)
    X = X[sort_idx]

    g = df["g"].values
    chosen = df["chosen"].values
    offsets = mc.group_offsets(g)
    n_groups = len(offsets) - 1
    chosen_idx = np.zeros(n_groups, dtype=int)
    for gi in range(n_groups):
        s, e = offsets[gi], offsets[gi+1]
        local = np.where(chosen[s:e] == 1)[0]
        chosen_idx[gi] = s + local[0]
    actors = sorted(df["contributor"].unique())
    actor_to_idx = {a: i for i, a in enumerate(actors)}
    df["dev_idx"] = df["contributor"].map(actor_to_idx).astype(int)
    chosen_actors = df["dev_idx"].values
    group_dev = chosen_actors[chosen_idx]
    cd = mc.CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx,
        group_dev=group_dev,
        n_groups=n_groups, n_predictors=X.shape[1], n_devs=len(actors),
        predictor_names=predictor_names,
    )
    # Also retain dev label per actor for diagnostic
    actor_label = df.drop_duplicates("dev_idx").sort_values("dev_idx")["label"].values
    return cd, actors, actor_label


def fit_clogit_weighted(cd, group_weights, beta_init=None, ridge=RIDGE):
    if beta_init is None:
        beta_init = np.zeros(cd.P)
    res = so.minimize(
        mc.cond_logit_neg_loglik_weighted,
        beta_init,
        args=(cd.X, cd.offsets, cd.chosen_idx, group_weights, ridge),
        jac=mc.cond_logit_grad_weighted,
        method='L-BFGS-B',
        options=dict(maxiter=300, ftol=1e-9, gtol=1e-7),
    )
    return res.x, float(-res.fun)


# ---------------------------------------------------------------------
# Cluster bootstrap by actor
# ---------------------------------------------------------------------

def cluster_bootstrap(cd, label, B=B_BOOT, seed=SEED):
    """Resample actors with replacement; refit using actor multiplicities as
    per-group weights. Returns array (B, P) of bootstrap coefficients.
    """
    rng = np.random.default_rng(seed)
    D = cd.D
    G = cd.G
    out = np.zeros((B, cd.P))
    print(f"  [{label}] cluster-bootstrapping {B} reps over {D} actors ...", flush=True)
    t0 = time.time()
    for b in range(B):
        # resample actor indices with replacement
        sampled = rng.integers(0, D, size=D)
        # actor multiplicity vector
        actor_mult = np.bincount(sampled, minlength=D).astype(float)
        # group weight = multiplicity of that group's actor
        group_weights = actor_mult[cd.group_dev]
        beta_b, _ = fit_clogit_weighted(cd, group_weights)
        out[b] = beta_b
        if b and (b + 1) % 25 == 0:
            print(f"    [{label}] {b+1}/{B} ({time.time()-t0:.1f}s)", flush=True)
    return out


def summarize_bootstrap(boot_arr, predictor_names, label):
    rows = []
    for j, n in enumerate(predictor_names):
        x = boot_arr[:, j]
        rows.append(dict(
            label=label,
            predictor=n,
            mean=float(x.mean()),
            sd=float(x.std(ddof=1)),
            ci_lo=float(np.quantile(x, 0.025)),
            ci_hi=float(np.quantile(x, 0.975)),
            range_iqr=float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Choice-only MREM
# ---------------------------------------------------------------------

def actor_log_lik(cd, beta_k):
    """Per-actor log-lik under coefficients beta_k (sum over actor's groups)."""
    ll_g = mc.cond_logit_loglik_per_group(beta_k, cd.X, cd.offsets, cd.chosen_idx)
    ll_d = np.bincount(cd.group_dev, weights=ll_g, minlength=cd.D)
    return ll_d


def e_step_choice(cd, betas, pi):
    K = betas.shape[1]
    ll_dev = np.zeros((cd.D, K))
    for k in range(K):
        ll_dev[:, k] = actor_log_lik(cd, betas[:, k])
    log_post = ll_dev + np.log(np.maximum(pi, 1e-12))[None, :]
    row_max = log_post.max(axis=1, keepdims=True)
    exp_log = np.exp(log_post - row_max)
    row_sum = exp_log.sum(axis=1, keepdims=True)
    resp = exp_log / row_sum
    obs_ll = float(np.sum(np.log(row_sum) + row_max))
    return resp, ll_dev, obs_ll


def m_step_choice(cd, resp, betas_cur, ridge=RIDGE):
    D, K = resp.shape
    pi_new = resp.mean(axis=0)
    betas_new = np.zeros_like(betas_cur)
    for k in range(K):
        group_weights = resp[cd.group_dev, k]
        betas_new[:, k], _ = fit_clogit_weighted(cd, group_weights, beta_init=betas_cur[:, k], ridge=ridge)
    return pi_new, betas_new


def run_em_choice(cd, K, pooled_beta, max_iter=MAX_EM_ITER, tol=EM_TOL,
                   init_noise_sd=INIT_NOISE_SD, seed=0, verbose=True, ridge=RIDGE):
    rng = np.random.default_rng(seed)
    if K == 1:
        beta = pooled_beta.reshape(-1, 1)
        pi = np.array([1.0])
        resp, ll_dev, obs_ll = e_step_choice(cd, beta, pi)
        return dict(K=1, pi=pi, betas=beta, resp=resp, ll_dev=ll_dev,
                    obs_loglik=obs_ll, n_iter=0, trace=[obs_ll])
    P = pooled_beta.shape[0]
    betas = pooled_beta[:, None] + rng.normal(0, init_noise_sd, size=(P, K))
    pi = np.ones(K) / K
    trace = []
    prev_ll = -np.inf
    for it in range(max_iter):
        resp, ll_dev, obs_ll = e_step_choice(cd, betas, pi)
        trace.append(obs_ll)
        if verbose and (it % 5 == 0 or it < 3):
            print(f"      iter {it:3d}  logLik = {obs_ll:.3f}", flush=True)
        if it > 0 and abs(obs_ll - prev_ll) < tol * max(1, abs(prev_ll)):
            break
        prev_ll = obs_ll
        pi, betas = m_step_choice(cd, resp, betas, ridge=ridge)
    resp, ll_dev, obs_ll = e_step_choice(cd, betas, pi)
    trace.append(obs_ll)
    return dict(K=K, pi=pi, betas=betas, resp=resp, ll_dev=ll_dev,
                obs_loglik=obs_ll, n_iter=it+1, trace=trace)


def run_em_multistart_choice(cd, K, pooled_beta, n_starts=N_STARTS, seed=SEED, **kw):
    if K == 1:
        return run_em_choice(cd, K, pooled_beta, seed=seed, **kw)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=n_starts)
    best = None
    for s in range(n_starts):
        print(f"    K={K}  start {s+1}/{n_starts} (seed={seeds[s]})", flush=True)
        fit = run_em_choice(cd, K, pooled_beta, seed=int(seeds[s]), **kw)
        print(f"    K={K}  start {s+1} -> obs_loglik = {fit['obs_loglik']:.3f}", flush=True)
        if best is None or fit['obs_loglik'] > best['obs_loglik']:
            best = fit
            best['best_start'] = s
    return best


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    cache = f"{OUT_DIR}/choice_df.pkl"
    print(f"Loading {cache} ...", flush=True)
    choice_df = pd.read_pickle(cache)
    print(f"  rows: {len(choice_df):,} ; events: {choice_df.event_id.nunique():,}", flush=True)

    # Standardize against pooled
    means, sds = fit_pooled_standardizer(choice_df, LEGIT_PREDICTORS)
    print("Pooled standardization stats:", flush=True)
    for n in LEGIT_PREDICTORS:
        print(f"  {n:30s} mean={means[n]:.4f}  sd={sds[n]:.4f}", flush=True)

    # ----- Bootstrap diagnostic -----
    print("\n[1] Cluster bootstrap by actor (B = {})".format(B_BOOT), flush=True)
    boot_results = {}
    for label in ("human", "bot"):
        sub = choice_df[choice_df.label == label].copy()
        Xs = standardize(sub, LEGIT_PREDICTORS, means, sds)
        cd_sub, actors, _ = build_clogit_with_X(sub, Xs, LEGIT_PREDICTORS)
        # point fit
        beta_pt, ll_pt = fit_clogit_weighted(cd_sub, np.ones(cd_sub.G))
        print(f"  [{label}] point fit: " + ", ".join(
            f"{n}={b:+.3f}" for n, b in zip(LEGIT_PREDICTORS, beta_pt)), flush=True)
        boot_arr = cluster_bootstrap(cd_sub, label, B=B_BOOT, seed=SEED + (0 if label=='human' else 1))
        boot_results[label] = (beta_pt, boot_arr)
    boot_summary = pd.concat([
        summarize_bootstrap(boot_results['human'][1], LEGIT_PREDICTORS, "human"),
        summarize_bootstrap(boot_results['bot'][1], LEGIT_PREDICTORS, "bot"),
    ], ignore_index=True)
    print("\nBootstrap summary:", flush=True)
    print(boot_summary.to_string(index=False), flush=True)
    boot_summary.to_csv(f"{OUT_DIR}/bootstrap_summary.csv", index=False)

    # SD ratio
    print("\nBootstrap SD ratio (bot / human):", flush=True)
    for j, n in enumerate(LEGIT_PREDICTORS):
        sd_h = boot_results['human'][1][:, j].std(ddof=1)
        sd_b = boot_results['bot'][1][:, j].std(ddof=1)
        print(f"  {n:30s}  bot SD = {sd_b:.4f}  ;  human SD = {sd_h:.4f}  ;  ratio = {sd_b/max(sd_h,1e-12):.2f}", flush=True)

    # Density plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(LEGIT_PREDICTORS), figsize=(11, 3.4))
        for j, n in enumerate(LEGIT_PREDICTORS):
            ax = axes[j]
            for label, color in [("human", "#1b9e77"), ("bot", "#d95f02")]:
                xs = boot_results[label][1][:, j]
                ax.hist(xs, bins=25, alpha=0.55, color=color, density=True, label=label)
            ax.set_title(n.replace("_", " "), fontsize=10)
            ax.axvline(boot_results['human'][0][j], color="#1b9e77", ls="--", lw=1)
            ax.axvline(boot_results['bot'][0][j], color="#d95f02", ls="--", lw=1)
            if j == 0:
                ax.set_ylabel("density")
            ax.legend(fontsize=8, loc='best')
        plt.tight_layout()
        fig.savefig(f"{OUT_DIR}/bootstrap_dispersion.pdf", bbox_inches="tight")
        fig.savefig(f"{OUT_DIR}/bootstrap_dispersion.png", bbox_inches="tight", dpi=160)
        print(f"  saved bootstrap_dispersion.pdf and .png", flush=True)
    except ImportError:
        pass

    # ----- MREM pilot -----
    print("\n[2] Choice-only MREM pilot (actor-level latent classes)", flush=True)
    Xp = standardize(choice_df, LEGIT_PREDICTORS, means, sds)
    cd_full, actors_full, actor_label = build_clogit_with_X(choice_df, Xp, LEGIT_PREDICTORS)
    pooled_beta, ll_pool = fit_clogit_weighted(cd_full, np.ones(cd_full.G))
    print(f"  Pooled (K=1) logLik = {ll_pool:.2f}", flush=True)
    print(f"  Pooled beta: " + ", ".join(
        f"{n}={b:+.3f}" for n, b in zip(LEGIT_PREDICTORS, pooled_beta)), flush=True)

    pilot_rows = []
    fits = {}
    for K in (1, 2, 3, 4):
        print(f"\n  --- Fitting MREM K={K} ---", flush=True)
        fit = run_em_multistart_choice(cd_full, K, pooled_beta, n_starts=(1 if K == 1 else N_STARTS))
        fits[K] = fit
        # BIC: number of free parameters = K*P + (K-1)
        n_p = K * cd_full.P + (K - 1)
        bic = -2 * fit['obs_loglik'] + np.log(cd_full.D) * n_p
        aic = -2 * fit['obs_loglik'] + 2 * n_p
        if K > 1:
            r = np.clip(fit['resp'], 1e-12, 1.0)
            ent = -float(np.sum(fit['resp'] * np.log(r)))
            avg_max = float(fit['resp'].max(axis=1).mean())
        else:
            ent, avg_max = 0.0, 1.0
        pilot_rows.append(dict(
            K=K, n_params=n_p, logLik=fit['obs_loglik'],
            AIC=aic, BIC=bic, classification_entropy=ent,
            avg_max_posterior=avg_max,
            n_iter=fit.get('n_iter', 0),
        ))
        print(f"  K={K}: logLik={fit['obs_loglik']:.2f}  BIC={bic:.2f}  avg_max_post={avg_max:.3f}", flush=True)
        for k in range(K):
            print(f"    class {k}: pi={fit['pi'][k]:.3f}  beta=" +
                  ", ".join(f"{n}={fit['betas'][j,k]:+.3f}" for j, n in enumerate(LEGIT_PREDICTORS)),
                  flush=True)

    pilot_df = pd.DataFrame(pilot_rows)
    pilot_df.to_csv(f"{OUT_DIR}/mrem_pilot_summary.csv", index=False)
    print("\nMREM pilot summary:", flush=True)
    print(pilot_df.to_string(index=False), flush=True)

    # Class assignments by label, for K = 2, 3
    cross_tab_rows = []
    for K in (2, 3):
        fit = fits[K]
        # hard class = argmax posterior
        hard = fit['resp'].argmax(axis=1)
        for k in range(K):
            mask = hard == k
            n_h = int(((actor_label == "human") & mask).sum())
            n_b = int(((actor_label == "bot") & mask).sum())
            cross_tab_rows.append(dict(K=K, class_idx=k, n_humans=n_h, n_bots=n_b,
                                        share_bot=n_b/max(1, n_h+n_b),
                                        pi=float(fit['pi'][k])))
    cross_tab = pd.DataFrame(cross_tab_rows)
    cross_tab.to_csv(f"{OUT_DIR}/mrem_class_by_label.csv", index=False)
    print("\nClass composition by label:", flush=True)
    print(cross_tab.to_string(index=False), flush=True)

    # MREM coefficient figure for the best-K (lowest BIC)
    best_K = int(pilot_df.sort_values("BIC").iloc[0]["K"])
    print(f"\nBest-BIC K = {best_K}", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fit = fits[best_K]
        fig, ax = plt.subplots(figsize=(8, 0.5 + 0.7 * len(LEGIT_PREDICTORS) * best_K))
        y = 0
        for j, n in enumerate(LEGIT_PREDICTORS):
            for k in range(best_K):
                ax.scatter(fit['betas'][j, k], y, s=40, label=f"class {k}" if j == 0 else None)
                ax.text(fit['betas'][j, k], y + 0.18,
                        f"k={k} (pi={fit['pi'][k]:.2f})", ha='center', fontsize=8)
                y += 1
            y += 0.4
        ax.set_xlabel("Standardized coefficient (MREM choice-only, best-K)")
        ax.axvline(0, color='gray', ls='--', lw=0.7)
        ax.set_yticks([])
        ax.set_title(f"MREM choice-only pilot: K={best_K} class-conditional coefficients")
        plt.tight_layout()
        fig.savefig(f"{OUT_DIR}/mrem_pilot_classes.pdf", bbox_inches="tight")
        fig.savefig(f"{OUT_DIR}/mrem_pilot_classes.png", bbox_inches="tight", dpi=160)
        print(f"  saved mrem_pilot_classes.pdf and .png", flush=True)
    except ImportError:
        pass

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
