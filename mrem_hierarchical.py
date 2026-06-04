"""
mrem_hierarchical.py

Hierarchical (continuous-heterogeneity) REM benchmark for comparison with MREM.

Each developer d has a continuous-valued coefficient vector:
  beta_d  = beta_pop  + u_d^beta,   u_d^beta  ~ N(0, diag(sigma_beta^2))
  alpha_d = alpha_pop + u_d^alpha,  u_d^alpha ~ N(0, diag(sigma_alpha^2))

Estimated via empirical-Bayes EM with Laplace-approximated per-dev MAPs.
Used as a "continuous heterogeneity" foil for the discrete-mixture MREM.

Key paper-level question this answers: when heterogeneity is modeled as
continuous, does the developer-level coefficient cloud show modal
structure (consistent with discrete archetypes) or a unimodal smear
(consistent with continuous variation)?
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
import scipy.optimize as so
import pandas as pd

import mrem_core as mc


@dataclass
class HierarchicalFit:
    beta_pop: np.ndarray              # (P_c,)
    alpha_pop: np.ndarray             # (P_i,)
    sigma_beta_sq: np.ndarray         # (P_c,) per-coord variances
    sigma_alpha_sq: np.ndarray        # (P_i,)
    beta_dev: np.ndarray              # (D, P_c) per-dev MAP coefficients
    alpha_dev: np.ndarray             # (D, P_i)
    H_diag_beta: np.ndarray           # (D, P_c) diag of inverse Hessian per dev
    H_diag_alpha: np.ndarray          # (D, P_i)
    obs_loglik: float                 # data log-lik at MAP estimates
    marginal_loglik_laplace: float    # Laplace-approximated marginal log-lik
    n_iter: int
    choice_predictors: list[str]
    init_predictors: list[str]


def _sum_loglik_choice_per_group(beta, X, group_indices, offsets, chosen_idx):
    """Sum log-lik over a specified subset of choice sets."""
    if len(group_indices) == 0:
        return 0.0
    eta = X @ beta
    total = 0.0
    for g in group_indices:
        s, e = offsets[g], offsets[g + 1]
        eta_g = eta[s:e]
        m = eta_g.max()
        log_denom = m + np.log(np.exp(eta_g - m).sum())
        total += eta[chosen_idx[g]] - log_denom
    return total


def _grad_loglik_choice_per_group(beta, X, group_indices, offsets, chosen_idx):
    """Gradient of log-lik (positive direction) over subset."""
    grad = np.zeros_like(beta)
    if len(group_indices) == 0:
        return grad
    eta = X @ beta
    for g in group_indices:
        s, e = offsets[g], offsets[g + 1]
        Xg = X[s:e]
        eta_g = eta[s:e]
        eta_g = eta_g - eta_g.max()
        p = np.exp(eta_g); p /= p.sum()
        E_X = (p[:, None] * Xg).sum(axis=0)
        grad += X[chosen_idx[g]] - E_X
    return grad


def _per_dev_neg_log_post(theta, side_data, group_indices, theta_pop, sigma_sq_inv):
    """Negative log posterior for one developer's coefficients on one side.
    side_data: CondLogitData
    """
    nll = -_sum_loglik_choice_per_group(theta, side_data.X, group_indices,
                                        side_data.offsets, side_data.chosen_idx)
    diff = theta - theta_pop
    nll += 0.5 * np.sum(diff * diff * sigma_sq_inv)
    return float(nll)


def _per_dev_grad(theta, side_data, group_indices, theta_pop, sigma_sq_inv):
    g = -_grad_loglik_choice_per_group(theta, side_data.X, group_indices,
                                       side_data.offsets, side_data.chosen_idx)
    diff = theta - theta_pop
    g += sigma_sq_inv * diff
    return g


def _hessian_diag_per_dev(theta, side_data, group_indices, sigma_sq_inv):
    """Diagonal of Hessian of -log_post at theta. Used for Laplace approx.
    Hessian of -log_lik is sum_g X' diag(p)(I - 1p') X (PSD).
    Plus prior diagonal sigma_sq_inv.
    Approximate using only diag of X'(diag(p)-pp')X."""
    if len(group_indices) == 0:
        return sigma_sq_inv.copy()
    eta = side_data.X @ theta
    diag = np.zeros_like(theta)
    for g in group_indices:
        s, e = side_data.offsets[g], side_data.offsets[g + 1]
        Xg = side_data.X[s:e]
        eta_g = eta[s:e]
        eta_g = eta_g - eta_g.max()
        p = np.exp(eta_g); p /= p.sum()
        # diag(X'(diag(p) - pp')X) = sum_i p_i X_i^2 - (sum_i p_i X_i)^2
        E_X = (p[:, None] * Xg).sum(axis=0)
        E_X2 = (p[:, None] * (Xg * Xg)).sum(axis=0)
        diag += E_X2 - E_X * E_X
    return diag + sigma_sq_inv


def _fit_one_dev(side_data, group_indices, theta_pop, sigma_sq):
    """Per-dev MAP estimate + Hessian diag."""
    sigma_sq_safe = np.maximum(sigma_sq, 1e-6)
    sigma_sq_inv = 1.0 / sigma_sq_safe
    if len(group_indices) == 0:
        # No data for this dev on this side; posterior = prior
        return theta_pop.copy(), sigma_sq_safe.copy()
    res = so.minimize(
        _per_dev_neg_log_post, theta_pop.copy(),
        args=(side_data, group_indices, theta_pop, sigma_sq_inv),
        jac=_per_dev_grad,
        method='L-BFGS-B',
        options=dict(maxiter=80, ftol=1e-7, gtol=1e-5)
    )
    theta_map = res.x
    H_diag = _hessian_diag_per_dev(theta_map, side_data, group_indices, sigma_sq_inv)
    posterior_var_diag = 1.0 / np.maximum(H_diag, 1e-9)
    return theta_map, posterior_var_diag


def fit_hierarchical(choice: mc.CondLogitData, init: mc.CondLogitData,
                     n_em_iter: int = 4, init_sigma: float = 0.5,
                     verbose: bool = True) -> HierarchicalFit:
    """Empirical-Bayes EM fit of hierarchical REM."""
    D = choice.D
    P_c = choice.P
    P_i = init.P

    # Initialize population means from pooled fit
    if verbose:
        print("Initializing from pooled fit ...")
    pooled_beta, pooled_alpha = mc.fit_pooled_init(choice, init, ridge=1e-4)
    beta_pop = pooled_beta.copy()
    alpha_pop = pooled_alpha.copy()
    sigma_beta_sq = np.full(P_c, init_sigma ** 2)
    sigma_alpha_sq = np.full(P_i, init_sigma ** 2)

    # Index per-dev group lists
    dev_choice_groups = [np.where(choice.group_dev == d)[0] for d in range(D)]
    dev_init_groups = [np.where(init.group_dev == d)[0] for d in range(D)]

    beta_dev = np.zeros((D, P_c))
    alpha_dev = np.zeros((D, P_i))
    H_diag_beta = np.ones((D, P_c)) * sigma_beta_sq
    H_diag_alpha = np.ones((D, P_i)) * sigma_alpha_sq

    for em_iter in range(n_em_iter):
        t_iter = time.time()
        # E-step: per-dev MAP + posterior variance
        for d in range(D):
            beta_d_map, post_var_b = _fit_one_dev(choice, dev_choice_groups[d],
                                                  beta_pop, sigma_beta_sq)
            alpha_d_map, post_var_a = _fit_one_dev(init, dev_init_groups[d],
                                                   alpha_pop, sigma_alpha_sq)
            beta_dev[d] = beta_d_map
            alpha_dev[d] = alpha_d_map
            H_diag_beta[d] = post_var_b
            H_diag_alpha[d] = post_var_a
            if verbose and (d + 1) % 500 == 0:
                print(f"    iter {em_iter+1} dev {d+1}/{D}")

        # M-step:
        # population mean = weighted average of u_d MAPs (weighted by precision)
        # For diagonal Sigma: alpha_pop_j = sum_d (alpha_dev[d,j]/post_var[d,j]) / sum_d (1/post_var[d,j])
        # ... but for simplicity and to keep this comparable, just take unweighted mean.
        beta_pop_new = beta_dev.mean(axis=0)
        alpha_pop_new = alpha_dev.mean(axis=0)
        # variance components: empirical second moment around pop mean + posterior variance
        sigma_beta_sq_new = ((beta_dev - beta_pop_new) ** 2).mean(axis=0) + H_diag_beta.mean(axis=0)
        sigma_alpha_sq_new = ((alpha_dev - alpha_pop_new) ** 2).mean(axis=0) + H_diag_alpha.mean(axis=0)
        # Floor
        sigma_beta_sq_new = np.maximum(sigma_beta_sq_new, 1e-4)
        sigma_alpha_sq_new = np.maximum(sigma_alpha_sq_new, 1e-4)

        change_b = np.linalg.norm(beta_pop_new - beta_pop)
        change_a = np.linalg.norm(alpha_pop_new - alpha_pop)
        beta_pop = beta_pop_new
        alpha_pop = alpha_pop_new
        sigma_beta_sq = sigma_beta_sq_new
        sigma_alpha_sq = sigma_alpha_sq_new

        if verbose:
            print(f"  EM iter {em_iter+1}: ||beta_pop change|| = {change_b:.4f}, "
                  f"||alpha_pop change|| = {change_a:.4f} "
                  f"({time.time() - t_iter:.1f}s)")

    # Final E-step (post M-step)
    if verbose:
        print("  final E-step at converged pop means ...")
    for d in range(D):
        beta_d_map, post_var_b = _fit_one_dev(choice, dev_choice_groups[d],
                                              beta_pop, sigma_beta_sq)
        alpha_d_map, post_var_a = _fit_one_dev(init, dev_init_groups[d],
                                               alpha_pop, sigma_alpha_sq)
        beta_dev[d] = beta_d_map
        alpha_dev[d] = alpha_d_map
        H_diag_beta[d] = post_var_b
        H_diag_alpha[d] = post_var_a

    # Compute observed log-lik (sum over devs)
    obs_ll = 0.0
    for d in range(D):
        obs_ll += _sum_loglik_choice_per_group(beta_dev[d], choice.X,
                                               dev_choice_groups[d],
                                               choice.offsets, choice.chosen_idx)
        obs_ll += _sum_loglik_choice_per_group(alpha_dev[d], init.X,
                                               dev_init_groups[d],
                                               init.offsets, init.chosen_idx)

    # Laplace marginal log-lik:
    #   log P(data | params) ≈ log_lik_at_MAP + log_prior_at_MAP
    #                          + (P/2) log(2π) - 0.5 log |H|  (per dev, summed)
    #
    # For diagonal Sigma and diagonal-approx Hessian:
    #   log_prior_at_MAP = -0.5 sum_j ((u_d_j)^2 / sigma_sq_j + log(2π sigma_sq_j))
    #   correction:        + (P/2) log(2π) - 0.5 sum_j log(H_diag_j)
    marg_ll = 0.0
    for d in range(D):
        ll_d = (_sum_loglik_choice_per_group(beta_dev[d], choice.X,
                                             dev_choice_groups[d],
                                             choice.offsets, choice.chosen_idx)
                + _sum_loglik_choice_per_group(alpha_dev[d], init.X,
                                               dev_init_groups[d],
                                               init.offsets, init.chosen_idx))
        u_b = beta_dev[d] - beta_pop
        u_a = alpha_dev[d] - alpha_pop
        log_prior = (-0.5 * np.sum(u_b * u_b / sigma_beta_sq)
                     - 0.5 * np.sum(np.log(2 * np.pi * sigma_beta_sq))
                     - 0.5 * np.sum(u_a * u_a / sigma_alpha_sq)
                     - 0.5 * np.sum(np.log(2 * np.pi * sigma_alpha_sq)))
        H_inv_b = 1.0 / np.maximum(H_diag_beta[d], 1e-12)  # post variance
        H_inv_a = 1.0 / np.maximum(H_diag_alpha[d], 1e-12)
        # log |Sigma_post| = sum log H_inv = -sum log H
        # Laplace correction: 0.5 * log |Sigma_post| + 0.5 P log(2pi)
        laplace_corr = (0.5 * np.sum(np.log(np.maximum(H_diag_beta[d], 1e-12)))
                        + 0.5 * np.sum(np.log(np.maximum(H_diag_alpha[d], 1e-12)))
                        + 0.5 * (P_c + P_i) * np.log(2 * np.pi))
        marg_ll += ll_d + log_prior + laplace_corr

    return HierarchicalFit(
        beta_pop=beta_pop, alpha_pop=alpha_pop,
        sigma_beta_sq=sigma_beta_sq, sigma_alpha_sq=sigma_alpha_sq,
        beta_dev=beta_dev, alpha_dev=alpha_dev,
        H_diag_beta=H_diag_beta, H_diag_alpha=H_diag_alpha,
        obs_loglik=obs_ll, marginal_loglik_laplace=marg_ll,
        n_iter=n_em_iter,
        choice_predictors=choice.predictor_names,
        init_predictors=init.predictor_names,
    )


# ----------------------------------------------------------------
# Comparison utilities
# ----------------------------------------------------------------

def compare_to_mrem(hf: HierarchicalFit, mrem_fit: mc.MREMFit,
                    choice: mc.CondLogitData, init: mc.CondLogitData,
                    out_csv: str = None) -> dict:
    """Fair comparison: cluster the per-dev coefficient cloud UNSUPERVISED via GMM,
    let BIC pick K_gmm, then compare assignments to MREM only as a final step.

    The user-side reasoning: a researcher fitting the hierarchical REM doesn't
    know the MREM class labels. They'd see the per-dev cloud and apply standard
    model-selection (GMM with BIC). If GMM picks K=1, the cloud is unimodal --
    continuous heterogeneity is the natural read. If GMM picks K>=2 and the
    assignments align with MREM (high ARI), discrete archetypes are recoverable
    from the cloud directly. If GMM picks K!=MREM_K or assignments disagree,
    MREM and continuous-then-cluster find different structure.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import adjusted_rand_score

    D = choice.D
    P_c = choice.P
    P_i = init.P
    K_mrem = mrem_fit.K

    print(f"\n=== Hierarchical REM vs MREM K={K_mrem} comparison ===")
    print(f"Hierarchical sum-of-MAPs log-lik:    {hf.obs_loglik:.2f}")
    print(f"Hierarchical Laplace marginal log-lik: {hf.marginal_loglik_laplace:.2f}")
    print(f"MREM K={K_mrem} obs log-lik:                  {mrem_fit.obs_loglik:.2f}")

    # ---- UNSUPERVISED clustering of per-dev coefficient cloud ----
    combined = np.hstack([hf.beta_dev, hf.alpha_dev])  # (D, P_c+P_i)
    pred_names = hf.choice_predictors + hf.init_predictors

    # Standardize before GMM so coefficient scales don't bias the clustering
    cmean = combined.mean(axis=0)
    cstd = combined.std(axis=0) + 1e-9
    combined_std = (combined - cmean) / cstd

    print("\n--- UNSUPERVISED GMM clustering of per-dev coefficient cloud ---")
    print("(BIC selects K_gmm; nothing about MREM labels enters this step)")
    K_grid = list(range(1, 7))
    gmm_results = []
    for K_g in K_grid:
        gmm = GaussianMixture(n_components=K_g, covariance_type='diag',
                              n_init=4, max_iter=200, random_state=42)
        gmm.fit(combined_std)
        bic = gmm.bic(combined_std)
        ll = gmm.score(combined_std) * D  # average log-lik * n
        gmm_results.append(dict(K_gmm=K_g, bic=bic, logLik=ll,
                                converged=gmm.converged_,
                                gmm=gmm))
    gmm_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'gmm'}
                           for r in gmm_results])
    print("GMM model selection on the per-dev cloud:")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(gmm_df.to_string(index=False))

    K_gmm_star = int(gmm_df.loc[gmm_df.bic.idxmin(), 'K_gmm'])
    print(f"\nK_gmm by BIC = {K_gmm_star}")
    if K_gmm_star == 1:
        print("VERDICT: BIC prefers a SINGLE Gaussian. The per-dev coefficient cloud")
        print("is unimodal under standard model selection. Continuous heterogeneity")
        print("(degrees) is the parsimonious read; MREM's discrete classes are not")
        print("recoverable from continuous-side clustering alone.")
    else:
        print(f"VERDICT: BIC prefers K={K_gmm_star} Gaussians on the per-dev cloud.")
        print("Multimodal structure exists. Now check whether GMM modes align with MREM.")

    # ---- Compare GMM-best-K assignments to MREM (only after picking K_gmm via BIC) ----
    gmm_best = next(r['gmm'] for r in gmm_results if r['K_gmm'] == K_gmm_star)
    gmm_assignments = gmm_best.predict(combined_std)
    mrem_assignments = mrem_fit.responsibilities.argmax(axis=1)

    print(f"\n--- GMM (K={K_gmm_star}) vs MREM (K={K_mrem}) assignments ---")
    print(f"GMM class shares:  {np.round(np.bincount(gmm_assignments) / D, 3)}")
    print(f"MREM class shares: {np.round(mrem_fit.pi, 3)}")

    if K_gmm_star == K_mrem:
        ari = adjusted_rand_score(mrem_assignments, gmm_assignments)
        print(f"\nAdjusted Rand Index (label-invariant): {ari:.3f}")
        if ari > 0.7:
            print("STRONG agreement: GMM-on-cloud reproduces MREM partition.")
            print("Implication: the discrete archetypes are recoverable from continuous-")
            print("then-cluster two-stage procedure as well. MREM offers little marginal")
            print("value over continuous heterogeneity + post-hoc clustering.")
        elif ari > 0.3:
            print("MODERATE agreement: GMM finds similar structure but assigns differently.")
        else:
            print("WEAK agreement: GMM and MREM find DIFFERENT partitions.")
            print("Implication: MREM's joint estimation finds structure that two-stage")
            print("misses. Discrete-archetype framing is not just continuous-then-cluster.")
    elif K_gmm_star > K_mrem:
        print(f"GMM finds finer structure (K={K_gmm_star}) than MREM (K={K_mrem}).")
    else:
        print(f"GMM finds coarser structure (K={K_gmm_star}) than MREM (K={K_mrem}).")

    # Also report between/within for diagnostic purposes (NOW with GMM clusters, not MREM)
    if K_gmm_star >= 2:
        n_pred_total = combined.shape[1]
        between_var = np.zeros(n_pred_total)
        within_var = np.zeros(n_pred_total)
        for j in range(n_pred_total):
            class_means = np.array([combined[gmm_assignments == k, j].mean()
                                    for k in range(K_gmm_star)])
            class_sizes = np.array([(gmm_assignments == k).sum() for k in range(K_gmm_star)])
            grand_mean = combined[:, j].mean()
            between_var[j] = np.sum(class_sizes * (class_means - grand_mean) ** 2) / D
            within_var[j] = np.var(combined[:, j]) - between_var[j]
        ratio = between_var / np.maximum(within_var, 1e-9)
        df = pd.DataFrame(dict(
            predictor=pred_names,
            gmm_between_var=np.round(between_var, 4),
            gmm_within_var=np.round(within_var, 4),
            gmm_btw_to_within=np.round(ratio, 3),
        )).sort_values("gmm_btw_to_within", ascending=False).reset_index(drop=True)
        if out_csv:
            df.to_csv(out_csv, index=False)
        print(f"\nPer-predictor between/within (GMM-K={K_gmm_star}):")
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(df.head(8).to_string(index=False))

    return dict(
        K_gmm=K_gmm_star,
        K_mrem=K_mrem,
        gmm_bic_at_K1=float(gmm_df[gmm_df.K_gmm == 1].bic.iloc[0]),
        gmm_bic_at_K_star=float(gmm_df[gmm_df.K_gmm == K_gmm_star].bic.iloc[0]),
        ari_gmm_vs_mrem=(adjusted_rand_score(mrem_assignments, gmm_assignments)
                         if K_gmm_star == K_mrem else np.nan),
        obs_ll_mrem=mrem_fit.obs_loglik,
        obs_ll_hier=hf.obs_loglik,
        marg_ll_hier=hf.marginal_loglik_laplace,
    )


if __name__ == "__main__":
    # Run hierarchical REM on whatever data spec is current in mrem_oss.py
    import sys
    import mrem_oss as mo
    import pyarrow.parquet as pq

    out_dir = sys.argv[1] if len(sys.argv) > 1 else "py_outputs_mrem"
    print(f"Loading data, fitting hierarchical REM, comparing to MREM K=2 in {out_dir}/")

    choice_df = pq.read_table(mo.CHOICE_PATH).to_pandas()
    events_df = pq.read_table(mo.EVENTS_PATH).to_pandas()
    choice_df = mo.respec_choice(choice_df)
    events_df = mo.respec_events(events_df)
    common_devs = sorted(set(choice_df["developer"]) & set(events_df["developer"]))
    choice, choice_dat = mo.build_choice_data(choice_df, common_devs, common_devs)
    init, init_dat = mo.build_init_data(events_df, common_devs, common_devs)

    print("\nFitting hierarchical REM (this may take 5-10 minutes)...")
    t0 = time.time()
    hf = fit_hierarchical(choice, init, n_em_iter=3, verbose=True)
    print(f"\nHierarchical REM done in {time.time() - t0:.1f}s")

    # Save per-dev coefficients for visualization
    bdev = pd.DataFrame(hf.beta_dev, columns=hf.choice_predictors)
    adev = pd.DataFrame(hf.alpha_dev, columns=hf.init_predictors)
    bdev.to_csv(f"{out_dir}/hier_beta_dev.csv", index=False)
    adev.to_csv(f"{out_dir}/hier_alpha_dev.csv", index=False)
    pop_df = pd.DataFrame(dict(
        predictor=hf.choice_predictors + hf.init_predictors,
        pop_mean=np.concatenate([hf.beta_pop, hf.alpha_pop]),
        prior_var=np.concatenate([hf.sigma_beta_sq, hf.sigma_alpha_sq]),
    ))
    pop_df.to_csv(f"{out_dir}/hier_population.csv", index=False)

    # Load MREM K=2 fit
    print("\n--- Loading MREM K=2 fit for comparison ---")
    import mrem_k2_diag as kd
    mrem_fit = kd.load_k2_fit(out_dir, choice, init)
    print(f"MREM K=2 logLik = {mrem_fit.obs_loglik:.2f}")

    cmp = compare_to_mrem(hf, mrem_fit, choice, init,
                          out_csv=f"{out_dir}/hier_vs_mrem_k2_betweenwithin.csv")
    pd.DataFrame([cmp]).to_csv(f"{out_dir}/hier_vs_mrem_k2_summary.csv", index=False)
    print(f"\nWrote outputs to {out_dir}/")
