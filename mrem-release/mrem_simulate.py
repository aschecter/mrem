"""
mrem_simulate.py

Simulation-recovery study for the two-part MREM. Generates synthetic
data from a known mixture-REM with K_true classes, fits MREM for
K = 1..K_max, and measures:

  - K_hat selection by ICL and BIC vs K_true
  - Adjusted Rand Index (ARI) of class assignments vs ground truth
  - Parameter recovery: RMSE of fitted vs true betas/alphas
                        (after best label permutation)
  - Avg max-posterior (classification certainty)

We sweep over:
  - K_true in {1, 2, 3}
  - D (number of developers): {150, 300}
  - events per dev: {15, 40}
  - class separation: {small, medium, large}

Each cell gets N replications. Output: long-format CSV per replication
plus a summary table aggregated across cells.

Both sides (choice + init) are simulated as conditional-logit
choice models with class-specific parameter vectors.
"""

from __future__ import annotations
import os, time, math
from itertools import product
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc

# ---------------------------------------------------------------------
# Generative process
# ---------------------------------------------------------------------

@dataclass
class SimParams:
    K_true: int
    D: int                 # developers
    n_choice_per_dev: int  # number of choice sets per developer
    n_init_per_dev: int    # number of init events per dev
    n_alt_choice: int      # alternatives per choice set
    n_alt_init: int        # candidates per init event
    P_choice: int = 4
    P_init: int = 4
    pi_true: Optional[np.ndarray] = None
    separation: float = 1.0  # multiplier on parameter contrasts


def generate_params(sim: SimParams, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (betas_true, alphas_true, pi_true) for the simulation."""
    rng = np.random.default_rng(seed)
    K = sim.K_true
    if sim.pi_true is None:
        # mostly equal but slightly varying class shares
        raw = rng.dirichlet(np.full(K, 6.0))
        pi = raw
    else:
        pi = sim.pi_true.copy()

    # Generate base direction per class: each class gets a distinct sign pattern
    # plus noise; multiply by separation to control class distinctness.
    betas = np.zeros((sim.P_choice, K))
    alphas = np.zeros((sim.P_init, K))
    for k in range(K):
        b = rng.normal(0, 1, sim.P_choice)
        # sharpen: orthogonalize across classes by injecting class-specific shifts
        b += sim.separation * rng.normal(0, 0.8, sim.P_choice) * (k + 1) / K
        betas[:, k] = b
        a = rng.normal(0, 1, sim.P_init)
        a += sim.separation * rng.normal(0, 0.8, sim.P_init) * (k + 1) / K
        alphas[:, k] = a
    return betas, alphas, pi


def generate_data(sim: SimParams,
                  betas_true: np.ndarray, alphas_true: np.ndarray,
                  pi_true: np.ndarray, seed: int):
    """Generate synthetic choice + init data with class-mixed developers.

    Returns:
      choice: CondLogitData
      init:   CondLogitData
      class_labels_true: (D,) ground-truth class assignments
    """
    rng = np.random.default_rng(seed)
    K = sim.K_true
    D = sim.D
    P_c = sim.P_choice
    P_i = sim.P_init

    # Sample true class labels for each developer
    class_labels = rng.choice(K, size=D, p=pi_true)

    # ------ CHOICE ------
    # Each dev gets n_choice_per_dev choice sets, each with n_alt_choice alts.
    G_c = D * sim.n_choice_per_dev
    N_c = G_c * sim.n_alt_choice
    X_c = rng.normal(0, 1, size=(N_c, P_c))
    # Generate the chosen alternative under each row's developer's class params
    offsets_c = np.arange(0, N_c + 1, sim.n_alt_choice, dtype=int)
    chosen_idx_c = np.zeros(G_c, dtype=int)
    group_dev_c = np.zeros(G_c, dtype=int)
    for d in range(D):
        k = class_labels[d]
        b = betas_true[:, k]
        for i in range(sim.n_choice_per_dev):
            g = d * sim.n_choice_per_dev + i
            s, e = offsets_c[g], offsets_c[g + 1]
            eta = X_c[s:e] @ b
            eta -= eta.max()
            p = np.exp(eta); p /= p.sum()
            chosen = rng.choice(sim.n_alt_choice, p=p)
            chosen_idx_c[g] = s + chosen
            group_dev_c[g] = d
    choice = mc.CondLogitData(
        X=X_c, offsets=offsets_c, chosen_idx=chosen_idx_c,
        group_dev=group_dev_c, n_groups=G_c, n_predictors=P_c, n_devs=D,
        predictor_names=[f"x{i+1}" for i in range(P_c)]
    )

    # ------ INIT ------
    G_i = D * sim.n_init_per_dev
    N_i = G_i * sim.n_alt_init
    X_i = rng.normal(0, 1, size=(N_i, P_i))
    offsets_i = np.arange(0, N_i + 1, sim.n_alt_init, dtype=int)
    chosen_idx_i = np.zeros(G_i, dtype=int)
    group_dev_i = np.zeros(G_i, dtype=int)
    for d in range(D):
        k = class_labels[d]
        a = alphas_true[:, k]
        for j in range(sim.n_init_per_dev):
            g = d * sim.n_init_per_dev + j
            s, e = offsets_i[g], offsets_i[g + 1]
            eta = X_i[s:e] @ a
            eta -= eta.max()
            p = np.exp(eta); p /= p.sum()
            chosen = rng.choice(sim.n_alt_init, p=p)
            chosen_idx_i[g] = s + chosen
            group_dev_i[g] = d
    init = mc.CondLogitData(
        X=X_i, offsets=offsets_i, chosen_idx=chosen_idx_i,
        group_dev=group_dev_i, n_groups=G_i, n_predictors=P_i, n_devs=D,
        predictor_names=[f"z{i+1}" for i in range(P_i)]
    )
    return choice, init, class_labels


# ---------------------------------------------------------------------
# Recovery metrics
# ---------------------------------------------------------------------

def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """ARI between two clusterings."""
    from itertools import combinations
    n = len(a)
    if n == 0: return 0.0
    # contingency table
    A = np.unique(a); B = np.unique(b)
    cont = np.zeros((len(A), len(B)), dtype=int)
    a_idx = {v: i for i, v in enumerate(A)}
    b_idx = {v: i for i, v in enumerate(B)}
    for x, y in zip(a, b):
        cont[a_idx[x], b_idx[y]] += 1
    sum_n = sum(c * (c - 1) // 2 for c in cont.flatten())
    sum_a = sum((cont.sum(axis=1)) * (cont.sum(axis=1) - 1) // 2)
    sum_b = sum((cont.sum(axis=0)) * (cont.sum(axis=0) - 1) // 2)
    total = n * (n - 1) // 2
    expected = sum_a * sum_b / total if total > 0 else 0
    max_index = (sum_a + sum_b) / 2
    if max_index == expected:
        return 0.0
    return float((sum_n - expected) / (max_index - expected))


def best_permutation_match(true_labels: np.ndarray, pred_labels: np.ndarray, K: int) -> tuple[np.ndarray, float]:
    """Find the permutation of pred_labels that maximizes agreement with true_labels.
    Returns (permutation, agreement)."""
    from itertools import permutations
    best_perm = list(range(K))
    best_agree = -1
    for perm in permutations(range(K)):
        relabeled = np.array([perm[p] for p in pred_labels])
        agree = (relabeled == true_labels).mean()
        if agree > best_agree:
            best_agree = agree
            best_perm = list(perm)
    return np.array(best_perm), float(best_agree)


def parameter_rmse(true_params: np.ndarray, pred_params: np.ndarray, perm: np.ndarray) -> float:
    """RMSE between true and permuted-pred params."""
    if true_params.shape != pred_params.shape:
        return np.nan
    K = true_params.shape[1]
    pred_permuted = pred_params[:, perm]
    return float(np.sqrt(np.mean((true_params - pred_permuted) ** 2)))


# ---------------------------------------------------------------------
# Cluster-robust, responsibility-weighted SEs for the MREM
# ---------------------------------------------------------------------

def cluster_robust_se_weighted_side(cd: mc.CondLogitData,
                                    beta_k: np.ndarray,
                                    weights_g: np.ndarray,
                                    ridge: float = 1e-4) -> np.ndarray:
    """Responsibility-weighted, cluster-robust SE for one MREM class on one side.

    Plug-in approach: the responsibilities are treated as fixed at their EM
    values, so the class-k coefficient is the solution to a responsibility-
    weighted conditional-logit MLE. Sandwich inverse(A) B inverse(A) with B
    built by summing per-group scores within actor clusters.

    Returns: (P,) standard errors.
    """
    P = cd.P
    A = np.zeros((P, P))
    score_per_group = np.zeros((cd.G, P))
    eta = cd.X @ beta_k
    for gi in range(cd.G):
        s, e = cd.offsets[gi], cd.offsets[gi + 1]
        Xg = cd.X[s:e]
        eta_g = eta[s:e]
        eta_g = eta_g - eta_g.max()
        p = np.exp(eta_g); p /= p.sum()
        Wg = np.diag(p) - np.outer(p, p)
        w = float(weights_g[gi])
        A += w * (Xg.T @ Wg @ Xg)
        score_per_group[gi] = w * (
            Xg[cd.chosen_idx[gi] - s] - (p[:, None] * Xg).sum(axis=0)
        )
    A += ridge * np.eye(P)
    cluster_score = np.zeros((cd.D, P))
    for gi in range(cd.G):
        cluster_score[cd.group_dev[gi]] += score_per_group[gi]
    B = cluster_score.T @ cluster_score
    A_inv = np.linalg.pinv(A)
    cov = A_inv @ B @ A_inv
    diag = np.diag(cov)
    return np.sqrt(np.maximum(diag, 0.0))


def mrem_class_conditional_ses(choice: mc.CondLogitData,
                               init: mc.CondLogitData,
                               fit: mc.MREMFit,
                               ridge: float = 1e-4):
    """Return SE matrices for the fitted MREM.

    Outputs:
      se_b: (P_choice, K) responsibility-weighted cluster-robust SEs for betas
      se_a: (P_init, K)   responsibility-weighted cluster-robust SEs for alphas
    """
    K = fit.K
    se_b = np.zeros((choice.P, K))
    se_a = np.zeros((init.P, K))
    for k in range(K):
        if K == 1:
            w_c = np.ones(choice.G)
            w_i = np.ones(init.G)
        else:
            w_c = fit.responsibilities[choice.group_dev, k]
            w_i = fit.responsibilities[init.group_dev, k]
        se_b[:, k] = cluster_robust_se_weighted_side(
            choice, fit.betas[:, k], w_c, ridge=ridge)
        se_a[:, k] = cluster_robust_se_weighted_side(
            init, fit.alphas[:, k], w_i, ridge=ridge)
    return se_b, se_a


# ---------------------------------------------------------------------
# Actor-level cluster bootstrap for MREM
# ---------------------------------------------------------------------

def _bootstrap_resample_data(cd: mc.CondLogitData,
                             actor_sample: np.ndarray) -> mc.CondLogitData:
    """Build a new CondLogitData by resampling actors with replacement.

    Each entry of actor_sample is an index into 0..cd.D-1; the new dataset has
    len(actor_sample) actor instances, each carrying its corresponding original
    actor's groups (with chosen alternatives unchanged). If the same original
    actor appears multiple times, their events are repeated as distinct new
    actor instances (preserving the with-replacement bootstrap structure).
    """
    # Precompute: which groups does each original actor own?
    actor_groups: dict[int, list[int]] = {}
    for g in range(cd.G):
        actor_groups.setdefault(int(cd.group_dev[g]), []).append(g)

    new_X_blocks: list[np.ndarray] = []
    new_chosen: list[int] = []
    new_group_dev: list[int] = []
    new_group_sizes: list[int] = []
    row_offset = 0

    for new_actor_idx, orig_actor_idx in enumerate(actor_sample):
        groups = actor_groups.get(int(orig_actor_idx), [])
        for g in groups:
            s = int(cd.offsets[g]); e = int(cd.offsets[g + 1])
            new_X_blocks.append(cd.X[s:e])
            new_group_sizes.append(e - s)
            chosen_local = int(cd.chosen_idx[g]) - s
            new_chosen.append(row_offset + chosen_local)
            new_group_dev.append(new_actor_idx)
            row_offset += (e - s)

    if not new_X_blocks:
        # Fallback: empty resample (should not happen with D>0 sampling)
        return cd
    new_X = np.vstack(new_X_blocks)
    new_offsets = np.concatenate([[0], np.cumsum(new_group_sizes)]).astype(int)
    return mc.CondLogitData(
        X=new_X, offsets=new_offsets,
        chosen_idx=np.array(new_chosen, dtype=int),
        group_dev=np.array(new_group_dev, dtype=int),
        n_groups=len(new_chosen), n_predictors=cd.P,
        n_devs=len(actor_sample),
        predictor_names=list(cd.predictor_names),
    )


def _warmstart_em(choice_b: mc.CondLogitData, init_b: mc.CondLogitData,
                  beta_warm: np.ndarray, alpha_warm: np.ndarray,
                  pi_warm: np.ndarray, K: int,
                  max_iter: int = 40, tol: float = 1e-5,
                  ridge: float = 1e-4, noise: float = 0.05,
                  seed: int = 0):
    """EM warm-started from a (P, K) coefficient matrix plus small noise.

    Returns (betas, alphas, pi, responsibilities).
    """
    rng = np.random.default_rng(seed)
    betas = beta_warm + rng.normal(0, noise, beta_warm.shape)
    alphas = alpha_warm + rng.normal(0, noise, alpha_warm.shape)
    pi = pi_warm.copy()
    if K == 1:
        resp, ll_dev, obs_ll = mc.e_step(choice_b, init_b, betas, alphas, pi)
        return betas, alphas, pi, resp
    prev_ll = -np.inf
    for it in range(max_iter):
        resp, ll_dev, obs_ll = mc.e_step(choice_b, init_b, betas, alphas, pi)
        if it > 0 and abs(obs_ll - prev_ll) < tol * max(1, abs(prev_ll)):
            break
        prev_ll = obs_ll
        pi, betas, alphas = mc.m_step(choice_b, init_b, resp, betas, alphas,
                                      ridge=ridge)
    resp, _, _ = mc.e_step(choice_b, init_b, betas, alphas, pi)
    return betas, alphas, pi, resp


def bootstrap_mrem(choice: mc.CondLogitData, init: mc.CondLogitData,
                   class_true: np.ndarray,
                   original_fit: mc.MREMFit, K: int,
                   B: int = 100, seed: int = 0,
                   max_iter: int = 40, noise: float = 0.05,
                   cold_start: bool = False,
                   n_starts_cold: int = 3,
                   init_noise_sd_cold: float = 0.20,
                   verbose: bool = False,
                   return_diagnostics: bool = False):
    """Actor-level cluster bootstrap of MREM, label-aligned to TRUE classes.

    Two modes:

      - Warm-start (cold_start=False, default): each bootstrap resample is fit
        by EM warm-started from the original fit's (betas, alphas, pi) plus a
        small Gaussian perturbation. Fast (~0.3s/resample) but the fitted
        coefficients are pinned to the original fit's local optimum, so
        bootstrap variance can underestimate the true sampling variability.

      - Cold-start (cold_start=True): each bootstrap resample is fit by full
        multi-start EM with a fresh pooled-K=1 warm-start computed on the
        resampled data, identical to the procedure used for the original
        fit. Slower (~3-4s/resample with n_starts=3) but captures
        landscape-level variability across resamples.

    If return_diagnostics=True, additionally returns a dict with per-resample
    convergence info: obs_loglik_per_actor (B,), n_iter (B,), converged (B,),
    ari_vs_true (B,), agreement_vs_true (B,).

    Default returns: (betas_b, alphas_b).
    With return_diagnostics: (betas_b, alphas_b, diagnostics).
    """
    rng = np.random.default_rng(seed)
    D = choice.D
    P_c = choice.P; P_i = init.P
    betas_b = np.full((B, P_c, K), np.nan)
    alphas_b = np.full((B, P_i, K), np.nan)
    diag_obs_ll = np.full(B, np.nan)
    diag_obs_ll_per_actor = np.full(B, np.nan)
    diag_n_iter = np.full(B, -1, dtype=int)
    diag_converged = np.full(B, False, dtype=bool)
    diag_ari = np.full(B, np.nan)
    diag_agreement = np.full(B, np.nan)
    diag_success = np.full(B, False, dtype=bool)
    t0 = time.time()
    for b in range(B):
        sample = rng.integers(0, D, size=D)
        choice_b = _bootstrap_resample_data(choice, sample)
        init_b = _bootstrap_resample_data(init, sample)
        true_b_labels = class_true[sample]
        try:
            if cold_start:
                pb, pa = mc.fit_pooled_init(choice_b, init_b, ridge=1e-4)
                fit_b = mc.run_em_multistart(
                    choice_b, init_b, K=K,
                    pooled_beta=pb, pooled_alpha=pa,
                    n_starts=n_starts_cold, max_iter=80, tol=1e-5,
                    init_noise_sd=init_noise_sd_cold, ridge=1e-4,
                    seed=int(rng.integers(0, 2**31 - 1)), verbose=False)
                betas_fit = fit_b.betas
                alphas_fit = fit_b.alphas
                resp = fit_b.responsibilities
                diag_obs_ll[b] = float(fit_b.obs_loglik)
                diag_obs_ll_per_actor[b] = float(fit_b.obs_loglik) / D
                diag_n_iter[b] = int(fit_b.n_iter)
                diag_converged[b] = bool(fit_b.converged)
            else:
                betas_fit, alphas_fit, pi_fit, resp = _warmstart_em(
                    choice_b, init_b,
                    beta_warm=original_fit.betas, alpha_warm=original_fit.alphas,
                    pi_warm=original_fit.pi, K=K,
                    max_iter=max_iter, ridge=1e-4, noise=noise,
                    seed=int(rng.integers(0, 2**31 - 1)))
                # Approximate obs_loglik on resample via final E-step
                _, _, ll_b = mc.e_step(choice_b, init_b, betas_fit, alphas_fit,
                                       pi_fit)
                diag_obs_ll[b] = float(ll_b)
                diag_obs_ll_per_actor[b] = float(ll_b) / D
                diag_converged[b] = True
            if K >= 2:
                pred_class = resp.argmax(axis=1)
                perm, agree = best_permutation_match(true_b_labels, pred_class, K)
                betas_b[b] = betas_fit[:, perm]
                alphas_b[b] = alphas_fit[:, perm]
                diag_ari[b] = adjusted_rand_index(true_b_labels, pred_class)
                diag_agreement[b] = float(agree)
            else:
                betas_b[b] = betas_fit
                alphas_b[b] = alphas_fit
                diag_ari[b] = 1.0
                diag_agreement[b] = 1.0
            diag_success[b] = True
        except Exception as e:
            if verbose:
                print(f"  bootstrap rep {b} FAILED: {e}")
        if verbose and (b + 1) % 25 == 0:
            print(f"    boot {b+1}/{B}  ({time.time()-t0:.1f}s)", flush=True)
    if return_diagnostics:
        diagnostics = dict(
            obs_loglik=diag_obs_ll,
            obs_loglik_per_actor=diag_obs_ll_per_actor,
            n_iter=diag_n_iter,
            converged=diag_converged,
            ari_vs_true=diag_ari,
            agreement_vs_true=diag_agreement,
            success=diag_success,
        )
        return betas_b, alphas_b, diagnostics
    return betas_b, alphas_b


# ---------------------------------------------------------------------
# Profile likelihood for MREM coefficients
# ---------------------------------------------------------------------

def _cl_neg_loglik_constrained(beta_free: np.ndarray, X, offsets, chosen_idx,
                               weights_g, ridge, fixed_idx, fixed_val):
    P = X.shape[1]
    beta_full = np.empty(P)
    free_idx = [j for j in range(P) if j != fixed_idx]
    beta_full[free_idx] = beta_free
    beta_full[fixed_idx] = fixed_val
    return mc.cond_logit_neg_loglik_weighted(beta_full, X, offsets, chosen_idx,
                                             weights_g, ridge)


def _cl_grad_constrained(beta_free: np.ndarray, X, offsets, chosen_idx,
                         weights_g, ridge, fixed_idx, fixed_val):
    P = X.shape[1]
    beta_full = np.empty(P)
    free_idx = [j for j in range(P) if j != fixed_idx]
    beta_full[free_idx] = beta_free
    beta_full[fixed_idx] = fixed_val
    grad_full = mc.cond_logit_grad_weighted(beta_full, X, offsets, chosen_idx,
                                            weights_g, ridge)
    return grad_full[free_idx]


def _fit_class_mstep_constrained(cd: mc.CondLogitData,
                                 weights_k: np.ndarray,
                                 beta_init: np.ndarray,
                                 fixed_idx: int, fixed_val: float,
                                 ridge: float = 1e-4) -> np.ndarray:
    """Weighted CL MLE for one class with one coordinate pinned at fixed_val."""
    P = cd.P
    free_idx = [j for j in range(P) if j != fixed_idx]
    weights_g = weights_k[cd.group_dev]
    beta_free_init = beta_init[free_idx]
    res = so.minimize(
        _cl_neg_loglik_constrained,
        beta_free_init,
        args=(cd.X, cd.offsets, cd.chosen_idx, weights_g, ridge,
              fixed_idx, fixed_val),
        jac=_cl_grad_constrained,
        method='L-BFGS-B',
        options=dict(maxiter=200, ftol=1e-9, gtol=1e-7),
    )
    beta_full = np.empty(P)
    beta_full[free_idx] = res.x
    beta_full[fixed_idx] = fixed_val
    return beta_full


def _m_step_constrained(choice, init, responsibilities,
                        current_betas, current_alphas,
                        side: str, k_pin: int, j_pin: int, v_pin: float,
                        ridge: float = 1e-4):
    """M-step with one coordinate pinned. Side = 'choice' or 'init'."""
    D, K = responsibilities.shape
    pi_new = responsibilities.mean(axis=0)
    betas_new = np.zeros_like(current_betas)
    alphas_new = np.zeros_like(current_alphas)
    for k in range(K):
        if side == "choice" and k == k_pin:
            betas_new[:, k] = _fit_class_mstep_constrained(
                choice, responsibilities[:, k], current_betas[:, k],
                j_pin, v_pin, ridge=ridge)
        else:
            betas_new[:, k] = mc.fit_class_mstep(
                choice.X, choice.offsets, choice.chosen_idx, choice.group_dev,
                responsibilities[:, k], current_betas[:, k], ridge=ridge)
        if side == "init" and k == k_pin:
            alphas_new[:, k] = _fit_class_mstep_constrained(
                init, responsibilities[:, k], current_alphas[:, k],
                j_pin, v_pin, ridge=ridge)
        else:
            alphas_new[:, k] = mc.fit_class_mstep(
                init.X, init.offsets, init.chosen_idx, init.group_dev,
                responsibilities[:, k], current_alphas[:, k], ridge=ridge)
    return pi_new, betas_new, alphas_new


def _em_constrained(choice, init, beta_warm, alpha_warm, pi_warm,
                    K: int, side: str, k_pin: int, j_pin: int, v_pin: float,
                    max_iter: int = 60, tol: float = 1e-5,
                    ridge: float = 1e-4) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Constrained EM warm-started from supplied (beta, alpha, pi).
    Returns (obs_loglik, betas, alphas, pi)."""
    betas = beta_warm.copy()
    alphas = alpha_warm.copy()
    pi = pi_warm.copy()
    if side == "choice":
        betas[j_pin, k_pin] = v_pin
    else:
        alphas[j_pin, k_pin] = v_pin
    prev_ll = -np.inf
    obs_ll = -np.inf
    for it in range(max_iter):
        resp, _, obs_ll = mc.e_step(choice, init, betas, alphas, pi)
        if it > 0 and abs(obs_ll - prev_ll) < tol * max(1, abs(prev_ll)):
            break
        prev_ll = obs_ll
        pi, betas, alphas = _m_step_constrained(
            choice, init, resp, betas, alphas,
            side=side, k_pin=k_pin, j_pin=j_pin, v_pin=v_pin, ridge=ridge)
    _, _, obs_ll = mc.e_step(choice, init, betas, alphas, pi)
    return obs_ll, betas, alphas, pi


def profile_likelihood_one_slot(choice, init, original_fit: mc.MREMFit,
                                K: int, side: str, k: int, j: int,
                                v_grid: np.ndarray,
                                ridge: float = 1e-4, max_iter: int = 60,
                                tol: float = 1e-5) -> np.ndarray:
    """Profile log-likelihood for one coefficient slot.

    Sweeps v across v_grid, warm-starting each grid step from the previous
    one (going outward from the original estimate in both directions).
    Returns array of obs_loglik values aligned to v_grid order.
    """
    n_grid = len(v_grid)
    ll_values = np.full(n_grid, np.nan)
    if side == "choice":
        v_orig = float(original_fit.betas[j, k])
    else:
        v_orig = float(original_fit.alphas[j, k])

    # Find grid index closest to original estimate
    center = int(np.argmin(np.abs(v_grid - v_orig)))

    # Sweep upward from center
    beta_w = original_fit.betas.copy()
    alpha_w = original_fit.alphas.copy()
    pi_w = original_fit.pi.copy()
    for idx in range(center, n_grid):
        v = float(v_grid[idx])
        ll, beta_w, alpha_w, pi_w = _em_constrained(
            choice, init, beta_w, alpha_w, pi_w,
            K=K, side=side, k_pin=k, j_pin=j, v_pin=v,
            max_iter=max_iter, tol=tol, ridge=ridge)
        ll_values[idx] = ll

    # Sweep downward from center (reset warm-start to original)
    beta_w = original_fit.betas.copy()
    alpha_w = original_fit.alphas.copy()
    pi_w = original_fit.pi.copy()
    for idx in range(center - 1, -1, -1):
        v = float(v_grid[idx])
        ll, beta_w, alpha_w, pi_w = _em_constrained(
            choice, init, beta_w, alpha_w, pi_w,
            K=K, side=side, k_pin=k, j_pin=j, v_pin=v,
            max_iter=max_iter, tol=tol, ridge=ridge)
        ll_values[idx] = ll

    return ll_values


def profile_ci(v_grid: np.ndarray, ll_values: np.ndarray,
               alpha: float = 0.05) -> tuple[float, float, float]:
    """Compute the profile-likelihood CI from a v_grid and ll_values.

    CI = {v: 2 * (ll_max - ll(v)) <= chi2_1(1 - alpha)}.
    Returns (lo, hi, ll_max). The CI is reported as the contiguous range
    [v_grid[in_ci].min(), v_grid[in_ci].max()] even if it's disconnected;
    set alpha to compute one-sided thresholds if needed.
    """
    from scipy import stats as sps
    ll_max = float(np.nanmax(ll_values))
    thresh = sps.chi2.ppf(1 - alpha, df=1) / 2
    in_ci = ll_values >= (ll_max - thresh)
    if not in_ci.any():
        return float("nan"), float("nan"), ll_max
    return float(v_grid[in_ci].min()), float(v_grid[in_ci].max()), ll_max


def _coef_inference_rows(true_b: np.ndarray, hat_b: np.ndarray, se: np.ndarray,
                         side: str, perm: np.ndarray | None = None) -> list[dict]:
    """Build long-format inference rows for one side of the model.

    true_b, hat_b, se: shape (P, K_true); hat_b and se must already be aligned
    to the true class labels (so column k corresponds to true class k).
    """
    P, K = true_b.shape
    rows = []
    for k in range(K):
        for j in range(P):
            tb = float(true_b[j, k])
            hb = float(hat_b[j, k])
            s = float(se[j, k])
            if s > 0 and np.isfinite(s):
                covered = int(abs(hb - tb) <= 1.96 * s)
                z_null = hb / s
                reject_null = int(abs(z_null) > 1.96)
            else:
                covered = 0; z_null = np.nan; reject_null = 0
            rows.append(dict(
                side=side, class_k=k, predictor_j=j,
                true_b=tb, hat_b=hb, se=s,
                z_null=float(z_null) if np.isfinite(z_null) else np.nan,
                covered=covered, reject_null=reject_null,
                abs_true=abs(tb),
            ))
    return rows


# ---------------------------------------------------------------------
# One-replication driver
# ---------------------------------------------------------------------

def run_one_rep(sim: SimParams, seed: int,
                K_max: int = 4, n_starts: int = 3,
                max_iter: int = 80, tol: float = 1e-5,
                ridge: float = 1e-4) -> dict:
    """Run one simulation replication; return a dict of metrics."""
    betas_true, alphas_true, pi_true = generate_params(sim, seed=seed * 7 + 1)
    choice, init, class_true = generate_data(sim, betas_true, alphas_true, pi_true,
                                             seed=seed * 7 + 2)
    pb, pa = mc.fit_pooled_init(choice, init, ridge=ridge)
    fits: dict[int, mc.MREMFit] = {}
    summaries = []
    for K in range(1, K_max + 1):
        if K == 1:
            fit = mc.run_em_multistart(choice, init, K=1,
                                       pooled_beta=pb, pooled_alpha=pa,
                                       n_starts=1, max_iter=max_iter, tol=tol,
                                       init_noise_sd=0.0, ridge=ridge,
                                       seed=seed * 11 + K, verbose=False)
        else:
            fit = mc.run_em_multistart(choice, init, K=K,
                                       pooled_beta=pb, pooled_alpha=pa,
                                       n_starts=n_starts, max_iter=max_iter, tol=tol,
                                       init_noise_sd=0.20, ridge=ridge,
                                       seed=seed * 11 + K, verbose=False)
        fits[K] = fit
        summaries.append(mc.fit_summary(fit, choice.P, init.P, choice.D))
    summ = pd.DataFrame(summaries)
    K_hat_icl = int(summ.loc[summ.ICL.idxmin(), "K"])
    K_hat_bic = int(summ.loc[summ.BIC.idxmin(), "K"])
    # AR / param recovery for K_true if available
    fit_at_true = fits.get(sim.K_true, None)
    coef_rows: list[dict] = []
    if fit_at_true is not None and sim.K_true >= 2:
        pred_class = fit_at_true.responsibilities.argmax(axis=1)
        ari = adjusted_rand_index(class_true, pred_class)
        perm, _ = best_permutation_match(class_true, pred_class, sim.K_true)
        rmse_b = parameter_rmse(betas_true, fit_at_true.betas, perm)
        rmse_a = parameter_rmse(alphas_true, fit_at_true.alphas, perm)
        avg_max = float(fit_at_true.responsibilities.max(axis=1).mean())
        # Claim 1: counterfactual divergence on the choice side
        cf = _counterfactual_divergence_choice(choice, fit_at_true)
        # SEs aligned to truth via the same permutation used for RMSE
        try:
            se_b, se_a = mrem_class_conditional_ses(choice, init, fit_at_true,
                                                    ridge=ridge)
            se_b_al = se_b[:, perm]; se_a_al = se_a[:, perm]
            hat_b_al = fit_at_true.betas[:, perm]
            hat_a_al = fit_at_true.alphas[:, perm]
            coef_rows.extend(_coef_inference_rows(betas_true, hat_b_al, se_b_al, "choice"))
            coef_rows.extend(_coef_inference_rows(alphas_true, hat_a_al, se_a_al, "init"))
        except Exception as e:
            print(f"  SE computation failed: {e}")
    elif fit_at_true is not None and sim.K_true == 1:
        ari = 1.0
        rmse_b = float(np.sqrt(np.mean((betas_true - fit_at_true.betas) ** 2)))
        rmse_a = float(np.sqrt(np.mean((alphas_true - fit_at_true.alphas) ** 2)))
        avg_max = 1.0
        cf = dict(pct_disagree=np.nan, mean_js=np.nan)
        try:
            se_b, se_a = mrem_class_conditional_ses(choice, init, fit_at_true,
                                                    ridge=ridge)
            coef_rows.extend(_coef_inference_rows(betas_true, fit_at_true.betas,
                                                  se_b, "choice"))
            coef_rows.extend(_coef_inference_rows(alphas_true, fit_at_true.alphas,
                                                  se_a, "init"))
        except Exception as e:
            print(f"  SE computation failed: {e}")
    else:
        ari = np.nan; rmse_b = np.nan; rmse_a = np.nan; avg_max = np.nan
        cf = dict(pct_disagree=np.nan, mean_js=np.nan)

    # Rep-level aggregates over the coefficient rows
    if coef_rows:
        cov_arr = np.array([r["covered"] for r in coef_rows], dtype=float)
        rej_arr = np.array([r["reject_null"] for r in coef_rows], dtype=float)
        se_arr = np.array([r["se"] for r in coef_rows], dtype=float)
        err_arr = np.array([abs(r["hat_b"] - r["true_b"]) for r in coef_rows],
                           dtype=float)
        abs_true = np.array([r["abs_true"] for r in coef_rows], dtype=float)
        cov_rate = float(cov_arr.mean())
        rej_rate = float(rej_arr.mean())
        mean_se = float(np.nanmean(se_arr))
        mean_abs_err = float(err_arr.mean())
        # Power stratified by |true beta| magnitude
        m_small = abs_true < 0.5
        m_mid = (abs_true >= 0.5) & (abs_true < 1.0)
        m_large = abs_true >= 1.0
        pow_small = float(rej_arr[m_small].mean()) if m_small.any() else np.nan
        pow_mid = float(rej_arr[m_mid].mean()) if m_mid.any() else np.nan
        pow_large = float(rej_arr[m_large].mean()) if m_large.any() else np.nan
    else:
        cov_rate = rej_rate = mean_se = mean_abs_err = np.nan
        pow_small = pow_mid = pow_large = np.nan

    return dict(
        K_true=sim.K_true,
        D=sim.D,
        events_per_dev=sim.n_choice_per_dev + sim.n_init_per_dev,
        n_alt_choice=sim.n_alt_choice,
        n_alt_init=sim.n_alt_init,
        separation=sim.separation,
        seed=seed,
        K_hat_icl=K_hat_icl,
        K_hat_bic=K_hat_bic,
        ari_at_K_true=ari,
        rmse_betas_at_K_true=rmse_b,
        rmse_alphas_at_K_true=rmse_a,
        avg_max_post_at_K_true=avg_max,
        cf_pct_disagree_at_K_true=cf.get('pct_disagree', np.nan),
        cf_mean_js_at_K_true=cf.get('mean_js', np.nan),
        coverage_95=cov_rate,
        power_overall=rej_rate,
        power_abs_lt_0p5=pow_small,
        power_abs_0p5_1p0=pow_mid,
        power_abs_ge_1p0=pow_large,
        mean_se=mean_se,
        mean_abs_err=mean_abs_err,
        logLik_K1=float(summ[summ.K == 1].logLik.iloc[0]),
        logLik_K_true=float(summ[summ.K == sim.K_true].logLik.iloc[0])
            if sim.K_true in summ.K.values else np.nan,
        K_hat_icl_correct=int(K_hat_icl == sim.K_true),
        K_hat_bic_correct=int(K_hat_bic == sim.K_true),
    ), coef_rows


def _counterfactual_divergence_choice(choice: mc.CondLogitData,
                                      fit: mc.MREMFit, n_sample: int = 1000,
                                      seed: int = 42) -> dict:
    """Counterfactual divergence on the choice side; same logic as the OSS version."""
    K = fit.K
    if K < 2:
        return dict(pct_disagree=np.nan, mean_js=np.nan)
    rng = np.random.default_rng(seed)
    G = choice.G
    n = min(n_sample, G)
    idx = rng.choice(G, size=n, replace=False)
    argmax_by_class = np.full((n, K), -1, dtype=int)
    js = np.full(n, np.nan)
    for i_local, g in enumerate(idx):
        s, e = choice.offsets[g], choice.offsets[g + 1]
        Xc = choice.X[s:e, :]
        n_alt = e - s
        if n_alt < 2:
            continue
        probs = np.zeros((n_alt, K))
        for k in range(K):
            eta = Xc @ fit.betas[:, k]
            eta -= eta.max()
            p = np.exp(eta); p /= p.sum()
            probs[:, k] = p
            argmax_by_class[i_local, k] = int(p.argmax())
        m = probs.mean(axis=1, keepdims=True)
        kl_terms = np.zeros(K)
        for k in range(K):
            pk = np.clip(probs[:, k:k+1], 1e-12, 1.0)
            mm = np.clip(m, 1e-12, 1.0)
            kl_terms[k] = float(np.sum(probs[:, k] * (np.log(pk[:, 0]) - np.log(mm[:, 0]))))
        js[i_local] = kl_terms.mean()
    valid = argmax_by_class[:, 0] >= 0
    if not valid.any():
        return dict(pct_disagree=np.nan, mean_js=np.nan)
    distinct_per_set = np.array([
        len(set(row)) for row in argmax_by_class[valid]
    ])
    pct = 100.0 * (distinct_per_set > 1).mean()
    return dict(pct_disagree=float(pct), mean_js=float(np.nanmean(js)))


# ---------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------

def run_sweep(out_dir: str = "py_outputs_simulation",
              n_reps: int = 12,
              cell_filter: Optional[list[dict]] = None) -> pd.DataFrame:
    """Run the full sweep and write a CSV. Returns the long-format dataframe."""
    os.makedirs(out_dir, exist_ok=True)

    if cell_filter is not None:
        cells = cell_filter
    else:
        cells = []
        for K_true in (1, 2, 3):
            for D in (150, 300):
                for n_evt in (15, 40):
                    for sep in (0.6, 1.0, 1.5):
                        cells.append(dict(
                            K_true=K_true, D=D,
                            n_choice_per_dev=n_evt,
                            n_init_per_dev=max(5, n_evt // 2),
                            n_alt_choice=8,
                            n_alt_init=15,
                            separation=sep,
                        ))

    all_rows = []
    all_coef_rows = []
    t_start = time.time()
    for ci, cell in enumerate(cells):
        cell_str = (f"K{cell['K_true']}-D{cell['D']}-"
                    f"E{cell['n_choice_per_dev']}-S{cell['separation']}")
        print(f"\n[{ci+1}/{len(cells)}] cell {cell_str}")
        sim = SimParams(**cell)
        for rep in range(n_reps):
            t_rep = time.time()
            try:
                row, coef_rows = run_one_rep(sim, seed=ci * 1000 + rep)
                row["cell"] = cell_str
                row["rep"] = rep
                all_rows.append(row)
                for cr in coef_rows:
                    cr.update(dict(
                        K_true=sim.K_true, D=sim.D,
                        events_per_dev=sim.n_choice_per_dev + sim.n_init_per_dev,
                        separation=sim.separation, cell=cell_str, rep=rep,
                        seed=ci * 1000 + rep,
                    ))
                    all_coef_rows.append(cr)
            except Exception as e:
                print(f"  rep {rep} FAILED: {e}")
            if (rep + 1) % 4 == 0 or rep == n_reps - 1:
                print(f"  reps done: {rep+1}/{n_reps} "
                      f"(last rep {time.time()-t_rep:.1f}s)")

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{out_dir}/simulation_replications.csv", index=False)

    coef_df = pd.DataFrame(all_coef_rows)
    if not coef_df.empty:
        coef_df.to_csv(f"{out_dir}/simulation_coefficients.csv", index=False)

    # summary by cell
    if not df.empty:
        agg = (df.groupby(["K_true", "D", "events_per_dev", "separation"])
                 .agg(n=("rep", "count"),
                      icl_correct_rate=("K_hat_icl_correct", "mean"),
                      bic_correct_rate=("K_hat_bic_correct", "mean"),
                      mean_K_hat_icl=("K_hat_icl", "mean"),
                      mean_K_hat_bic=("K_hat_bic", "mean"),
                      mean_ari=("ari_at_K_true", "mean"),
                      mean_rmse_b=("rmse_betas_at_K_true", "mean"),
                      mean_rmse_a=("rmse_alphas_at_K_true", "mean"),
                      mean_avg_max=("avg_max_post_at_K_true", "mean"),
                      mean_cf_disagree=("cf_pct_disagree_at_K_true", "mean"),
                      mean_cf_js=("cf_mean_js_at_K_true", "mean"),
                      coverage_95=("coverage_95", "mean"),
                      power_overall=("power_overall", "mean"),
                      power_abs_lt_0p5=("power_abs_lt_0p5", "mean"),
                      power_abs_0p5_1p0=("power_abs_0p5_1p0", "mean"),
                      power_abs_ge_1p0=("power_abs_ge_1p0", "mean"),
                      mean_se=("mean_se", "mean"),
                      mean_abs_err=("mean_abs_err", "mean"),
                      ).reset_index())
        agg.to_csv(f"{out_dir}/simulation_summary.csv", index=False)
        print("\n--- Aggregated simulation summary ---")
        with pd.option_context("display.float_format", "{:.3f}".format,
                               "display.max_rows", None,
                               "display.width", 240):
            print(agg.to_string(index=False))

    # Coefficient-level inference summary: coverage and power computed across
    # all (rep, k, j) rows in each cell, with SE calibration ratio (mean SE
    # divided by RMSE of (hat_b - true_b)).
    if not coef_df.empty:
        def _se_calibration(s, e):
            rmse = float(np.sqrt(np.mean(e ** 2)))
            mse = float(np.nanmean(s))
            return mse / rmse if rmse > 0 else np.nan

        rows = []
        for keys, sub in coef_df.groupby(["K_true", "D", "events_per_dev",
                                          "separation"]):
            err = (sub.hat_b - sub.true_b).values
            se = sub.se.values
            mask_small = sub.abs_true < 0.5
            mask_mid = (sub.abs_true >= 0.5) & (sub.abs_true < 1.0)
            mask_large = sub.abs_true >= 1.0
            mask_choice = sub.side == "choice"
            mask_init = sub.side == "init"
            rows.append(dict(
                K_true=keys[0], D=keys[1], events_per_dev=keys[2],
                separation=keys[3],
                n_coef_rows=int(len(sub)),
                coverage_95=float(sub.covered.mean()),
                coverage_choice=float(sub.loc[mask_choice, "covered"].mean()),
                coverage_init=float(sub.loc[mask_init, "covered"].mean()),
                power_overall=float(sub.reject_null.mean()),
                power_abs_lt_0p5=(float(sub.loc[mask_small, "reject_null"].mean())
                                  if mask_small.any() else np.nan),
                power_abs_0p5_1p0=(float(sub.loc[mask_mid, "reject_null"].mean())
                                   if mask_mid.any() else np.nan),
                power_abs_ge_1p0=(float(sub.loc[mask_large, "reject_null"].mean())
                                  if mask_large.any() else np.nan),
                mean_se=float(np.nanmean(se)),
                rmse_err=float(np.sqrt(np.mean(err ** 2))),
                se_over_rmse=_se_calibration(se, err),
            ))
        inf_df = pd.DataFrame(rows)
        inf_df.to_csv(f"{out_dir}/simulation_inference_summary.csv", index=False)
        print("\n--- Inference summary (coverage, power, SE calibration) ---")
        with pd.option_context("display.float_format", "{:.3f}".format,
                               "display.max_rows", None,
                               "display.width", 240):
            print(inf_df.to_string(index=False))

    print(f"\nTotal sweep time: {time.time() - t_start:.1f}s")
    return df


# ---------------------------------------------------------------------
# Failure-mode simulation: K-overspecification with structurally-leaky
# binary indicator (mimics the OSS new_entrant collapse)
# ---------------------------------------------------------------------

def generate_data_with_leaky_indicator(sim: SimParams,
                                       betas_true: np.ndarray, alphas_true: np.ndarray,
                                       pi_true: np.ndarray, seed: int,
                                       leak_rate: float = 0.086):
    """Generate K_true=2 data, then INJECT a leaky init-side binary indicator
    that perfectly identifies the chosen actor in `leak_rate` fraction of
    init events. The leak indicator does NOT influence the data-generating
    process; it is a structural artifact of the design matrix (just like
    OSS new_entrant).
    """
    choice, init, class_labels = generate_data(sim, betas_true, alphas_true,
                                                pi_true, seed=seed)
    rng = np.random.default_rng(seed * 13 + 7)
    # Flip the last init-predictor column into a leaky indicator
    P_i = init.X.shape[1]
    leak_col = P_i - 1  # repurpose last column as the leaky indicator
    init.X[:, leak_col] = 0.0
    G_i = init.G
    n_leak_events = int(round(leak_rate * G_i))
    leak_events = rng.choice(G_i, size=n_leak_events, replace=False)
    for g in leak_events:
        init.X[init.chosen_idx[g], leak_col] = 1.0
    init.predictor_names[leak_col] = "leaky_indicator"
    return choice, init, class_labels


def run_failure_mode_sim(out_dir: str = "py_outputs_simulation",
                         n_reps: int = 20, leak_rate: float = 0.086,
                         K_max: int = 4) -> pd.DataFrame:
    """Generate K_true=2 with a leaky indicator; fit K=1..4; record class
    sizes and the fitted alpha for the leaky indicator across classes.
    Demonstrates that K-overspecification produces a degenerate small
    class with extreme leaky-indicator coefficient."""
    os.makedirs(out_dir, exist_ok=True)
    cell = dict(K_true=2, D=300, n_choice_per_dev=20, n_init_per_dev=15,
                n_alt_choice=8, n_alt_init=12, separation=1.0)
    sim = SimParams(**cell)
    rows = []
    for rep in range(n_reps):
        seed = 9999 + rep
        betas_t, alphas_t, pi_t = generate_params(sim, seed=seed * 7 + 1)
        choice, init, class_true = generate_data_with_leaky_indicator(
            sim, betas_t, alphas_t, pi_t, seed=seed * 7 + 2,
            leak_rate=leak_rate)
        pb, pa = mc.fit_pooled_init(choice, init, ridge=1e-4)
        for K in range(1, K_max + 1):
            if K == 1:
                fit = mc.run_em_multistart(choice, init, K=1,
                                           pooled_beta=pb, pooled_alpha=pa,
                                           n_starts=1, max_iter=80, tol=1e-5,
                                           init_noise_sd=0.0, ridge=1e-4,
                                           seed=seed * 11 + K, verbose=False)
            else:
                fit = mc.run_em_multistart(choice, init, K=K,
                                           pooled_beta=pb, pooled_alpha=pa,
                                           n_starts=3, max_iter=80, tol=1e-5,
                                           init_noise_sd=0.20, ridge=1e-4,
                                           seed=seed * 11 + K, verbose=False)
            # extract leaky coef per class
            leak_idx = init.predictor_names.index("leaky_indicator")
            leak_coefs = fit.alphas[leak_idx, :]
            class_shares = fit.pi
            min_share_k = int(np.argmin(class_shares))
            for k in range(K):
                rows.append(dict(
                    rep=rep, K_fit=K, class_k=k + 1,
                    class_share=float(class_shares[k]),
                    leaky_alpha=float(leak_coefs[k]),
                    is_smallest=(k == min_share_k),
                    logLik=fit.obs_loglik,
                    leak_rate=leak_rate,
                ))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/failure_mode_sim.csv", index=False)
    # summary: max |leaky_alpha| across classes per (rep, K_fit)
    summary = (df.groupby(["rep", "K_fit"])
                 .agg(max_abs_leaky=("leaky_alpha",
                                     lambda x: float(np.max(np.abs(x)))),
                      min_class_share=("class_share", "min"))
                 .reset_index())
    agg = (summary.groupby("K_fit")
                  .agg(mean_max_abs_leaky=("max_abs_leaky", "mean"),
                       median_max_abs_leaky=("max_abs_leaky", "median"),
                       max_max_abs_leaky=("max_abs_leaky", "max"),
                       mean_min_share=("min_class_share", "mean"))
                  .reset_index())
    agg.to_csv(f"{out_dir}/failure_mode_summary.csv", index=False)
    print("\n--- Failure-mode simulation: K-overspecification with leaky indicator ---")
    print(f"K_true = 2, D = {sim.D}, leak_rate = {leak_rate}")
    print(f"Number of replications: {n_reps}\n")
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(agg.to_string(index=False))
    print("\nReading: as K_fit grows beyond K_true = 2, max|leaky_alpha| should")
    print("explode. This is the same pattern as OSS K=3 class-3 tenure/new_entrant.")
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "failure":
        run_failure_mode_sim(n_reps=20)
    else:
        df = run_sweep(n_reps=12)
