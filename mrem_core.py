"""
mrem_core.py

Core implementation of the two-part Mixture Relational Event Model (MREM).

Two components:
  - Choice model: conditional logit over a per-event alternative set
                  (developer's choice of which thread to act on).
  - Init  model: conditional logit over a per-event actor set
                  (which developer initiates an event in a repo).

The mixture is over developers: each developer has a latent class
assignment, and class-conditional parameters (betas for choice,
alphas for init) govern that developer's behavior.

EM:
  E-step: r_{d,k} = pi_k * L_k(d) / sum_j pi_j * L_j(d)
          where L_k(d) is the joint choice+init likelihood for dev d
          under class-k parameters.
  M-step: weighted MLE for betas_k and alphas_k using r_{d,k}.

Both choice and init log-likelihoods are conditional logits with grouped
softmax, computed vectorized via np.add.reduceat / np.maximum.reduceat.

Author: written in collaboration via Claude.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
import scipy.optimize as so


# ---------------------------------------------------------------------
# Vectorized grouped softmax helpers
# ---------------------------------------------------------------------

def group_offsets(group_ids: np.ndarray) -> np.ndarray:
    """Return the start index of each group, given a *sorted* group_id array.
    Length = n_groups + 1 (with sentinel = N at the end).
    """
    diffs = np.diff(group_ids)
    starts = np.concatenate(([0], np.where(diffs != 0)[0] + 1, [len(group_ids)]))
    return starts


def grouped_max(x: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Per-group max of x, given group offsets. Returns array of length n_groups."""
    return np.maximum.reduceat(x, offsets[:-1])


def grouped_sum(x: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Per-group sum of x. Returns array of length n_groups."""
    return np.add.reduceat(x, offsets[:-1])


def expand_group(per_group: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Broadcast a length-n_groups array back to length-N (rows)."""
    sizes = np.diff(offsets)
    return np.repeat(per_group, sizes)


# ---------------------------------------------------------------------
# Conditional-logit log-lik (choice OR init - both are CL with groups)
# ---------------------------------------------------------------------

def cond_logit_loglik(beta: np.ndarray,
                      X: np.ndarray,
                      offsets: np.ndarray,
                      chosen_idx: np.ndarray) -> float:
    """Conditional logit total log-lik.

    Args:
      beta: (P,) coefficient vector
      X: (N, P) flat design matrix, sorted by group
      offsets: (G+1,) group offsets
      chosen_idx: (G,) absolute row index of chosen alternative in each group

    Returns:
      float total log-lik = sum_g [eta_chosen_g - logsumexp(eta_g)]
    """
    eta = X @ beta
    g_max = grouped_max(eta, offsets)
    eta_shift = eta - expand_group(g_max, offsets)
    exp_eta = np.exp(eta_shift)
    g_denom = grouped_sum(exp_eta, offsets)
    log_g_denom = np.log(g_denom) + g_max
    eta_chosen = eta[chosen_idx]
    return float(np.sum(eta_chosen - log_g_denom))


def cond_logit_loglik_per_group(beta: np.ndarray,
                                X: np.ndarray,
                                offsets: np.ndarray,
                                chosen_idx: np.ndarray) -> np.ndarray:
    """Per-group log-lik; same as above but returns (G,) array, not summed."""
    eta = X @ beta
    g_max = grouped_max(eta, offsets)
    eta_shift = eta - expand_group(g_max, offsets)
    exp_eta = np.exp(eta_shift)
    g_denom = grouped_sum(exp_eta, offsets)
    log_g_denom = np.log(g_denom) + g_max
    eta_chosen = eta[chosen_idx]
    return eta_chosen - log_g_denom


def cond_logit_grad_weighted(beta: np.ndarray,
                             X: np.ndarray,
                             offsets: np.ndarray,
                             chosen_idx: np.ndarray,
                             group_weights: np.ndarray,
                             ridge: float = 0.0) -> np.ndarray:
    """Weighted gradient of -log-lik (for minimization).

    Each group g gets weight group_weights[g]. Gradient is:
      sum_g w_g * [X_chosen_g - sum_j p_j(beta) X_jg]
    Returns -grad (since we're minimizing). With ridge: + ridge * beta.
    """
    eta = X @ beta
    g_max = grouped_max(eta, offsets)
    eta_shift = eta - expand_group(g_max, offsets)
    exp_eta = np.exp(eta_shift)
    g_denom = grouped_sum(exp_eta, offsets)
    p = exp_eta / expand_group(g_denom, offsets)  # softmax probs (N,)
    w_row = expand_group(group_weights, offsets)  # weight per row = its group's weight
    # weighted sum of expected-X under softmax = sum over rows of (w * p) * X
    exp_X = (w_row * p)[:, None] * X  # (N, P)
    sum_exp_X = exp_X.sum(axis=0)
    # weighted sum of chosen-X
    w_chosen = group_weights  # one per group
    chosen_X = w_chosen[:, None] * X[chosen_idx]
    sum_chosen_X = chosen_X.sum(axis=0)
    grad_loglik = sum_chosen_X - sum_exp_X
    # We minimize -log-lik, so return -grad_loglik
    return -grad_loglik + ridge * beta


def cond_logit_neg_loglik_weighted(beta: np.ndarray,
                                   X: np.ndarray,
                                   offsets: np.ndarray,
                                   chosen_idx: np.ndarray,
                                   group_weights: np.ndarray,
                                   ridge: float = 0.0) -> float:
    """Weighted negative log-lik = -sum_g w_g * loglik_g + 0.5*ridge*||beta||^2."""
    ll_per = cond_logit_loglik_per_group(beta, X, offsets, chosen_idx)
    nll = -float(np.sum(group_weights * ll_per))
    if ridge > 0:
        nll += 0.5 * ridge * float(beta @ beta)
    return nll


# ---------------------------------------------------------------------
# Two-part data containers
# ---------------------------------------------------------------------

@dataclass
class CondLogitData:
    """Container for one side (choice or init) of the model."""
    X: np.ndarray              # (N, P) standardized design matrix
    offsets: np.ndarray        # (G+1,) group offsets
    chosen_idx: np.ndarray     # (G,) chosen row absolute index per group
    group_dev: np.ndarray      # (G,) developer id (0..D-1) for each group
    n_groups: int
    n_predictors: int
    n_devs: int
    predictor_names: list[str]

    @property
    def G(self) -> int: return self.n_groups
    @property
    def P(self) -> int: return self.n_predictors
    @property
    def D(self) -> int: return self.n_devs


# ---------------------------------------------------------------------
# Two-part EM
# ---------------------------------------------------------------------

@dataclass
class MREMFit:
    """Holds the fitted MREM result for a given K."""
    K: int
    pi: np.ndarray                 # (K,)
    betas: np.ndarray              # (P_choice, K)
    alphas: np.ndarray             # (P_init, K)
    responsibilities: np.ndarray   # (D, K)
    ll_dev: np.ndarray             # (D, K) joint per-dev per-class log-lik
    obs_loglik: float              # observed-data log-lik (mixture)
    converged: bool
    n_iter: int
    trace: list[float]
    best_start: int
    choice_predictors: list[str]
    init_predictors: list[str]


def fit_class_mstep(X, offsets, chosen_idx, group_dev,
                    responsibilities_k: np.ndarray,
                    beta_init: np.ndarray,
                    ridge: float = 1e-4) -> np.ndarray:
    """One-class M-step: weighted CL MLE.

    The weight on group g is responsibilities_k[group_dev[g]].
    """
    group_weights = responsibilities_k[group_dev]
    res = so.minimize(
        cond_logit_neg_loglik_weighted,
        beta_init,
        args=(X, offsets, chosen_idx, group_weights, ridge),
        jac=cond_logit_grad_weighted,
        method='L-BFGS-B',
        options=dict(maxiter=200, ftol=1e-9, gtol=1e-7)
    )
    return res.x


def e_step(choice: CondLogitData, init: CondLogitData,
           betas: np.ndarray, alphas: np.ndarray,
           pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """E-step: compute responsibilities and observed log-lik.

    Returns:
      responsibilities: (D, K)
      ll_dev: (D, K) joint log-lik per dev per class
      obs_loglik: scalar
    """
    D = choice.D
    K = betas.shape[1]
    # Per-group per-class log-lik
    ll_choice_per_group = np.zeros((choice.G, K))  # (Gc, K)
    ll_init_per_group = np.zeros((init.G, K))      # (Gi, K)
    for k in range(K):
        ll_choice_per_group[:, k] = cond_logit_loglik_per_group(
            betas[:, k], choice.X, choice.offsets, choice.chosen_idx)
        ll_init_per_group[:, k] = cond_logit_loglik_per_group(
            alphas[:, k], init.X, init.offsets, init.chosen_idx)

    # Aggregate to per-dev: sum over the dev's groups
    ll_dev = np.zeros((D, K))
    for k in range(K):
        # choice contribution: bincount weighted by ll
        ch_contrib = np.bincount(choice.group_dev,
                                 weights=ll_choice_per_group[:, k], minlength=D)
        in_contrib = np.bincount(init.group_dev,
                                 weights=ll_init_per_group[:, k], minlength=D)
        ll_dev[:, k] = ch_contrib + in_contrib

    # mixture posterior with logsumexp
    log_post_unnorm = ll_dev + np.log(pi)[None, :]  # (D, K)
    row_max = log_post_unnorm.max(axis=1, keepdims=True)
    log_post_shift = log_post_unnorm - row_max
    exp_log = np.exp(log_post_shift)
    row_sum = exp_log.sum(axis=1, keepdims=True)
    responsibilities = exp_log / row_sum
    obs_loglik = float(np.sum(np.log(row_sum) + row_max))
    return responsibilities, ll_dev, obs_loglik


def m_step(choice: CondLogitData, init: CondLogitData,
           responsibilities: np.ndarray,
           current_betas: np.ndarray,
           current_alphas: np.ndarray,
           ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """M-step: update pi, betas, alphas given responsibilities."""
    D, K = responsibilities.shape
    pi_new = responsibilities.mean(axis=0)
    betas_new = np.zeros_like(current_betas)
    alphas_new = np.zeros_like(current_alphas)
    for k in range(K):
        betas_new[:, k] = fit_class_mstep(
            choice.X, choice.offsets, choice.chosen_idx, choice.group_dev,
            responsibilities[:, k], current_betas[:, k], ridge=ridge)
        alphas_new[:, k] = fit_class_mstep(
            init.X, init.offsets, init.chosen_idx, init.group_dev,
            responsibilities[:, k], current_alphas[:, k], ridge=ridge)
    return pi_new, betas_new, alphas_new


def fit_pooled_init(choice: CondLogitData, init: CondLogitData,
                    ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Fit pooled (K=1) CL on each side to get warm-start values."""
    P_c = choice.P; P_i = init.P
    # uniform weights = pooled
    g_w_c = np.ones(choice.G)
    g_w_i = np.ones(init.G)
    res_c = so.minimize(
        cond_logit_neg_loglik_weighted, np.zeros(P_c),
        args=(choice.X, choice.offsets, choice.chosen_idx, g_w_c, ridge),
        jac=cond_logit_grad_weighted, method='L-BFGS-B',
        options=dict(maxiter=300, ftol=1e-10, gtol=1e-8))
    res_i = so.minimize(
        cond_logit_neg_loglik_weighted, np.zeros(P_i),
        args=(init.X, init.offsets, init.chosen_idx, g_w_i, ridge),
        jac=cond_logit_grad_weighted, method='L-BFGS-B',
        options=dict(maxiter=300, ftol=1e-10, gtol=1e-8))
    return res_c.x, res_i.x


def run_em(choice: CondLogitData, init: CondLogitData, K: int,
           pooled_beta: np.ndarray, pooled_alpha: np.ndarray,
           init_noise_sd: float = 0.20,
           max_iter: int = 150, tol: float = 1e-6,
           ridge: float = 1e-4,
           seed: int = 0,
           verbose: bool = True) -> MREMFit:
    """Run a single EM start. Returns MREMFit."""
    rng = np.random.default_rng(seed)
    P_c, P_i = choice.P, init.P
    D = choice.D

    if K == 1:
        # one-class: pooled fit is the answer
        beta = pooled_beta.reshape(P_c, 1)
        alpha = pooled_alpha.reshape(P_i, 1)
        pi = np.array([1.0])
        resp, ll_dev, obs_ll = e_step(choice, init, beta, alpha, pi)
        return MREMFit(
            K=1, pi=pi, betas=beta, alphas=alpha,
            responsibilities=resp, ll_dev=ll_dev,
            obs_loglik=obs_ll, converged=True, n_iter=0,
            trace=[obs_ll], best_start=0,
            choice_predictors=choice.predictor_names,
            init_predictors=init.predictor_names)

    # K >= 2: random perturbations around pooled
    betas = (pooled_beta[:, None] +
             rng.normal(0, init_noise_sd, size=(P_c, K)))
    alphas = (pooled_alpha[:, None] +
              rng.normal(0, init_noise_sd, size=(P_i, K)))
    pi = np.ones(K) / K

    trace = []
    converged = False
    prev_ll = -np.inf
    for it in range(max_iter):
        resp, ll_dev, obs_ll = e_step(choice, init, betas, alphas, pi)
        trace.append(obs_ll)
        if verbose and (it % 5 == 0 or it < 3):
            print(f"    iter {it:3d} | logLik = {obs_ll:.3f}")
        if it > 0 and abs(obs_ll - prev_ll) < tol * max(1, abs(prev_ll)):
            converged = True
            break
        prev_ll = obs_ll
        pi, betas, alphas = m_step(choice, init, resp, betas, alphas, ridge=ridge)
    # final E-step to update responsibilities
    resp, ll_dev, obs_ll = e_step(choice, init, betas, alphas, pi)
    trace.append(obs_ll)
    return MREMFit(
        K=K, pi=pi, betas=betas, alphas=alphas,
        responsibilities=resp, ll_dev=ll_dev, obs_loglik=obs_ll,
        converged=converged, n_iter=it + 1,
        trace=trace, best_start=0,
        choice_predictors=choice.predictor_names,
        init_predictors=init.predictor_names)


def run_em_multistart(choice: CondLogitData, init: CondLogitData, K: int,
                      pooled_beta: np.ndarray, pooled_alpha: np.ndarray,
                      n_starts: int = 4,
                      init_noise_sd: float = 0.20,
                      max_iter: int = 150, tol: float = 1e-6,
                      ridge: float = 1e-4, seed: int = 0,
                      verbose: bool = True) -> MREMFit:
    """Multi-start EM; returns the run with the best obs_loglik."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=n_starts)
    best: Optional[MREMFit] = None
    for s in range(n_starts):
        if verbose:
            print(f"  start {s + 1}/{n_starts} (seed={seeds[s]})")
        fit = run_em(choice, init, K, pooled_beta, pooled_alpha,
                     init_noise_sd=init_noise_sd, max_iter=max_iter, tol=tol,
                     ridge=ridge, seed=int(seeds[s]), verbose=verbose)
        if best is None or fit.obs_loglik > best.obs_loglik:
            best = fit
            best.best_start = s
    return best  # type: ignore


# ---------------------------------------------------------------------
# Model selection helpers
# ---------------------------------------------------------------------

def count_params_two_part(K: int, P_c: int, P_i: int) -> int:
    """Free parameters: K * (P_c + P_i) + (K - 1) for pi."""
    return K * (P_c + P_i) + (K - 1)


def fit_summary(fit: MREMFit, P_c: int, P_i: int, D: int) -> dict:
    n_p = count_params_two_part(fit.K, P_c, P_i)
    aic = -2 * fit.obs_loglik + 2 * n_p
    bic = -2 * fit.obs_loglik + np.log(D) * n_p
    if fit.K == 1:
        ent = 0.0
        avg_max = 1.0
    else:
        r = np.clip(fit.responsibilities, 1e-12, 1.0)
        ent = -float(np.sum(fit.responsibilities * np.log(r)))
        avg_max = float(fit.responsibilities.max(axis=1).mean())
    icl = bic + 2 * ent
    return dict(
        K=fit.K,
        converged=fit.converged,
        logLik=fit.obs_loglik,
        n_params=n_p,
        AIC=aic,
        BIC=bic,
        ICL=icl,
        classification_entropy=ent,
        avg_max_posterior=avg_max,
        best_start=fit.best_start,
        n_iter=fit.n_iter,
    )
