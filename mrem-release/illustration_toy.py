"""
Embedded illustration for §4 of the MISQ paper.

A toy two-class DGP in which the population-average estimate from a flat
relational-event model is a composition-weighted average of two opposing
class-conditional mechanisms. The flat estimate leads a researcher to
conclude "no effect"; the MREM analysis recovers the truth: two distinct
opposing mechanisms in superposition.

Mirrors the simplicity of the Krackhardt CSS embedded illustration in
the 2022 RNI paper.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc
import mrem_simulate as ms

# ---------------------------------------------------------------------
# DGP for the illustration
# ---------------------------------------------------------------------
#
# We construct a two-part relational event setting that is simple enough
# to describe in two sentences in the paper.
#
# - D actors, half in Class 1 ("avoiders") and half in Class 2 ("seekers")
# - Each actor produces n_choice choice events; each choice set has n_alt
#   alternatives, each described by a single feature x.
# - True parameters:
#     Class 1: beta = -0.8 (avoiders prefer alternatives with low x)
#     Class 2: beta = +0.8 (seekers prefer alternatives with high x)
# - The classes have equal shares (50/50).
# - Initiation side: identical (no class differences) to keep the
#   illustration focused on the choice-side bias.
#
# What flat REM should produce: beta close to zero, because the population
# averages over two equal-sized classes with equal-and-opposite effects.
# A naive analyst would conclude "x doesn't matter."
#
# What MREM should produce: K=2 selected, class-conditional betas near
# (-0.8, +0.8). Conclusion: there are two mechanisms, not one.

D = 400
n_choice_per_dev = 25
n_alt_choice = 8
beta_class1 = -0.8
beta_class2 = +0.8

# Initiation side held identical across classes
n_init_per_dev = 12
n_alt_init = 12
alpha_pop = np.array([0.4, -0.2])  # two nuisance init predictors
P_choice = 1
P_init = 2

rng = np.random.default_rng(42)

# Class assignments (50/50)
class_true = np.zeros(D, dtype=int)
class_true[D // 2:] = 1

# ---------------------------------------------------------------------
# Generate choice data
# ---------------------------------------------------------------------
G_c = D * n_choice_per_dev
N_c = G_c * n_alt_choice
X_c = rng.normal(0, 1, size=(N_c, P_choice))

offsets_c = np.arange(0, N_c + 1, n_alt_choice, dtype=int)
chosen_idx_c = np.zeros(G_c, dtype=int)
group_dev_c = np.zeros(G_c, dtype=int)
for d in range(D):
    b = beta_class1 if class_true[d] == 0 else beta_class2
    for i in range(n_choice_per_dev):
        g = d * n_choice_per_dev + i
        s, e = offsets_c[g], offsets_c[g + 1]
        eta = X_c[s:e].flatten() * b
        eta -= eta.max()
        p = np.exp(eta); p /= p.sum()
        chosen = rng.choice(n_alt_choice, p=p)
        chosen_idx_c[g] = s + chosen
        group_dev_c[g] = d

choice = mc.CondLogitData(
    X=X_c, offsets=offsets_c, chosen_idx=chosen_idx_c,
    group_dev=group_dev_c, n_groups=G_c, n_predictors=P_choice, n_devs=D,
    predictor_names=["x"]
)

# ---------------------------------------------------------------------
# Generate init data (homogeneous across classes)
# ---------------------------------------------------------------------
G_i = D * n_init_per_dev
N_i = G_i * n_alt_init
X_i = rng.normal(0, 1, size=(N_i, P_init))
offsets_i = np.arange(0, N_i + 1, n_alt_init, dtype=int)
chosen_idx_i = np.zeros(G_i, dtype=int)
group_dev_i = np.zeros(G_i, dtype=int)
for d in range(D):
    a = alpha_pop  # same for everyone
    for j in range(n_init_per_dev):
        g = d * n_init_per_dev + j
        s, e = offsets_i[g], offsets_i[g + 1]
        eta = X_i[s:e] @ a
        eta -= eta.max()
        p = np.exp(eta); p /= p.sum()
        chosen = rng.choice(n_alt_init, p=p)
        chosen_idx_i[g] = s + chosen
        group_dev_i[g] = d

init = mc.CondLogitData(
    X=X_i, offsets=offsets_i, chosen_idx=chosen_idx_i,
    group_dev=group_dev_i, n_groups=G_i, n_predictors=P_init, n_devs=D,
    predictor_names=["z1", "z2"]
)


def fit_flat_choice():
    """Fit pooled (K=1) choice-only conditional logit. The 'flat REM' analog."""
    res = so.minimize(
        mc.cond_logit_neg_loglik_weighted,
        np.zeros(P_choice),
        args=(choice.X, choice.offsets, choice.chosen_idx,
              np.ones(choice.G), 1e-4),
        jac=mc.cond_logit_grad_weighted,
        method='L-BFGS-B', options=dict(maxiter=300, ftol=1e-10, gtol=1e-8))
    return res.x


def fit_random_effects_choice():
    """Per-actor MAP with shrinkage prior; the 'multilevel REM' analog.
    Uses a wide prior (sigma^2 = 4) so shrinkage is light and the cloud
    reflects underlying variation without being dominated by the prior."""
    pooled_beta = fit_flat_choice()
    sigma_sq = np.array([4.0])  # weak prior; per-actor estimates can move
    beta_dev = np.zeros((D, P_choice))
    # Precompute per-actor group indices
    dev_groups = [np.where(choice.group_dev == d)[0] for d in range(D)]
    for d in range(D):
        groups = dev_groups[d]
        if len(groups) == 0:
            beta_dev[d] = pooled_beta
            continue
        def neg_log_post(b):
            # Use the correctly-implemented per-group log-likelihood
            ll_per = mc.cond_logit_loglik_per_group(b, choice.X, choice.offsets, choice.chosen_idx)
            ll = float(ll_per[groups].sum())
            diff = b - pooled_beta
            prior = 0.5 * float(np.sum(diff * diff / sigma_sq))
            return -ll + prior
        res = so.minimize(neg_log_post, pooled_beta.copy(),
                          method='L-BFGS-B', options=dict(maxiter=80, ftol=1e-7))
        beta_dev[d] = res.x
    return beta_dev, pooled_beta


# ---------------------------------------------------------------------
# Run all three estimators
# ---------------------------------------------------------------------
print("=" * 72)
print("Embedded illustration: toy two-class DGP")
print("=" * 72)
print(f"D = {D}, K_true = 2 (equal class shares)")
print(f"True class-conditional choice betas: class 1 = {beta_class1}, class 2 = +{beta_class2}")
print(f"Choice events per actor: {n_choice_per_dev}, alternatives per choice set: {n_alt_choice}")
print()

# Flat REM
flat_beta = fit_flat_choice()
print(f"FLAT REM estimate of beta: {flat_beta[0]:+.4f}")
print(f"  (Composition-weighted average of -0.8 and +0.8 ~= 0)")
print()

# Random-effects REM (multilevel REM analog)
re_beta_dev, re_beta_pop = fit_random_effects_choice()
print(f"MULTILEVEL REM (random-effects):")
print(f"  Population-mean beta: {re_beta_pop[0]:+.4f}")
print(f"  Per-actor SD of betas: {np.std(re_beta_dev[:, 0]):+.4f}")
print(f"  Per-actor min: {re_beta_dev[:, 0].min():+.4f}, max: {re_beta_dev[:, 0].max():+.4f}")
print()

# MREM K=2
print("MREM (K=2):")
pb, pa = mc.fit_pooled_init(choice, init, ridge=1e-4)
fit2 = mc.run_em_multistart(choice, init, K=2,
                            pooled_beta=pb, pooled_alpha=pa,
                            n_starts=4, max_iter=120, tol=1e-6,
                            init_noise_sd=0.2, seed=123, verbose=False)
print(f"  Class shares: {np.round(fit2.pi, 3).tolist()}")
print(f"  Class 1 beta: {fit2.betas[0, 0]:+.4f}  (true: {beta_class1})")
print(f"  Class 2 beta: {fit2.betas[0, 1]:+.4f}  (true: {beta_class2})")
# ARI
class_pred = fit2.responsibilities.argmax(axis=1)
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(class_true, class_pred)
print(f"  Adjusted Rand Index vs ground truth: {ari:.3f}")
print()

# Summary table
print("=" * 72)
print("Summary table for §4 illustration")
print("=" * 72)
print(f"{'Estimator':<35} {'Beta on x':>15}")
print(f"{'-' * 35} {'-' * 15}")
print(f"{'True class 1 (50% of pop)':<35} {beta_class1:>+15.3f}")
print(f"{'True class 2 (50% of pop)':<35} {beta_class2:>+15.3f}")
print(f"{'Flat REM (pooled MLE)':<35} {flat_beta[0]:>+15.3f}")
print(f"{'Multilevel REM (pop mean)':<35} {re_beta_pop[0]:>+15.3f}")
print(f"{'MREM Class 1':<35} {fit2.betas[0, 0]:>+15.3f}")
print(f"{'MREM Class 2':<35} {fit2.betas[0, 1]:>+15.3f}")
print()
print("Reading: flat REM recovers ~0, the population-average of two")
print("opposing mechanisms. The naive theoretical conclusion ('x doesn't")
print("matter') is wrong. MREM recovers the truth: two opposing mechanisms.")
print("Multilevel REM with continuous random effects produces a similar")
print("population mean (~0) and per-actor variation, but does not naturally")
print("partition the population into two distinct mechanism classes.")

# Save numbers for paper
import json
illustration_results = {
    "true_class1_beta": float(beta_class1),
    "true_class2_beta": float(beta_class2),
    "flat_rem_beta": float(flat_beta[0]),
    "multilevel_rem_pop_mean": float(re_beta_pop[0]),
    "multilevel_rem_per_actor_sd": float(np.std(re_beta_dev[:, 0])),
    "mrem_class1_beta": float(fit2.betas[0, 0]),
    "mrem_class2_beta": float(fit2.betas[0, 1]),
    "mrem_pi": fit2.pi.tolist(),
    "mrem_ari": float(ari),
    "D": int(D),
    "n_choice_per_dev": int(n_choice_per_dev),
    "n_alt_choice": int(n_alt_choice),
}
with open("illustration_toy_results.json", "w") as f:
    json.dump(illustration_results, f, indent=2)
print(f"\nWrote illustration_toy_results.json")
