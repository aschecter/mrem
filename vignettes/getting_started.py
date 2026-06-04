"""
Getting started with the Mixture Relational Event Model (MREM)
==============================================================

This vignette is a minimal, self-contained walkthrough of fitting an MREM. It
uses a small synthetic dataset (no external data required) so you can run it
immediately after installing requirements.txt:

    python vignettes/getting_started.py

What the MREM does
------------------
A standard ("flat") relational event model estimates a single set of
coefficients for the whole population. When the population is a mixture of
actors who follow different, possibly opposing, behavioral mechanisms, the flat
estimate reports a composition-weighted average of those mechanisms - which can
sit near zero even when every individual actor has a strong effect. The MREM
instead assumes there are K latent behavioral classes, and it estimates (1) the
share of actors in each class and (2) a separate coefficient vector per class,
using an EM algorithm. Actors are soft-assigned to classes via posterior
responsibilities.

The model is estimated in two parts that share the same latent class membership:
  - a CHOICE part (which alternative an actor engages, given they act), and
  - an INITIATION part (when/whether an actor acts at all).
This vignette exercises both parts on a tiny example.

The example below plants two equal-sized classes with opposite choice effects
(beta = -0.6 and beta = +0.6). A flat model recovers ~0; the MREM recovers both
mechanisms and the class memberships.
"""
from __future__ import annotations
import os
import sys

import numpy as np

# The MREM modules live one directory up from vignettes/. Put that directory on
# the path so "import mrem_core" resolves when running from anywhere.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import mrem_core as mc  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Build a tiny synthetic two-class dataset
# ---------------------------------------------------------------------------
# D actors, split 50/50 into two classes. Each actor makes several choice
# events; each choice event presents n_alt alternatives described by a single
# feature x. Class 0 prefers low-x alternatives (beta < 0); class 1 prefers
# high-x alternatives (beta > 0).
D = 200                 # number of actors
n_choice_per_dev = 25   # choice events per actor
n_alt = 8               # alternatives per choice set
beta_class0 = -0.6
beta_class1 = +0.6

rng = np.random.default_rng(2024)

class_true = np.zeros(D, dtype=int)
class_true[D // 2:] = 1   # second half are class 1

G = D * n_choice_per_dev           # total choice events (groups)
N = G * n_alt                      # total alternative rows
X = rng.normal(0.0, 1.0, size=(N, 1))          # one feature, "x"
offsets = np.arange(0, N + 1, n_alt, dtype=int)  # group boundaries into X
chosen_idx = np.zeros(G, dtype=int)            # index (into X) of chosen row
group_dev = np.zeros(G, dtype=int)             # which actor produced each group

for d in range(D):
    beta_d = beta_class0 if class_true[d] == 0 else beta_class1
    for i in range(n_choice_per_dev):
        g = d * n_choice_per_dev + i
        s, e = offsets[g], offsets[g + 1]
        eta = X[s:e, 0] * beta_d           # utility of each alternative
        eta -= eta.max()                   # softmax stabilization
        p = np.exp(eta)
        p /= p.sum()
        chosen = rng.choice(n_alt, p=p)
        chosen_idx[g] = s + chosen
        group_dev[g] = d

# The choice data is wrapped in a CondLogitData container. The same container is
# reused for the initiation part below.
choice = mc.CondLogitData(
    X=X, offsets=offsets, chosen_idx=chosen_idx, group_dev=group_dev,
    n_groups=G, n_predictors=1, n_devs=D, predictor_names=["x"],
)

# ---------------------------------------------------------------------------
# 2. Build a minimal initiation part (no class structure here)
# ---------------------------------------------------------------------------
# A real application models initiation with its own predictors. To keep this
# example focused on the choice mechanism, we generate a small homogeneous
# initiation dataset (identical across classes) with two nuisance predictors.
n_init_per_dev = 10
n_alt_init = 10
alpha_true = np.array([0.3, -0.2])

G_i = D * n_init_per_dev
N_i = G_i * n_alt_init
X_i = rng.normal(0.0, 1.0, size=(N_i, 2))
offsets_i = np.arange(0, N_i + 1, n_alt_init, dtype=int)
chosen_i = np.zeros(G_i, dtype=int)
group_dev_i = np.zeros(G_i, dtype=int)
for d in range(D):
    for j in range(n_init_per_dev):
        g = d * n_init_per_dev + j
        s, e = offsets_i[g], offsets_i[g + 1]
        eta = X_i[s:e] @ alpha_true
        eta -= eta.max()
        p = np.exp(eta)
        p /= p.sum()
        chosen_i[g] = s + rng.choice(n_alt_init, p=p)
        group_dev_i[g] = d

init = mc.CondLogitData(
    X=X_i, offsets=offsets_i, chosen_idx=chosen_i, group_dev=group_dev_i,
    n_groups=G_i, n_predictors=2, n_devs=D, predictor_names=["z1", "z2"],
)

# ---------------------------------------------------------------------------
# 3. Fit the pooled (K=1) baseline - the "flat REM"
# ---------------------------------------------------------------------------
# fit_pooled_init returns the pooled choice betas and initiation alphas. These
# double as the starting point for the EM multistart below.
pooled_beta, pooled_alpha = mc.fit_pooled_init(choice, init, ridge=1e-4)
print("Flat REM (pooled K=1):")
print(f"  choice beta on x = {pooled_beta[0]:+.3f}   "
      f"(true classes are {beta_class0:+.1f} and {beta_class1:+.1f})")
print("  -> the pooled estimate sits near zero: the two opposing")
print("     mechanisms cancel in the population average.\n")

# ---------------------------------------------------------------------------
# 4. Fit the MREM with K=2 latent classes
# ---------------------------------------------------------------------------
# run_em_multistart runs the EM algorithm from several perturbed starting points
# and keeps the best by observed-data log-likelihood. Set a seed for
# reproducibility. With real data you would compare K = 1, 2, 3, ... by an
# information criterion; here we fix K=2 because we planted two classes.
fit = mc.run_em_multistart(
    choice, init, K=2,
    pooled_beta=pooled_beta, pooled_alpha=pooled_alpha,
    n_starts=4, max_iter=120, tol=1e-6, init_noise_sd=0.2,
    seed=123, verbose=False,
)

print("MREM (K=2):")
print(f"  converged = {fit.converged} in {fit.n_iter} iterations")
print(f"  class shares (pi)       = {np.round(fit.pi, 3).tolist()}")
print(f"  class 0 choice beta     = {fit.betas[0, 0]:+.3f}")
print(f"  class 1 choice beta     = {fit.betas[0, 1]:+.3f}")

# ---------------------------------------------------------------------------
# 5. Read out latent class membership
# ---------------------------------------------------------------------------
# fit.responsibilities is a (D x K) matrix of posterior class probabilities per
# actor. argmax gives a hard assignment, which we can compare to the planted
# ground truth via the Adjusted Rand Index.
class_pred = fit.responsibilities.argmax(axis=1)
from sklearn.metrics import adjusted_rand_score  # noqa: E402
ari = adjusted_rand_score(class_true, class_pred)
print(f"  recovered membership ARI vs truth = {ari:.3f}  (1.0 = perfect)\n")

print("Takeaway: the flat REM reports ~0 on x, but the MREM recovers two")
print("opposing class-conditional mechanisms and the actors that follow each.")
print("In an applied study, you would now interpret each class as a distinct")
print("behavioral type rather than reporting a single population coefficient.")
