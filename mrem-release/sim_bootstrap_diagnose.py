"""Diagnostic deep-dive on cold-start bootstrap at K=3.

Runs two contrasting reps from the previous sweep with full bootstrap
diagnostics, saves the full bootstrap distributions, plots the per-slot
densities, and tests two filtering rules:

  (a) Drop resamples whose obs_loglik_per_actor is more than 2 MADs below
      the median of the bootstrap distribution.
  (b) Drop resamples whose responsibility-agreement-vs-true is below 0.9
      (these are bootstrap fits that landed in a wrong-partition basin).

Reports unfiltered vs filtered recovery counts (out of 8 per class) to test
whether the apparent low power is genuine statistical uncertainty or
optimizer-instability contamination.

Reps:
  BAD  rep: seed=800001 (cell 1 rep 2 in the K=3 sweep), recovery was 1/1/1.
  GOOD rep: seed=800200 (cell 3 rep 1 in the K=3 sweep), recovery was 4/4/4.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms

OUT_DIR = "py_outputs_simulation_boot_diag"
os.makedirs(OUT_DIR, exist_ok=True)

REPS = [
    dict(name="BAD_rep",
         cell=dict(K_true=3, D=300, n_choice_per_dev=40, n_init_per_dev=20,
                   n_alt_choice=8, n_alt_init=12, separation=1.0),
         seed=800001),
    dict(name="GOOD_rep",
         cell=dict(K_true=3, D=300, n_choice_per_dev=40, n_init_per_dev=20,
                   n_alt_choice=8, n_alt_init=12, separation=1.5),
         seed=800200),
]

B_BOOT = 80
RIDGE = 1e-4


def per_class_recovery(boot_b, boot_a, betas_true, alphas_true,
                       mask=None) -> tuple[list[int], dict]:
    """Compute per-class reliable recovery counts using percentile CIs over
    the (possibly masked) bootstrap distribution. Returns (per_class_counts,
    summary_dict)."""
    if mask is None:
        mask = np.ones(boot_b.shape[0], dtype=bool)
    if mask.sum() < 5:
        # Not enough resamples to compute meaningful percentile CIs.
        K = boot_b.shape[2]
        return [0] * K, dict(coverage=np.nan, rejection_rate=np.nan,
                              mean_ci_width=np.nan, n_used=int(mask.sum()))
    sub_b = boot_b[mask]
    sub_a = boot_a[mask]
    lo_b = np.nanpercentile(sub_b, 2.5, axis=0)
    hi_b = np.nanpercentile(sub_b, 97.5, axis=0)
    lo_a = np.nanpercentile(sub_a, 2.5, axis=0)
    hi_a = np.nanpercentile(sub_a, 97.5, axis=0)
    K = boot_b.shape[2]
    P_c = boot_b.shape[1]
    P_i = boot_a.shape[1]
    per_class = [0] * K
    covered = 0; rejected = 0; total = 0
    width_sum = 0.0
    for k in range(K):
        for j in range(P_c):
            tb = betas_true[j, k]
            lo, hi = lo_b[j, k], hi_b[j, k]
            cov = (lo <= tb) and (tb <= hi)
            rej = (lo > 0) or (hi < 0)
            covered += int(cov); rejected += int(rej); total += 1
            width_sum += (hi - lo)
            if cov and rej:
                per_class[k] += 1
        for j in range(P_i):
            tb = alphas_true[j, k]
            lo, hi = lo_a[j, k], hi_a[j, k]
            cov = (lo <= tb) and (tb <= hi)
            rej = (lo > 0) or (hi < 0)
            covered += int(cov); rejected += int(rej); total += 1
            width_sum += (hi - lo)
            if cov and rej:
                per_class[k] += 1
    summary = dict(
        coverage=covered / total, rejection_rate=rejected / total,
        mean_ci_width=width_sum / total, n_used=int(mask.sum()),
    )
    return per_class, summary


def main():
    summary_rows = []
    for rep in REPS:
        print(f"\n========== {rep['name']} (seed={rep['seed']}, "
              f"sep={rep['cell']['separation']}) ==========", flush=True)
        sim = ms.SimParams(**rep["cell"])
        seed = rep["seed"]
        betas_true, alphas_true, pi_true = ms.generate_params(sim, seed=seed*7+1)
        choice, init, class_true = ms.generate_data(
            sim, betas_true, alphas_true, pi_true, seed=seed * 7 + 2)
        pb, pa = mc.fit_pooled_init(choice, init, ridge=RIDGE)
        fit = mc.run_em_multistart(choice, init, K=3,
                                   pooled_beta=pb, pooled_alpha=pa,
                                   n_starts=3, max_iter=80, tol=1e-5,
                                   init_noise_sd=0.20, ridge=RIDGE,
                                   seed=seed*11+1, verbose=False)
        print(f"  Original fit: obs_ll={fit.obs_loglik:.2f}  "
              f"ll/actor={fit.obs_loglik/sim.D:.3f}  "
              f"avg_max_post={fit.responsibilities.max(axis=1).mean():.6f}",
              flush=True)
        pred_class = fit.responsibilities.argmax(axis=1)
        ari_orig = ms.adjusted_rand_index(class_true, pred_class)
        print(f"  Original ARI vs true: {ari_orig:.4f}", flush=True)

        # Cold-start bootstrap with full diagnostics
        t0 = time.time()
        boot_b, boot_a, diag = ms.bootstrap_mrem(
            choice, init, class_true, fit, K=3,
            B=B_BOOT, seed=seed*17+3, cold_start=True,
            n_starts_cold=3, init_noise_sd_cold=0.20,
            verbose=False, return_diagnostics=True)
        print(f"  Bootstrap B={B_BOOT}  ({time.time()-t0:.1f}s)", flush=True)
        success = diag["success"]
        print(f"    successful resamples:   {success.sum()}/{B_BOOT}", flush=True)
        print(f"    converged at tol:       "
              f"{diag['converged'][success].sum()}/{success.sum()}", flush=True)
        print(f"    median n_iter:          "
              f"{np.median(diag['n_iter'][success]):.0f}", flush=True)
        print(f"    median ll/actor:        "
              f"{np.median(diag['obs_loglik_per_actor'][success]):.3f}", flush=True)
        print(f"    ll/actor range:         "
              f"[{np.min(diag['obs_loglik_per_actor'][success]):.3f}, "
              f"{np.max(diag['obs_loglik_per_actor'][success]):.3f}]", flush=True)
        print(f"    mean ARI vs true:       "
              f"{np.nanmean(diag['ari_vs_true'][success]):.3f}", flush=True)
        print(f"    ARI vs true range:      "
              f"[{np.nanmin(diag['ari_vs_true'][success]):.3f}, "
              f"{np.nanmax(diag['ari_vs_true'][success]):.3f}]", flush=True)
        print(f"    bootstraps with ARI<0.9:"
              f" {(diag['ari_vs_true'][success] < 0.9).sum()}", flush=True)

        # Save full bootstrap arrays
        np.savez(f"{OUT_DIR}/{rep['name']}_boot.npz",
                 boot_b=boot_b, boot_a=boot_a,
                 betas_true=betas_true, alphas_true=alphas_true,
                 obs_loglik=diag["obs_loglik"],
                 obs_loglik_per_actor=diag["obs_loglik_per_actor"],
                 n_iter=diag["n_iter"], converged=diag["converged"],
                 ari_vs_true=diag["ari_vs_true"],
                 agreement_vs_true=diag["agreement_vs_true"],
                 success=diag["success"])

        # Filter rules
        ll_pa = diag["obs_loglik_per_actor"]
        ari = diag["ari_vs_true"]
        success_mask = diag["success"]
        med = np.nanmedian(ll_pa[success_mask])
        mad = np.nanmedian(np.abs(ll_pa[success_mask] - med)) + 1e-12
        ll_ok = (ll_pa - med) >= -2 * mad
        ari_ok = ari >= 0.9
        both_ok = success_mask & ll_ok & ari_ok

        print(f"\n  Filter rules applied:", flush=True)
        print(f"    success only:           "
              f"n={success_mask.sum()}/{B_BOOT}", flush=True)
        print(f"    + ll within 2 MADs:     "
              f"n={(success_mask & ll_ok).sum()}/{B_BOOT}", flush=True)
        print(f"    + ARI vs true >= 0.9:   "
              f"n={(success_mask & ari_ok).sum()}/{B_BOOT}", flush=True)
        print(f"    BOTH filters:           "
              f"n={both_ok.sum()}/{B_BOOT}", flush=True)

        for label, mask in [("unfiltered", success_mask),
                            ("ll-filtered", success_mask & ll_ok),
                            ("ari-filtered", success_mask & ari_ok),
                            ("both-filtered", both_ok)]:
            per_class, summ = per_class_recovery(boot_b, boot_a,
                                                  betas_true, alphas_true,
                                                  mask=mask)
            print(f"    {label:>14s}: per_class={per_class}  "
                  f"coverage={summ['coverage']:.3f}  "
                  f"reject={summ['rejection_rate']:.3f}  "
                  f"mean_CI_width={summ['mean_ci_width']:.3f}  "
                  f"(n_used={summ['n_used']})", flush=True)
            summary_rows.append(dict(
                rep_name=rep["name"], seed=seed,
                filter=label, n_used=summ["n_used"],
                per_class_0=per_class[0],
                per_class_1=per_class[1],
                per_class_2=per_class[2],
                mean_per_class=float(np.mean(per_class)),
                coverage=summ["coverage"], rejection=summ["rejection_rate"],
                mean_ci_width=summ["mean_ci_width"],
            ))

    pd.DataFrame(summary_rows).to_csv(
        f"{OUT_DIR}/diagnostic_summary.csv", index=False)
    print(f"\nSaved {OUT_DIR}/diagnostic_summary.csv", flush=True)

    # Plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for rep in REPS:
            data = np.load(f"{OUT_DIR}/{rep['name']}_boot.npz")
            boot_b = data["boot_b"]
            betas_true = data["betas_true"]
            ari = data["ari_vs_true"]
            ll_pa = data["obs_loglik_per_actor"]
            success = data["success"]

            # Figure 1: diagnostic histograms (obs_loglik_per_actor, ari, n_iter)
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
            axes[0].hist(ll_pa[success], bins=20, color="#1b9e77",
                         edgecolor="white")
            axes[0].set_xlabel("obs_loglik / actor")
            axes[0].set_title(f"{rep['name']}: ll/actor across resamples")
            axes[1].hist(ari[success], bins=20, color="#d95f02",
                         edgecolor="white")
            axes[1].set_xlabel("ARI vs true labels")
            axes[1].set_title("ARI distribution")
            axes[2].hist(data["n_iter"][success], bins=20, color="#7570b3",
                         edgecolor="white")
            axes[2].set_xlabel("EM iterations")
            axes[2].set_title("Convergence iterations")
            plt.tight_layout()
            fig.savefig(f"{OUT_DIR}/{rep['name']}_diagnostics.pdf",
                        bbox_inches="tight")
            fig.savefig(f"{OUT_DIR}/{rep['name']}_diagnostics.png",
                        bbox_inches="tight", dpi=140)
            plt.close(fig)

            # Figure 2: bootstrap distribution of each (k, j) slot on choice side
            K = boot_b.shape[2]
            P_c = boot_b.shape[1]
            fig, axes = plt.subplots(K, P_c, figsize=(P_c * 2.7, K * 2.4),
                                     sharex=False, sharey=False)
            for k in range(K):
                for j in range(P_c):
                    ax = axes[k, j]
                    vals = boot_b[success, j, k]
                    ax.hist(vals, bins=20, color="#444444",
                            edgecolor="white", alpha=0.7)
                    ax.axvline(betas_true[j, k], color="red", linewidth=2,
                               label="truth")
                    ax.axvline(np.nanmedian(vals), color="blue",
                               linewidth=1.2, linestyle="--", label="median")
                    ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
                    ax.set_title(f"class {k}, choice predictor {j}",
                                 fontsize=9)
                    if k == 0 and j == 0:
                        ax.legend(fontsize=7, loc="upper right")
            plt.suptitle(f"{rep['name']}: bootstrap distributions, choice side",
                         fontsize=11)
            plt.tight_layout()
            fig.savefig(f"{OUT_DIR}/{rep['name']}_distributions.pdf",
                        bbox_inches="tight")
            fig.savefig(f"{OUT_DIR}/{rep['name']}_distributions.png",
                        bbox_inches="tight", dpi=140)
            plt.close(fig)

        print(f"Saved plots to {OUT_DIR}/", flush=True)
    except ImportError:
        print("matplotlib not available, skipping plots", flush=True)


if __name__ == "__main__":
    main()
