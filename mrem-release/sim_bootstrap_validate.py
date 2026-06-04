"""Bootstrap-vs-plug-in CI calibration check at one K=3 cell.

We pick a K=3 cell where the plug-in SE collapsed (SE/RMSE ~ 0.07-0.09 in the
main sweep), regenerate the simulation rep-by-rep with the same seeds as the
main sweep, fit the MREM at K=3, then run an actor-level cluster bootstrap to
get percentile CIs. We compare plug-in vs bootstrap coverage of the TRUE
class-conditional coefficients on both sides of the model.

Cell choice: K_true=3, D=300, n_choice_per_dev=40, n_init_per_dev=20, sep=1.0.
This is the strongest-separation K=3 cell at the larger sample size; the main
sweep reported plug-in coverage = 0.86 and SE/RMSE = 0.083 there. If bootstrap
recovers ~95% coverage on this cell, the procedure works on the easier K=3
configurations too; we should then validate on a smaller-separation cell
before locking in the recipe.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms

OUT_DIR = "py_outputs_simulation_boot"
os.makedirs(OUT_DIR, exist_ok=True)

# Cell to validate. Must match a cell index from the main sweep so that the
# bootstrap rep seeds line up with the originals.
# Main sweep cell ordering: K_true x D x events x sep, all nested with
# K_true in (1,2,3), D in (150,300), n_choice in (15,40), sep in (0.6,1.0,1.5).
# That cell-index calculation:
#   K_true=3, D=300, n_choice=40, sep=1.0 -> ci = (2*2*2*3) + (1*2*3) + (1*3) + 1 = 24+6+3+1 = 34
# We don't actually need to match seeds exactly; we just need fresh reps from
# the same DGP cell. Use distinct seeds here.
CELL = dict(K_true=3, D=300,
            n_choice_per_dev=40, n_init_per_dev=20,
            n_alt_choice=8, n_alt_init=12,
            separation=1.0)

N_REPS = 5            # number of simulation replications to bootstrap
B_BOOT = 100          # number of bootstrap resamples per rep
RIDGE = 1e-4

NULL_SEED_OFFSET = 700_000  # distinct from main-sweep seeds


def main():
    sim = ms.SimParams(**CELL)
    print(f"Cell: K_true={sim.K_true}  D={sim.D}  "
          f"events_per_dev={sim.n_choice_per_dev + sim.n_init_per_dev}  "
          f"sep={sim.separation}", flush=True)
    print(f"Running {N_REPS} reps with B={B_BOOT} bootstrap resamples each.",
          flush=True)

    coef_rows = []
    t_total = time.time()
    for rep in range(N_REPS):
        seed = NULL_SEED_OFFSET + rep
        t_rep = time.time()
        print(f"\n[rep {rep+1}/{N_REPS}] seed={seed}", flush=True)
        betas_true, alphas_true, pi_true = ms.generate_params(
            sim, seed=seed * 7 + 1)
        choice, init, class_true = ms.generate_data(
            sim, betas_true, alphas_true, pi_true, seed=seed * 7 + 2)
        pb, pa = mc.fit_pooled_init(choice, init, ridge=RIDGE)

        # Original K=3 fit, multi-start
        t_fit = time.time()
        fit = mc.run_em_multistart(choice, init, K=sim.K_true,
                                   pooled_beta=pb, pooled_alpha=pa,
                                   n_starts=3, max_iter=80, tol=1e-5,
                                   init_noise_sd=0.20, ridge=RIDGE,
                                   seed=seed * 11 + 1, verbose=False)
        print(f"  K=3 fit: obs_loglik={fit.obs_loglik:.2f}  "
              f"avg_max_post={fit.responsibilities.max(axis=1).mean():.6f}  "
              f"({time.time()-t_fit:.1f}s)", flush=True)

        # Permute to true labels
        pred_class = fit.responsibilities.argmax(axis=1)
        perm, agree = ms.best_permutation_match(class_true, pred_class, sim.K_true)
        ari = ms.adjusted_rand_index(class_true, pred_class)
        print(f"  alignment: ARI={ari:.4f}  agreement={agree:.4f}", flush=True)

        # Plug-in SEs at this cell
        se_b_pi, se_a_pi = ms.mrem_class_conditional_ses(choice, init, fit,
                                                         ridge=RIDGE)
        se_b_pi_al = se_b_pi[:, perm]
        se_a_pi_al = se_a_pi[:, perm]
        hat_b_al = fit.betas[:, perm]
        hat_a_al = fit.alphas[:, perm]

        # Bootstrap: cold-start, mimicking the original-fit procedure
        # (multi-start EM with fresh pooled K=1 warmstart on resampled data).
        t_boot = time.time()
        boot_b, boot_a = ms.bootstrap_mrem(
            choice, init, class_true, fit, K=sim.K_true,
            B=B_BOOT, seed=seed * 17 + 3, cold_start=True,
            n_starts_cold=3, init_noise_sd_cold=0.20,
            verbose=True)
        print(f"  bootstrap (cold-start): B={B_BOOT}  "
              f"({time.time()-t_boot:.1f}s)", flush=True)

        # Bootstrap percentile CIs
        lo_b = np.nanpercentile(boot_b, 2.5, axis=0)
        hi_b = np.nanpercentile(boot_b, 97.5, axis=0)
        lo_a = np.nanpercentile(boot_a, 2.5, axis=0)
        hi_a = np.nanpercentile(boot_a, 97.5, axis=0)
        # Bootstrap SE = SD of aligned bootstrap distribution
        se_b_boot = np.nanstd(boot_b, axis=0, ddof=1)
        se_a_boot = np.nanstd(boot_a, axis=0, ddof=1)

        # Record per-coefficient results
        for k in range(sim.K_true):
            for j in range(sim.P_choice):
                tb = float(betas_true[j, k])
                hb = float(hat_b_al[j, k])
                spi = float(se_b_pi_al[j, k])
                sboot = float(se_b_boot[j, k])
                lo = float(lo_b[j, k]); hi = float(hi_b[j, k])
                cov_pi = int(abs(hb - tb) <= 1.96 * spi)
                cov_boot = int((lo <= tb) and (tb <= hi))
                cov_boot_normal = int(abs(hb - tb) <= 1.96 * sboot)
                coef_rows.append(dict(
                    rep=rep, side="choice", class_k=k, predictor_j=j,
                    true_b=tb, hat_b=hb,
                    se_plugin=spi, se_boot=sboot,
                    boot_lo=lo, boot_hi=hi,
                    covered_plugin=cov_pi,
                    covered_boot_percentile=cov_boot,
                    covered_boot_normal=cov_boot_normal,
                    abs_true=abs(tb),
                ))
            for j in range(sim.P_init):
                tb = float(alphas_true[j, k])
                hb = float(hat_a_al[j, k])
                spi = float(se_a_pi_al[j, k])
                sboot = float(se_a_boot[j, k])
                lo = float(lo_a[j, k]); hi = float(hi_a[j, k])
                cov_pi = int(abs(hb - tb) <= 1.96 * spi)
                cov_boot = int((lo <= tb) and (tb <= hi))
                cov_boot_normal = int(abs(hb - tb) <= 1.96 * sboot)
                coef_rows.append(dict(
                    rep=rep, side="init", class_k=k, predictor_j=j,
                    true_b=tb, hat_b=hb,
                    se_plugin=spi, se_boot=sboot,
                    boot_lo=lo, boot_hi=hi,
                    covered_plugin=cov_pi,
                    covered_boot_percentile=cov_boot,
                    covered_boot_normal=cov_boot_normal,
                    abs_true=abs(tb),
                ))
        print(f"  rep total: {time.time()-t_rep:.1f}s", flush=True)

    df = pd.DataFrame(coef_rows)
    df.to_csv(f"{OUT_DIR}/bootstrap_validate_coefs.csv", index=False)
    print(f"\nSaved per-coefficient: {OUT_DIR}/bootstrap_validate_coefs.csv",
          flush=True)
    print(f"Total wall time: {time.time()-t_total:.1f}s", flush=True)

    # Aggregate
    n = len(df)
    print(f"\n=== Calibration on {n} coefficient slots "
          f"({N_REPS} reps x 2 sides x {CELL['K_true']} classes x "
          f"~4 predictors) ===", flush=True)
    print(f"  plug-in CI coverage:           "
          f"{df.covered_plugin.mean():.3f}", flush=True)
    print(f"  bootstrap percentile coverage: "
          f"{df.covered_boot_percentile.mean():.3f}", flush=True)
    print(f"  bootstrap normal coverage:     "
          f"{df.covered_boot_normal.mean():.3f}", flush=True)
    print(f"\n  mean plug-in SE:               "
          f"{df.se_plugin.mean():.4f}", flush=True)
    print(f"  mean bootstrap SE:             "
          f"{df.se_boot.mean():.4f}", flush=True)
    print(f"  mean |hat - true|:             "
          f"{(df.hat_b - df.true_b).abs().mean():.4f}", flush=True)
    print(f"  RMSE(hat - true):              "
          f"{np.sqrt(((df.hat_b - df.true_b)**2).mean()):.4f}", flush=True)

    # Stratified by true magnitude
    mb = df.abs_true
    bins = [(0, 0.5), (0.5, 1.0), (1.0, np.inf)]
    print("\n  Coverage by |true beta|:", flush=True)
    print(f"    {'bucket':>14s}  {'n':>5s}  {'plug-in':>8s}  "
          f"{'boot %ile':>10s}  {'boot normal':>12s}", flush=True)
    for lo, hi in bins:
        mask = (mb >= lo) & (mb < hi)
        if not mask.any():
            continue
        sub = df.loc[mask]
        label = f"[{lo:.1f}, " + ("inf" if hi == np.inf else f"{hi:.1f}") + ")"
        print(f"    {label:>14s}  {len(sub):>5d}  "
              f"{sub.covered_plugin.mean():>8.3f}  "
              f"{sub.covered_boot_percentile.mean():>10.3f}  "
              f"{sub.covered_boot_normal.mean():>12.3f}", flush=True)

    # Coverage by side
    print("\n  Coverage by side:", flush=True)
    for side in ("choice", "init"):
        sub = df[df.side == side]
        print(f"    {side:>6s} ({len(sub):>3d}): "
              f"plug-in={sub.covered_plugin.mean():.3f}  "
              f"boot %ile={sub.covered_boot_percentile.mean():.3f}  "
              f"boot normal={sub.covered_boot_normal.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
