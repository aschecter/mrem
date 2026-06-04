"""K=3 bootstrap sweep across separation x events-per-actor, holding D=300.

Goal: characterize the conditions under which cold-start cluster bootstrap
delivers reliable per-class coefficient recovery at K=3. Each rep has K=3
true classes; for each class the model has 8 coefficient slots (4 choice +
4 init). We report:

  - per-class reliable detection count out of 8
    (reject H0:beta=0 AND CI covers truth AND sign matches truth)
  - median and mean across reps within each cell
  - separately: coverage and per-class slot-level rejection rate

Design (6 cells):
  D = 300 (fixed)
  separation in {1.0, 1.5, 2.0}
  events_per_actor in {60, 240}   (n_choice=2*n_init)

Per cell: 3 reps, B=60 cold-start bootstrap. Expected total ~110-130 min.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms

OUT_DIR = "py_outputs_simulation_boot_sweep"
os.makedirs(OUT_DIR, exist_ok=True)

CELLS = []
for sep in (1.0, 1.5, 2.0):
    for events in (60, 240):
        n_c = int(round(events * 2 / 3))  # 2:1 choice:init split
        n_i = events - n_c
        CELLS.append(dict(
            sep=sep, events=events,
            n_choice_per_dev=n_c, n_init_per_dev=n_i,
        ))

N_REPS = 3
B_BOOT = 60
D = 300
K = 3
RIDGE = 1e-4
SEED_BASE = 800_000


def main():
    coef_rows = []
    cell_rows = []
    t_total = time.time()
    for ci, cell in enumerate(CELLS):
        sim = ms.SimParams(
            K_true=K, D=D,
            n_choice_per_dev=cell["n_choice_per_dev"],
            n_init_per_dev=cell["n_init_per_dev"],
            n_alt_choice=8, n_alt_init=12,
            separation=cell["sep"],
        )
        cell_str = (f"K3-D{D}-E{cell['events']}-S{cell['sep']:.1f}")
        print(f"\n========== [{ci+1}/{len(CELLS)}] {cell_str} "
              f"(n_c={sim.n_choice_per_dev}, n_i={sim.n_init_per_dev}) ==========",
              flush=True)
        per_rep_class = []  # list of (rep, k, n_reliable_detection) tuples
        for rep in range(N_REPS):
            t_rep = time.time()
            seed = SEED_BASE + ci * 100 + rep
            print(f"  rep {rep+1}/{N_REPS}  seed={seed}", flush=True)
            betas_true, alphas_true, pi_true = ms.generate_params(
                sim, seed=seed * 7 + 1)
            choice, init, class_true = ms.generate_data(
                sim, betas_true, alphas_true, pi_true, seed=seed * 7 + 2)
            pb, pa = mc.fit_pooled_init(choice, init, ridge=RIDGE)
            t_fit = time.time()
            fit = mc.run_em_multistart(choice, init, K=K,
                                       pooled_beta=pb, pooled_alpha=pa,
                                       n_starts=3, max_iter=80, tol=1e-5,
                                       init_noise_sd=0.20, ridge=RIDGE,
                                       seed=seed * 11 + 1, verbose=False)
            print(f"    fit done in {time.time()-t_fit:.1f}s  "
                  f"obs_ll={fit.obs_loglik:.1f}  "
                  f"avg_max_post={fit.responsibilities.max(axis=1).mean():.6f}",
                  flush=True)
            pred_class = fit.responsibilities.argmax(axis=1)
            perm, agree = ms.best_permutation_match(class_true, pred_class, K)
            ari = ms.adjusted_rand_index(class_true, pred_class)
            print(f"    ARI={ari:.4f}  agreement={agree:.4f}", flush=True)

            # Cold-start bootstrap
            t_boot = time.time()
            boot_b, boot_a = ms.bootstrap_mrem(
                choice, init, class_true, fit, K=K,
                B=B_BOOT, seed=seed * 17 + 3,
                cold_start=True, n_starts_cold=2,
                init_noise_sd_cold=0.20, verbose=False)
            print(f"    bootstrap B={B_BOOT}  ({time.time()-t_boot:.1f}s)",
                  flush=True)
            lo_b = np.nanpercentile(boot_b, 2.5, axis=0)
            hi_b = np.nanpercentile(boot_b, 97.5, axis=0)
            lo_a = np.nanpercentile(boot_a, 2.5, axis=0)
            hi_a = np.nanpercentile(boot_a, 97.5, axis=0)
            hat_b_al = fit.betas[:, perm]
            hat_a_al = fit.alphas[:, perm]

            # Per-coefficient records
            for k in range(K):
                n_reliable_class = 0
                for j in range(sim.P_choice):
                    tb = float(betas_true[j, k])
                    hb = float(hat_b_al[j, k])
                    lo = float(lo_b[j, k]); hi = float(hi_b[j, k])
                    rej = int(lo > 0 or hi < 0)
                    cov = int((lo <= tb) and (tb <= hi))
                    sgn = int(np.sign(hb) == np.sign(tb))
                    reliable = int(rej and cov and sgn)
                    n_reliable_class += reliable
                    coef_rows.append(dict(
                        cell=cell_str, sep=cell["sep"], events=cell["events"],
                        rep=rep, side="choice", class_k=k, predictor_j=j,
                        true_b=tb, hat_b=hb, boot_lo=lo, boot_hi=hi,
                        reject=rej, covered=cov, sign_correct=sgn,
                        reliable=reliable, abs_true=abs(tb),
                    ))
                for j in range(sim.P_init):
                    tb = float(alphas_true[j, k])
                    hb = float(hat_a_al[j, k])
                    lo = float(lo_a[j, k]); hi = float(hi_a[j, k])
                    rej = int(lo > 0 or hi < 0)
                    cov = int((lo <= tb) and (tb <= hi))
                    sgn = int(np.sign(hb) == np.sign(tb))
                    reliable = int(rej and cov and sgn)
                    n_reliable_class += reliable
                    coef_rows.append(dict(
                        cell=cell_str, sep=cell["sep"], events=cell["events"],
                        rep=rep, side="init", class_k=k, predictor_j=j,
                        true_b=tb, hat_b=hb, boot_lo=lo, boot_hi=hi,
                        reject=rej, covered=cov, sign_correct=sgn,
                        reliable=reliable, abs_true=abs(tb),
                    ))
                per_rep_class.append((rep, k, n_reliable_class))
                print(f"    class {k}: reliable {n_reliable_class}/8",
                      flush=True)
            print(f"    rep total: {time.time()-t_rep:.1f}s", flush=True)

        # Cell summary
        per_class = np.array([t[2] for t in per_rep_class])
        n_class_obs = len(per_class)  # = N_REPS * K
        cell_rows.append(dict(
            cell=cell_str, sep=cell["sep"], events=cell["events"],
            n_reps=N_REPS,
            mean_per_class_reliable=float(per_class.mean()),
            median_per_class_reliable=float(np.median(per_class)),
            min_per_class_reliable=int(per_class.min()),
            max_per_class_reliable=int(per_class.max()),
            pct_class_reach_5_of_8=float((per_class >= 5).mean()),
            pct_class_reach_6_of_8=float((per_class >= 6).mean()),
            pct_class_reach_7_of_8=float((per_class >= 7).mean()),
            n_class_obs=int(n_class_obs),
        ))
        print(f"  CELL SUMMARY {cell_str}:  "
              f"mean per-class reliable = {per_class.mean():.1f}/8  "
              f"median = {int(np.median(per_class))}/8  "
              f"share classes with >=5/8 = {(per_class >= 5).mean():.2f}",
              flush=True)

    coef_df = pd.DataFrame(coef_rows)
    cell_df = pd.DataFrame(cell_rows)
    coef_df.to_csv(f"{OUT_DIR}/bootstrap_sweep_coefs.csv", index=False)
    cell_df.to_csv(f"{OUT_DIR}/bootstrap_sweep_cell_summary.csv", index=False)
    print(f"\nSaved {OUT_DIR}/bootstrap_sweep_coefs.csv and "
          f"bootstrap_sweep_cell_summary.csv", flush=True)
    print(f"Total wall time: {time.time()-t_total:.1f}s", flush=True)

    # Final summary
    print("\n=== Cell summary (per-class reliable recovery, out of 8) ===",
          flush=True)
    with pd.option_context("display.float_format", "{:.2f}".format,
                           "display.max_rows", None, "display.width", 200):
        print(cell_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
