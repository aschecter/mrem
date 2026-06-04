"""K=3 bootstrap sweep across actor count D.

Tests whether increasing the number of actors per class eliminates the
coefficient-level bimodality observed at D=300. Hypothesis: bimodality is
driven by a small number of influential actors whose presence vs absence in
the bootstrap sample shifts the M-step coefficient between modes. With more
actors per class, no single actor dominates.

Design (3 cells, K=3 holding sigma=1.5, events=60):
  D in {300, 600, 900}
  3 reps per cell, B=60 cold-start bootstrap

Outputs per-coefficient inference plus the full bootstrap distributions
saved as .npz for follow-up inspection.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms

OUT_DIR = "py_outputs_simulation_boot_Dsweep"
os.makedirs(OUT_DIR, exist_ok=True)

CELLS = [dict(D=D) for D in (300, 600, 900)]
N_REPS = 3
B_BOOT = 60
K = 3
SIGMA = 1.5
N_CHOICE = 40
N_INIT = 20
SEED_BASE = 900_000


def main():
    coef_rows = []
    cell_rows = []
    t_total = time.time()
    for ci, cell in enumerate(CELLS):
        D = cell["D"]
        sim = ms.SimParams(
            K_true=K, D=D,
            n_choice_per_dev=N_CHOICE, n_init_per_dev=N_INIT,
            n_alt_choice=8, n_alt_init=12, separation=SIGMA,
        )
        cell_str = f"K3-D{D}-E{N_CHOICE + N_INIT}-S{SIGMA:.1f}"
        print(f"\n========== [{ci+1}/{len(CELLS)}] {cell_str} ==========",
              flush=True)
        per_rep_class = []
        for rep in range(N_REPS):
            t_rep = time.time()
            seed = SEED_BASE + ci * 100 + rep
            print(f"  rep {rep+1}/{N_REPS}  seed={seed}", flush=True)
            betas_true, alphas_true, pi_true = ms.generate_params(
                sim, seed=seed * 7 + 1)
            choice, init, class_true = ms.generate_data(
                sim, betas_true, alphas_true, pi_true, seed=seed * 7 + 2)
            pb, pa = mc.fit_pooled_init(choice, init, ridge=1e-4)
            t_fit = time.time()
            fit = mc.run_em_multistart(choice, init, K=K,
                                       pooled_beta=pb, pooled_alpha=pa,
                                       n_starts=3, max_iter=80, tol=1e-5,
                                       init_noise_sd=0.20, ridge=1e-4,
                                       seed=seed*11+1, verbose=False)
            print(f"    fit done in {time.time()-t_fit:.1f}s  "
                  f"avg_max_post={fit.responsibilities.max(axis=1).mean():.6f}",
                  flush=True)
            pred_class = fit.responsibilities.argmax(axis=1)
            perm, _ = ms.best_permutation_match(class_true, pred_class, K)
            ari = ms.adjusted_rand_index(class_true, pred_class)
            print(f"    ARI={ari:.4f}", flush=True)

            t_boot = time.time()
            boot_b, boot_a, diag = ms.bootstrap_mrem(
                choice, init, class_true, fit, K=K,
                B=B_BOOT, seed=seed*17+3, cold_start=True,
                n_starts_cold=3, init_noise_sd_cold=0.20,
                verbose=False, return_diagnostics=True)
            print(f"    bootstrap B={B_BOOT}  ({time.time()-t_boot:.1f}s)",
                  flush=True)

            # Save full bootstrap arrays
            np.savez(f"{OUT_DIR}/{cell_str}_rep{rep}_boot.npz",
                     boot_b=boot_b, boot_a=boot_a,
                     betas_true=betas_true, alphas_true=alphas_true,
                     ari_vs_true=diag["ari_vs_true"],
                     obs_loglik_per_actor=diag["obs_loglik_per_actor"])

            lo_b = np.nanpercentile(boot_b, 2.5, axis=0)
            hi_b = np.nanpercentile(boot_b, 97.5, axis=0)
            lo_a = np.nanpercentile(boot_a, 2.5, axis=0)
            hi_a = np.nanpercentile(boot_a, 97.5, axis=0)
            sd_b = np.nanstd(boot_b, axis=0, ddof=1)
            sd_a = np.nanstd(boot_a, axis=0, ddof=1)
            hat_b_al = fit.betas[:, perm]
            hat_a_al = fit.alphas[:, perm]

            for k in range(K):
                n_rel = 0
                for j in range(sim.P_choice):
                    tb = float(betas_true[j, k])
                    hb = float(hat_b_al[j, k])
                    lo = float(lo_b[j, k]); hi = float(hi_b[j, k])
                    sd = float(sd_b[j, k])
                    rej = int(lo > 0 or hi < 0)
                    cov = int((lo <= tb) and (tb <= hi))
                    sgn = int(np.sign(hb) == np.sign(tb))
                    rel = int(rej and cov and sgn)
                    n_rel += rel
                    coef_rows.append(dict(
                        cell=cell_str, D=D, rep=rep, side="choice",
                        class_k=k, predictor_j=j,
                        true_b=tb, hat_b=hb, boot_lo=lo, boot_hi=hi,
                        boot_sd=sd, ci_width=hi - lo,
                        reject=rej, covered=cov, sign_correct=sgn,
                        reliable=rel, abs_true=abs(tb),
                    ))
                for j in range(sim.P_init):
                    tb = float(alphas_true[j, k])
                    hb = float(hat_a_al[j, k])
                    lo = float(lo_a[j, k]); hi = float(hi_a[j, k])
                    sd = float(sd_a[j, k])
                    rej = int(lo > 0 or hi < 0)
                    cov = int((lo <= tb) and (tb <= hi))
                    sgn = int(np.sign(hb) == np.sign(tb))
                    rel = int(rej and cov and sgn)
                    n_rel += rel
                    coef_rows.append(dict(
                        cell=cell_str, D=D, rep=rep, side="init",
                        class_k=k, predictor_j=j,
                        true_b=tb, hat_b=hb, boot_lo=lo, boot_hi=hi,
                        boot_sd=sd, ci_width=hi - lo,
                        reject=rej, covered=cov, sign_correct=sgn,
                        reliable=rel, abs_true=abs(tb),
                    ))
                per_rep_class.append((rep, k, n_rel))
                print(f"    class {k}: reliable {n_rel}/8", flush=True)
            print(f"    rep total: {time.time()-t_rep:.1f}s", flush=True)
        per_class = np.array([t[2] for t in per_rep_class])
        cell_rows.append(dict(
            cell=cell_str, D=D,
            mean_per_class=float(per_class.mean()),
            median_per_class=float(np.median(per_class)),
            min_per_class=int(per_class.min()),
            max_per_class=int(per_class.max()),
            pct_classes_5plus=float((per_class >= 5).mean()),
            pct_classes_6plus=float((per_class >= 6).mean()),
            pct_classes_7plus=float((per_class >= 7).mean()),
        ))
        print(f"  CELL {cell_str}: mean={per_class.mean():.1f}/8  "
              f"median={int(np.median(per_class))}/8  "
              f">=5/8 share={float((per_class >= 5).mean()):.2f}",
              flush=True)

    coef_df = pd.DataFrame(coef_rows)
    cell_df = pd.DataFrame(cell_rows)
    coef_df.to_csv(f"{OUT_DIR}/Dsweep_coefs.csv", index=False)
    cell_df.to_csv(f"{OUT_DIR}/Dsweep_cell_summary.csv", index=False)
    print(f"\nSaved {OUT_DIR}/Dsweep_*.csv", flush=True)
    print(f"Total wall time: {time.time()-t_total:.1f}s", flush=True)
    print("\n=== Cell summary (per-class reliable recovery, out of 8) ===",
          flush=True)
    with pd.option_context("display.float_format", "{:.2f}".format,
                           "display.width", 200):
        print(cell_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
