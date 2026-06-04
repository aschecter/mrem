"""Three-way comparison: plug-in vs cold-start bootstrap vs profile-LL CI
on the two reps we've been using as test cases.

Goal: settle whether the wide bootstrap CIs at K=3 reflect genuine
identification weakness (profile-LL agrees with bootstrap) or are bootstrap
artifacts (profile-LL agrees with plug-in).

Reps:
  BAD  rep: seed=800001 (sep=1.0, observed 1/1/1 per-class recovery)
  GOOD rep: seed=800200 (sep=1.5, observed 4/4/4 per-class recovery)

For each rep, all 24 coefficient slots (3 classes x 8 predictor slots) are
profiled with a 41-point grid spanning +/- 5 standardized units around the
original estimate. The profile-LL CI uses chi-square_1(0.95)/2 = 1.92.

Cost estimate: 41 grid x 24 slots x ~0.3s per warm-started constrained EM
= ~5 min per rep.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms

OUT_DIR = "py_outputs_simulation_profile"
os.makedirs(OUT_DIR, exist_ok=True)

REPS = [
    dict(name="BAD_rep", sep=1.0, seed=800001,
         boot_file="py_outputs_simulation_boot_diag/BAD_rep_boot.npz"),
    dict(name="GOOD_rep", sep=1.5, seed=800200,
         boot_file="py_outputs_simulation_boot_diag/GOOD_rep_boot.npz"),
]
CELL_BASE = dict(K_true=3, D=300, n_choice_per_dev=40, n_init_per_dev=20,
                 n_alt_choice=8, n_alt_init=12)
N_GRID = 201
HALF_RANGE = 2.0  # span ± 2 around the original estimate (resolution 0.02)
RIDGE = 1e-4


def main():
    rows = []
    profile_records = {}
    t_all = time.time()
    for rep in REPS:
        print(f"\n========== {rep['name']} (sep={rep['sep']}, "
              f"seed={rep['seed']}) ==========", flush=True)
        sim = ms.SimParams(separation=rep["sep"], **CELL_BASE)
        seed = rep["seed"]
        betas_true, alphas_true, pi_true = ms.generate_params(sim, seed=seed*7+1)
        choice, init, class_true = ms.generate_data(
            sim, betas_true, alphas_true, pi_true, seed=seed*7+2)
        pb, pa = mc.fit_pooled_init(choice, init, ridge=RIDGE)
        fit = mc.run_em_multistart(choice, init, K=3,
                                   pooled_beta=pb, pooled_alpha=pa,
                                   n_starts=3, max_iter=80, tol=1e-5,
                                   init_noise_sd=0.20, ridge=RIDGE,
                                   seed=seed*11+1, verbose=False)
        print(f"  Original obs_ll = {fit.obs_loglik:.2f}", flush=True)
        pred_class = fit.responsibilities.argmax(axis=1)
        perm, _ = ms.best_permutation_match(class_true, pred_class, 3)
        hat_b_al = fit.betas[:, perm]
        hat_a_al = fit.alphas[:, perm]
        # Plug-in SE
        se_b, se_a = ms.mrem_class_conditional_ses(choice, init, fit,
                                                   ridge=RIDGE)
        se_b_al = se_b[:, perm]
        se_a_al = se_a[:, perm]
        # Bootstrap distributions (saved from earlier diagnostic)
        boot_data = np.load(rep["boot_file"])
        boot_b = boot_data["boot_b"]
        boot_a = boot_data["boot_a"]
        boot_lo_b = np.nanpercentile(boot_b, 2.5, axis=0)
        boot_hi_b = np.nanpercentile(boot_b, 97.5, axis=0)
        boot_lo_a = np.nanpercentile(boot_a, 2.5, axis=0)
        boot_hi_a = np.nanpercentile(boot_a, 97.5, axis=0)
        boot_sd_b = np.nanstd(boot_b, axis=0, ddof=1)
        boot_sd_a = np.nanstd(boot_a, axis=0, ddof=1)

        rep_profiles = {}
        t0 = time.time()
        for side, P_each, hat_al, se_al, true_arr, boot_lo, boot_hi, boot_sd in [
            ("choice", sim.P_choice, hat_b_al, se_b_al, betas_true,
             boot_lo_b, boot_hi_b, boot_sd_b),
            ("init", sim.P_init, hat_a_al, se_a_al, alphas_true,
             boot_lo_a, boot_hi_a, boot_sd_a),
        ]:
            for k in range(3):
                for j in range(P_each):
                    tb = float(true_arr[j, k])
                    hb = float(hat_al[j, k])
                    se = float(se_al[j, k])
                    blo = float(boot_lo[j, k])
                    bhi = float(boot_hi[j, k])
                    bsd = float(boot_sd[j, k])
                    # Grid spanning +/- HALF_RANGE around hb
                    v_grid = np.linspace(hb - HALF_RANGE, hb + HALF_RANGE,
                                          N_GRID)
                    t_slot = time.time()
                    # Profile uses UNPERMUTED fit (k in fitted index). We map
                    # k via inverse-perm: aligned column k corresponds to
                    # fitted column perm[k].
                    k_fit = int(perm[k])
                    ll_vals = ms.profile_likelihood_one_slot(
                        choice, init, fit, K=3,
                        side=side, k=k_fit, j=j,
                        v_grid=v_grid, ridge=RIDGE,
                        max_iter=40, tol=1e-5)
                    plo, phi, llmax = ms.profile_ci(v_grid, ll_vals,
                                                    alpha=0.05)
                    rep_profiles[(side, k, j)] = dict(
                        v_grid=v_grid, ll=ll_vals,
                        hat=hb, true=tb,
                        plo=plo, phi=phi, llmax=llmax)
                    # Decision diagnostics
                    plug_lo = hb - 1.96 * se
                    plug_hi = hb + 1.96 * se
                    cover_plug = int(plug_lo <= tb <= plug_hi)
                    cover_boot = int(blo <= tb <= bhi)
                    cover_prof = int(plo <= tb <= phi) if not (
                        np.isnan(plo) or np.isnan(phi)) else 0
                    reject_plug = int(0 < plug_lo or 0 > plug_hi)
                    reject_boot = int(0 < blo or 0 > bhi)
                    reject_prof = (int(0 < plo or 0 > phi)
                                   if not (np.isnan(plo) or np.isnan(phi))
                                   else 0)
                    rows.append(dict(
                        rep=rep["name"], sep=rep["sep"], side=side,
                        class_k=k, predictor_j=j,
                        true=tb, hat=hb,
                        plugin_se=se,
                        plugin_lo=plug_lo, plugin_hi=plug_hi,
                        plugin_width=plug_hi - plug_lo,
                        cover_plugin=cover_plug, reject_plugin=reject_plug,
                        boot_sd=bsd, boot_lo=blo, boot_hi=bhi,
                        boot_width=bhi - blo,
                        cover_boot=cover_boot, reject_boot=reject_boot,
                        profile_lo=plo, profile_hi=phi,
                        profile_width=(phi - plo) if not (
                            np.isnan(plo) or np.isnan(phi)) else np.nan,
                        cover_profile=cover_prof, reject_profile=reject_prof,
                        ll_max=llmax,
                    ))
                    if (k == 0 and j == 0):
                        print(f"  slot ({side},k={k},j={j}) "
                              f"true={tb:+.2f} hat={hb:+.2f} "
                              f"plug=[{plug_lo:+.2f},{plug_hi:+.2f}] "
                              f"boot=[{blo:+.2f},{bhi:+.2f}] "
                              f"prof=[{plo:+.2f},{phi:+.2f}] "
                              f"({time.time()-t_slot:.1f}s)", flush=True)
            print(f"  side={side} done at {time.time()-t0:.1f}s", flush=True)
        profile_records[rep["name"]] = rep_profiles
        # Save profile arrays
        np.savez(f"{OUT_DIR}/{rep['name']}_profiles.npz",
                 **{f"{side}_k{k}_j{j}_v": rep_profiles[(side, k, j)]["v_grid"]
                    for (side, k, j) in rep_profiles},
                 **{f"{side}_k{k}_j{j}_ll": rep_profiles[(side, k, j)]["ll"]
                    for (side, k, j) in rep_profiles})
        print(f"  Rep total: {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/profile_compare.csv", index=False)
    print(f"\nSaved {OUT_DIR}/profile_compare.csv", flush=True)
    print(f"Total wall time: {time.time()-t_all:.1f}s", flush=True)

    # Summary
    print("\n=== Coverage and rejection by rep ===", flush=True)
    for rep_name in df.rep.unique():
        sub = df[df.rep == rep_name]
        print(f"\n  {rep_name} (n={len(sub)} slots):", flush=True)
        print(f"    cover (true in CI):     "
              f"plug-in={sub.cover_plugin.mean():.3f}  "
              f"boot={sub.cover_boot.mean():.3f}  "
              f"profile={sub.cover_profile.mean():.3f}", flush=True)
        print(f"    reject H0 (0 not in CI):"
              f" plug-in={sub.reject_plugin.mean():.3f}  "
              f"boot={sub.reject_boot.mean():.3f}  "
              f"profile={sub.reject_profile.mean():.3f}", flush=True)
        print(f"    mean CI width:          "
              f"plug-in={sub.plugin_width.mean():.3f}  "
              f"boot={sub.boot_width.mean():.3f}  "
              f"profile={sub.profile_width.mean():.3f}", flush=True)

    # Slot-level comparison: where do plug-in and profile disagree?
    print("\n=== Slot-level concordance (profile vs plug-in width ratio) ===",
          flush=True)
    df["width_ratio_prof_plug"] = df.profile_width / df.plugin_width
    df["width_ratio_boot_plug"] = df.boot_width / df.plugin_width
    for rep_name in df.rep.unique():
        sub = df[df.rep == rep_name]
        wr = sub["width_ratio_prof_plug"]
        wb = sub["width_ratio_boot_plug"]
        print(f"  {rep_name}: profile/plugin width ratio  "
              f"mean={wr.mean():.2f}  median={wr.median():.2f}  "
              f"max={wr.max():.2f}", flush=True)
        print(f"  {rep_name}: boot/plugin width ratio     "
              f"mean={wb.mean():.2f}  median={wb.median():.2f}  "
              f"max={wb.max():.2f}", flush=True)

    # Plot a few representative profile curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for rep in REPS:
            data = profile_records[rep["name"]]
            keys = list(data.keys())
            # Pick 6 slots: 3 narrowest, 3 widest plug-in
            sub = df[df.rep == rep["name"]].sort_values("boot_width")
            picks = list(sub.head(3).itertuples()) + list(sub.tail(3).itertuples())
            fig, axes = plt.subplots(2, 3, figsize=(12, 7))
            axes = axes.flatten()
            for ax, row in zip(axes, picks):
                pkey = (row.side, row.class_k, row.predictor_j)
                if pkey not in data:
                    continue
                v = data[pkey]["v_grid"]
                ll = data[pkey]["ll"]
                ll_max = data[pkey]["llmax"]
                ax.plot(v, ll, "k-", linewidth=1.4)
                ax.axhline(ll_max - 1.92, color="gray", linestyle=":",
                           linewidth=1.0, label="chi-sq 0.95 / 2")
                ax.axvline(row.true, color="red", linewidth=1.5,
                           label="truth")
                ax.axvline(row.hat, color="blue", linestyle="--",
                           linewidth=1.0, label="hat")
                ax.axvspan(row.plugin_lo, row.plugin_hi, alpha=0.10,
                           color="green", label="plug-in 95%")
                ax.axvspan(row.boot_lo, row.boot_hi, alpha=0.10,
                           color="orange", label="boot 95%")
                if not (np.isnan(row.profile_lo) or np.isnan(row.profile_hi)):
                    ax.axvspan(row.profile_lo, row.profile_hi, alpha=0.10,
                               color="purple", label="profile 95%")
                ax.set_title(f"{row.side} k={row.class_k} j={row.predictor_j}",
                             fontsize=9)
                ax.tick_params(labelsize=8)
                if ax is axes[0]:
                    ax.legend(fontsize=7, loc="lower center")
            plt.suptitle(f"{rep['name']}: profile-LL curves with 3 CI overlays",
                         fontsize=11)
            plt.tight_layout()
            fig.savefig(f"{OUT_DIR}/{rep['name']}_profile_curves.pdf",
                        bbox_inches="tight")
            fig.savefig(f"{OUT_DIR}/{rep['name']}_profile_curves.png",
                        bbox_inches="tight", dpi=140)
            plt.close(fig)
        print(f"Saved plots in {OUT_DIR}/", flush=True)
    except ImportError:
        print("matplotlib not available", flush=True)


if __name__ == "__main__":
    main()
