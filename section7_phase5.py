"""Section 7 (Study 2) Phase 5: class-conditional standard errors and
coefficient forest plot for the K=4 two-part MREM.

Loads the phase 3 fits and the oss_data, rebuilds the CondLogitData objects
exactly as phase 3 did, then computes responsibility-weighted cluster-robust
standard errors for each class-conditional coefficient on both sides via
mrem_simulate.mrem_class_conditional_ses. Outputs a CSV with point estimate,
SE, z, and significance-code per (class, side, predictor) plus a forest plot
PDF and PNG for the K=4 solution.

Class indexing follows the raw EM solution; reordering for narrative
presentation in the paper table is left to the LaTeX.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms
from section7_phase2 import (
    CHOICE_PREDS, INIT_PREDS, build_clogit,
)

OUT_DIR = "section7_outputs"
RIDGE = 1e-4


def signif_code(z: float) -> str:
    az = abs(z)
    if not np.isfinite(az):
        return ""
    if az > 3.291:   # p < 0.001
        return "***"
    if az > 2.576:   # p < 0.01
        return "**"
    if az > 1.960:   # p < 0.05
        return "*"
    return ""


def main():
    print("Loading section7_outputs/oss_data.pkl + phase3_fits.pkl + phase2_pooled.pkl ...",
          flush=True)
    t0 = time.time()
    d = pd.read_pickle(f"{OUT_DIR}/oss_data.pkl")
    fits = pd.read_pickle(f"{OUT_DIR}/phase3_fits.pkl")
    pooled = pd.read_pickle(f"{OUT_DIR}/phase2_pooled.pkl")
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    choice_rows = d["choice_rows"]
    init_rows = d["init_rows"]

    # Rebuild CondLogitData exactly as Phase 3 did (union actor mapping)
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    n_actors_total = len(all_actors)
    print(f"  union actor count: {n_actors_total}", flush=True)

    cd_choice, _, _ = build_clogit(choice_rows, CHOICE_PREDS,
                                    "event_id", "chosen")
    df_c = choice_rows.copy().reset_index(drop=True)
    df_c["g"] = pd.Categorical(df_c["event_id"], ordered=True).codes
    df_c = df_c.iloc[np.argsort(df_c["g"].values, kind="mergesort")
                     ].reset_index(drop=True)
    df_c["dev_idx_union"] = df_c["contributor"].map(actor_to_idx).astype(int)
    cd_choice = mc.CondLogitData(
        X=cd_choice.X, offsets=cd_choice.offsets,
        chosen_idx=cd_choice.chosen_idx,
        group_dev=df_c["dev_idx_union"].values[cd_choice.chosen_idx],
        n_groups=cd_choice.G, n_predictors=cd_choice.P,
        n_devs=n_actors_total, predictor_names=cd_choice.predictor_names,
    )
    cd_init, _, _ = build_clogit(init_rows, INIT_PREDS,
                                  "event_id", "is_initiator")
    df_i = init_rows.copy().reset_index(drop=True)
    df_i["g"] = pd.Categorical(df_i["event_id"], ordered=True).codes
    df_i = df_i.iloc[np.argsort(df_i["g"].values, kind="mergesort")
                     ].reset_index(drop=True)
    df_i["dev_idx_union"] = df_i["contributor"].map(actor_to_idx).astype(int)
    cd_init = mc.CondLogitData(
        X=cd_init.X, offsets=cd_init.offsets, chosen_idx=cd_init.chosen_idx,
        group_dev=df_i["dev_idx_union"].values[cd_init.chosen_idx],
        n_groups=cd_init.G, n_predictors=cd_init.P,
        n_devs=n_actors_total, predictor_names=cd_init.predictor_names,
    )

    # Pooled (K=1) SEs for the forest-plot reference
    print("\n=== Computing pooled (K=1) SEs ===", flush=True)
    pooled_beta = np.asarray(pooled["pooled_beta_choice"], dtype=float)
    pooled_alpha = np.asarray(pooled["pooled_beta_init"], dtype=float)
    pooled_se_b = ms.cluster_robust_se_weighted_side(
        cd_choice, pooled_beta, np.ones(cd_choice.G), ridge=RIDGE)
    pooled_se_a = ms.cluster_robust_se_weighted_side(
        cd_init, pooled_alpha, np.ones(cd_init.G), ridge=RIDGE)
    pooled_rows = []
    for j, name in enumerate(cd_choice.predictor_names):
        z = float(pooled_beta[j] / pooled_se_b[j]) if pooled_se_b[j] > 0 else 0.0
        pooled_rows.append(dict(
            side="choice", predictor=name,
            beta=float(pooled_beta[j]), se=float(pooled_se_b[j]),
            z=z, sig=signif_code(z),
        ))
        print(f"  pooled choice {name:<32s} {pooled_beta[j]:+.4f}  "
              f"SE {pooled_se_b[j]:.4f}  z {z:+.2f}", flush=True)
    for j, name in enumerate(cd_init.predictor_names):
        z = float(pooled_alpha[j] / pooled_se_a[j]) if pooled_se_a[j] > 0 else 0.0
        pooled_rows.append(dict(
            side="init", predictor=name,
            beta=float(pooled_alpha[j]), se=float(pooled_se_a[j]),
            z=z, sig=signif_code(z),
        ))
        print(f"  pooled init   {name:<32s} {pooled_alpha[j]:+.4f}  "
              f"SE {pooled_se_a[j]:.4f}  z {z:+.2f}", flush=True)
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(f"{OUT_DIR}/phase5_pooled_ses.csv", index=False)
    print(f"  saved {OUT_DIR}/phase5_pooled_ses.csv", flush=True)

    # Compute SEs for K = 2, 3, 4
    all_rows = []
    for K in (2, 3, 4):
        fit = fits.get(K)
        if fit is None:
            print(f"  K={K} fit missing, skipping", flush=True)
            continue
        if isinstance(fit, dict):
            # K=1 stub uses dict form; not interesting for class-conditional SE
            continue
        print(f"\n=== Computing class-conditional SEs for K={K} ===", flush=True)
        t1 = time.time()
        se_b, se_a = ms.mrem_class_conditional_ses(cd_choice, cd_init, fit,
                                                    ridge=RIDGE)
        print(f"  SE computation done in {time.time()-t1:.1f}s", flush=True)
        for k in range(K):
            n_actors_in_class = int((fit.responsibilities.argmax(axis=1) == k
                                     ).sum())
            for j, name in enumerate(cd_choice.predictor_names):
                b = float(fit.betas[j, k])
                s = float(se_b[j, k])
                z = b / s if s > 0 else 0.0
                all_rows.append(dict(
                    K=K, class_k=k, pi=float(fit.pi[k]),
                    hard_n=n_actors_in_class,
                    side="choice", predictor=name,
                    beta=b, se=s, z=z, sig=signif_code(z),
                ))
            for j, name in enumerate(cd_init.predictor_names):
                b = float(fit.alphas[j, k])
                s = float(se_a[j, k])
                z = b / s if s > 0 else 0.0
                all_rows.append(dict(
                    K=K, class_k=k, pi=float(fit.pi[k]),
                    hard_n=n_actors_in_class,
                    side="init", predictor=name,
                    beta=b, se=s, z=z, sig=signif_code(z),
                ))

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{OUT_DIR}/phase5_class_conditional_ses.csv", index=False)
    print(f"\nSaved {OUT_DIR}/phase5_class_conditional_ses.csv", flush=True)

    # ------------------------------------------------------------------
    # Joint Wald test and pairwise contrasts for K = 4
    # ------------------------------------------------------------------
    # Under the focal-actor pseudo-likelihood with hard responsibilities,
    # class-k estimates are based on actors fully assigned to class k and the
    # cross-class covariance is approximately zero. We compute:
    #   (a) a per-predictor joint Wald test of H0: beta_1 = beta_2 = ... = beta_K
    #   (b) all C(K,2) pairwise z-tests of H0: beta_k = beta_k'
    # The pairwise SE is sqrt(SE_k^2 + SE_k'^2).
    from scipy import stats as sps
    sub_K4 = df[df.K == 4].copy()
    joint_rows = []
    pair_rows = []
    Kfit = 4
    for side, pred in ordered_preds_for_tests(cd_choice, cd_init):
        rec = sub_K4[(sub_K4.side == side)
                     & (sub_K4.predictor == pred)].sort_values("class_k")
        betas = rec.beta.values
        ses = rec.se.values
        # Joint Wald (Q-statistic): W = sum_k (beta_k - betabar)^2 / SE_k^2
        # with betabar = inverse-variance weighted mean. W ~ chi^2_{K-1}.
        w = 1.0 / np.maximum(ses ** 2, 1e-12)
        beta_bar = float((betas * w).sum() / w.sum())
        W = float(((betas - beta_bar) ** 2 * w).sum())
        df_joint = Kfit - 1
        p_joint = float(1.0 - sps.chi2.cdf(W, df=df_joint))
        joint_rows.append(dict(
            side=side, predictor=pred,
            wald_chi2=W, df=df_joint, p_value=p_joint,
            sig=signif_code_chi2(W, df_joint),
            beta_bar=beta_bar,
        ))
        # Pairwise z-tests
        K_int = len(betas)
        for k1 in range(K_int):
            for k2 in range(k1 + 1, K_int):
                d = betas[k1] - betas[k2]
                se_d = float(np.sqrt(ses[k1] ** 2 + ses[k2] ** 2))
                z = d / se_d if se_d > 0 else 0.0
                p = float(2.0 * (1.0 - sps.norm.cdf(abs(z))))
                pair_rows.append(dict(
                    side=side, predictor=pred,
                    k1=k1, k2=k2,
                    beta_k1=float(betas[k1]), beta_k2=float(betas[k2]),
                    diff=float(d), se_diff=se_d, z=float(z), p_value=p,
                    sig=signif_code(z),
                ))

    joint_df = pd.DataFrame(joint_rows)
    pair_df = pd.DataFrame(pair_rows)
    joint_df.to_csv(f"{OUT_DIR}/phase5_joint_wald_K4.csv", index=False)
    pair_df.to_csv(f"{OUT_DIR}/phase5_pairwise_diffs_K4.csv", index=False)

    print("\n=== K=4 joint Wald test by predictor (H0: all 4 classes equal) ===",
          flush=True)
    with pd.option_context("display.float_format", "{:.3f}".format,
                           "display.width", 180):
        print(joint_df.to_string(index=False), flush=True)

    print("\n=== K=4 pairwise contrasts ===", flush=True)
    with pd.option_context("display.float_format", "{:.3f}".format,
                           "display.width", 200, "display.max_rows", None):
        print(pair_df.to_string(index=False), flush=True)


def ordered_preds_for_tests(cd_choice, cd_init):
    """Yield (side, predictor) pairs in display order."""
    for p in cd_choice.predictor_names:
        yield ("choice", p)
    for p in cd_init.predictor_names:
        yield ("init", p)


def signif_code_chi2(stat, df):
    from scipy import stats as sps
    p = float(1.0 - sps.chi2.cdf(stat, df=df))
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

    # Print a focused K=4 table for paper insertion
    sub = df[df.K == 4].copy()
    print(f"\n=== K=4 class-conditional coefficients with SEs ===", flush=True)
    with pd.option_context("display.float_format", "{:.3f}".format,
                           "display.width", 220, "display.max_columns", 20):
        print(sub.to_string(index=False), flush=True)

    # Forest plot for K=4 with per-predictor panels (independent x-axis
    # scales) and pooled K=1 reference in black.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Narrative order: from population share descending
        narrative_order = [0, 3, 2, 1]
        narrative_label = {
            0: "Class 0 (human-dominant)",
            3: "Class 3 (mixed)",
            2: "Class 2 (bot-dominant)",
            1: "Class 1 (extreme auto.)",
        }
        narrative_color = {
            0: "#1b9e77",  # green
            3: "#7570b3",  # purple
            2: "#d95f02",  # orange
            1: "#e7298a",  # magenta
        }
        display_name = {
            "actor_prior_on_target":   "Actor's prior engagement on target",
            "others_recent_on_target": "Others' recent activity on target (7d)",
            "target_age_days":         "Target age (log days)",
            "actor_log_total":         "Actor's log prior total activity",
            "actor_log_recent":        "Actor's log recent activity (7d)",
        }
        # Display order: 3 choice predictors first, then 2 init
        ordered_preds = [
            ("choice", "actor_prior_on_target"),
            ("choice", "others_recent_on_target"),
            ("choice", "target_age_days"),
            ("init",   "actor_log_total"),
            ("init",   "actor_log_recent"),
        ]
        # 2 rows x 3 cols: 5 predictor panels + 1 legend panel
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
        axes_flat = axes.flatten()

        # Y positions: classes top to bottom (narrative order), pooled at top.
        # We want the visual order from top to bottom:
        #   Pooled (K=1) -- black diamond
        #   Class 0 (human-dominant)
        #   Class 3 (mixed)
        #   Class 2 (bot-dominant)
        #   Class 1 (extreme auto.)
        n_rows_in_panel = 1 + len(narrative_order)   # pooled + 4 classes
        y_positions = list(range(n_rows_in_panel - 1, -1, -1))
        # y_positions[0] is pooled (top), y_positions[i+1] is class i in
        # narrative_order

        for panel_idx, (side, pred) in enumerate(ordered_preds):
            ax = axes_flat[panel_idx]

            # Pooled reference
            pooled_rec = pooled_df[(pooled_df.side == side)
                                   & (pooled_df.predictor == pred)].iloc[0]
            p_b = float(pooled_rec.beta); p_s = float(pooled_rec.se)
            p_z = p_b / p_s if p_s > 0 else 0.0
            ax.errorbar(p_b, y_positions[0], xerr=1.96 * p_s, fmt='D',
                        color="black", ecolor="black", markersize=7,
                        capsize=4, linewidth=1.4,
                        markerfacecolor="black" if abs(p_z) > 1.96 else "white",
                        markeredgecolor="black", markeredgewidth=1.4,
                        zorder=5)

            # Class-conditional estimates
            for k_idx, k_raw in enumerate(narrative_order):
                rec = sub[(sub.class_k == k_raw)
                          & (sub.predictor == pred)]
                if rec.empty:
                    continue
                b = float(rec.beta.iloc[0])
                s = float(rec.se.iloc[0])
                z = float(rec.z.iloc[0])
                col = narrative_color[k_raw]
                filled = abs(z) > 1.96
                ax.errorbar(b, y_positions[k_idx + 1], xerr=1.96 * s, fmt='o',
                            color=col, ecolor=col, markersize=7,
                            capsize=4, linewidth=1.4,
                            markerfacecolor=col if filled else "white",
                            markeredgecolor=col, markeredgewidth=1.4)

            ax.axvline(0, color="gray", linestyle="--", linewidth=0.7, zorder=1)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(
                ["Pooled (K=1)"] + [narrative_label[k] for k in narrative_order],
                fontsize=8.5,
            )
            ax.set_ylim(-0.6, n_rows_in_panel - 0.4)
            ax.set_title(display_name.get(pred, pred), fontsize=9.5, pad=5)
            ax.tick_params(axis="x", labelsize=8.5)
            # Side label as a small annotation in the top-left of the axes
            ax.text(0.02, 0.97, side, transform=ax.transAxes,
                    fontsize=7.5, fontweight="bold", color="#666",
                    ha="left", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="#bbbbbb", lw=0.4))

        # Sixth subplot: legend
        ax_leg = axes_flat[5]
        ax_leg.axis("off")
        legend_handles = []
        # Pooled handle
        legend_handles.append(plt.Line2D(
            [0], [0], marker='D', color='w', markerfacecolor='black',
            markeredgecolor='black', markersize=8, label='Pooled (K=1)'))
        for k_raw in narrative_order:
            col = narrative_color[k_raw]
            legend_handles.append(plt.Line2D(
                [0], [0], marker='o', color='w', markerfacecolor=col,
                markeredgecolor=col, markersize=8,
                label=narrative_label[k_raw]))
        # Significance handle (filled vs open)
        legend_handles.append(plt.Line2D(
            [0], [0], marker='o', color='w', markerfacecolor='white',
            markeredgecolor='#555', markersize=8,
            label='Open marker: |z| < 1.96'))
        ax_leg.legend(handles=legend_handles, loc="center", fontsize=9.5,
                      frameon=True, framealpha=0.95, title="Class",
                      title_fontsize=10)

        fig.suptitle("K=4 class-conditional response functions, by predictor",
                     fontsize=12, y=1.00)
        # Bottom-aligned x-axis label across the figure
        fig.supxlabel("Standardized coefficient (95% cluster-robust CI)",
                      fontsize=10, y=-0.01)
        plt.tight_layout(rect=(0, 0, 1, 0.97))

        figures_dir = os.path.join("..", "MISQ Draft", "figures")
        os.makedirs(figures_dir, exist_ok=True)
        out_pdf = os.path.join(figures_dir, "study2_forest_K4.pdf")
        out_png = os.path.join(figures_dir, "study2_forest_K4.png")
        fig.savefig(out_pdf, bbox_inches="tight")
        fig.savefig(out_png, bbox_inches="tight", dpi=160)
        plt.close(fig)
        print(f"Saved {out_pdf} and {out_png}", flush=True)
    except ImportError:
        print("  matplotlib not available; skipping forest plot", flush=True)


if __name__ == "__main__":
    main()
