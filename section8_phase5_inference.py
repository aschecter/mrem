"""Section 8 (Study 3) Phase 5: class-conditional SEs + joint Wald +
pairwise contrasts + forest plot, applying the diagnostic kit of Section 5.8.

Direct adaptation of section7_phase5.py with Wikipedia paths/predictors.

Outputs:
  - section8_outputs/phase5_class_conditional_ses.csv
  - section8_outputs/phase5_pooled_ses.csv
  - section8_outputs/phase5_joint_wald_K{K_selected}.csv
  - section8_outputs/phase5_pairwise_diffs_K{K_selected}.csv
  - MISQ Draft/figures/study3_forest_K{K_selected}.{pdf,png}
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
import mrem_simulate as ms
from section7_phase2 import build_clogit
from section7_phase5 import signif_code, signif_code_chi2, ordered_preds_for_tests

OUT_DIR = "section8_outputs"
RIDGE = 1e-4
K_SELECTED = None  # auto-select smallest K reaching BIC minimum (set below)

CHOICE_PREDS = ["actor_prior_on_article", "others_recent_on_article",
                "article_age_days"]
INIT_PREDS = ["actor_log_total", "actor_log_recent"]

DISPLAY_NAME = {
    "actor_prior_on_article":   "Editor's prior edits on article",
    "others_recent_on_article": "Others' recent edits on article (7d)",
    "article_age_days":         "Article age (log days)",
    "actor_log_total":          "Editor's log prior total edits",
    "actor_log_recent":         "Editor's log recent edits (7d)",
}


def main():
    print("Loading phase3 fits + phase2 data ...", flush=True)
    fits = pd.read_pickle(f"{OUT_DIR}/phase3_fits.pkl")
    pooled = pd.read_pickle(f"{OUT_DIR}/phase3_pooled.pkl")
    choice_rows = pd.read_parquet(f"{OUT_DIR}/choice_rows.parquet")
    init_rows = pd.read_parquet(f"{OUT_DIR}/init_rows.parquet")
    if "label" not in choice_rows.columns:
        choice_rows["label"] = "editor"
    if "label" not in init_rows.columns:
        init_rows["label"] = "editor"
    summary = pd.read_csv(f"{OUT_DIR}/phase3_summary.csv")

    # Auto-select K = lowest BIC if not pinned manually
    global K_SELECTED
    if K_SELECTED is None:
        K_SELECTED = int(summary.loc[summary.BIC.idxmin(), "K"])
        print(f"  auto-selected K = {K_SELECTED} (lowest BIC)", flush=True)

    # Rebuild CondLogitData (union actor mapping) - same as phase 3
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    n_actors_total = len(all_actors)

    cd_choice, _, _ = build_clogit(choice_rows, CHOICE_PREDS, "event_id", "chosen")
    df_c = choice_rows.copy().reset_index(drop=True)
    df_c["g"] = pd.Categorical(df_c["event_id"], ordered=True).codes
    df_c = df_c.iloc[np.argsort(df_c["g"].values, kind="mergesort")].reset_index(drop=True)
    df_c["dev_idx_union"] = df_c["contributor"].map(actor_to_idx).astype(int)
    cd_choice = mc.CondLogitData(
        X=cd_choice.X, offsets=cd_choice.offsets,
        chosen_idx=cd_choice.chosen_idx,
        group_dev=df_c["dev_idx_union"].values[cd_choice.chosen_idx],
        n_groups=cd_choice.G, n_predictors=cd_choice.P,
        n_devs=n_actors_total, predictor_names=cd_choice.predictor_names,
    )
    cd_init, _, _ = build_clogit(init_rows, INIT_PREDS, "event_id", "is_initiator")
    df_i = init_rows.copy().reset_index(drop=True)
    df_i["g"] = pd.Categorical(df_i["event_id"], ordered=True).codes
    df_i = df_i.iloc[np.argsort(df_i["g"].values, kind="mergesort")].reset_index(drop=True)
    df_i["dev_idx_union"] = df_i["contributor"].map(actor_to_idx).astype(int)
    cd_init = mc.CondLogitData(
        X=cd_init.X, offsets=cd_init.offsets, chosen_idx=cd_init.chosen_idx,
        group_dev=df_i["dev_idx_union"].values[cd_init.chosen_idx],
        n_groups=cd_init.G, n_predictors=cd_init.P,
        n_devs=n_actors_total, predictor_names=cd_init.predictor_names,
    )

    # Pooled K=1 SEs
    print("\n=== Pooled (K=1) SEs ===", flush=True)
    pb = np.asarray(pooled["pooled_beta_choice"])
    pa = np.asarray(pooled["pooled_beta_init"])
    se_b = ms.cluster_robust_se_weighted_side(cd_choice, pb,
                                              np.ones(cd_choice.G), ridge=RIDGE)
    se_a = ms.cluster_robust_se_weighted_side(cd_init, pa,
                                              np.ones(cd_init.G), ridge=RIDGE)
    pooled_rows = []
    for j, n in enumerate(CHOICE_PREDS):
        z = pb[j] / se_b[j] if se_b[j] > 0 else 0.0
        pooled_rows.append(dict(side="choice", predictor=n,
                                beta=float(pb[j]), se=float(se_b[j]),
                                z=float(z), sig=signif_code(z)))
        print(f"  pooled choice {n:32s} {pb[j]:+.4f}  SE {se_b[j]:.4f}  z {z:+.2f}",
              flush=True)
    for j, n in enumerate(INIT_PREDS):
        z = pa[j] / se_a[j] if se_a[j] > 0 else 0.0
        pooled_rows.append(dict(side="init", predictor=n,
                                beta=float(pa[j]), se=float(se_a[j]),
                                z=float(z), sig=signif_code(z)))
        print(f"  pooled init   {n:32s} {pa[j]:+.4f}  SE {se_a[j]:.4f}  z {z:+.2f}",
              flush=True)
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(f"{OUT_DIR}/phase5_pooled_ses.csv", index=False)

    # Class-conditional SEs for K = 2, 3, 4
    all_rows = []
    for K in (2, 3, 4):
        fit = fits.get(K)
        if fit is None or isinstance(fit, dict):
            continue
        print(f"\n=== Class-conditional SEs for K={K} ===", flush=True)
        t1 = time.time()
        se_b_k, se_a_k = ms.mrem_class_conditional_ses(cd_choice, cd_init, fit,
                                                        ridge=RIDGE)
        print(f"  done in {time.time()-t1:.0f}s", flush=True)
        for k in range(K):
            n_in_class = int((fit.responsibilities.argmax(axis=1) == k).sum())
            for j, n in enumerate(CHOICE_PREDS):
                b = float(fit.betas[j, k]); s = float(se_b_k[j, k])
                z = b / s if s > 0 else 0.0
                all_rows.append(dict(K=K, class_k=k, pi=float(fit.pi[k]),
                                     hard_n=n_in_class, side="choice",
                                     predictor=n,
                                     beta=b, se=s, z=z, sig=signif_code(z)))
            for j, n in enumerate(INIT_PREDS):
                b = float(fit.alphas[j, k]); s = float(se_a_k[j, k])
                z = b / s if s > 0 else 0.0
                all_rows.append(dict(K=K, class_k=k, pi=float(fit.pi[k]),
                                     hard_n=n_in_class, side="init",
                                     predictor=n,
                                     beta=b, se=s, z=z, sig=signif_code(z)))
    df = pd.DataFrame(all_rows)
    df.to_csv(f"{OUT_DIR}/phase5_class_conditional_ses.csv", index=False)

    # Joint Wald + pairwise at K = K_SELECTED
    from scipy import stats as sps
    sub = df[df.K == K_SELECTED].copy()
    print(f"\n=== Joint Wald + pairwise at K={K_SELECTED} ===", flush=True)
    joint_rows = []; pair_rows = []
    for side, pred in ordered_preds_for_tests(cd_choice, cd_init):
        rec = sub[(sub.side == side) & (sub.predictor == pred)].sort_values("class_k")
        betas = rec.beta.values; ses = rec.se.values
        w = 1.0 / np.maximum(ses ** 2, 1e-12)
        beta_bar = float((betas * w).sum() / w.sum())
        W = float(((betas - beta_bar) ** 2 * w).sum())
        df_joint = K_SELECTED - 1
        p_joint = float(1.0 - sps.chi2.cdf(W, df=df_joint))
        joint_rows.append(dict(side=side, predictor=pred,
                                wald_chi2=W, df=df_joint, p_value=p_joint,
                                sig=signif_code_chi2(W, df_joint),
                                beta_bar=beta_bar))
        K_int = len(betas)
        for k1 in range(K_int):
            for k2 in range(k1 + 1, K_int):
                d = float(betas[k1] - betas[k2])
                se_d = float(np.sqrt(ses[k1] ** 2 + ses[k2] ** 2))
                z = d / se_d if se_d > 0 else 0.0
                p = float(2 * (1 - sps.norm.cdf(abs(z))))
                pair_rows.append(dict(side=side, predictor=pred,
                                       k1=k1, k2=k2,
                                       beta_k1=float(betas[k1]),
                                       beta_k2=float(betas[k2]),
                                       diff=d, se_diff=se_d,
                                       z=float(z), p_value=p,
                                       sig=signif_code(z)))
    joint_df = pd.DataFrame(joint_rows)
    pair_df = pd.DataFrame(pair_rows)
    print(joint_df.to_string(index=False), flush=True)
    joint_df.to_csv(f"{OUT_DIR}/phase5_joint_wald_K{K_SELECTED}.csv", index=False)
    pair_df.to_csv(f"{OUT_DIR}/phase5_pairwise_diffs_K{K_SELECTED}.csv",
                   index=False)

    # Forest plot at K_SELECTED with per-predictor panels + pooled reference
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Order classes by population share (descending)
        K = K_SELECTED
        rec = sub[sub.predictor == CHOICE_PREDS[0]].sort_values("pi",
                                                                 ascending=False)
        narrative_order = rec.class_k.astype(int).tolist()
        narrative_label = {int(k): f"Class {int(k)} (n={int(rec[rec.class_k==k].hard_n.iloc[0])})"
                           for k in narrative_order}
        palette = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a", "#666666"]
        narrative_color = {k: palette[i % len(palette)]
                           for i, k in enumerate(narrative_order)}

        ordered = [("choice", p) for p in CHOICE_PREDS] + \
                  [("init", p) for p in INIT_PREDS]
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
        axes_flat = axes.flatten()

        n_rows = 1 + len(narrative_order)
        y_positions = list(range(n_rows - 1, -1, -1))
        for panel_idx, (side, pred) in enumerate(ordered):
            ax = axes_flat[panel_idx]
            prec = pooled_df[(pooled_df.side == side) & (pooled_df.predictor == pred)].iloc[0]
            p_b = float(prec.beta); p_s = float(prec.se)
            p_z = p_b / p_s if p_s > 0 else 0
            ax.errorbar(p_b, y_positions[0], xerr=1.96 * p_s, fmt='D',
                        color="black", ecolor="black", markersize=7, capsize=4,
                        linewidth=1.4,
                        markerfacecolor="black" if abs(p_z) > 1.96 else "white",
                        markeredgecolor="black", markeredgewidth=1.4,
                        zorder=5)
            for k_idx, k_raw in enumerate(narrative_order):
                r = sub[(sub.class_k == k_raw) & (sub.side == side)
                        & (sub.predictor == pred)]
                if r.empty:
                    continue
                b = float(r.beta.iloc[0]); s = float(r.se.iloc[0])
                z = float(r.z.iloc[0])
                col = narrative_color[k_raw]
                ax.errorbar(b, y_positions[k_idx + 1], xerr=1.96 * s, fmt='o',
                            color=col, ecolor=col, markersize=7, capsize=4,
                            linewidth=1.4,
                            markerfacecolor=col if abs(z) > 1.96 else "white",
                            markeredgecolor=col, markeredgewidth=1.4)
            ax.axvline(0, color="gray", linestyle="--", linewidth=0.7, zorder=1)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(["Pooled (K=1)"]
                               + [narrative_label[k] for k in narrative_order],
                               fontsize=8.5)
            ax.set_ylim(-0.6, n_rows - 0.4)
            ax.set_title(DISPLAY_NAME.get(pred, pred), fontsize=9.5, pad=5)
            ax.tick_params(axis="x", labelsize=8.5)
            ax.text(0.02, 0.97, side, transform=ax.transAxes,
                    fontsize=7.5, fontweight="bold", color="#666",
                    ha="left", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="#bbbbbb", lw=0.4))

        ax_leg = axes_flat[5]
        ax_leg.axis("off")
        handles = [plt.Line2D([0], [0], marker='D', color='w',
                              markerfacecolor='black', markeredgecolor='black',
                              markersize=8, label='Pooled (K=1)')]
        for k in narrative_order:
            handles.append(plt.Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=narrative_color[k],
                                      markeredgecolor=narrative_color[k],
                                      markersize=8,
                                      label=narrative_label[k]))
        handles.append(plt.Line2D([0], [0], marker='o', color='w',
                                  markerfacecolor='white',
                                  markeredgecolor='#555', markersize=8,
                                  label='Open marker: |z| < 1.96'))
        ax_leg.legend(handles=handles, loc='center', fontsize=9.5,
                      frameon=True, framealpha=0.95, title='Class',
                      title_fontsize=10)
        fig.suptitle(f"K={K_SELECTED} class-conditional response functions "
                      f"(WikiProject Medicine, 2023), by predictor",
                      fontsize=11.5, y=1.00)
        fig.supxlabel("Standardized coefficient (95% cluster-robust CI)",
                      fontsize=10, y=-0.01)
        plt.tight_layout(rect=(0, 0, 1, 0.97))
        figures_dir = os.path.join("..", "MISQ Draft", "figures")
        os.makedirs(figures_dir, exist_ok=True)
        fig.savefig(os.path.join(figures_dir, f"study3_forest_K{K_SELECTED}.pdf"),
                    bbox_inches="tight")
        fig.savefig(os.path.join(figures_dir, f"study3_forest_K{K_SELECTED}.png"),
                    bbox_inches="tight", dpi=160)
        plt.close(fig)
        print(f"\nSaved figures/study3_forest_K{K_SELECTED}.pdf and .png",
              flush=True)
    except ImportError:
        print("  matplotlib not available; skipping forest plot", flush=True)


if __name__ == "__main__":
    main()
