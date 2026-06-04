"""
Section 7 (Study 2) Phase 4: class recovery analysis vs the observed bot/human
label, for the respecified two-part MREM at K = 2, 3, 4.

Outputs:
  section7_outputs/phase4_metrics.csv   -- ARI, F1, confusion-style summary
  section7_outputs/phase4_confusion.csv -- full class x label contingency tables
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score,
    f1_score, classification_report,
)

OUT_DIR = "section7_outputs"


def main():
    print("Loading section7_outputs/phase3_fits.pkl ...", flush=True)
    fits = pd.read_pickle(f"{OUT_DIR}/phase3_fits.pkl")
    d = pd.read_pickle(f"{OUT_DIR}/oss_data.pkl")
    init_rows = d["init_rows"]
    # Build the same union actor index used in Phase 3
    choice_rows = d["choice_rows"]
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_label = (
        init_rows.drop_duplicates("contributor").set_index("contributor")["label"]
        .reindex(all_actors).values
    )
    n_actors = len(all_actors)
    label_int = np.array([1 if l == "bot" else 0 for l in actor_label], dtype=int)
    print(f"  union actors: {n_actors}", flush=True)
    print(f"    bots (label=1):    {(label_int == 1).sum()}", flush=True)
    print(f"    humans (label=0):  {(label_int == 0).sum()}", flush=True)

    metric_rows = []
    conf_rows = []
    for K in sorted(fits.keys()):
        if K < 2:
            continue
        fit = fits[K]
        # Some keys are dict-style (K=1 stub) vs MREMFit dataclass
        if hasattr(fit, 'responsibilities'):
            resp = np.asarray(fit.responsibilities)
        else:
            resp = np.asarray(fit['responsibilities'])
        hard = resp.argmax(axis=1)
        ari = adjusted_rand_score(label_int, hard)
        nmi = normalized_mutual_info_score(label_int, hard)
        avg_max = float(resp.max(axis=1).mean())
        # Best-aligned F1: map each class to its dominant label, then compute
        class_to_label = {}
        for k in range(K):
            mask = hard == k
            if mask.sum() == 0:
                class_to_label[k] = 0
                continue
            class_to_label[k] = int((label_int[mask] == 1).mean() >= 0.5)
        pred_label = np.array([class_to_label[c] for c in hard])
        f1 = f1_score(label_int, pred_label, average='binary')
        acc = float((pred_label == label_int).mean())
        metric_rows.append(dict(
            K=K, ARI=ari, NMI=nmi, accuracy=acc, F1_bot=f1,
            avg_max_posterior=avg_max,
        ))
        # Confusion matrix (class x label) with raw counts
        for k in range(K):
            mask = hard == k
            n_h = int(((label_int == 0) & mask).sum())
            n_b = int(((label_int == 1) & mask).sum())
            conf_rows.append(dict(
                K=K, class_idx=k, pi=float(fit['pi'][k] if isinstance(fit, dict) else fit.pi[k]),
                hard_n=int(mask.sum()),
                n_humans=n_h, n_bots=n_b,
                share_bot=n_b / max(1, n_h + n_b),
                dominant_label=("bot" if n_b >= n_h else "human"),
            ))

    metric_df = pd.DataFrame(metric_rows)
    conf_df = pd.DataFrame(conf_rows)

    print("\nClass-recovery metrics vs bot/human label:", flush=True)
    print(metric_df.to_string(index=False), flush=True)
    print("\nClass x label confusion (counts of actors):", flush=True)
    print(conf_df.to_string(index=False), flush=True)

    metric_df.to_csv(f"{OUT_DIR}/phase4_metrics.csv", index=False)
    conf_df.to_csv(f"{OUT_DIR}/phase4_confusion.csv", index=False)
    print(f"\nSaved {OUT_DIR}/phase4_metrics.csv and phase4_confusion.csv", flush=True)


if __name__ == "__main__":
    main()
