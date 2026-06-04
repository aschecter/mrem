"""Section 8 (Study 3) Phase 4: class recovery against editor benchmarks.

For each K in {2, 3, 4}, compute ARI / NMI / accuracy / F1 of the
recovered latent partition against each external editor benchmark
(bot, sysop, autoconfirmed, registration-tenure tier, edit-count tier).
Direct parallel to section7_phase4.py.

Outputs:
  - section8_outputs/phase4_metrics.csv: one row per (K, benchmark) with
    recovery metrics
  - section8_outputs/phase4_confusion.csv: one row per (K, class, benchmark)
    with class-x-benchmark confusion counts and dominant-benchmark label
"""
from __future__ import annotations
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd

OUT_DIR = "section8_outputs"


def _contingency(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (table, a_classes, b_classes). table[i, j] = count of items
    with a==a_classes[i] and b==b_classes[j]."""
    a_cls = np.array(sorted(pd.unique(a)))
    b_cls = np.array(sorted(pd.unique(b)))
    a_idx = {v: i for i, v in enumerate(a_cls)}
    b_idx = {v: i for i, v in enumerate(b_cls)}
    tbl = np.zeros((len(a_cls), len(b_cls)), dtype=np.int64)
    for x, y in zip(a, b):
        tbl[a_idx[x], b_idx[y]] += 1
    return tbl, a_cls, b_cls


def adjusted_rand_score(a, b) -> float:
    """ARI from a contingency table (Hubert-Arabie formulation)."""
    a = np.asarray(a); b = np.asarray(b)
    if len(a) == 0:
        return 0.0
    tbl, _, _ = _contingency(a, b)
    n = a.shape[0]
    nij = (tbl * (tbl - 1) // 2).sum()
    a_sum = tbl.sum(axis=1); b_sum = tbl.sum(axis=0)
    a_choose = (a_sum * (a_sum - 1) // 2).sum()
    b_choose = (b_sum * (b_sum - 1) // 2).sum()
    n_choose = n * (n - 1) // 2
    expected = a_choose * b_choose / n_choose if n_choose > 0 else 0
    max_index = (a_choose + b_choose) / 2
    if max_index == expected:
        return 0.0
    return float((nij - expected) / (max_index - expected))


def normalized_mutual_info_score(a, b) -> float:
    """NMI (arithmetic-mean normalization, matches sklearn default
    behavior when average_method='arithmetic')."""
    a = np.asarray(a); b = np.asarray(b)
    if len(a) == 0:
        return 0.0
    tbl, _, _ = _contingency(a, b)
    n = a.shape[0]
    pi = tbl.sum(axis=1) / n
    pj = tbl.sum(axis=0) / n
    pij = tbl / n
    # MI = sum pij * log(pij / (pi*pj))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.log(np.where(pij > 0, pij / np.outer(pi, pj), 1.0))
    mi = float((pij * log_term).sum())
    # entropies
    def _h(p):
        p = p[p > 0]
        return -float((p * np.log(p)).sum())
    ha = _h(pi); hb = _h(pj)
    denom = 0.5 * (ha + hb)
    return mi / denom if denom > 0 else 0.0


def f1_score_binary(y_true, y_pred) -> float:
    """Binary F1 with positive class = 1."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    prec = tp / (tp + fp); rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def tenure_tier(reg_str: str, ref_date: datetime) -> str:
    """Bucket registration tenure into tiers as of ref_date."""
    if not reg_str:
        return "unknown"
    try:
        reg = datetime.fromisoformat(reg_str.replace("Z", "+00:00"))
    except Exception:
        return "unknown"
    years = (ref_date - reg).days / 365.25
    if years >= 10:
        return "veteran_10plus"
    if years >= 5:
        return "experienced_5_10"
    if years >= 1:
        return "established_1_5"
    return "newcomer_lt1"


def editcount_tier(ec: int) -> str:
    if ec >= 100_000:
        return "100k_plus"
    if ec >= 10_000:
        return "10k_to_100k"
    if ec >= 1_000:
        return "1k_to_10k"
    return "lt_1k"


def main():
    print("Loading phase3 fits + active events + editor labels ...", flush=True)
    fits = pd.read_pickle(f"{OUT_DIR}/phase3_fits.pkl")
    events = pd.read_parquet(f"{OUT_DIR}/active_events.parquet")
    editor_lab = pd.read_parquet(f"{OUT_DIR}/editor_label.parquet")

    # Union actor index (must match Phase 3 build)
    choice_rows = pd.read_parquet(f"{OUT_DIR}/choice_rows.parquet")
    init_rows = pd.read_parquet(f"{OUT_DIR}/init_rows.parquet")
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    print(f"  union actors: {len(all_actors):,}", flush=True)

    # Build benchmark labels per actor in the union order
    ref_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ed_lookup = editor_lab.set_index("user").to_dict("index")
    bench = []
    for u in all_actors:
        m = ed_lookup.get(u, {})
        bench.append(dict(
            user=u,
            bot=int(bool(m.get("is_bot_any", False))),
            sysop=int(bool(m.get("is_sysop", False))),
            autoconfirmed=int(bool(m.get("is_autoconfirmed", False))),
            tenure_tier=tenure_tier(m.get("registration", ""), ref_date),
            ec_tier=editcount_tier(int(m.get("editcount", 0) or 0)),
        ))
    bench_df = pd.DataFrame(bench)
    print(f"  benchmark distribution:")
    print(f"    bot=1: {bench_df.bot.sum():,}", flush=True)
    print(f"    sysop=1: {bench_df.sysop.sum():,}", flush=True)
    print(f"    autoconfirmed=1: {bench_df.autoconfirmed.sum():,}", flush=True)
    print(f"    tenure_tier: \n{bench_df.tenure_tier.value_counts().to_string()}",
          flush=True)
    print(f"    ec_tier: \n{bench_df.ec_tier.value_counts().to_string()}",
          flush=True)

    metric_rows = []
    conf_rows = []
    BENCHMARKS = ["bot", "sysop", "autoconfirmed", "tenure_tier", "ec_tier"]
    for K in sorted(fits.keys()):
        if K < 2:
            continue
        fit = fits[K]
        resp = fit.responsibilities if hasattr(fit, "responsibilities") else fit["responsibilities"]
        pi = fit.pi if hasattr(fit, "pi") else fit["pi"]
        hard = np.asarray(resp).argmax(axis=1)
        avg_max = float(np.asarray(resp).max(axis=1).mean())
        for bcol in BENCHMARKS:
            blab = bench_df[bcol].values
            ari = float(adjusted_rand_score(blab, hard))
            nmi = float(normalized_mutual_info_score(blab, hard))
            if set(np.unique(blab)) <= {0, 1}:
                # Binary benchmark: best-aligned accuracy + F1
                cls_to_lab = {}
                for k in range(K):
                    mask = hard == k
                    if mask.sum() == 0:
                        cls_to_lab[k] = 0; continue
                    cls_to_lab[k] = int((blab[mask] == 1).mean() >= 0.5)
                pred = np.array([cls_to_lab[c] for c in hard])
                acc = float((pred == blab).mean())
                f1 = float(f1_score_binary(blab, pred))
            else:
                acc = np.nan; f1 = np.nan
            metric_rows.append(dict(K=K, benchmark=bcol,
                                     ARI=ari, NMI=nmi,
                                     accuracy=acc, F1_pos=f1,
                                     avg_max_posterior=avg_max))
            # Confusion: counts of benchmark==value per class
            for k in range(K):
                mask = hard == k
                vc = pd.Series(blab[mask]).value_counts().to_dict()
                conf_rows.append(dict(
                    K=K, benchmark=bcol, class_idx=k,
                    pi=float(pi[k]), hard_n=int(mask.sum()),
                    counts=str(vc),
                    dominant_value=str(pd.Series(blab[mask]).mode().iloc[0]
                                       if mask.any() else "n/a"),
                ))

    metric_df = pd.DataFrame(metric_rows)
    conf_df = pd.DataFrame(conf_rows)
    print(f"\n=== Class recovery metrics by (K, benchmark) ===", flush=True)
    with pd.option_context("display.float_format", "{:.3f}".format,
                           "display.width", 180):
        print(metric_df.to_string(index=False), flush=True)
    metric_df.to_csv(f"{OUT_DIR}/phase4_metrics.csv", index=False)
    conf_df.to_csv(f"{OUT_DIR}/phase4_confusion.csv", index=False)
    print(f"\nSaved phase4_metrics.csv and phase4_confusion.csv", flush=True)


if __name__ == "__main__":
    main()
