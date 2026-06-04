"""Smoke test: verify pipeline runs end-to-end on a small subset."""
import sys, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mrem_oss as mo
import mrem_core as mc

CHOICE_PATH = "oss_dev_pr_choice_dataset_burnin.parquet"
EVENTS_PATH = "oss_dev_pr_events_with_histories_burnin.parquet"

t0 = time.time()
print("Loading parquet ...")
choice_df = pq.read_table(CHOICE_PATH).to_pandas()
events_df = pq.read_table(EVENTS_PATH).to_pandas()
print(f"  loaded in {time.time()-t0:.1f}s")

# Subset to top-N most active developers
top_devs = events_df["developer"].value_counts().head(150).index.tolist()
events_df = events_df[events_df["developer"].isin(top_devs)]
choice_df = choice_df[choice_df["developer"].isin(top_devs)]
print(f"After subsetting: {choice_df.shape}, {events_df.shape}")

t0 = time.time()
choice_df = mo.respec_choice(choice_df)
events_df = mo.respec_events(events_df)
print(f"  respec done in {time.time()-t0:.1f}s")

common_devs = sorted(set(choice_df["developer"]) & set(events_df["developer"]))
print(f"common devs: {len(common_devs)}")

t0 = time.time()
choice_data, choice_dat = mo.build_choice_data(choice_df, common_devs, common_devs)
print(f"  built choice in {time.time()-t0:.1f}s: G={choice_data.G}, P={choice_data.P}, D={choice_data.D}")

t0 = time.time()
init_data, init_dat = mo.build_init_data(events_df, common_devs, common_devs)
print(f"  built init in {time.time()-t0:.1f}s: G={init_data.G}, P={init_data.P}, D={init_data.D}")

print("\nFitting pooled (K=1)...")
t0 = time.time()
pb, pa = mc.fit_pooled_init(choice_data, init_data, ridge=1e-4)
print(f"  done in {time.time()-t0:.1f}s")
print("Pooled choice betas:")
for n, v in zip(choice_data.predictor_names, pb):
    print(f"  {n:40s} {v:+.3f}")
print("Pooled init alphas:")
for n, v in zip(init_data.predictor_names, pa):
    print(f"  {n:40s} {v:+.3f}")

print("\nFitting K=2 (1 start, 30 max iter)...")
t0 = time.time()
fit2 = mc.run_em_multistart(choice_data, init_data, K=2,
                            pooled_beta=pb, pooled_alpha=pa,
                            n_starts=1, max_iter=30, tol=1e-4,
                            init_noise_sd=0.20, seed=42, verbose=True)
print(f"  done in {time.time()-t0:.1f}s, ll={fit2.obs_loglik:.3f}, conv={fit2.converged}, iter={fit2.n_iter}")
print(f"  pi: {fit2.pi}")
print("SMOKE TEST PASSED")
