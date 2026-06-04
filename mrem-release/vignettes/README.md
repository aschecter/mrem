# Vignettes

## `getting_started.py`

A minimal, self-contained walkthrough of fitting a Mixture Relational Event
Model (MREM). It builds a tiny synthetic two-class dataset, fits the pooled
("flat") baseline, fits the MREM with `K=2`, and reads out the class-conditional
coefficients and latent class memberships. No external data is required.

Run it after installing the core dependencies (`pip install -r requirements.txt`):

```bash
python vignettes/getting_started.py
```

Expected output (values are deterministic given the fixed seeds):

```
Flat REM (pooled K=1):
  choice beta on x = -0.016   (true classes are -0.6 and +0.6)

MREM (K=2):
  converged = True in 5 iterations
  class shares (pi)       = [0.5, 0.5]
  class 0 choice beta     = -0.607
  class 1 choice beta     = +0.575
  recovered membership ARI vs truth = 1.000  (1.0 = perfect)
```

The point: the flat model reports ~0 on `x`, but the MREM recovers two opposing
class-conditional mechanisms and the actors that follow each. For the full
worked illustration used in the paper (Section 4), see `illustration_toy.py` in
the repository root.
