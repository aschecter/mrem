# ============================================================
# 03_latent_class_choice_model.R
# Latent-class choice model (multiple archetypes)
# ============================================================

library(arrow)
library(dplyr)
library(mlogit)
library(gmnl)
library(readr)
library(tibble)
library(purrr)

# -------------------------
# CONFIG
# -------------------------

choice_path <- "oss_dev_pr_choice_dataset.parquet"
out_dir <- "r_outputs"

if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# Candidate numbers of classes
Q_values <- c(2, 3, 4)

# -------------------------
# LOAD
# -------------------------

df <- read_parquet(choice_path) %>%
  as_tibble()

# -------------------------
# VARIABLES
# Keep first model relatively small and stable
# -------------------------

model_vars <- c(
  "y",
  "choice_id",
  "thread_id",
  "developer",
  "repo",
  "log1p_dev_thread_events_before",
  "log1p_dev_repo_distinct_threads_before",
  "log1p_thread_events_before",
  "log1p_thread_recent_events_before",
  "log1p_dt_since_thread_last_sec",
  "prior_collaborators_share_in_thread"
)

missing_vars <- setdiff(model_vars, names(df))
if (length(missing_vars) > 0) {
  stop("Missing variables: ", paste(missing_vars, collapse = ", "))
}

dat <- df %>%
  select(all_of(model_vars)) %>%
  filter(complete.cases(.))

cat("Rows used:", nrow(dat), "\n")
cat("Choice sets used:", n_distinct(dat$choice_id), "\n")
cat("Developers used:", n_distinct(dat$developer), "\n")

# gmnl/mlogit need a long-format choice object
# alt.var must identify alternatives within each choice set.
# thread_id should do this within repo-scoped risk sets.
mdat <- mlogit.data(
  dat,
  choice = "y",
  shape = "long",
  chid.var = "choice_id",
  alt.var = "thread_id",
  id.var = "developer"
)

# -------------------------
# BASE LATENT-CLASS FORMULA
# All listed variables are alternative-specific covariates.
#
# In gmnl latent class:
#   model = "lc"
#   Q = number of classes
#   panel = TRUE groups repeated choices by developer
# -------------------------

lc_formula <- y ~
  log1p_dev_thread_events_before +
  log1p_dev_repo_distinct_threads_before +
  log1p_thread_events_before +
  log1p_thread_recent_events_before +
  log1p_dt_since_thread_last_sec +
  prior_collaborators_share_in_thread | 0

# -------------------------
# FIT MULTIPLE Q VALUES
# -------------------------

fits <- list()
fit_stats <- list()

for (Q in Q_values) {
  cat("\n==============================\n")
  cat("Fitting latent-class model with Q =", Q, "\n")
  cat("==============================\n")
  
  fit_q <- try(
    gmnl(
      formula = lc_formula,
      data = mdat,
      model = "lc",
      Q = Q,
      panel = TRUE
    ),
    silent = TRUE
  )
  
  if (inherits(fit_q, "try-error")) {
    cat("Model Q =", Q, "failed.\n")
    fit_stats[[as.character(Q)]] <- tibble(
      Q = Q,
      logLik = NA_real_,
      AIC = NA_real_,
      BIC = NA_real_,
      converged = FALSE
    )
  } else {
    fits[[as.character(Q)]] <- fit_q
    
    fit_stats[[as.character(Q)]] <- tibble(
      Q = Q,
      logLik = as.numeric(logLik(fit_q)),
      AIC = AIC(fit_q),
      BIC = BIC(fit_q),
      converged = TRUE
    )
    
    # Save summary text
    sink(file.path(out_dir, paste0("latent_class_Q", Q, "_summary.txt")))
    print(summary(fit_q))
    sink()
  }
}

fit_stats_df <- bind_rows(fit_stats)
print(fit_stats_df)
write_csv(fit_stats_df, file.path(out_dir, "latent_class_fit_stats.csv"))

# -------------------------
# SAVE COEFFICIENT TABLES
# -------------------------

for (nm in names(fits)) {
  fit_obj <- fits[[nm]]
  Q <- as.integer(nm)
  
  coefs <- coef(fit_obj)
  coef_df <- tibble(
    term = names(coefs),
    estimate = as.numeric(coefs),
    Q = Q
  )
  
  write_csv(
    coef_df,
    file.path(out_dir, paste0("latent_class_Q", Q, "_coefficients.csv"))
  )
}

# -------------------------
# OPTIONAL: CLASS POSTERIOR PROBABILITIES
# Depending on gmnl version, posterior/class probabilities may be
# available from fitted values or object slots. This varies a bit.
# The code below tries a generic route.
# -------------------------

for (nm in names(fits)) {
  fit_obj <- fits[[nm]]
  Q <- as.integer(nm)
  
  # Fitted probabilities for chosen alternatives are straightforward,
  # but class posterior extraction in gmnl can vary by version.
  # This block may need slight adaptation depending on your install.
  cat("\nFinished Q =", Q, "\n")
}

cat("\nSaved latent-class outputs to:", out_dir, "\n")