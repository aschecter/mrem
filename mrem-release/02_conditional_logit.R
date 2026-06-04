# ============================================================
# 02_conditional_logit.R
# Baseline conditional logit for developer -> thread choice
#
# Goal:
#   1) Load choice data
#   2) Create additional diagnostic variables
#   3) Run descriptive comparisons
#   4) Fit hierarchical conditional logit models
#   5) Save model outputs for inspection
#
# Input:
#   oss_dev_pr_choice_dataset.parquet
#
# Output folder:
#   r_outputs_hierarchical
# ============================================================

library(arrow)
library(dplyr)
library(survival)
library(broom)
library(readr)
library(tibble)
library(purrr)
library(stringr)

# -------------------------
# CONFIG
# -------------------------

choice_path <- "oss_dev_pr_choice_dataset.parquet"
out_dir <- "r_outputs_hierarchical"

if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# Threshold for "reactivation" among threads developer has seen before
REACTIVATION_THRESHOLD_HOURS <- 24

# -------------------------
# LOAD
# -------------------------

df <- read_parquet(choice_path) |>
  as_tibble()

cat("Loaded rows:", nrow(df), "\n")
cat("Loaded columns:", ncol(df), "\n")

required_vars <- c(
  "choice_id", "y", "developer", "repo", "thread_id",
  "dev_thread_events_before",
  "dev_repo_events_before",
  "dev_repo_distinct_threads_before",
  "thread_events_before",
  "thread_recent_events_before",
  "thread_distinct_devs_before",
  "prior_collaborators_in_thread",
  "prior_collaborators_share_in_thread",
  "repo_candidate_threads_count",
  "log1p_dev_thread_events_before",
  "log1p_thread_recent_events_before",
  "log1p_thread_events_before",
  "log1p_dt_since_thread_last_sec"
)

missing_vars <- setdiff(required_vars, names(df))
if (length(missing_vars) > 0) {
  stop("Missing required variables: ", paste(missing_vars, collapse = ", "))
}

# -------------------------
# DERIVED VARIABLES
# -------------------------

df <- df |>
  mutate(
    # 1) depth/breadth sharpening
    dev_thread_share_of_repo_before = case_when(
      dev_repo_events_before > 0 ~ dev_thread_events_before / dev_repo_events_before,
      TRUE ~ 0
    ),
    
    # 2) entry vs continuation
    first_time_interaction = as.integer(dev_thread_events_before == 0),
    continued_interaction = as.integer(dev_thread_events_before > 0),
    
    # 3) reactivation vs continuation
    dt_since_thread_last_hours = if_else(
      is.na(log1p_dt_since_thread_last_sec),
      NA_real_,
      exp(log1p_dt_since_thread_last_sec) - 1
    ) / 3600,
    
    is_reactivation = as.integer(
      dev_thread_events_before > 0 &
        !is.na(dt_since_thread_last_hours) &
        dt_since_thread_last_hours > REACTIVATION_THRESHOLD_HOURS
    ),
    
    # 4) raw candidate-set competition
    log1p_repo_candidate_threads_count = log1p(repo_candidate_threads_count),
    
    # 5) absolute collaborator count
    log1p_prior_collaborators_in_thread = log1p(prior_collaborators_in_thread),
    
    # 6) crowding
    log1p_thread_distinct_devs_before = log1p(thread_distinct_devs_before),
    
    # 7) specialization
    log1p_dev_repo_events_before = log1p(dev_repo_events_before),
    log1p_dev_repo_distinct_threads_before = log1p(dev_repo_distinct_threads_before),
    
    # 8) candidate-specific share
    log1p_dev_thread_share_of_repo_before = log1p(dev_thread_share_of_repo_before),
    
    # 9) raw time if missing transform was not in file
    log1p_dt_since_thread_last_sec = log1p(dt_since_thread_last_sec)
  )

# Relative-within-choice variables
choice_means <- df |>
  group_by(choice_id) |>
  summarise(
    mean_thread_events_before = mean(thread_events_before, na.rm = TRUE),
    mean_thread_recent_events_before = mean(thread_recent_events_before, na.rm = TRUE),
    mean_thread_distinct_devs_before = mean(thread_distinct_devs_before, na.rm = TRUE),
    .groups = "drop"
  )

df <- df |>
  left_join(choice_means, by = "choice_id") |>
  mutate(
    thread_events_relative = thread_events_before - mean_thread_events_before,
    thread_recent_events_relative = thread_recent_events_before - mean_thread_recent_events_before,
    thread_distinct_devs_relative = thread_distinct_devs_before - mean_thread_distinct_devs_before,
    log1p_thread_events_relative_shift = log1p(thread_events_relative - min(thread_events_relative, na.rm = TRUE) + 1),
    log1p_thread_recent_events_relative_shift = log1p(thread_recent_events_relative - min(thread_recent_events_relative, na.rm = TRUE) + 1)
  )

# -------------------------
# BASIC INTEGRITY CHECK
# -------------------------

choice_check <- df |>
  group_by(choice_id) |>
  summarise(n_pos = sum(y), choice_set_size = n(), .groups = "drop")

cat("Choice sets:", nrow(choice_check), "\n")
cat("Bad choice sets (should be 0):", sum(choice_check$n_pos != 1), "\n")
cat("Mean choice set size:", mean(choice_check$choice_set_size), "\n")

# -------------------------
# DIAGNOSTIC COMPARISONS
# -------------------------

compare_vars <- c(
  "dev_thread_events_before",
  "dev_thread_share_of_repo_before",
  "thread_events_before",
  "thread_recent_events_before",
  "thread_distinct_devs_before",
  "prior_collaborators_in_thread",
  "prior_collaborators_share_in_thread",
  "repo_candidate_threads_count",
  "first_time_interaction",
  "is_reactivation"
)

diag_table <- map_dfr(compare_vars, function(v) {
  df |>
    group_by(y) |>
    summarise(
      variable = v,
      n = n(),
      mean = mean(.data[[v]], na.rm = TRUE),
      median = median(.data[[v]], na.rm = TRUE),
      sd = sd(.data[[v]], na.rm = TRUE),
      .groups = "drop"
    )
})

write_csv(diag_table, file.path(out_dir, "diagnostic_comparisons_by_choice.csv"))
print(diag_table)

# Positive-event developer summaries
pos <- df |>
  filter(y == 1)

dev_summary <- pos |>
  group_by(developer) |>
  summarise(
    n_events = n(),
    n_threads = n_distinct(thread_id),
    mean_dev_thread_events_before = mean(dev_thread_events_before, na.rm = TRUE),
    mean_thread_recent_events_before = mean(thread_recent_events_before, na.rm = TRUE),
    mean_prior_collab_share = mean(prior_collaborators_share_in_thread, na.rm = TRUE),
    .groups = "drop"
  )

write_csv(dev_summary, file.path(out_dir, "developer_behavior_summary.csv"))

# -------------------------
# MODEL DATA
# Keep only variables needed for all models
# -------------------------

model_df <- df |>
  select(
    y, choice_id, developer, repo, thread_id,
    log1p_dev_thread_events_before,
    log1p_thread_recent_events_before,
    log1p_thread_events_before,
    log1p_dev_repo_distinct_threads_before,
    prior_collaborators_share_in_thread,
    log1p_dt_since_thread_last_sec,
    log1p_thread_distinct_devs_before,
    log1p_repo_candidate_threads_count,
    log1p_dev_thread_share_of_repo_before,
    first_time_interaction,
    is_reactivation
  ) |>
  filter(complete.cases(across(everything())))

cat("\nRows in model_df:", nrow(model_df), "\n")
cat("Choice sets in model_df:", n_distinct(model_df$choice_id), "\n")

# -------------------------
# HIERARCHICAL MODEL SET
# -------------------------
#
# M1: Inertia only
# M2: Add thread momentum / recency
# M3: Add cumulative thread popularity
# M4: Add social proximity
# M5: Add thread dormancy / time since last event
# M6: Add crowding
# M7: Replace separate depth/breadth with specialization share
# M8: No-recency comparison model
#
# Note:
# dev_repo_distinct_threads_before alone is choice-set constant within stratum
# if developer and repo are fixed within choice_id. So do not include it
# as a standalone main effect in clogit. Use dyadic/alternative-varying versions.
# -------------------------

formulas <- list(
  M1_inertia = y ~
    log1p_dev_thread_events_before +
    strata(choice_id),
  
  M2_add_recency = y ~
    log1p_dev_thread_events_before +
    log1p_thread_recent_events_before +
    strata(choice_id),
  
  M3_add_popularity = y ~
    log1p_dev_thread_events_before +
    log1p_thread_recent_events_before +
    log1p_thread_events_before +
    strata(choice_id),
  
  M4_add_social = y ~
    log1p_dev_thread_events_before +
    log1p_thread_recent_events_before +
    log1p_thread_events_before +
    prior_collaborators_share_in_thread +
    strata(choice_id),
  
  M5_add_time_since_last = y ~
    log1p_dev_thread_events_before +
    log1p_thread_recent_events_before +
    log1p_thread_events_before +
    prior_collaborators_share_in_thread +
    log1p_dt_since_thread_last_sec +
    strata(choice_id),
  
  M6_add_crowding = y ~
    log1p_dev_thread_events_before +
    log1p_thread_recent_events_before +
    log1p_thread_events_before +
    prior_collaborators_share_in_thread +
    log1p_dt_since_thread_last_sec +
    log1p_thread_distinct_devs_before +
    strata(choice_id),
  
  M7_specialization_variant = y ~
    log1p_dev_thread_share_of_repo_before +
    log1p_thread_recent_events_before +
    log1p_thread_events_before +
    prior_collaborators_share_in_thread +
    log1p_dt_since_thread_last_sec +
    log1p_thread_distinct_devs_before +
    strata(choice_id),
  
  M8_no_recency = y ~
    log1p_dev_thread_events_before +
    log1p_thread_events_before +
    prior_collaborators_share_in_thread +
    log1p_dt_since_thread_last_sec +
    log1p_thread_distinct_devs_before +
    strata(choice_id)
)

# -------------------------
# FIT MODELS
# -------------------------

fits <- list()

for (nm in names(formulas)) {
  cat("\n==============================\n")
  cat("Fitting", nm, "\n")
  cat("==============================\n")
  
  fit <- clogit(
    formula = formulas[[nm]],
    data = model_df,
    method = "efron"
  )
  
  fits[[nm]] <- fit
  print(summary(fit))
  
  sink(file.path(out_dir, paste0(nm, "_summary.txt")))
  print(summary(fit))
  sink()
}

# -------------------------
# COEFFICIENT TABLES
# -------------------------

coef_tables <- map2_dfr(
  fits,
  names(fits),
  ~ tidy(.x, conf.int = TRUE, exponentiate = TRUE) |>
    mutate(model = .y) |>
    rename(
      odds_ratio = estimate,
      conf_low = conf.low,
      conf_high = conf.high
    )
)

write_csv(coef_tables, file.path(out_dir, "hierarchical_model_coefficients.csv"))

# -------------------------
# MODEL COMPARISON TABLE
# -------------------------

model_comp <- map2_dfr(
  fits,
  names(fits),
  ~ tibble(
    model = .y,
    n = .x$n,
    events = .x$nevent,
    logLik = as.numeric(logLik(.x)),
    AIC = AIC(.x),
    BIC = BIC(.x),
    concordance = summary(.x)$concordance[1]
  )
)

write_csv(model_comp, file.path(out_dir, "hierarchical_model_comparison.csv"))
print(model_comp)

# Likelihood-ratio comparisons for nested models where appropriate
lr_tests <- tibble(
  comparison = c(
    "M1_vs_M2",
    "M2_vs_M3",
    "M3_vs_M4",
    "M4_vs_M5",
    "M5_vs_M6"
  ),
  test = c(
    anova(fits$M1_inertia, fits$M2_add_recency, test = "Chisq")[2, "P(>|Chi|)"],
    anova(fits$M2_add_recency, fits$M3_add_popularity, test = "Chisq")[2, "P(>|Chi|)"],
    anova(fits$M3_add_popularity, fits$M4_add_social, test = "Chisq")[2, "P(>|Chi|)"],
    anova(fits$M4_add_social, fits$M5_add_time_since_last, test = "Chisq")[2, "P(>|Chi|)"],
    anova(fits$M5_add_time_since_last, fits$M6_add_crowding, test = "Chisq")[2, "P(>|Chi|)"]
  )
)

write_csv(lr_tests, file.path(out_dir, "hierarchical_lr_tests.csv"))
print(lr_tests)

# -------------------------
# OPTIONAL: ENTRY VS CONTINUATION DIAGNOSTICS
# Not separate models yet; just descriptives
# -------------------------

entry_diag <- pos |>
  mutate(
    entry_type = case_when(
      dev_thread_events_before == 0 ~ "first_time_entry",
      is_reactivation == 1 ~ "reactivation",
      TRUE ~ "continuation"
    )
  ) |>
  group_by(entry_type) |>
  summarise(
    n = n(),
    mean_thread_recent = mean(thread_recent_events_before, na.rm = TRUE),
    mean_thread_events = mean(thread_events_before, na.rm = TRUE),
    mean_prior_collab_share = mean(prior_collaborators_share_in_thread, na.rm = TRUE),
    mean_thread_distinct_devs = mean(thread_distinct_devs_before, na.rm = TRUE),
    .groups = "drop"
  )

write_csv(entry_diag, file.path(out_dir, "entry_continuation_diagnostics.csv"))
print(entry_diag)

# -------------------------
# SAVE CLEAN MODEL DATA USED
# -------------------------

write_parquet(model_df, file.path(out_dir, "model_df_used.parquet"))

cat("\nSaved outputs to:", out_dir, "\n")
cat("\nMain files:\n")
cat("  hierarchical_model_comparison.csv\n")
cat("  hierarchical_model_coefficients.csv\n")
cat("  hierarchical_lr_tests.csv\n")
cat("  diagnostic_comparisons_by_choice.csv\n")
cat("  entry_continuation_diagnostics.csv\n")