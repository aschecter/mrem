# ============================================================
# validate_latent_classes_model_free.R
#
# Model-free validation summaries for developer-level latent classes
#
# IMPORTANT:
# - Class assignments are developer-level.
# - When merged into row-level data, they are linked via the event sender:
#     choice_df$developer
#     events_df$developer
#
# This script:
#   1) loads the choice and event parquet files
#   2) loads developer-level posterior assignments from the fitted K=4 model
#   3) merges class labels onto rows by developer
#   4) computes model-free summary tables
#   5) writes CSV outputs
#   6) makes a few basic plots
#
# Edit the CONFIG section before running.
# ============================================================

library(arrow)
library(dplyr)
library(readr)
library(tidyr)
library(ggplot2)
library(stringr)

# -------------------------
# CONFIG
# -------------------------

choice_path <- "oss_dev_pr_choice_dataset_redone.parquet"
events_path <- "oss_dev_pr_events_with_histories_redone.parquet"

# File produced by your EM script for K = 4
posteriors_path <- file.path("r_outputs_two_part_em", "two_part_K4_developer_posteriors.csv")

# Optional: file containing class shares, just for a quick check
class_shares_path <- file.path("r_outputs_two_part_em", "two_part_K4_class_shares.csv")

out_dir <- "r_outputs_model_free_checks"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# -------------------------
# HELPERS
# -------------------------

safe_quantile <- function(x, p) {
  if (all(is.na(x))) return(NA_real_)
  as.numeric(stats::quantile(x, probs = p, na.rm = TRUE, names = FALSE))
}

safe_mean <- function(x) {
  if (all(is.na(x))) return(NA_real_)
  mean(x, na.rm = TRUE)
}

safe_median <- function(x) {
  if (all(is.na(x))) return(NA_real_)
  median(x, na.rm = TRUE)
}

safe_sd <- function(x) {
  if (all(is.na(x))) return(NA_real_)
  sd(x, na.rm = TRUE)
}

write_and_print <- function(df, filename, title = NULL, n = 50) {
  path <- file.path(out_dir, filename)
  readr::write_csv(df, path)
  if (!is.null(title)) {
    cat("\n", title, "\n", sep = "")
  }
  print(df, n = n)
  invisible(path)
}

# -------------------------
# LOAD DATA
# -------------------------

choice_df <- read_parquet(choice_path) %>% as_tibble()
events_df <- read_parquet(events_path) %>% as_tibble()
post_df <- read_csv(posteriors_path, show_col_types = FALSE)

cat("Loaded choice rows:", nrow(choice_df), "\n")
cat("Loaded event rows:", nrow(events_df), "\n")
cat("Loaded posterior rows:", nrow(post_df), "\n")

if (file.exists(class_shares_path)) {
  class_shares_df <- read_csv(class_shares_path, show_col_types = FALSE)
  cat("\nClass shares from EM output:\n")
  print(class_shares_df)
}

# -------------------------
# REBUILD DEVELOPER INDEXING
# -------------------------
# The EM script creates developer indices from the prepared data after intersecting
# developers across both datasets. We mirror that logic here so dev_index aligns
# with two_part_K4_developer_posteriors.csv.

choice_devs <- sort(unique(as.character(choice_df$developer)))
event_devs <- sort(unique(as.character(events_df$developer)))
common_devs <- intersect(choice_devs, event_devs)

if (length(common_devs) == 0) {
  stop("No overlapping developers between choice and event datasets.")
}

dev_lookup <- tibble(
  developer = common_devs,
  dev_index = seq_along(common_devs)
)

class_cols <- names(post_df)[str_detect(names(post_df), "^class_\\d+$")]
if (length(class_cols) == 0) {
  stop("No class_* columns found in posterior file.")
}

post_df <- post_df %>%
  mutate(
    assigned_class = max.col(as.matrix(select(., all_of(class_cols))), ties.method = "first"),
    max_posterior = apply(select(., all_of(class_cols)), 1, max)
  )

dev_classes <- dev_lookup %>%
  left_join(
    post_df %>% select(dev_index, assigned_class, max_posterior, all_of(class_cols)),
    by = "dev_index"
  )

missing_dev_classes <- sum(is.na(dev_classes$assigned_class))
if (missing_dev_classes > 0) {
  stop("Some developers could not be matched to posterior assignments: ", missing_dev_classes)
}

cat("\nDeveloper-class mapping summary:\n")
print(dev_classes %>% count(assigned_class, name = "n_developers"))

# -------------------------
# ATTACH CLASSES TO ROW-LEVEL DATA
# -------------------------
# IMPORTANT:
# Class is assigned at the developer level, then merged onto each row by the sender:
#   choice_df$developer
#   events_df$developer

# normalize ids
choice_df <- choice_df %>% mutate(developer = trimws(as.character(developer)))
events_df <- events_df %>% mutate(developer = trimws(as.character(developer)))
dev_classes <- dev_classes %>% mutate(developer = trimws(as.character(developer)))

# keep only developers that have fitted class assignments
choice_df <- choice_df %>%
  semi_join(dev_classes, by = "developer") %>%
  left_join(
    dev_classes %>% select(developer, assigned_class, max_posterior),
    by = "developer"
  ) %>%
  rename(class = assigned_class)

events_df <- events_df %>%
  semi_join(dev_classes, by = "developer") %>%
  left_join(
    dev_classes %>% select(developer, assigned_class, max_posterior),
    by = "developer"
  ) %>%
  rename(class = assigned_class)

cat("Choice rows after restricting to fitted developers:", nrow(choice_df), "\n")
cat("Event rows after restricting to fitted developers:", nrow(events_df), "\n")

stopifnot(!any(is.na(choice_df$class)))
stopifnot(!any(is.na(events_df$class)))

# -------------------------
# 0) BASIC CLASS COMPOSITION
# -------------------------

class_summary <- dev_classes %>%
  count(class = assigned_class, name = "n_developers") %>%
  mutate(share = n_developers / sum(n_developers))

write_and_print(class_summary, "class_composition.csv", "Class composition")

posterior_certainty <- dev_classes %>%
  group_by(class = assigned_class) %>%
  summarise(
    n_developers = n(),
    mean_max_posterior = safe_mean(max_posterior),
    median_max_posterior = safe_median(max_posterior),
    p25_max_posterior = safe_quantile(max_posterior, 0.25),
    p75_max_posterior = safe_quantile(max_posterior, 0.75),
    .groups = "drop"
  )

write_and_print(
  posterior_certainty,
  "posterior_certainty_by_class.csv",
  "Posterior certainty by class"
)

# -------------------------
# 1) CHOICE-SIDE RAW FEATURE SUMMARIES
# -------------------------

choice_feature_candidates <- c(
  "s07_has_history",
  "s07_pr_recency_sec",
  "s07_pr_recency_log",
  "s06_pr_popularity_halflife7d",
  "s10_shared_activity_halflife7d",
  "s03_dev_focus_halflife7d",
  "s04_exploration_halflife7d",
  "s05_activity_burst_halflife7d",
  "s11_two_path_halflife7d"
)

choice_feature_vars <- intersect(choice_feature_candidates, names(choice_df))

if (length(choice_feature_vars) > 0) {
  choice_long <- choice_df %>%
    select(class, all_of(choice_feature_vars)) %>%
    pivot_longer(cols = all_of(choice_feature_vars), names_to = "feature", values_to = "value")

  choice_feature_summary <- choice_long %>%
    group_by(class, feature) %>%
    summarise(
      n = sum(!is.na(value)),
      mean = safe_mean(value),
      sd = safe_sd(value),
      median = safe_median(value),
      p25 = safe_quantile(value, 0.25),
      p75 = safe_quantile(value, 0.75),
      .groups = "drop"
    ) %>%
    arrange(feature, class)

  write_and_print(
    choice_feature_summary,
    "choice_feature_summary_by_class.csv",
    "Choice-side feature summaries by class",
    n = Inf
  )
}

# -------------------------
# 2) RECENCY-SPECIFIC CHECKS
# -------------------------

recency_summary <- choice_df %>%
  group_by(class) %>%
  summarise(
    n_rows = n(),
    has_history_rate = if ("s07_has_history" %in% names(.)) safe_mean(s07_has_history) else NA_real_,
    mean_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_mean(s07_pr_recency_sec) else NA_real_,
    median_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_median(s07_pr_recency_sec) else NA_real_,
    p25_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_quantile(s07_pr_recency_sec, 0.25) else NA_real_,
    p75_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_quantile(s07_pr_recency_sec, 0.75) else NA_real_,
    mean_recency_log = if ("s07_pr_recency_log" %in% names(.)) safe_mean(s07_pr_recency_log) else NA_real_,
    median_recency_log = if ("s07_pr_recency_log" %in% names(.)) safe_median(s07_pr_recency_log) else NA_real_,
    .groups = "drop"
  )

write_and_print(
  recency_summary,
  "recency_summary_by_class.csv",
  "Recency summary by class"
)

# -------------------------
# 3) DEVELOPER-LEVEL AGGREGATES FROM CHOICE DATA
# -------------------------

choice_dev_summary <- choice_df %>%
  group_by(developer, class) %>%
  summarise(
    n_choice_rows = n(),
    n_choice_sets = if ("choice_id" %in% names(.)) n_distinct(choice_id) else NA_integer_,
    n_threads = if ("thread_id" %in% names(.)) n_distinct(thread_id) else NA_integer_,
    n_repos = if ("repo" %in% names(.)) n_distinct(repo) else NA_integer_,
    avg_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_mean(s07_pr_recency_sec) else NA_real_,
    avg_popularity = if ("s06_pr_popularity_halflife7d" %in% names(.)) safe_mean(s06_pr_popularity_halflife7d) else NA_real_,
    avg_shared_activity = if ("s10_shared_activity_halflife7d" %in% names(.)) safe_mean(s10_shared_activity_halflife7d) else NA_real_,
    avg_focus = if ("s03_dev_focus_halflife7d" %in% names(.)) safe_mean(s03_dev_focus_halflife7d) else NA_real_,
    avg_exploration = if ("s04_exploration_halflife7d" %in% names(.)) safe_mean(s04_exploration_halflife7d) else NA_real_,
    .groups = "drop"
  )

write_and_print(
  choice_dev_summary,
  "developer_level_choice_summary.csv",
  "Developer-level choice summary (first rows)"
)

choice_dev_by_class <- choice_dev_summary %>%
  group_by(class) %>%
  summarise(
    n_developers = n(),
    mean_choice_rows = safe_mean(n_choice_rows),
    median_choice_rows = safe_median(n_choice_rows),
    mean_choice_sets = safe_mean(n_choice_sets),
    median_choice_sets = safe_median(n_choice_sets),
    mean_threads = safe_mean(n_threads),
    median_threads = safe_median(n_threads),
    mean_repos = safe_mean(n_repos),
    median_repos = safe_median(n_repos),
    mean_avg_recency_sec = safe_mean(avg_recency_sec),
    mean_avg_popularity = safe_mean(avg_popularity),
    mean_avg_shared_activity = safe_mean(avg_shared_activity),
    mean_avg_focus = safe_mean(avg_focus),
    mean_avg_exploration = safe_mean(avg_exploration),
    .groups = "drop"
  )

write_and_print(
  choice_dev_by_class,
  "developer_level_choice_summary_by_class.csv",
  "Developer-level choice summary by class"
)

# -------------------------
# 4) EVENT-SIDE RAW FEATURE SUMMARIES
# -------------------------

event_feature_candidates <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "s18_dev_tenure_sec",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d",
  "s17_hour_sin",
  "s17_hour_cos",
  "s17_dow_sin",
  "s17_dow_cos"
)

event_feature_vars <- intersect(event_feature_candidates, names(events_df))

if (length(event_feature_vars) > 0) {
  event_long <- events_df %>%
    select(class, all_of(event_feature_vars)) %>%
    pivot_longer(cols = all_of(event_feature_vars), names_to = "feature", values_to = "value")

  event_feature_summary <- event_long %>%
    group_by(class, feature) %>%
    summarise(
      n = sum(!is.na(value)),
      mean = safe_mean(value),
      sd = safe_sd(value),
      median = safe_median(value),
      p25 = safe_quantile(value, 0.25),
      p75 = safe_quantile(value, 0.75),
      .groups = "drop"
    ) %>%
    arrange(feature, class)

  write_and_print(
    event_feature_summary,
    "event_feature_summary_by_class.csv",
    "Event-side feature summaries by class",
    n = Inf
  )
}

# -------------------------
# 5) DEVELOPER-LEVEL AGGREGATES FROM EVENT DATA
# -------------------------

event_dev_summary <- events_df %>%
  group_by(developer, class) %>%
  summarise(
    n_events = n(),
    n_repos = if ("repo" %in% names(.)) n_distinct(repo) else NA_integer_,
    n_threads = if ("thread_id" %in% names(.)) n_distinct(thread_id) else NA_integer_,
    avg_degree = if ("s02_dev_degree_halflife7d" %in% names(.)) safe_mean(s02_dev_degree_halflife7d) else NA_real_,
    avg_inter_event_time = if ("s16_inter_event_time_sec" %in% names(.)) safe_mean(s16_inter_event_time_sec) else NA_real_,
    avg_tenure = if ("s18_dev_tenure_sec" %in% names(.)) safe_mean(s18_dev_tenure_sec) else NA_real_,
    avg_repo_familiarity = if ("s19_repo_familiarity_halflife7d" %in% names(.)) safe_mean(s19_repo_familiarity_halflife7d) else NA_real_,
    avg_cross_project = if ("s21_cross_project_events_halflife7d" %in% names(.)) safe_mean(s21_cross_project_events_halflife7d) else NA_real_,
    .groups = "drop"
  )

write_and_print(
  event_dev_summary,
  "developer_level_event_summary.csv",
  "Developer-level event summary (first rows)"
)

event_dev_by_class <- event_dev_summary %>%
  group_by(class) %>%
  summarise(
    n_developers = n(),
    mean_events = safe_mean(n_events),
    median_events = safe_median(n_events),
    mean_repos = safe_mean(n_repos),
    median_repos = safe_median(n_repos),
    mean_threads = safe_mean(n_threads),
    median_threads = safe_median(n_threads),
    mean_avg_degree = safe_mean(avg_degree),
    mean_avg_inter_event_time = safe_mean(avg_inter_event_time),
    mean_avg_tenure = safe_mean(avg_tenure),
    mean_avg_repo_familiarity = safe_mean(avg_repo_familiarity),
    mean_avg_cross_project = safe_mean(avg_cross_project),
    .groups = "drop"
  )

write_and_print(
  event_dev_by_class,
  "developer_level_event_summary_by_class.csv",
  "Developer-level event summary by class"
)

# -------------------------
# 6) CHOSEN-ALTERNATIVE PATTERNS
# -------------------------

if ("y" %in% names(choice_df)) {
  chosen_df <- choice_df %>% filter(y == 1)

  chosen_summary <- chosen_df %>%
    group_by(class) %>%
    summarise(
      n_chosen = n(),
      mean_popularity = if ("s06_pr_popularity_halflife7d" %in% names(.)) safe_mean(s06_pr_popularity_halflife7d) else NA_real_,
      mean_recency_sec = if ("s07_pr_recency_sec" %in% names(.)) safe_mean(s07_pr_recency_sec) else NA_real_,
      has_history_rate = if ("s07_has_history" %in% names(.)) safe_mean(s07_has_history) else NA_real_,
      mean_shared_activity = if ("s10_shared_activity_halflife7d" %in% names(.)) safe_mean(s10_shared_activity_halflife7d) else NA_real_,
      mean_focus = if ("s03_dev_focus_halflife7d" %in% names(.)) safe_mean(s03_dev_focus_halflife7d) else NA_real_,
      mean_exploration = if ("s04_exploration_halflife7d" %in% names(.)) safe_mean(s04_exploration_halflife7d) else NA_real_,
      .groups = "drop"
    )

  write_and_print(
    chosen_summary,
    "chosen_alternative_summary_by_class.csv",
    "Chosen-alternative summary by class"
  )
}

# -------------------------
# 7) KRUSKAL-WALLIS TESTS
# -------------------------

kruskal_outputs <- list()

kruskal_vars <- unique(c(choice_feature_vars, event_feature_vars))
kruskal_vars <- kruskal_vars[kruskal_vars %in% c(names(choice_df), names(events_df))]

for (v in kruskal_vars) {
  if (v %in% names(choice_df)) {
    tmp <- choice_df %>% select(class, value = all_of(v)) %>% filter(!is.na(value))
  } else {
    tmp <- events_df %>% select(class, value = all_of(v)) %>% filter(!is.na(value))
  }

  if (nrow(tmp) > 0 && dplyr::n_distinct(tmp$class) > 1) {
    kt <- kruskal.test(value ~ as.factor(class), data = tmp)
    kruskal_outputs[[v]] <- tibble(
      feature = v,
      statistic = unname(kt$statistic),
      p_value = kt$p.value
    )
  }
}

if (length(kruskal_outputs) > 0) {
  kruskal_df <- bind_rows(kruskal_outputs) %>%
    arrange(p_value)

  write_and_print(
    kruskal_df,
    "kruskal_tests_by_feature.csv",
    "Kruskal-Wallis tests by feature",
    n = Inf
  )
}

# -------------------------
# 8) PLOTS
# -------------------------

if ("s07_pr_recency_sec" %in% names(choice_df)) {
  p_recency <- ggplot(choice_df, aes(x = s07_pr_recency_sec)) +
    geom_density() +
    facet_wrap(~ class, scales = "free") +
    labs(
      title = "Recency distributions by class",
      x = "s07_pr_recency_sec",
      y = "Density"
    ) +
    theme_minimal()

  ggsave(file.path(out_dir, "plot_recency_density_by_class.png"), p_recency, width = 10, height = 6, dpi = 300)
}

if ("s06_pr_popularity_halflife7d" %in% names(choice_df)) {
  p_pop <- ggplot(choice_df, aes(x = s06_pr_popularity_halflife7d)) +
    geom_density() +
    facet_wrap(~ class, scales = "free") +
    labs(
      title = "Popularity distributions by class",
      x = "s06_pr_popularity_halflife7d",
      y = "Density"
    ) +
    theme_minimal()

  ggsave(file.path(out_dir, "plot_popularity_density_by_class.png"), p_pop, width = 10, height = 6, dpi = 300)
}

if (all(c("s07_pr_recency_sec", "s06_pr_popularity_halflife7d") %in% names(choice_df))) {
  p_scatter <- ggplot(choice_df, aes(x = s07_pr_recency_sec, y = s06_pr_popularity_halflife7d)) +
    geom_point(alpha = 0.08, size = 0.6) +
    facet_wrap(~ class, scales = "free") +
    labs(
      title = "Recency vs popularity by class",
      x = "s07_pr_recency_sec",
      y = "s06_pr_popularity_halflife7d"
    ) +
    theme_minimal()

  ggsave(file.path(out_dir, "plot_recency_vs_popularity_by_class.png"), p_scatter, width = 10, height = 6, dpi = 300)
}

if ("n_events" %in% names(event_dev_summary)) {
  p_events <- ggplot(event_dev_summary, aes(x = factor(class), y = n_events)) +
    geom_boxplot() +
    labs(
      title = "Developer event counts by class",
      x = "Class",
      y = "n_events"
    ) +
    theme_minimal()

  ggsave(file.path(out_dir, "plot_developer_event_counts_by_class.png"), p_events, width = 8, height = 5, dpi = 300)
}

cat("\nDone. Outputs written to:", out_dir, "\n")
