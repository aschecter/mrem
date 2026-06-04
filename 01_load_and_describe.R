# ============================================================
# 01_load_and_describe.R
# Load choice data and produce basic descriptives
# ============================================================

library(arrow)
library(dplyr)
library(readr)
library(ggplot2)
library(tibble)
library(stringr)

# -------------------------
# CONFIG
# -------------------------

choice_path <- "oss_dev_pr_choice_dataset_redone.parquet"
out_dir <- "r_outputs"

if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# -------------------------
# LOAD
# -------------------------

df <- read_parquet("oss_dev_pr_choice_dataset_redone.parquet") |> as_tibble()

# Choice set size distribution
choice_sizes <- df |>
  distinct(choice_id, choice_set_size)

summary(choice_sizes$choice_set_size)
quantile(choice_sizes$choice_set_size, probs = c(.05, .25, .5, .75, .95))

# Compare chosen vs non-chosen rows
compare_vars <- c(
  "dev_thread_events_before",
  "thread_events_before",
  "thread_recent_events_before",
  "prior_collaborators_share_in_thread",
  "dev_repo_distinct_threads_before"
)

for (v in compare_vars) {
  cat("\n====", v, "====\n")
  print(
    df |>
      group_by(y) |>
      summarise(
        n = n(),
        mean = mean(.data[[v]], na.rm = TRUE),
        median = median(.data[[v]], na.rm = TRUE),
        sd = sd(.data[[v]], na.rm = TRUE),
        .groups = "drop"
      )
  )
}

# -------------------------
# POSITIVE-EVENT DATASET
# One row per observed decision
# -------------------------

pos <- df %>%
  filter(y == 1)

# -------------------------
# OVERALL COUNTS
# -------------------------

overall_counts <- tibble(
  metric = c(
    "rows_total",
    "choice_sets",
    "developers",
    "repos",
    "candidate_threads",
    "positive_events"
  ),
  value = c(
    nrow(df),
    n_distinct(df$choice_id),
    n_distinct(df$developer),
    n_distinct(df$repo),
    n_distinct(df$thread_id),
    nrow(pos)
  )
)

print(overall_counts)
write_csv(overall_counts, file.path(out_dir, "overall_counts.csv"))

# -------------------------
# CHOICE-SET SIZE
# -------------------------

choice_set_stats <- df %>%
  group_by(choice_id) %>%
  summarise(choice_set_size = n(), .groups = "drop") %>%
  summarise(
    n_choice_sets = n(),
    mean = mean(choice_set_size),
    sd = sd(choice_set_size),
    min = min(choice_set_size),
    p25 = quantile(choice_set_size, 0.25),
    median = median(choice_set_size),
    p75 = quantile(choice_set_size, 0.75),
    max = max(choice_set_size)
  )

print(choice_set_stats)
write_csv(choice_set_stats, file.path(out_dir, "choice_set_stats.csv"))

# -------------------------
# POSITIVE-EVENT DESCRIPTIVES
# -------------------------

# Variables you are likely to care about
vars_to_describe <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "s18_dev_tenure_sec",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d",
  "s14_time_linear",
  "s15_time_quadratic",
  "s17_hour_sin",
  "s17_hour_cos",
  "s17_dow_sin",
  "s17_dow_cos",
  
  "s03_dev_focus_halflife7d",
  "s04_exploration_halflife7d",
  "s05_activity_burst_halflife7d",
  "s06_pr_popularity_halflife7d",
  "s07_pr_recency_sec",
  "s10_shared_activity_halflife7d",
  "s11_two_path_halflife7d"
)

vars_to_describe <- vars_to_describe[vars_to_describe %in% names(pos)]

desc_table <- lapply(vars_to_describe, function(v) {
  x <- pos[[v]]
  tibble(
    variable = v,
    n = sum(!is.na(x)),
    mean = mean(x, na.rm = TRUE),
    sd = sd(x, na.rm = TRUE),
    min = min(x, na.rm = TRUE),
    p25 = quantile(x, 0.25, na.rm = TRUE),
    median = median(x, na.rm = TRUE),
    p75 = quantile(x, 0.75, na.rm = TRUE),
    max = max(x, na.rm = TRUE)
  )
}) %>%
  bind_rows()

print(desc_table)
write_csv(desc_table, file.path(out_dir, "positive_event_descriptives.csv"))

# -------------------------
# DEVELOPER-LEVEL SUMMARIES
# -------------------------

dev_summary <- pos %>%
  group_by(developer) %>%
  summarise(
    n_events = n(),
    n_threads = n_distinct(thread_id),
    n_repos = n_distinct(repo),
    .groups = "drop"
  )

dev_desc <- tibble(
  metric = c("developers", "events_per_dev_mean", "events_per_dev_median",
             "threads_per_dev_mean", "threads_per_dev_median",
             "repos_per_dev_mean", "repos_per_dev_median"),
  value = c(
    nrow(dev_summary),
    mean(dev_summary$n_events),
    median(dev_summary$n_events),
    mean(dev_summary$n_threads),
    median(dev_summary$n_threads),
    mean(dev_summary$n_repos),
    median(dev_summary$n_repos)
  )
)

print(dev_desc)
write_csv(dev_desc, file.path(out_dir, "developer_summary_stats.csv"))

# -------------------------
# THREAD-LEVEL SUMMARIES
# -------------------------

thread_summary <- pos %>%
  group_by(repo, thread_id) %>%
  summarise(
    n_events = n(),
    n_developers = n_distinct(developer),
    .groups = "drop"
  )

thread_desc <- tibble(
  metric = c("threads", "events_per_thread_mean", "events_per_thread_median",
             "developers_per_thread_mean", "developers_per_thread_median"),
  value = c(
    nrow(thread_summary),
    mean(thread_summary$n_events),
    median(thread_summary$n_events),
    mean(thread_summary$n_developers),
    median(thread_summary$n_developers)
  )
)

print(thread_desc)
write_csv(thread_desc, file.path(out_dir, "thread_summary_stats.csv"))

# -------------------------
# SIMPLE PLOTS
# -------------------------

p1 <- ggplot(dev_summary, aes(x = n_events)) +
  geom_histogram(bins = 30) +
  labs(title = "Events per developer", x = "Events", y = "Count")

ggsave(file.path(out_dir, "hist_events_per_developer.png"), p1, width = 7, height = 5, dpi = 300)

p2 <- ggplot(dev_summary, aes(x = n_threads)) +
  geom_histogram(bins = 30) +
  labs(title = "Threads per developer", x = "Threads", y = "Count")

ggsave(file.path(out_dir, "hist_threads_per_developer.png"), p2, width = 7, height = 5, dpi = 300)

p3 <- ggplot(thread_summary, aes(x = n_events)) +
  geom_histogram(bins = 30) +
  labs(title = "Events per thread", x = "Events", y = "Count")

ggsave(file.path(out_dir, "hist_events_per_thread.png"), p3, width = 7, height = 5, dpi = 300)

cat("\nDescriptives written to:", out_dir, "\n")