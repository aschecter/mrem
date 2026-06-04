library(dplyr)
library(readr)
library(ggplot2)

choice <- read_csv("r_outputs_two_part_em/two_part_K4_choice_coef_with_se.csv")
init   <- read_csv("r_outputs_two_part_em/two_part_K4_initiation_coef_with_se.csv")

choice$model <- "Choice"
init$model   <- "Initiation"

df <- bind_rows(choice, init)

label_map <- c(
  s07_pr_recency_log = "Recency (log)",
  s07_has_history = "Has prior activity",
  s06_pr_popularity_halflife7d = "Popularity",
  s03_dev_focus_halflife7d = "Focus",
  s04_exploration_halflife7d = "Exploration",
  s10_shared_activity_halflife7d = "Shared activity",
  s02_dev_degree_halflife7d = "Degree",
  s18_dev_tenure_sec = "Tenure",
  s21_cross_project_events_halflife7d = "Cross-project"
)

df$term_clean <- label_map[df$term]

choice_plot_data <- df %>%
  filter(model == "Choice") %>%
  filter(term %in% names(label_map)) %>%
  mutate(class = factor(class))

ggplot(choice_plot_data,
       aes(x = estimate, y = term_clean, color = class)) +
  geom_point(position = position_dodge(width = 0.5)) +
  geom_errorbarh(aes(xmin = estimate - 1.96*std_error,
                     xmax = estimate + 1.96*std_error),
                 position = position_dodge(width = 0.5),
                 height = 0.2) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  labs(
    title = "Choice Model Coefficients by Class",
    x = "Coefficient",
    y = ""
  ) +
  theme_minimal()


init_plot_data <- df %>%
  filter(model == "Initiation") %>%
  filter(term %in% names(label_map))

ggplot(init_plot_data,
       aes(x = estimate, y = term_clean, color = class)) +
  geom_point(position = position_dodge(width = 0.5)) +
  geom_errorbarh(aes(xmin = estimate - 1.96*std_error,
                     xmax = estimate + 1.96*std_error),
                 position = position_dodge(width = 0.5),
                 height = 0.2) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  labs(
    title = "Initiation Model Coefficients by Class",
    x = "Coefficient",
    y = ""
  ) +
  theme_minimal()

recency_df <- df %>%
  filter(term == "s07_pr_recency_log")

ggplot(recency_df, aes(x = class, y = estimate)) +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = estimate - 1.96*std_error,
                    ymax = estimate + 1.96*std_error),
                width = 0.1) +
  labs(
    title = "Recency Sensitivity by Class",
    x = "Class",
    y = "Coefficient"
  ) +
  theme_minimal()