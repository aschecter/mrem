# ============================================================
# Plot 1 (revised): Coefficient heatmaps for K=3 MREM
#
# Design principles:
#   - Color encodes WITHIN-TERM normalized contrast, not raw
#     coefficient magnitude.  For each row (statistic), the
#     three class estimates are range-normalized to [-1, 1]:
#       norm = (est - mean(ests)) / max(abs(est - mean(ests)))
#     This makes cross-class differences visible regardless of
#     the absolute scale of each statistic.
#   - Cell text shows the raw coefficient ± SE, so readers can
#     recover actual magnitudes.
#   - Dot size encodes statistical significance (p-value bands).
#   - s07_has_history and s07_pr_recency_log are shown as a
#     single joint row ("PR Activity: history & recency") with
#     the average normalized score, since they are two parts of
#     the same construct and always agree directionally.
# ============================================================

library(dplyr)
library(tidyr)
library(ggplot2)
library(readr)
library(scales)
library(patchwork)

# -------------------------
# CONFIG
# -------------------------

ARCHETYPE_LABELS <- c(
  class_1 = "Focused\nSpecialists\n(\u03c0 = 30.1%)",
  class_2 = "Veteran\nIntegrators\n(\u03c0 = 30.2%)",
  class_3 = "Peripheral\nExplorers\n(\u03c0 = 39.7%)"
)

ARCHETYPE_COLORS_SOFT <- c(
  class_1 = "#2166ac",
  class_2 = "#d6604d",
  class_3 = "#4dac26"
)

out_dir <- "r_plots"
if (!dir.exists(out_dir)) dir.create(out_dir)

# -------------------------
# LOAD
# -------------------------

choice_coef <- read_csv("two_part_K3_choice_coef_with_se.csv", show_col_types = FALSE)
init_coef   <- read_csv("two_part_K3_initiation_coef_with_se.csv", show_col_types = FALSE)


# ============================================================
# HELPER: build normalized heatmap data
# ============================================================

build_heatmap_data <- function(coef_df, term_map, collapse_pairs = NULL) {
  # term_map: named character vector, names = raw term, values = display label
  # collapse_pairs: list of character vectors; terms to average into one row
  
  df <- coef_df |>
    filter(term %in% names(term_map)) |>
    mutate(
      display_term = term_map[term],
      class_label  = factor(ARCHETYPE_LABELS[class], levels = ARCHETYPE_LABELS),
      sig_band = case_when(
        p_value < 0.001 ~ "p < .001",
        p_value < 0.01  ~ "p < .01",
        p_value < 0.05  ~ "p < .05",
        p_value < 0.10  ~ "p < .10",
        TRUE            ~ "n.s."
      ),
      sig_label = case_when(
        p_value < 0.001 ~ "***",
        p_value < 0.01  ~ "**",
        p_value < 0.05  ~ "*",
        p_value < 0.10  ~ "\u2020",
        TRUE            ~ ""
      ),
      cell_text = paste0(sprintf("%.2f", estimate), sig_label)
    )
  
  # Optional: collapse certain terms into a single row by averaging
  if (!is.null(collapse_pairs)) {
    for (pair in collapse_pairs) {
      new_label <- term_map[pair[1]]   # use label of first term in pair
      rows_to_collapse <- df |> filter(term %in% pair)
      
      collapsed <- rows_to_collapse |>
        group_by(class, class_label) |>
        summarise(
          term        = paste(pair, collapse = "+"),
          display_term = new_label,
          estimate    = mean(estimate),
          std_error   = mean(std_error),
          p_value     = min(p_value),   # use most significant p
          .groups     = "drop"
        ) |>
        mutate(
          sig_band = case_when(
            p_value < 0.001 ~ "p < .001",
            p_value < 0.01  ~ "p < .01",
            p_value < 0.05  ~ "p < .05",
            p_value < 0.10  ~ "p < .10",
            TRUE            ~ "n.s."
          ),
          sig_label = case_when(
            p_value < 0.001 ~ "***",
            p_value < 0.01  ~ "**",
            p_value < 0.05  ~ "*",
            p_value < 0.10  ~ "\u2020",
            TRUE            ~ ""
          ),
          cell_text = paste0(sprintf("%.2f", estimate), sig_label)
        )
      
      df <- df |>
        filter(!term %in% pair) |>
        bind_rows(collapsed)
    }
  }
  
  # Within-term normalization:
  # For each display_term row, center estimates at their mean across classes,
  # then divide by max(abs(centered)) so range is exactly [-1, 1].
  df <- df |>
    group_by(display_term) |>
    mutate(
      centered  = estimate - mean(estimate),
      max_abs   = max(abs(centered)),
      norm_est  = if_else(max_abs > 0, centered / max_abs, 0)
    ) |>
    ungroup()
  
  df
}


# ============================================================
# CHOICE-SIDE DATA
# ============================================================

term_labels_choice <- c(
  # Collapse s07 pair into one row
  "s07_has_history"              = "PR Activity\nHistory & Recency",
  "s07_pr_recency_log"           = "PR Activity\nHistory & Recency",
  "log1p_pr_age_burnin_sec"      = "PR Age",
  "s04_exploration_halflife7d"   = "Exploration",
  "s03_dev_focus_halflife7d"     = "Developer Focus",
  "s06_pr_popularity_halflife7d" = "PR Popularity",
  "s11_two_path_halflife7d"      = "Two-Path"
)

# Desired row order (top to bottom)
choice_row_order <- c(
  "PR Activity\nHistory & Recency",
  "PR Age",
  "Exploration",
  "Developer Focus",
  "PR Popularity",
  "Two-Path"
)

hdat_choice <- build_heatmap_data(
  coef_df      = choice_coef,
  term_map     = term_labels_choice,
  collapse_pairs = list(c("s07_has_history", "s07_pr_recency_log"))
) |>
  mutate(display_term = factor(display_term, levels = rev(choice_row_order)))

# For the collapsed s07 row, build a combined cell text
hdat_choice <- hdat_choice |>
  mutate(
    cell_text = if_else(
      grepl("Activity", as.character(display_term)),
      paste0("hist: ", cell_text),
      cell_text
    )
  )

# Re-do cell text for s07 collapsed row to show both components
s07_texts <- choice_coef |>
  filter(term %in% c("s07_has_history", "s07_pr_recency_log")) |>
  mutate(
    sig_label = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01  ~ "**",
      p_value < 0.05  ~ "*",
      p_value < 0.10  ~ "\u2020",
      TRUE            ~ ""
    ),
    piece = if_else(term == "s07_has_history",
                    paste0("H:", sprintf("%.1f", estimate), sig_label),
                    paste0("R:", sprintf("%.1f", estimate), sig_label))
  ) |>
  group_by(class) |>
  summarise(cell_text_s07 = paste(piece, collapse = "\n"), .groups = "drop")

hdat_choice <- hdat_choice |>
  left_join(s07_texts, by = "class") |>
  mutate(cell_text = if_else(!is.na(cell_text_s07), cell_text_s07, cell_text)) |>
  select(-cell_text_s07)


# ============================================================
# INITIATION-SIDE DATA
# ============================================================

# Collapse the four periodicity terms into two rows (hour, dow)
term_labels_init <- c(
  "dev_tenure_burnin_sec"               = "Developer Tenure",
  "s02_dev_degree_halflife7d"           = "Developer Degree",
  "s19_repo_familiarity_halflife7d"     = "Repo Familiarity",
  "s21_cross_project_events_halflife7d" = "Cross-Project Activity",
  "s16_inter_event_time_sec"            = "Inter-Event Time",
  "new_entrant"                         = "New Entrant",
  "s17_hour_sin"                        = "Hour of Day",
  "s17_hour_cos"                        = "Hour of Day",
  "s17_dow_sin"                         = "Day of Week",
  "s17_dow_cos"                         = "Day of Week"
)

init_row_order <- c(
  "Developer Tenure",
  "Developer Degree",
  "Repo Familiarity",
  "Cross-Project Activity",
  "Inter-Event Time",
  "New Entrant",
  "Hour of Day",
  "Day of Week"
)

hdat_init <- build_heatmap_data(
  coef_df      = init_coef,
  term_map     = term_labels_init,
  collapse_pairs = list(
    c("s17_hour_sin", "s17_hour_cos"),
    c("s17_dow_sin",  "s17_dow_cos")
  )
) |>
  mutate(display_term = factor(display_term, levels = rev(init_row_order)))


# ============================================================
# SHARED PLOT THEME & BUILDER
# ============================================================

sig_sizes <- c(
  "p < .001" = 8,
  "p < .01"  = 6,
  "p < .05"  = 4,
  "p < .10"  = 2.5,
  "n.s."     = 1
)

sig_shapes <- c(
  "p < .001" = 16,   # filled circle
  "p < .01"  = 16,
  "p < .05"  = 16,
  "p < .10"  = 1,    # open circle
  "n.s."     = 1
)

sig_alpha <- c(
  "p < .001" = 1.0,
  "p < .01"  = 1.0,
  "p < .05"  = 1.0,
  "p < .10"  = 0.7,
  "n.s."     = 0.3
)

build_heatmap_plot <- function(dat, title, cell_size = 0.95) {
  ggplot(dat, aes(x = class_label, y = display_term)) +
    
    # Colored tiles: diverging on within-row normalized estimate
    geom_tile(aes(fill = norm_est), color = "white", linewidth = 1.2,
              width = cell_size, height = cell_size) +
    
    # Significance dot — size, shape, and alpha all vary for maximum
    # distinctiveness; no text overlay so dots are unobscured
    geom_point(
      aes(size = sig_band, shape = sig_band, alpha = sig_band),
      color = "white"
    ) +
    
    # Color scale: teal-white-amber — maximally distinct, print-safe,
    # colorblind-friendly (distinguishable under deuteranopia & protanopia)
    scale_fill_gradient2(
      low      = "#01665e",   # dark teal  = relatively lower within row
      mid      = "#f5f5f5",   # near-white neutral
      high     = "#b35806",   # dark amber = relatively higher within row
      midpoint = 0,
      limits   = c(-1, 1),
      name     = "Within-row\ncontrast",
      guide    = guide_colorbar(
        barwidth       = unit(0.45, "cm"),
        barheight      = unit(3.5,  "cm"),
        title.position = "top",
        title.hjust    = 0.5
      )
    ) +
    
    scale_size_manual(
      values = sig_sizes,
      name   = "Significance",
      guide  = guide_legend(
        override.aes   = list(color = "grey30", alpha = 1),
        title.position = "top",
        title.hjust    = 0.5
      )
    ) +
    
    scale_shape_manual(
      values = sig_shapes,
      name   = "Significance",
      guide  = guide_legend(
        override.aes   = list(color = "grey30", alpha = 1, fill = NA),
        title.position = "top",
        title.hjust    = 0.5
      )
    ) +
    
    scale_alpha_manual(
      values = sig_alpha,
      guide  = "none"
    ) +
    
    labs(title = title, x = NULL, y = NULL) +
    
    theme_bw(base_size = 11) +
    theme(
      panel.grid      = element_blank(),
      axis.text.x     = element_text(face = "bold", size = 10, color = "grey15"),
      axis.text.y     = element_text(size = 9.5,   color = "grey15"),
      plot.title      = element_text(face = "bold", size = 11),
      legend.position = "right",
      legend.box      = "vertical",
      legend.spacing  = unit(0.3, "cm"),
      legend.key.size = unit(0.5, "cm"),
      legend.title    = element_text(size = 8.5),
      legend.text     = element_text(size = 8)
    )
}


# ============================================================
# BUILD AND SAVE PLOTS
# ============================================================

p_choice <- build_heatmap_plot(
  hdat_choice,
  "Choice Model: Which PR?"
)

p_init <- build_heatmap_plot(
  hdat_init,
  "Initiation Model: Which Developer Acts?"
)

p_choice_nl <- p_choice + theme(legend.position = "none")

ggsave(
  file.path(out_dir, "plot1a_choice_heatmap_v3.pdf"),
  p_choice, width = 8.5, height = 5, device = cairo_pdf
)
ggsave(
  file.path(out_dir, "plot1b_initiation_heatmap_v3.pdf"),
  p_init, width = 8.5, height = 6.5, device = cairo_pdf
)

cat("Saved:\n")
cat("  plot1a_choice_heatmap_v3.pdf\n")
cat("  plot1b_initiation_heatmap_v3.pdf\n")


# ============================================================
# COMBINED PANEL: initiation on left, choice on right
# ============================================================

# Strip legend from right panel; keep on left
p_init_nl   <- p_init   + theme(legend.position = "none")

combined <- p_init + p_choice_nl +
  plot_layout(widths = c(1, 1)) +
  plot_annotation(
    title   = "Two-Part Mixture REM: Archetype Coefficient Profiles (K = 3)",
    subtitle = paste0(
      "Left: initiation model (which developer acts). ",
      "Right: choice model (which PR is selected).\n",
      "Color = within-row contrast across archetypes ",
      "(teal = relatively lower, amber = relatively higher). ",
      "Circle size = significance level."
    ),
    theme   = theme(
      plot.title    = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(size = 9, color = "grey40", lineheight = 1.3)
    )
  )

ggsave(
  file.path(out_dir, "plot1_combined_heatmap_v3.pdf"),
  combined, width = 16, height = 7, device = cairo_pdf
)
cat("  plot1_combined_heatmap_v3.pdf\n")


# ============================================================
# SANITY CHECK: print the normalized values so you can verify
# ============================================================

cat("\n--- Choice heatmap normalized values ---\n")
hdat_choice |>
  select(display_term, class, estimate, norm_est, sig_band) |>
  arrange(display_term, class) |>
  mutate(across(where(is.numeric), round, 3)) |>
  print(n = Inf)

cat("\n--- Initiation heatmap normalized values ---\n")
hdat_init |>
  select(display_term, class, estimate, norm_est, sig_band) |>
  arrange(display_term, class) |>
  mutate(across(where(is.numeric), round, 3)) |>
  print(n = Inf)