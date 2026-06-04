# R package dependencies for the model-free and latent-class validation
# scripts (01_load_and_describe.R, 02_conditional_logit.R, the 03_*.R
# latent-class / two-part EM scripts, 04_plots_model_free.R,
# latent_class_plots.R, and validate_latent_classes_model_free.R).
#
# R was not available on the machine used to prepare this release, so the R
# scripts were NOT re-executed during packaging and exact package versions are
# not pinned. Install the current CRAN versions with:
#
#   Rscript install_R_packages.R
#
# The scripts were developed under R 4.3+.

pkgs <- c(
  "arrow", "broom", "dplyr", "ggplot2", "gmnl", "lubridate", "mlogit",
  "patchwork", "purrr", "readr", "scales", "stringr", "survival",
  "tibble", "tidyr"
)

to_install <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
} else {
  message("All required R packages are already installed.")
}
