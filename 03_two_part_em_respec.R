# ============================================================
# 03_two_part_em_respec.R
#
# Respecification of two-part latent-class REM addressing three
# identified collinearity problems in the original specification:
#
#   1B. PR History x PR Recency (r = 0.97 in original):
#       Keep has_history indicator; replace conditional log-recency
#       with has_history * (log_recency - mean_active), where the
#       mean is computed only on has_history=1 rows. By construction
#       this interaction is identically 0 for inactive threads and
#       has mean 0 within active threads, making it orthogonal to
#       the indicator.
#
#   2C. Focus x Exploration (r = -0.95 in original):
#       Drop s04_exploration entirely. Replace with a social-novelty
#       construct: social_novelty = has_history * 1[no prior
#       collaborators in thread]. This is conceptually distinct from
#       focus (task concentration vs social familiarity) and is
#       orthogonal to focus in the data (r ~ 0.07).
#
#   3B. Tenure x New Entrant (r = -0.85 in original):
#       Replace log1p_tenure with a version standardized only over
#       the new_entrant=0 subset (and set to 0 for new_entrant=1).
#       Restores orthogonality with the new_entrant indicator.
#
# Includes a K=1 sanity check: if the initiation-side tenure
# coefficient is still implausibly large at K=1, the issue is
# within-risk-set perfect prediction, not mixture degeneracy, and
# requires a stronger penalty or Firth-type correction.
# ============================================================

library(arrow)
library(dplyr)
library(readr)
library(tibble)
library(tidyr)

# -------------------------
# CONFIG
# -------------------------

choice_path <- "oss_dev_pr_choice_dataset_burnin.parquet"
events_path <- "oss_dev_pr_events_with_histories_burnin.parquet"

out_dir <- "r_outputs_two_part_em_respec"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# Choice-side predictors (after respec)
#   - dropped: s04_exploration_halflife7d (collinear with focus)
#   - dropped: s07_pr_recency_log (replaced with active-centered version)
#   - added:   s07_recency_active   (1B fix)
#   - added:   social_novelty       (2C fix)
choice_predictors <- c(
  "s03_dev_focus_halflife7d",
  "s06_pr_popularity_halflife7d",
  "s07_has_history",
  "s07_recency_active",
  "social_novelty",
  "s11_two_path_halflife7d",
  "log1p_pr_age_burnin_sec"
)

# Initiation-side predictors (after respec)
#   - replaced: dev_tenure_burnin_sec -> tenure_nonentrant (3B fix)
init_predictors_raw <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "tenure_nonentrant",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d",
  "s17_hour_sin",
  "s17_hour_cos",
  "s17_dow_sin",
  "s17_dow_cos",
  "new_entrant"
)

# log1p transforms (tenure_nonentrant is already on log scale, do not double-log)
choice_log1p_vars <- c(
  "s06_pr_popularity_halflife7d",
  "s11_two_path_halflife7d"
)

init_log1p_vars <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d"
)

init_zero_fill_with_indicator <- character(0)

K_values <- c(1, 2, 3, 4, 5)

max_iter <- 150
tol <- 1e-6
n_starts <- 4
ridge_lambda <- 1e-4
init_noise_sd <- 0.20
verbose <- TRUE

set.seed(123)

# ============================================================
# HELPERS (unchanged from original)
# ============================================================

logsumexp <- function(x) {
  m <- max(x)
  m + log(sum(exp(x - m)))
}

softmax <- function(x) {
  z <- x - max(x)
  ez <- exp(z)
  ez / sum(ez)
}

safe_scale_vec <- function(x) {
  s <- sd(x, na.rm = TRUE)
  m <- mean(x, na.rm = TRUE)
  if (is.na(s) || s == 0) {
    return(rep(0, length(x)))
  }
  (x - m) / s
}

add_log1p_vars <- function(df, vars) {
  if (length(vars) == 0) return(df)
  miss <- setdiff(vars, names(df))
  if (length(miss) > 0) stop("Missing vars for log1p transform: ", paste(miss, collapse = ", "))
  for (v in vars) df[[paste0("log1p_", v)]] <- log1p(df[[v]])
  df
}

add_zero_fill_indicators <- function(df, vars) {
  if (length(vars) == 0) return(df)
  miss <- setdiff(vars, names(df))
  if (length(miss) > 0) stop("Missing vars for zero-fill transform: ", paste(miss, collapse = ", "))
  for (v in vars) {
    df[[paste0(v, "_missing")]] <- as.integer(is.na(df[[v]]))
    df[[v]][is.na(df[[v]])] <- 0
  }
  df
}

expand_predictor_names <- function(base_vars, log1p_vars = character(0), zero_fill_vars = character(0)) {
  out <- base_vars
  if (length(log1p_vars) > 0) {
    out <- setdiff(out, log1p_vars)
    out <- c(out, paste0("log1p_", log1p_vars))
  }
  if (length(zero_fill_vars) > 0) out <- c(out, paste0(zero_fill_vars, "_missing"))
  unique(out)
}

# ------------------------------------------------------------
# Subset-conditional standardization: mean/sd computed only on
# rows where mask=TRUE; rows with mask=FALSE are forced to 0.
# Used for 1B (active-centered recency) and 3B (tenure within
# non-entrants).
# ------------------------------------------------------------
scale_within_subset <- function(x, mask) {
  out <- numeric(length(x))
  if (sum(mask, na.rm = TRUE) < 2) return(out)
  m <- mean(x[mask], na.rm = TRUE)
  s <- sd(x[mask], na.rm = TRUE)
  if (is.na(s) || s == 0) return(out)
  out[mask] <- (x[mask] - m) / s
  out
}

# ------------------------------------------------------------
# CHOICE DATA PREP
# ------------------------------------------------------------

prepare_choice_data <- function(choice_df, predictor_vars, log1p_vars = character(0)) {
  choice_df <- add_log1p_vars(choice_df, log1p_vars)
  predictor_vars_final <- expand_predictor_names(base_vars = predictor_vars, log1p_vars = log1p_vars)

  needed <- c("choice_id", "developer", "y", predictor_vars_final)
  miss <- setdiff(needed, names(choice_df))
  if (length(miss) > 0) stop("Missing choice vars: ", paste(miss, collapse = ", "))

  dat <- choice_df %>%
    dplyr::select(all_of(needed)) %>%
    filter(complete.cases(across(all_of(needed)))) %>%
    mutate(choice_id = as.character(choice_id), developer = as.character(developer)) %>%
    arrange(choice_id)

  chk <- dat %>% group_by(choice_id) %>% summarise(n_pos = sum(y), n = n(), .groups = "drop")
  if (any(chk$n_pos != 1)) stop("Choice sets without exactly one positive row found.")

  dat$choice_index <- as.integer(factor(dat$choice_id))
  dat$dev_index <- as.integer(factor(dat$developer))

  X_raw <- as.matrix(dat[, predictor_vars_final, drop = FALSE])
  X <- apply(X_raw, 2, safe_scale_vec)
  if (is.vector(X)) X <- matrix(X, ncol = 1)
  colnames(X) <- predictor_vars_final

  y <- as.integer(dat$y)
  choice_rows <- split(seq_len(nrow(dat)), dat$choice_index)
  C <- length(choice_rows)
  P <- ncol(X)
  D <- n_distinct(dat$dev_index)

  X_choice <- vector("list", C)
  chosen_pos <- integer(C)
  choice_dev <- integer(C)

  for (c in seq_len(C)) {
    idx <- choice_rows[[c]]
    Xc <- X[idx, , drop = FALSE]
    yc <- y[idx]
    devs <- unique(dat$dev_index[idx])
    if (length(devs) != 1) stop("Choice set ", c, " has multiple developers.")
    X_choice[[c]] <- Xc
    chosen_pos[c] <- which(yc == 1)
    choice_dev[c] <- devs
  }

  dev_choices <- split(seq_len(C), choice_dev)

  list(dat = dat, X = X, predictor_vars = predictor_vars_final, C = C, P = P, D = D,
       X_choice = X_choice, chosen_pos = chosen_pos, choice_dev = choice_dev, dev_choices = dev_choices)
}

# ------------------------------------------------------------
# INITIATION DATA PREP
# ------------------------------------------------------------

prepare_initiation_data <- function(events_df, predictor_vars, log1p_vars = character(0), zero_fill_vars = character(0)) {
  needed_base <- c("repo", "developer", "event_datetime")
  miss_base <- setdiff(needed_base, names(events_df))
  if (length(miss_base) > 0) stop("Missing event vars: ", paste(miss_base, collapse = ", "))

  events_df <- add_zero_fill_indicators(events_df, zero_fill_vars)
  events_df <- add_log1p_vars(events_df, log1p_vars)

  predictor_vars_final <- expand_predictor_names(base_vars = predictor_vars, log1p_vars = log1p_vars, zero_fill_vars = zero_fill_vars)

  needed <- c(needed_base, predictor_vars_final)
  miss <- setdiff(needed, names(events_df))
  if (length(miss) > 0) stop("Missing event vars after transforms: ", paste(miss, collapse = ", "))

  dat <- events_df %>%
    dplyr::select(all_of(needed)) %>%
    filter(!is.na(repo), !is.na(developer), !is.na(event_datetime)) %>%
    mutate(repo = as.character(repo), developer = as.character(developer), event_datetime = as.POSIXct(event_datetime, tz = "UTC")) %>%
    arrange(repo, event_datetime) %>%
    mutate(across(all_of(predictor_vars_final), safe_scale_vec))

  dat$event_index <- seq_len(nrow(dat))
  dev_levels <- sort(unique(dat$developer))
  dev_to_index <- setNames(seq_along(dev_levels), dev_levels)
  dat$dev_index <- dev_to_index[dat$developer]

  repo_seen_devs <- list()
  X_event <- vector("list", nrow(dat))
  chosen_actor_pos <- integer(nrow(dat))
  event_dev <- integer(nrow(dat))

  for (m in seq_len(nrow(dat))) {
    repo_m <- dat$repo[m]
    dev_m <- dat$developer[m]
    if (is.null(repo_seen_devs[[repo_m]])) repo_seen_devs[[repo_m]] <- character(0)

    risk_devs <- repo_seen_devs[[repo_m]]
    if (!(dev_m %in% risk_devs)) risk_devs <- c(risk_devs, dev_m)

    repo_hist <- dat[seq_len(m), , drop = FALSE]
    repo_hist <- repo_hist[repo_hist$repo == repo_m, , drop = FALSE]

    Xm <- matrix(0, nrow = length(risk_devs), ncol = length(predictor_vars_final))
    colnames(Xm) <- predictor_vars_final
    rownames(Xm) <- risk_devs

    for (ii in seq_along(risk_devs)) {
      dname <- risk_devs[ii]
      sub <- repo_hist[repo_hist$developer == dname, , drop = FALSE]
      last_row <- sub[nrow(sub), , drop = FALSE]
      Xm[ii, ] <- as.numeric(last_row[, predictor_vars_final, drop = FALSE])
    }

    X_event[[m]] <- Xm
    chosen_actor_pos[m] <- which(risk_devs == dev_m)
    event_dev[m] <- dev_to_index[dev_m]

    if (!(dev_m %in% repo_seen_devs[[repo_m]])) repo_seen_devs[[repo_m]] <- c(repo_seen_devs[[repo_m]], dev_m)
  }

  D <- length(dev_levels)
  E <- nrow(dat)
  P <- length(predictor_vars_final)
  dev_events <- split(seq_len(E), event_dev)

  list(dat = dat, predictor_vars = predictor_vars_final, E = E, P = P, D = D, dev_levels = dev_levels,
       X_event = X_event, chosen_actor_pos = chosen_actor_pos, event_dev = event_dev, dev_events = dev_events)
}

# ------------------------------------------------------------
# CHOICE LOG-LIKELIHOOD
# ------------------------------------------------------------

choice_loglik_by_class <- function(beta, prep) {
  out <- numeric(prep$C)
  for (c in seq_len(prep$C)) {
    Xc <- prep$X_choice[[c]]
    cp <- prep$chosen_pos[c]
    eta <- as.vector(Xc %*% beta)
    out[c] <- eta[cp] - logsumexp(eta)
  }
  out
}

init_loglik_by_class <- function(alpha, prep) {
  out <- numeric(prep$E)
  for (m in seq_len(prep$E)) {
    Xm <- prep$X_event[[m]]
    ap <- prep$chosen_actor_pos[m]
    eta <- as.vector(Xm %*% alpha)
    out[m] <- eta[ap] - logsumexp(eta)
  }
  out
}

# ------------------------------------------------------------
# WEIGHTED OBJECTIVES
# ------------------------------------------------------------

weighted_choice_obj <- function(beta, prep, choice_weights, lambda = 0) {
  ll <- 0
  grad <- numeric(prep$P)
  for (c in seq_len(prep$C)) {
    w <- choice_weights[c]
    if (w <= 0) next
    Xc <- prep$X_choice[[c]]
    cp <- prep$chosen_pos[c]
    eta <- as.vector(Xc %*% beta)
    p <- softmax(eta)
    x_chosen <- Xc[cp, ]
    x_bar <- as.vector(crossprod(p, Xc))
    ll <- ll + w * (eta[cp] - logsumexp(eta))
    grad <- grad + w * (x_chosen - x_bar)
  }
  ll <- ll - 0.5 * lambda * sum(beta^2)
  grad <- grad - lambda * beta
  list(value = -ll, grad = -grad)
}

weighted_init_obj <- function(alpha, prep, event_weights, lambda = 0) {
  ll <- 0
  grad <- numeric(prep$P)
  for (m in seq_len(prep$E)) {
    w <- event_weights[m]
    if (w <= 0) next
    Xm <- prep$X_event[[m]]
    ap <- prep$chosen_actor_pos[m]
    eta <- as.vector(Xm %*% alpha)
    p <- softmax(eta)
    x_chosen <- Xm[ap, ]
    x_bar <- as.vector(crossprod(p, Xm))
    ll <- ll + w * (eta[ap] - logsumexp(eta))
    grad <- grad + w * (x_chosen - x_bar)
  }
  ll <- ll - 0.5 * lambda * sum(alpha^2)
  grad <- grad - lambda * alpha
  list(value = -ll, grad = -grad)
}

fit_weighted_choice <- function(prep, weights, init_par, lambda = 0) {
  fn <- function(par) weighted_choice_obj(par, prep, weights, lambda)$value
  gr <- function(par) weighted_choice_obj(par, prep, weights, lambda)$grad
  optim(par = init_par, fn = fn, gr = gr, method = "BFGS",
        control = list(maxit = 1000, reltol = 1e-9))
}

fit_weighted_init <- function(prep, weights, init_par, lambda = 0) {
  fn <- function(par) weighted_init_obj(par, prep, weights, lambda)$value
  gr <- function(par) weighted_init_obj(par, prep, weights, lambda)$grad
  optim(par = init_par, fn = fn, gr = gr, method = "BFGS",
        control = list(maxit = 1000, reltol = 1e-9))
}

fit_pooled_choice <- function(prep, lambda = 0) {
  fit_weighted_choice(prep, rep(1, prep$C), rep(0, prep$P), lambda)$par
}

fit_pooled_init <- function(prep, lambda = 0) {
  fit_weighted_init(prep, rep(1, prep$E), rep(0, prep$P), lambda)$par
}

# ------------------------------------------------------------
# E-STEP / M-STEP / EM (unchanged)
# ------------------------------------------------------------

e_step_two_part <- function(choice_prep, init_prep, betas, alphas, pi_vec) {
  K <- ncol(betas)
  D <- choice_prep$D
  ll_choice_class <- matrix(0, nrow = choice_prep$C, ncol = K)
  ll_init_class <- matrix(0, nrow = init_prep$E, ncol = K)
  for (k in seq_len(K)) {
    ll_choice_class[, k] <- choice_loglik_by_class(betas[, k], choice_prep)
    ll_init_class[, k] <- init_loglik_by_class(alphas[, k], init_prep)
  }
  ll_dev <- matrix(0, nrow = D, ncol = K)
  for (d in seq_len(D)) {
    choice_ids <- choice_prep$dev_choices[[as.character(d)]]
    event_ids <- init_prep$dev_events[[as.character(d)]]
    choice_part <- if (length(choice_ids) > 0) colSums(ll_choice_class[choice_ids, , drop = FALSE]) else rep(0, K)
    init_part <- if (length(event_ids) > 0) colSums(ll_init_class[event_ids, , drop = FALSE]) else rep(0, K)
    ll_dev[d, ] <- choice_part + init_part
  }
  log_post_unnorm <- sweep(ll_dev, 2, log(pi_vec), `+`)
  responsibilities <- matrix(0, nrow = D, ncol = K)
  obs_loglik <- 0
  for (d in seq_len(D)) {
    lse <- logsumexp(log_post_unnorm[d, ])
    responsibilities[d, ] <- exp(log_post_unnorm[d, ] - lse)
    obs_loglik <- obs_loglik + lse
  }
  list(responsibilities = responsibilities, logLik = obs_loglik, ll_dev = ll_dev)
}

m_step_two_part <- function(choice_prep, init_prep, responsibilities,
                            current_betas, current_alphas, lambda = 0) {
  K <- ncol(responsibilities)
  pi_new <- colMeans(responsibilities)
  choice_w <- matrix(0, nrow = choice_prep$C, ncol = K)
  for (c in seq_len(choice_prep$C)) {
    d <- choice_prep$choice_dev[c]
    choice_w[c, ] <- responsibilities[d, ]
  }
  init_w <- matrix(0, nrow = init_prep$E, ncol = K)
  for (m in seq_len(init_prep$E)) {
    d <- init_prep$event_dev[m]
    init_w[m, ] <- responsibilities[d, ]
  }
  betas_new <- matrix(0, nrow = choice_prep$P, ncol = K)
  rownames(betas_new) <- choice_prep$predictor_vars
  colnames(betas_new) <- paste0("class_", seq_len(K))
  alphas_new <- matrix(0, nrow = init_prep$P, ncol = K)
  rownames(alphas_new) <- init_prep$predictor_vars
  colnames(alphas_new) <- paste0("class_", seq_len(K))
  for (k in seq_len(K)) {
    fit_b <- fit_weighted_choice(choice_prep, choice_w[, k], current_betas[, k], lambda)
    betas_new[, k] <- fit_b$par
    fit_a <- fit_weighted_init(init_prep, init_w[, k], current_alphas[, k], lambda)
    alphas_new[, k] <- fit_a$par
  }
  list(pi = pi_new, betas = betas_new, alphas = alphas_new)
}

fit_two_part_em_once <- function(choice_prep, init_prep, K, lambda = 0,
                                 max_iter = 150, tol = 1e-6,
                                 init_noise_sd = 0.2, verbose = TRUE) {
  pooled_beta <- fit_pooled_choice(choice_prep, lambda)
  pooled_alpha <- fit_pooled_init(init_prep, lambda)
  betas <- matrix(0, nrow = choice_prep$P, ncol = K)
  alphas <- matrix(0, nrow = init_prep$P, ncol = K)
  for (k in seq_len(K)) {
    betas[, k] <- pooled_beta + rnorm(choice_prep$P, 0, init_noise_sd)
    alphas[, k] <- pooled_alpha + rnorm(init_prep$P, 0, init_noise_sd)
  }
  rownames(betas) <- choice_prep$predictor_vars
  rownames(alphas) <- init_prep$predictor_vars
  colnames(betas) <- paste0("class_", seq_len(K))
  colnames(alphas) <- paste0("class_", seq_len(K))
  pi_vec <- rep(1 / K, K)
  trace <- numeric(max_iter)
  converged <- FALSE
  for (iter in seq_len(max_iter)) {
    estep <- e_step_two_part(choice_prep, init_prep, betas, alphas, pi_vec)
    trace[iter] <- estep$logLik
    if (verbose) cat(sprintf("K=%d iter=%d logLik=%.6f\n", K, iter, estep$logLik))
    mstep <- m_step_two_part(choice_prep, init_prep, estep$responsibilities,
                             betas, alphas, lambda)
    pi_vec <- mstep$pi
    betas <- mstep$betas
    alphas <- mstep$alphas
    if (iter > 1) {
      if (abs(trace[iter] - trace[iter - 1]) < tol) {
        converged <- TRUE
        trace <- trace[seq_len(iter)]
        break
      }
    }
  }
  final_estep <- e_step_two_part(choice_prep, init_prep, betas, alphas, pi_vec)
  list(K = K, converged = converged, logLik = final_estep$logLik,
       pi = pi_vec, betas = betas, alphas = alphas,
       responsibilities = final_estep$responsibilities,
       ll_dev = final_estep$ll_dev, trace = trace)
}

fit_two_part_em_multistart <- function(choice_prep, init_prep, K,
                                       n_starts = 4, lambda = 0,
                                       max_iter = 150, tol = 1e-6,
                                       init_noise_sd = 0.2, verbose = TRUE) {
  fits <- vector("list", n_starts)
  best_ll <- -Inf
  best_idx <- NA
  for (s in seq_len(n_starts)) {
    if (verbose) cat("\n============================\n")
    if (verbose) cat("K =", K, " start =", s, "\n")
    if (verbose) cat("============================\n")
    fit_s <- fit_two_part_em_once(choice_prep, init_prep, K, lambda,
                                  max_iter, tol, init_noise_sd, verbose)
    fits[[s]] <- fit_s
    if (fit_s$logLik > best_ll) {
      best_ll <- fit_s$logLik
      best_idx <- s
    }
  }
  best_fit <- fits[[best_idx]]
  best_fit$best_start <- best_idx
  best_fit$all_starts <- fits
  best_fit
}

count_params_two_part <- function(K, P_choice, P_init) {
  K * P_choice + K * P_init + (K - 1)
}

# ------------------------------------------------------------
# Score / Hessian / robust SEs (unchanged)
# ------------------------------------------------------------

choice_score_hessian <- function(beta, prep) {
  C <- prep$C; P <- prep$P
  scores <- vector("list", C); hessians <- vector("list", C)
  for (c in seq_len(C)) {
    Xc <- prep$X_choice[[c]]; cp <- prep$chosen_pos[c]
    eta <- as.vector(Xc %*% beta); p <- softmax(eta)
    x_chosen <- Xc[cp, ]; x_bar <- as.vector(crossprod(p, Xc))
    sc <- x_chosen - x_bar
    Xt_diag_p_X <- t(Xc) %*% (p * Xc)
    H <- -(Xt_diag_p_X - tcrossprod(x_bar, x_bar))
    scores[[c]] <- sc; hessians[[c]] <- H
  }
  list(scores = scores, hessians = hessians)
}

init_score_hessian <- function(alpha, prep) {
  E <- prep$E; P <- prep$P
  scores <- vector("list", E); hessians <- vector("list", E)
  for (m in seq_len(E)) {
    Xm <- prep$X_event[[m]]; ap <- prep$chosen_actor_pos[m]
    eta <- as.vector(Xm %*% alpha); p <- softmax(eta)
    x_chosen <- Xm[ap, ]; x_bar <- as.vector(crossprod(p, Xm))
    sc <- x_chosen - x_bar
    Xt_diag_p_X <- t(Xm) %*% (p * Xm)
    H <- -(Xt_diag_p_X - tcrossprod(x_bar, x_bar))
    scores[[m]] <- sc; hessians[[m]] <- H
  }
  list(scores = scores, hessians = hessians)
}

robust_vcov_choice_class <- function(beta, prep, responsibilities_k, ridge_lambda = 0) {
  sh <- choice_score_hessian(beta, prep)
  C <- prep$C; D <- prep$D; P <- prep$P
  H_sum <- matrix(0, P, P)
  for (c in seq_len(C)) {
    d <- prep$choice_dev[c]; w <- responsibilities_k[d]
    H_sum <- H_sum + w * sh$hessians[[c]]
  }
  H_sum <- H_sum - ridge_lambda * diag(P)
  score_dev <- vector("list", D)
  for (d in seq_len(D)) score_dev[[d]] <- rep(0, P)
  for (c in seq_len(C)) {
    d <- prep$choice_dev[c]; w <- responsibilities_k[d]
    score_dev[[d]] <- score_dev[[d]] + w * sh$scores[[c]]
  }
  M <- matrix(0, P, P)
  for (d in seq_len(D)) {
    sdv <- score_dev[[d]]
    M <- M + tcrossprod(sdv, sdv)
  }
  H_inv <- solve(-H_sum)
  H_inv %*% M %*% H_inv
}

robust_vcov_init_class <- function(alpha, prep, responsibilities_k, ridge_lambda = 0) {
  sh <- init_score_hessian(alpha, prep)
  E <- prep$E; D <- prep$D; P <- prep$P
  H_sum <- matrix(0, P, P)
  for (m in seq_len(E)) {
    d <- prep$event_dev[m]; w <- responsibilities_k[d]
    H_sum <- H_sum + w * sh$hessians[[m]]
  }
  H_sum <- H_sum - ridge_lambda * diag(P)
  score_dev <- vector("list", D)
  for (d in seq_len(D)) score_dev[[d]] <- rep(0, P)
  for (m in seq_len(E)) {
    d <- prep$event_dev[m]; w <- responsibilities_k[d]
    score_dev[[d]] <- score_dev[[d]] + w * sh$scores[[m]]
  }
  M <- matrix(0, P, P)
  for (d in seq_len(D)) {
    sdv <- score_dev[[d]]
    M <- M + tcrossprod(sdv, sdv)
  }
  H_inv <- solve(-H_sum)
  H_inv %*% M %*% H_inv
}

compute_two_part_ses <- function(fit, choice_prep, init_prep, ridge_lambda = 0) {
  K <- fit$K
  choice_se <- matrix(NA, nrow = choice_prep$P, ncol = K)
  rownames(choice_se) <- choice_prep$predictor_vars
  colnames(choice_se) <- paste0("class_", seq_len(K))
  choice_vcov <- vector("list", K)
  init_se <- matrix(NA, nrow = init_prep$P, ncol = K)
  rownames(init_se) <- init_prep$predictor_vars
  colnames(init_se) <- paste0("class_", seq_len(K))
  init_vcov <- vector("list", K)
  for (k in seq_len(K)) {
    rk <- fit$responsibilities[, k]
    V_choice_k <- robust_vcov_choice_class(fit$betas[, k], choice_prep, rk, ridge_lambda)
    choice_vcov[[k]] <- V_choice_k
    choice_se[, k] <- sqrt(diag(V_choice_k))
    V_init_k <- robust_vcov_init_class(fit$alphas[, k], init_prep, rk, ridge_lambda)
    init_vcov[[k]] <- V_init_k
    init_se[, k] <- sqrt(diag(V_init_k))
  }
  list(choice_se = choice_se, choice_vcov = choice_vcov,
       init_se = init_se, init_vcov = init_vcov)
}

compute_silhouette_ll <- function(ll_dev, assignments) {
  D <- nrow(ll_dev); K <- ncol(ll_dev)
  s <- numeric(D)
  for (d in seq_len(D)) {
    k <- assignments[d]
    a_i <- ll_dev[d, k]
    other <- setdiff(seq_len(K), k)
    b_i <- max(ll_dev[d, other])
    s[d] <- (a_i - b_i) / max(abs(a_i), abs(b_i))
  }
  s
}

# ============================================================
# LOAD DATA AND APPLY RESPECIFICATION
# ============================================================

cat("\n========================================\n")
cat("LOADING AND RESPECIFYING DATA\n")
cat("========================================\n")

choice_df <- read_parquet(choice_path) %>% as_tibble()
events_df <- read_parquet(events_path) %>% as_tibble()

# --- Choice-side respecification ---
# 1B: has_history indicator + active-centered recency interaction
# 2C: social_novelty = has_history * 1[no prior collaborators in thread]
choice_df <- choice_df %>%
  mutate(
    s07_has_history = as.integer(dt_since_thread_last_sec > 0),
    log_dt_thread = if_else(
      dt_since_thread_last_sec > 0,
      log(dt_since_thread_last_sec),
      NA_real_
    )
  )

mask_active <- choice_df$s07_has_history == 1
mean_log_active <- mean(choice_df$log_dt_thread[mask_active], na.rm = TRUE)
sd_log_active <- sd(choice_df$log_dt_thread[mask_active], na.rm = TRUE)

choice_df <- choice_df %>%
  mutate(
    s07_recency_active = if_else(
      s07_has_history == 1,
      (log_dt_thread - mean_log_active) / sd_log_active,
      0
    ),
    social_novelty = if_else(
      s07_has_history == 1 & prior_collaborators_in_thread == 0,
      1L, 0L
    )
  )
choice_df$log_dt_thread <- NULL

# --- Initiation-side respecification ---
# 3B: tenure standardized only over new_entrant=0 subset
mask_nonentrant <- events_df$new_entrant == 0
log1p_tenure_all <- log1p(events_df$dev_tenure_burnin_sec)
mean_tenure_active <- mean(log1p_tenure_all[mask_nonentrant], na.rm = TRUE)
sd_tenure_active <- sd(log1p_tenure_all[mask_nonentrant], na.rm = TRUE)

events_df <- events_df %>%
  mutate(
    tenure_nonentrant = if_else(
      new_entrant == 0,
      (log1p(dev_tenure_burnin_sec) - mean_tenure_active) / sd_tenure_active,
      0
    )
  )

# ============================================================
# COLLINEARITY DIAGNOSTIC (PRE-FIT)
# ============================================================

cat("\n========================================\n")
cat("PRE-FIT COLLINEARITY DIAGNOSTIC\n")
cat("========================================\n")

# Choice side
choice_check_vars <- c(
  "s03_dev_focus_halflife7d",
  "s06_pr_popularity_halflife7d",
  "s07_has_history",
  "s07_recency_active",
  "social_novelty",
  "s11_two_path_halflife7d",
  "log1p_pr_age_burnin_sec"
)
# Build the actual log1p version that the prep functions will create
choice_check_df <- choice_df %>%
  mutate(
    log1p_s06_pr_popularity_halflife7d = log1p(s06_pr_popularity_halflife7d),
    log1p_s11_two_path_halflife7d = log1p(s11_two_path_halflife7d)
  )
choice_check_actual <- c(
  "s03_dev_focus_halflife7d",
  "log1p_s06_pr_popularity_halflife7d",
  "s07_has_history",
  "s07_recency_active",
  "social_novelty",
  "log1p_s11_two_path_halflife7d",
  "log1p_pr_age_burnin_sec"
)

cat("\n--- Choice-side correlation matrix (after respec) ---\n")
choice_corr <- cor(choice_check_df[, choice_check_actual], use = "pairwise.complete.obs")
print(round(choice_corr, 3))

cat("\nMaximum |off-diagonal| correlation (choice):", round(max(abs(choice_corr - diag(diag(choice_corr)))), 3), "\n")

# Initiation side
init_check_vars <- c(
  "log1p_s02_dev_degree_halflife7d",
  "log1p_s16_inter_event_time_sec",
  "tenure_nonentrant",
  "log1p_s19_repo_familiarity_halflife7d",
  "log1p_s21_cross_project_events_halflife7d",
  "new_entrant"
)
init_check_df <- events_df %>%
  mutate(
    log1p_s02_dev_degree_halflife7d = log1p(s02_dev_degree_halflife7d),
    log1p_s16_inter_event_time_sec = log1p(s16_inter_event_time_sec),
    log1p_s19_repo_familiarity_halflife7d = log1p(s19_repo_familiarity_halflife7d),
    log1p_s21_cross_project_events_halflife7d = log1p(s21_cross_project_events_halflife7d)
  )

cat("\n--- Initiation-side correlation matrix (after respec) ---\n")
init_corr <- cor(init_check_df[, init_check_vars], use = "pairwise.complete.obs")
print(round(init_corr, 3))

cat("\nMaximum |off-diagonal| correlation (initiation):",
    round(max(abs(init_corr - diag(diag(init_corr)))), 3), "\n")

# Specific checks
cat("\n--- Targeted checks ---\n")
cat(sprintf("  r(has_history, recency_active)   = %+.3f  (was +0.97)\n",
            choice_corr["s07_has_history", "s07_recency_active"]))
cat(sprintf("  r(focus, social_novelty)         = %+.3f  (replaces -0.95)\n",
            choice_corr["s03_dev_focus_halflife7d", "social_novelty"]))
cat(sprintf("  r(tenure, new_entrant)           = %+.3f  (was -0.85)\n",
            init_corr["tenure_nonentrant", "new_entrant"]))

# ============================================================
# PREPARE DATA FOR EM
# ============================================================

choice_prep <- prepare_choice_data(choice_df, choice_predictors, choice_log1p_vars)
init_prep <- prepare_initiation_data(events_df, init_predictors_raw, init_log1p_vars)

choice_devs <- unique(choice_prep$dat$developer)
init_devs <- unique(init_prep$dat$developer)
common_devs <- intersect(choice_devs, init_devs)
if (length(common_devs) == 0) stop("No overlapping developers between choice and initiation data.")

choice_df2 <- choice_df %>% filter(developer %in% common_devs) %>%
  mutate(developer = as.character(developer))
events_df2 <- events_df %>% filter(developer %in% common_devs)

choice_prep <- prepare_choice_data(choice_df2, choice_predictors, choice_log1p_vars)
init_prep <- prepare_initiation_data(events_df2, init_predictors_raw, init_log1p_vars)

stopifnot(choice_prep$D == init_prep$D)
stopifnot(setequal(choice_prep$dat$developer, init_prep$dat$developer))

cat("\nPrepared data:\n")
cat("  Choice sets:", choice_prep$C, "\n")
cat("  Choice developers:", choice_prep$D, "\n")
cat("  Initiation events:", init_prep$E, "\n")
cat("  Initiation developers:", init_prep$D, "\n")
cat("  Choice predictors:", paste(choice_prep$predictor_vars, collapse = ", "), "\n")
cat("  Init predictors:  ", paste(init_prep$predictor_vars, collapse = ", "), "\n")

# ============================================================
# FIT MODELS
# ============================================================

fit_list <- list()
fit_summary <- list()

for (K in K_values) {
  cat("\n\n##############################################\n")
  cat("FITTING K =", K, "\n")
  cat("##############################################\n")

  fit_k <- fit_two_part_em_multistart(
    choice_prep = choice_prep, init_prep = init_prep, K = K,
    n_starts = n_starts, lambda = ridge_lambda,
    max_iter = max_iter, tol = tol,
    init_noise_sd = init_noise_sd, verbose = verbose
  )
  fit_list[[as.character(K)]] <- fit_k

  n_params <- count_params_two_part(K, choice_prep$P, init_prep$P)

  # ICL: BIC + 2 * (negative classification entropy)
  # Favors mixtures with cleanly separated classes; penalizes fuzzy posteriors
  # ICL = -2 * logLik(complete) + log(N) * n_params
  # Approximation: ICL = BIC + 2 * sum(- p log p) summed over devs and classes
  if (K == 1) {
    classification_entropy <- 0
    avg_max_post <- 1
  } else {
    resp <- fit_k$responsibilities
    resp_safe <- pmax(resp, 1e-12)
    classification_entropy <- -sum(resp * log(resp_safe))
    avg_max_post <- mean(apply(resp, 1, max))
  }
  bic_val <- -2 * fit_k$logLik + log(choice_prep$D) * n_params
  icl_val <- bic_val + 2 * classification_entropy

  fit_summary[[as.character(K)]] <- tibble(
    K = K,
    converged = fit_k$converged,
    logLik = fit_k$logLik,
    n_params = n_params,
    AIC = -2 * fit_k$logLik + 2 * n_params,
    BIC = bic_val,
    classification_entropy = round(classification_entropy, 2),
    ICL = icl_val,
    avg_max_posterior = round(avg_max_post, 3),
    best_start = fit_k$best_start
  )

  # Sanity report for K=1
  if (K == 1) {
    cat("\n--- K=1 SANITY CHECK ---\n")
    cat("If tenure_nonentrant or any other coefficient is implausibly large here\n")
    cat("(say, |coef| > 5 on a standardized variable), the issue is within-risk-set\n")
    cat("perfect prediction or specification, NOT mixture degeneracy.\n\n")
    cat("Initiation coefficients (K=1):\n")
    print(round(fit_k$alphas, 3))
    cat("\nChoice coefficients (K=1):\n")
    print(round(fit_k$betas, 3))
    max_init_abs <- max(abs(fit_k$alphas))
    max_choice_abs <- max(abs(fit_k$betas))
    cat(sprintf("\nMax |init coef|   = %.3f\n", max_init_abs))
    cat(sprintf("Max |choice coef| = %.3f\n", max_choice_abs))
    if (max_init_abs > 5 || max_choice_abs > 5) {
      cat("WARNING: large coefficient at K=1. Investigate before interpreting K>=2 mixtures.\n")
    } else {
      cat("OK: coefficients at K=1 are within plausible range. Mixture results below should be interpretable.\n")
    }
  }

  # Save outputs
  class_df <- tibble(class = paste0("class_", seq_len(K)), share = fit_k$pi)
  write_csv(class_df, file.path(out_dir, paste0("two_part_K", K, "_class_shares.csv")))

  choice_coef_df <- as.data.frame(fit_k$betas)
  choice_coef_df$term <- rownames(fit_k$betas)
  choice_coef_df <- choice_coef_df %>% relocate(term)
  write_csv(choice_coef_df, file.path(out_dir, paste0("two_part_K", K, "_choice_coefficients.csv")))

  init_coef_df <- as.data.frame(fit_k$alphas)
  init_coef_df$term <- rownames(fit_k$alphas)
  init_coef_df <- init_coef_df %>% relocate(term)
  write_csv(init_coef_df, file.path(out_dir, paste0("two_part_K", K, "_initiation_coefficients.csv")))

  resp_df <- as.data.frame(fit_k$responsibilities)
  colnames(resp_df) <- paste0("class_", seq_len(K))
  resp_df$dev_index <- seq_len(nrow(resp_df))
  write_csv(resp_df, file.path(out_dir, paste0("two_part_K", K, "_developer_posteriors.csv")))

  trace_df <- tibble(iter = seq_along(fit_k$trace), logLik = fit_k$trace)
  write_csv(trace_df, file.path(out_dir, paste0("two_part_K", K, "_trace.csv")))

  se_out <- compute_two_part_ses(fit_k, choice_prep, init_prep, ridge_lambda)

  choice_se_df <- as.data.frame(se_out$choice_se)
  choice_se_df$term <- rownames(se_out$choice_se)
  choice_se_df <- choice_se_df %>% relocate(term)
  write_csv(choice_se_df, file.path(out_dir, paste0("two_part_K", K, "_choice_std_errors.csv")))

  init_se_df <- as.data.frame(se_out$init_se)
  init_se_df$term <- rownames(se_out$init_se)
  init_se_df <- init_se_df %>% relocate(term)
  write_csv(init_se_df, file.path(out_dir, paste0("two_part_K", K, "_initiation_std_errors.csv")))

  choice_coef_long <- choice_coef_df %>% pivot_longer(-term, names_to = "class", values_to = "estimate")
  choice_se_long <- choice_se_df %>% pivot_longer(-term, names_to = "class", values_to = "std_error")
  choice_coef_with_se <- choice_coef_long %>%
    left_join(choice_se_long, by = c("term", "class")) %>%
    mutate(z = estimate / std_error,
           p_value = 2 * pnorm(-abs(z)),
           odds_ratio = exp(estimate),
           or_conf_low = exp(estimate - 1.96 * std_error),
           or_conf_high = exp(estimate + 1.96 * std_error))
  write_csv(choice_coef_with_se, file.path(out_dir, paste0("two_part_K", K, "_choice_coef_with_se.csv")))

  init_coef_long <- init_coef_df %>% pivot_longer(-term, names_to = "class", values_to = "estimate")
  init_se_long <- init_se_df %>% pivot_longer(-term, names_to = "class", values_to = "std_error")
  init_coef_with_se <- init_coef_long %>%
    left_join(init_se_long, by = c("term", "class")) %>%
    mutate(z = estimate / std_error,
           p_value = 2 * pnorm(-abs(z)),
           hazard_ratio = exp(estimate),
           hr_conf_low = exp(estimate - 1.96 * std_error),
           hr_conf_high = exp(estimate + 1.96 * std_error))
  write_csv(init_coef_with_se, file.path(out_dir, paste0("two_part_K", K, "_initiation_coef_with_se.csv")))
}

fit_summary_df <- bind_rows(fit_summary)

cat("\n\n========================================\n")
cat("FIT SUMMARY ACROSS K\n")
cat("========================================\n")
print(fit_summary_df)
write_csv(fit_summary_df, file.path(out_dir, "two_part_fit_summary.csv"))

cat("\nSaved outputs to:", out_dir, "\n")

# ============================================================
# REGIME-CONFLATION COMPARISON: K=1 vs K=3
# ------------------------------------------------------------
# For each predictor we compute:
#   - pooled estimate  (K=1)
#   - mixture-weighted average of regime-specific estimates (K=3)
#   - regime spread (max - min across K=3 regimes)
#   - any-regime sign disagreement with K=1
#   - attenuation flag: |pooled| < min |regime|
#
# This is the empirical bet of the regime-conflation framing:
# at least some mechanisms should show meaningful spread,
# attenuation, or sign disagreement between pooled and regime
# estimates. If everything sits flat, the framing is hollow.
# ============================================================

build_conflation_table <- function(coefs1, coefs3, pi3, side_label) {
  # coefs1: P x 1 matrix (K=1)
  # coefs3: P x 3 matrix (K=3)
  # pi3: length-3 vector of class shares
  pooled <- as.numeric(coefs1[, 1])
  weighted_avg <- as.numeric(coefs3 %*% pi3)
  regime_min <- apply(coefs3, 1, min)
  regime_max <- apply(coefs3, 1, max)
  regime_spread <- regime_max - regime_min
  abs_min_regime <- apply(abs(coefs3), 1, min)
  abs_max_regime <- apply(abs(coefs3), 1, max)
  # any regime has opposite sign from pooled (and pooled is non-zero)
  sign_disagree <- vapply(
    seq_along(pooled),
    function(i) {
      if (abs(pooled[i]) < 1e-6) return(FALSE)
      any(sign(coefs3[i, ]) != sign(pooled[i]) & abs(coefs3[i, ]) > 0.05)
    },
    logical(1)
  )
  attenuation <- abs(pooled) < abs_min_regime - 0.05
  amplification <- abs(pooled) > abs_max_regime + 0.05
  tibble(
    side = side_label,
    term = rownames(coefs1),
    pooled_K1 = round(pooled, 3),
    weighted_avg_K3 = round(weighted_avg, 3),
    diff_pooled_vs_avg = round(pooled - weighted_avg, 3),
    regime_min = round(regime_min, 3),
    regime_max = round(regime_max, 3),
    regime_spread = round(regime_spread, 3),
    sign_disagree = sign_disagree,
    attenuated = attenuation,
    amplified = amplification
  )
}

# ============================================================
# MODEL-SELECTION SUMMARY: pick K* by ICL, with BIC tiebreaker
# ICL is preferred for the discrete-types defense because it
# additionally penalizes fuzzy posterior assignments — a model
# that shaves likelihood but produces blurry classes will lose.
# ============================================================

cand <- fit_summary_df %>% filter(K >= 2)
if (nrow(cand) > 0) {
  k_star_icl <- cand$K[which.min(cand$ICL)]
  k_star_bic <- cand$K[which.min(cand$BIC)]
  cat("\n--- Model selection (K >= 2 candidates) ---\n")
  cat(sprintf("K* by ICL = %d\n", k_star_icl))
  cat(sprintf("K* by BIC = %d\n", k_star_bic))
  if (k_star_icl != k_star_bic) {
    cat("NOTE: ICL and BIC disagree. ICL favors cleanly separated mixtures;\n")
    cat("BIC favors fit. Disagreement = the K with extra fit produces fuzzy classes.\n")
    cat("For the kinds-vs-degrees defense, ICL is the harder bar to clear.\n")
  }
} else {
  k_star_icl <- 3
  k_star_bic <- 3
}

# Compare K=1 to K* (whichever K the data prefer), not hardcoded K=3
k_compare <- as.character(k_star_icl)

if (all(c("1", k_compare) %in% names(fit_list))) {
  fit1 <- fit_list[["1"]]
  fitK <- fit_list[[k_compare]]

  conflation_choice <- build_conflation_table(
    fit1$betas, fitK$betas, fitK$pi, "choice"
  )
  conflation_init <- build_conflation_table(
    fit1$alphas, fitK$alphas, fitK$pi, "initiation"
  )
  conflation_all <- bind_rows(conflation_init, conflation_choice)

  cat("\n\n========================================\n")
  cat(sprintf("REGIME-CONFLATION COMPARISON (K=1 vs K=%s)\n", k_compare))
  cat("========================================\n")
  cat(sprintf("class shares (K=%s):", k_compare),
      paste(round(fitK$pi, 3), collapse = ", "), "\n\n")
  print(conflation_all, n = nrow(conflation_all))

  cat("\n--- Predictors with sign disagreement across regimes ---\n")
  flagged_sign <- conflation_all %>% filter(sign_disagree)
  if (nrow(flagged_sign) == 0) {
    cat("(none) -- pooled-vs-regime signs are consistent throughout.\n")
  } else {
    print(flagged_sign)
  }

  cat("\n--- Predictors where pooled estimate is smaller in magnitude than every regime (attenuation) ---\n")
  flagged_att <- conflation_all %>% filter(attenuated)
  if (nrow(flagged_att) == 0) {
    cat("(none)\n")
  } else {
    print(flagged_att)
  }

  cat("\n--- Predictors where pooled estimate is larger in magnitude than every regime (amplification) ---\n")
  flagged_amp <- conflation_all %>% filter(amplified)
  if (nrow(flagged_amp) == 0) {
    cat("(none)\n")
  } else {
    print(flagged_amp)
  }

  # Summary read for the user
  n_total <- nrow(conflation_all)
  n_flagged <- nrow(conflation_all %>% filter(sign_disagree | attenuated | amplified))
  cat(sprintf(
    "\nSUMMARY: %d / %d predictors show regime conflation evidence (sign disagree, attenuation, or amplification).\n",
    n_flagged, n_total
  ))
  if (n_flagged == 0) {
    cat("WARNING: no predictors show conflation evidence. The regime-conflation framing\n")
    cat("would not be empirically supported by these data; reconsider the reframe.\n")
  } else if (n_flagged < 3) {
    cat("CAUTION: only a small number of predictors show conflation evidence.\n")
    cat("The reframe is defensible but the empirical demonstration will be thin.\n")
  } else {
    cat("OK: multiple predictors show conflation evidence; the reframe has empirical traction.\n")
  }

  conflation_outfile <- sprintf("regime_conflation_K1_vs_K%s.csv", k_compare)
  write_csv(conflation_all, file.path(out_dir, conflation_outfile))
  cat("\nWrote", conflation_outfile, "\n")
}

# ============================================================
# POST-HOC DIAGNOSTICS — runs for K* (ICL), and also K=3 if
# different (so the comparison to the original-spec K=3 results
# is preserved).
# ============================================================

run_post_hoc <- function(K, fit_k, choice_prep, init_prep, out_dir) {
  cat("\n\n##############################################\n")
  cat(sprintf("POST-HOC DIAGNOSTICS for K = %d\n", K))
  cat("##############################################\n")

  class_assign <- max.col(fit_k$responsibilities)
  cat(sprintf("\n--- K=%d class assignment counts ---\n", K))
  print(table(class_assign))
  print(prop.table(table(class_assign)))

  max_post <- apply(fit_k$responsibilities, 1, max)
  cat(sprintf("\n--- K=%d posterior certainty by class ---\n", K))
  print(tapply(max_post, class_assign, summary))

  cat(sprintf("\n--- K=%d silhouette (likelihood-based) ---\n", K))
  print(summary(compute_silhouette_ll(fit_k$ll_dev, class_assign)))

  # ----------------------------------------------------------
  # CLAIM-1 OPERATIONALIZATION: counterfactual prediction divergence
  # For a sample of choice sets, compute P_k(j) under each archetype's
  # parameters. Show that archetypes choose different alternatives
  # under the SAME context, not just produce different summaries.
  # If archetypes pick the same argmax 95%+ of the time, dispositional
  # identity is hollow.
  # ----------------------------------------------------------
  if (K >= 2) {
    cat(sprintf("\n--- K=%d CLAIM 1: counterfactual prediction divergence ---\n", K))

    set.seed(42)
    n_sample <- min(2000L, choice_prep$C)
    sampled_cs <- sample.int(choice_prep$C, n_sample)

    argmax_by_class <- matrix(NA_integer_, nrow = n_sample, ncol = K)
    js_divs <- rep(NA_real_, n_sample)

    for (i in seq_along(sampled_cs)) {
      cs <- sampled_cs[i]
      Xc <- choice_prep$X_choice[[cs]]
      n_alt <- nrow(Xc)
      if (n_alt < 2) next
      probs <- matrix(NA_real_, nrow = n_alt, ncol = K)
      for (k in seq_len(K)) {
        eta_cs <- as.numeric(Xc %*% fit_k$betas[, k])
        eta_cs <- eta_cs - max(eta_cs)
        p <- exp(eta_cs); p <- p / sum(p)
        probs[, k] <- p
        argmax_by_class[i, k] <- which.max(eta_cs)
      }
      m <- rowMeans(probs)
      kl_terms <- numeric(K)
      for (k in seq_len(K)) {
        kl_terms[k] <- sum(probs[, k] * (log(pmax(probs[, k], 1e-12)) - log(pmax(m, 1e-12))))
      }
      js_divs[i] <- mean(kl_terms)
    }

    valid_argmax <- which(!is.na(argmax_by_class[, 1]))
    n_disagree <- sum(apply(argmax_by_class[valid_argmax, , drop = FALSE], 1,
                            function(r) length(unique(r)) > 1))
    pct_disagree <- 100 * n_disagree / length(valid_argmax)

    cat(sprintf("Choice sets where archetypes disagree on argmax: %.1f%% (%d / %d)\n",
                pct_disagree, n_disagree, length(valid_argmax)))
    cat(sprintf("Mean JS divergence between archetype distributions: %.3f\n",
                mean(js_divs, na.rm = TRUE)))
    cat(sprintf("Reference: JS divergence ranges 0 to log(K). Upper bound here = %.2f\n",
                log(K)))
    if (pct_disagree < 10) {
      cat("WARNING: archetypes rarely disagree on argmax. Claim 1 (counterfactual\n")
      cat("identity) is empirically thin -- archetypes differ in propensities but\n")
      cat("would mostly pick the same alternative.\n")
    } else if (pct_disagree < 30) {
      cat("CAUTION: archetypes disagree on argmax in a minority of cases.\n")
      cat("Claim 1 is defensible but not strong.\n")
    } else {
      cat("OK: archetypes disagree on argmax in a substantial fraction of cases.\n")
      cat("Claim 1 has empirical traction.\n")
    }
  }

  # ----------------------------------------------------------
  # STABILITY: cross-repository class share
  # For each repo, what fraction of its init events are by class-k devs?
  # Stable shares across repos = supports "type proportions stable across
  # communities" prediction. Drift = communities differ in archetype mix.
  # ----------------------------------------------------------
  if (K >= 2 && "repo" %in% colnames(init_prep$dat)) {
    cat(sprintf("\n--- K=%d STABILITY: cross-repo class share ---\n", K))

    # dev_index = as.integer(factor(developer)), so factor levels map index -> name
    dev_idx_to_dev <- levels(factor(choice_prep$dat$developer))
    if (length(dev_idx_to_dev) != length(class_assign)) {
      stop("dev label/class_assign length mismatch in cross-repo block")
    }
    dev_class_df <- tibble(
      developer = dev_idx_to_dev,
      class_assigned = class_assign
    )

    init_with_class <- init_prep$dat %>%
      mutate(developer = as.character(developer)) %>%
      left_join(dev_class_df, by = "developer") %>%
      filter(!is.na(class_assigned))

    repo_event_counts <- init_with_class %>%
      group_by(repo) %>%
      summarise(n_events = n(), .groups = "drop") %>%
      filter(n_events >= 50)  # only repos with enough activity

    repo_share <- init_with_class %>%
      filter(repo %in% repo_event_counts$repo) %>%
      count(repo, class_assigned) %>%
      group_by(repo) %>%
      mutate(share = n / sum(n)) %>%
      ungroup() %>%
      select(repo, class_assigned, share) %>%
      pivot_wider(names_from = class_assigned, values_from = share,
                  names_prefix = "share_class_", values_fill = 0)

    cat(sprintf("Repos with >= 50 init events: %d\n", nrow(repo_share)))
    if (nrow(repo_share) >= 3) {
      share_cols <- grep("^share_class_", names(repo_share), value = TRUE)
      share_summary <- repo_share %>%
        select(all_of(share_cols)) %>%
        summarise(across(everything(),
                         list(mean = ~mean(.x), sd = ~sd(.x),
                              min = ~min(.x), max = ~max(.x))))
      cat("Class share across repos (mean, SD, min, max):\n")
      print(share_summary)
      max_sd <- max(sapply(repo_share[, share_cols], sd))
      cat(sprintf("Max across-repo SD of class shares: %.3f\n", max_sd))
      if (max_sd > 0.20) {
        cat("CAUTION: class shares vary substantially across repos (SD > 0.20).\n")
        cat("'Type proportions stable across communities' prediction is at risk.\n")
      } else {
        cat("OK: class shares are relatively stable across repos.\n")
      }
      write_csv(repo_share, file.path(out_dir, sprintf("K%d_repo_class_shares.csv", K)))
    }
  }

  # ----------------------------------------------------------
  # STABILITY: within-actor split-half consistency
  # Split each developer's events into early/late halves; classify
  # each half independently using fitted parameters; report agreement.
  # Tests whether archetype is a stable behavioral identity vs transient.
  # ----------------------------------------------------------
  if (K >= 2) {
    cat(sprintf("\n--- K=%d STABILITY: within-actor split-half consistency ---\n", K))

    # Recompute per-event/per-class log-lik using fitted params
    K_use <- K
    ll_choice_class <- matrix(0, nrow = choice_prep$C, ncol = K_use)
    ll_init_class <- matrix(0, nrow = init_prep$E, ncol = K_use)
    for (k in seq_len(K_use)) {
      ll_choice_class[, k] <- choice_loglik_by_class(fit_k$betas[, k], choice_prep)
      ll_init_class[, k] <- init_loglik_by_class(fit_k$alphas[, k], init_prep)
    }

    D <- choice_prep$D
    half_class <- matrix(NA_integer_, nrow = D, ncol = 2)  # [, 1] = early half class, [, 2] = late
    n_min <- 6L
    for (d in seq_len(D)) {
      cids <- choice_prep$dev_choices[[as.character(d)]]
      eids <- init_prep$dev_events[[as.character(d)]]
      total <- length(cids) + length(eids)
      if (total < n_min) next
      # split each list at its midpoint (assumes choice_id and event ordering ~ time)
      n_c <- length(cids); n_e <- length(eids)
      cids_early <- cids[seq_len(floor(n_c/2))]
      cids_late <- if (n_c > 0) cids[(floor(n_c/2)+1):n_c] else integer(0)
      eids_early <- eids[seq_len(floor(n_e/2))]
      eids_late <- if (n_e > 0) eids[(floor(n_e/2)+1):n_e] else integer(0)

      ll_early <- numeric(K_use); ll_late <- numeric(K_use)
      for (k in seq_len(K_use)) {
        ll_early[k] <- (if (length(cids_early) > 0) sum(ll_choice_class[cids_early, k]) else 0) +
                      (if (length(eids_early) > 0) sum(ll_init_class[eids_early, k]) else 0)
        ll_late[k]  <- (if (length(cids_late) > 0) sum(ll_choice_class[cids_late, k]) else 0) +
                      (if (length(eids_late) > 0) sum(ll_init_class[eids_late, k]) else 0)
      }
      half_class[d, 1] <- which.max(ll_early)
      half_class[d, 2] <- which.max(ll_late)
    }

    valid <- which(!is.na(half_class[, 1]) & !is.na(half_class[, 2]))
    if (length(valid) > 0) {
      agreement <- mean(half_class[valid, 1] == half_class[valid, 2])
      cat(sprintf("Developers with >= %d events: %d\n", n_min, length(valid)))
      cat(sprintf("Within-actor split-half agreement: %.3f\n", agreement))
      cat("\nSplit-half crosstab (rows = early half class, cols = late half class):\n")
      print(table(early = half_class[valid, 1], late = half_class[valid, 2]))
      if (agreement < 0.55) {
        cat("CAUTION: low within-actor stability. Archetype assignment is unstable\n")
        cat("over time within developers. Static-mixture commitment is hard to defend;\n")
        cat("dynamic-mixture (HMM-style) extension may be required.\n")
      } else if (agreement < 0.75) {
        cat("MIXED: moderate within-actor stability. Defensible but not strong.\n")
      } else {
        cat("OK: high within-actor stability. Archetypes look like durable identities,\n")
        cat("not transient regimes. Static-mixture commitment is empirically supported.\n")
      }
    }
  }

  # ----------------------------------------------------------
  # Compare to original-spec K=3 (only at K=3 since labels match-able)
  # ----------------------------------------------------------
  if (K == 3) {
    old_post_path <- file.path("r_outputs_two_part_em", "two_part_K3_developer_posteriors.csv")
    if (file.exists(old_post_path)) {
      old_post <- read_csv(old_post_path, show_col_types = FALSE)
      old_class <- max.col(as.matrix(old_post[, paste0("class_", 1:3)]))
      if (length(old_class) == length(class_assign)) {
        cat("\n--- Class-assignment agreement: respec vs original ---\n")
        cat("Note: class labels are unidentified (label switching). Showing crosstab:\n")
        print(table(original = old_class, respec = class_assign))
        if (requireNamespace("gtools", quietly = TRUE)) {
          perms <- gtools::permutations(3, 3)
          best_agree <- 0
          for (i in seq_len(nrow(perms))) {
            relabel <- perms[i, ]
            agree <- mean(relabel[old_class] == class_assign)
            if (agree > best_agree) best_agree <- agree
          }
          cat(sprintf("Best-permutation agreement rate: %.3f\n", best_agree))
        }
      }
    }
  }
}

# Run for K* (ICL) and additionally K=3 if it's not the same
ks_to_diagnose <- unique(c(k_star_icl, if ("3" %in% names(fit_list)) 3L else NULL))
ks_to_diagnose <- ks_to_diagnose[as.character(ks_to_diagnose) %in% names(fit_list)]
for (K in ks_to_diagnose) {
  fit_k <- fit_list[[as.character(K)]]
  run_post_hoc(K, fit_k, choice_prep, init_prep, out_dir)
}

cat("\n\n========================================\n")
cat("OVERALL READ\n")
cat("========================================\n")
cat(sprintf("K* (by ICL) = %d\n", k_star_icl))
cat("Theory claims and how to read the diagnostics:\n")
cat("  Claim 1 (counterfactual identity): need >30%% argmax disagreement\n")
cat("                                     and JS div > ~0.05 to be solid.\n")
cat("  Claim 2 (kinds vs degrees): need ICL drop from K=1 to K* and\n")
cat("                              high posterior certainty (avg max > 0.85).\n")
cat("  Stability: need cross-repo class-share SD < 0.20 AND within-actor\n")
cat("             split-half agreement > 0.70 to defend static-mixture.\n")

cat("\nDone.\n")
