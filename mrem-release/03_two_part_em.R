# ============================================================
# two_part_latent_rem_em.R
#
# Developer-level latent class REM via custom EM
#
# Part 1: initiation model (who acts next)
# Part 2: choice model (which thread is chosen, conditional on acting)
#
# Inputs:
#   oss_dev_pr_choice_dataset.parquet
#   oss_dev_pr_events_with_histories.parquet
#
# Outputs:
#   r_outputs_two_part_em/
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

out_dir <- "r_outputs_two_part_em"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# Choice-side predictors (alternative-specific)
choice_predictors <- c(
  "s03_dev_focus_halflife7d",
  "s04_exploration_halflife7d",
  "s06_pr_popularity_halflife7d",
  "s07_has_history",
  "s07_pr_recency_log",
  "s11_two_path_halflife7d",
  "log1p_pr_age_burnin_sec"
)

# Initiation-side predictors (actor-specific, evaluated at each event)
# These should vary across candidate developers in the same repo/time risk set.
init_predictors_raw <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "dev_tenure_burnin_sec",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d",
  "s17_hour_sin",
  "s17_hour_cos",
  "s17_dow_sin",
  "s17_dow_cos",
  "new_entrant"
)

# Indicate need for log scale
choice_log1p_vars <- c(
  "s06_pr_popularity_halflife7d",
  "s11_two_path_halflife7d"    
)

init_log1p_vars <- c(
  "s02_dev_degree_halflife7d",
  "s16_inter_event_time_sec",
  "dev_tenure_burnin_sec",
  "s19_repo_familiarity_halflife7d",
  "s21_cross_project_events_halflife7d"
)

init_zero_fill_with_indicator <- character(0)

K_values <- c(1, 2, 3, 4)

max_iter <- 150
tol <- 1e-6
n_starts <- 4
ridge_lambda <- 1e-4
init_noise_sd <- 0.20
verbose <- TRUE

set.seed(123)

# ============================================================
# HELPERS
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
# CHOICE DATA PREP
# ------------------------------------------------------------

prepare_choice_data <- function(choice_df, predictor_vars, log1p_vars = character(0)) {
  choice_df <- add_log1p_vars(choice_df, log1p_vars)
  predictor_vars_final <- expand_predictor_names(base_vars = predictor_vars, log1p_vars = log1p_vars)
  
  needed <- c("choice_id", "developer", "y", predictor_vars_final)
  miss <- setdiff(needed, names(choice_df))
  if (length(miss) > 0) stop("Missing choice vars: ", paste(miss, collapse = ", "))
  
  dat <- choice_df %>%
    select(all_of(needed)) %>%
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
    select(all_of(needed)) %>%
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

# ------------------------------------------------------------
# INITIATION LOG-LIKELIHOOD
# ------------------------------------------------------------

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
  
  optim(
    par = init_par,
    fn = fn,
    gr = gr,
    method = "BFGS",
    control = list(maxit = 1000, reltol = 1e-9)
  )
}

fit_weighted_init <- function(prep, weights, init_par, lambda = 0) {
  fn <- function(par) weighted_init_obj(par, prep, weights, lambda)$value
  gr <- function(par) weighted_init_obj(par, prep, weights, lambda)$grad
  
  optim(
    par = init_par,
    fn = fn,
    gr = gr,
    method = "BFGS",
    control = list(maxit = 1000, reltol = 1e-9)
  )
}

fit_pooled_choice <- function(prep, lambda = 0) {
  fit_weighted_choice(prep, rep(1, prep$C), rep(0, prep$P), lambda)$par
}

fit_pooled_init <- function(prep, lambda = 0) {
  fit_weighted_init(prep, rep(1, prep$E), rep(0, prep$P), lambda)$par
}

# ------------------------------------------------------------
# E-STEP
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
  
  list(
    responsibilities = responsibilities,
    logLik = obs_loglik,
    ll_dev = ll_dev
  )
}

# ------------------------------------------------------------
# M-STEP
# ------------------------------------------------------------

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
    fit_b <- fit_weighted_choice(
      prep = choice_prep,
      weights = choice_w[, k],
      init_par = current_betas[, k],
      lambda = lambda
    )
    betas_new[, k] <- fit_b$par
    
    fit_a <- fit_weighted_init(
      prep = init_prep,
      weights = init_w[, k],
      init_par = current_alphas[, k],
      lambda = lambda
    )
    alphas_new[, k] <- fit_a$par
  }
  
  list(
    pi = pi_new,
    betas = betas_new,
    alphas = alphas_new
  )
}

# ------------------------------------------------------------
# ONE EM RUN
# ------------------------------------------------------------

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
    
    mstep <- m_step_two_part(
      choice_prep = choice_prep,
      init_prep = init_prep,
      responsibilities = estep$responsibilities,
      current_betas = betas,
      current_alphas = alphas,
      lambda = lambda
    )
    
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
  
  list(
    K = K,
    converged = converged,
    logLik = final_estep$logLik,
    pi = pi_vec,
    betas = betas,
    alphas = alphas,
    responsibilities = final_estep$responsibilities,
    ll_dev = final_estep$ll_dev,
    trace = trace
  )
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
    
    fit_s <- fit_two_part_em_once(
      choice_prep = choice_prep,
      init_prep = init_prep,
      K = K,
      lambda = lambda,
      max_iter = max_iter,
      tol = tol,
      init_noise_sd = init_noise_sd,
      verbose = verbose
    )
    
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
# Choice-side per-choice score and Hessian
# ------------------------------------------------------------

choice_score_hessian <- function(beta, prep) {
  C <- prep$C
  P <- prep$P
  
  scores <- vector("list", C)
  hessians <- vector("list", C)
  
  for (c in seq_len(C)) {
    Xc <- prep$X_choice[[c]]
    cp <- prep$chosen_pos[c]
    
    eta <- as.vector(Xc %*% beta)
    p <- softmax(eta)
    
    x_chosen <- Xc[cp, ]
    x_bar <- as.vector(crossprod(p, Xc))
    
    # score
    sc <- x_chosen - x_bar
    
    # Hessian: -(X' diag(p) X - xbar xbar')
    Xt_diag_p_X <- t(Xc) %*% (p * Xc)
    H <- -(Xt_diag_p_X - tcrossprod(x_bar, x_bar))
    
    scores[[c]] <- sc
    hessians[[c]] <- H
  }
  
  list(scores = scores, hessians = hessians)
}

# ------------------------------------------------------------
# Initiation-side per-event score and Hessian
# ------------------------------------------------------------

init_score_hessian <- function(alpha, prep) {
  E <- prep$E
  P <- prep$P
  
  scores <- vector("list", E)
  hessians <- vector("list", E)
  
  for (m in seq_len(E)) {
    Xm <- prep$X_event[[m]]
    ap <- prep$chosen_actor_pos[m]
    
    eta <- as.vector(Xm %*% alpha)
    p <- softmax(eta)
    
    x_chosen <- Xm[ap, ]
    x_bar <- as.vector(crossprod(p, Xm))
    
    sc <- x_chosen - x_bar
    
    Xt_diag_p_X <- t(Xm) %*% (p * Xm)
    H <- -(Xt_diag_p_X - tcrossprod(x_bar, x_bar))
    
    scores[[m]] <- sc
    hessians[[m]] <- H
  }
  
  list(scores = scores, hessians = hessians)
}

# ------------------------------------------------------------
# Developer-clustered robust vcov for choice part, class k
# Uses posterior responsibilities as weights
# ------------------------------------------------------------

robust_vcov_choice_class <- function(beta, prep, responsibilities_k, ridge_lambda = 0) {
  sh <- choice_score_hessian(beta, prep)
  
  C <- prep$C
  D <- prep$D
  P <- prep$P
  
  # Weighted Hessian sum
  H_sum <- matrix(0, P, P)
  
  for (c in seq_len(C)) {
    d <- prep$choice_dev[c]
    w <- responsibilities_k[d]
    H_sum <- H_sum + w * sh$hessians[[c]]
  }
  
  # Add ridge contribution
  H_sum <- H_sum - ridge_lambda * diag(P)
  
  # Weighted developer-level score sums
  score_dev <- vector("list", D)
  for (d in seq_len(D)) score_dev[[d]] <- rep(0, P)
  
  for (c in seq_len(C)) {
    d <- prep$choice_dev[c]
    w <- responsibilities_k[d]
    score_dev[[d]] <- score_dev[[d]] + w * sh$scores[[c]]
  }
  
  # Meat
  M <- matrix(0, P, P)
  for (d in seq_len(D)) {
    sdv <- score_dev[[d]]
    M <- M + tcrossprod(sdv, sdv)
  }
  
  # Sandwich
  H_inv <- solve(-H_sum)
  V <- H_inv %*% M %*% H_inv
  V
}

# ------------------------------------------------------------
# Developer-clustered robust vcov for initiation part, class k
# ------------------------------------------------------------

robust_vcov_init_class <- function(alpha, prep, responsibilities_k, ridge_lambda = 0) {
  sh <- init_score_hessian(alpha, prep)
  
  E <- prep$E
  D <- prep$D
  P <- prep$P
  
  H_sum <- matrix(0, P, P)
  
  for (m in seq_len(E)) {
    d <- prep$event_dev[m]
    w <- responsibilities_k[d]
    H_sum <- H_sum + w * sh$hessians[[m]]
  }
  
  H_sum <- H_sum - ridge_lambda * diag(P)
  
  score_dev <- vector("list", D)
  for (d in seq_len(D)) score_dev[[d]] <- rep(0, P)
  
  for (m in seq_len(E)) {
    d <- prep$event_dev[m]
    w <- responsibilities_k[d]
    score_dev[[d]] <- score_dev[[d]] + w * sh$scores[[m]]
  }
  
  M <- matrix(0, P, P)
  for (d in seq_len(D)) {
    sdv <- score_dev[[d]]
    M <- M + tcrossprod(sdv, sdv)
  }
  
  H_inv <- solve(-H_sum)
  V <- H_inv %*% M %*% H_inv
  V
}

# ------------------------------------------------------------
# Compute SEs for a fitted two-part EM model
# ------------------------------------------------------------

compute_two_part_ses <- function(fit, choice_prep, init_prep, ridge_lambda = 0) {
  K <- fit$K
  
  # Choice side
  choice_se <- matrix(NA, nrow = choice_prep$P, ncol = K)
  rownames(choice_se) <- choice_prep$predictor_vars
  colnames(choice_se) <- paste0("class_", seq_len(K))
  choice_vcov <- vector("list", K)
  
  # Initiation side
  init_se <- matrix(NA, nrow = init_prep$P, ncol = K)
  rownames(init_se) <- init_prep$predictor_vars
  colnames(init_se) <- paste0("class_", seq_len(K))
  init_vcov <- vector("list", K)
  
  for (k in seq_len(K)) {
    rk <- fit$responsibilities[, k]
    
    V_choice_k <- robust_vcov_choice_class(
      beta = fit$betas[, k],
      prep = choice_prep,
      responsibilities_k = rk,
      ridge_lambda = ridge_lambda
    )
    choice_vcov[[k]] <- V_choice_k
    choice_se[, k] <- sqrt(diag(V_choice_k))
    
    V_init_k <- robust_vcov_init_class(
      alpha = fit$alphas[, k],
      prep = init_prep,
      responsibilities_k = rk,
      ridge_lambda = ridge_lambda
    )
    init_vcov[[k]] <- V_init_k
    init_se[, k] <- sqrt(diag(V_init_k))
  }
  
  list(
    choice_se = choice_se,
    choice_vcov = choice_vcov,
    init_se = init_se,
    init_vcov = init_vcov
  )
}

# ------------------------------------------------------------
# Compute silhouette for a fitted two-part EM model
# ------------------------------------------------------------

compute_silhouette_ll <- function(ll_dev, assignments) {
  # ll_dev: D x K matrix (log-likelihood per dev per class)
  # assignments: length-D vector (class index per dev)
  
  D <- nrow(ll_dev)
  K <- ncol(ll_dev)
  
  s <- numeric(D)
  
  for (d in seq_len(D)) {
    k <- assignments[d]
    
    # a(i): fit to assigned class
    a_i <- ll_dev[d, k]
    
    # b(i): best alternative class
    other <- setdiff(seq_len(K), k)
    b_i <- max(ll_dev[d, other])
    
    # silhouette-style score
    s[d] <- (a_i - b_i) / max(abs(a_i), abs(b_i))
  }
  
  s
}

# ============================================================
# LOAD DATA
# ============================================================

choice_df <- read_parquet(choice_path) %>%
  as_tibble()

choice_df <- choice_df %>%
  mutate(
    s07_has_history = as.integer(dt_since_thread_last_sec > 0),
    s07_pr_recency_log = if_else(
      dt_since_thread_last_sec > 0,
      log(dt_since_thread_last_sec),
      0
    )
  )

events_df <- read_parquet(events_path) %>%
  as_tibble()

# events_df <- events_df %>%
#   mutate(
#     dev_repo_no_prior_event = as.integer(is.na(dev_repo_dt_since_last_sec)),
#     dev_repo_dt_since_last_sec_filled = if_else(
#       is.na(dev_repo_dt_since_last_sec),
#       0,
#       dev_repo_dt_since_last_sec
#     ),
#     log1p_dev_repo_dt_since_last_sec = log1p(dev_repo_dt_since_last_sec_filled)
#   )


choice_prep <- prepare_choice_data(choice_df, choice_predictors)
init_prep <- prepare_initiation_data(events_df, init_predictors_raw)

# developer indexing must align across both preps
# build shared developer map and subset to overlap
choice_devs <- unique(choice_prep$dat$developer)
init_devs <- unique(init_prep$dat$developer)
common_devs <- intersect(choice_devs, init_devs)

if (length(common_devs) == 0) stop("No overlapping developers between choice and initiation data.")

# Restrict both datasets to common devs and rebuild
# force the factor levels to reset:
choice_df2 <- choice_df %>% 
  filter(developer %in% common_devs) %>%
  mutate(developer = as.character(developer))
events_df2 <- events_df %>% filter(developer %in% common_devs)

choice_prep <- prepare_choice_data(choice_df2, choice_predictors)
init_prep <- prepare_initiation_data(events_df2, init_predictors_raw)

stopifnot(choice_prep$D == init_prep$D)
stopifnot(
  setequal(choice_prep$dat$developer, init_prep$dat$developer)
)

cat("Prepared data:\n")
cat("  Choice sets:", choice_prep$C, "\n")
cat("  Choice developers:", choice_prep$D, "\n")
cat("  Initiation events:", init_prep$E, "\n")
cat("  Initiation developers:", init_prep$D, "\n")

# ============================================================
# FIT MODELS
# ============================================================

fit_list <- list()
fit_summary <- list()

for (K in K_values) {
  fit_k <- fit_two_part_em_multistart(
    choice_prep = choice_prep,
    init_prep = init_prep,
    K = K,
    n_starts = n_starts,
    lambda = ridge_lambda,
    max_iter = max_iter,
    tol = tol,
    init_noise_sd = init_noise_sd,
    verbose = verbose
  )
  
  fit_list[[as.character(K)]] <- fit_k
  
  n_params <- count_params_two_part(K, choice_prep$P, init_prep$P)
  fit_summary[[as.character(K)]] <- tibble(
    K = K,
    converged = fit_k$converged,
    logLik = fit_k$logLik,
    n_params = n_params,
    AIC = -2 * fit_k$logLik + 2 * n_params,
    BIC = -2 * fit_k$logLik + log(choice_prep$D) * n_params,
    best_start = fit_k$best_start
  )
  
  # Save class shares
  class_df <- tibble(
    class = paste0("class_", seq_len(K)),
    share = fit_k$pi
  )
  write_csv(class_df, file.path(out_dir, paste0("two_part_K", K, "_class_shares.csv")))
  
  # Save choice coefficients
  choice_coef_df <- as.data.frame(fit_k$betas)
  choice_coef_df$term <- rownames(fit_k$betas)
  choice_coef_df <- choice_coef_df %>% relocate(term)
  write_csv(choice_coef_df, file.path(out_dir, paste0("two_part_K", K, "_choice_coefficients.csv")))
  
  # Save initiation coefficients
  init_coef_df <- as.data.frame(fit_k$alphas)
  init_coef_df$term <- rownames(fit_k$alphas)
  init_coef_df <- init_coef_df %>% relocate(term)
  write_csv(init_coef_df, file.path(out_dir, paste0("two_part_K", K, "_initiation_coefficients.csv")))
  
  # Save posteriors
  resp_df <- as.data.frame(fit_k$responsibilities)
  colnames(resp_df) <- paste0("class_", seq_len(K))
  resp_df$dev_index <- seq_len(nrow(resp_df))
  write_csv(resp_df, file.path(out_dir, paste0("two_part_K", K, "_developer_posteriors.csv")))
  
  # Save trace
  trace_df <- tibble(
    iter = seq_along(fit_k$trace),
    logLik = fit_k$trace
  )
  write_csv(trace_df, file.path(out_dir, paste0("two_part_K", K, "_trace.csv")))
  
  se_out <- compute_two_part_ses(
    fit = fit_k,
    choice_prep = choice_prep,
    init_prep = init_prep,
    ridge_lambda = ridge_lambda
  )
  
  # Save choice SEs
  choice_se_df <- as.data.frame(se_out$choice_se)
  choice_se_df$term <- rownames(se_out$choice_se)
  choice_se_df <- choice_se_df %>% relocate(term)
  
  write_csv(
    choice_se_df,
    file.path(out_dir, paste0("two_part_K", K, "_choice_std_errors.csv"))
  )
  
  # Save initiation SEs
  init_se_df <- as.data.frame(se_out$init_se)
  init_se_df$term <- rownames(se_out$init_se)
  init_se_df <- init_se_df %>% relocate(term)
  
  write_csv(
    init_se_df,
    file.path(out_dir, paste0("two_part_K", K, "_initiation_std_errors.csv"))
  )
  
  # Save combined choice coef + se + z + p
  choice_coef_long <- choice_coef_df %>%
    tidyr::pivot_longer(-term, names_to = "class", values_to = "estimate")
  
  choice_se_long <- choice_se_df %>%
    tidyr::pivot_longer(-term, names_to = "class", values_to = "std_error")
  
  choice_coef_with_se <- choice_coef_long %>%
    left_join(choice_se_long, by = c("term", "class")) %>%
    mutate(
      z = estimate / std_error,
      p_value = 2 * pnorm(-abs(z)),
      odds_ratio = exp(estimate),
      or_conf_low = exp(estimate - 1.96 * std_error),
      or_conf_high = exp(estimate + 1.96 * std_error)
    )
  
  write_csv(
    choice_coef_with_se,
    file.path(out_dir, paste0("two_part_K", K, "_choice_coef_with_se.csv"))
  )
  
  # Save combined initiation coef + se + z + p
  init_coef_long <- init_coef_df %>%
    tidyr::pivot_longer(-term, names_to = "class", values_to = "estimate")
  
  init_se_long <- init_se_df %>%
    tidyr::pivot_longer(-term, names_to = "class", values_to = "std_error")
  
  init_coef_with_se <- init_coef_long %>%
    left_join(init_se_long, by = c("term", "class")) %>%
    mutate(
      z = estimate / std_error,
      p_value = 2 * pnorm(-abs(z)),
      hazard_ratio = exp(estimate),
      hr_conf_low = exp(estimate - 1.96 * std_error),
      hr_conf_high = exp(estimate + 1.96 * std_error)
    )
  
  write_csv(
    init_coef_with_se,
    file.path(out_dir, paste0("two_part_K", K, "_initiation_coef_with_se.csv"))
  )
  
}

fit_summary_df <- bind_rows(fit_summary)
print(fit_summary_df)
write_csv(fit_summary_df, file.path(out_dir, "two_part_fit_summary.csv"))

cat("\nSaved outputs to:", out_dir, "\n")


##########################################################
# Descriptive stats                                      #
##########################################################

fit3 <- fit_list[["3"]]
class_assign <- max.col(fit3$responsibilities)

table(class_assign)
prop.table(table(class_assign))

max_post <- apply(fit3$responsibilities, 1, max)
tapply(max_post, class_assign, summary)


dev_class <- data.frame(
  developer = sort(unique(events_df2$developer)),
  class = class_assign
)

event_dev_summary <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::left_join(dev_class, by = "developer") |>
  dplyr::group_by(developer, class) |>
  dplyr::summarise(
    n_events = dplyr::n(),
    n_repos = dplyr::n_distinct(repo),
    n_threads = dplyr::n_distinct(thread_id),
    .groups = "drop"
  )

event_dev_summary |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_events = mean(n_events),
    median_events = median(n_events),
    mean_repos = mean(n_repos),
    mean_threads = mean(n_threads),
    .groups = "drop"
  )

dev_tenure <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::group_by(developer) |>
  dplyr::summarise(
    first_event = min(event_datetime),
    last_event = max(event_datetime),
    observed_tenure_days = as.numeric(max(event_datetime) - min(event_datetime), units = "days"),
    .groups = "drop"
  ) |>
  dplyr::left_join(dev_class, by = "developer")

dev_tenure |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_tenure = mean(observed_tenure_days),
    median_tenure = median(observed_tenure_days),
    .groups = "drop"
  )

top_thread_share <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::count(developer, thread_id, name = "n_thread") |>
  dplyr::group_by(developer) |>
  dplyr::summarise(
    total = sum(n_thread),
    top_thread_share = max(n_thread) / total,
    .groups = "drop"
  ) |>
  dplyr::left_join(dev_class, by = "developer")

top_thread_share |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_top_thread_share = mean(top_thread_share),
    median_top_thread_share = median(top_thread_share),
    .groups = "drop"
  )

thread_entropy <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::count(developer, thread_id, name = "n_thread") |>
  dplyr::group_by(developer) |>
  dplyr::mutate(p = n_thread / sum(n_thread)) |>
  dplyr::summarise(
    entropy = -sum(p * log(p)),
    .groups = "drop"
  ) |>
  dplyr::left_join(dev_class, by = "developer")

thread_entropy |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_entropy = mean(entropy),
    median_entropy = median(entropy),
    .groups = "drop"
  )

events_ord <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::arrange(developer, event_datetime)

events_ord$repeat_thread <- 0L

seen_threads <- new.env(parent = emptyenv())

for (i in seq_len(nrow(events_ord))) {
  dev <- events_ord$developer[i]
  th  <- as.character(events_ord$thread_id[i])
  key <- paste(dev, th, sep = "||")
  if (exists(key, envir = seen_threads, inherits = FALSE)) {
    events_ord$repeat_thread[i] <- 1L
  } else {
    assign(key, TRUE, envir = seen_threads)
  }
}

repeat_summary <- events_ord |>
  dplyr::left_join(dev_class, by = "developer") |>
  dplyr::group_by(developer, class) |>
  dplyr::summarise(
    repeat_rate = mean(repeat_thread),
    .groups = "drop"
  ) |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_repeat_rate = mean(repeat_rate),
    median_repeat_rate = median(repeat_rate),
    .groups = "drop"
  )

repeat_summary

events_gap <- events_df2 |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::arrange(developer, event_datetime) |>
  dplyr::group_by(developer) |>
  dplyr::mutate(
    gap_hours = as.numeric(difftime(event_datetime, dplyr::lag(event_datetime), units = "hours"))
  ) |>
  dplyr::ungroup() |>
  dplyr::left_join(dev_class, by = "developer")

events_gap |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_gap = mean(gap_hours, na.rm = TRUE),
    median_gap = median(gap_hours, na.rm = TRUE),
    .groups = "drop"
  )

burstiness <- events_gap |>
  dplyr::group_by(developer, class) |>
  dplyr::summarise(
    mu = mean(gap_hours, na.rm = TRUE),
    sd = sd(gap_hours, na.rm = TRUE),
    burstiness = ifelse(is.na(mu) | is.na(sd) | (mu + sd) == 0, NA, (sd - mu) / (sd + mu)),
    .groups = "drop"
  )

burstiness |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_burstiness = mean(burstiness, na.rm = TRUE),
    median_burstiness = median(burstiness, na.rm = TRUE),
    .groups = "drop"
  )

chosen_summary <- choice_df2 |>
  dplyr::filter(y == 1) |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::left_join(dev_class, by = "developer") |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_recency = mean(s07_pr_recency_log, na.rm = TRUE),
    median_recency = median(s07_pr_recency_log, na.rm = TRUE),
    chosen_history_rate = mean(s07_has_history, na.rm = TRUE),
    .groups = "drop"
  )

chosen_summary

choice_df2 |>
  dplyr::filter(y == 1) |>
  dplyr::mutate(developer = as.character(developer)) |>
  dplyr::left_join(dev_class, by = "developer") |>
  dplyr::group_by(class) |>
  dplyr::summarise(
    mean_popularity = mean(s06_pr_popularity_halflife7d, na.rm = TRUE),
    mean_shared_activity = mean(s10_shared_activity_halflife7d, na.rm = TRUE),
    mean_two_path = mean(s11_two_path_halflife7d, na.rm = TRUE),
    .groups = "drop"
  )

library(lubridate)

events_df2 |>
  dplyr::mutate(
    developer = as.character(developer),
    hour = lubridate::hour(event_datetime),
    wday = lubridate::wday(event_datetime, label = TRUE)
  ) |>
  dplyr::left_join(dev_class, by = "developer") |>
  dplyr::group_by(class, hour) |>
  dplyr::summarise(n = dplyr::n(), .groups = "drop")


ll_dev <- fit3$ll_dev                # D x K matrix
resp   <- fit3$responsibilities      # D x K matrix

# class assignment
assign <- max.col(resp)
summary(compute_silhouette_ll(ll_dev,assign))
