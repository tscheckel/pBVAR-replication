## Simple example for the pBVAR paper (Section 2.5, Table 1): quantiles of the learning rate selected by SafeBayes.
## Grid: eta = 0, .10, .15, .20, .25 and nu = 20, 10, 7, 4.
## Loss of Algorithm 1: the negative log of the
##   one-step-ahead power posterior predictive density, a Student-t with 2*nu_t df, location theta_t'x and squared scale
##   (S_t/nu_t)(1 + x'V_t x), summed from t = 1.
## AR(24) without intercept, prior mean 0, kappa1 by PML per phi, s2 from the full sample. DGP y_t = 0.5 y_{t-1} + e_t with
##   SV (eta = 0, .10, .15, .20, .25; log-variance AR(1), persistence 0.95, recentred so E(var) = 1) or
##   Student-t errors (nu = 20, 10, 7, 4, unit variance). No impulse responses are computed.
## Sample sizes T = 150, 300, 5000; 500 replications per cell. Reports the 10/50/90% quantiles of phi-hat (type 1, on the grid).
## Usage (from anywhere): Rscript 01codes/estimation_pBVAR_simple-example.R [nrep] [cores]
##   -> 03results_pBVAR_simple-example/simple_example.csv, simple_example.rds; then run
##      01codes/evaluation_pBVAR_simple-example.R for the table rows. Seeds are fixed per cell and replication,
##      so the results do not depend on the number of cores. Runtime: about 12 minutes on a multi-core machine.
## author: florian huber
suppressPackageStartupMessages(library(parallel))
here    <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
res_dir <- file.path(normalizePath(file.path(here, "..")), "03results_pBVAR_simple-example")
dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)
args  <- commandArgs(trailingOnly = TRUE)
NREP  <- if (length(args) >= 1) as.integer(args[1]) else 500L
NCORE <- if (length(args) >= 2) as.integer(args[2]) else max(1L, detectCores() - 2L)
P <- 24L; PHI <- seq(0.05, 1, by = 0.05); BURN <- 500L; RHO <- 0.5
DES <- rbind(data.frame(design = "SV", sev = c(0, 0.10, 0.15, 0.20, 0.25)), data.frame(design = "t", sev = c(20, 10, 7, 4)))
TS <- c(150L, 300L, 5000L)

simulate_dgp <- function(design, sev, n_obs) {
  n <- n_obs + BURN; e <- rnorm(n); y <- numeric(n)
  if (design == "SV" && sev > 0) {
    rh <- 0.95; mu <- -sev^2 / (2 * (1 - rh^2)); h <- numeric(n); h[1] <- mu; u <- rnorm(n)
    for (t in 2:n) h[t] <- mu + rh * (h[t - 1] - mu) + sev * u[t]
    e <- exp(h / 2) * e
  }
  if (design == "t") e <- rt(n, df = sev) * sqrt((sev - 2) / sev)
  for (t in 2:n) y[t] <- RHO * y[t - 1] + e[t]
  y[-seq_len(BURN)]
}
lagmat <- function(y) { n <- length(y); list(Y = y[(P + 1):n], X = sapply(1:P, function(l) y[(P + 1 - l):(n - l)])) }
make_prior <- function(Y, X) { s2 <- sum(lm.fit(X, Y)$residuals^2) / (length(Y) - ncol(X)); list(s2 = s2, nu = 1.5, S = s2 / 2) }
prior_prec <- function(kap1, pr) (1:P)^2 * pr$s2 / kap1
log_pml <- function(phi, kap1, XtX, XtY, YtY, n, pr) {
  vinv <- prior_prec(kap1, pr); R <- chol(diag(vinv) + phi * XtX); b <- phi * XtY
  th <- backsolve(R, forwardsolve(t(R), b)); nub <- pr$nu + phi * n / 2; Sb <- pr$S + (phi * YtY - sum(th * b)) / 2
  -phi * n / 2 * log(2 * pi) + 0.5 * sum(log(vinv)) - sum(log(diag(R))) + lgamma(nub) + pr$nu * log(pr$S) - lgamma(pr$nu) - nub * log(Sb)
}
pml_kappa <- function(phi, XtX, XtY, YtY, n, pr)
  exp(optimize(function(lk) -log_pml(phi, exp(lk), XtX, XtY, YtY, n, pr), c(log(1e-6), log(1e3)))$minimum)
pred_loss <- function(phi, kap1, Y, X, pr) {            # Algorithm 1: posterior after s obs predicts obs s+1
  n <- length(Y); k <- ncol(X); Vb <- diag(1 / prior_prec(kap1, pr)); b <- numeric(k); yy <- 0; tot <- 0
  for (s in 0:(n - 1)) {
    x <- X[s + 1, ]; Vx <- drop(Vb %*% x)
    if (s >= 1) {
      th <- drop(Vb %*% b); nub <- pr$nu + phi * s / 2; Sb <- pr$S + (phi * yy - sum(th * b)) / 2
      d <- 2 * nub; c2 <- Sb / nub * (1 + sum(x * Vx))
      tot <- tot - lgamma((d + 1) / 2) + lgamma(d / 2) + 0.5 * log(d * pi * c2) + (d + 1) / 2 * log1p((Y[s + 1] - sum(x * th))^2 / (d * c2))
    }
    Vb <- Vb - phi * tcrossprod(Vx) / (1 + phi * sum(x * Vx))
    b <- b + phi * x * Y[s + 1]; yy <- yy + Y[s + 1]^2
  }
  tot
}
select_phi <- function(design, sev, n_obs, seed) {
  set.seed(seed)
  L <- lagmat(simulate_dgp(design, sev, n_obs + P)); Y <- L$Y; X <- L$X; n <- length(Y)
  XtX <- crossprod(X); XtY <- drop(crossprod(X, Y)); YtY <- sum(Y^2); pr <- make_prior(Y, X)
  kap <- vapply(PHI, pml_kappa, numeric(1), XtX = XtX, XtY = XtY, YtY = YtY, n = n, pr = pr)
  PHI[which.min(vapply(seq_along(PHI), function(j) pred_loss(PHI[j], kap[j], Y, X, pr), numeric(1)))]
}
rows <- list(); draws <- list()
for (it in seq_along(TS)) for (i in seq_len(nrow(DES))) {
  d <- DES$design[i]; sv <- DES$sev[i]; n_obs <- TS[it]; t0 <- Sys.time()
  phi <- unlist(mclapply(5e7 + 1e6 * it + 1e4 * i + seq_len(NREP), function(s) select_phi(d, sv, n_obs, s),
                         mc.cores = NCORE, mc.set.seed = FALSE))
  q <- quantile(phi, c(.1, .5, .9), type = 1)
  rows[[length(rows) + 1]] <- data.frame(design = d, sev = sv, T = n_obs, q10 = q[[1]], q50 = q[[2]], q90 = q[[3]],
                                         mean_phi = mean(phi), share_phi1 = mean(phi == 1))
  draws[[paste(d, sv, n_obs)]] <- phi
  cat(sprintf("%-2s sev=%5.2f T=%4d | phi q10/50/90 %.2f %.2f %.2f | P(phi=1) %.2f | %.0fs\n", d, sv, n_obs, q[[1]], q[[2]], q[[3]],
              mean(phi == 1), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}
tab <- do.call(rbind, rows); write.csv(tab, file.path(res_dir, "simple_example.csv"), row.names = FALSE)
saveRDS(list(tab = tab, draws = draws, DES = DES, TS = TS), file.path(res_dir, "simple_example.rds"))
