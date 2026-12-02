## LaTeX rows for Table 1 (tab:simple_example): 10/50/90% quantiles of phi-hat by design and T, from
## 03results_pBVAR_simple-example/simple_example.csv (written by 01codes/estimation_pBVAR_simple-example.R).
## Output: 03results_pBVAR_simple-example/table_rows_simple_example.tex (the body rows of Table 1).
## author: florian huber
here    <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
res_dir <- file.path(normalizePath(file.path(here, "..")), "03results_pBVAR_simple-example")
A <- read.csv(file.path(res_dir, "simple_example.csv")); TS <- sort(unique(A$T))
des <- unique(A[, c("design", "sev")]); out <- character(0)
for (i in seq_len(nrow(des))) {
  d <- des$design[i]; s <- des$sev[i]
  l1 <- if (d == "SV" && s == 0) "Gaussian" else if (d == "SV" && s == 0.1) "SV" else if (d == "t" && s == 20) "Student" else ""
  l2 <- if (d == "SV" && s == 0) "" else if (d == "SV") sprintf("$\\eta = %.2f$", s) else sprintf("$\\nu = %d$", s)
  if ((d == "SV" && s == 0.1) || (d == "t" && s == 20)) out <- c(out, "\\midrule")
  v <- unlist(lapply(TS, function(tt) { r <- A[A$design == d & A$sev == s & A$T == tt, ]; sprintf("%.2f", c(r$q10, r$q50, r$q90)) }))
  out <- c(out, sprintf("%s & %s & %s \\\\", l1, l2, paste(v, collapse = " & ")))
}
writeLines(out, file.path(res_dir, "table_rows_simple_example.tex")); cat(out, sep = "\n")
