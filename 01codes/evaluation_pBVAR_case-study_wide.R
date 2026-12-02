## Appendix C figure (fig:case_study_box_phi): learning rate selected by SafeBayes as a function of the
## state-equation innovation sd eta, from zero to twice its calibrated value.
##
## Reads the per-level summary that 01codes/evaluation_pBVAR_case-study.jl writes to
## 03results_pBVAR_case-study/case_study_phi.csv (quartiles, median and mean of the selected phi,
## pooled over the macroeconomic equations) and draws the wide version used in the paper:
## box = interquartile range, thick line = median, diamond = mean, dashed line = calibrated eta.
## Plotting code by Florian Huber.
##
## Usage (from anywhere): Rscript 01codes/evaluation_pBVAR_case-study_wide.R [width_cm] [height_cm]
## Output: 03results_pBVAR_case-study/figures/case_study_box_phi_wide.pdf
## author: florian huber, tobias scheckel

# ---- PATHS ----
here    <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
root    <- normalizePath(file.path(here, ".."))
res_dir <- Sys.getenv("PBVAR_CASE_RES_DIR", file.path(root, "03results_pBVAR_case-study"))
args    <- commandArgs(trailingOnly = TRUE)
width   <- if (length(args) >= 1) as.numeric(args[1]) else 16
height  <- if (length(args) >= 2) as.numeric(args[2]) else 5
out     <- file.path(res_dir, "figures", "case_study_box_phi_wide.pdf")
dir.create(dirname(out), showWarnings = FALSE, recursive = TRUE)

# ---- DATA ----
s <- read.csv(file.path(res_dir, "case_study_phi.csv"))
s <- s[order(s$level), ]
d <- data.frame(eta = s$eta, q25 = s$phi_q25, median = s$phi_median, q75 = s$phi_q75, mean = s$phi_mean)
eta_cal <- d$eta[which.min(abs(s$level - 1))]          # lambda = 1: the calibrated value (dashed line)

# ---- FIGURE ----
blue  <- rgb(0, .447, .698)                            # plotblue in the paper
fill  <- adjustcolor(blue, alpha.f = .22)
grey  <- "grey55"
bw    <- .2 * diff(d$eta[1:2])                         # half width of a box

cairo_pdf(out, width = width / 2.54, height = height / 2.54, pointsize = 9, family = "Helvetica")
par(mar = c(2.6, 3.3, 0.4, 0.4), mgp = c(1.55, .4, 0), tcl = -.25, las = 1, cex.axis = .95)
plot(NA, xlim = range(d$eta) + c(-1.6, 1.6) * bw, ylim = c(0, 1), xaxs = "i", yaxs = "i",
     xlab = "", ylab = "", axes = FALSE)
abline(h = seq(.2, .8, .2), col = "grey88", lty = 3, lwd = .8)
abline(v = eta_cal, col = grey, lty = 2, lwd = .9)
text(eta_cal, .9, "calibrated value", pos = 4, offset = .3, cex = .9, col = grey)
rect(d$eta - bw, d$q25, d$eta + bw, d$q75, col = fill, border = blue, lwd = .8)
segments(d$eta - bw, d$median, d$eta + bw, d$median, col = blue, lwd = 2.2, lend = 1)
points(d$eta, d$mean, pch = 23, bg = "white", col = blue, cex = .95, lwd = .9)
xt <- pretty(range(d$eta))
axis(1, at = xt, labels = format(xt, nsmall = 1), lwd = .6)
axis(2, at = seq(0, 1, .2), labels = format(seq(0, 1, .2), nsmall = 1), lwd = .6)
box(bty = "l", lwd = .6)
mtext(expression("Standard deviation " * eta * " of the state equation innovations"), side = 1, line = 1.6)
mtext(expression("Selected learning rate " * phi), side = 2, line = 2.2, las = 0)
legend("topright", inset = c(.005, .02), bty = "n", cex = .9, y.intersp = 1.15,
       legend = c("Median", "Mean", "Interquartile range"),
       lty = c(1, NA, NA), lwd = c(2.2, NA, NA), pch = c(NA, 23, 22),
       col = blue, pt.bg = c(NA, "white", fill), pt.cex = c(NA, .95, 1.8))
invisible(dev.off())
cat("Saved:", out, "\n")
