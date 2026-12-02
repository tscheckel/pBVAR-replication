# Case-study evaluation: SafeBayes-selected phi across the stochastic-volatility sweep, and
# pBVAR (SafeBayes phi) vs BVAR (phi = 1) at the correctly specified DGP. The sweep is reported
# in terms of the state-equation innovation sd eta = lambda * sigma_eta (sd of the log-variance
# shock): eta = 0 is the correctly specified Linear/Gaussian cell, eta = sigma_eta (lambda = 1)
# the published SV cell, and the grid runs to twice that.
#
# Outputs (03results_pBVAR_case-study/):
#   figures/case_study_box_phi.pdf  boxplots of selected phi (macro block pooled) per level
#   case_study_phi.csv              per-level mean, median and quartiles of the selected phi;
#                                   01codes/evaluation_pBVAR_case-study_wide.R draws the paper's
#                                   Appendix C figure (case_study_box_phi_wide.pdf) from it
#   case_study_ttest.tex            pBVAR vs BVAR at the CORRECT specification (eta = 0).
#                                   phi does not reach 1 there, so the claim to defend is that
#                                   tempering nevertheless does not hurt IRF estimation.
#
# RMSE is reported the way the main simulation tables report it (evaluation_pVAR_sim.jl):
# each model's MSE is averaged over replications, the pBVAR/BVAR ratio of its square root is taken per horizon,
# then averaged over horizons (a ratio of means). Significance: two-sided paired t-tests on ONE
# horizon-averaged pBVAR - BVAR difference per replication, so the observations are independent.
#
# author: tobias scheckel

using CSV
using DataFrames
using HDF5
using HypothesisTests
using JLD2
using Plots
using Printf
using Statistics

# a pilot overrides the output root via the environment so it cannot overwrite
# the stored results of a completed full run (mirrors the estimation script)
res_dir   = get(ENV, "PBVAR_CASE_RES_DIR", "03results_pBVAR_case-study/")
store_dir = res_dir * "store/"
fig_dir   = res_dir * "figures/"
mkpath(fig_dir)

dgp_grid = CSV.read(res_dir * "dgp_grid.csv", DataFrame)
levels   = sort(unique(dgp_grid.level))

phi = Dict(v => Float64[] for v in levels)              # pooled over macro equations
mse_pb, mse_b, lpl = Vector{Float64}[], Vector{Float64}[], Float64[]   # lambda = 0 only
n_failed = 0
modsize  = ""
for i in 1:nrow(dgp_grid)
    f = store_dir * "res_task$(i).jld2"
    if !isfile(f); global n_failed += 1; continue; end
    d = load(f)
    global modsize = d["modsize"]
    append!(phi[d["level"]], d["phi_pool"])
    if d["level"] == levels[1]
        push!(mse_pb, d["MSE"][:pbvar]); push!(mse_b, d["MSE"][:bvar])
        push!(lpl, mean(d["LS_joint"][:pbvar]) - mean(d["LS_joint"][:bvar]))
    end
end
println("Failed runs: $n_failed / $(nrow(dgp_grid))")

# ----- FIGURE: boxplots of selected phi over the SV intensity grid -----
# manual boxplot (StatsPlots not in the project env): box = IQR, solid line =
# median, diamond = mean. No whiskers or outliers. The x-axis is the vol-of-vol
# itself, eta = lambda * sigma_eta, the sd of the log-variance shock; the dashed line marks
# the calibrated value sigma_eta.
sv_sig = h5read("02inputs/sims/calibration.h5", "SV_sigeta_$(modsize)")
xs     = levels .* sv_sig
println("calibrated vol-of-vol sigma_eta ($modsize): $sv_sig")
w      = 0.35 * (xs[2] - xs[1])                # half box width
plt = plot(; xlabel = "state-equation innovation standard deviation η", ylabel = "selected φ", legend = false,
           xlims = (xs[1] - 2w, xs[end] + 2w), ylims = (0, 1),
           grid = true, gridalpha = 0.25,
           guidefontsize = 10, tickfontsize = 9, size = (720, 480),
           margin = 5Plots.mm, dpi = 200)
hline!(plt, [1.0]; color = :gray70, linestyle = :dot)
vline!(plt, [sv_sig]; color = :gray50, linestyle = :dash)   # calibrated eta
for (x, lv) in zip(xs, levels)
    v = phi[lv]; isempty(v) && continue
    q1, q2, q3 = quantile(v, [0.25, 0.5, 0.75])
    plot!(plt, Shape([x - w, x + w, x + w, x - w], [q1, q1, q3, q3]);     # box = IQR
          color = :purple, fillalpha = 0.25, linecolor = :purple, linewidth = 1)
    plot!(plt, [x - w, x + w], [q2, q2]; color = :purple, linewidth = 2)  # median
    scatter!(plt, [x], [mean(v)]; markershape = :diamond, color = :white, # mean
             markerstrokecolor = :purple, markerstrokewidth = 1, markersize = 5)
end
savefig(plt, fig_dir * "case_study_box_phi.pdf")
println("Saved: $(fig_dir)case_study_box_phi.pdf")

# ----- TABLE: selected phi per level -----
open(res_dir * "case_study_phi.csv", "w") do io
    println(io, "level,eta,phi_mean,phi_median,phi_q25,phi_q75")
    for v in levels
        isempty(phi[v]) && continue
        q1, q3 = quantile(phi[v], [0.25, 0.75])        # same quantile rule as the boxes above
        println(io, join((v, v*sv_sig, mean(phi[v]), median(phi[v]), q1, q3), ","))
    end
end
println("Saved: $(res_dir)case_study_phi.csv")

# ----- TABLE: pBVAR vs BVAR at the correctly specified DGP (eta = 0) -----
PB, B  = reduce(hcat, mse_pb), reduce(hcat, mse_b)            # (NHOR+1) x N
relRMSE = mean(sqrt.(vec(mean(PB, dims = 2))) ./ sqrt.(vec(mean(B, dims = 2))))
tMSE   = OneSampleTTest(vec(mean(PB, dims = 1)) .- vec(mean(B, dims = 1)), 0.0)
tLPL   = OneSampleTTest(lpl, 0.0)
fmt_p(p) = p < 0.001 ? "\$<\$0.001" : @sprintf("%.3f", p)
open(res_dir * "case_study_ttest.tex", "w") do io
    println(io, "\\begin{table}[!htbp]\\centering")
    println(io, "\\caption{pBVAR versus BVAR at the correctly specified DGP (\$\\eta = 0\$).}")
    println(io, "\\label{tab:case_study_ttest}")
    println(io, "\\begin{tabular}{l cc}")
    println(io, "\\toprule")
    println(io, "Metric & Value & \$p\$ \\\\")
    println(io, "\\midrule")
    println(io, @sprintf("Relative RMSE & %.3f & %s \\\\",
            relRMSE, fmt_p(pvalue(tMSE))))
    println(io, @sprintf("Log score difference & %.3f & %s \\\\",
            mean(lpl), fmt_p(pvalue(tLPL))))
    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\vspace{.5em}")
    println(io, @sprintf("\\parbox{.9\\textwidth}{\\footnotesize \\textit{Notes:} \$N = %d\$ replications of the correctly specified DGP. Relative RMSE: each model's IRF mean squared error averaged over replications, the ratio of its square root, pBVAR over BVAR, per horizon, averaged over horizons. Log score difference: joint log predictive density of the true IRF, pBVAR minus BVAR, averaged over horizons. Two-sided paired \$t\$-tests on one horizon-averaged pBVAR\$-\$BVAR difference per replication, i.e.\\ H\$_0\$ is no difference in average loss between the two models. For relative RMSE the test is on the mean difference in squared errors, so it weights horizons by the size of the loss, whereas the reported ratio weights every horizon equally; the two agree under the null of no difference at any horizon.}",
            length(lpl)))
    println(io, "\\end{table}")
end
println("Saved: $(res_dir)case_study_ttest.tex")
