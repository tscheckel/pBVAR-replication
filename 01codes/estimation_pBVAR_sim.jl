# MC study of power BVAR: estimate power and standard VAR
# different correctly and mis-specified DGPs
# author: tobias scheckel
# created: 22.03.2025

nthreads = Threads.nthreads()
println("Code running using $nthreads thread(s)")

# packages
using Base.Iterators
using BayesTime
using CSV
using DataFrames
using Distributions
using HDF5
using JLD2
using LinearAlgebra
using Plots
using NamedArrays
using Random
using Statistics

# source files
include(pwd()*"/src/run_pBVAR.jl")
include(pwd()*"/01codes/aux_functions/sim_var_misspec.jl")

# AUXILIARY FUNCTIONS

# function to print without buffering (needed on HPC cluster)
function flushprintln(s::String)
    Base.println(stdout, s)
    flush(stdout)
end

dim1 = ["Linear", "Longlag", "Exo", "Switch"]
dim2 = ["Gaussian", "Student", "SV", "MA"]
dim3 = ["small", "medium", "large"]
draws = 1:500

# sample length; the paper uses T = 600. PBVAR_SIM_T overrides it, and
# PBVAR_SIM_GRID=linear-gaussian restricts the grid to the correctly specified DGP.
T = parse(Int, get(ENV, "PBVAR_SIM_T", "600"))
if get(ENV, "PBVAR_SIM_GRID", "full") == "linear-gaussian"
    dim1 = ["Linear"]
    dim2 = ["Gaussian"]
end
dgp_grid = DataFrame([p for p in product(dim1, dim2, dim3, draws)], [:cmean, :errors, :modsize, :draw])

# SIMULATE DATA
slurm_id = parse(Int,get(ENV, "SLURM_ARRAY_TASK_ID", "44"))
println("SLURM Task ID is: $slurm_id")

# specs for current run
cmean = dgp_grid[:,"cmean"][slurm_id]
errors = dgp_grid[:,"errors"][slurm_id]
modsize = dgp_grid[:,"modsize"][slurm_id]
draw = dgp_grid[:,"draw"][slurm_id]
seed = draw*10000

NHOR = h5read("02inputs/sims/calibration.h5", "NHOR")
P = 12

flushprintln("Currently running DGP: $cmean/$errors/$modsize/$draw")

# diagnostic plots per run: off unless PBVAR_PLOTTING=1
plotting = get(ENV, "PBVAR_PLOTTING", "0") == "1"

data_sim = sim_var_misspec(;T = T, burnin = NHOR*4, seed = seed,
    cmean = cmean, errors = errors, modsize = modsize, plotting = plotting)
data = data_sim[:Y]

# the system carries the MP proxy in position 1 and the macro block in 2:Mtot.
# The proxy is an identification device, not an object of interest: its own
# impulse response is a near-spike (~1 at impact, ~0 thereafter) two orders of
# magnitude larger than the macro responses, so including it would swamp the
# averaged metrics and drive the joint posterior covariance in LS_joint towards
# singularity. All evaluation is therefore over the macro block only.
Mtot = size(data, 2) # full system dimension, proxy included
mvars = 2:Mtot       # macro block: what the metrics are computed over
M = length(mvars)    # number of evaluated variables

# true quantities
IRF_true = data_sim[:IRF][:,mvars]
# realized error sd of the DGP, not sqrt(diag(Sigma)) -- see sim_var_misspec.jl
sigma_true = data_sim[:sigma_true][mvars]

# STANDARDIZE DATA
# IRFs are mapped back to the data scale via Y_sd below.
Y_m = mean(data, dims = 1)
Y_sd = std(data, dims = 1)
data_est = (data .- Y_m) ./ Y_sd

# ESTIMATE MODELS
# set up sampler
ndraw = 5000

# the DGP has no intercept, and the application estimates without one
cons = false
# the proxy is ordered first and is close to white noise, so it gets a zero
# own-lag prior mean rather than the macro block's random walk
A0own = vcat(0.0, fill(1.0, Mtot-1))
phi_grid = collect(.05:.05:1)
parall = false

models = [:pbvar, :bvar]
results = Dict() #Dict(models .=> Dict{Symbol,Any}())

# powerVAR
results[:pbvar] = run_pBVAR(
    data_train = data_est, phi_grid = phi_grid, A0own = A0own,
    parall = parall, p = P, cons = cons, ndraw = ndraw,
    plotting = plotting
)

# standard
results[:bvar] = run_pBVAR(
    data_train = data_est, phi_grid = [1.0], A0own = A0own,
    parall = parall, p = P, cons = cons, ndraw = ndraw,
    plotting = plotting
)

# Collect hyper parameters
hyper_params = Dict(
    :phi_pbvar => results[:pbvar][:phi],
    :kappa_pbvar => results[:pbvar][:kappa],
    :kappa_bvar => results[:bvar][:kappa]
)

# ---- COMPUTE IRFs ----
IRF_store = NamedArray(
    fill(NaN, NHOR+1, M, ndraw, length(models)),
    (string.(0:NHOR), 1:M, 1:ndraw, models),
    ("NHOR", "variable", "draw", "model")
)

# IDENTIFICATION
# INTERNAL INSTRUMENT: the proxy is ordered first in the system and the shock is
# the first structural shock of a Cholesky factorization (Plagborg-Moller/Wolf),
# so the impact vector is simply chol(Sigma)[:,1].
#
# The proxy is standardized along with everything else, so the shock is a
# one-standard-deviation shock by construction and needs no normalization.
for irep in 1:ndraw
    if irep %1_000 == 0
        println("Computing IRFs for draw $irep/$ndraw")
    end
    for mdl in models
        # obtain draws
        A_draw = Matrix(results[mdl][:A_store][:,:,irep]')
        Sigma_draw = results[mdl][:Sigma_store][:,:,irep]
        b = cholesky(Symmetric(Sigma_draw)).L[:,1]
        # compute IRF over the full system, rescale to DGP units to match
        # IRF_true, then keep the macro block
        IRF_store[:,:,irep,mdl] = (get_IRF(
            A = A_draw, shock = b, P = P, NHOR = NHOR
        ) .* Y_sd)[:,mvars]
    end
end

# remove unstable draws
# too few stable draws make the sample covariance in LS_joint singular, so drop the
# whole replication (both models) by erroring out: no results file is written and the
# evaluation ignores the run
min_stable = 100
n_stable = [sum(results[mdl][:stable_store]) for mdl in models]
for (i, mdl) in enumerate(models)
    if n_stable[i] < min_stable
        error("Too few stable draws for $mdl: $(n_stable[i]) < $min_stable")
    end
    IRF_store[:,:,findall(.!results[mdl][:stable_store]), mdl] .= NaN
end

# ---- EVALUATE IRFS ----
pquant = [.025, .05, .16, .84, .95, .975]
pquant_pairs = [(pquant[i], pquant[end-i+1]) for i in 1:Int(length(pquant)/2)] |> 
    reverse
pquant_intv = map(p -> p[2] - p[1], pquant_pairs) |> 
    x -> Int.(round.(x, digits = 2).*100) 
metrics = [:MSE; :MAE; :LS_marg; :LS_joint; Symbol.("CR_" .* string.(pquant_intv))]

# initialize storage for evaluation metrics
IRF_eval = NamedArray(
    fill(NaN, NHOR+1, length(metrics), length(models)),
    (string.(0:NHOR), metrics, models),
    ("NHOR", "metric", "model")
)

# EVALUATE POINT ESTIMATES
# compute mean, median and CI of IRFs
IRF_mean = NamedArray(
    dropdims(mapslices(x -> mean(filter(!isnan, x)), parent(IRF_store), dims = 3), dims = 3),
    (names(IRF_store, 1), names(IRF_store, 2), names(IRF_store, 4)),
    (dimnames(IRF_store)[1], dimnames(IRF_store)[2], dimnames(IRF_store)[4])
)
IRF_median = NamedArray(
    dropdims(mapslices(x -> median(filter(!isnan, x)), parent(IRF_store), dims = 3), dims = 3),
    (names(IRF_store, 1), names(IRF_store, 2), names(IRF_store, 4)),
    (dimnames(IRF_store)[1], dimnames(IRF_store)[2], dimnames(IRF_store)[4])
)
IRF_std = NamedArray(
    dropdims(mapslices(x -> std(filter(!isnan, x)), parent(IRF_store), dims = 3), dims = 3),
    (names(IRF_store, 1), names(IRF_store, 2), names(IRF_store, 4)),
    (dimnames(IRF_store)[1], dimnames(IRF_store)[2], dimnames(IRF_store)[4])
)

# eval point estimates
# posterior mean minimizes squared loss, posterior median minimizes absolute loss
for mdl in models
    IRF_eval[:,:MSE,mdl] = mean(((IRF_true - IRF_mean[:,:,mdl]) ./ sigma_true').^2, dims = 2)
    IRF_eval[:,:MAE,mdl] = mean(abs.((IRF_true - IRF_median[:,:,mdl]) ./ sigma_true'), dims = 2)
end

# retain the posterior covariances used in LS_joint, so the log score can be
# decomposed into its log-determinant (width) and Mahalanobis (fit) terms ex post
SigmaHat_store = fill(NaN, NHOR+1, M, M, length(models))

for nhor in 1:NHOR+1
    for (mi, mdl) in enumerate(models)
        # JOINT DENSITY
        # do quadratic approximation
        SigmaHat = cov(IRF_store[nhor,:,results[mdl][:stable_store],mdl]')
        SigmaHat_store[nhor,:,:,mi] = SigmaHat
        IRF_eval[nhor,:LS_joint,mdl] = logpdf(MvNormal(Vector(IRF_mean[nhor,:,mdl]), SigmaHat), IRF_true[nhor,:])
        
        # marginal densities
        IRF_eval[nhor,:LS_marg,mdl] = sum(logpdf.(Normal.(IRF_mean[nhor,:,mdl], IRF_std[nhor,:,mdl]), IRF_true[nhor,:]))
    end
end

# evaluate coverage rates
# posterior quantiles
IRF_post = NamedArray(
    mapslices(x -> quantile(filter(!isnan, x), pquant), parent(IRF_store), dims = 3),
    (names(IRF_store, 1), names(IRF_store, 2), pquant, names(IRF_store, 4)),
    (dimnames(IRF_store)[1], dimnames(IRF_store)[2], "quantile", dimnames(IRF_store)[4])
)


for mdl in models
    for j in 1:length(pquant_pairs)
        IRF_eval[:,Symbol("CR_$(pquant_intv[j])"),mdl] = mean((IRF_post[:,:,pquant_pairs[j][1],mdl] .< IRF_true) .& (IRF_post[:,:,pquant_pairs[j][2],mdl] .> IRF_true), dims = 2)
    end
end

# plot IRFs
plotcol = [:blue, :red]
labls = ["pBVAR", "BVAR"]
if plotting 
    for i in 1:M
        range_i = extrema(vcat(IRF_true[:,i], vec(IRF_post[:,i,:,:]), 0))
        p = plot(
            x = 0:NHOR, ylims = range_i,
            label = "True",
            title = "IRF variable $i - DGP: $cmean/$errors/$modsize"
        )
        hline!([0], linestyle = :dash, color = :black, label = "")
        # true
        plot!(0:NHOR, IRF_true[:,i], label = "True", color = :black, linewidth = 2)
        # 
        for appr in 1:2
            for pq in 1:Int(length(pquant)/2)
                # plot credible intervals:
                plot!(Shape(
                        [0:NHOR; reverse(0:NHOR)],
                        [IRF_post[:,i,pq,appr]; reverse(IRF_post[:,i,end-pq,appr])]
                    ),
                    fillalpha = .15*pq, label = "", color = plotcol[appr], linewidth = 0
                )
                # plot!(0:NHOR, IRF_post[:,i,pq,appr], label = "",
                #     color = plotcol[appr], linestyle = :dash, linewidth = .5*pq)
                # plot!(0:NHOR, IRF_post[:,i,end-pq,appr], label = "",
                # color = plotcol[appr], linestyle = :dash, linewidth = .5*pq)
            end
            # plot posterior mean
            plot!(0:NHOR, IRF_mean[:,i,appr], label = labls[appr],
                    color = plotcol[appr], linestyle = :solid, linewidth = 2)
        end
        # print plot
        display(p)
    end
end

# ---- SAVE RESULTS ----
# Output root. Defaults to the production directory; a pilot overrides it via the environment
# so it cannot overwrite the stored results of a completed full run.
res_dir = get(ENV, "PBVAR_RES_DIR", "03results_pBVAR_sim/")
store_dir = res_dir*"store/"
mkpath(res_dir)
mkpath(store_dir)

# DGP grid (only once)
if slurm_id==1
    CSV.write(res_dir*"dgp_grid.csv", dgp_grid)
    # save(res_dir*"dgp_grid.rds", dgp_grid)
end

jldsave(store_dir*"results_$slurm_id.jld2";
    IRF_eval = IRF_eval,
    hyper_params = hyper_params,
    n_stable = n_stable,
    # IRF summaries for both models, plus the truth, so IRFs can be replotted and
    # compared ex post without re-estimating (the full draws are too large to keep)
    IRF_true = IRF_true,
    sigma_true = sigma_true,
    IRF_mean = IRF_mean,
    IRF_median = IRF_median,
    IRF_std = IRF_std,
    IRF_post = IRF_post,
    pquant = pquant,
    SigmaHat = SigmaHat_store
)
