# Case study: does the SafeBayes-selected learning rate phi respond sensibly to
# misspecification? phi should be high when the VAR is correctly specified and fall as
# misspecification intensifies. Because phi does not reach 1 at the correct specification,
# the study also checks that tempering does not hurt IRF estimation there.
#
# The misspecification is STOCHASTIC VOLATILITY, swept by a single scalar lambda that
# multiplies the vol-of-vol calibrated from the application's residuals:
#
#   h_t = rho*h_{t-1} + lambda*(sigma_eta/2)*eta_t,   Err_t = B0 * N(0, diag(exp(h_t - sd_h^2)))
#
#   h_t is the log SD, so ln(D_t) = 2 h_t has innovation sd lambda*sigma_eta, the calibrated
#   log-variance vol-of-vol at lambda = 1
#
#   lambda = 0  =>  h_t = 0, homoskedastic Gaussian errors: EXACTLY the published
#                   Linear/Gaussian cell, i.e. correctly specified
#   lambda = 1  =>  EXACTLY the published SV cell (the application-implied intensity)
#   lambda = 2  =>  twice the calibrated state-equation innovation sd
#
# The paper reports the sweep in terms of that sd, eta = lambda*sigma_eta, not lambda.
#
# The log-volatility is recentred so E[exp(2(h - sd_h^2))] = 1 at every lambda: Cov(Err) =
# Sigma throughout, so the knob varies the vol-of-vol alone and not the average error variance.
#
# IDENTIFICATION. Identical to the main simulation study (estimation_pBVAR_sim.jl): INTERNAL
# INSTRUMENT -- the MP proxy is ordered first and the shock is the first structural shock of a
# Cholesky factorization, so the impact vector is chol(Sigma)[:,1], drawn from the POWER
# posterior. The proxy is an identification device, so metrics run over the macro block only.
#
# TRUE IRF. Constant coefficients and the shock sized in ONE UNCONDITIONAL sd (the main sim's SV
# convention), so the true response is get_IRF(A, B0[:,1]) at every lambda.
#
# The DGP is simulated INLINE; sim_var_misspec.jl and calibration.h5 are not modified. Err is
# drawn before Y is built and its RNG consumption does not depend on lambda, so common random
# numbers hold across the sweep. Estimation settings are the main sim's: T = 600, P = 12,
# ndraw = 5000, cons = false, standardized data, phi_grid = 0.05:0.05:1, A0own = 0 for the
# proxy and a random-walk prior mean on the macro block. Size `small` (M = 4: proxy +
# INDPRO, CPIAUCSL, GS1), the application's own macro system.
#
# Stored per replication: selected phi, and per-horizon IRF MSE and joint log predictive
# likelihood (LPL) for pBVAR and BVAR, which the evaluation compares at lambda = 0.
#   MSE : mean over macro variables of ((IRF_true - IRF_mean)/sigma_true)^2
#   LPL : logpdf(MvNormal(IRF_mean, cov of IRF draws), IRF_true)
#
# One SLURM array task = one (level, draw) replication; collected by
# evaluation_pBVAR_case-study.jl.
#
# author: tobias scheckel

using BayesTime
using Random
using DataFrames
using LinearAlgebra
using Distributions
using HDF5
using JLD2
using CSV
using Statistics

include(pwd() * "/src/run_pBVAR.jl")

# ----- SPEC GRID -----
slurm_id = parse(Int, get(ENV, "SLURM_ARRAY_TASK_ID", "1"))
println("SLURM Task ID is: $slurm_id")

draws_list  = 1:500                            # DGP replications per level
levels_grid = collect(0.0:0.2:2.0)             # lambda: 0 = correct spec, 1 = published SV cell, 2 = twice it
nlev        = length(levels_grid)
T           = 600                              # sample length, as in the main sim
modsize     = get(ENV, "PBVAR_CASE_MODSIZE", "small")

dgp_grid = DataFrame(lev_idx = Int[], level = Float64[], draw = Int[])
for k in 1:nlev, dr in draws_list
    push!(dgp_grid, (k, levels_grid[k], dr))
end

level = dgp_grid[slurm_id, "level"]
draw  = dgp_grid[slurm_id, "draw"]
println("dim=SV  lambda=$level  draw=$draw  T=$T  modsize=$modsize")

CAL  = "02inputs/sims/calibration.h5"
NHOR = Int(h5read(CAL, "NHOR"))
P    = 12
seed = draw*10000                              # same seeds as the main sim

# ----- SIMULATE (inline) -----
A_cal  = h5read(CAL, "A_$(modsize)_short")
Sigma  = h5read(CAL, "Sigma_$(modsize)_short")
B0     = Matrix(cholesky(Symmetric(Sigma)).L)
Mtot   = size(A_cal, 2)
burnin = NHOR*4
simT   = T + burnin

Random.seed!(seed)
sv_rho = h5read(CAL, "SV_rho_$(modsize)")
# SV_sigeta is the calibrated innovation sd of the LOG VARIANCE (estimated on log(e^2));
# H is the LOG SD, so its innovation sd is half of it
sv_sig = h5read(CAL, "SV_sigeta_$(modsize)") * level / 2
sv_sdh = sv_sig/sqrt(1 - sv_rho^2)
H   = fill(0.0, simT, Mtot)
Err = fill(0.0, simT, Mtot)
Err[1,:] = B0*randn(Mtot)
for t in 2:simT
    H[t,:]   = sv_rho .* H[t-1,:] + sv_sig*randn(Mtot)
    # recentred: E[exp(2(h - sd_h^2))] = 1, so Cov(Err) = Sigma at every lambda
    Err[t,:] = B0*rand.(Normal.(fill(0.0, Mtot), exp.(H[t,:] .- sv_sdh^2)))
end
Y = fill(0.0, simT, Mtot)
for t in (P+1):simT
    for pp in 1:P
        Y[t,:] += A_cal[((pp-1)*Mtot+1):(pp*Mtot),:]'Y[t-pp,:]
    end
    Y[t,:] += Err[t,:]
end
data = Y[burnin+1:end,:]
Err  = Err[burnin+1:end,:]

# the proxy (position 1) is an identification device and is excluded from every metric
mvars = 2:Mtot
M     = length(mvars)

IRF_true   = get_IRF(A = Matrix(A_cal'), shock = B0[:,1], P = P, NHOR = NHOR)[:,mvars]
# realized error sd of the DGP, not sqrt(diag(Sigma)) -- see sim_var_misspec.jl
sigma_true = vec(std(Err, dims = 1))[mvars]

# ----- STANDARDIZE, as in the main sim and the application -----
Y_m      = mean(data, dims = 1)
Y_sd     = std(data, dims = 1)
data_est = (data .- Y_m) ./ Y_sd

# ----- ESTIMATE: pBVAR (SafeBayes phi) and BVAR (phi = 1) -----
ndraw    = 5000
cons     = false                               # the DGP has no intercept
A0own    = vcat(0.0, fill(1.0, Mtot-1))        # proxy ~ white noise; RW prior on the macro block
phi_grid = collect(0.05:0.05:1.0)

models  = [:pbvar, :bvar]
results = Dict{Symbol,Any}()
results[:pbvar] = run_pBVAR(data_train = data_est, phi_grid = phi_grid,
    A0own = A0own, p = P, cons = cons, ndraw = ndraw, plotting = false)
results[:bvar]  = run_pBVAR(data_train = data_est, phi_grid = [1.0],
    A0own = A0own, p = P, cons = cons, ndraw = ndraw, plotting = false)
println("  phi = $(round.(vec(results[:pbvar][:phi]),digits=3))  macro mean=$(round(mean(vec(results[:pbvar][:phi])[mvars]),digits=3))")

# ----- COMPUTE IRFs (per draw) -----
IRF_store = Dict(mdl => fill(NaN, NHOR + 1, M, ndraw) for mdl in models)
for irep in 1:ndraw, mdl in models
    A_draw = Matrix(results[mdl][:A_store][:, :, irep]')
    b      = cholesky(Symmetric(results[mdl][:Sigma_store][:, :, irep])).L[:,1]   # internal instrument
    IRF_store[mdl][:, :, irep] =
        (get_IRF(A = A_draw, shock = b, P = P, NHOR = NHOR) .* Y_sd)[:,mvars]
end

# ----- DROP UNSTABLE DRAWS (same guard as the main sim) -----
min_stable = 100
n_stable   = [sum(results[mdl][:stable_store]) for mdl in models]
for (i, mdl) in enumerate(models)
    if n_stable[i] < min_stable
        error("Too few stable draws for $mdl: $(n_stable[i]) < $min_stable")
    end
    IRF_store[mdl][:, :, findall(.!results[mdl][:stable_store])] .= NaN
end

# ----- SCORE against the true IRF (per horizon) -----
MSE      = Dict(mdl => fill(NaN, NHOR + 1) for mdl in models)
LS_joint = Dict(mdl => fill(NaN, NHOR + 1) for mdl in models)
for mdl in models
    IRF_mean = dropdims(mapslices(x -> mean(filter(!isnan, x)), IRF_store[mdl], dims = 3), dims = 3)
    IRF_std  = dropdims(mapslices(x -> std(filter(!isnan, x)),  IRF_store[mdl], dims = 3), dims = 3)
    MSE[mdl] = vec(mean(((IRF_true .- IRF_mean) ./ sigma_true').^2, dims = 2))
    ok = results[mdl][:stable_store]
    for nh in 1:(NHOR + 1)
        keep = findall(IRF_std[nh, :] .> 1e-12)
        isempty(keep) && continue
        LS_joint[mdl][nh] = logpdf(MvNormal(IRF_mean[nh, keep],
            Symmetric(cov(IRF_store[mdl][nh, keep, ok]'))), IRF_true[nh, keep])
    end
end

# ----- SAVE -----
res_dir   = get(ENV, "PBVAR_CASE_RES_DIR", "03results_pBVAR_case-study/")
store_dir = res_dir * "store/"
mkpath(store_dir)
slurm_id == 1 && CSV.write(res_dir * "dgp_grid.csv", dgp_grid)

jldsave(store_dir * "res_task$(slurm_id).jld2";
    dim = "SV", level = level, draw = draw, T = T, modsize = modsize, NHOR = NHOR,
    phi = vec(results[:pbvar][:phi]), kappa = results[:pbvar][:kappa],
    phi_pool = vec(results[:pbvar][:phi])[mvars],   # macro block; the proxy is excluded
    MSE = MSE, LS_joint = LS_joint, n_stable = n_stable,
)
