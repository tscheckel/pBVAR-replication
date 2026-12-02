# calibrate sims for pBVAR MC study
# author: tobias Scheckel

# ---- PACKAGES, SOURCE FILES, AUX FUNCTIONS ----
# PACKAGES
using BayesTime
using CSV
using DataFrames
using Distributions
using LinearAlgebra
using Optim
using HDF5
using Random
using Statistics

# SOURCE FILES
include(pwd()*"/src/run_pBVAR.jl")

# AUX FUNCTIONS
# Calibrate a VAR by its posterior mean under the Chan (2022) asymmetric
# conjugate prior with phi = 1, i.e. the paper's own standard BVAR. 
#
# Only draws with a stable companion matrix enter the average, so the
# calibrated coefficients define a stationary DGP by construction.
const NDRAW_CALIB = 2000
const SEED_CALIB = 20260810

function calib_bvar(; data, Exo = nothing, P, cons, label, A0own = nothing)
    Random.seed!(SEED_CALIB)
    M = size(data, 2)
    # VAR_OLS trimmed Exo internally, run_pBVAR does not: mlag drops the first P
    # rows, so the exogenous block has to be trimmed to match X here
    Exo_use = isnothing(Exo) ? nothing : Exo[P+1:end,:]
    # own-lag prior mean: the instrument is ordered first and is close to white
    # noise, so a random-walk prior on its own first lag would be badly wrong.
    # The macro block keeps the usual RW prior; A0own overrides the default.
    A0own_use = isnothing(A0own) ? vcat(0.0, fill(1.0, M-1)) : A0own
    res = run_pBVAR(
        data_train = data, Exo = Exo_use, phi_grid = [1.0], A0own = A0own_use,
        common_param = false, parall = false, p = P, cons = cons,
        ndraw = NDRAW_CALIB, plotting = false
    )
    sel = res[:stable_store]
    nstable = sum(sel)
    if nstable == 0
        error("Calibration VAR ($label) produced no stable draws")
    elseif nstable < 0.1*NDRAW_CALIB
        @warn("Calibration VAR ($label) has few stable draws: $nstable/$NDRAW_CALIB")
    end
    println("  $label: $(nstable)/$(NDRAW_CALIB) stable draws, " *
            "kappa = $(round.(vec(res[:kappa]), sigdigits = 3))")
    return (
        A = dropdims(mean(res[:A_store][:,:,sel], dims = 3), dims = 3),
        Sigma = dropdims(mean(res[:Sigma_store][:,:,sel], dims = 3), dims = 3),
        Yhat = dropdims(mean(res[:Yhat_store][:,:,sel], dims = 3), dims = 3)
    )
end

# Calibrate the Student and SV error knobs from a set of VAR residuals,
# orthogonalized to unit-variance structural shocks.
#
# A SINGLE scalar is returned, not per-shock values: the DGP draws Err = B0 * eps,
# so a common dof keeps Cov(Err) = (nu/(nu-2)) * Sigma and a common (rho,
# sigma_eta) keeps the volatility structure symmetric. Per-shock values would
# distort the calibrated correlation structure.
#
# mvars_c selects which structural shocks enter the median: 2:M, since shock 1 is
# the MP proxy's own, an identification device excluded from every metric, and it
# is wildly fat-tailed, so including it would drag the calibration.
function calib_error_knobs(; U, Sigma, mvars_c, label)
    B0c = cholesky(Symmetric(Sigma)).L
    Esh = (B0c \ U')'

    # Student dof by maximum likelihood per shock.
    dofs_c = Float64[]
    for i in mvars_c
        e_i = Esh[:,i]
        nll = par -> begin
            nu_ = 2.0 + exp(par[1]); s_ = exp(par[2])
            -sum(logpdf.(TDist(nu_), e_i ./ s_) .- log(s_))
        end
        r_ = optimize(nll, [log(3.0), 0.0], NelderMead())
        push!(dofs_c, 2.0 + exp(Optim.minimizer(r_)[1]))
    end
    dof_use = clamp(median(dofs_c), 2.5, 30.0)

    # SV. log(e^2) = h + log(chi2_1), so the autocovariances of log(e^2) at
    # lags >= 1 equal those of h. Excess kurtosis is iid and therefore loads
    # ONLY on lag 0, which is never used -- these estimates are clean of the
    # fat-tail confound. rho is the slope of log g(k) on k over k = 1..6,
    # which is more stable than the g(2)/g(1) ratio.
    rhos_c = Float64[]; sdh_c = Float64[]
    for i in mvars_c
        z_ = log.(Esh[:,i].^2 .+ 1e-8); z_ = z_ .- mean(z_)
        g_ = [mean(z_[1+k:end] .* z_[1:end-k]) for k in 1:6]
        pos = findall(g_ .> 0)
        if size(pos, 1) >= 3
            kk = Float64.(pos); yy = log.(g_[pos])
            b_ = sum((kk .- mean(kk)) .* (yy .- mean(yy))) / sum((kk .- mean(kk)).^2)
            r_ = clamp(exp(b_), 0.05, 0.99)
            sh2 = g_[1]/r_
            if sh2 > 0
                push!(rhos_c, r_); push!(sdh_c, sqrt(sh2))
            end
        end
    end
    if isempty(rhos_c)
        @warn("SV calibration failed for $(label); falling back to the previous hard-coded pair")
        sv_rho = 0.9; sv_sigeta = 0.1
    else
        sv_rho = clamp(median(rhos_c), 0.05, 0.98)
        sv_sigeta = clamp(median(sdh_c)*sqrt(1 - sv_rho^2), 0.02, 1.5)
    end
    return (dof = dof_use, rho = sv_rho, sigeta = sv_sigeta)
end

# ---- CALIBRATION ----
# set model parameters
Pshort = 12 # short-lagged VARs
NHOR = 36 # IRF horizon (months); decoupled from the application to probe the long end
Plong = NHOR # long-lagged VARs; coupled to NHOR
standardize = true # standardize data?
cons = false # use intercept?

modsize = ["small", "medium", "large"] # model sizes

# initialize file to save calibrated parameters
# SAVE ESTIMATION RESULTS
sim_dir = pwd()*"/02inputs/sims/"
out_file = sim_dir*"calibration.h5"
if isdir(sim_dir)
    rm(sim_dir, recursive = true)
end
mkpath(sim_dir)

# read in exo data (same for all model sizes)
Exo_raw = CSV.read(pwd()*"/02inputs/data_use/data_exo.csv", DataFrame)
Exo = Matrix(Exo_raw[:,2:end])
Kx = size(Exo, 2) # number of exogenous variables
if standardize
    Exo = (Exo .- mean(Exo, dims = 1)) ./ std(Exo, dims = 1)
end

ms = "small" # for testing only
for ms in modsize
    data_raw = CSV.read(pwd()*"/02inputs/data_use/data_$(ms).csv", DataFrame)
    data = Matrix(data_raw[:,2:end])

    M = size(data, 2) # number of variables
    
    # STANDARDIZE DATA
    if standardize
        data = (data .- mean(data, dims = 1)) ./ std(data, dims = 1)
    end

    # ESTIMATE SHORT VAR
    for (p, length) in zip([Pshort, Plong],["short", "long"])
        println("Estimating $(ms) with $(p) lags ($(length))")
        
        # BASELINE SPECIFICATION
        # no exogenous shock regressor any more: the instrument is inside data
        VAR = calib_bvar(data = data, P = p, cons = cons,
                         label = "$(ms)/$(length)/baseline")
        # rows of A are the lag block (cons = false, no exogenous block)
        A = VAR.A[1:M*p,:]
        Sigma = VAR.Sigma
        # check stability
        Acm = get_companion(A = Matrix(A'), M = size(data,2), P = p)["Acm"]
        maxev = maximum(abs.(eigvals(Acm)))
        if maxev >= 1.0
            @warn("Estimated VAR ($(ms), $(length), baseline) is not stable! Max eigenvalue: $(maxev)")
        end

        # save estimated parameters
        h5write(out_file, "A_$(ms)_$(length)", A)
        # Sigma is now the identifying object -- the impact vector is its Cholesky
        # factor's first column -- so it is saved per lag length: the Longlag DGP
        # must identify its shock from its own lag length. The two differ
        # materially (CPIAUCSL's impact roughly halves from P = 12 to P = 24),
        # because longer lags absorb comovement into the conditional mean.
        h5write(out_file, "Sigma_$(ms)_$(length)", Sigma)
        if p == Pshort
            # FOR MA SPECIFICATION:
            U = data[p+1:end,:] - VAR.Yhat # VAR residuals
            Theta = fill(NaN, p, M)
            for i in 1:M
                Theta[:,i] = VAR_OLS(data = U[:,i:i], P = p, cons = false)[:Alpha][:,1,2]
                # the DGP feeds Theta back through lagged errors, so an explosive
                # root here makes the MA errors diverge
                Acm = get_companion(A = Matrix(Theta[:,i:i]'), M = 1, P = p)["Acm"]
                maxev = maximum(abs.(eigvals(Acm)))
                if maxev >= 1.0
                    @warn("Estimated error AR ($(ms), var $(i)) is not stable! Max eigenvalue: $(maxev)")
                end
            end
            h5write(out_file, "Theta_$(ms)", Theta)

            # ERROR-SPECIFICATION CALIBRATION
            # The Student and SV DGPs used hard-coded knobs (dof = 3; rho = 0.9,
            # sigma_eta = 0.1) while every other DGP ingredient is calibrated to the
            # application. These estimate them from the same residuals U,
            # orthogonalized to unit-variance shocks.
            #
            # A SINGLE scalar per model size is stored, not per-shock values, so
            # Cov(Err) = (nu/(nu-2)) * Sigma and the volatility structure stays
            # symmetric.
            #
            # The median is taken over the MACRO block only (shocks 2:M). Shock 1 is
            # the MP proxy's own shock -- an identification device excluded from every
            # metric -- and it is wildly fat-tailed, so including it would drag the
            # calibration.
            knobs = calib_error_knobs(U = U, Sigma = Sigma, mvars_c = 2:M, label = ms)
            dof_use = knobs.dof; sv_rho = knobs.rho; sv_sigeta = knobs.sigeta
            h5write(out_file, "dof_$(ms)", dof_use)
            h5write(out_file, "SV_rho_$(ms)", sv_rho)
            h5write(out_file, "SV_sigeta_$(ms)", sv_sigeta)
            println("  $(ms): dof = $(round(dof_use, digits=2)), " *
                    "SV rho = $(round(sv_rho, digits=3)), " *
                    "sigma_eta = $(round(sv_sigeta, digits=3)), " *
                    "sd(h) = $(round(sv_sigeta/sqrt(1-sv_rho^2), digits=3))")

            # USING EXOGENEOUS DATA:
            VAR_EXO = calib_bvar(data = data, Exo = Exo, P = p, cons = cons,
                                 label = "$(ms)/$(length)/exo")
            Beta = VAR_EXO.A[M*p+1:M*p+Kx,:]
            # save
            h5write(out_file, "Beta_$(ms)", Beta)

            # baseline regimes using data subset
            Tfull = size(data, 1)
            t1 = 1:Int(floor(.66*Tfull))
            t2 = Int(floor(.33*Tfull)):Tfull #Int(floor(.45*Tfull))

            # regime 1
            VAR_t1 = calib_bvar(data = data[t1,:], P = p, cons = cons,
                                label = "$(ms)/$(length)/t1")
            A_t1 = VAR_t1.A[1:M*p,:]
            # check stability
            Acm = get_companion(A = Matrix(A_t1'), M = size(data,2), P = p)["Acm"]
            maxev = maximum(abs.(eigvals(Acm)))
            if maxev >= 1.0
                @warn("Estimated VAR ($(ms), $(length), t1) is not stable! Max eigenvalue: $(maxev)")
            end
            
            # regime 2
            VAR_t2 = calib_bvar(data = data[t2,:], P = p, cons = cons,
                                label = "$(ms)/$(length)/t2")
            A_t2 = VAR_t2.A[1:M*p,:]
            # check stability
            Acm = get_companion(A = Matrix(A_t2'), M = size(data,2), P = p)["Acm"]
            maxev = maximum(abs.(eigvals(Acm)))
            if maxev >= 1.0
                @warn("Estimated VAR ($(ms), $(length), t2) is not stable! Max eigenvalue: $(maxev)")
            end

            # save
            h5write(out_file, "A_t1_$(ms)", A_t1)
            h5write(out_file, "A_t2_$(ms)", A_t2)
            
        end
    end
end


# save calibration metadata
h5write(out_file, "NHOR", NHOR)
