# function to simulate data for potentially mis-specified linear Gaussian VAR
# author: tobias scheckel

# ---- LIBRARIES, SOURCE FILES, AUX FUNCTIONS ----
# PACKAGES
using BayesTime
using Distributions
using HDF5
using LinearAlgebra
using Plots
using Random
using Statistics

# source files

# Exact response of the DGP to a unit impulse in the first structural shock.
#
# Under internal instruments the shock is the first component of the error
# vector, so the error specification propagates into the true IRF and
# get_IRF(A, b) is no longer sufficient: it assumes the errors are serially
# uncorrelated, which the MA specification violates. This recursion instead
# runs the DGP's own equations forward from the impulse. With Theta = nothing
# it reproduces get_IRF(A, b0) exactly.
#
# A_path is the K-by-M lag block indexed by horizon: A_path[:,:,h+1] holds the
# coefficients prevailing at t0+h, so the response propagates through the regime
# path the DGP actually follows rather than through a regime frozen at the
# impulse date. b0 is the impact vector, already scaled by the size of the impulse.
function impulse_recursion(; A_path, b0, Theta, M, P, NHOR)
    Yresp = fill(0.0, NHOR+1, M) # response of the data
    Eresp = fill(0.0, NHOR+1, M) # response of the error process
    Eresp[1,:] = b0 # h = 0: the impulse itself
    if isnothing(Theta)
        Pma = 0
    else
        Pma = size(Theta, 1)
    end
    for h in 0:NHOR
        # the errors carry their own per-component AR dynamics forward; no
        # further shocks arrive after the impulse
        for i in 1:M, p in 1:min(Pma, h)
            Eresp[h+1,i] += Theta[p,i]*Eresp[h+1-p,i]
        end
        for p in 1:min(P, h)
            # A(s_{t0+h}): the coefficients prevailing at the horizon being
            # computed, not those frozen at the impulse date
            Yresp[h+1,:] += A_path[((p-1)*M+1):(p*M),:,h+1]'Yresp[h+1-p,:]
        end
        Yresp[h+1,:] += Eresp[h+1,:]
    end
    return Yresp
end

function sim_var_misspec(;seed = 1, burnin = 50, T = 400, plotting = false,
                            cmean::String, errors::String, modsize::String)
    
    Random.seed!(seed)
    # check whether inputs are correct:
    # load calibrated parameters
    # read VAR coeffs based on conditional mean specification
    if cmean != "Longlag"
        A = h5read("02inputs/sims/calibration.h5", "A_$(modsize)_short")
    else
        A = h5read("02inputs/sims/calibration.h5", "A_$(modsize)_long")
    end
    # Variance-covariance matrix. Sigma now identifies the shock -- the impact
    # vector is the first column of its Cholesky factor -- so it is read at the
    # same lag length as A: the Longlag DGP has to identify from its own lag
    # length, and the two differ materially.
    if cmean != "Longlag"
        Sigma = h5read("02inputs/sims/calibration.h5", "Sigma_$(modsize)_short")
    else
        Sigma = h5read("02inputs/sims/calibration.h5", "Sigma_$(modsize)_long")
    end
    B0 = cholesky(Sigma).L

    simT = T + burnin # total sim length including burnin
    K, M = size(A) # number of variables
    P = Int(K/M)
    NHOR = h5read("02inputs/sims/calibration.h5", "NHOR") 

    Beta = h5read("02inputs/sims/calibration.h5", "Beta_$(modsize)")
    Kx = size(Beta, 1)

    # initialize
    A_full = fill(NaN, K, M, simT) # t-by-t VAR coeffs
    X = fill(0.0, simT, Kx) # exogenous regressors
    mu_path = fill(0.0, simT, M) # regime intercept (Switch only)

    # SET CONDITIONAL MEAN
    # the true IRF is computed after the errors are drawn: under internal
    # instruments the error specification enters it too
    if cmean ∈ ["Linear"; "Longlag"; "Exo"]
        A_full[:,:,1:simT] .= A

        if cmean == "Exo"
            # simulate X from AR(1)
            for t in 2:simT
                X[t,:] = X[t-1,:]*.95 + .1*randn(Kx)
            end
        end
    elseif cmean == "Switch"
        # linear combination between both regimes
        A1 = h5read("02inputs/sims/calibration.h5", "A_t1_$(modsize)")
        A2 = h5read("02inputs/sims/calibration.h5", "A_t2_$(modsize)")

        # Transition: s_t = logistic(gam_z*z_t), z_t a stationary AR(rho_z) with unit
        # variance. 
        rho_z = 0.95
        gam_z = 2.982
        theta_i = 2.0

        z = 0.0
        s = fill(0.5, simT)
        for t in 1:simT
            z = rho_z*z + sqrt(1 - rho_z^2)*randn()
            s[t] = 1/(1+exp(-gam_z*z))
        end
        for t in 1:simT
            A_full[:,:,t] = s[t]*A1 + (1-s[t])*A2
        end
        mu_path = theta_i .* (s .- 0.5) .* sqrt.(diag(Sigma))'
        # no intercept in the proxy equation (variable 1): the shock is identified
        # as the first Cholesky innovation, so an omitted persistent term there
        # would leak into the identified shock, which must stay white noise
        mu_path[:,1] .= 0.0
    end
    
    # ERROR SPECIFICATION
    # Each specification also fixes two ingredients of the true IRF. s_path is
    # the impact of a unit impulse in the standardized first structural shock,
    # i.e. the standard deviation the specification attaches to the first
    # element of the innovation vector at each date. Theta_irf carries the
    # error dynamics that keep propagating after the impulse.
    Err = fill(0.0, simT, M)
    s_path = fill(1.0, simT)
    Theta_irf = nothing
    if errors == "Gaussian"
        for t in 1:simT
            Err[t,:] = B0*randn(M)
        end
    elseif errors == "Student"
        # dof calibrated to the application's residuals (calibrate_sims_pBVAR.jl).
        # Hard-coding t3 -- the extreme end of the t family, with barely finite
        # variance -- overstates the fat tails the application implies (~4-5).
        dof = h5read("02inputs/sims/calibration.h5", "dof_$(modsize)")
        for t in 1:simT
            Err[t,:] = B0*rand(TDist(dof), M)
        end
        # a t_nu draw has variance nu/(nu-2), so a unit standardized shock moves
        # the errors by sqrt(nu/(nu-2))*B0[:,1]
        s_path .= sqrt(dof/(dof-2))
    elseif errors == "SV"
        # Persistence and vol-of-vol calibrated to the application's residuals
        sv_rho = h5read("02inputs/sims/calibration.h5", "SV_rho_$(modsize)")
        sv_sigeta = h5read("02inputs/sims/calibration.h5", "SV_sigeta_$(modsize)")
        # sv_sigeta is calibrated on log(e^2), i.e. it is the innovation sd of the
        # LOG VARIANCE. H below is the LOG SD (Normal takes an sd), whose innovation
        # sd is half that: using sv_sigeta directly doubled the vol-of-vol of ln(D_t).
        sv_sigh = sv_sigeta/2
        # RECENTRING. h is the LOG volatility and exp() is convex, so a
        # zero-mean h gives E[exp(2h)] = exp(2*sd_h^2) > 1: switching on SV
        # silently inflates the average error variance rather than only making
        # it fluctuate.
        sv_sdh = sv_sigh/sqrt(1 - sv_rho^2)
        H = fill(.0, simT, M)
        for t in 2:simT
            H[t,:] = sv_rho .* H[t-1,:] + sv_sigh*randn(M)
            Err[t,:] = B0*rand.(Normal.(fill(0.0, M), exp.(H[t,:] .- sv_sdh^2)))
        end
        # s_path stays at its default 1.0 -- the shock is ONE UNCONDITIONAL sd,
        # matching Student (s_path = sqrt(dof/(dof-2))) and what any constant-
        # Sigma estimator reads off chol(Cov(Err)).
    elseif errors == "MA"
        Theta = h5read("02inputs/sims/calibration.h5", "Theta_$(modsize)")
        Pma = size(Theta, 1) # number of MA lags
        for t in (Pma+1):simT
            for i in 1:M
                for p in 1:Pma
                    Err[t,i] += Theta[p,i]*Err[t-p,i]
                end
            end
            Err[t,:] += B0*randn(M)
        end
        Theta_irf = Theta
    end


    # SIMULATE DATA
    Y = fill(0.0, simT, M)

    for t in (P+1):simT
        for p in 1:P
            Y[t,:] += A_full[((p-1)*M+1):(p*M),:,t]'Y[t-p,:]
        end
        Y[t,:] += Beta'X[t,:] + Err[t,:]
        Y[t,:] += mu_path[t,:]
    end

    # TRUE IRF -- generalized impulse response (Koop, Pesaran & Potter 1996).
    #
    # The response to one unconditional sd of the first structural shock is
    # propagated through the coefficient path the DGP actually follows, and
    # averaged over impulse dates. For Switch this is the EXACT GIRF: the regime
    # is exogenous, so the shock leaves the regime sequence unchanged, and the
    # DGP is linear given that sequence. Shocked and unshocked paths share the
    # realized A(s_{t0+1}), ..., A(s_{t0+h}), and the regime intercept drops out
    # of their difference. Propagating through the path computes E[prod A], not
    # prod E[A]; that gap is the nonlinearity a linear VAR cannot represent, and
    # it widens with the horizon. For Linear / Longlag / Exo, A is constant and
    # this is the usual linear IRF.
    #
    # Impulse dates stop at simT-NHOR so the path A_full[:,:,t0:(t0+NHOR)] exists.
    IRF_store = fill(NaN, NHOR+1, M, simT-burnin-NHOR)
    for (j, t0) in enumerate((burnin+1):(simT-NHOR))
        IRF_store[:,:,j] = impulse_recursion(
            A_path = view(A_full, :, :, t0:(t0+NHOR)),
            b0 = B0[:,1]*s_path[t0],
            Theta = Theta_irf, M = M, P = P, NHOR = NHOR
        )
    end
    IRF = dropdims(mean(IRF_store, dims = 3), dims = 3)

    # remove burnin
    Y = Y[burnin+1:end,:]
    Err = Err[burnin+1:end,:]
    X = X[burnin+1:end,:]
    A_full = A_full[:,:,burnin+1:end]

    if plotting
        display(plot(Y, title = "Data"))
        # display(plot(Err, title = "Residuals"))
    end

    # sigma_true normalizes the IRF errors so they can be averaged across
    # variables and compared across DGPs. It has to be the REALIZED error
    # standard deviation, not sqrt(diag(Sigma)): the error specifications
    # rescale the innovations (Student by sqrt(nu/(nu-2)), SV by exp(Var(H)), MA by its own
    # AR propagation), and the true IRF scales with them, so a normalizer fixed
    # at the calibrated Sigma would make the metrics incomparable across rows.
    retDict = Dict(
        :Y => Y,
        :A => A_full,
        :Sigma => Sigma,
        :sigma_true => vec(std(Err, dims = 1)),
        :IRF => IRF
    )

    return retDict
end