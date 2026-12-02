# function to estimate pBVAR
# author: tobias scheckel

# ---- LIBRARIES, SOURCE FILES AND AUXILIARY FUNCTIONS ----
# LIBRARIES
using Distributions
using Statistics
using SpecialFunctions
using LinearAlgebra
using Optim
using ForwardDiff
using Plots
using BayesTime

# NUMBER OF BLAS THREADS: set PBVAR_BLAS_THREADS (e.g. =1 for many single-core array
# tasks per node, where oversubscribed BLAS threads slow everything down). Unset, the
# BLAS default is kept, which is how the paper's results were produced.
if haskey(ENV, "PBVAR_BLAS_THREADS")
    BLAS.set_num_threads(parse(Int, ENV["PBVAR_BLAS_THREADS"]))
end

include("get_ppost_mom.jl")

# AUXILIARY FUNCTIONS
function flushprintln(s::String)
    Base.println(stdout, s)
    flush(stdout)
end

# ---- FUCNTION BODY ----
"""
    run_pBVAR(; data_train, Exo=nothing, common_param=false, parall=false, 
          p=1, cons=true, phi_grid=collect(.05:.01:1), A0own, 
          ndraw, plotting=true)

Estimate a Bayer Power Vector Autoregressive Model as put forward in 
Huber, Marcellino and Scheckel (2026).

# Arguments
- `data_train::Matrix`: T×M matrix of training data
- `Exo::Union{Nothing,Matrix}=nothing`: Optional matrix of exogenous variables
- `common_param::Bool=false`: Use common likelihood weight and prior hyperparameters across all equations
- `parall::Bool=false`: Use parallel processing for equation-by-equation optimization
- `p::Int=1`: Number of lags
- `cons::Bool=true`: Include regression intercept
- `phi_grid::Vector=collect(.05:.01:1)`: Grid of likelihood weight values to optimize over
- `A0own`: Prior for contemporaneous effects
- `ndraw::Int`: Number of saved MCMC iterations
- `plotting::Bool=true`: Generate diagnostic and fit plots

# Returns
- `Dict` with fields:
  - `:A_store`: Posterior draws of reduced-form VAR coefficients (K×M×ndraw)
  - `:kappa`: Optimized prior hyperparameters (M×2)
  - `:phi`: Optimized likelihood weights (M-vector)
  - `:Sigma_store`: Posterior draws of error covariance matrices (M×M×ndraw)
  - `:stable_store`: Stability indicators for each draw (ndraw-vector)
  - `:Yhat_store`: Fitted values for each draw (T×M×ndraw)

# Examples
```julia
results = run_pBVAR(data_train=Y, p=2, ndraw=10000, A0own=prior_spec)
```
"""
function run_pBVAR(;
    data_train, Exo=nothing, common_param = false, parall = false,
    p = 1, cons = true, phi_grid = collect(.05:.01:1), A0own,
    ndraw, plotting = true)

    # ---- HANDLE DATA ----
    Y = data_train[p+1:end,:]
    X = mlag(data_train, p)
    if !isnothing(Exo)
        X = hcat(X, Exo)
    end
    if cons
        X = hcat(X, ones(size(X,1)))
    end

    # get dimensions
    T,M = size(Y)
    k = M*p
    K = size(X,2)

    # ---- ESTIMATION ----
    # SPECIFY PRIORS
    # run AR(p) model of Y (with intercept if cons): full-sample OLS residual variance
    sig2 = ones(M) # initialize error variances
    for i in 1:M
        Ylag = mlag(data_train[:,i:i], p)
        if cons
            Ylag = hcat(Ylag, ones(size(Ylag,1)))
        end
        ρ_OLS = (Ylag'Ylag)\(Ylag'Y[:,i])
        U_OLS = Y[:,i] - Ylag*ρ_OLS
        sig2[i] = (U_OLS'U_OLS)/(T-size(Ylag,2)) # T = effective obs (mlag drops p rows)
    end # end for i in 1:M

    # prior on error variances
    S0 = sig2/2 # prior scale parameter
    nu0 = collect(1:M)/2 .+ 1.0 # prior degrees of freedom

    # FIND OPTIMAL TUNING PARAMETERS
    opts = Optim.Options(show_trace = false, iterations = 1_000, x_abstol = 1e-6, allow_f_increases = true)
    # grid for kappa starting value proposals
    proposals = exp.(collect(range(-10, 10, length=51)))
    proposal_ML = fill(NaN, length(proposals))

    # initialize vectors for hyper/ tuning parameters
    phi = fill(NaN, M)
    kappa = fill(NaN,M,2)

    # common likelihood weight and prior hyper parameters across all equations
    if common_param 
        kappa_store = fill(NaN, 2, length(phi_grid)) # initialize kappa storage
        if length(phi_grid) > 1
            SBloss = zeros(length(phi_grid)) # initialize safe bayes loss storage (only if multiple phi)
        end
        # COMPUTE POSTERIOR MOMENTS AND SAFE BAYES LOSS FOR EACH PHI IN GRID
        for phi_ in phi_grid
            flushprintln("Currently optimizing for phi=$phi_")
            # FUNCTION USED IN OPTIMIZATION: sums likelihood specific ML terms across equations
            function g(log_κ)
                # Bound kappa values to reasonable range
                kappa_vals = clamp.(exp.(log_κ), 1e-6, 1e6)
                fullML = 0
                for i in 1:M
                    ML_i = get_ppost_mom(;Y = Y, X = X, i = i, sig2 = sig2, phi = phi_,
                        A0own = A0own, kappa_draw = kappa_vals, nu0 = nu0[i], S0 = S0[i], p = p, cons = cons)[:ML_i]
                
                    fullML += ML_i
                end
                fullML = clamp(fullML, -1e6, 1e6) # avoid issues with Inf
                return fullML
            end
            
            # OPTIMIZE
            # find optimal starting value
            for (idx, κ) in enumerate(proposals)
                proposal_ML[idx] = g(log.(fill(κ,2)))
            end
            proposal_ML[isinf.(proposal_ML)] .= -1e10 # avoid issues with Inf
            kappa_start = fill(proposals[argmax(proposal_ML)], 2)
        
            # Try BFGS with autodiff, fall back to NelderMead if it fails
            find_kappa = try
                g_grad! = (G, log_κ) -> ForwardDiff.gradient!(G, g, log_κ)
                maximize(g,
                    g_grad!,
                    log.(kappa_start),
                    BFGS(),
                    opts)
            catch e
                @warn "BFGS optimization failed, falling back to NelderMead" exception=e
                maximize(g,
                    log.(kappa_start),
                    NelderMead(),
                    opts)
            end
            # If BFGS produced invalid output, retry with NelderMead.
            if any(isnan, Optim.maximizer(find_kappa)) ||
               !Optim.converged(find_kappa) ||
               !isfinite(Optim.maximum(find_kappa))
                @warn "BFGS produced invalid output, falling back to NelderMead"
                find_kappa = maximize(g,
                    log.(kappa_start),
                    NelderMead(),
                    opts)
            end
            kappa_opt = clamp.(exp.(Optim.maximizer(find_kappa)), 1e-6, 1e6)
                    
            # save conditionally optimal kappa
            kappa_store[:,phi_ .==phi_grid] = kappa_opt

            # SAFE BAYES LOSS: ONLY IF PHI_GRID HAS MORE THAN ONE ELEMENT
            if length(phi_grid) > 1
                for t in 1:T-1
                # initialize matrices to store regression coeffs and VCV
                B = fill(NaN, K, M)
                B0 = LowerTriangular(fill(.0, M, M))
                B0 .= Diagonal(ones(M))
                Sigma_tilde = .1*I(M)
                
                # estimates for each equation
                for i in 1:M
                    pmom_t = get_ppost_mom(;Y=Y[1:t,:], X=X[1:t,:], i = i, sig2 = sig2, phi = phi_, kappa_draw = kappa_opt,
                                                A0own = A0own, nu0 = nu0[i], S0 = S0[i], p = p, cons = cons)

                    # GET POSTERIOR MOMENTS
                    B_M = pmom_t[:B_M] # mean of regression coefficients
                    B[:,i] = B_M[i:end]
                    B0[i,1:(i-1)] = B_M[1:(i-1)]
                    S = only(pmom_t[:S]) # scale matrix
                    nu = pmom_t[:nu] # degrees of freedom
                    Sigma_tilde[i,i] = S/(nu-1)
                end
                
                # bring into reduced form
                B0inv = B0\I # lower-triangular factor of Sigma
                A = B*(B0inv') # reduced-form VAR coeffs
                Sigma = forcePD(B0inv*Sigma_tilde*B0inv') # reduced-form error VCV

                # COMPUTE SAFE BAYES LOSS
                # define loss-function: resembling LPLS
                SBloss[phi_ .== phi_grid] .-= logpdf(MultivariateNormal(vec(X[t+1:t+1,:]*A), Sigma), Y[t+1,:])
                end # for t in 1:T-1
            end # if length(phi_grid) > 1
        end # for phi_ in phi_grid
        
        if length(phi_grid) > 1
            # SafeBayes tie-break: if multiple minima, choose the largest phi.
            min_loss = minimum(SBloss)
            tol = 1e-10
            min_idx = findall(x -> isapprox(x, min_loss; atol = tol, rtol = 0.0), SBloss)
            phi_slct = min_idx[argmax(phi_grid[min_idx])]
        else
            phi_slct = 1
        end
        phi = fill(phi_grid[phi_slct], M) # get optimal phi 
        # retrieve kappa corresponding to optimal phi
        kappa = repeat(kappa_store[:,phi_slct]', M, 1)
    else # PERFORM ML OPTIMIZATION AND SAFE BAYES SEPARATELY FOR EACH EQUATION
        # function to perform safebayes optimization for equation i
        function optim_eq(i)
            kappa_store = fill(NaN, 2, length(phi_grid)) # initialize kappa storage
            if length(phi_grid) > 1
                SBloss = zeros(length(phi_grid)) # initialize safe bayes loss storage
            end
            # perform kappa optimization and safe bayes loss computation for each phi in grid
            for phi_ in phi_grid
                flushprintln("Currently optimizing for phi=$phi_ in equation $i/$M")
                
                # OPTIMIZE 
                # optimize ML to select kappa using maximize
                # find optimal starting value
                proposals = exp.(collect(range(-10, 10, length=51)))
                proposal_ML = fill(NaN, length(proposals))
                for (idx, κ) in enumerate(proposals)
                    proposal_ML[idx] = get_ppost_mom(Y = Y, X = X, i = i, sig2 = sig2, phi = phi_,
                            A0own = A0own, kappa_draw = fill(κ,2), nu0 = nu0[i], S0 = S0[i], p = p, cons = cons)[:ML_i]
                end
                proposal_ML[isinf.(proposal_ML)] .= -1e10 # avoid issues with Inf
                kappa_start = fill(proposals[argmax(proposal_ML)], 2)
                
                # Define objective function for reuse
                obj_i = log_κ -> get_ppost_mom(Y = Y, X = X, i = i, sig2 = sig2, phi = phi_,
                        A0own = A0own, kappa_draw = clamp.(exp.(log_κ), 1e-6, 1e6), nu0 = nu0[i], S0 = S0[i], p = p, cons = cons)[:ML_i]
                
                # Try BFGS with autodiff, fall back to NelderMead if it fails
                find_kappa = try
                    obj_i_grad! = (G, log_κ) -> ForwardDiff.gradient!(G, obj_i, log_κ)
                    maximize(obj_i,
                        obj_i_grad!,
                        log.(kappa_start),
                        BFGS())
                catch e
                    @warn "BFGS optimization failed for eq $i, falling back to NelderMead" exception=e
                    maximize(obj_i,
                        log.(kappa_start),
                        NelderMead())
                end
                # If BFGS produced invalid output, retry with NelderMead.
                if any(isnan, Optim.maximizer(find_kappa)) ||
                   !Optim.converged(find_kappa) ||
                   !isfinite(Optim.maximum(find_kappa))
                    @warn "BFGS produced invalid output for eq $i, falling back to NelderMead"
                    find_kappa = maximize(obj_i,
                        log.(kappa_start),
                        NelderMead())
                end
                kappa_opt = clamp.(exp.(Optim.maximizer(find_kappa)), 1e-6, 1e6)
                
                # save condtionally optimal kappa 
                kappa_store[:,phi_ .==phi_grid] = kappa_opt
                
                # SAFE BAYES LOSS COMPUTATION: ONLY IF PHI_GRID HAS MORE THAN ONE ELEMENT
                if length(phi_grid) > 1
                    t = 1 # for coding purposes only
                    for t in 1:T-1
                        # GET POSTERIOR MOMENTS
                        pmom_t = get_ppost_mom(;Y=Y[1:t,:], X=X[1:t,:], i = i, sig2 = sig2, phi = phi_, kappa_draw = kappa_opt,
                                                    A0own = A0own, nu0 = nu0[i], S0 = S0[i], p = p, cons = cons)
                        B_M = pmom_t[:B_M] # mean of regression coefficients
                        B_V = pmom_t[:B_V] # variance of regression coefficients
                        S = pmom_t[:S] # scale matrix
                        nu = pmom_t[:nu] # degrees of freedom
                        
                        # COMPUTE SAFE BAYES LOSS
                        # define loss-function: resembling LPLS
                        X_i = hcat(-Y[t+1:t+1,1:(i-1)],X[t+1:t+1,:])
                        Yhat = vec(X_i*B_M)
                        # Exact NIG one-step posterior predictive under the power posterior:
                        # y* ~ Student-t with df 2nu, location x'B_M, scale^2 = (S/nu)*(1 + x'B_V x).
                        # Unlike the plug-in Normal, both channels (df and x'B_V x ∝ 1/phi) depend
                        # on phi, so the prequential score identifies phi. See notes/tpredictive_derivation.
                        xVx = only(X_i*B_V*X_i')
                        scT = sqrt((S[1,1]/nu)*(1 + xVx))
                        SBloss[phi_ .== phi_grid] .-= logpdf(TDist(2*nu), (Y[t+1,i] - only(Yhat))/scT) - log(scT)
                    end # end for t in 1:T-1
                end # end if length(phi_grid) > 1
            end # end for phi_ in phi_grid

            # select optimal phi for each equation
            if length(phi_grid) > 1
                # SafeBayes tie-break: if multiple minima, choose the largest phi.
                min_loss = minimum(SBloss)
                tol = 1e-10
                min_idx = findall(x -> isapprox(x, min_loss; atol = tol, rtol = 0.0), SBloss)
                phi_slct = min_idx[argmax(phi_grid[min_idx])]
            else
                phi_slct = 1
            end
            phi_save = phi_grid[phi_slct] # keep optimal phi
            kappa_save = kappa_store[:,phi_slct] # keep optimal kappa
            
            retDict = Dict(
                :phi => phi_save,
                :kappa => kappa_save
            )
            return retDict
        end # end function optim_eq(i)

        # RUN ALGORITHM
        if parall # parallelized version
            Threads.@threads for i in 1:M
                opt_i = optim_eq(i)
                phi[i] = opt_i[:phi]
                kappa[i,:] = opt_i[:kappa]
            end
        else # non-parallelized version
            for i in 1:M
                opt_i = optim_eq(i)
                phi[i] = opt_i[:phi]
                kappa[i,:] = opt_i[:kappa]
            end
        end
    end

    # INITIALIZE MODEL PARAMETERS IN RECURSIVE FORM
    B0_draw = LowerTriangular(fill(NaN, M, M))
    B0_draw .= Diagonal(ones(M))
    B_draw = fill(NaN, K, M)
    D_draw = ones(M)

    # INITIALIZE STORAGE OBJECTS
    A_store = fill(NaN, K, M, ndraw)
    Lik_store = fill(NaN, ndraw)
    Sigma_store = fill(NaN, M, M, ndraw)
    stable_store = fill(false, ndraw)
    Yhat_store = fill(NaN, T, M, ndraw)

    # RUN GIBBS SAMPLER
    irep = 1
    for irep in 1:ndraw
        # Draw VAR coeffs, error variance
        for i in 1:M
            post_mom = get_ppost_mom(Y = Y, X = X, i = i,
                            phi = phi[i], sig2 = sig2,
                            A0own = A0own, kappa_draw = kappa[i,:],
                            nu0 = nu0[i], S0 = S0[i],
                            p = p, cons = cons)
            
            # extract posterior moments
            B_M = post_mom[:B_M]
            B_V = post_mom[:B_V]
            S = only(post_mom[:S])
            nu = post_mom[:nu]
            
            # DRAW ERROR VARIANCE FROM IG DISTRIBUTION
            D_draw[i] = rand(InverseGamma(nu, S))
        
            # DRAW VAR COEFFS
            theta_i = B_M + (cholesky(B_V).L)*sqrt(D_draw[i])*randn(K+i-1)
            # update recursive form coeffs
            B0_draw[i,1:(i-1)] = theta_i[1:(i-1)]
            B_draw[:,i] = theta_i[i:(K+i-1)]
        end

        # BRING INTO REDUCED FORM
        B0inv = B0_draw\I
        A_draw = B_draw*(B0inv')
        
        # check stability
        Acm = get_companion(A = Matrix(A_draw[1:k,:]'), M = M, P = p)["Acm"]
        stable = maximum(abs.(eigvals(Acm))) < 1
        
        Sigma_draw = forcePD(B0inv*Diagonal(D_draw)*(B0inv'))
        
        Yhat = X*A_draw # fitted values
        
        # Loop through each time step
        Lik = zeros(T) # Initialize likelihood storage
        for t in 1:T
            # Compute log-density of multivariate normal
            Lik[t] = logpdf(MvNormal(Yhat[t,:], Sigma_draw), Y[t, :])
        end
        # SAVE DRAWS
        # Store the total log-likelihood for the current iteration
        Lik_store[irep] = sum(Lik)
        A_store[:,:,irep] = A_draw
        Sigma_store[:,:,irep] = Sigma_draw
        stable_store[irep] = stable
        Yhat_store[:,:,irep] = Yhat
        
        if irep%100 == 0
            flushprintln("Iteration $irep / $ndraw")
        end
    end

    # ---- POST-PROCESSING ----
    # EVALUATE CONVERGENCE
    if plotting
        plot(Lik_store)
    
        # EVALUATE MODEL FIT
        pquant = [.025, .5, .975]
        Yhat_post = mapslices(x -> quantile(x, pquant), Yhat_store; dims=(3,))
        
        x_polyg = [1:T; reverse(1:T)]
        for i in 1:M
            y_polyg = [Yhat_post[:,i,3];reverse(Yhat_post[:,i,1])]
            plot(Y[:,i], color = :grey, title = "Variable $i")
            plot!(Yhat_post[:,i,2], col = "red", linestyle = :dash)
            display(plot!(Shape(x_polyg,y_polyg),
                label="", color=:red, fillalpha=.2, lw=0, legend = false))
        end
    end
    
    retDict = Dict(
        :A_store => A_store,
        :kappa => kappa,
        :phi => phi,
        :Sigma_store => Sigma_store, 
        :stable_store => stable_store,
        :Yhat_store => Yhat_store
        )
    return retDict
end
