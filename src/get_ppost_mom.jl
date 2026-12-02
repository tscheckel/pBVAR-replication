# function to compute prior/posterior moments and evaluate marginal data
# likelihood of a Bayesian Vector Autoregressive Model using the 
# asymmetric conjugate prior put forward in Chan (2022)

# INPUTS:
# TO BE ADDED

# ---- LIBRARIES, SOURCE FILES AND AUXILIARY FUNCTIONS ----
# LIBRARIES
using BayesTime

# SOURCE FILES 
# none

# AUXILIARY FUNCTIONS

function get_ppost_mom(;
    Y::Matrix, X::Matrix, i::Int, sig2::Vector{Float64},
    phi::Float64,
    A0own::Vector{Float64}, kappa_draw::Vector, 
    nu0::Float64, S0::Float64,
    p::Int64, cons::Bool 
    )
    
    # set data matrices 
    Y_i = Y[:,i:i]
    X_i = hcat(-Y[:,1:(i-1)],X)
    
    # get dimensions
    T, K = size(X)
    M = size(Y, 2)

    # set prior moments for eq i (use eltype to support dual numbers)
    T_elem = eltype(kappa_draw)
    B_V0 = fill(T_elem(100.0), K+(i-1))
    B_M0 = zeros(T_elem, K+(i-1))
    B_V0[1:(i-1)] = 1 ./sig2[1:(i-1)] # prior variance on contemp coeffs
    # if cons
    #     B_V0[i-1+K] = 100 # prior variance on intercept
    # end

    for plag in 1:p
        for j in 1:M
            # set prior mean
            if plag == 1 && j == i
                B_M0[i-1+i] = A0own[i] # prior mean on own first lag
            end
            # set prior variances
            # own lags
            if i == j 
                B_V0[(i-1)+(plag-1)*M+i] = kappa_draw[1]/(plag^2*sig2[i]) # prior variance for own lags
            end
            # other lags
            if i != j 
                B_V0[(i-1)+(plag-1)*M+j] = kappa_draw[2]/(plag^2*sig2[j]) # prior variance for other lags
            end 
        end
    end
    # offset prior variance
    B_V0 = clamp.(B_V0, 1e-6, 1e6)
    # prior precision
    B_P0 = Diagonal(1 ./B_V0)
    # posterior precision
    B_P = forcePD(B_P0 + phi*(X_i')*X_i)
    # posterior variance
    B_V = forcePD(B_P\I)

    if all(B_M0 .== 0)
        B_M = B_V*(phi*(X_i')*Y_i)
    else
        B_M = B_V*(B_P0*B_M0 + phi*(X_i')*Y_i)
    end
    # Posterior scale by COMPLETION OF SQUARES rather than the algebraically
    # equivalent difference form S0 + (phi*Y'Y + B_M0'B_P0*B_M0 - B_M'B_P*B_M)/2.
    # The two agree exactly in exact arithmetic, but the difference form cancels
    # catastrophically whenever the sample is short relative to K: the SafeBayes
    # prequential loop calls this with Y[1:t,:] for t = 1, 2, ..., where the fit
    # interpolates the data and the two quadratic forms are nearly equal. That
    # drove S slightly NEGATIVE, which crashed the optimizer in three ways --
    # sqrt of a negative at run_pBVAR.jl:292, and, because S is 1x1 so log(S)
    # below is the MATRIX logarithm and returns a complex result for a negative
    # argument, a complex ML_i surfacing as InexactError/isless(::ComplexF64, ...).
    # Both terms below are sums of squares, so S >= S0 > 0 holds numerically too.
    resid = Y_i .- X_i*B_M
    dB    = B_M .- B_M0
    S     = S0 .+ (phi*(resid')*resid .+ (dB')*B_P0*dB)/2
    nu = nu0 + phi*T/2

    B_V0_ldet = log(prod(B_V0)) # prod(B.V0) is faster than det(diag(B.V0))
    B_P_ldet = 2*sum(log.(diag(cholesky(B_P).U))) # see last paragraph of section 2 Chan (2022)

    termA = -(phi*T)/2*log(2*pi)
    termB = (-1/2)*(B_V0_ldet+B_P_ldet)
    # log.(S), not log(S): S is 1x1, so the unbroadcast call is the MATRIX
    # logarithm -- needlessly routed through an eigendecomposition, fragile under
    # the dual numbers BFGS pushes through here, and, for a negative argument,
    # silently complex rather than an error. Elementwise fails loudly instead.
    termC = loggamma(nu) + nu0*log(S0) - loggamma(nu0) .- nu*log.(S)

    ML_i = termA + termB + termC[1,1]

    # store outputs in dictionary
    retdict = Dict(
        :B_M => B_M,
        :B_P => B_P,
        :B_V => B_V,
        :S => S,
        :nu => nu,
        :ML_i => ML_i
    )
end
