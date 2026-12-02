# estimate IRFs of robust and standard VARs to MP shock (using MAR instrument)
# author: Tobias Scheckel

# ---- LIBRARIES, SOURCE FILES, AUX FUNCTIONS ----
# LIBRARIES
using Random
using BayesTime
using CSV
using HDF5
using JLD2
using DataFrames
using NamedArrays
using Plots
using PrettyTables
using Random
using Distributions
using Statistics
using Printf
using Dates
import CairoMakie

# SOURCE FILE
include(pwd()*"/src/run_pBVAR.jl")

# global plotting switch:
# `true` -> display figures locally while running
# `false` -> run silently, but still save output files
# set PBVAR_PLOTTING=1 to display figures interactively (default: headless)
plotting = get(ENV, "PBVAR_PLOTTING", "0") == "1"

# output directory
dir_res = "03results_pBVAR_irf-mp-mar/"
mkpath(dir_res)

# AUX FUNCTIONS
function myshowall(x; io = stdout, limit = false)
    println(io, summary(x), ":")
    Base.print_matrix(IOContext(io, :limit => limit), x)
end   

function kde2d_product(x::AbstractVector, y::AbstractVector; nx::Int = 80, ny::Int = 80)
    n = length(x)
    @assert n == length(y) "x and y must have equal length"
    @assert n > 1 "Need at least two draws for contour plotting"

    sx = std(x)
    sy = std(y)
    hx = max(1.06 * sx * n^(-1 / 5), 1e-6)
    hy = max(1.06 * sy * n^(-1 / 5), 1e-6)

    xpad = 3.0 * hx
    ypad = 3.0 * hy
    xgrid = collect(range(minimum(x) - xpad, maximum(x) + xpad, length = nx))
    ygrid = collect(range(minimum(y) - ypad, maximum(y) + ypad, length = ny))

    Z = zeros(Float64, ny, nx)
    for i in eachindex(x)
        kx = pdf.(Normal(x[i], hx), xgrid)
        ky = pdf.(Normal(y[i], hy), ygrid)
        Z .+= ky * kx'
    end
    Z ./= n
    return xgrid, ygrid, Z
end

function kde1d_gauss(x::AbstractVector; ngrid::Int = 220)
    n = length(x)
    @assert n > 1 "Need at least two draws for marginal density plotting"

    sx = std(x)
    h = max(1.06 * sx * n^(-1 / 5), 1e-6)
    xpad = 3.0 * h
    xgrid = collect(range(minimum(x) - xpad, maximum(x) + xpad, length = ngrid))

    dens = zeros(Float64, ngrid)
    for i in eachindex(x)
        dens .+= pdf.(Normal(x[i], h), xgrid)
    end
    dens ./= n
    return xgrid, dens
end

function plot_joint3d_compare_makie(
    xdraw_pbvar::AbstractVector, ydraw_pbvar::AbstractVector,
    xdraw_bvar::AbstractVector, ydraw_bvar::AbstractVector;
    plength::String, q::Int, az::Float64, ev::Float64
    )
    alpha_contour = 1.0
    alpha_dots = 0.33

    fig = CairoMakie.Figure(size = (500, 400), figure_padding = (40, 40, 20, -100))
    ax = CairoMakie.Axis3(
        fig[1, 1],
        xlabel = "INDPRO",
        ylabel = "CPIAUCSL",
        zlabel = "density",
        xlabelsize = 24,
        ylabelsize = 24,
        zlabelsize = 24,
        xlabeloffset = 52,
        ylabeloffset = 52,
        zlabeloffset = 60,
        xticklabelsize = 17,
        yticklabelsize = 17,
        zticklabelsize = 17,
        xticklabelpad = 10,
        yticklabelpad = 10,
        zticklabelpad = 12,
        azimuth = az,
        elevation = ev,
        perspectiveness = 0.85,
        protrusions = (40, 40, 25, 10),
        viewmode = :fitzoom,
        aspect = (1, 1, 0.7)
    )

    zfloor = 0.0
    model_specs = [
        (xdraw_pbvar, ydraw_pbvar, :dodgerblue3, "pBVAR"),
        (xdraw_bvar, ydraw_bvar, :firebrick3, "BVAR")
    ]

    zmax = 0.0
    x_min, x_max = Inf, -Inf
    y_min, y_max = Inf, -Inf
    plot_data = []
    for (xdraw, ydraw, col, lbl) in model_specs
        xgrid, ygrid, zgrid = kde2d_product(xdraw, ydraw, nx = 80, ny = 80)
        xgrid_m, xdens = kde1d_gauss(xdraw)
        ygrid_m, ydens = kde1d_gauss(ydraw)
        push!(plot_data, (xgrid, ygrid, zgrid, xgrid_m, xdens, ygrid_m, ydens, xdraw, ydraw, col, lbl))

        x_min = min(x_min, minimum(xgrid))
        x_max = max(x_max, maximum(xgrid))
        y_min = min(y_min, minimum(ygrid))
        y_max = max(y_max, maximum(ygrid))
        zmax = max(zmax, maximum(zgrid))
    end

    xspan = max(x_max - x_min, 1e-6)
    yspan = max(y_max - y_min, 1e-6)
    xwall = x_min - 0.12 * xspan
    yback = y_min - 0.12 * yspan
    ywall = y_max + 0.12 * yspan
    CairoMakie.limits!(ax, (xwall, x_max), (yback, ywall), (0.0, 1.05 * zmax))

    for (xgrid, ygrid, zgrid, xgrid_m, xdens, ygrid_m, ydens, xdraw, ydraw, col, lbl) in plot_data
        xdens_scaled = xdens ./ maximum(xdens) .* (0.95 * zmax)
        ydens_scaled = ydens ./ maximum(ydens) .* (0.95 * zmax)

        CairoMakie.scatter!(ax, xdraw, ydraw,
            fill(zfloor, length(xdraw)); markersize = 2,
            color = (col, alpha_dots))
        CairoMakie.contour!(
            ax, xgrid, ygrid, zgrid;
            levels = 8,
            color = (col, alpha_contour),
            linewidth = 1,
            transformation = (:xy, 0.0),
            label = lbl
        )
        CairoMakie.scatter!(ax, [median(xdraw)], [median(ydraw)], [0.01 * zmax]; marker = :xcross, markersize = 13, color = (col, alpha_dots))

        CairoMakie.lines!(ax, xgrid_m, fill(yback, length(xgrid_m)), xdens_scaled; color = col, linewidth = 4)
        CairoMakie.lines!(ax, fill(xwall, length(ygrid_m)), ygrid_m, ydens_scaled; color = col, linewidth = 4)
    end

    return fig
end

# ---- DATA ----
# LOAD DATA
Random.seed!(5020)

# load macro data from original paper
instr_use = "MPI_FF4"
data_raw = CSV.read("02inputs/data_use/data_irf-mp-mar.csv", DataFrame)

varNames = ["INDPRO"; "CPIAUCSL"; "GS1"]
data = Matrix(data_raw[:,varNames])
# varNames = names(data_raw)[2:end-1]

M = size(data, 2) # number of variables

# STANDARDIZE DATA
standardize = true
if standardize
    Y_m = mean(data, dims = 1)
    Y_sd = std(data, dims = 1)
    data = (data .- Y_m) ./ Y_sd
end

for i in 1:M
    plot(data[:,i], title = varNames[i])
    if plotting
        display(plot!())
    end
end

# ---- ESTIMATION ----
# ESTIMATE MODELS
# set up Gibbs sampler
ndraw = 5000

# SET UP MODEL & SAMPLER
NHOR = 24 # number of IRF horizons
Q = 120 # for FEVD

Pshort = 12 #lags
Plong = NHOR
cons = false #intercept
A0own = fill(1.0, M)

phi_grid = collect(.05:.05:1)
parall = false

# initialize dictionary to store results
resDict = Dict()

# COARSENED - SHORT LAG
resDict["pBVAR_short"]= Dict()
resDict["pBVAR_short"]["results"] = run_pBVAR(
    data_train = data, phi_grid = phi_grid, common_param = false,
    p = Pshort, cons = cons, ndraw = ndraw, A0own = A0own,
    parall = parall, plotting = plotting
)
resDict["pBVAR_short"]["P"] = Pshort

# COARSENED - LONG LAG
resDict["pBVAR_long"]= Dict() 
resDict["pBVAR_long"]["results"] = run_pBVAR(
    data_train = data, phi_grid = phi_grid, common_param = false,
    p = Plong, cons = cons, ndraw = ndraw, A0own = A0own,
    parall = parall, plotting = plotting
)
resDict["pBVAR_long"]["P"] = Plong

# STANDARD - SHORT LAG
resDict["BVAR_short"] = Dict()
resDict["BVAR_short"]["results"] = run_pBVAR(
    data_train = data, phi_grid = [1.0], common_param = false,
    p = Pshort, cons = cons, ndraw = ndraw, A0own = A0own,
    parall = parall, plotting = plotting
)
resDict["BVAR_short"]["P"] = Pshort

# STANDARD - LONG LAG
resDict["BVAR_long"]= Dict() 
resDict["BVAR_long"]["results"] = run_pBVAR(
    data_train = data, phi_grid = [1.0], common_param = false,
    p = Plong, cons = cons, ndraw = ndraw, A0own = A0own,
    parall = parall, plotting = plotting
)
resDict["BVAR_long"]["P"] = Plong

approaches = ["pBVAR_short"; "pBVAR_long"; "BVAR_short"; "BVAR_long"]
time = String.(data_raw.date)

Tool_store = NamedArray(
    fill(NaN, Q+1, M, ndraw, length(approaches), 2),
    (string.(0:Q), varNames, string.(1:ndraw), approaches, ["IRF", "FEVD"]),
    ("horizon", "variable", "draw", "approach", "SVAR Tool")
)
HD = NamedArray(
    fill(NaN, length(time), M, ndraw, 2, length(approaches)),
    (time, varNames, string.(1:ndraw), ["Y", "MP_contrib"] ,approaches),
    ("time", "variable", "draw", "Y", "approach")
)
# data for comparison of hist decomp: in original scale but demeaned:
HD[:,:,:,"Y",:] .= data .* Y_sd
        
kappa_store = NamedArray(
    fill(NaN, M, 2, length(approaches)),
    (varNames, ["kappa1", "kappa2"], approaches),
    ("variable", "param", "approach")
)
phi_store = NamedArray(
    fill(NaN, M, length(approaches)),
    (varNames, approaches),
    ("variable", "approach")
)

# normalize shock to one unit of interest rate
shock_id = findall(!iszero, (varNames .== "GS1"))

appr = "pBVAR_short" # for debugging only
for appr in approaches
    println("Computing IRFs for approach: $appr")
    # ---- COMPUTE IRFs ----
    A_store = resDict[appr]["results"][:A_store]
    Sigma_store = resDict[appr]["results"][:Sigma_store]
    Yhat_store = resDict[appr]["results"][:Yhat_store]
    P = resDict[appr]["P"]

    irep = 1
    for irep in 1:ndraw
        if irep%1000 == 0
            println("Currently producing IRF $irep/$ndraw")
        end
        A_draw = A_store[:,:,irep]
        Sigma_draw = Sigma_store[:,:,irep]
        
        # RESCALE PARAMETERS TO ORIGINAL DATA SCALE
        for p in 1:P
            Abar = diagm(vec(Y_sd))*(A_draw[M*(p-1)+1:M*p, :])'diagm(1.0 ./ vec(Y_sd))
            A_draw[M*(p-1)+1:M*p, :] = Abar'
        end
        Sigma_draw = diagm(vec(Y_sd)) * Sigma_draw * diagm(vec(Y_sd))
        
        SigmaInv_draw = Sigma_draw\I

        # shock identified via external instrument (MAR):
        U = (data[P+1:end,:] - Yhat_store[:,:,irep]) .* Y_sd
        instr = Matrix(data_raw[P+1:end,[instr_use]])
        b = vec(((instr'instr)\I)*instr'U)
        # normalize to .25
        shock_norm = .25*b / only(b[shock_id])
        
        # obtain IRF
        IRF = get_IRF(A = Matrix(A_draw'), shock = shock_norm, P = P, NHOR = Q)
        Tool_store[:,:,irep,appr,"IRF"] = IRF

        # ---- COMPUTE PARTIAL FEVD ----
        FEVD = fill(NaN, Q, M) # initialize
        Psi = VAR_to_MA(A_draw', M, P, Q) # get MA coefficients

        # rescale to original data scale
        shock_var = 1.0 / only(shock_norm'*(Sigma_draw \ shock_norm))

        for i in 1:M
            e_i = I(M)[:,i]
            for q in 1:Q 
                num = shock_var * sum(IRF[1:q, i].^2)
                denom = .0
                for l in 0:(q-1)
                    denom += e_i'Psi[:,(l)*M+1:(l+1)*M]*Sigma_draw*Psi[:,(l)*M+1:(l+1)*M]'e_i
                end
                FEVD[q, i] = num/denom
            end
        end
        Tool_store[2:end,:,irep,appr,"FEVD"] = FEVD

        # Historical decomposition
        w_MP = U*SigmaInv_draw*b / (b' * SigmaInv_draw * b) # structural shock series
        
        t = 1; q = 0 # for de-bugging only
        for t in 1:size(U, 1)
            tt = t + P
            HD[tt,:,irep,"MP_contrib",appr] .= 0.0
            for q in 0:Q
                # compute contribution of shock from truncated MA representation
                if t > q
                    HD[tt,:,irep,"MP_contrib",appr] += Psi[:,q*M+1:(q+1)*M] * b * w_MP[t-q]
                else
                    break
                end
            end
        end
    end

    # SAVE HYPER PARAMETERS
    kappa_store[:,:,appr] = resDict[appr]["results"][:kappa]
    phi_store[:,appr] = resDict[appr]["results"][:phi]
end

jldsave(
    dir_res*"outputs.jld2";
    Tool_store = Tool_store,
    HD = HD,
    kappa_store = kappa_store,
    phi_store = phi_store,
    time = time,
    varNames = collect(varNames),
    approaches = collect(approaches),
    ndraw = ndraw,
    NHOR = NHOR,
    Q = Q,
    Pshort = Pshort,
    Plong = Plong,
    instr_use = instr_use
)

println("Saved estimation outputs to $(dir_res)outputs.jld2")
