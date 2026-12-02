function plot_joint3d_compare_makie(
    xdraw_pbvar::AbstractVector, ydraw_pbvar::AbstractVector,
    xdraw_bvar::AbstractVector, ydraw_bvar::AbstractVector;
    plength::String, q::Int, az::Float64, ev::Float64
    )
    # Visual defaults used across both model layers.
    alpha_contour = 1.0
    alpha_dots = 0.1
    grid_lw = 1

    # Set up a single 3D axis that overlays:
    # 1. the joint posterior density in the x-y plane,
    # 2. the raw posterior draws on the floor of the cube, and
    # 3. the two 1D marginals on the cube walls.
    #
    # The camera angles are passed in so the calling script can tune the view for
    # a particular figure layout while keeping the plotting logic centralized here.
    fig = CairoMakie.Figure(size = (500, 400), figure_padding = (40, 40, 20, -100))
    ax = CairoMakie.Axis3(
        fig[1, 1],
        xlabel = "INDPRO",
        ylabel = "CPIAUCSL",
        zlabel = "density",
        xlabelsize = 24,
        ylabelsize = 24,
        zlabelsize = 24,
        xlabeloffset = 40,
        ylabeloffset = 40,
        zlabeloffset = 40,
        xticklabelsize = 14,
        yticklabelsize = 14,
        zticklabelsize = 14,
        xticklabelpad = 8,
        yticklabelpad = 8,
        zticklabelpad = 8,
        azimuth = az,
        elevation = ev,
        perspectiveness = .7,
        protrusions = (40, 40, 25, 10),
        viewmode = :fitzoom,
        aspect = (1, 1, 1)
    )

    zfloor = 0.0
    # Each tuple stores everything needed to draw one model in a consistent style.
    model_specs = [
        (xdraw_pbvar, ydraw_pbvar, PBVAR_COLOR, PBVAR_LINESTYLE, "pBVAR"),
        (xdraw_bvar, ydraw_bvar, BVAR_COLOR, BVAR_LINESTYLE, "BVAR")
    ]

    # Build all density objects up front so:
    # 1. both models share the same axis limits,
    # 2. contour heights are comparable across models, and
    # 3. the wall projections can be scaled against a common maximum density.
    zmax = 0.0
    x_min, x_max = Inf, -Inf
    y_min, y_max = Inf, -Inf
    plot_data = []
    for (xdraw, ydraw, col, lstyle, lbl) in model_specs
        # Estimate the smooth joint density on a regular grid and the two marginal
        # densities needed for the wall projections.
        xgrid, ygrid, zgrid = kde2d_product(xdraw, ydraw, nx = 80, ny = 80)
        xgrid_m, xdens = kde1d_gauss(xdraw)
        ygrid_m, ydens = kde1d_gauss(ydraw)
        push!(plot_data, (xgrid, ygrid, zgrid, xgrid_m, xdens, ygrid_m, ydens, xdraw, ydraw, col, lstyle, lbl))

        # Track global bounds rather than model-specific bounds so the pBVAR and
        # BVAR layers remain directly comparable in one common coordinate system.
        x_min = min(x_min, -.1, minimum(xgrid))
        x_max = max(x_max, .1, maximum(xgrid))
        y_min = min(y_min, -.1, minimum(ygrid))
        y_max = max(y_max, .1, maximum(ygrid))
        zmax = max(zmax, maximum(zgrid))
    end

    # Reserve room on the left and back walls for the 1D marginals by extending
    # the visible cube slightly beyond the actual support of the joint density.
    # The small lower bound on the span avoids degenerate limits if draws are
    # nearly constant.
    xspan = max(x_max - x_min, 1e-6)
    yspan = max(y_max - y_min, 1e-6)
    xwall = x_min - 0.12 * xspan
    yback = y_min - 0.12 * yspan
    ywall = y_max + 0.12 * yspan
    CairoMakie.limits!(ax, (xwall, x_max), (yback, ywall), (0.0, 1.05 * zmax))

    # Place ticks using the actual data support rather than the padded plotting
    # limits so the axes label the economically relevant range, not the extra
    # wall space used for decoration.
    xtick_vals = CairoMakie.Makie.get_tickvalues(CairoMakie.Makie.WilkinsonTicks(4), x_min, x_max)
    ytick_vals = CairoMakie.Makie.get_tickvalues(CairoMakie.Makie.WilkinsonTicks(4), y_min, y_max)
    ztick_vals = CairoMakie.Makie.get_tickvalues(CairoMakie.Makie.WilkinsonTicks(5), 0.0, 1.05 * zmax)
    ax.xticks = xtick_vals
    ax.yticks = ytick_vals
    ax.zticks = ztick_vals
    ax.xtickformat = "{:.2f}"
    ax.ytickformat = "{:.2f}"

    # Draw a dotted reference grid on the floor plane to make the contour
    # positions easier to read in perspective view.
    for xtick in xtick_vals
        CairoMakie.lines!(ax, [xtick, xtick], [yback, ywall], [zfloor, zfloor];
            color = (:grey40, 0.66), linestyle = :dot, linewidth = grid_lw)
    end
    for ytick in ytick_vals
        CairoMakie.lines!(ax, [xwall, x_max], [ytick, ytick], [zfloor, zfloor];
            color = (:grey40, 0.66), linestyle = :dot, linewidth = grid_lw)
    end
    # zero lines
    CairoMakie.lines!(ax, [xwall, x_max], [0.0, 0.0], [zfloor, zfloor];
        color = (:black, 1.0), linestyle = :solid, linewidth = 2.0)
    CairoMakie.lines!(ax, [0.0, 0.0], [yback, ywall], [zfloor, zfloor];
        color = (:black, 1.0), linestyle = :solid, linewidth = 2.0)

    for (xgrid, ygrid, zgrid, xgrid_m, xdens, ygrid_m, ydens, xdraw, ydraw, col, lstyle, lbl) in plot_data
        # The marginal densities are normalized to the global joint-density height
        # so they are visually comparable across models and fit inside the same
        # vertical range as the contour plot.
        xdens_scaled = xdens ./ maximum(xdens) .* (0.95 * zmax)
        ydens_scaled = ydens ./ maximum(ydens) .* (0.95 * zmax)

        # Plot raw posterior draws directly on the floor plane. This preserves the
        # sample cloud while keeping the density estimate itself visually separate.
        CairoMakie.scatter!(ax, xdraw, ydraw,
            fill(zfloor, length(xdraw)); markersize = 2,
            color = (col, alpha_dots))
        # Plot contour lines of the smoothed joint density and pin them to z = 0,
        # so the viewer reads them as a topographic map of the bivariate posterior.
        CairoMakie.contour!(
            ax, xgrid, ygrid, zgrid;
            levels = 8,
            color = (col, alpha_contour),
            linewidth = 1,
            linestyle = :solid,
            transformation = (:xy, 0.0),
            label = lbl
        )
        # Mark the coordinate-wise posterior medians with a cross. Lifting the
        # marker slightly above the floor prevents it from being hidden by the
        # contour layer.
        CairoMakie.scatter!(ax, [median(xdraw)], [median(ydraw)], [0.01 * zmax]; marker = :xcross, markersize = 13, color = (col, alpha_dots))

        # Project the x marginal onto the back wall and the y marginal onto the
        # left wall. This makes the figure behave like a compact joint-plus-
        # marginals display while still keeping everything inside one 3D axis.
        CairoMakie.lines!(ax, xgrid_m, fill(yback, length(xgrid_m)), xdens_scaled; color = col, linestyle = lstyle, linewidth = 4)
        CairoMakie.lines!(ax, fill(xwall, length(ygrid_m)), ygrid_m, ydens_scaled; color = col, linestyle = lstyle, linewidth = 4)
    end

    return fig
end
