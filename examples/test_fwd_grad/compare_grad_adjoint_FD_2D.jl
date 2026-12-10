
#=
Compare the gradient of the misfit function computed with the (discrete) adjoint
method implemented in EikonalSolvers with a brute-force finite-difference (FD)
gradient, obtained by perturbing one parameter at a time and re-running the
forward problem.

Small 2D Cartesian example: gradient w.r.t. the velocity (every grid cell) and
w.r.t. the source position, without and with grid refinement around the source.

Two source positions are used:
 1. a generic position: adjoint and FD gradients agree to many digits;
 2. a position exactly halfway between two grid nodes along x. There the misfit is
    continuously differentiable, but its second derivative is discontinuous (the
    weight of the 2nd-order stencils straddling the source saturates exactly at
    the traveltime tie produced by the symmetry). The adjoint gradient is still the
    exact derivative, but FD estimates (w.r.t. both velocity and source position)
    converge to it only linearly with the step, as shown by the convergence table
    printed for that case.

The velocity gradients (adjoint, FD and their difference) are plotted as heatmaps
and the figure is saved to `compare_grad_adjoint_FD_2D.png`.

Run with, e.g.,
   julia --project=. examples/test_fwd_grad/compare_grad_adjoint_FD_2D.jl
=#

using EikonalSolvers
using Printf
using GLMakie

#################################################

"""
 4th-order central finite-difference derivative at 0 of the scalar function `f` of one
  variable, with step `h`. A 4th-order scheme allows a relatively large step, so that
  round-off errors (the misfit is a sum of many squared residuals) remain small.
"""
fd4(f, h) = (8.0 * (f(h) - f(-h)) - (f(2h) - f(-2h))) / (12.0 * h)


function compare_grad_adjoint_FD_2D()

    ## grid
    hgrid = 20.0
    grd = Grid2DCart(hgrid=hgrid, cooinit=(0.0,0.0), grsize=(30,20))
    nx,ny = grd.grsize

    ## receivers, at the top and at the bottom of the model
    nrec = 6
    coordrec = [[hgrid.*LinRange(2.3,nx-3.4,nrec)  hgrid.*2.6.*ones(nrec);
                 hgrid.*LinRange(3.1,nx-2.7,nrec)  hgrid.*(ny-3.3).*ones(nrec)]]

    ## "true" velocity model, used to compute the observed data
    veltrue = [2500.0 + 23.6*j + 40.0*sin(i/4) for i=1:nx, j=1:ny]
    ## current model, where the gradient is computed
    vel0    = [2200.0 + 32.5*j for i=1:nx, j=1:ny]

    ## true source position
    srctrue = [hgrid*14.37  hgrid*9.81]
    ## current source positions where the gradient is computed
    sources = [("generic source position",          [hgrid*13.27  hgrid*8.62]),
               ("source halfway between nodes in x", [hgrid*13.5   hgrid*8.62])]

    ## FD steps
    dhvel = 0.1    # [m/s]
    dhsrc = 0.001  # [m]

    ## results for plotting
    results = []

    for (srclabel,srccur) in sources, refinesrc in [false,true]

        println("\n=====================================================================")
        println(" $srclabel $srccur, refinement around the source: $refinesrc")
        println("=====================================================================")
        extraparams = ExtraParams(refinearoundsrc=refinesrc, radiussmoothgradsrc=0)

        ## observed data (no noise) and their standard deviation
        dobs = eiktraveltime(veltrue,grd,srctrue,coordrec,extraparams=extraparams)
        stdobs = [0.001.*ones(size(dobs[1]))]

        ## misfit as a function of velocity model and source position
        misfit(vel,src) = eikttimemisfit(vel,grd,src,coordrec,dobs,stdobs;
                                         extraparams=extraparams)

        ## gradient with the adjoint method
        gradvel,gradsrc,misf = eikgradient(vel0,grd,srccur,coordrec,dobs,stdobs,
                                           :gradvelandsrcloc,extraparams=extraparams)
        @printf("Misfit: %.6e\n", misf)

        ##-------------------------------------------------
        ## velocity: perturb one cell at a time
        gradvel_FD = similar(gradvel)
        for j=1:ny, i=1:nx
            function misfvel(δ)
                velp = copy(vel0)
                velp[i,j] += δ
                return misfit(velp,srccur)
            end
            gradvel_FD[i,j] = fd4(misfvel, dhvel)
        end

        push!(results, (title = (srccur[1] == hgrid*13.5 ? "src halfway" : "generic src") *
                                ", refin. $refinesrc",
                        src = srccur, gradvel = gradvel, gradvel_FD = gradvel_FD))

        errvel = abs.(gradvel .- gradvel_FD)
        imax = argmax(errvel)
        ibig = argmax(abs.(gradvel))
        println("\nGradient w.r.t. velocity ($(nx*ny) cells, FD step $dhvel m/s):")
        @printf("  max |adjoint - FD| / max |adjoint| = %.2e   (worst cell %s)\n",
                errvel[imax]/abs(gradvel[ibig]), string(Tuple(imax)))
        @printf("  cell with largest gradient %s: adjoint = %+.10e\n", string(Tuple(ibig)), gradvel[ibig])
        @printf("  %s                     FD = %+.10e\n", " "^length(string(Tuple(ibig))), gradvel_FD[ibig])

        ##-------------------------------------------------
        ## source position: perturb one coordinate at a time
        println("\nGradient w.r.t. source position (FD step $dhsrc m):")
        for d=1:2
            misfsrc(δ) = (srcp = copy(srccur); srcp[d] += δ; misfit(vel0,srcp))
            gFD = fd4(misfsrc, dhsrc)
            @printf("  %s: adjoint = %+.10e, FD = %+.10e, relative difference = %.2e\n",
                    d==1 ? "x" : "y", gradsrc[d], gFD, abs(gradsrc[d]-gFD)/abs(gFD))
        end

        ## for the source halfway between nodes, show the (linear) convergence of the
        ##  FD estimate to the adjoint gradient along x
        if srccur[1] == hgrid*13.5
            println("\n  Convergence of FD along x (source halfway between nodes):")
            for h in (1e-2, 1e-3, 1e-4, 1e-5)
                misfsrcx(δ) = (srcp = copy(srccur); srcp[1] += δ; misfit(vel0,srcp))
                gFD = fd4(misfsrcx, h)
                @printf("    step %.0e m: relative difference = %.2e\n", h, abs(gradsrc[1]-gFD)/abs(gFD))
            end
        end
    end
    println()

    plotgradients(grd, coordrec, results)
    return
end

#################################################

"""
 Plot, for each case (columns), the velocity gradient computed with the adjoint method,
  the one computed with finite differences and their difference (rows).
"""
function plotgradients(grd, coordrec, results)

    fig = Figure(size=(380*length(results), 900))
    rowlabels = ["adjoint", "FD", "adjoint - FD"]

    for (col,res) in enumerate(results)
        vars = (res.gradvel, res.gradvel_FD, res.gradvel .- res.gradvel_FD)
        for row=1:3
            ax = Axis(fig[row,col][1,1], title="$(res.title)\n$(rowlabels[row])",
                      xlabel="x [m]", ylabel="y [m]", aspect=DataAspect())
            vmax = maximum(abs.(vars[row]))
            hm = heatmap!(ax, grd.x, grd.y, vars[row], colormap=:seismic,
                          colorrange=(-vmax,vmax))
            Colorbar(fig[row,col][1,2], hm)
            ax.yreversed = true
            scatter!(ax, res.src[1], res.src[2], marker=:cross, color=:orange,
                     markersize=18, label="source")
            scatter!(ax, coordrec[1][:,1], coordrec[1][:,2], marker=:dtriangle,
                     color=:orange, markersize=14, label="receivers")
        end
    end

    save("compare_grad_adjoint_FD_2D.png", fig)
    display(fig)
    return fig
end

#################################################

compare_grad_adjoint_FD_2D()
