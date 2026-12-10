########################################################

@inline function interpolate_receiver(ttime::Array{Float64,2},grd::G,xypt::AbstractVector{Float64}) where {G<:AbstractGridEik2D}
    return bilinear_interp(ttime,grd,xypt)
end

########################################################

@inline _gridspac2D(grd::Grid2DCart)   = (grd.hgrid, grd.hgrid)
@inline _gridspac2D(grd::Grid2DSphere) = (grd.Δr, grd.Δθ)

"""
$(TYPEDSIGNATURES)

Bilinear interpolation.
"""
@inline function bilinear_interp(f::AbstractArray{Float64,2},grd::G,
                                 xyzpt::AbstractVector{Float64};
                                 outputcoeff::Bool=false) where {G<:AbstractGridEik2D}

    @inbounds xreq,yreq = xyzpt[1],xyzpt[2]
    dx,dy = _gridspac2D(grd)
    xinit,yinit = grd.cooinit

    nx,ny = size(f)
    xh = (xreq-xinit)/dx
    yh = (yreq-yinit)/dy
    i = floor(Int64,xh+1)
    j = floor(Int64,yh+1)

    if i==nx
        i = i-1
    elseif i>nx
        i = i-2
    end
    if j==ny
        j = j-1
    elseif j>ny
        j = j-2
    end

    xd = xh-(i-1)
    yd = yh-(j-1)

    @inbounds begin
        f00 = f[i,j]
        f10 = f[i+1,j]
        f01 = f[i,j+1]
        f11 = f[i+1,j+1]
    end

    if outputcoeff
        coeff = @SVector[(1.0-xd)*(1.0-yd),
                         (1.0-yd)*xd,
                         (1.0-xd)*yd,
                         xd*yd]
        fcorn = @SVector[f00, f10, f01, f11]
        ijs = @SMatrix[i   j;
                       i+1 j;
                       i   j+1;
                       i+1 j+1]
        return coeff,fcorn,ijs
    else
        return f00*(1.0-xd)*(1.0-yd) + f10*(1.0-yd)*xd + f01*(1.0-xd)*yd + f11*xd*yd
    end
end

##########################################################################

@inline _local_dh2D(grd::Grid2DCart, i::Int64)   = SVector(grd.hgrid, grd.hgrid)
@inline _local_dh2D(grd::Grid2DSphere, i::Int64) = @inbounds SVector(grd.Δr, grd.r[i]*deg2rad(grd.Δθ))

@inline function calcttpt_2ndord_2D(fmmvars::FMMVars2D,vel::Array{Float64,2},
                                    grd::G,i::Int64,j::Int64) where {G<:AbstractGridEik2D}
    ## A stencil along an axis straddles the source (upwind points on opposite sides
    ##  of it, see `stencilstraddlessrc`) only for nodes two cells away from the source
    ##  cell along that axis. For all other nodes use the version of the stencil
    ##  compiled without the straddle-related code (identical results, faster).
    @inbounds ξ1 = fmmvars.srcidxpos[1]
    csrc1 = unsafe_trunc(Int64, ξ1)
    onl1 = Float64(csrc1) == ξ1
    @inbounds ξ2 = fmmvars.srcidxpos[2]
    csrc2 = unsafe_trunc(Int64, ξ2)
    onl2 = Float64(csrc2) == ξ2
    maystraddle = (!onl1 && (i == csrc1-1 || i == csrc1+2)) ||
        (!onl2 && (j == csrc2-1 || j == csrc2+2))
    if maystraddle
        return _calcttpt_2ndord_2D(fmmvars, vel, grd, i,j, Val(true))
    else
        return _calcttpt_2ndord_2D(fmmvars, vel, grd, i,j, Val(false))
    end
end

@inline function _calcttpt_2ndord_2D(fmmvars::FMMVars2D,vel::Array{Float64,2},
                                    grd::G,i::Int64,j::Int64,
                                    ::Val{CHKSTR}) where {G<:AbstractGridEik2D,CHKSTR}
    n1,n2 = grd.grsize
    Δh = _local_dh2D(grd, i)
    invΔh = 1.0 ./ Δh
    @inbounds slowcurpt = 1.0/vel[i,j]
    @inbounds velcurpt = vel[i,j]

    status = fmmvars.status
    ttime  = fmmvars.ttime
    ## source position in grid-index coordinates
    @inbounds ξsrc1 = fmmvars.srcidxpos[1]
    @inbounds ξsrc2 = fmmvars.srcidxpos[2]
    ## grid cell containing the source and whether the source lies on a grid line,
    ##  for the (integer) test of stencils straddling the source (`stencilstraddlessrc`)
    csrc1 = unsafe_trunc(Int64, ξsrc1)
    onl1 = Float64(csrc1) == ξsrc1
    csrc2 = unsafe_trunc(Int64, ξsrc2)
    onl2 = Float64(csrc2) == ξsrc2

    alpha = 0.0
    beta  = 0.0
    gamma = - slowcurpt^2
    HUGE = typemax(Float64)
    cd1 = Int8(0)
    cd2 = Int8(0)
    ca1 = 0.0
    cb1 = 1.0
    nm1 = 0.0
    ca2 = 0.0
    cb2 = 1.0
    nm2 = 0.0

    ## 2 axes, x and y
    for axis=1:2
        use1stord = false
        use2ndord = false
        chosenval1 = HUGE
        chosenval2 = HUGE
        wblend = 0.0
        cd_ax = Int8(0)
        @inbounds deltah = Δh[axis]
        @inbounds invh = invΔh[axis]
        ## inverse of the width of the blending interval of t1-t2 (see `blend2ndord`)
        invδ = velcurpt * invh * (1.0/BLEND_EPS)

        for l=1:2
            if axis==1
                ish = (l==1) ? 1 : -1
                jsh = 0
            else
                ish = 0
                jsh = (l==1) ? 1 : -1
            end

            i1 = i + ish
            j1 = j + jsh
            isonb1st,isonb2nd = isonbord(i1,j1,n1,n2)

            if !isonb1st && (@inbounds status[i1,j1]) >= 0x02
                @inbounds testval1 = ttime[i1,j1]
                if testval1 < chosenval1
                    chosenval1 = testval1
                    use1stord = true
                    cd_ax = Int8(axis==1 ? -ish : -jsh)
                    ## a new side was chosen: discard any 2nd-order term set up for
                    ##  the other side, otherwise a stale `chosenval2` from the other
                    ##  side would be combined with this side's `chosenval1`
                    use2ndord = false
                    chosenval2 = HUGE
                    wblend = 0.0

                    i2 = i + 2*ish
                    j2 = j + 2*jsh
                    ## 2nd-order term, weighted by a factor w ∈ [0,1] varying smoothly with
                    ##  t1-t2, shifted for stencils straddling the source (see `blend2ndord`
                    ##  and `straddleshift` in eikutils.jl). A straddling stencil is never
                    ##  used near the source (geometric test).
                    if !isonb2nd && (@inbounds status[i2,j2]) == 0x02
                        straddles = CHKSTR && (axis==1 ? (!onl1 && min(i1, i2) == csrc1) :
                                              (!onl2 && min(j1, j2) == csrc2))
                        if straddles
                            nearsrc = axis==1 ? isnearsrc(ξsrc2, j) : isnearsrc(ξsrc1, i)
                            nearsrc && continue
                        end
                        @inbounds testval2 = ttime[i2,j2]
                        σb = straddles ? (axis==1 ? straddleshift(ξsrc1, i1, i2)[1] :
                                              straddleshift(ξsrc2, j1, j2)[1]) : 0.0
                        wb = smoothstep01((chosenval1 - testval2)*invδ + σb)   # = blend2ndord(...)[1]
                        if wb > 0.0
                            chosenval2 = testval2
                            wblend = wb
                            use2ndord = true
                            ## ±3: 2nd order straddling the source (see `_stencil_contrib`)
                            cd_ax = Int8((straddles ? 3 : 2)*(axis==1 ? -ish : -jsh))
                        end
                    end
                end
            end
        end

        if axis==1
            cd1 = cd_ax
        else
            cd2 = cd_ax
        end

        ## one-sided derivative along the axis written as (cb*t - num)/h:
        ##  1st order: cb = 1, num = t1;
        ##  blended 2nd order, (t-t1)/h + w*(t-2t1+t2)/(2h) (w=1: classical 2nd order):
        ##   cb = 1 + w/2, num = (1+w)*t1 - (w/2)*t2
        ## The term contributes ca*(t - num/cb)^2 to the quadratic, with ca = (cb/h)^2.
        caax, cbax, nmax = 0.0, 1.0, 0.0
        if use1stord
            if use2ndord
                cbax = 1.0 + 0.5*wblend
                nmax = (1.0 + wblend)*chosenval1 - 0.5*wblend*chosenval2
            else
                nmax = chosenval1
            end
            ih2 = invh*invh
            caax = cbax*cbax*ih2
            alpha += caax
            beta  += -2.0*cbax*nmax*ih2
            gamma += nmax*nmax*ih2
        end
        if axis==1
            ca1, cb1, nm1 = caax, cbax, nmax
        else
            ca2, cb2, nm2 = caax, cbax, nmax
        end
    end

    sqarg = beta^2 - 4.0*alpha*gamma

    if sqarg >= 0.0
        ## fast path: all axes are upwind consistent (the usual case)
        soughtt = (-beta + sqrt(sqarg)) / (2.0*alpha)
        ##  (an unused axis has cb=1, num=0 and always passes, since soughtt > 0)
        if (soughtt*cb1 >= nm1) & (soughtt*cb2 >= nm2)
            return soughtt, cd1, cd2
        end
        ## largest root, dropping axes violating upwind consistency (see eikutils.jl)
        soughtt, (inc1, inc2,) = solve_upwind_quadratic((ca1, ca2,), (nm1/cb1, nm2/cb2,), slowcurpt)
        cd1 = inc1 ? cd1 : Int8(0)
        cd2 = inc2 ? cd2 : Int8(0)
        return soughtt, cd1, cd2
    end

    if sqarg < 0.0
        cd1 = Int8(0)
        cd2 = Int8(0)
        alpha = 0.0
        beta  = 0.0
        gamma = - slowcurpt^2

        for axis=1:2
            use1stord = false
            chosenval1 = HUGE
            cd_ax = Int8(0)

            for l=1:2
                if axis==1
                    ish = (l==1) ? 1 : -1
                    jsh = 0
                else
                    ish = 0
                    jsh = (l==1) ? 1 : -1
                end
                i1 = i + ish
                j1 = j + jsh
                if !(i1 < 1 || i1 > n1 || j1 < 1 || j1 > n2) && (@inbounds status[i1,j1]) >= 0x02
                    @inbounds testval1 = ttime[i1,j1]
                    if testval1 < chosenval1
                        chosenval1 = testval1
                        use1stord = true
                        cd_ax = Int8(axis==1 ? -ish : -jsh)
                    end
                end
            end

            if axis==1
                cd1 = cd_ax
            else
                cd2 = cd_ax
            end

            @inbounds deltah = Δh[axis]
            if use1stord
                curalpha = 1.0/deltah^2
                alpha += curalpha
                beta  += (-2.0*curalpha * chosenval1)
                gamma += curalpha * chosenval1^2
            end
        end

        sqarg = beta^2 - 4.0*alpha*gamma
    end

    if sqarg < 0.0
        @warn "Discriminant is still negative (sqarg<0.0), dropping to one dimension."
        cd1 = Int8(0)
        cd2 = Int8(0)
        cval1 = HUGE
        cval2 = HUGE

        for axis=1:2
            cval_ax = HUGE
            cd_ax = Int8(0)
            for l=1:2
                if axis==1
                    ish = (l==1) ? 1 : -1
                    jsh = 0
                else
                    ish = 0
                    jsh = (l==1) ? 1 : -1
                end
                i1 = i + ish
                j1 = j + jsh
                if !(i1 < 1 || i1 > n1 || j1 < 1 || j1 > n2) && (@inbounds status[i1,j1]) >= 0x02
                    @inbounds testval1 = ttime[i1,j1]
                    if testval1 < cval_ax
                        cval_ax = testval1
                        cd_ax = Int8(axis==1 ? -ish : -jsh)
                    end
                end
            end
            if axis==1
                cval1 = cval_ax
                cd1 = cd_ax
            else
                cval2 = cval_ax
                cd2 = cd_ax
            end
        end

        if cval1 <= cval2
            soughtt = (Δh[1]*slowcurpt) + cval1
            return soughtt, cd1, Int8(0)
        else
            soughtt = (Δh[2]*slowcurpt) + cval2
            return soughtt, Int8(0), cd2
        end
    end

    tmpsq = sqrt(sqarg)
    soughtt1 = (-beta + tmpsq)/(2.0*alpha)
    soughtt2 = (-beta - tmpsq)/(2.0*alpha)
    soughtt = max(soughtt1,soughtt2)
    return soughtt, cd1, cd2
end

"""
$(TYPEDSIGNATURES)

   Compute the traveltime at a given node using 2nd order stencil
    where possible, otherwise revert to 1st order.
   Two-dimensional Cartesian or spherical grid.
"""
@inline function calcttpt_2ndord!(fmmvars::FMMVars2D,vel::Array{Float64,2},
                                  grd::G,ij::MVector{2,Int64},
                                  codeD::MVector{2,<:Integer}) where {G<:AbstractGridEik2D}
    @inbounds soughtt, cd1, cd2 = calcttpt_2ndord_2D(fmmvars, vel, grd, ij[1], ij[2])
    @inbounds codeD[1] = cd1
    @inbounds codeD[2] = cd2
    return soughtt
end
