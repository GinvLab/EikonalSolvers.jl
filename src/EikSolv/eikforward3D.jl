########################################################

@inline function interpolate_receiver(ttime::Array{Float64,3},grd::G,xypt::AbstractVector{Float64}) where {G<:AbstractGridEik3D}
    return trilinear_interp(ttime,grd,xypt)
end

########################################################

@inline _gridspac3D(grd::Grid3DCart)   = (grd.hgrid, grd.hgrid, grd.hgrid)
@inline _gridspac3D(grd::Grid3DSphere) = (grd.Δr, grd.Δθ, grd.Δφ)

"""
$(TYPEDSIGNATURES)

Trilinear interpolation.
"""
@inline function trilinear_interp(f::AbstractArray{Float64,3},grd::G,
                                  xyzpt::AbstractVector{Float64}; outputcoeff::Bool=false) where {G<:AbstractGridEik3D}

    @inbounds xin,yin,zin = xyzpt[1],xyzpt[2],xyzpt[3]
    dx,dy,dz = _gridspac3D(grd)
    xinit,yinit,zinit = grd.cooinit

    x = xin-xinit
    y = yin-yinit
    z = zin-zinit
    xh = x/dx
    yh = y/dy
    zh = z/dz
    i = floor(Int64,xh+1)
    j = floor(Int64,yh+1)
    k = floor(Int64,zh+1)

    nx,ny,nz = size(f)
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
    if k==nz
        k = k-1
    elseif k>nz
        k = k-2
    end

    x0 = (i-1)*dx
    y0 = (j-1)*dy
    z0 = (k-1)*dz
    x1 = i*dx
    y1 = j*dy
    z1 = k*dz

    @inbounds begin
        f000 = f[i,  j,  k]
        f010 = f[i,  j+1,k]
        f001 = f[i,  j,  k+1]
        f011 = f[i,  j+1,k+1]
        f100 = f[i+1,j,  k]
        f110 = f[i+1,j+1,k]
        f101 = f[i+1,j,  k+1]
        f111 = f[i+1,j+1,k+1]
    end

    xd = (x - x0)/(x1 - x0)
    yd = (y - y0)/(y1 - y0)
    zd = (z - z0)/(z1 - z0)

    if outputcoeff
        coeff = @SVector [(1-xd)*(1-yd)*(1-zd),
                          xd*(1-yd)*(1-zd),
                          (1-xd)*yd*(1-zd),
                          (1-xd)*(1-yd)*zd,
                          xd*yd*(1-zd),
                          (1-xd)*yd*zd,
                          xd*(1-yd)*zd,
                          xd*yd*zd]
        fcorn = @SVector[f000, f100, f010, f001, f110, f011, f101, f111]
        ijs = @SMatrix [i   j   k;
                        i+1 j   k;
                        i   j+1 k;
                        i   j   k+1;
                        i+1 j+1 k;
                        i   j+1 k+1;
                        i+1 j   k+1;
                        i+1 j+1 k+1]
        return coeff,fcorn,ijs
    else
        return f000 * (1-xd)*(1-yd)*(1-zd) +
               f100 * xd*(1-yd)*(1-zd) +
               f010 * (1-xd)*yd*(1-zd) +
               f001 * (1-xd)*(1-yd)*zd +
               f110 * xd*yd*(1-zd) +
               f011 * (1-xd)*yd*zd +
               f101 * xd*(1-yd)*zd +
               f111 * xd*yd*zd
    end
end

###########################################################################

@inline _local_dh3D(grd::Grid3DCart, i::Int64, j::Int64)   = SVector(grd.hgrid, grd.hgrid, grd.hgrid)
@inline _local_dh3D(grd::Grid3DSphere, i::Int64, j::Int64) = @inbounds SVector(
    grd.Δr,
    grd.r[i] * deg2rad(grd.Δθ),
    grd.r[i] * sind(grd.θ[j]) * deg2rad(grd.Δφ)
)

@inline function calcttpt_2ndord_3D(fmmvars::FMMVars3D,vel::Array{Float64,3},
                                    grd::G,i::Int64,j::Int64,k::Int64) where {G<:AbstractGridEik3D}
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
    @inbounds ξ3 = fmmvars.srcidxpos[3]
    csrc3 = unsafe_trunc(Int64, ξ3)
    onl3 = Float64(csrc3) == ξ3
    maystraddle = (!onl1 && (i == csrc1-1 || i == csrc1+2)) ||
        (!onl2 && (j == csrc2-1 || j == csrc2+2)) ||
        (!onl3 && (k == csrc3-1 || k == csrc3+2))
    if maystraddle
        return _calcttpt_2ndord_3D(fmmvars, vel, grd, i,j,k, Val(true))
    else
        return _calcttpt_2ndord_3D(fmmvars, vel, grd, i,j,k, Val(false))
    end
end

@inline function _calcttpt_2ndord_3D(fmmvars::FMMVars3D,vel::Array{Float64,3},
                                    grd::G,i::Int64,j::Int64,k::Int64,
                                    ::Val{CHKSTR}) where {G<:AbstractGridEik3D,CHKSTR}
    n1,n2,n3 = grd.grsize
    Δh = _local_dh3D(grd, i, j)
    invΔh = 1.0 ./ Δh
    @inbounds slowcurpt = 1.0/vel[i,j,k]
    @inbounds velcurpt = vel[i,j,k]

    status = fmmvars.status
    ttime  = fmmvars.ttime
    ## source position in grid-index coordinates
    @inbounds ξsrc1 = fmmvars.srcidxpos[1]
    @inbounds ξsrc2 = fmmvars.srcidxpos[2]
    @inbounds ξsrc3 = fmmvars.srcidxpos[3]
    ## grid cell containing the source and whether the source lies on a grid line,
    ##  for the (integer) test of stencils straddling the source (`stencilstraddlessrc`)
    csrc1 = unsafe_trunc(Int64, ξsrc1)
    onl1 = Float64(csrc1) == ξsrc1
    csrc2 = unsafe_trunc(Int64, ξsrc2)
    onl2 = Float64(csrc2) == ξsrc2
    csrc3 = unsafe_trunc(Int64, ξsrc3)
    onl3 = Float64(csrc3) == ξsrc3

    alpha = 0.0
    beta  = 0.0
    gamma = - slowcurpt^2
    HUGE = typemax(Float64)
    cd1 = Int8(0)
    cd2 = Int8(0)
    cd3 = Int8(0)
    ca1 = 0.0
    cb1 = 1.0
    nm1 = 0.0
    ca2 = 0.0
    cb2 = 1.0
    nm2 = 0.0
    ca3 = 0.0
    cb3 = 1.0
    nm3 = 0.0

    ## 3 axes, x, y and z
    for axis=1:3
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
            sgn = (l==1) ? 1 : -1
            ish = (axis==1) ? sgn : 0
            jsh = (axis==2) ? sgn : 0
            ksh = (axis==3) ? sgn : 0

            i1 = i + ish
            j1 = j + jsh
            k1 = k + ksh
            isonb1st,isonb2nd = isonbord(i1,j1,k1,n1,n2,n3)

            if !isonb1st && (@inbounds status[i1,j1,k1]) >= 0x02
                @inbounds testval1 = ttime[i1,j1,k1]
                if testval1 < chosenval1
                    chosenval1 = testval1
                    use1stord = true
                    cd_ax = Int8(-sgn)
                    ## a new side was chosen: discard any 2nd-order term set up for
                    ##  the other side, otherwise a stale `chosenval2` from the other
                    ##  side would be combined with this side's `chosenval1`
                    use2ndord = false
                    chosenval2 = HUGE
                    wblend = 0.0

                    i2 = i + 2*ish
                    j2 = j + 2*jsh
                    k2 = k + 2*ksh
                    ## 2nd-order term, weighted by a factor w ∈ [0,1] varying smoothly with
                    ##  t1-t2, shifted for stencils straddling the source (see `blend2ndord`
                    ##  and `straddleshift` in eikutils.jl). A straddling stencil is never
                    ##  used near the source (geometric test).
                    if !isonb2nd && (@inbounds status[i2,j2,k2]) == 0x02
                        straddles = CHKSTR && (axis==1 ? (!onl1 && min(i1, i2) == csrc1) :
                                    axis==2 ? (!onl2 && min(j1, j2) == csrc2) :
                                              (!onl3 && min(k1, k2) == csrc3))
                        if straddles
                            nearsrc = axis==1 ? (isnearsrc(ξsrc2, j) && isnearsrc(ξsrc3, k)) :
                                      axis==2 ? (isnearsrc(ξsrc1, i) && isnearsrc(ξsrc3, k)) :
                                                (isnearsrc(ξsrc1, i) && isnearsrc(ξsrc2, j))
                            nearsrc && continue
                        end
                        @inbounds testval2 = ttime[i2,j2,k2]
                        σb = straddles ? (axis==1 ? straddleshift(ξsrc1, i1, i2)[1] :
                                         axis==2 ? straddleshift(ξsrc2, j1, j2)[1] :
                                                   straddleshift(ξsrc3, k1, k2)[1]) : 0.0
                        wb = smoothstep01((chosenval1 - testval2)*invδ + σb)   # = blend2ndord(...)[1]
                        if wb > 0.0
                            chosenval2 = testval2
                            wblend = wb
                            use2ndord = true
                            ## ±3: 2nd order straddling the source (see `_stencil_contrib`)
                            cd_ax = Int8((straddles ? -3 : -2)*sgn)
                        end
                    end
                end
            end
        end

        if axis==1
            cd1 = cd_ax
        elseif axis==2
            cd2 = cd_ax
        else
            cd3 = cd_ax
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
        elseif axis==2
            ca2, cb2, nm2 = caax, cbax, nmax
        else
            ca3, cb3, nm3 = caax, cbax, nmax
        end
    end

    sqarg = beta^2 - 4.0*alpha*gamma

    if sqarg >= 0.0
        ## fast path: all axes are upwind consistent (the usual case)
        soughtt = (-beta + sqrt(sqarg)) / (2.0*alpha)
        ##  (an unused axis has cb=1, num=0 and always passes, since soughtt > 0)
        if (soughtt*cb1 >= nm1) & (soughtt*cb2 >= nm2) & (soughtt*cb3 >= nm3)
            return soughtt, cd1, cd2, cd3
        end
        ## largest root, dropping axes violating upwind consistency (see eikutils.jl)
        soughtt, (inc1, inc2, inc3,) = solve_upwind_quadratic((ca1, ca2, ca3,), (nm1/cb1, nm2/cb2, nm3/cb3,), slowcurpt)
        cd1 = inc1 ? cd1 : Int8(0)
        cd2 = inc2 ? cd2 : Int8(0)
        cd3 = inc3 ? cd3 : Int8(0)
        return soughtt, cd1, cd2, cd3
    end

    if sqarg < 0.0
        cd1 = Int8(0)
        cd2 = Int8(0)
        cd3 = Int8(0)
        alpha = 0.0
        beta  = 0.0
        gamma = - slowcurpt^2

        for axis=1:3
            use1stord = false
            chosenval1 = HUGE
            cd_ax = Int8(0)

            for l=1:2
                sgn = (l==1) ? 1 : -1
                ish = (axis==1) ? sgn : 0
                jsh = (axis==2) ? sgn : 0
                ksh = (axis==3) ? sgn : 0

                i1 = i + ish
                j1 = j + jsh
                k1 = k + ksh
                if !(i1 < 1 || i1 > n1 || j1 < 1 || j1 > n2 || k1 < 1 || k1 > n3) && (@inbounds status[i1,j1,k1]) >= 0x02
                    @inbounds testval1 = ttime[i1,j1,k1]
                    if testval1 < chosenval1
                        chosenval1 = testval1
                        use1stord = true
                        cd_ax = Int8(-sgn)
                    end
                end
            end

            if axis==1
                cd1 = cd_ax
            elseif axis==2
                cd2 = cd_ax
            else
                cd3 = cd_ax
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
        cd3 = Int8(0)
        cval1 = HUGE
        cval2 = HUGE
        cval3 = HUGE

        for axis=1:3
            cval_ax = HUGE
            cd_ax = Int8(0)
            for l=1:2
                sgn = (l==1) ? 1 : -1
                ish = (axis==1) ? sgn : 0
                jsh = (axis==2) ? sgn : 0
                ksh = (axis==3) ? sgn : 0

                i1 = i + ish
                j1 = j + jsh
                k1 = k + ksh
                if !(i1 < 1 || i1 > n1 || j1 < 1 || j1 > n2 || k1 < 1 || k1 > n3) && (@inbounds status[i1,j1,k1]) >= 0x02
                    @inbounds testval1 = ttime[i1,j1,k1]
                    if testval1 < cval_ax
                        cval_ax = testval1
                        cd_ax = Int8(-sgn)
                    end
                end
            end
            if axis==1
                cval1 = cval_ax
                cd1 = cd_ax
            elseif axis==2
                cval2 = cval_ax
                cd2 = cd_ax
            else
                cval3 = cval_ax
                cd3 = cd_ax
            end
        end

        if cval1 <= cval2 && cval1 <= cval3
            soughtt = (Δh[1]*slowcurpt) + cval1
            return soughtt, cd1, Int8(0), Int8(0)
        elseif cval2 <= cval3
            soughtt = (Δh[2]*slowcurpt) + cval2
            return soughtt, Int8(0), cd2, Int8(0)
        else
            soughtt = (Δh[3]*slowcurpt) + cval3
            return soughtt, Int8(0), Int8(0), cd3
        end
    end

    tmpsq = sqrt(sqarg)
    soughtt1 = (-beta + tmpsq)/(2.0*alpha)
    soughtt2 = (-beta - tmpsq)/(2.0*alpha)
    soughtt = max(soughtt1,soughtt2)
    return soughtt, cd1, cd2, cd3
end

"""
$(TYPEDSIGNATURES)

   Compute the traveltime at a given node using 2nd order stencil
    where possible, otherwise revert to 1st order.
   Three-dimensional Cartesian or spherical grid.
"""
@inline function calcttpt_2ndord!(fmmvars::FMMVars3D,vel::Array{Float64,3},
                                  grd::G,ijk::MVector{3,Int64},
                                  codeD::MVector{3,<:Integer}) where {G<:AbstractGridEik3D}
    @inbounds soughtt, cd1, cd2, cd3 = calcttpt_2ndord_3D(fmmvars, vel, grd, ijk[1], ijk[2], ijk[3])
    @inbounds codeD[1] = cd1
    @inbounds codeD[2] = cd2
    @inbounds codeD[3] = cd3
    return soughtt
end
