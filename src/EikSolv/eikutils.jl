

###################################################

## 2D
@inline function cart2lin(i::Integer, j::Integer, nij::NTuple{2,Integer})::Int64
    return Int64(i) + (Int64(j) - 1) * Int64(nij[1])
end
@inline function cart2lin(ij::Union{SVector{2,<:Integer},MVector{2,<:Integer},NTuple{2,Integer}},
                          nij::NTuple{2,Integer})::Int64
    @inbounds return Int64(ij[1]) + (Int64(ij[2]) - 1) * Int64(nij[1])
end

## 3D
@inline function cart2lin(i::Integer, j::Integer, k::Integer, nijk::NTuple{3,Integer})::Int64
    return Int64(i) + Int64(nijk[1]) * ((Int64(j) - 1) + Int64(nijk[2]) * (Int64(k) - 1))
end
@inline function cart2lin(ijk::Union{SVector{3,<:Integer},MVector{3,<:Integer},NTuple{3,Integer}},
                          nijk::NTuple{3,Integer})::Int64
    @inbounds return Int64(ijk[1]) + Int64(nijk[1]) * ((Int64(ijk[2]) - 1) + Int64(nijk[2]) * (Int64(ijk[3]) - 1))
end

###################################################

## 2D
@inline function lin2cart!(l::Integer,nij::NTuple{2,Integer},point::MVector{2,<:Integer})
    n1 = nij[1]
    j0, r = divrem(l - 1, n1)
    @inbounds point[1] = r + 1
    @inbounds point[2] = j0 + 1
    return
end
@inline function lin2cart2D(l::Int64, nij::NTuple{2,Int64})
    j0, r = divrem(l - 1, nij[1])
    return (r + 1, j0 + 1)
end

## 3D
@inline function lin2cart!(l::Integer,nijk::NTuple{3,Integer},point::MVector{3,<:Integer})
    ni = nijk[1]
    ninj = ni * nijk[2]
    k0, rem_xy = divrem(l - 1, ninj)
    j0, i0 = divrem(rem_xy, ni)
    @inbounds point[1] = i0 + 1
    @inbounds point[2] = j0 + 1
    @inbounds point[3] = k0 + 1
    return
end
@inline function lin2cart3D(l::Int64, nijk::NTuple{3,Int64})
    ni = nijk[1]
    ninj = ni * nijk[2]
    k0, rem_xy = divrem(l - 1, ninj)
    j0, i0 = divrem(rem_xy, ni)
    return (i0 + 1, j0 + 1, k0 + 1)
end

#############################################################

@inline function distance2points(::Grid2DCart,
                                 xyz1::AbstractVector,xyz2::AbstractVector)
    @inbounds begin
        dx = xyz1[1] - xyz2[1]
        dy = xyz1[2] - xyz2[2]
    end
    return sqrt(dx * dx + dy * dy)
end

@inline function distance2points(::Grid3DCart,
                                 xyz1::AbstractVector,xyz2::AbstractVector)
    @inbounds begin
        dx = xyz1[1] - xyz2[1]
        dy = xyz1[2] - xyz2[2]
        dz = xyz1[3] - xyz2[3]
    end
    return sqrt(dx * dx + dy * dy + dz * dz)
end


@inline function distance2points(::Grid2DSphere,
                                 rθ1::AbstractVector,rθ2::AbstractVector;
                                 degrees::Bool=true)
    @inbounds begin
        r1,θ1 = rθ1[1],rθ1[2]
        r2,θ2 = rθ2[1],rθ2[2]
    end
    dr = r1 - r2
    s_half = degrees ? sind(0.5*(θ1 - θ2)) : sin(0.5*(θ1 - θ2))
    return sqrt(dr*dr + 4.0*r1*r2*(s_half*s_half))
end


@inline function distance2points(::Grid3DSphere,
                                 rθφ1::AbstractVector,rθφ2::AbstractVector;
                                 degrees::Bool=true)
    @inbounds begin
        r1,θ1,φ1 = rθφ1[1],rθφ1[2],rθφ1[3]
        r2,θ2,φ2 = rθφ2[1],rθφ2[2],rθφ2[3]
    end
    dr = r1 - r2
    if degrees
        s_dθ = sind(0.5*(θ1 - θ2))
        s_dφ = sind(0.5*(φ1 - φ2))
        hav = s_dθ*s_dθ + sind(θ1)*sind(θ2)*(s_dφ*s_dφ)
    else
        s_dθ = sin(0.5*(θ1 - θ2))
        s_dφ = sin(0.5*(φ1 - φ2))
        hav = s_dθ*s_dθ + sin(θ1)*sin(θ2)*(s_dφ*s_dφ)
    end
    return sqrt(dr*dr + 4.0*r1*r2*hav)
end

#############################################################
##
##  Stencil selection around the source
##
##  Along a grid line the traveltime behaves like a hyperbola with its minimum
##  at the source coordinate. Two issues arise with the one-sided 2nd-order
##  stencil (Rickett & Fomel) using the upwind points t1 (one step) and t2
##  (two steps):
##   - Close to the source, a stencil whose two points lie on opposite sides of
##     the source ("straddling" stencil) grossly underestimates the traveltime
##     (the hyperbola is strongly curved there), so it is never used near the
##     source. This is a purely geometric decision, constant for all source
##     positions within a grid cell.
##   - The classical upwind test `t2 <= t1`, used to switch between 1st and
##     2nd order, is discontinuous. Near the plane through the source normal to
##     the stencil axis t1 ≈ t2, and the test flips exactly when the source
##     crosses the halfway point between two nodes, making traveltimes
##     discontinuous w.r.t. the source position. Instead, the 2nd-order
##     correction term is weighted by a factor w ∈ [0,1] which varies smoothly
##     (C¹) with t1-t2: w=0 for t2 >= t1 (1st order, never extrapolating from a
##     downwind point) and w=1 for t1-t2 >= ε h s (classical 2nd order), with
##     h the grid spacing along the axis and s the slowness at the node. Since
##     t1-t2 ≈ h s cos(θ), with θ the angle between the ray and the axis, the
##     blending only acts where the ray is almost perpendicular to the axis.
##     For straddling stencils (far from the source) the blending window is
##     shifted, depending continuously on the source position, so that when the
##     source is halfway between two nodes a straddling stencil is fully 2nd
##     order at a tie t1 = t2 (see `straddleshift`).
##  No special treatment (e.g., shifting) is therefore needed for sources
##  exactly halfway between grid nodes.
##
#############################################################

"""
 Number of grid nodes, beyond the source cell, within which (in the directions
  transverse to a stencil) straddling 2nd-order stencils are not used.
"""
const SRCNEAR_RADIUS = 1

"""
$(TYPEDSIGNATURES)

 Return `true` if the source, located at fractional grid index `ξsrc` along the current
  axis, lies strictly between the grid indices `i1` and `i2` of the two upwind points of a
  one-sided 2nd-order finite-difference stencil.
"""
@inline function stencilstraddlessrc(ξsrc::Float64, i1::Int64, i2::Int64)
    return (Float64(i1) - ξsrc) * (Float64(i2) - ξsrc) < 0.0
end

"""
$(TYPEDSIGNATURES)

 Return `true` if grid index `j` (along an axis transverse to a stencil) is within
  `SRCNEAR_RADIUS` nodes from the cell containing the source, located at fractional
  grid index `ξsrc` along the same axis. The set of such indices does not change
  when the source moves inside a cell.
"""
@inline function isnearsrc(ξsrc::Float64, j::Int64)
    return abs(Float64(j) - ξsrc) < Float64(1 + SRCNEAR_RADIUS)
end

"""
$(TYPEDSIGNATURES)

 If index `a` (along one axis) is one of the two grid lines enclosing the source,
  located at fractional grid index `ξsrc` (strictly inside the cell), return the index
  of the node whose straddling stencil has `a` as its farthest point, i.e., the node
  two steps away on the other side of the source. Otherwise return 0.
 Used to recompute that node once both points of its straddling stencil are accepted:
  thanks to the shift `σ` (see `straddleshift`) the second point may be accepted after
  the first one and still contribute, so the result would otherwise depend on the
  (tie-sensitive) order of acceptance.
"""
@inline function acrosssrcnode(ξsrc::Float64, a::Int64)
    c0 = floor(Int64, ξsrc)
    if Float64(c0) == ξsrc
        return 0  # source on a grid line: no straddling stencils along this axis
    elseif a == c0 + 1
        return c0 - 1
    elseif a == c0
        return c0 + 2
    end
    return 0
end

"""
$(TYPEDSIGNATURES)

 Solve the discretized eikonal equation at a node, `Σ_d ca[d]*(t - aa[d])^2 = slow^2`,
  for the largest root `t`, over the axes with `ca[d] > 0`, enforcing upwind
  consistency: an axis is used only if `t >= aa[d]`, i.e., if its one-sided derivative
  `sqrt(ca[d])*(t - aa[d])` has the upwind sign. Otherwise the axis with the largest
  `aa[d]` is dropped and the equation solved again (also when there is no real root).
  This makes the update a continuous function of the neighbouring traveltimes, in
  particular when a neighbour with almost the same traveltime as the node is accepted
  just before or just after it.
 Returns `t` and, for each axis, whether it is used.
"""
@noinline function solve_upwind_quadratic(ca::NTuple{N,Float64}, aa::NTuple{N,Float64},
                                        slow::Float64) where {N}
    inc = MVector{N,Bool}(ntuple(d -> ca[d] > 0.0, N))
    while true
        alpha = 0.0
        beta  = 0.0
        gamma = -slow^2
        amax = -Inf
        dmax = 0
        @inbounds for d = 1:N
            if inc[d]
                alpha += ca[d]
                beta  += -2.0 * ca[d] * aa[d]
                gamma += ca[d] * aa[d]^2
                if aa[d] > amax
                    amax = aa[d]
                    dmax = d
                end
            end
        end
        sqarg = beta^2 - 4.0 * alpha * gamma
        if sqarg >= 0.0
            t = (-beta + sqrt(sqarg)) / (2.0 * alpha)
            if t >= amax
                return t, Tuple(inc)
            end
        end
        @inbounds inc[dmax] = false
    end
end

"""
 Width, relative to `h*s` (grid spacing times slowness), of the interval of `t1-t2`
  over which the 2nd-order correction term is progressively switched on.
"""
const BLEND_EPS = 0.2

"""
 C¹ smoothstep: 0 for `x <= 0`, `3x² - 2x³` for `0 < x < 1`, 1 for `x >= 1`.
"""
@inline smoothstep01(x::Float64) = x <= 0.0 ? 0.0 : (x >= 1.0 ? 1.0 : x * x * (3.0 - 2.0 * x))

"""
$(TYPEDSIGNATURES)

 Weight `w ∈ [0,1]` of the 2nd-order correction term of a one-sided stencil with
  upwind traveltimes `t1` (one step) and `t2` (two steps), grid spacing `deltah` and
  slowness `slow` at the node. The blended derivative is `(t-t1)/h + w*(t-2t1+t2)/(2h)`.
 The weight is a C¹ smoothstep of `x = (t1-t2)/(BLEND_EPS*deltah*slow) + σ`: 0 for
  `x <= 0`, 1 for `x >= 1`. The shift `σ ∈ [0,1]` is non-zero only for stencils
  straddling the source (see `straddleshift`).
 Returns `w`, `dw/d(t1-t2)` and `dw/dσ`.
 Note that `dw/d(slow) = -(t1-t2)/slow * dw/d(t1-t2)`.
"""
@inline function blend2ndord(t1::Float64, t2::Float64, deltah::Float64, slow::Float64,
                             σ::Float64=0.0)
    δ = BLEND_EPS * deltah * slow
    x = (t1 - t2) / δ + σ
    if x <= 0.0
        return 0.0, 0.0, 0.0
    elseif x >= 1.0
        return 1.0, 0.0, 0.0
    end
    w   = x * x * (3.0 - 2.0 * x)
    dwx = 6.0 * x * (1.0 - x)
    return w, dwx / δ, dwx
end

"""
$(TYPEDSIGNATURES)

 Shift `σ` of the blending variable (see `blend2ndord`) for a stencil whose two upwind
  points have grid indices `i1` and `i2` along the axis where the source is located at
  fractional grid index `ξsrc`, together with `dσ/dξsrc`.
 `σ = 0` unless the stencil straddles the source. For a straddling stencil `σ` is a C¹
  smoothstep of the distance `dmin` of the source from the nearest of the two grid
  lines: 0 when `dmin` is at most `SRCBUFFER_RELTOL` (where the source is treated as
  lying on the grid line, see `setsrcidxpos!`) and 1 when the source is halfway
  (`dmin = 1/2`). Hence, for a source halfway between two nodes, a straddling stencil
  whose two points have equal traveltimes (as given by symmetry in a homogeneous
  medium) is fully 2nd order; this is accurate far from the source, where the
  traveltime along the stencil is close to a parabola with its vertex at the source
  coordinate. `σ` vanishes continuously as the source approaches a grid line, where
  the stencil stops straddling the source, so traveltimes stay continuous.
"""
@inline function straddleshift(ξsrc::Float64, i1::Int64, i2::Int64)
    if !stencilstraddlessrc(ξsrc, i1, i2)
        return 0.0, 0.0
    end
    f = ξsrc - Float64(min(i1, i2))       # in (0,1)
    if f <= 0.5
        dmin, ddmin = f, 1.0
    else
        dmin, ddmin = 1.0 - f, -1.0
    end
    wid = 0.5 - SRCBUFFER_RELTOL
    u = (dmin - SRCBUFFER_RELTOL) / wid
    if u <= 0.0
        return 0.0, 0.0
    elseif u >= 1.0
        return 1.0, 0.0
    end
    σ = u * u * (3.0 - 2.0 * u)
    dσ = 6.0 * u * (1.0 - u) * ddmin / wid
    return σ, dσ
end


############################################################

## 2D
@inline function isacoarsegridnode(i::Int64, j::Int64, downscalefactor::Int64,
                                   ijcoarse::NTuple{2,Int64})
    q1, a = divrem(i - 1, downscalefactor)
    if a != 0
        return false, (0, 0)
    end
    q2, b = divrem(j - 1, downscalefactor)
    if b != 0
        return false, (0, 0)
    end
    return true, (q1 + ijcoarse[1], q2 + ijcoarse[2])
end
@inline function isacoarsegridnode(ij::Union{MVector{2,<:Integer},SVector{2,<:Integer}},
                                   downscalefactor::Int,
                                   ijcoarse::NTuple{2,Int64})
    @inbounds return isacoarsegridnode(Int64(ij[1]), Int64(ij[2]), Int64(downscalefactor), ijcoarse)
end

## 3D
@inline function isacoarsegridnode(i::Int64, j::Int64, k::Int64, downscalefactor::Int64,
                                   ijkcoarse::NTuple{3,Int64})
    q1, a = divrem(i - 1, downscalefactor)
    if a != 0
        return false, (0, 0, 0)
    end
    q2, b = divrem(j - 1, downscalefactor)
    if b != 0
        return false, (0, 0, 0)
    end
    q3, c = divrem(k - 1, downscalefactor)
    if c != 0
        return false, (0, 0, 0)
    end
    return true, (q1 + ijkcoarse[1], q2 + ijkcoarse[2], q3 + ijkcoarse[3])
end
@inline function isacoarsegridnode(ijk::Union{MVector{3,<:Integer},SVector{3,<:Integer}},
                                   downscalefactor::Int,
                                   ijkcoarse::NTuple{3,Int64})
    @inbounds return isacoarsegridnode(Int64(ijk[1]), Int64(ijk[2]), Int64(ijk[3]), Int64(downscalefactor), ijkcoarse)
end


#################################################################################

"""
$(TYPEDSIGNATURES)

 Test if point is on borders of 2D domain.
"""
@inline function isonbord(ib::Int64,jb::Int64,n1::Int64,n2::Int64)
    isonb1st = (ib < 1) | (ib > n1) | (jb < 1) | (jb > n2)
    isonb2nd = (ib < 2) | (ib > n1 - 1) | (jb < 2) | (jb > n2 - 1)
    return isonb1st,isonb2nd
end

############################################################

"""
$(TYPEDSIGNATURES)

 Test if point is on borders of a 3D domain.
"""
@inline function isonbord(ib::Int64,jb::Int64,kb::Int64,nx::Int64,ny::Int64,nz::Int64)
    isonb1 = (ib < 1) | (ib > nx) | (jb < 1) | (jb > ny) | (kb < 1) | (kb > nz)
    isonb2 = (ib < 2) | (ib > nx - 1) | (jb < 2) | (jb > ny - 1) | (kb < 2) | (kb > nz - 1)
    return isonb1,isonb2
end

##############################################################################

"""
$(TYPEDSIGNATURES)

Calculate how to subdivide the sources among workers for parallel jobs.
"""
function distribsrcs(nsrc::Integer,nw::Integer)
    ## calculate how to subdivide the srcs among the workers
    if nsrc>=nw
        dis = div(nsrc,nw)
        grpsizes = dis*ones(Int64,nw)        
        resto = mod(nsrc,nw)
        if resto>0
            ## add the reminder 
            grpsizes[1:resto] .+= 1
        end
    else
        ## if more workers than sources use only necessary workers
        grpsizes = ones(Int64,nsrc)        
    end
    ## now set the indices for groups of srcs
    grpsrc = zeros(Int64,length(grpsizes),2)
    grpsrc[:,1] = cumsum(grpsizes).-grpsizes.+1
    grpsrc[:,2] = cumsum(grpsizes)
    return grpsrc
end


##############################################################################

"""

$(TYPEDSIGNATURES)

Ray tracing utility. Given a traveltime grid and source and receiver positions, trace the rays.
"""
function tracerays(grd::AbstractGridEik,ttime::AbstractVector{<:Array{T}},
                   coordsrc::AbstractMatrix{T},coordrec::AbstractVector{<:AbstractMatrix{T}};
                   steplen::Real=0.01) where T
    
    nsrc = size(coordsrc,1)
    rays_srcs = Vector{Vector{Matrix{Float64}}}(undef,nsrc)
    for s=1:nsrc
        rays_srcs[s] = tracerays_singlesrc(grd,ttime[s],coordsrc[s,:],coordrec[s],steplen=steplen)
    end
    
    return rays_srcs
end


##############################################################################

"""

$(TYPEDSIGNATURES)

Ray tracing utility. Given a traveltime grid and source and receiver positions, trace the rays.
"""
function tracerays_singlesrc(grd::AbstractGridEik,ttime::Array{Float64,N},
                             srccoo::AbstractVector,coordrec::Array{Float64,2};
                             steplen::Real) where N

    # setup interpolation
    if typeof(grd)==Grid2DCart
        Ndim = 2
        itp = scale(interpolate(ttime,BSpline(Cubic())),grd.x,grd.y)
        rstep = steplen * grd.hgrid
        thrdist = grd.hgrid*sqrt(2)

    elseif typeof(grd)==Grid3DCart
        Ndim = 3
        itp = scale(interpolate(ttime,BSpline(Cubic())),grd.x,grd.y,grd.z)
        rstep = steplen * grd.hgrid
        thrdist = grd.hgrid*sqrt(2)

    elseif typeof(grd)==Grid2DSphere
        Ndim = 2
        itp = scale(interpolate(ttime,BSpline(Cubic())),grd.r,grd.θ)
        rstep = steplen * grd.Δr
        thrdist = max(grd.Δr, grd.r[1]*deg2rad(grd.Δθ)) * sqrt(2)

    elseif typeof(grd)==Grid3DSphere
        Ndim = 3
        itp = scale(interpolate(ttime,BSpline(Cubic())),grd.r,grd.θ,grd.φ)
        rstep = steplen * grd.Δr
        thrdist = max(grd.Δr, grd.r[1]*deg2rad(grd.Δθ)) * sqrt(2)

    else
        error("tracerays_singlesrc(): unsupported grid type $(typeof(grd)).")
    end

    Nrec = size(coordrec,1)
    rays = Vector{Matrix{Float64}}(undef,Nrec)


    Nseg::Int64 = 1e6
    raypath = zeros(Nseg,Ndim)
    
    for r=1:Nrec

        rec = coordrec[r,:]
        # distance for polar coord. has input in degrees
        dist2src = distance2points(grd,rec,srccoo) 
        raypath[1,:] .= rec

        s=1
        while dist2src >= thrdist
            
            #x,y = raypath[s,:]
            if Ndim == 2
                gradT = Interpolations.gradient(itp,raypath[s,1],raypath[s,2])
            elseif Ndim == 3
                gradT = Interpolations.gradient(itp,raypath[s,1],raypath[s,2],raypath[s,3])
            end

     
            if typeof(grd)==Grid2DCart ||  typeof(grd)==Grid3DCart 
                ## normalize the gradient vector to make the step-length more meaningful
                normgradT = gradT ./ sqrt(sum((gradT).^2))
                ## compute the new point
                newpt = raypath[s,:] .- rstep .* normgradT

            elseif typeof(grd)==Grid2DSphere
                rcur = raypath[s,1]
                θdeg = raypath[s,2]
                sθ, cθ = sincosd(θdeg)

                gr = gradT[1]
                gθ = rad2deg(gradT[2]) / rcur
                dfdx = cθ * gr - sθ * gθ
                dfdy = sθ * gr + cθ * gθ
                ng = sqrt(dfdx^2 + dfdy^2)
                xc, yc = polardeg2cartesian(rcur, θdeg)
                xn = xc - rstep * (dfdx / ng)
                yn = yc - rstep * (dfdy / ng)
                rn, θn = cartesian2polardeg(xn, yn)
                if θn < grd.cooinit[2] && (θn + 360.0) <= grd.cooend[2]
                    θn += 360.0
                end
                newpt = SVector(rn, θn)

            elseif typeof(grd)==Grid3DSphere
                rcur = raypath[s,1]
                θdeg = raypath[s,2]
                φdeg = raypath[s,3]
                sθ, cθ = sincosd(θdeg)
                sφ, cφ = sincosd(φdeg)

                gr = gradT[1]
                gθ = rad2deg(gradT[2]) / rcur
                gφ = rad2deg(gradT[3]) / (rcur * sθ)

                # Convert orthonormal spherical gradient (gr, gθ, gφ) to Cartesian (dfdx, dfdy, dfdz)
                dfdx = (sθ * cφ) * gr + (cθ * cφ) * gθ - sφ * gφ
                dfdy = (sθ * sφ) * gr + (cθ * sφ) * gθ + cφ * gφ
                dfdz = cθ * gr - sθ * gθ
                ng = sqrt(dfdx^2 + dfdy^2 + dfdz^2)

                xc, yc, zc = sphericaldeg2cartesian(rcur, θdeg, φdeg)
                xn = xc - rstep * (dfdx / ng)
                yn = yc - rstep * (dfdy / ng)
                zn = zc - rstep * (dfdz / ng)
                rn, θn, φn = cartesian2sphericaldeg(xn, yn, zn)
                if φn < grd.cooinit[3] && (φn + 360.0) <= grd.cooend[3]
                    φn += 360.0
                end
                newpt = SVector(rn, θn, φn)
            end

            ## Clamp newpt inside the domain
            newpt_m = MVector{Ndim,Float64}(newpt)
            for d=1:Ndim
                if newpt_m[d] < grd.cooinit[d]
                    newpt_m[d] = grd.cooinit[d]
                elseif newpt_m[d] > grd.cooend[d]
                    newpt_m[d] = grd.cooend[d]
                end
            end
            newpt = newpt_m
                        
            ## if the array is not big enough, re-allocate
            if s>=size(raypath,1)            
                raypath = [raypath; zeros(Nseg,Ndim)]
            end
            raypath[s+1,:] .= newpt
                  
            dist2src = distance2points(grd,raypath[s+1,:],srccoo)
            s += 1
        end
        ## last point, i.e., the source
        raypath[s,:] .= srccoo
         
        ## output array
        rays[r] = raypath[1:s,:]
    end

    return rays
end

##############################################################################

