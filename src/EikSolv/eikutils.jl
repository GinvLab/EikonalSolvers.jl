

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
    if degrees
        dist = sqrt( r1^2 + r2^2 - 2*r1*r2*cosd(θ1-θ2) )
    else
        dist = sqrt( r1^2 + r2^2 - 2*r1*r2*cos(θ1-θ2) )
    end
    return dist
end


@inline function distance2points(::Grid3DSphere,
                                 rθφ1::AbstractVector,rθφ2::AbstractVector;
                                 degrees::Bool=true)

    error("sphericaldistance(): not yet implemented.")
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
function tracerays(grd::AbstractGridEik,ttime::Vector{Array{T}},
                   coordsrc::Array{T,2},coordrec::Vector{Array{T,2}};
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
        rstep = steplen 
        thrdist = grd.Δr*sqrt(2)

    else
        error("tracerays_singlesrc(): ray tracing for spherical grids not yet implemented.")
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
                # need radiants for the conversion
                θcur = deg2rad(raypath[s,2])

                # transform the gradient into Cartesian coordinates considering the
                #   unit vectors in polar coordinates
                dfdx = cos(θcur) * gradT[1] - 1/rcur * sin(θcur) * rad2deg(gradT[2]) # weird but it's rad2deg...
                dfdy = sin(θcur) * gradT[1] + 1/rcur * cos(θcur) * rad2deg(gradT[2])
                gradTcart = [dfdx, dfdy] 
                # normalise the gradient
                normgradTcart = gradTcart ./ sqrt(sum((gradTcart).^2))
                # convert to Cartesian for vector subtraction
                point_cart = polardeg2cartesian(raypath[s,1],raypath[s,2])
                ## compute the new pointn
                newpt_cart = point_cart .- rstep .* normgradTcart
                # convert back to polar coordinates
                newpt = collect(cartesian2polardeg(newpt_cart[1],newpt_cart[2]))
            end

      
            ## If the newpt is outside the domain...
            for d=1:Ndim
                if newpt[d] < grd.cooinit[d]
                    newpt[d] = grd.cooinit[d]
                elseif newpt[d] > grd.cooend[d]
                    newpt[d] = grd.cooend[d]
                end
            end
                        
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

