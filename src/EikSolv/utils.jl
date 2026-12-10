

#############################################
using OffsetArrays

# Function to generate an N-dimensional kernel of uniform values that sum to 1
# The center of the hypercube will have indices (0, 0, ..., 0)
"""
Uniform kernel for smoothing
"""
function uniform_kernel(dim::Integer, n::Integer)
    @assert isodd(n)
    @assert n>0
    OffsetArray(fill(1/n^dim, fill(n, dim)...), fill(-n÷2-1, dim)...)
end

##########################################################

"""
Gaussian kernel for smoothing
"""
function gaussian_kernel(dim::Integer, l::Integer)
    @assert l>0
    if iseven(l)
        error("gaussian_kernel(): l must be odd")
    end
    gker(s,r) = exp(-r^2/(2.0*s))
    # pos = LinRange(-(l-1)/2.0, (l-1)/2.0, l)
    ar = zeros([l for i=1:dim]...)
    s = (l/2)-sqrt(l/2)
    for I in CartesianIndices(ar)
        pos = [j-(size(ar,N)÷2+1) for (N,j) in enumerate(I.I)]
        r = sqrt(sum(pos.^2))
        ar[I] = gker(s,r)
    end
    ar /= sum(ar)
    # convert l to Int otherwise it underflows
    return OffsetArray(ar,fill(-Int(l)÷2-1, dim)...) 
end

##########################################################

"""
    Smooth an array of any dimension
"""
function smoothimg(kernel,img)
    @assert typeof(kernel)<:OffsetArray
    @assert all( size(kernel).==size(kernel,1) )
    l = size(kernel,1)÷2+1
    filtered = zero(img)
    szimg = size(img)
    singleton = (szimg.==1)
    for I in CartesianIndices(img)
        idxs = I.I
        if all( idxs .>= l ) && all( idxs .<= (szimg.-l.+1) )
            for J in CartesianIndices(kernel)
                if I+J in CartesianIndices(img)
                    filtered[I] += img[I+J] * kernel[J]
                end
            end
        else
            # borders
            filtered[I] = img[I]
        end
    end
    return filtered
end

##########################################################
"""
    Smooth gradient for arrays of any dimensions.
"""
function smoothgradient(l,inpimg)
    
    sizinp = size(inpimg)
    singldim = findall(sizinp.==1)
    # drop dimension(s) if == 1
    img = dropdims(inpimg,dims=tuple(singldim...))

    dim = ndims(img)
    dimpad = size(img).+l
    #mea = sum(img)/length(img)
    #imgpadded = fill(mea,dimpad)
    imgpadded = zeros(dimpad)
    # "internal" indices
    idxset = [l÷2+1:i for i in size(img).+l÷2]
    setindex!(imgpadded, img, idxset...  )
    kernel = gaussian_kernel(dim, l)
    #@show extrema(kernel),sum(kernel)
    out1d = smoothimg(kernel,imgpadded)

    out2d = reshape(out1d,dimpad)
    out = getindex(out2d,idxset...)

    return out
end



##################################################

# function test()

#     gr = rand(27,37,12)
#     nx,ny,nz = size(gr)
#     gr[nx÷2,:,:] .= 1.3
#     gr2 = smoothgradient(5,gr)

#     fig  = Figure(resolution=(700,1200))
#     ax1,hm1 = heatmap(fig[1,1],gr[:,:,5])
#     Colorbar(fig[1,2],hm1)
#     ax2,hm2 = heatmap(fig[2,1],gr2[:,:,5])
#     Colorbar(fig[2,2],hm2)
#     display(fig)

#     return gr,gr2
# end

########################################################################

function smoothgradaroundsrc!(grad::AbstractArray,xysrc::AbstractVector{<:Real},
                              grd::Union{Grid2DCart,Grid2DSphere} ; radiuspx::Integer)

    ## no smoothing
    if radiuspx==0
        return
    elseif radiuspx<0
        error("smoothgradaroundsrc!(): 'radius'<0 ")
    end
    
    if grd isa Grid2DCart
        xsrc,ysrc = xysrc[1],xysrc[2]
        ijsrccorn = findenclosingbox(grd,xysrc)
        nx,ny = grd.grsize

        rmax = radiuspx*grd.hgrid
        rmax2 = rmax*rmax
        inv_rmax = 1.0/rmax

        imin = max(1,  minimum(view(ijsrccorn,:,1)) - radiuspx)
        imax = min(nx, maximum(view(ijsrccorn,:,1)) + radiuspx)
        jmin = max(1,  minimum(view(ijsrccorn,:,2)) - radiuspx)
        jmax = min(ny, maximum(view(ijsrccorn,:,2)) + radiuspx)

        @inbounds for j=jmin:jmax
            dy2 = (ysrc - grd.y[j])^2
            for i=imin:imax
                dx = grd.x[i] - xsrc
                r2 = dx*dx + dy2
                if r2 <= rmax2
                    grad[i,j] *= sqrt(r2) * inv_rmax
                end
            end
        end

    elseif grd isa Grid2DSphere
        rsrc,θsrc = xysrc[1],xysrc[2]
        ijsrccorn = findenclosingbox(grd,xysrc)

        nr,nθ = grd.grsize
        xsrc,ysrc = polardeg2cartesian(rsrc,θsrc)

        rmax = radiuspx*grd.Δr
        rmax2 = rmax*rmax
        inv_rmax = 1.0/rmax
        imin = max(1,  minimum(view(ijsrccorn,:,1)) - radiuspx)
        imax = min(nr, maximum(view(ijsrccorn,:,1)) + radiuspx)
        jmin = max(1,  minimum(view(ijsrccorn,:,2)) - radiuspx)
        jmax = min(nθ, maximum(view(ijsrccorn,:,2)) + radiuspx)

        @inbounds for j=jmin:jmax
            θj = grd.θ[j]
            for i=imin:imax
                xcur,ycur = polardeg2cartesian(grd.r[i],θj)
                r2 = (xcur-xsrc)^2 + (ysrc-ycur)^2
                if r2 <= rmax2
                    grad[i,j] *= sqrt(r2) * inv_rmax
                end
            end
        end

    else
        error("smoothgradaroundsrc!(): Wrong grid type.")
    end

    return
end

################################################################3

function smoothgradaroundsrc!(grad::AbstractArray,xyzsrc::AbstractVector{<:Real},
                              grd::Union{Grid3DCart,Grid3DSphere} ;
                              radiuspx::Integer)

    if radiuspx==0
        return
    elseif radiuspx<0
        error("smoothgradaroundsrc!(): 'radius'<0 ")
    end

    if grd isa Grid3DCart
        xsrc,ysrc,zsrc = xyzsrc[1],xyzsrc[2],xyzsrc[3]
        ijksrccorn = findenclosingbox(grd,xyzsrc)
        nx,ny,nz = grd.grsize

        rmax = radiuspx*grd.hgrid
        rmax2 = rmax*rmax
        inv_rmax = 1.0/rmax
        imin = max(1,  minimum(view(ijksrccorn,:,1)) - radiuspx)
        imax = min(nx, maximum(view(ijksrccorn,:,1)) + radiuspx)
        jmin = max(1,  minimum(view(ijksrccorn,:,2)) - radiuspx)
        jmax = min(ny, maximum(view(ijksrccorn,:,2)) + radiuspx)
        kmin = max(1,  minimum(view(ijksrccorn,:,3)) - radiuspx)
        kmax = min(nz, maximum(view(ijksrccorn,:,3)) + radiuspx)

        @inbounds for k=kmin:kmax
            dz2 = (zsrc - grd.z[k])^2
            for j=jmin:jmax
                dyz2 = (ysrc - grd.y[j])^2 + dz2
                for i=imin:imax
                    dx = grd.x[i] - xsrc
                    r2 = dx*dx + dyz2
                    if r2 <= rmax2
                        grad[i,j,k] *= sqrt(r2) * inv_rmax
                    end
                end
            end
        end

    elseif grd isa Grid3DSphere
        rsrc,θsrc,φsrc = xyzsrc[1],xyzsrc[2],xyzsrc[3]
        ijksrccorn = findenclosingbox(grd,xyzsrc)

        nr,nθ,nφ = grd.grsize
        xsrc,ysrc,zsrc = sphericaldeg2cartesian(rsrc,θsrc,φsrc)

        rmax = radiuspx*grd.Δr
        rmax2 = rmax*rmax
        inv_rmax = 1.0/rmax
        imin = max(1,  minimum(view(ijksrccorn,:,1)) - radiuspx)
        imax = min(nr, maximum(view(ijksrccorn,:,1)) + radiuspx)
        jmin = max(1,  minimum(view(ijksrccorn,:,2)) - radiuspx)
        jmax = min(nθ, maximum(view(ijksrccorn,:,2)) + radiuspx)
        kmin = max(1,  minimum(view(ijksrccorn,:,3)) - radiuspx)
        kmax = min(nφ, maximum(view(ijksrccorn,:,3)) + radiuspx)

        @inbounds for k=kmin:kmax
            φk = grd.φ[k]
            for j=jmin:jmax
                θj = grd.θ[j]
                for i=imin:imax
                    xcur,ycur,zcur = sphericaldeg2cartesian(grd.r[i],θj,φk)
                    r2 = (xcur-xsrc)^2 + (ysrc-ycur)^2 + (zsrc-zcur)^2
                    if r2 <= rmax2
                        grad[i,j,k] *= sqrt(r2) * inv_rmax
                    end
                end
            end
        end

    else
        error("smoothgradaroundsrc!(): Wrong grid type.")
    end

    return
end



########################################################################

@inline function sphericaldeg2cartesian(r::Real,θ::Real,φ::Real)
    x = r * sind(θ) * cosd(φ)
    y = r * sind(θ) * sind(φ)
    z = r * cosd(θ)
    return x,y,z
end

@inline function cartesian2sphericaldeg(x::Real,y::Real,z::Real)
    r = sqrt(x^2 + y^2 + z^2)
    θ = r == 0 ? 0.0 : acosd(clamp(z / r, -1.0, 1.0))
    φ = atand(y, x)
    return r,θ,φ
end

@inline function polardeg2cartesian(r::Real,θ::Real)
    x = r * cosd(θ) 
    y = r * sind(θ) # input in degrees
    return x,y
end

@inline function polarrad2cartesian(r::Real,θ::Real)
    x = r * cos(θ) 
    y = r * sin(θ) # input in radiants
    return x,y
end

@inline function cartesian2polardeg(x::Real,y::Real)
    r = sqrt(x^2+y^2)
    θ = atand(y,x) # output in degrees
    return r,θ
end

@inline function cartesian2polarrad(x::Real,y::Real)
    r = sqrt(x^2+y^2)
    θ = atan(y,x) # output in radiants
    return r,θ
end

########################################################################

