@inline function _check_bounds_2d(x1::Float64, xend::Float64, y1::Float64, yend::Float64,
                                  coordsrc, coordrec)
    nsrc = size(coordsrc, 1)
    @assert nsrc == length(coordrec)
    @inbounds for s = 1:nsrc
        @assert x1 <= coordsrc[s, 1] <= xend
        @assert y1 <= coordsrc[s, 2] <= yend
        recs = coordrec[s]
        for r = 1:size(recs, 1)
            @assert x1 <= recs[r, 1] <= xend
            @assert y1 <= recs[r, 2] <= yend
        end
    end
    return nothing
end

@inline function _check_bounds_3d(x1::Float64, xend::Float64, y1::Float64, yend::Float64,
                                  z1::Float64, zend::Float64, coordsrc, coordrec)
    nsrc = size(coordsrc, 1)
    @assert nsrc == length(coordrec)
    @inbounds for s = 1:nsrc
        @assert x1 <= coordsrc[s, 1] <= xend
        @assert y1 <= coordsrc[s, 2] <= yend
        @assert z1 <= coordsrc[s, 3] <= zend
        recs = coordrec[s]
        for r = 1:size(recs, 1)
            @assert x1 <= recs[r, 1] <= xend
            @assert y1 <= recs[r, 2] <= yend
            @assert z1 <= recs[r, 3] <= zend
        end
    end
    return nothing
end

function checksrcrecposition(grd::Grid2DCart,coordsrc,coordrec)
    return _check_bounds_2d(grd.x[1], grd.x[end], grd.y[1], grd.y[end], coordsrc, coordrec)
end

function checksrcrecposition(grd::Grid3DCart,coordsrc,coordrec)
    return _check_bounds_3d(grd.x[1], grd.x[end], grd.y[1], grd.y[end], grd.z[1], grd.z[end], coordsrc, coordrec)
end

function checksrcrecposition(grd::Grid2DSphere,coordsrc,coordrec)
    return _check_bounds_2d(grd.r[1], grd.r[end], grd.θ[1], grd.θ[end], coordsrc, coordrec)
end

function checksrcrecposition(grd::Grid3DSphere,coordsrc,coordrec)
    return _check_bounds_3d(grd.r[1], grd.r[end], grd.θ[1], grd.θ[end], grd.φ[1], grd.φ[end], coordsrc, coordrec)
end
