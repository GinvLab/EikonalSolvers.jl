######################################################################

"""
$(TYPEDSIGNATURES)

Calculate the gradient of the misfit function w.r.t. either velocity or source location (or both) using the adjoint state method for 2D or 3D problems.

The computations may be run in parallel depending on the value of `extraparams.parallelkind`.

# Arguments
- `vel`: the 2D or 3D velocity model
- `grd`: a struct specifying the geometry and size of the model (e.g., Grid3DCart)
- `coordsrc`: the coordinates of the source(s) (x,y), a 2-column array
- `coordrec`: the coordinates of the receiver(s) (x,y) for each single source, a vector of 2-column arrays
- `pickobs`: observed traveltime picks
- `stdobs`: standard deviation of error on observed traveltime picks, an array with same shape than `pickobs`
- `whichgrad`: one of :gradvel, :gradsrcloc, :gradvelandsrcloc, specifies which gradient should be computed
- `extraparams` (optional): a struct containing some "extra" parameters, namely
    * `parallelkind`: serial, Threads or Distributed run? (:serial, :sharedmem, :distribmem)
    * `refinearoundsrc`: whether to perform a refinement of the grid around the source location
    * `grdrefpars`: refined grid around the source parameters (`downscalefactor` and `noderadius`)
    * `radiussmoothgradsrc`: radius for smoothing each individual gradient *only* around the source. Zero means no smoothing.
    * `smoothgradkern`: smooth the final gradient with a kernel of size `smoothgradkern` (in grid nodes). Zero means no smoothing.
    * `manualGCtrigger`: trigger garbage collector (GC) manually at selected points.

# Returns
- The gradient w.r.t. velocity as a 2D or 3D array and the gradient w.r.t source location. In case only one of them is requested with `whichgrad`, the other one will not be returned.
- The value of the misfit functional for the given input velocity model.
"""
function eikgradient(vel::Array{Float64,N},
                     grd::G,
                     coordsrc::Array{Float64,2},
                     coordrec::Vector{Array{Float64,2}},
                     pickobs::Vector{Vector{Float64}},
                     stdobs::Vector{Vector{Float64}},
                     whichgrad::Symbol ;
                     extraparams::Union{ExtraParams,Nothing}=nothing) where {N, G<:AbstractGridEik}

    symlist = (:gradvel, :gradsrcloc, :gradvelandsrcloc)
    @assert (whichgrad in symlist) "Symbol 'whichgrad' not in $symlist "

    if extraparams===nothing
        extraparams = ExtraParams()
    end

    @assert 2<=ndims(vel)<=3
    @assert all(>(0.0), vel)
    @assert length(coordrec)==length(pickobs)
    for r=1:length(coordrec)
        @assert size(coordrec[r],1)==size(pickobs[r],1) "size(coordrec[r],1): $(size(coordrec[r],1)) size(pickobs[r],1): $(size(pickobs[r],1))"
        @assert size(stdobs[r])==size(pickobs[r])
    end
    checksrcrecposition(grd,coordsrc,coordrec)

    nsrc = size(coordsrc,1)

    if extraparams.parallelkind==:distribmem
        nw = nworkers()
        grpsrc = distribsrcs(nsrc,nw)
        nchu = size(grpsrc,1)
        wks = workers()
        ∂ψ∂vel_all = Vector{Array{Float64,N}}(undef,nchu)
        ∂ψ∂xyzsrc = Matrix{Float64}(undef,nsrc,N)
        ttmisfsrc = Vector{Float64}(undef,nchu)

        @sync for s=1:nchu
            igrs = grpsrc[s,1]:grpsrc[s,2]
            @async begin
                ∂ψ∂vel_all[s],∂ψ∂xyzsrc[igrs,:],ttmisfsrc[s] = remotecall_fetch(calcgradsomesrc,wks[s],vel,
                                                                                coordsrc[igrs,:],coordrec[igrs],
                                                                                grd,stdobs[igrs],pickobs[igrs],
                                                                                whichgrad,extraparams)
            end
        end
        ∂ψ∂vel = sum(∂ψ∂vel_all)
        ttmisf = sum(ttmisfsrc)

    elseif extraparams.parallelkind==:sharedmem
        nth = Threads.nthreads()
        grpsrc = distribsrcs(nsrc,nth)
        nchu = size(grpsrc,1)
        ∂ψ∂vel_all = Vector{Array{Float64,N}}(undef,nchu)
        ∂ψ∂xyzsrc = Matrix{Float64}(undef,nsrc,N)
        ttmisfsrc = Vector{Float64}(undef,nchu)

        Threads.@threads for s=1:nchu
            igrs = grpsrc[s,1]:grpsrc[s,2]
            ∂ψ∂vel_all[s],∂ψ∂xyzsrc[igrs,:],ttmisfsrc[s] = calcgradsomesrc(vel,coordsrc[igrs,:],
                                                                           coordrec[igrs],
                                                                           grd,stdobs[igrs],
                                                                           pickobs[igrs],
                                                                           whichgrad,extraparams)
        end
        ∂ψ∂vel = sum(∂ψ∂vel_all)
        ttmisf = sum(ttmisfsrc)

    elseif extraparams.parallelkind==:serial
        ∂ψ∂vel,∂ψ∂xyzsrc,ttmisf = calcgradsomesrc(vel,coordsrc,coordrec,grd,stdobs,pickobs,
                                                  whichgrad,extraparams)
    end

    if extraparams.smoothgradkern>0
        ∂ψ∂vel = smoothgradient(extraparams.smoothgradkern,∂ψ∂vel)
    end

    if extraparams.manualGCtrigger
        GC.gc()
    end

    if whichgrad==:gradvel
        return ∂ψ∂vel,ttmisf
    elseif whichgrad==:gradsrcloc
        return ∂ψ∂xyzsrc,ttmisf
    elseif whichgrad==:gradvelandsrcloc
        return ∂ψ∂vel,∂ψ∂xyzsrc,ttmisf
    end
    return
end

######################################################################

"""
$(TYPEDSIGNATURES)

Calculate the gradient for some requested sources
"""
function calcgradsomesrc(vel::Array{Float64,N},xyzsrc::AbstractArray{Float64,2},
                         coordrec::AbstractVector{Array{Float64,2}},grd::G,
                         stdobs::AbstractVector{Vector{Float64}},pickobs1::AbstractVector{Vector{Float64}},
                         whichgrad::Symbol,extrapars::ExtraParams ) where {N, G<:AbstractGridEik}

    grsize = size(vel)
    nsrc = size(xyzsrc,1)
    gradvel1 = zeros(Float64, grsize)
    gradvelall = zeros(Float64, grsize)
    gradsrcpos = zeros(Float64, nsrc, N)

    fmmvars = createFMMvars(grd,amIcoarsegrid=true,refinearoundsrc=extrapars.refinearoundsrc)
    adjvars = createAdjointVars(grsize)

    totmisf::Float64 = 0.0

    for s=1:nsrc
        src_s = view(xyzsrc, s, :)

        if extrapars.refinearoundsrc
            fmmvars_fine,adjvars_fine,grd_fine,srcrefvars = ttFMM_hiord!(fmmvars,vel,src_s,
                                                                         grd,adjvars,extrapars)
        else
            ttFMM_hiord!(fmmvars,vel,src_s,grd,adjvars,extrapars)
            fmmvars_fine = nothing
            adjvars_fine = nothing
            grd_fine     = nothing
            srcrefvars   = nothing
        end

        tmpgradsrcpos = (whichgrad == :gradvel) ? view(gradsrcpos, 1, :) : view(gradsrcpos, s, :)

        misfit1src = calcgrads_singlesrc!(gradvel1,tmpgradsrcpos,
                                          fmmvars,adjvars,
                                          src_s,coordrec[s],pickobs1[s],stdobs[s],
                                          vel,grd,whichgrad,extrapars.refinearoundsrc,
                                          fmmvars_fine=fmmvars_fine,
                                          adjvars_fine=adjvars_fine,
                                          grd_fine=grd_fine,
                                          srcrefvars=srcrefvars)
        totmisf += 0.5 * misfit1src

        if whichgrad==:gradvel || whichgrad==:gradvelandsrcloc
            smoothgradaroundsrc!(gradvel1,src_s,grd,
                                 radiuspx=extrapars.radiussmoothgradsrc)
            gradvelall .+= gradvel1
        end
    end

    if extrapars.manualGCtrigger
        GC.gc()
    end

    return gradvelall,gradsrcpos,totmisf
end

##############################################################################

createAdjointVars(grsize::NTuple{2,<:Integer}) = AdjointVars2D(grsize[1], grsize[2])
createAdjointVars(grsize::NTuple{3,<:Integer}) = AdjointVars3D(grsize[1], grsize[2], grsize[3])

##############################################################################

"""
    accum_receivers_and_misfit!(adj_grid, ttime, grd, xyzrecs, pickobs, stdobs)

Evaluate interpolated traveltimes at receivers, accumulate the L2 misfit, and scatter
`-∂ψ/∂u` directly into `adj_grid` without constructing a sparse projection matrix `P`.
"""
function accum_receivers_and_misfit!(adj_grid::Vector{Float64},
                                     ttime::Array{Float64,2},
                                     grd::G,
                                     xyzrecs::AbstractMatrix{Float64},
                                     pickobs::AbstractVector{Float64},
                                     stdobs::AbstractVector{Float64}) where {G<:AbstractGridEik2D}
    nrec = size(xyzrecs, 1)
    grsize = grd.grsize
    misfit1src = 0.0
    @inbounds for r = 1:nrec
        coeff, fcorn, ijcoe = bilinear_interp(ttime, grd, view(xyzrecs, r, :), outputcoeff=true)
        pred_r = coeff[1]*fcorn[1] + coeff[2]*fcorn[2] + coeff[3]*fcorn[3] + coeff[4]*fcorn[4]
        diff_r = pred_r - pickobs[r]
        inv_var = 1.0 / (stdobs[r]^2)
        misfit1src += (diff_r * diff_r) * inv_var
        w_r = diff_r * inv_var
        for l = 1:4
            iorig = cart2lin(ijcoe[l, 1], ijcoe[l, 2], grsize)
            adj_grid[iorig] -= w_r * coeff[l]
        end
    end
    return misfit1src
end

function accum_receivers_and_misfit!(adj_grid::Vector{Float64},
                                     ttime::Array{Float64,3},
                                     grd::G,
                                     xyzrecs::AbstractMatrix{Float64},
                                     pickobs::AbstractVector{Float64},
                                     stdobs::AbstractVector{Float64}) where {G<:AbstractGridEik3D}
    nrec = size(xyzrecs, 1)
    grsize = grd.grsize
    misfit1src = 0.0
    @inbounds for r = 1:nrec
        coeff, fcorn, ijkcoe = trilinear_interp(ttime, grd, view(xyzrecs, r, :), outputcoeff=true)
        pred_r = dot(coeff, fcorn)
        diff_r = pred_r - pickobs[r]
        inv_var = 1.0 / (stdobs[r]^2)
        misfit1src += (diff_r * diff_r) * inv_var
        w_r = diff_r * inv_var
        for l = 1:8
            iorig = cart2lin(ijkcoe[l, 1], ijkcoe[l, 2], ijkcoe[l, 3], grsize)
            adj_grid[iorig] -= w_r * coeff[l]
        end
    end
    return misfit1src
end

##############################################################################

"""
    _stencil_contrib(ttime, status_m, code, m, stride, inv_dh, vel_m, ξsrc, nax)

Linearization of the (squared) one-sided derivative of node `m` along one axis.
With `σ = ±1/h`, the derivative is `du = -σ [(t0-t1) + w (t0-2t1+t2)/2]`, where the
2nd-order weight `w` (0 for codes ±1) depends on `t1-t2` and on the slowness `1/vel_m`
(see `blend2ndord`) and, for stencils straddling the source (codes ±3), on the source
position `ξsrc` along the axis (fractional grid index, see `straddleshift`); `nax` is the
number of grid nodes along the axis.
Codes: 0 no contribution, ±1 1st order, ±2 (blended) 2nd order, ±3 (blended) 2nd order
straddling the source; the sign gives the side of the upwind points. Returns `∂(du²)/∂t0`, `(i1, ∂(du²)/∂t1)`,
`(i2, ∂(du²)/∂t2)`, `∂(du²)/∂slow` and `∂(du²)/∂ξsrc`.
"""
@inline function _stencil_contrib(ttime::Array{Float64}, status_m::UInt8, code::Int8,
                                  m::Int64, stride::Int64, inv_dh::Float64, vel_m::Float64,
                                  ξsrc::Float64, nax::Int64)
    if code == Int8(0) || status_m < 0x02
        return 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0
    end
    absc = abs(code)
    if absc == Int8(3)
        ## stencil straddling the source (rare): kept out of the hot path
        return _stencil_contrib_2nd(ttime, code, m, stride, inv_dh, vel_m, ξsrc, nax, Val(true))
    end
    signcod = code < Int8(0) ? 1 : -1
    sgn_inv_dh = signcod * inv_dh
    @inbounds t0 = ttime[m]
    i1 = m + signcod * stride
    @inbounds t1 = ttime[i1]
    if absc == Int8(1)
        c0 = -sgn_inv_dh
        c1 =  sgn_inv_dh
        du = c0 * t0 + c1 * t1
        two_du = 2.0 * du
        return two_du * c0, i1, two_du * c1, 0, 0.0, 0.0, 0.0
    end
    return _stencil_contrib_2nd(ttime, code, m, stride, inv_dh, vel_m, ξsrc, nax, Val(false))
end

"""
 (Blended) 2nd-order part of `_stencil_contrib`, for codes ±2 (`STR=false`) or ±3
 (stencils straddling the source, `STR=true`).
"""
@inline function _stencil_contrib_2nd(ttime::Array{Float64}, code::Int8, m::Int64,
                                      stride::Int64, inv_dh::Float64, vel_m::Float64,
                                      ξsrc::Float64, nax::Int64, ::Val{STR}) where {STR}
    signcod = code < Int8(0) ? 1 : -1
    sgn_inv_dh = signcod * inv_dh
    @inbounds t0 = ttime[m]
    i1 = m + signcod * stride
    @inbounds t1 = ttime[i1]
    i2 = m + 2 * signcod * stride
    @inbounds t2 = ttime[i2]
    if STR
        ia = rem(div(m - 1, stride), nax) + 1   # index of node m along the axis
        σ, dσ = straddleshift(ξsrc, ia + signcod, ia + 2 * signcod)
    else
        σ, dσ = 0.0, 0.0
    end
    ## blending weight w, computed exactly as in the forward stencil
    ##  (`calcttpt_2ndord_2D/3D`), x = (t1-t2)/(BLEND_EPS*h*slow) + σ
    invδ = vel_m * inv_dh * (1.0/BLEND_EPS)
    x = (t1 - t2) * invδ + σ
    q = t0 - 2.0 * t1 + t2
    if x >= 1.0
        ## saturated, w = 1 (the usual case): classical 2nd order, no dependence of w
        ##  on slowness or source position (same values as the general formulas below)
        c0 = -1.5 * sgn_inv_dh
        c1 =  2.0 * sgn_inv_dh
        c2 = -0.5 * sgn_inv_dh
        du = -sgn_inv_dh * ((t0 - t1) + 0.5 * q)
        two_du = 2.0 * du
        return two_du * c0, i1, two_du * c1, i2, two_du * c2, 0.0, 0.0
    end
    ## w = smoothstep(x) (see `blend2ndord`); clamping gives exactly w = 0 and zero
    ##  derivatives below the blending interval
    xc  = min(max(x, 0.0), 1.0)
    w   = xc * xc * (3.0 - 2.0 * xc)
    dwx = 6.0 * xc * (1.0 - xc)       # dw/dx
    dw  = dwx * invδ                   # dw/d(t1-t2)
    c0 = -(1.0 + 0.5 * w) * sgn_inv_dh
    c1 =  ((1.0 + w) - 0.5 * q * dw) * sgn_inv_dh
    c2 = -(0.5 * w - 0.5 * q * dw) * sgn_inv_dh
    du = -sgn_inv_dh * ((t0 - t1) + 0.5 * w * q)
    two_du = 2.0 * du
    ## dw/dslow = -(t1-t2)/slow * dw/d(t1-t2), with 1/slow = vel
    ddu_ds = sgn_inv_dh * 0.5 * q * (t1 - t2) * dw * vel_m
    ## w depends on the source position through σ (straddling stencils only)
    ddu_dξ = STR ? -sgn_inv_dh * 0.5 * q * dwx * dσ : 0.0
    return two_du * c0, i1, two_du * c1, i2, two_du * c2, two_du * ddu_ds, two_du * ddu_dξ
end

"""
    solve_adjoint_grid!(adj_grid, dfds, dfdξ, ttime, status, vel, srcidxpos, adjvars, grd)

Matrix-free causal backward substitution solving `L^T λ = rhs` directly on the grid in
reverse FMM acceptance order (`lastcomputedtt` down to `naccinit + 1`), simultaneously
scattering `-(∂f/∂u_s)^T λ` onto the initial source-box nodes.
For each solved node `m`, `dfds[m]` receives the derivative w.r.t. the slowness of the
stencil part of its discrete equation, `Σ_axes ∂(du²)/∂s` (non-zero only for blended
2nd-order stencils, see `blend2ndord`); it is needed for the velocity gradient.
`dfdξ[d]` is incremented by `Σ_m λ_m ∂f_m/∂ξsrc_d`, the sensitivity through the stencils
straddling the source to the source position `srcidxpos` (fractional grid index), needed
for the source-location gradient.
"""
function solve_adjoint_grid!(adj_grid::Vector{Float64},
                             dfds::Vector{Float64},
                             dfdξ::Vector{Float64},
                             ttime::Array{Float64,2},
                             status::Array{UInt8,2},
                             vel::Array{Float64,2},
                             srcidxpos::Vector{Float64},
                             adjvars::AdjointVars2D,
                             grd::Grid2DCart)
    n1, _ = grd.grsize
    inv_h = 1.0 / grd.hgrid
    lfmm2grid = adjvars.lfmm2grid
    codeDeriv = adjvars.codeDeriv
    nstart = adjvars.lastcomputedtt[]
    nstop  = adjvars.naccinit[] + 1

    ## local accumulators for dfdξ (kept in registers)
    dξ1 = 0.0
    dξ2 = 0.0
    @inbounds for fmm_idx = nstart:-1:nstop
        m = lfmm2grid[fmm_idx]
        st_m = status[m]
        vel_m = vel[m]
        dx0, ix1, wx1, ix2, wx2, dxs, dxξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 1], m, 1, inv_h, vel_m, srcidxpos[1], size(ttime, 1))
        dy0, iy1, wy1, iy2, wy2, dys, dyξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 2], m, n1, inv_h, vel_m, srcidxpos[2], size(ttime, 2))
        λ_m = adj_grid[m] / (dx0 + dy0)
        adj_grid[m] = λ_m
        dfds[m] = dxs + dys
        dξ1 += λ_m * dxξ
        dξ2 += λ_m * dyξ
        if ix1 != 0
            adj_grid[ix1] -= wx1 * λ_m
            if ix2 != 0
                adj_grid[ix2] -= wx2 * λ_m
            end
        end
        if iy1 != 0
            adj_grid[iy1] -= wy1 * λ_m
            if iy2 != 0
                adj_grid[iy2] -= wy2 * λ_m
            end
        end
    end
    dfdξ[1] += dξ1
    dfdξ[2] += dξ2

    return nothing
end

function solve_adjoint_grid!(adj_grid::Vector{Float64},
                             dfds::Vector{Float64},
                             dfdξ::Vector{Float64},
                             ttime::Array{Float64,2},
                             status::Array{UInt8,2},
                             vel::Array{Float64,2},
                             srcidxpos::Vector{Float64},
                             adjvars::AdjointVars2D,
                             grd::Grid2DSphere)
    n1, _ = grd.grsize
    inv_dr = 1.0 / grd.Δr
    dθ_rad = deg2rad(grd.Δθ)
    lfmm2grid = adjvars.lfmm2grid
    codeDeriv = adjvars.codeDeriv
    nstart = adjvars.lastcomputedtt[]
    nstop  = adjvars.naccinit[] + 1

    ## local accumulators for dfdξ (kept in registers)
    dξ1 = 0.0
    dξ2 = 0.0
    @inbounds for fmm_idx = nstart:-1:nstop
        m = lfmm2grid[fmm_idx]
        st_m = status[m]
        vel_m = vel[m]
        i_rad = rem(m - 1, n1) + 1
        inv_darc = 1.0 / (grd.r[i_rad] * dθ_rad)
        dx0, ix1, wx1, ix2, wx2, dxs, dxξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 1], m, 1, inv_dr, vel_m, srcidxpos[1], size(ttime, 1))
        dy0, iy1, wy1, iy2, wy2, dys, dyξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 2], m, n1, inv_darc, vel_m, srcidxpos[2], size(ttime, 2))
        λ_m = adj_grid[m] / (dx0 + dy0)
        adj_grid[m] = λ_m
        dfds[m] = dxs + dys
        dξ1 += λ_m * dxξ
        dξ2 += λ_m * dyξ
        if ix1 != 0
            adj_grid[ix1] -= wx1 * λ_m
            if ix2 != 0
                adj_grid[ix2] -= wx2 * λ_m
            end
        end
        if iy1 != 0
            adj_grid[iy1] -= wy1 * λ_m
            if iy2 != 0
                adj_grid[iy2] -= wy2 * λ_m
            end
        end
    end
    dfdξ[1] += dξ1
    dfdξ[2] += dξ2

    return nothing
end

function solve_adjoint_grid!(adj_grid::Vector{Float64},
                             dfds::Vector{Float64},
                             dfdξ::Vector{Float64},
                             ttime::Array{Float64,3},
                             status::Array{UInt8,3},
                             vel::Array{Float64,3},
                             srcidxpos::Vector{Float64},
                             adjvars::AdjointVars3D,
                             grd::Grid3DCart)
    n1, n2, _ = grd.grsize
    n1n2 = n1 * n2
    inv_h = 1.0 / grd.hgrid
    lfmm2grid = adjvars.lfmm2grid
    codeDeriv = adjvars.codeDeriv
    nstart = adjvars.lastcomputedtt[]
    nstop  = adjvars.naccinit[] + 1

    ## local accumulators for dfdξ (kept in registers)
    dξ1 = 0.0
    dξ2 = 0.0
    dξ3 = 0.0
    @inbounds for fmm_idx = nstart:-1:nstop
        m = lfmm2grid[fmm_idx]
        st_m = status[m]
        vel_m = vel[m]
        dx0, ix1, wx1, ix2, wx2, dxs, dxξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 1], m, 1, inv_h, vel_m, srcidxpos[1], size(ttime, 1))
        dy0, iy1, wy1, iy2, wy2, dys, dyξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 2], m, n1, inv_h, vel_m, srcidxpos[2], size(ttime, 2))
        dz0, iz1, wz1, iz2, wz2, dzs, dzξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 3], m, n1n2, inv_h, vel_m, srcidxpos[3], size(ttime, 3))
        λ_m = adj_grid[m] / (dx0 + dy0 + dz0)
        adj_grid[m] = λ_m
        dfds[m] = dxs + dys + dzs
        dξ1 += λ_m * dxξ
        dξ2 += λ_m * dyξ
        dξ3 += λ_m * dzξ
        if ix1 != 0
            adj_grid[ix1] -= wx1 * λ_m
            if ix2 != 0
                adj_grid[ix2] -= wx2 * λ_m
            end
        end
        if iy1 != 0
            adj_grid[iy1] -= wy1 * λ_m
            if iy2 != 0
                adj_grid[iy2] -= wy2 * λ_m
            end
        end
        if iz1 != 0
            adj_grid[iz1] -= wz1 * λ_m
            if iz2 != 0
                adj_grid[iz2] -= wz2 * λ_m
            end
        end
    end
    dfdξ[1] += dξ1
    dfdξ[2] += dξ2
    dfdξ[3] += dξ3

    return nothing
end

function solve_adjoint_grid!(adj_grid::Vector{Float64},
                             dfds::Vector{Float64},
                             dfdξ::Vector{Float64},
                             ttime::Array{Float64,3},
                             status::Array{UInt8,3},
                             vel::Array{Float64,3},
                             srcidxpos::Vector{Float64},
                             adjvars::AdjointVars3D,
                             grd::Grid3DSphere)
    nr, nθ, _ = grd.grsize
    nr_nθ = nr * nθ
    inv_dr = 1.0 / grd.Δr
    dθ_rad = deg2rad(grd.Δθ)
    dφ_rad = deg2rad(grd.Δφ)
    lfmm2grid = adjvars.lfmm2grid
    codeDeriv = adjvars.codeDeriv
    nstart = adjvars.lastcomputedtt[]
    nstop  = adjvars.naccinit[] + 1

    ## local accumulators for dfdξ (kept in registers)
    dξ1 = 0.0
    dξ2 = 0.0
    dξ3 = 0.0
    @inbounds for fmm_idx = nstart:-1:nstop
        m = lfmm2grid[fmm_idx]
        st_m = status[m]
        vel_m = vel[m]
        _, rem_rθ = divrem(m - 1, nr_nθ)
        j0, i0 = divrem(rem_rθ, nr)
        ri = grd.r[i0 + 1]
        inv_darc_θ = 1.0 / (ri * dθ_rad)
        inv_darc_φ = 1.0 / (ri * sind(grd.θ[j0 + 1]) * dφ_rad)

        dx0, ix1, wx1, ix2, wx2, dxs, dxξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 1], m, 1, inv_dr, vel_m, srcidxpos[1], size(ttime, 1))
        dy0, iy1, wy1, iy2, wy2, dys, dyξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 2], m, nr, inv_darc_θ, vel_m, srcidxpos[2], size(ttime, 2))
        dz0, iz1, wz1, iz2, wz2, dzs, dzξ = _stencil_contrib(ttime, st_m, codeDeriv[m, 3], m, nr_nθ, inv_darc_φ, vel_m, srcidxpos[3], size(ttime, 3))
        λ_m = adj_grid[m] / (dx0 + dy0 + dz0)
        adj_grid[m] = λ_m
        dfds[m] = dxs + dys + dzs
        dξ1 += λ_m * dxξ
        dξ2 += λ_m * dyξ
        dξ3 += λ_m * dzξ
        if ix1 != 0
            adj_grid[ix1] -= wx1 * λ_m
            if ix2 != 0
                adj_grid[ix2] -= wx2 * λ_m
            end
        end
        if iy1 != 0
            adj_grid[iy1] -= wy1 * λ_m
            if iy2 != 0
                adj_grid[iy2] -= wy2 * λ_m
            end
        end
        if iz1 != 0
            adj_grid[iz1] -= wz1 * λ_m
            if iz2 != 0
                adj_grid[iz2] -= wz2 * λ_m
            end
        end
    end
    dfdξ[1] += dξ1
    dfdξ[2] += dξ2
    dfdξ[3] += dξ3

    return nothing
end

##############################################################################

function calcgrads_singlesrc!(gradvel1::Array{Float64,N},
                              gradsrcpos1::AbstractVector{Float64},
                              fmmvars::F,
                              adjvars::A,
                              xyzsrc::AbstractVector{Float64},
                              xyzrecs::AbstractMatrix{Float64},
                              pickobs::AbstractVector{Float64},
                              stdobs::AbstractVector{Float64},
                              velcart::Array{Float64,N},
                              grd::G,
                              whichgrad::Symbol,
                              refinearoundsrc::Bool;
                              fmmvars_fine::FF=nothing,
                              adjvars_fine::AF=nothing,
                              grd_fine::GF=nothing,
                              srcrefvars::SR=nothing
                              ) where {N, F<:AbstractFMMVars, A<:AbstractAdjointVars,
                                       G<:AbstractGridEik,
                                       FF<:Union{AbstractFMMVars,Nothing},
                                       AF<:Union{AbstractAdjointVars,Nothing},
                                       GF<:Union{AbstractGridEik,Nothing},
                                       SR<:Union{AbstractSrcRefinVars,Nothing}}

    need_vel = (whichgrad == :gradvel) || (whichgrad == :gradvelandsrcloc)
    need_src = (whichgrad == :gradsrcloc) || (whichgrad == :gradvelandsrcloc)

    if need_vel
        fill!(gradvel1, 0.0)
    end

    adj_grid = adjvars.adj_grid
    fill!(adj_grid, 0.0)

    ## 1. Receiver residuals & -∂ψ/∂u adjoint RHS
    misfit1src = accum_receivers_and_misfit!(adj_grid, fmmvars.ttime, grd, xyzrecs, pickobs, stdobs)

    ## 2. Coarse-grid matrix-free causal adjoint sweep
    ## written by the sweep for every solved node, the only ones read below
    dfds = Vector{Float64}(undef, length(adj_grid))
    dfdξ = zeros(Float64, N)
    solve_adjoint_grid!(adj_grid, dfds, dfdξ, fmmvars.ttime, fmmvars.status, velcart,
                        fmmvars.srcidxpos, adjvars, grd)

    Nacc_coarse = adjvars.lastcomputedtt[]
    nptsonsrc   = adjvars.naccinit[]
    lfmm2grid   = adjvars.lfmm2grid

    ## Total sensitivity g_coarse = ∂ψ/∂u_s + λ^T (∂f/∂u_s) at coarse source nodes
    g_coarse = Vector{Float64}(undef, nptsonsrc)
    @inbounds for s = 1:nptsonsrc
        g_coarse[s] = -adj_grid[lfmm2grid[s]]
    end

    ## T2Vb contribution on off-source coarse nodes
    ##  ∂f/∂v = 2/v³ - (∂f_stencil/∂s)/v², the second term from blended stencils
    if need_vel
        @inbounds for fmm_idx = (nptsonsrc + 1):Nacc_coarse
            iorig = lfmm2grid[fmm_idx]
            v = velcart[iorig]
            gradvel1[iorig] = adj_grid[iorig] * (2.0 / (v * v * v) - dfds[iorig] / (v * v))
        end
    end

    ## 3. Source region sensitivities (direct vs. refined fine-grid adjoint)
    if !refinearoundsrc
        srcbox = fmmvars.srcboxpar::SourceBoxParams
        if need_src
            calc_gradsrc_box!(gradsrcpos1, srcbox, grd, g_coarse)
            add_gradsrc_stencils!(gradsrcpos1, dfdξ, grd)
        end
        if need_vel
            accum_gradvel_srcbox!(gradvel1, size(velcart), srcbox, g_coarse)
        end
    else
        ## Single-vector fine-grid adjoint seeded directly by g_coarse
        adj_fine = adjvars_fine.adj_grid
        fill!(adj_fine, 0.0)

        Nacc_fine = adjvars_fine.lastcomputedtt[]
        nptsonsrc_fine = adjvars_fine.naccinit[]
        lfmm2grid_fine = adjvars_fine.lfmm2grid
        onhpoints_fine = adjvars_fine.onhpoints
        nearneigh_idxcoarse = srcrefvars.nearneigh_idxcoarse

        if need_vel
            ncoarse_win = prod(srcrefvars.grsize_window_coarse)
            coarse2h = zeros(Int64, ncoarse_win)
        end

        h_idx = 0
        @inbounds for fmm_idx = 1:Nacc_fine
            if onhpoints_fine[fmm_idx]
                h_idx += 1
                m_fine = lfmm2grid_fine[fmm_idx]
                adj_fine[m_fine] = -g_coarse[h_idx]
                if need_vel
                    coarse2h[nearneigh_idxcoarse[m_fine]] = h_idx
                end
            end
        end
        @assert h_idx == nptsonsrc

        dfds_fine = Vector{Float64}(undef, length(adj_fine))
        dfdξ_fine = zeros(Float64, N)
        solve_adjoint_grid!(adj_fine, dfds_fine, dfdξ_fine, fmmvars_fine.ttime, fmmvars_fine.status,
                            srcrefvars.velcart_fine, fmmvars_fine.srcidxpos, adjvars_fine, grd_fine)

        g_tau = Vector{Float64}(undef, nptsonsrc_fine)
        @inbounds for s = 1:nptsonsrc_fine
            g_tau[s] = -adj_fine[lfmm2grid_fine[s]]
        end

        srcbox_fine = fmmvars_fine.srcboxpar::SourceBoxParams
        if need_src
            calc_gradsrc_box!(gradsrcpos1, srcbox_fine, grd_fine, g_tau)
            add_gradsrc_stencils!(gradsrcpos1, dfdξ, grd)
            add_gradsrc_stencils!(gradsrcpos1, dfdξ_fine, grd_fine)
        end

        if need_vel
            grad_h = zeros(Float64, nptsonsrc)
            vel_fine = srcrefvars.velcart_fine
            ## map from linear index in the coarse window to linear index in the coarse grid
            win_ci = CartesianIndices(srcrefvars.grsize_window_coarse)
            win_off = CartesianIndex(srcrefvars.ijkorigincoarse) - oneunit(CartesianIndex(srcrefvars.ijkorigincoarse))
            glob_li = LinearIndices(size(velcart))

            ## Off-source fine-grid velocity sensitivity (T2Wb) projected onto coarse nodes.
            ##  Each fine node takes its velocity from its nearest coarse node; if that coarse
            ##  node was not accepted during the fine-grid run (no "h" index) its sensitivity
            ##  must still be accounted for, directly on the coarse velocity grid.
            @inbounds for fmm_idx = (nptsonsrc_fine + 1):Nacc_fine
                porig = lfmm2grid_fine[fmm_idx]
                iwin = nearneigh_idxcoarse[porig]
                j = coarse2h[iwin]
                w = vel_fine[porig]
                contrib = adj_fine[porig] * (2.0 / (w * w * w) - dfds_fine[porig] / (w * w))
                if j > 0
                    grad_h[j] += contrib
                else
                    gradvel1[glob_li[win_ci[iwin] + win_off]] += contrib
                end
            end

            ## Fine source-box velocity sensitivity (T1Wa + T2Wa) projected onto coarse nodes
            velcorn_f    = srcbox_fine.velcorn
            distcorn_f   = srcbox_fine.distcorn
            srcweights_f = srcbox_fine.srcweights
            sum_dg = 0.0
            @inbounds for s = 1:nptsonsrc_fine
                sum_dg += distcorn_f[s] * g_tau[s]
            end
            @inbounds for a = 1:nptsonsrc_fine
                porig = lfmm2grid_fine[a]
                iwin = nearneigh_idxcoarse[porig]
                j = coarse2h[iwin]
                va = velcorn_f[a]
                qa = -0.5 * (distcorn_f[a] * g_tau[a] + srcweights_f[a] * sum_dg) / (va * va)
                if j > 0
                    grad_h[j] += qa
                else
                    gradvel1[glob_li[win_ci[iwin] + win_off]] += qa
                end
            end

            ## Scatter coarse-source sensitivities into gradvel1
            ijksrcreg = fmmvars.srcboxpar.ijksrc
            grsize = size(velcart)
            if N == 2
                @inbounds for j = 1:nptsonsrc
                    igr = cart2lin(ijksrcreg[j, 1], ijksrcreg[j, 2], grsize)
                    gradvel1[igr] += grad_h[j]
                end
            else
                @inbounds for j = 1:nptsonsrc
                    igr = cart2lin(ijksrcreg[j, 1], ijksrcreg[j, 2], ijksrcreg[j, 3], grsize)
                    gradvel1[igr] += grad_h[j]
                end
            end
        end
    end

    return misfit1src
end

##############################################################################

"""
    accum_gradvel_srcbox!(gradvel1, grsize, srcboxpar, g)

Accumulate `(∂u_s / ∂v_a)^T * g` into `gradvel1` in `O(Ncorn)` without allocating the
`Ncorn × Ncorn` Jacobian matrix.
"""
function accum_gradvel_srcbox!(gradvel1::Array{Float64,N},
                               grsize::NTuple{N,Int64},
                               srcboxpar::SourceBoxParams,
                               g::Vector{Float64}) where N
    velcorn    = srcboxpar.velcorn
    distcorn   = srcboxpar.distcorn
    srcweights = srcboxpar.srcweights
    ijksrc     = srcboxpar.ijksrc
    Ncorn = length(velcorn)

    sum_dg = 0.0
    @inbounds for s = 1:Ncorn
        sum_dg += distcorn[s] * g[s]
    end

    @inbounds for a = 1:Ncorn
        va = velcorn[a]
        qa = -0.5 * (distcorn[a] * g[a] + srcweights[a] * sum_dg) / (va * va)
        igr = N == 2 ? cart2lin(ijksrc[a, 1], ijksrc[a, 2], grsize) :
                       cart2lin(ijksrc[a, 1], ijksrc[a, 2], ijksrc[a, 3], grsize)
        gradvel1[igr] += qa
    end
    return nothing
end

"""
    calc_dus_dva(srcboxpar::SourceBoxParams)

Compute the Jacobian `∂u_s / ∂v_a` (`Ncorn × Ncorn`) of the initial source-box traveltimes
`u_s = 0.5 * d_s * (σ_src + 1/v_s)` with respect to the source-box velocities `v_a`.
"""
function calc_dus_dva(srcboxpar::SourceBoxParams)
    velcorn    = srcboxpar.velcorn
    distcorn   = srcboxpar.distcorn
    srcweights = srcboxpar.srcweights
    Ncorn = length(velcorn)
    dus_dva = zeros(Float64, Ncorn, Ncorn)
    @inbounds for a = 1:Ncorn
        wa_inv_va2 = srcweights[a] / (velcorn[a]^2)
        if wa_inv_va2 != 0.0
            for s = 1:Ncorn
                dus_dva[s, a] -= 0.5 * distcorn[s] * wa_inv_va2
            end
        end
    end
    @inbounds for s = 1:Ncorn
        dus_dva[s, s] -= 0.5 * distcorn[s] / (velcorn[s]^2)
    end
    return dus_dva
end

##############################################################################

"""
    add_gradsrc_stencils!(gradsrcpos1, dfdξ, grd)

Add to the source-location gradient the contribution of the grid stencils straddling
the source, whose 2nd-order weight depends on the source position (see `straddleshift`).
`dfdξ` holds `Σ_m λ_m ∂f_m/∂ξsrc_d`, with `ξsrc_d` the source position in fractional
grid-index coordinates, hence `∂ξsrc_d/∂xsrc_d = 1/gridspacing_d`.
"""
function add_gradsrc_stencils!(gradsrcpos1::AbstractVector{Float64},
                               dfdξ::Vector{Float64}, grd::G) where {G<:AbstractGridEik}
    gs = gridspacing(grd)
    @inbounds for d = 1:length(dfdξ)
        gradsrcpos1[d] += dfdξ[d] / gs[d]
    end
    return nothing
end

"""
    calc_gradsrc_box!(gradsrcpos1, srcboxpar, grd, g)

Compute `gradsrcpos1 = (∂u_s / ∂s_r)^T * g` directly in `O(Ncorn * Ndim)` without
allocating intermediate Jacobian matrices.
"""
function calc_gradsrc_box!(gradsrcpos1::AbstractVector{Float64},
                           srcboxpar::SourceBoxParams,
                           grd::G,
                           g::Vector{Float64}) where {G<:AbstractGridEik}
    velcorn     = srcboxpar.velcorn
    distcorn    = srcboxpar.distcorn
    ijksrc      = srcboxpar.ijksrc
    eff_srcpos  = srcboxpar.xyzsrc
    srcweights  = srcboxpar.srcweights
    dsrcweights = srcboxpar.dsrcweights

    Ncorn, Ndim = size(ijksrc)
    slowsrc = 0.0
    dslowsrc = MVector{Ndim,Float64}(undef)
    fill!(dslowsrc, 0.0)

    @inbounds for a = 1:Ncorn
        inv_va = 1.0 / velcorn[a]
        slowsrc += srcweights[a] * inv_va
        for r = 1:Ndim
            dslowsrc[r] += dsrcweights[a, r] * inv_va
        end
    end

    acc = MVector{Ndim,Float64}(undef)
    fill!(acc, 0.0)
    xyzpt = MVector{Ndim,Float64}(undef)
    dd_dsr = MVector{Ndim,Float64}(undef)

    @inbounds for p = 1:Ncorn
        ijkpt = Ndim == 2 ? CartesianIndex(ijksrc[p, 1], ijksrc[p, 2]) :
                            CartesianIndex(ijksrc[p, 1], ijksrc[p, 2], ijksrc[p, 3])
        gridpointcoords!(xyzpt, grd, ijkpt)
        dist_p = distcorn[p]
        partderivdist_srcpos!(dd_dsr, grd, xyzpt, eff_srcpos, dist_p)
        effslow_p = 0.5 * (slowsrc + 1.0 / velcorn[p])
        gp = g[p]
        for r = 1:Ndim
            acc[r] += gp * (effslow_p * dd_dsr[r] + 0.5 * dist_p * dslowsrc[r])
        end
    end

    @inbounds for r = 1:Ndim
        gradsrcpos1[r] = acc[r]
    end
    return nothing
end

@inline function partderivdist_srcpos!(dd_dsr::AbstractVector{Float64},
                                       ::Union{Grid2DCart,Grid3DCart},
                                       xyzpt::AbstractVector,
                                       xyzsrc::AbstractVector,
                                       dist::Float64)
    if dist == 0.0
        fill!(dd_dsr, 0.0)
    else
        inv_d = 1.0 / dist
        @inbounds for d = 1:length(xyzpt)
            dd_dsr[d] = -(xyzpt[d] - xyzsrc[d]) * inv_d
        end
    end
    return nothing
end

@inline function partderivdist_srcpos!(dd_dsr::AbstractVector{Float64},
                                       ::Grid2DSphere,
                                       rθpt::AbstractVector,
                                       rθsrc::AbstractVector,
                                       dist::Float64)
    if dist == 0.0
        fill!(dd_dsr, 0.0)
    else
        @inbounds begin
            rpt, θpt = rθpt[1], rθpt[2]
            rsrc, θsrc = rθsrc[1], rθsrc[2]
            Δθ = θpt - θsrc
            s_half = sind(0.5 * Δθ)
            dd_dsr[1] = ((rsrc - rpt) + 2.0 * rpt * (s_half * s_half)) / dist
            dd_dsr[2] = -(rpt * rsrc * sind(Δθ) * (π / 180.0)) / dist
        end
    end
    return nothing
end

@inline function partderivdist_srcpos!(dd_dsr::AbstractVector{Float64},
                                       ::Grid3DSphere,
                                       rθφpt::AbstractVector,
                                       rθφsrc::AbstractVector,
                                       dist::Float64)
    if dist == 0.0
        fill!(dd_dsr, 0.0)
    else
        @inbounds begin
            rpt, θpt, φpt     = rθφpt[1], rθφpt[2], rθφpt[3]
            rsrc, θsrc, φsrc  = rθφsrc[1], rθφsrc[2], rθφsrc[3]
            Δθ = θpt - θsrc
            Δφ = φpt - φsrc
            s_dθ = sind(0.5 * Δθ)
            s_dφ = sind(0.5 * Δφ)
            sθp, _   = sincosd(θpt)
            sθs, cθs = sincosd(θsrc)
            hav = s_dθ * s_dθ + sθp * sθs * (s_dφ * s_dφ)
            deg_scale = (rpt * rsrc * (π / 180.0)) / dist

            dd_dsr[1] = ((rsrc - rpt) + 2.0 * rpt * hav) / dist
            dd_dsr[2] = -deg_scale * (sind(Δθ) - 2.0 * sθp * cθs * (s_dφ * s_dφ))
            dd_dsr[3] = -deg_scale * (sθp * sθs * sind(Δφ))
        end
    end
    return nothing
end

function partderivttsrcpos(xyzpt::AbstractVector,inpxyzsrc::AbstractVector,vel::AbstractFloat,
                           hgrid::AbstractFloat)
    Ndim = length(xyzpt)
    deriv_xyz = zeros(Ndim)
    dist = sqrt(sum((xyzpt .- inpxyzsrc).^2))
    if dist == 0.0
        return deriv_xyz
    end
    denom = vel * dist
    @inbounds for d = 1:Ndim
        deriv_xyz[d] = -(xyzpt[d] - inpxyzsrc[d]) / denom
    end
    return deriv_xyz
end

###################################################################

"""
$(TYPEDSIGNATURES)

Calculate the Gaussian misfit functional
```math
    S = \\dfrac{1}{2} \\sum_i \\dfrac{\\left( \\mathbf{u}_i^{\\rm{calc}}(\\mathbf{v})-\\mathbf{u}_i^{\\rm{obs}} \\right)^2}{\\sigma_i^2} \\, .
```
"""
function eikttimemisfit(velmod::Array{Float64,N},
                        grd::AbstractGridEik,
                        coordsrc::AbstractMatrix,
                        coordrec::AbstractVector{<:AbstractArray},
                        ttpicksobs::AbstractArray,
                        stdobs::AbstractArray;
                        extraparams::Union{ExtraParams,Nothing}=nothing)::Float64 where N

    if extraparams===nothing
        extraparams = ExtraParams()
    end

    ttpicks = eiktraveltime(velmod,grd,coordsrc,coordrec,
                            extraparams=extraparams)

    nsrc = size(coordsrc,1)
    misf::Float64 = 0.0
    @inbounds for s=1:nsrc
        ps = ttpicks[s]
        obs = ttpicksobs[s]
        stds = stdobs[s]
        acc = 0.0
        for r in eachindex(ps)
            d = (ps[r] - obs[r]) / stds[r]
            acc += d * d
        end
        misf += acc
    end
    misf *= 0.5

    return misf
end

###########################################################################
