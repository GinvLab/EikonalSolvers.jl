#######################################################
##        Eikonal forward 2D & 3D                    ##
#######################################################

##########################################################################

"""
$(TYPEDSIGNATURES)

Calculate the traveltime for 2D or 3D velocity models at requested receivers locations.
Optionally return the array(s) of traveltime on the entire gridded model.

# Arguments
- `vel`: the 2D or 3D velocity model
- `grd`: a struct specifying the geometry and size of the model (e.g., Grid3DCart)
- `coordsrc`: the coordinates of the source(s) (x,y), a 2-column array
- `coordrec`: the coordinates of the receiver(s) (x,y) for each single source, a vector of 2-column arrays
- `returntt`: a boolean (default false) specifying whether to retur the array(s) of traveltime on the entire gridded model or not
- `extraparams` (optional): a struct containing some "extra" parameters, namely
    * `parallelkind`: serial, Threads or Distributed run? (:serial, :sharedmem, :distribmem)
    * `refinearoundsrc`: whether to perform a refinement of the grid around the source location
    * `grdrefpars`: refined grid around the source parameters (`downscalefactor` and `noderadius`)
    * `radiussmoothgradsrc`: radius for smoothing each individual gradient *only* around the source. Zero means no smoothing.
    * `smoothgradkern`: smooth the final gradient with a kernel of size `smoothgradkern` (in grid nodes). Zero means no smoothing.
    * `manualGCtrigger`: trigger garbage collector (GC) manually at selected points.

# Returns
- A vector of vectors containing traveltimes at the receivers for each source
- If `returntt==true`, additionally returns the array(s) of traveltime on the entire gridded model
"""
function eiktraveltime(vel::Array{Float64,N},
                       grd::G,
                       coordsrc::Array{Float64,2},
                       coordrec::Vector{Array{Float64,2}} ;
                       returntt::Bool=false,
                       extraparams::Union{ExtraParams,Nothing}=nothing ) where {N, G<:AbstractGridEik}

    if extraparams===nothing
        extraparams = ExtraParams()
    end

    @assert 2<=ndims(vel)<=3
    @assert all(>(0.0), vel)
    checksrcrecposition(grd,coordsrc,coordrec)

    nsrc = size(coordsrc,1)
    ttpicks = Vector{Vector{Float64}}(undef,nsrc)

    if returntt
        ttime = Vector{Array{Float64,N}}(undef,nsrc)
    end

    if extraparams.parallelkind==:distribmem
        nw = nworkers()
        grpsrc = distribsrcs(nsrc,nw)
        nchu = size(grpsrc,1)
        wks = workers()

        if returntt
            @sync for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                @async ttime[igrs],ttpicks[igrs] = remotecall_fetch(ttforwsomesrc,wks[s],
                                                                    vel,coordsrc[igrs,:],
                                                                    coordrec[igrs],grd,extraparams,
                                                                    returntt=returntt)
            end
        else
            @sync for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                @async ttpicks[igrs] = remotecall_fetch(ttforwsomesrc,wks[s],
                                                        vel,coordsrc[igrs,:],
                                                        coordrec[igrs],grd,extraparams,
                                                        returntt=returntt)
            end
        end

    elseif extraparams.parallelkind==:sharedmem
        nth = Threads.nthreads()
        grpsrc = distribsrcs(nsrc,nth)
        nchu = size(grpsrc,1)

        if returntt
            Threads.@threads for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                ttime[igrs],ttpicks[igrs] = ttforwsomesrc(vel,coordsrc[igrs,:],
                                                          coordrec[igrs],grd,extraparams,
                                                          returntt=returntt)
            end
        else
            Threads.@threads for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                ttpicks[igrs] = ttforwsomesrc(vel,coordsrc[igrs,:],
                                              coordrec[igrs],grd,extraparams,
                                              returntt=returntt)
            end
        end

    elseif extraparams.parallelkind==:serial
        if returntt
            ttime,ttpicks = ttforwsomesrc(vel,coordsrc,coordrec,grd,extraparams,
                                          returntt=returntt)
        else
            ttpicks = ttforwsomesrc(vel,coordsrc,coordrec,grd,extraparams,
                                    returntt=returntt)
        end
    end

    if returntt
        return ttpicks,ttime
    end
    return ttpicks
end

#######################################################

"""
$(TYPEDSIGNATURES)

  Compute the forward problem for a group of sources.
"""
function ttforwsomesrc(vel::Array{Float64,N},coordsrc::AbstractMatrix{Float64},
                       coordrec::AbstractVector{Array{Float64,2}},grd::G,
                       extrapars::ExtraParams ; returntt::Bool=false ) where {N, G<:AbstractGridEik}

    nsrc = size(coordsrc,1)
    ttpicksGRPSRC = Vector{Vector{Float64}}(undef,nsrc)
    for i=1:nsrc
        curnrec = size(coordrec[i],1)
        ttpicksGRPSRC[i] = Vector{Float64}(undef, curnrec)
    end

    fmmvars = createFMMvars(grd,amIcoarsegrid=true,
                            refinearoundsrc=extrapars.refinearoundsrc)

    if returntt
        ttGRPSRC = Vector{Array{Float64,N}}(undef,nsrc)
    end

    for s=1:nsrc
        ttFMM_hiord!(fmmvars,vel,view(coordsrc,s,:),grd,extrapars)

        recs_s = coordrec[s]
        picks_s = ttpicksGRPSRC[s]
        @inbounds for i=1:size(recs_s,1)
            picks_s[i] = interpolate_receiver(fmmvars.ttime,grd,view(recs_s,i,:))
        end

        if returntt
            ttGRPSRC[s] = copy(fmmvars.ttime)
        end
    end

    if returntt
        return ttGRPSRC,ttpicksGRPSRC
    end
    return ttpicksGRPSRC
end

######################################################

function createFMMvars(grd::AbstractGridEik2D;
                       amIcoarsegrid::Bool,
                       refinearoundsrc::Bool)
    n1,n2 = grd.grsize
    return FMMVars2D(n1,n2,amIcoarsegrid=amIcoarsegrid,
                     refinearoundsrc=refinearoundsrc)
end

function createFMMvars(grd::AbstractGridEik3D;
                       amIcoarsegrid::Bool,
                       refinearoundsrc::Bool)
    n1,n2,n3 = grd.grsize
    return FMMVars3D(n1,n2,n3,amIcoarsegrid=amIcoarsegrid,
                     refinearoundsrc=refinearoundsrc)
end

#######################################################

ttFMM_hiord!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},src::AbstractVector{Float64},grd::AbstractGridEik,
             extrapars::ExtraParams ) where N = ttFMM_hiord!(fmmvars,vel,src,grd,nothing,extrapars)

function ttFMM_hiord!(fmmvars::F,vel::Array{Float64,N},src::AbstractVector{Float64},grd::G,
                      adjvars::A,extrapars::ExtraParams ) where {N, F<:AbstractFMMVars, G<:AbstractGridEik, A<:Union{AbstractAdjointVars,Nothing}}

    dodiscradj = (adjvars !== nothing)
    @assert N == length(grd.grsize)

    fill!(fmmvars.ttime, typemax(Float64))
    fill!(fmmvars.status, 0x00)

    if dodiscradj
        adjvars.lastcomputedtt[] = 0
        adjvars.naccinit[] = 0
        fill!(adjvars.codeDeriv, Int8(0))
    end

    if fmmvars.refinearoundsrc && !dodiscradj
        runrefinementaroundsrc!(fmmvars,vel,src,grd,adjvars,extrapars)
    elseif fmmvars.refinearoundsrc && dodiscradj
        fmmvars_fine,adjvars_fine,grd_fine,srcrefvars = runrefinementaroundsrc!(fmmvars,vel,src,grd,
                                                                                adjvars,extrapars)
    else
        initnorefsrc(fmmvars,vel,src,grd,adjvars)
    end

    ttFMM_core!(fmmvars,vel,grd,adjvars)

    if fmmvars.refinearoundsrc && dodiscradj
        return fmmvars_fine,adjvars_fine,grd_fine,srcrefvars
    end
    return
end

#######################################################

function runrefinementaroundsrc!(fmmvars::F,vel::Array{Float64,N},
                                 xyzsrc::AbstractVector{Float64},
                                 grd::G,
                                 adjvars::A,
                                 extrapars::ExtraParams) where {N, F<:AbstractFMMVars, G<:AbstractGridEik, A<:Union{AbstractAdjointVars,Nothing}}

    dodiscradj = (adjvars !== nothing)

    grd_fine,srcrefvars = createfinegrid(grd,xyzsrc,vel,extrapars.grdrefpars)

    fmmvars_fine = createFMMvars(grd_fine,amIcoarsegrid=false,refinearoundsrc=false)
    fill!(fmmvars_fine.ttime, typemax(Float64))
    fill!(fmmvars_fine.status, 0x00)

    if dodiscradj
        adjvars_fine = createAdjointVars(size(srcrefvars.velcart_fine))
    else
        adjvars_fine = nothing
    end

    sourceboxloctt!(fmmvars_fine,srcrefvars.velcart_fine,xyzsrc,grd_fine)
    ## the coarse grid needs the source position too (for the stencil selection)
    setsrcidxpos!(fmmvars.srcidxpos, grd, xyzsrc)

    ttFMM_core!(fmmvars_fine,srcrefvars.velcart_fine,grd_fine,adjvars_fine,
                fmmvars_coarse=fmmvars, adjvars_coarse=adjvars,
                srcrefvars=srcrefvars)

    if dodiscradj
        return fmmvars_fine,adjvars_fine,grd_fine,srcrefvars
    end
    return
end

###########################################################################

function initnorefsrc(fmmvars::AbstractFMMVars,vel::Array{Float64,N},
                      src::AbstractVector{Float64},
                      grd::AbstractGridEik,
                      adjvars::Union{AbstractAdjointVars,Nothing}) where N
    sourceboxloctt!(fmmvars,vel,src,grd)
    return
end

##################################################################

"""
$(TYPEDSIGNATURES)

 Higher order (2nd) fast marching method in 2D and 3D using traditional stencils on regular grid.
"""
function ttFMM_core!(fmmvars::FMMVars2D,vel::Array{Float64,2},grd::G,
                     adjvars::A ;
                     fmmvars_coarse::FC=nothing,
                     adjvars_coarse::AC=nothing,
                     srcrefvars::SR=nothing) where {G<:AbstractGridEik2D,
                                                    A<:Union{AdjointVars2D,Nothing},
                                                    FC<:Union{FMMVars2D,Nothing},
                                                    AC<:Union{AdjointVars2D,Nothing},
                                                    SR<:Union{AbstractSrcRefinVars,Nothing}}

    isthisrefinementsrc = (srcrefvars !== nothing)
    if isthisrefinementsrc
        @assert !fmmvars.refinearoundsrc "ttFMM_core!(): Inconsistency: isthisrefinementsrc and fmmvars.refinearoundsrc are both true."
        downscalefactor = srcrefvars.downscalefactor
        ijkorigincoarse = srcrefvars.ijkorigincoarse
        out1_min, out2_min = srcrefvars.outijk_min
        out1_max, out2_max = srcrefvars.outijk_max
        grsize_coarse = size(fmmvars_coarse.ttime)
    end

    dodiscradj = (adjvars !== nothing)
    ijksrc = fmmvars.srcboxpar.ijksrc
    naccinit = size(ijksrc,1)

    n1, n2 = grd.grsize
    totnpts = n1 * n2
    status = fmmvars.status
    ttime  = fmmvars.ttime
    bheap  = fmmvars.bheap
    bheap.Nh[] = 0

    if dodiscradj
        adjvars.naccinit[] = naccinit
        adjvars.lastcomputedtt[] = naccinit
        lfmm2grid = adjvars.lfmm2grid
        @inbounds for l=1:naccinit
            i = ijksrc[l,1]
            j = ijksrc[l,2]
            lfmm2grid[l] = cart2lin(i, j, (n1, n2))
        end
    end

    if isthisrefinementsrc
        max_coa = (cld(n1, downscalefactor) + 2) * (cld(n2, downscalefactor) + 2)
        ijksrc_coarse = Matrix{Int64}(undef, max_coa, 2)
        counter_ijksrccoarse = 1
        @inbounds for l=1:naccinit
            i = ijksrc[l,1]
            j = ijksrc[l,2]
            oncoa, ij_coa = isacoarsegridnode(i, j, downscalefactor, ijkorigincoarse)
            if oncoa
                curpthan = cart2lin(i, j, (n1, n2))
                pthan_coarse = cart2lin(ij_coa[1], ij_coa[2], grsize_coarse)
                fmmvars_coarse.ttime[pthan_coarse]  = ttime[curpthan]
                fmmvars_coarse.status[pthan_coarse] = status[curpthan]
                ijksrc_coarse[counter_ijksrccoarse, 1] = ij_coa[1]
                ijksrc_coarse[counter_ijksrccoarse, 2] = ij_coa[2]
                counter_ijksrccoarse += 1
                if dodiscradj
                    adjvars.onhpoints[l] = true
                end
            end
        end
    end

    neigh2D = ((1, 0), (0, 1), (-1, 0), (0, -1))

    ## Construct INITIAL narrow band
    @inbounds for l=1:naccinit
        il = ijksrc[l,1]
        jl = ijksrc[l,2]
        for (di, dj) in neigh2D
            ci = il + di
            cj = jl + dj
            if ci < 1 || ci > n1 || cj < 1 || cj > n2
                continue
            end
            curpthan = cart2lin(ci, cj, (n1, n2))
            if status[curpthan] == 0x00
                tmptt, cd1, cd2 = calcttpt_2ndord_2D(fmmvars, vel, grd, ci, cj)
                insert_minheap!(bheap, tmptt, curpthan)
                status[curpthan] = 0x01
                if dodiscradj
                    adjvars.codeDeriv[curpthan, 1] = cd1
                    adjvars.codeDeriv[curpthan, 2] = cd2
                end
            end
        end
    end

    ## source position in grid-index coordinates (for straddling stencils)
    ξsrc1 = fmmvars.srcidxpos[1]
    ξsrc2 = fmmvars.srcidxpos[2]

    ## Main FMM loop (pre-allocate batch buffer once outside loop)
    accpt_ls = Vector{NTuple{2,Int64}}(undef, 128)
    firstwarning = true
    node = naccinit

    @inbounds for _ = 1:(totnpts - naccinit)
        if bheap.Nh[] < 1
            break
        end

        sameminval = true
        npopped = 0

        while sameminval
            if bheap.Nh[] < 1
                break
            end
            node += 1

            acchan, tmptt = pop_minheap!(bheap)
            sameminval = (bheap.Nh[] >= 1) && (topval_heap(bheap)[1] == tmptt)

            ai, aj = lin2cart2D(acchan, (n1, n2))
            status[acchan] = 0x02
            ttime[acchan] = tmptt

            if dodiscradj
                adjvars.lfmm2grid[node] = acchan
                adjvars.lastcomputedtt[] = node
            end

            if isthisrefinementsrc
                oncoa, ij_coa = isacoarsegridnode(ai, aj, downscalefactor, ijkorigincoarse)
                if oncoa
                    pthan_coarse = cart2lin(ij_coa[1], ij_coa[2], grsize_coarse)
                    fmmvars_coarse.ttime[pthan_coarse]  = tmptt
                    fmmvars_coarse.status[pthan_coarse] = 0x02
                    ijksrc_coarse[counter_ijksrccoarse, 1] = ij_coa[1]
                    ijksrc_coarse[counter_ijksrccoarse, 2] = ij_coa[2]
                    counter_ijksrccoarse += 1
                    if dodiscradj
                        adjvars.onhpoints[node] = true
                    end
                end

                hit_edge = ((ai == 1) & (!out1_min)) | ((aj == 1) & (!out2_min)) |
                           ((ai == n1) & (!out1_max)) | ((aj == n2) & (!out2_max))
                if hit_edge
                    if counter_ijksrccoarse <= 1
                        if firstwarning
                            @warn("Traveltime hitting the borders but not the coarse grid, continuing.")
                            firstwarning = false
                        end
                        continue
                    end
                    fmmvars_coarse.srcboxpar.ijksrc = ijksrc_coarse[1:(counter_ijksrccoarse - 1), :]
                    return
                end
            end

            npopped += 1
            if npopped > length(accpt_ls)
                resize!(accpt_ls, 2 * length(accpt_ls))
            end
            accpt_ls[npopped] = (ai, aj)
        end

        for ipop = 1:npopped
            ai, aj = accpt_ls[ipop]

            ## If the accepted point lies on one of the grid lines enclosing the
            ##  source, recompute the narrow-band node two steps away across the
            ##  source, whose (straddling) stencil may just have become complete.
            ##  This makes the result independent of the acceptance order of the
            ##  two points of that stencil (see eikutils.jl).
            for (ci, cj) in ((acrosssrcnode(ξsrc1, ai), aj), (ai, acrosssrcnode(ξsrc2, aj)))
                if ci < 1 || ci > n1 || cj < 1 || cj > n2
                    continue
                end
                curpthan = cart2lin(ci, cj, (n1, n2))
                if status[curpthan] == 0x01
                    tmptt, cd1, cd2 = calcttpt_2ndord_2D(fmmvars, vel, grd, ci, cj)
                    update_node_minheap!(bheap, tmptt, curpthan)
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                    end
                end
            end

            for (di, dj) in neigh2D
                ci = ai + di
                cj = aj + dj
                if ci < 1 || ci > n1 || cj < 1 || cj > n2
                    continue
                end
                curpthan = cart2lin(ci, cj, (n1, n2))
                st = status[curpthan]
                if st == 0x00
                    tmptt, cd1, cd2 = calcttpt_2ndord_2D(fmmvars, vel, grd, ci, cj)
                    insert_minheap!(bheap, tmptt, curpthan)
                    status[curpthan] = 0x01
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                    end
                elseif st == 0x01
                    tmptt, cd1, cd2 = calcttpt_2ndord_2D(fmmvars, vel, grd, ci, cj)
                    update_node_minheap!(bheap, tmptt, curpthan)
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                    end
                end
            end
        end
    end

    return
end

function ttFMM_core!(fmmvars::FMMVars3D,vel::Array{Float64,3},grd::G,
                     adjvars::A ;
                     fmmvars_coarse::FC=nothing,
                     adjvars_coarse::AC=nothing,
                     srcrefvars::SR=nothing) where {G<:AbstractGridEik3D,
                                                    A<:Union{AdjointVars3D,Nothing},
                                                    FC<:Union{FMMVars3D,Nothing},
                                                    AC<:Union{AdjointVars3D,Nothing},
                                                    SR<:Union{AbstractSrcRefinVars,Nothing}}

    isthisrefinementsrc = (srcrefvars !== nothing)
    if isthisrefinementsrc
        @assert !fmmvars.refinearoundsrc "ttFMM_core!(): Inconsistency: isthisrefinementsrc and fmmvars.refinearoundsrc are both true."
        downscalefactor = srcrefvars.downscalefactor
        ijkorigincoarse = srcrefvars.ijkorigincoarse
        out1_min, out2_min, out3_min = srcrefvars.outijk_min
        out1_max, out2_max, out3_max = srcrefvars.outijk_max
        grsize_coarse = size(fmmvars_coarse.ttime)
    end

    dodiscradj = (adjvars !== nothing)
    ijksrc = fmmvars.srcboxpar.ijksrc
    naccinit = size(ijksrc,1)

    n1, n2, n3 = grd.grsize
    totnpts = n1 * n2 * n3
    status = fmmvars.status
    ttime  = fmmvars.ttime
    bheap  = fmmvars.bheap
    bheap.Nh[] = 0

    if dodiscradj
        adjvars.naccinit[] = naccinit
        adjvars.lastcomputedtt[] = naccinit
        lfmm2grid = adjvars.lfmm2grid
        @inbounds for l=1:naccinit
            i = ijksrc[l,1]
            j = ijksrc[l,2]
            k = ijksrc[l,3]
            lfmm2grid[l] = cart2lin(i, j, k, (n1, n2, n3))
        end
    end

    if isthisrefinementsrc
        max_coa = (cld(n1, downscalefactor) + 2) * (cld(n2, downscalefactor) + 2) * (cld(n3, downscalefactor) + 2)
        ijksrc_coarse = Matrix{Int64}(undef, max_coa, 3)
        counter_ijksrccoarse = 1
        @inbounds for l=1:naccinit
            i = ijksrc[l,1]
            j = ijksrc[l,2]
            k = ijksrc[l,3]
            oncoa, ijk_coa = isacoarsegridnode(i, j, k, downscalefactor, ijkorigincoarse)
            if oncoa
                curpthan = cart2lin(i, j, k, (n1, n2, n3))
                pthan_coarse = cart2lin(ijk_coa[1], ijk_coa[2], ijk_coa[3], grsize_coarse)
                fmmvars_coarse.ttime[pthan_coarse]  = ttime[curpthan]
                fmmvars_coarse.status[pthan_coarse] = status[curpthan]
                ijksrc_coarse[counter_ijksrccoarse, 1] = ijk_coa[1]
                ijksrc_coarse[counter_ijksrccoarse, 2] = ijk_coa[2]
                ijksrc_coarse[counter_ijksrccoarse, 3] = ijk_coa[3]
                counter_ijksrccoarse += 1
                if dodiscradj
                    adjvars.onhpoints[l] = true
                end
            end
        end
    end

    neigh3D = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1))

    ## Construct INITIAL narrow band
    @inbounds for l=1:naccinit
        il = ijksrc[l,1]
        jl = ijksrc[l,2]
        kl = ijksrc[l,3]
        for (di, dj, dk) in neigh3D
            ci = il + di
            cj = jl + dj
            ck = kl + dk
            if ci < 1 || ci > n1 || cj < 1 || cj > n2 || ck < 1 || ck > n3
                continue
            end
            curpthan = cart2lin(ci, cj, ck, (n1, n2, n3))
            if status[curpthan] == 0x00
                tmptt, cd1, cd2, cd3 = calcttpt_2ndord_3D(fmmvars, vel, grd, ci, cj, ck)
                insert_minheap!(bheap, tmptt, curpthan)
                status[curpthan] = 0x01
                if dodiscradj
                    adjvars.codeDeriv[curpthan, 1] = cd1
                    adjvars.codeDeriv[curpthan, 2] = cd2
                    adjvars.codeDeriv[curpthan, 3] = cd3
                end
            end
        end
    end

    ## source position in grid-index coordinates (for straddling stencils)
    ξsrc1 = fmmvars.srcidxpos[1]
    ξsrc2 = fmmvars.srcidxpos[2]
    ξsrc3 = fmmvars.srcidxpos[3]

    ## Main FMM loop (pre-allocate batch buffer once outside loop)
    accpt_ls = Vector{NTuple{3,Int64}}(undef, 128)
    firstwarning = true
    node = naccinit

    @inbounds for _ = 1:(totnpts - naccinit)
        if bheap.Nh[] < 1
            break
        end

        sameminval = true
        npopped = 0

        while sameminval
            if bheap.Nh[] < 1
                break
            end
            node += 1

            acchan, tmptt = pop_minheap!(bheap)
            sameminval = (bheap.Nh[] >= 1) && (topval_heap(bheap)[1] == tmptt)

            ai, aj, ak = lin2cart3D(acchan, (n1, n2, n3))
            status[acchan] = 0x02
            ttime[acchan] = tmptt

            if dodiscradj
                adjvars.lfmm2grid[node] = acchan
                adjvars.lastcomputedtt[] = node
            end

            if isthisrefinementsrc
                oncoa, ijk_coa = isacoarsegridnode(ai, aj, ak, downscalefactor, ijkorigincoarse)
                if oncoa
                    pthan_coarse = cart2lin(ijk_coa[1], ijk_coa[2], ijk_coa[3], grsize_coarse)
                    fmmvars_coarse.ttime[pthan_coarse]  = tmptt
                    fmmvars_coarse.status[pthan_coarse] = 0x02
                    ijksrc_coarse[counter_ijksrccoarse, 1] = ijk_coa[1]
                    ijksrc_coarse[counter_ijksrccoarse, 2] = ijk_coa[2]
                    ijksrc_coarse[counter_ijksrccoarse, 3] = ijk_coa[3]
                    counter_ijksrccoarse += 1
                    if dodiscradj
                        adjvars.onhpoints[node] = true
                    end
                end

                hit_edge = ((ai == 1) & (!out1_min)) | ((aj == 1) & (!out2_min)) | ((ak == 1) & (!out3_min)) |
                           ((ai == n1) & (!out1_max)) | ((aj == n2) & (!out2_max)) | ((ak == n3) & (!out3_max))
                if hit_edge
                    if counter_ijksrccoarse <= 1
                        if firstwarning
                            @warn("Traveltime hitting the borders but not the coarse grid, continuing.")
                            firstwarning = false
                        end
                        continue
                    end
                    fmmvars_coarse.srcboxpar.ijksrc = ijksrc_coarse[1:(counter_ijksrccoarse - 1), :]
                    return
                end
            end

            npopped += 1
            if npopped > length(accpt_ls)
                resize!(accpt_ls, 2 * length(accpt_ls))
            end
            accpt_ls[npopped] = (ai, aj, ak)
        end

        for ipop = 1:npopped
            ai, aj, ak = accpt_ls[ipop]

            ## If the accepted point lies on one of the grid planes enclosing the
            ##  source, recompute the narrow-band node two steps away across the
            ##  source, whose (straddling) stencil may just have become complete.
            ##  This makes the result independent of the acceptance order of the
            ##  two points of that stencil (see eikutils.jl).
            for (ci, cj, ck) in ((acrosssrcnode(ξsrc1, ai), aj, ak),
                                 (ai, acrosssrcnode(ξsrc2, aj), ak),
                                 (ai, aj, acrosssrcnode(ξsrc3, ak)))
                if ci < 1 || ci > n1 || cj < 1 || cj > n2 || ck < 1 || ck > n3
                    continue
                end
                curpthan = cart2lin(ci, cj, ck, (n1, n2, n3))
                if status[curpthan] == 0x01
                    tmptt, cd1, cd2, cd3 = calcttpt_2ndord_3D(fmmvars, vel, grd, ci, cj, ck)
                    update_node_minheap!(bheap, tmptt, curpthan)
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                        adjvars.codeDeriv[curpthan, 3] = cd3
                    end
                end
            end

            for (di, dj, dk) in neigh3D
                ci = ai + di
                cj = aj + dj
                ck = ak + dk
                if ci < 1 || ci > n1 || cj < 1 || cj > n2 || ck < 1 || ck > n3
                    continue
                end
                curpthan = cart2lin(ci, cj, ck, (n1, n2, n3))
                st = status[curpthan]
                if st == 0x00
                    tmptt, cd1, cd2, cd3 = calcttpt_2ndord_3D(fmmvars, vel, grd, ci, cj, ck)
                    insert_minheap!(bheap, tmptt, curpthan)
                    status[curpthan] = 0x01
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                        adjvars.codeDeriv[curpthan, 3] = cd3
                    end
                elseif st == 0x01
                    tmptt, cd1, cd2, cd3 = calcttpt_2ndord_3D(fmmvars, vel, grd, ci, cj, ck)
                    update_node_minheap!(bheap, tmptt, curpthan)
                    if dodiscradj
                        adjvars.codeDeriv[curpthan, 1] = cd1
                        adjvars.codeDeriv[curpthan, 2] = cd2
                        adjvars.codeDeriv[curpthan, 3] = cd3
                    end
                end
            end
        end
    end

    return
end

##########################################################################

@inline function _build_fine_to_coarse_axis_map(nfine::Int64, downscalefactor::Int64)
    amap = Vector{Int64}(undef, nfine)
    half_thresh = downscalefactor / 2 + 1
    @inbounds for i_fine = 1:nfine
        di = div(i_fine - 1, downscalefactor)
        ri = i_fine - di * downscalefactor
        amap[i_fine] = (ri >= half_thresh) ? (di + 2) : (di + 1)
    end
    return amap
end

function createfinegrid(grd::G,xyzsrc::AbstractVector{Float64},
                        vel::Array{Float64,N},
                        grdrefpars::GridRefinementPars) where {N, G<:AbstractGridEik}

    downscalefactor = grdrefpars.downscalefactor
    noderadius = grdrefpars.noderadius
    grsize_coarse = size(vel)
    ijksrccorn = findenclosingbox(grd,xyzsrc)

    ijk1coarse = MVector{N,Int64}(undef)
    ijk2coarse = MVector{N,Int64}(undef)
    outijkmin = MVector{N,Bool}(undef)
    outijkmax = MVector{N,Bool}(undef)

    @inbounds for d=1:N
        cmin = minimum(view(ijksrccorn, :, d)) - noderadius
        cmax = maximum(view(ijksrccorn, :, d)) + noderadius
        outijkmin[d] = cmin < 1
        outijkmax[d] = cmax > grsize_coarse[d]
        ijk1coarse[d] = outijkmin[d] ? 1 : cmin
        ijk2coarse[d] = outijkmax[d] ? grsize_coarse[d] : cmax
    end

    grsize_fine = ntuple(d -> (ijk2coarse[d] - ijk1coarse[d]) * downscalefactor + 1, Val(N))
    grsize_window_coarse = ntuple(d -> ijk2coarse[d] - ijk1coarse[d] + 1, Val(N))

    nearneigh_idxcoarse = Vector{Int64}(undef, prod(grsize_fine))
    vel_fine = Array{Float64,N}(undef, grsize_fine)

    if N == 2
        map1 = _build_fine_to_coarse_axis_map(grsize_fine[1], downscalefactor)
        map2 = _build_fine_to_coarse_axis_map(grsize_fine[2], downscalefactor)
        nw1 = grsize_window_coarse[1]
        o1 = ijk1coarse[1] - 1
        o2 = ijk1coarse[2] - 1
        nf1, nf2 = grsize_fine
        irow = 0
        @inbounds for j = 1:nf2
            jc = map2[j]
            j_glob = o2 + jc
            col_off = (jc - 1) * nw1
            for i = 1:nf1
                irow += 1
                ic = map1[i]
                nearneigh_idxcoarse[irow] = ic + col_off
                vel_fine[i, j] = vel[o1 + ic, j_glob]
            end
        end
    elseif N == 3
        map1 = _build_fine_to_coarse_axis_map(grsize_fine[1], downscalefactor)
        map2 = _build_fine_to_coarse_axis_map(grsize_fine[2], downscalefactor)
        map3 = _build_fine_to_coarse_axis_map(grsize_fine[3], downscalefactor)
        nw1, nw2, _ = grsize_window_coarse
        o1 = ijk1coarse[1] - 1
        o2 = ijk1coarse[2] - 1
        o3 = ijk1coarse[3] - 1
        nf1, nf2, nf3 = grsize_fine
        irow = 0
        @inbounds for k = 1:nf3
            kc = map3[k]
            k_glob = o3 + kc
            k_off = (kc - 1) * nw2
            for j = 1:nf2
                jc = map2[j]
                j_glob = o2 + jc
                jk_off = (jc - 1 + k_off) * nw1
                for i = 1:nf1
                    irow += 1
                    ic = map1[i]
                    nearneigh_idxcoarse[irow] = ic + jk_off
                    vel_fine[i, j, k] = vel[o1 + ic, j_glob, k_glob]
                end
            end
        end
    end

    if grd isa Grid2DCart
        xinit = grd.x[ijk1coarse[1]]
        yinit = grd.y[ijk1coarse[2]]
        dh = grd.hgrid / downscalefactor
        grdfine = Grid2DCart(hgrid=dh, cooinit=(xinit, yinit), grsize=grsize_fine)
    elseif grd isa Grid3DCart
        xinit = grd.x[ijk1coarse[1]]
        yinit = grd.y[ijk1coarse[2]]
        zinit = grd.z[ijk1coarse[3]]
        dh = grd.hgrid / downscalefactor
        grdfine = Grid3DCart(hgrid=dh, cooinit=(xinit, yinit, zinit), grsize=grsize_fine)
    elseif grd isa Grid2DSphere
        rinit = grd.r[ijk1coarse[1]]
        θinit = grd.θ[ijk1coarse[2]]
        dr = grd.Δr / downscalefactor
        dθ = grd.Δθ / downscalefactor
        grdfine = Grid2DSphere(Δr=dr, Δθ=dθ, grsize=grsize_fine, cooinit=(rinit, θinit))
    elseif grd isa Grid3DSphere
        rinit = grd.r[ijk1coarse[1]]
        θinit = grd.θ[ijk1coarse[2]]
        φinit = grd.φ[ijk1coarse[3]]
        dr = grd.Δr / downscalefactor
        dθ = grd.Δθ / downscalefactor
        dφ = grd.Δφ / downscalefactor
        grdfine = Grid3DSphere(Δr=dr, Δθ=dθ, Δφ=dφ, grsize=grsize_fine, cooinit=(rinit, θinit, φinit))
    end

    srcrefvars = SrcRefinVars(downscalefactor,
                              Tuple(ijk1coarse),
                              grsize_window_coarse,
                              Tuple(outijkmin), Tuple(outijkmax),
                              nearneigh_idxcoarse, vel_fine)

    return grdfine, srcrefvars
end

###########################################################

@inline gridspacing(grd::Grid2DCart)   = SVector(grd.hgrid, grd.hgrid)
@inline gridspacing(grd::Grid3DCart)   = SVector(grd.hgrid, grd.hgrid, grd.hgrid)
@inline gridspacing(grd::Grid2DSphere) = SVector(grd.Δr, grd.Δθ)
@inline gridspacing(grd::Grid3DSphere) = SVector(grd.Δr, grd.Δθ, grd.Δφ)

@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid2DCart, ijkpt::CartesianIndex{2})
    @inbounds xyzpt[1] = grd.x[ijkpt[1]]
    @inbounds xyzpt[2] = grd.y[ijkpt[2]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid3DCart, ijkpt::CartesianIndex{3})
    @inbounds xyzpt[1] = grd.x[ijkpt[1]]
    @inbounds xyzpt[2] = grd.y[ijkpt[2]]
    @inbounds xyzpt[3] = grd.z[ijkpt[3]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid2DSphere, ijkpt::CartesianIndex{2})
    @inbounds xyzpt[1] = grd.r[ijkpt[1]]
    @inbounds xyzpt[2] = grd.θ[ijkpt[2]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid3DSphere, ijkpt::CartesianIndex{3})
    @inbounds xyzpt[1] = grd.r[ijkpt[1]]
    @inbounds xyzpt[2] = grd.θ[ijkpt[2]]
    @inbounds xyzpt[3] = grd.φ[ijkpt[3]]
    return nothing
end

"""
 Relative tolerance (in grid spacings) within which a source is considered to lie on a
  grid line/plane/node along a given dimension (see `findenclosingbox_with_meta`).
"""
const SRCBUFFER_RELTOL = 1e-2

"""
    setsrcidxpos!(srcidxpos::AbstractVector{Float64}, grd::AbstractGridEik, xyzsrc::AbstractVector)

Store in `srcidxpos` the position of the source in fractional (1-based) grid-index
coordinates. Along dimensions where the source lies within `SRCBUFFER_RELTOL` grid
spacings of a grid line (the "buffered" case of `findenclosingbox_with_meta`) the
position is snapped to that grid line, so that the stencil selection based on it
(see the stencil-selection functions in eikutils.jl) does not change within the
buffered window.
"""
function setsrcidxpos!(srcidxpos::AbstractVector{Float64}, grd::G,
                       xyzsrc::AbstractVector) where {G<:AbstractGridEik}
    grsize = grd.grsize
    xyzinit = grd.cooinit
    gridspac = gridspacing(grd)
    @inbounds for d = 1:length(grsize)
        ξ = (xyzsrc[d] - xyzinit[d]) / gridspac[d]
        inear_d = clamp(round(Int64, ξ) + 1, 1, grsize[d])
        if abs(ξ - Float64(inear_d - 1)) <= SRCBUFFER_RELTOL
            srcidxpos[d] = Float64(inear_d)
        else
            srcidxpos[d] = ξ + 1.0
        end
    end
    return srcidxpos
end

"""
    findenclosingbox_with_meta(grd::AbstractGridEik, xyzsrc::AbstractVector)

Find the enclosing box of grid nodes around `xyzsrc`. When `xyzsrc` lies on (or within
`reltol = 1e-2` grid spacings of) a grid line/plane/node along dimension `d`, include the
symmetric 1-node neighborhood `max(1, i_near - 1) : min(grsize[d], i_near + 1)` along `d`
so that both velocity and source-location sensitivities are well-posed and free of
cell-boundary discontinuities.
"""
function findenclosingbox_with_meta(grd::G, xyzsrc::AbstractVector) where {G<:AbstractGridEik}
    grsize = SVector(grd.grsize...)
    xyzinit = SVector(grd.cooinit...)
    gridspac = gridspacing(grd)
    Ndim = length(grsize)

    reltol = SRCBUFFER_RELTOL
    i_near = MVector{Ndim,Int64}(undef)
    is_buffered = MVector{Ndim,Bool}(undef)
    rmin = MVector{Ndim,Int64}(undef)
    rmax = MVector{Ndim,Int64}(undef)

    @inbounds for d = 1:Ndim
        ξ = (xyzsrc[d] - xyzinit[d]) / gridspac[d]
        inear_d = clamp(round(Int64, ξ) + 1, 1, grsize[d])
        i_near[d] = inear_d
        if abs(ξ - Float64(inear_d - 1)) <= reltol
            is_buffered[d] = true
            rmin[d] = max(1, inear_d - 1)
            rmax[d] = min(grsize[d], inear_d + 1)
        else
            is_buffered[d] = false
            i0 = clamp(floor(Int64, ξ) + 1, 1, grsize[d] - 1)
            rmin[d] = i0
            rmax[d] = i0 + 1
        end
    end

    if Ndim == 2
        Ncorn = (rmax[1] - rmin[1] + 1) * (rmax[2] - rmin[2] + 1)
        ijksrccorn = Matrix{Int64}(undef, Ncorn, 2)
        row = 1
        @inbounds for j = rmin[2]:rmax[2], i = rmin[1]:rmax[1]
            ijksrccorn[row, 1] = i
            ijksrccorn[row, 2] = j
            row += 1
        end
    else
        Ncorn = (rmax[1] - rmin[1] + 1) * (rmax[2] - rmin[2] + 1) * (rmax[3] - rmin[3] + 1)
        ijksrccorn = Matrix{Int64}(undef, Ncorn, 3)
        row = 1
        @inbounds for k = rmin[3]:rmax[3], j = rmin[2]:rmax[2], i = rmin[1]:rmax[1]
            ijksrccorn[row, 1] = i
            ijksrccorn[row, 2] = j
            ijksrccorn[row, 3] = k
            row += 1
        end
    end

    return ijksrccorn, SVector(i_near), SVector(is_buffered)
end

"""
$(TYPEDSIGNATURES)

Find the enclosing box of grid nodes around a given point `xyzsrc`.
"""
function findenclosingbox(grd::G,xyzsrc::AbstractVector)::Matrix{Int64} where {G<:AbstractGridEik}
    ijksrccorn, _, _ = findenclosingbox_with_meta(grd, xyzsrc)
    return ijksrccorn
end

#############################################################

"""
$(TYPEDSIGNATURES)

 Define the "box" of nodes around/including the source.
"""
function sourceboxloctt!(fmmvars::F,vel::Array{Float64,N},srcpos::AbstractVector,
                         grd::G ) where {N, F<:AbstractFMMVars, G<:AbstractGridEik}

    grsize = SVector(grd.grsize...)
    xyzinit = SVector(grd.cooinit...)
    gridspac = gridspacing(grd)

    ## NOTE: a source exactly halfway between grid nodes needs no special treatment
    ##  (e.g., shifting it): the resulting ties in traveltime are harmless because
    ##  the use of 2nd-order stencils straddling the source is decided on geometric
    ##  grounds (see eikutils.jl), which keeps traveltimes continuous w.r.t. the
    ##  source position.
    eff_srcpos = SVector{N,Float64}(ntuple(d -> Float64(srcpos[d]), N))

    ## source position in grid-index coordinates, used for the stencil selection
    setsrcidxpos!(fmmvars.srcidxpos, grd, eff_srcpos)

    ijkcorn, i_near, is_buffered = findenclosingbox_with_meta(grd, eff_srcpos)
    Ncorn = size(ijkcorn, 1)

    srcbox = fmmvars.srcboxpar::SourceBoxParams
    if size(srcbox.ijksrc, 1) != Ncorn
        srcbox.ijksrc      = zeros(Int64, Ncorn, N)
        srcbox.velcorn     = zeros(Float64, Ncorn)
        srcbox.distcorn    = zeros(Float64, Ncorn)
        srcbox.srcweights  = zeros(Float64, Ncorn)
        srcbox.dsrcweights = zeros(Float64, Ncorn, N)
    end

    copyto!(srcbox.ijksrc, ijkcorn)
    @inbounds for d = 1:N
        srcbox.xyzsrc[d] = eff_srcpos[d]
    end

    c0 = MVector{N,Int64}(undef)
    c1 = MVector{N,Int64}(undef)
    phi = MVector{N,Float64}(undef)
    dphi = MVector{N,Float64}(undef)
    @inbounds for d = 1:N
        ξ = clamp((eff_srcpos[d] - xyzinit[d]) / gridspac[d], 0.0, Float64(grsize[d] - 1))
        c0_d = clamp(floor(Int64, ξ) + 1, 1, grsize[d] - 1)
        c0[d] = c0_d
        c1[d] = c0_d + 1
        t = ξ - Float64(c0_d - 1)
        phi[d] = t * t * (3.0 - 2.0 * t)
        dphi[d] = 6.0 * t * (1.0 - t) / gridspac[d]
    end

    w1d = MVector{N,Float64}(undef)
    dw1d = MVector{N,Float64}(undef)
    @inbounds for l = 1:Ncorn
        incell = true
        for d = 1:N
            idx_d = ijkcorn[l, d]
            if idx_d == c0[d]
                w1d[d] = 1.0 - phi[d]
                dw1d[d] = -dphi[d]
            elseif idx_d == c1[d]
                w1d[d] = phi[d]
                dw1d[d] = dphi[d]
            else
                incell = false
                break
            end
        end
        if incell
            wprod = 1.0
            for d = 1:N
                wprod *= w1d[d]
            end
            srcbox.srcweights[l] = wprod
            for r = 1:N
                dwprod = dw1d[r]
                for d = 1:N
                    if d != r
                        dwprod *= w1d[d]
                    end
                end
                srcbox.dsrcweights[l, r] = dwprod
            end
        else
            srcbox.srcweights[l] = 0.0
            for r = 1:N
                srcbox.dsrcweights[l, r] = 0.0
            end
        end
    end

    xyzpt = MVector{N,Float64}(undef)
    slowsrc = 0.0
    @inbounds for l = 1:Ncorn
        ijkpt = N == 2 ? CartesianIndex(ijkcorn[l, 1], ijkcorn[l, 2]) :
                         CartesianIndex(ijkcorn[l, 1], ijkcorn[l, 2], ijkcorn[l, 3])
        gridpointcoords!(xyzpt, grd, ijkpt)
        dist_l = distance2points(grd, xyzpt, eff_srcpos)
        vel_l = vel[ijkpt]
        srcbox.velcorn[l] = vel_l
        srcbox.distcorn[l] = dist_l
        slowsrc += srcbox.srcweights[l] / vel_l
    end

    any_buf = any(is_buffered)
    @inbounds for l = 1:Ncorn
        ijkpt = N == 2 ? CartesianIndex(ijkcorn[l, 1], ijkcorn[l, 2]) :
                         CartesianIndex(ijkcorn[l, 1], ijkcorn[l, 2], ijkcorn[l, 3])
        dist_l = srcbox.distcorn[l]
        vel_l = srcbox.velcorn[l]
        fmmvars.ttime[ijkpt] = 0.5 * dist_l * (slowsrc + 1.0 / vel_l)

        is_apex = any_buf
        if is_apex
            for d = 1:N
                if is_buffered[d] && ijkcorn[l, d] != i_near[d]
                    is_apex = false
                    break
                end
            end
        end
        fmmvars.status[ijkpt] = is_apex ? 0x03 : 0x02
    end

    return
end
