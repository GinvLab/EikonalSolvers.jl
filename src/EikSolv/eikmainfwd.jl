

#######################################################
##        Eikonal forward 2D                         ## 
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
                       grd::AbstractGridEik,
                       coordsrc::Array{Float64,2},
                       coordrec::Vector{Array{Float64,2}} ;
                       returntt::Bool=false,
                       extraparams::Union{ExtraParams,Nothing}=nothing ) where N
        
    if extraparams==nothing
        extraparams =  ExtraParams()
    end

    @assert 2<=ndims(vel)<=3
    @assert all(vel.>0.0)
    checksrcrecposition(grd,coordsrc,coordrec)

    # init some arrays
    nsrc = size(coordsrc,1)
    ttpicks = Vector{Vector{Float64}}(undef,nsrc)
    # for i=1:nsrc
    #     curnrec = size(coordrec[i],1) 
    #     ttpicks[i] = zeros(curnrec)
    # end

   
    if returntt
        # return traveltime array and picks at receivers
        #ttime = [zeros(grddims...) for i=1:nsrc]
        ttime = Vector{Array{Float64}}(undef,nsrc) 
    end

    
    if extraparams.parallelkind==:distribmem
        ##====================================
        ## Distributed memory
        ##====================
        nw = nworkers()
        grpsrc = distribsrcs(nsrc,nw)
        nchu = size(grpsrc,1)
        ## array of workers' ids
        wks = workers()

        if returntt 
            # return traveltime picks at receivers and at all grid points 
            @sync for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                @async ttime[igrs],ttpicks[igrs] = remotecall_fetch(ttforwsomesrc,wks[s],
                                                                    vel,coordsrc[igrs,:],
                                                                    coordrec[igrs],grd,extraparams,
                                                                    returntt=returntt)
            end
        else
            # return ONLY traveltime picks at receivers 
            @sync for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                @async ttpicks[igrs] = remotecall_fetch(ttforwsomesrc,wks[s],
                                                        vel,coordsrc[igrs,:],
                                                        coordrec[igrs],grd,extraparams,
                                                        returntt=returntt)
            end
        end

        
    elseif extraparams.parallelkind==:sharedmem
        ##====================================
        ## Shared memory
        ##====================
        nth = Threads.nthreads()
        grpsrc = distribsrcs(nsrc,nth)
        nchu = size(grpsrc,1)      

        if returntt            
            # return both traveltime picks at receivers and at all grid points
            Threads.@threads for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                ttime[igrs],ttpicks[igrs] = ttforwsomesrc(vel,coordsrc[igrs,:],
                                                          coordrec[igrs],grd,extraparams,
                                                          returntt=returntt )
            end

        else
            # return ONLY traveltime picks at receivers
            Threads.@threads for s=1:nchu
                igrs = grpsrc[s,1]:grpsrc[s,2]
                ttpicks[igrs] = ttforwsomesrc(vel,coordsrc[igrs,:],
                                              coordrec[igrs],grd,extraparams,
                                              returntt=returntt )
            end
        end


    elseif extraparams.parallelkind==:serial
        ##====================================
        ## Serial run
        ##====================
        if returntt            
            # return both traveltime picks at receivers and at all grid points
            ttime,ttpicks = ttforwsomesrc(vel,coordsrc,coordrec,grd,extraparams,
                                          returntt=returntt )
        else
            # return ONLY traveltime picks at receivers
            ttpicks = ttforwsomesrc(vel,coordsrc,coordrec,grd,extraparams,
                                    returntt=returntt )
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
function ttforwsomesrc(vel::Array{Float64,N},coordsrc::Array{Float64,2},
                       coordrec::Vector{Array{Float64,2}},grd::AbstractGridEik,
                       extrapars::ExtraParams ; returntt::Bool=false ) where N
    
    nsrc = size(coordsrc,1)
    # init some arrays
    ttpicksGRPSRC = Vector{Vector{Float64}}(undef,nsrc)
    for i=1:nsrc
        curnrec = size(coordrec[i],1) 
        ttpicksGRPSRC[i] = zeros(curnrec)
    end

    ## pre-allocate ttime and status arrays plus the binary heap
    fmmvars = createFMMvars(grd,amIcoarsegrid=true,
                            refinearoundsrc=extrapars.refinearoundsrc)
                            

    ## pre-allocate discrete adjoint variables
    ##  No adjoint calculations
    ## adjvars = nothing

    if returntt
        ttGRPSRC = Vector{Array{Float64}}(undef,nsrc) #zeros(n1,n2,nsrc)
    end

    ## group of pre-selected sources
    for s=1:nsrc    
        ## run the FMM forward
        ttFMM_hiord!(fmmvars,vel,coordsrc[s,:],grd,extrapars)

        ## interpolate at receivers positions
        for i=1:size(coordrec[s],1)
            #  view !!
            #ttpicksGRPSRC[s][i] = bilinear_interp( fmmvars.ttime,grd,view(coordrec[s],i,:) )
            ttpicksGRPSRC[s][i] = interpolate_receiver( fmmvars.ttime,grd,view(coordrec[s],i,:) )
        end

        if returntt
            ## Compute traveltime and interpolation at receivers in one go for parallelization
            ttGRPSRC[s] = copy(fmmvars.ttime) ## copy!!!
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
    fmmvars = FMMVars2D(n1,n2,amIcoarsegrid=true,
                        refinearoundsrc=refinearoundsrc)
    return fmmvars
end

function createFMMvars(grd::AbstractGridEik3D;
                       amIcoarsegrid::Bool,
                       refinearoundsrc::Bool)
    n1,n2,n3 = grd.grsize
    fmmvars = FMMVars3D(n1,n2,n3,amIcoarsegrid=true,
                        refinearoundsrc=refinearoundsrc)
    return fmmvars
end

#######################################################

# Default constructor for forward calculations (adjvars=nothing)
ttFMM_hiord!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},src::AbstractVector{Float64},grd::AbstractGridEik,
             extrapars::ExtraParams ) where N = ttFMM_hiord!(fmmvars,vel,src,grd,nothing,extrapars)

##----------------------------------

# Fast marching computations
function ttFMM_hiord!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},src::AbstractVector{Float64},grd::AbstractGridEik,
                      adjvars::Union{AbstractAdjointVars,Nothing},extrapars::ExtraParams ) where N
    
    if adjvars==nothing
        dodiscradj=false
    else
        dodiscradj=true
    end

    Ndim = ndims(vel)
    @assert Ndim==length(grd.grsize)

    ##==================================================##
    ###
    ###  Init FMM arrays
    ###  
    ## Time array
    ##
    # max possible val for type of ttime
    fmmvars.ttime .= typemax(eltype(fmmvars.ttime)) 
    ##
    ## Status of nodes
    ##
    fmmvars.status .= 0   ## set all to far
    ##==================================================

    ##==================================================
    if dodiscradj
        ##
        ##  Init discrete adjoint stuff
        ##
        nxyz = prod(grd.grsize)
        ## Initialize size of derivative matrices as full nxyz*nxyz,
        ##   then rows corresponding to "source" points will be removed
        ##   later on
        ##
        for i=1:Ndim
            adjvars.fmmord.Deriv[i].Nsize .= MVector(nxyz,nxyz)
            adjvars.fmmord.Deriv[i].lastrowupdated[] = 0
            adjvars.fmmord.Deriv[i].Nnnz[] = 0
        end
        adjvars.fmmord.onsrccols .= false
        adjvars.fmmord.onhpoints .= false
        # for safety, zeroes the traveltime
        adjvars.fmmord.ttime .= -1.0 #0.0
        # init the valued of last ttime computed
        adjvars.fmmord.lastcomputedtt[] = 0
        # for safety, zeroes the codes for derivatives
        adjvars.codeDeriv .= 0
    end
    ##==================================================
    
    if fmmvars.refinearoundsrc && dodiscradj==false
        ##===================================================
        ## 
        ## DO refinement around the source, NO adjoint run  
        ##
        ##===================================================
        # fmmvars_fine,adjvars_fine need to be *re-allocated* for each source
        #  because the size of the grid may change when hitting borders, etc.
        runrefinementaroundsrc!(fmmvars,vel,src,grd,adjvars,extrapars)


    elseif fmmvars.refinearoundsrc && dodiscradj
        ##===================================================
        ## 
        ## DO refinement around the source and adjoint run    
        ##
        ##===================================================
        # fmmvars_fine,adjvars_fine need to be *re-allocated* for each source
        #  because the SIZE of the grid may CHANGE when hitting borders, etc.
        fmmvars_fine,adjvars_fine,grd_fine,srcrefvars = runrefinementaroundsrc!(fmmvars,vel,src,grd,
                                                                                adjvars,extrapars)
    
    else        
        ##================================================
        ## 
        ## NO refinement around the source, init stuff      
        ##
        ##================================================
        initnorefsrc(fmmvars,vel,src,grd,adjvars)

    end

    ##=========================================
    ## 
    ## Run main simulation (coarse grid)
    ##
    ##=========================================
    ttFMM_core!( fmmvars,vel,grd,adjvars )

    if fmmvars.refinearoundsrc && dodiscradj 
        return fmmvars_fine,adjvars_fine,grd_fine,srcrefvars
    end
    
    return
end

#######################################################

function runrefinementaroundsrc!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},
                                 xyzsrc::AbstractVector{Float64},
                                 grd::AbstractGridEik,
                                 adjvars::Union{AbstractAdjointVars,Nothing},
                                 extrapars::ExtraParams) where N
                              
    if adjvars==nothing
        dodiscradj=false
    else
        dodiscradj=true
    end

    if typeof(grd)==Grid2DCart || typeof(grd)==Grid2DSphere 
        Ndim = 2
    elseif typeof(grd)==Grid3DCart || typeof(grd)==Grid3DSphere
        Ndim = 3        
    end
    
    ##==================================================
    ## create the refined grid
    grd_fine,srcrefvars = createfinegrid(grd,xyzsrc,vel,
                                         extrapars.grdrefpars)

    ## pre-allocate ttime and status arrays plus the binary heap
    fmmvars_fine = createFMMvars(grd_fine,amIcoarsegrid=false,
                                 refinearoundsrc=false)                           
    
    ##==================================================
    # init ttime 
    inittt = typemax(eltype(fmmvars_fine.ttime))
    fmmvars_fine.ttime .= inittt
    # Status of nodes
    fmmvars_fine.status .= 0   ## set all to far

    ##==================================================
    if dodiscradj
        ## pre-allocate adjoint variables for the fine grid
        adjvars_fine = createAdjointVars(size(srcrefvars.velcart_fine))
        ##
        ##  discrete adjoint: init stuff
        ## 
        for i=1:Ndim
            adjvars_fine.fmmord.Deriv[i].lastrowupdated[] = 0
            adjvars_fine.fmmord.Deriv[i].Nnnz[] = 0
        end
        adjvars_fine.fmmord.onsrccols .= false
        adjvars_fine.fmmord.onhpoints .= false
        # for safety, zeroes the traveltime
        adjvars_fine.fmmord.ttime .= -1.0
        # init the valued of last ttime computed
        adjvars_fine.fmmord.lastcomputedtt[] = 0
        # for safety, zeroes the codes for derivatives
        adjvars_fine.codeDeriv .= 0

    else
        adjvars_fine = nothing

    end
    ##==================================================
    ## source location, etc.
    sourceboxloctt!(fmmvars_fine,srcrefvars.velcart_fine,xyzsrc,grd_fine)

    ##==================================================================
    ## Run forward simulation (FMM) within the FINE grid
    #ijsrc_coarse = ttFMM_core!(fmmvars_fine,vel_fine,grd_fine,ijsrc_fine,adjvars_fine,
    ttFMM_core!(fmmvars_fine,srcrefvars.velcart_fine,grd_fine,adjvars_fine,
                fmmvars_coarse=fmmvars, adjvars_coarse=adjvars,
                srcrefvars=srcrefvars)
         
    ##==================================================================
    if dodiscradj
        return fmmvars_fine,adjvars_fine,grd_fine,srcrefvars
    else
        return 
    end
end

###########################################################################

function initnorefsrc(fmmvars::AbstractFMMVars,vel::Array{Float64,N},
                      src::AbstractVector{Float64},
                      grd::AbstractGridEik,
                      adjvars::Union{AbstractAdjointVars,Nothing}) where N

    ## source location, etc.      
    sourceboxloctt!(fmmvars,vel,src,grd)

    return 
end

##################################################################

"""
$(TYPEDSIGNATURES)

 Higher order (2nd) fast marching method in 2D using traditional stencils on regular grid. 
"""
function ttFMM_core!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},grd::AbstractGridEik,
                     adjvars::Union{AbstractAdjointVars,Nothing} ;
                     fmmvars_coarse::Union{AbstractFMMVars,Nothing}=nothing,
                     adjvars_coarse::Union{AbstractAdjointVars,Nothing}=nothing,
                     srcrefvars::Union{AbstractSrcRefinVars,Nothing}=nothing) where N
                   

    if srcrefvars==nothing
        isthisrefinementsrc = false
    else
        isthisrefinementsrc = true
    end
                     
    if isthisrefinementsrc
        @assert fmmvars.refinearoundsrc==false "ttFMM_core!(): Inconsistency: isthisrefinementsrc and fmmvars.refinearoundsrc are both true."
    end
    if isthisrefinementsrc
        downscalefactor = srcrefvars.downscalefactor
        ijkorigincoarse = srcrefvars.ijkorigincoarse
        outijk_min = srcrefvars.outijk_min
        outijk_max = srcrefvars.outijk_max
    end

    if adjvars==nothing
        dodiscradj=false
    else
        dodiscradj=true
    end    

    ##----------------------------------------------------------------------
    ## fmmvars.srcboxpar.ijksrc can be a field of either
    ##  - a SrcRefinVars if we are in the coarse grid with no refinement,
    ##     or in the fine grid
    ##  - a SourcePtsFromFineGrid if we are in the coarse grid after the
    ##     FMM has been already run in the fine grid (multiple source points)
    ##
    ijksrc = fmmvars.srcboxpar.ijksrc

    ## number of accepted points       
    naccinit = size(ijksrc,1)  

    ## Establish a mapping between linear and Cartesian indexing 
    grsize = grd.grsize
    totnpts = prod(grsize)
    ND = ndims(vel)
    @assert ND==N
    
    ##======================================================
    # MVector size needs to be know at compile time, so...
    # a 2D point
    curptijk = MVector{ND,Int64}(undef)
    accptijk = MVector{ND,Int64}(undef)
    # derivative codes
    idD = MVector{ND,Int64}(undef)

    if ND==2
        # neighboring points
        neigh = SA[ 1  0;
                    0  1;
                   -1  0;
                    0 -1]
 
    elseif ND==3
        # neighboring points
        neigh = SA[ 1  0  0;
                    0  1  0;
                    0  0  1;
                   -1  0  0;
                    0 -1  0;
                    0  0 -1]
    end   

    ##=========================================
    if dodiscradj
        ## number of accepted points       
        naccinit = size(ijksrc,1)
        ## total number of traveltimes computed so far
        adjvars.fmmord.lastcomputedtt[] = naccinit

        # discrete adjoint: first visited points in FMM order
        ttfirstpts = Vector{Float64}(undef,naccinit)
        for l=1:naccinit
            #i,j = 
            curptijk .= ijksrc[l,:]
            # get the linear index/handle 
            curpthan = cart2lin(curptijk,grsize)
            # ttime 
            ttij = fmmvars.ttime[curpthan]
            # store initial points' FMM order
            ttfirstpts[l] = ttij
        end
        # sort according to arrival time
        spidx = sortperm(ttfirstpts)

        # store the first accepted points' order
        for p=1:naccinit
            # ordered index
            l = spidx[p]
            # go from cartesian (i,j) to linear
            curptijk .= ijksrc[l,:]
            # get the linear index/handle 
            curpthan = cart2lin(curptijk,grsize)
            # adj stuff
            adjvars.idxconv.lfmm2grid[l] = curpthan
            
            ######################################
            # store arrival time for first points in FMM order
            ttgrid = fmmvars.ttime[curpthan]
            adjvars.fmmord.ttime[l] = ttgrid

            ##======================================================
            ##  We are on a source node
            ##================================
            # add true for this point being on src
            adjvars.fmmord.onsrccols[l] = true
            # remove one row because of point being on source!
            for d=1:ND
                adjvars.fmmord.Deriv[d].Nsize[1] -= 1
            end
        end
    end # if dodiscradj
    ##======================================================

     
    ##======================================================
    ## Only while running in the fine grid
    ##======================================================
    if isthisrefinementsrc
        # init source indices array and some counters
        ijksrc_coarse = Matrix{Int64}(undef,totnpts,ND)
        counter_ijksrccoarse::Int64 = 1
        counter_adjcoarse::Int64 = 1

        for l=1:naccinit
            curptijk .= ijksrc[l,:]
            oncoa,ijk_coarse = isacoarsegridnode(curptijk,downscalefactor,ijkorigincoarse)

            if oncoa
                # get the linear index/handle 
                curpthan = cart2lin(curptijk,grsize)
                pthan_coarse = cart2lin(ijk_coarse,size(fmmvars_coarse.ttime))
                # update stuff
                fmmvars_coarse.ttime[pthan_coarse]  = fmmvars.ttime[curpthan]
                fmmvars_coarse.status[pthan_coarse] = fmmvars.status[curpthan]
                ijksrc_coarse[counter_ijksrccoarse,:] .= ijk_coarse
                ## update counter
                counter_ijksrccoarse += 1

                if dodiscradj
                    ## next line on FINE grid:
                    adjvars.fmmord.onhpoints[l] = true
                end
            end
        end
    end
    ##======================================================

    ######################################################
    ## init FMM 
    ######################################################
                
    ##-----------------------------------------
    ## Construct INITIAL narrow band
    for l=1:naccinit ##

        for ne=1:size(neigh,1) ## four potential neighbors
            #
            curptijk .= ijksrc[l,:] .+ neigh[ne,:]
            # get the linear index/handle 
            curpthan = cart2lin(curptijk,grsize)

            ## if the point is out of bounds skip this iteration
            #if (i>n1) || (i<1) || (j>n2) || (j<1)
            if any(curptijk.<1) || any(curptijk.>grsize)
                continue
            end
            
                
            if fmmvars.status[curpthan]==0 ## far

                ## add tt of point to binary heap and give handle
                tmptt = calcttpt_2ndord!(fmmvars,vel,grd,curptijk,idD)                              
                # insert into heap
                insert_minheap!(fmmvars.bheap,tmptt,curpthan)
                # change status, add to narrow band
                fmmvars.status[curpthan]=1

                if dodiscradj
                    # codes of chosen derivatives for adjoint
                    adjvars.codeDeriv[curpthan,:] .= idD
                end
                              
            end ## if fmmvars.status[i,j]==0 ## far
        end ## for ne=1:size(neigh,1)
    end
        

    ######################################################
    ## main FMM loop
    ######################################################
    firstwarning=true
    node = naccinit

    for iter=1:totnpts-naccinit  #naccinit+1:totnpts ## <<<<===| CHECK !!!!

        ## if no top left exit the game...
        if fmmvars.bheap.Nh[]<1
            break
        end

        ##===================================
        ##
        ##  Loop over same min values
        ##    (pop all at the same time...)
        ##
        maxnpop = 128 ## Arbitrary number...???
        accptijk_ls = MMatrix{maxnpop,ND,Int64}(undef)
        sameminval = true
        npopped::Int64 = 0

        while sameminval

            ##
            ## Update node index/counter!
            ##  ( starts from naccinit+1 )
            node += 1
            
            ## if no top left exit the game...
            if fmmvars.bheap.Nh[]<1
                break
            end
            
            # pop value from min-heap
            acchan,tmptt = pop_minheap!(fmmvars.bheap)
            # check if there are other values with same tt
            if topval_heap(fmmvars.bheap)[1] == tmptt
                sameminval = true
            else
                sameminval = false
            end
            # get the indices
            lin2cart!(acchan,grsize,accptijk)
            # set status to accepted
            fmmvars.status[acchan] = 2 # 2=accepted
            # set traveltime of the new accepted point
            fmmvars.ttime[acchan] = tmptt

            ##===================================
            # Discrete adjoint stuff
            if dodiscradj
                # store the linear index of FMM order
                adjvars.idxconv.lfmm2grid[node] = acchan #cart2lin(accptijk,grsize)
                # store arrival time for first points in FMM order
                adjvars.fmmord.ttime[node] = tmptt
                ## total number of traveltimes computed so far
                adjvars.fmmord.lastcomputedtt[] = node 
            end
           
            ##======================================================
            ## Are we running a refinement around the source? If so, 
            ##    UPDATE the COARSE GRID
            ##======================================================
            if isthisrefinementsrc
                oncoa,ijk_coarse = isacoarsegridnode(accptijk,downscalefactor,ijkorigincoarse)

                if oncoa
                    # get the linear index/handle 
                    pthan_coarse = cart2lin(ijk_coarse,size(fmmvars_coarse.status))
                    # update stuff
                    fmmvars_coarse.ttime[pthan_coarse]  = fmmvars.ttime[acchan]
                    fmmvars_coarse.status[pthan_coarse] = fmmvars.status[acchan]
                    ijksrc_coarse[counter_ijksrccoarse,:] .= ijk_coarse
                    
                    ## update counter
                    counter_ijksrccoarse += 1
                    
                    if dodiscradj
                        ## next line on FINE grid
                        adjvars.fmmord.onhpoints[node] = true ## adjvars of FINE grid
                        # Discrete adjoint on COARSE grid
                        # go from cartesian (i,j) to linear
                        adjvars_coarse.idxconv.lfmm2grid[counter_adjcoarse] = pthan_coarse
                        # store arrival time for first points in FMM order
                        adjvars_coarse.fmmord.ttime[counter_adjcoarse] = fmmvars.ttime[acchan]
                        ## update counter
                        counter_adjcoarse += 1
                    end
                end

                ##########################################################
                ##
                ## If the the accepted point is on the edge of the
                ##  fine grid, stop computing and jump to coarse grid
                ##
                ##########################################################
                #if (ia==1 && !outxmin) || (ia==n1 && !outxmax) || (ja==1 && !outymin) || (ja==n2 && !outymax)
                ## outijkmin/max determine if we are touching the edges of the model
                if (any(accptijk.==1 .&& .!outijk_min)) || (any(accptijk.==grsize .&& .!outijk_max))
                    
                    ## Prevent the difficult case of traveltime hitting the borders but
                    ##   not the coarse grid, which would produce an empty "statuscoarse" and an empty "ttimecoarse".
                    ## Probably needs a better fix..."
                    if count(fmmvars_coarse.status.>0)<1
                        if firstwarning
                            @warn("Traveltime hitting the borders but not the coarse grid, continuing.")
                            firstwarning=false
                        end
                        continue
                    end

                    ##==============================================================
                    ##  Create the derivative matrices before quitting (sparse)
                    if dodiscradj
                        createsparsederivativematrices!(grd,adjvars,fmmvars.status)
                    end
                    ##==============================================================

                    ## delete current narrow band to avoid problems when returned to coarse grid
                    fmmvars_coarse.status[fmmvars_coarse.status.==1] .= 0

                    ###############################################
                    ##  Save SOURCE points for the COARSE grid!
                    ##############################################
                    ## re-allocate srcboxpar.ijksrc of type SourcePtsFromFineGrid (mutable struct)
                    fmmvars_coarse.srcboxpar.ijksrc = ijksrc_coarse[1:counter_ijksrccoarse-1,:]

                    return 
                end
                
            end # if isthisrefinementsrc      
            ##===================================
            
            npopped += 1
            accptijk_ls[npopped,:] .= accptijk

        end ## while sameminval
        ##===================================
 

        #############################################
        ## loop over all the popped points
        for ipop=1:npopped

            ##===========================================
            ## try all neighbors of newly accepted point
            for ne=1:size(neigh,1)
                #
                curptijk .= accptijk_ls[ipop,:] .+ neigh[ne,:]
                # get the linear index/handle 
                curpthan = cart2lin(curptijk,grsize)

                ## if the point is out of bounds skip this iteration
                #if (i>n1) || (i<1) || (j>n2) || (j<1)
                if any(curptijk.<1) || any(curptijk.>grsize)
                    continue
                end

    
                if fmmvars.status[curpthan]==0 ## far, active
                    
                    ## add tt of point to binary heap and give handle
                    tmptt = calcttpt_2ndord!(fmmvars,vel,grd,curptijk,idD)
                    # insert new point into min-heap
                    insert_minheap!(fmmvars.bheap,tmptt,curpthan)
                    # change status, add to narrow band
                    fmmvars.status[curpthan]=1

                    if dodiscradj
                        # codes of chosen derivatives for adjoint
                        adjvars.codeDeriv[curpthan,:] .= idD
                    end

                elseif fmmvars.status[curpthan]==1 ## narrow band                

                    # update the traveltime for this point
                    tmptt = calcttpt_2ndord!(fmmvars,vel,grd,curptijk,idD)
                    # update the traveltime for this point in the heap
                    update_node_minheap!(fmmvars.bheap,tmptt,curpthan)

                    if dodiscradj
                        # codes of chosen derivatives for adjoint
                        adjvars.codeDeriv[curpthan,:] .= idD
                    end

                end ## if far or active
            end # for ne=1:size(neigh,1)
       end # for ipop=1:npoppts
    end # for iter=totnpts-naccinit

    ##======================================================
    if dodiscradj
        createsparsederivativematrices!(grd,adjvars,fmmvars.status)
    end # if dodiscradj
    ##======================================================
    
    return 
end

##################################################################

function createsparsederivativematrices!(grd::AbstractGridEik,
                                         adjvars::AbstractAdjointVars,
                                         status::Array{UInt8,N}) where N

    # pre-determine derivative coefficients for positive codes (0,+1,+2)
    if typeof(grd)==Grid2DCart
        simtype = :cartesian
        Ndim = 2
        n1,n2 = grd.grsize
        npts = n1*n2
        hgrid = grd.hgrid
        #allcoeff = [[-1.0/hgrid, 1.0/hgrid], [-3.0/(2.0*hgrid), 4.0/(2.0*hgrid), -1.0/(2.0*hgrid)]]
        allcoeff = Vector{CoeffDerivCartesian}(undef,Ndim)
        allcoeff[1] = CoeffDerivCartesian( MVector(-1.0/hgrid,
                                                   1.0/hgrid), 
                                           MVector(-3.0/(2.0*hgrid),
                                                   4.0/(2.0*hgrid),
                                                   -1.0/(2.0*hgrid)) )
        # coefficients along X are the same than along Y
        allcoeff[2] = allcoeff[1]

    elseif typeof(grd)==Grid2DSphere
        simtype = :spherical
        Ndim = 2
        n1,n2 = grd.grsize
        npts = n1*n2
        Δr = grd.Δr
        Δθ = grd.Δθ
        ## DEG to RAD !!!!
        Δarc = [grd.r[i] * deg2rad(Δθ) for i=1:n1]
        # coefficients
        coe_r_1st = MVector(-1.0/Δr,  1.0/Δr)
        coe_r_2nd = MVector(-3.0/(2.0*Δr),  4.0/(2.0*Δr), -1.0/(2.0*Δr) )
        coe_θ_1st = [-1.0./Δarc  1.0./Δarc] 
        coe_θ_2nd = [-3.0./(2.0.*Δarc)  4.0./(2.0.*Δarc)  -1.0./(2.0.*Δarc)] 

        allcoeff = Vector{CoeffDerivSpherical2D}(undef,Ndim)
        allcoeff[1] = CoeffDerivSpherical2D( coe_r_1st, coe_r_2nd )
        allcoeff[2] = CoeffDerivSpherical2D( coe_θ_1st, coe_θ_2nd )

    elseif typeof(grd)==Grid3DCart
        simtype = :cartesian
        Ndim = 3
        n1,n2,n3 = grd.grsize
        npts = n1*n2*n3
        hgrid = grd.hgrid
        #allcoeff = [[-1.0/hgrid, 1.0/hgrid], [-3.0/(2.0*hgrid), 4.0/(2.0*hgrid), -1.0/(2.0*hgrid)]]
        allcoeff = Vector{CoeffDerivCartesian}(undef,Ndim)
        allcoeff[1]= CoeffDerivCartesian( MVector(-1.0/hgrid,
                                                 1.0/hgrid), 
                                         MVector(-3.0/(2.0*hgrid),
                                                 4.0/(2.0*hgrid),
                                                 -1.0/(2.0*hgrid)) )
        # coefficients along X are the same than along Y and Z
        allcoeff[2] = allcoeff[1]
        allcoeff[3] = allcoeff[1]
        

    elseif typeof(grd)==Grid3DSphere

        error("createsparsederivativematrices!(): Not yet implemented for Grid3DSphere.")

    end

    ##--------------------------------------------------------
    ## pre-compute the mapping between fmm and original order
    
    nptsonsrc = count(adjvars.fmmord.onsrccols)
    #nptsonh   = count(adjvars.fmmord.onhpoints)

    for i=1:npts
        # ifm = index from fast marching ordering
        ifm = adjvars.idxconv.lfmm2grid[i]
        if ifm==0
            # ifm is zero = end of indices for fmm ordering [lfmm2grid=zeros(Int64,nxyz)]
            Nnnzsteps = i-1
            # remove rows corresponding to points in the source region
            for d=1:Ndim
                adjvars.fmmord.Deriv[d].Nsize[1] = Nnnzsteps - nptsonsrc
                adjvars.fmmord.Deriv[d].Nsize[2] = Nnnzsteps
            end
            break
        end
        adjvars.idxconv.lgrid2fmm[ifm] = i
    end

    ##
    ## Set the derivative operators in FMM order, skipping source points onwards
    ## 
    ##   From adjvars.fmmord.vecDx.lastrowupdated[]+1 onwards because some rows might have already
    ##   been updated above and the CSR format used here requires to add rows in sequence to
    ##   avoid expensive re-allocations
    #startloop = adjvars.fmmord.vecDx.lastrowupdated[]+1
    #startloop = count(adjvars.fmmord.onsrccols)+1
    nptsfixedtt = count(adjvars.fmmord.onsrccols )

    ## init MVectors as 3D even if we are in the 2D case, only
    ##   the first indices will be used...
    ijkpt = MVector{Ndim,Int64}(undef)
    ijkpt .= 0
    colinds = MVector(0,0,0) # 3 elem because max stencil length is 3
    colvals = MVector(0.0,0.0,0.0) # 3 elem because max stencil length is 3
    idxperm = MVector(0,0,0) # 3 elem because max stencil length is 3

    #for irow=startloop:n12
    axis = (:X, :Y, :Z)
    for irow=1:adjvars.fmmord.Deriv[1].Nsize[1]

        for d=1:Ndim
            # compute the coefficients for X,Y,Z derivatives
            setcoeffderiv!(adjvars.fmmord.Deriv[d],status,irow,adjvars.idxconv,
                           adjvars.codeDeriv,allcoeff[d],ijkpt,
                           colinds,colvals,idxperm,nptsfixedtt,
                           axis=axis[d],simtype=simtype)
        end

    end

    return
end

##########################################################################

function createfinegrid(grd::AbstractGridEik,xyzsrc::AbstractVector{Float64},
                        vel::Array{Float64,N},
                        grdrefpars::GridRefinementPars) where N

    if typeof(grd)==Grid2DCart || typeof(grd)==Grid3DCart 
        simtype=:cartesian
    elseif typeof(grd)==Grid2DSphere || typeof(grd)==Grid3DSphere
        simtype=:spherical
    end
    
    downscalefactor = grdrefpars.downscalefactor 
    noderadius = grdrefpars.noderadius 
    Ndim = ndims(vel)

    ## find indices of closest node to source in the "big" array
    ## ix, iy will become the center of the refined grid
    if simtype==:cartesian
        grsize_coarse = size(vel)
        ijksrccorn = findenclosingbox(grd,xyzsrc)
            
    elseif simtype==:spherical
        # n1_coarse,n2_coarse,n3_coarse = grd.nr,grd.nθ,grd.φ
        # ixsrcglob,iysrcglob = findclosestnode_sph(xyzsrc[1],xyzsrc[2],xyzsrc[3],
        #                                           grd.rinit,grd.θinit,grd.φinit,
        #                                           grd.Δr,grd.Δθ,grd.Δφ)
        grsize_coarse = size(vel)
        ijksrccorn = findenclosingbox(grd,xyzsrc)
    end
    
    ##
    ## Define chunck of coarse grid
    ##
    ijk1coarsevirtual = MVector{Ndim,Int64}(undef)
    ijk2coarsevirtual = MVector{Ndim,Int64}(undef)
    outijkmin = MVector{Ndim,Bool}(undef)
    outijkmax = MVector{Ndim,Bool}(undef)

    ijk1coarsevirtual = MVector{Ndim,Int64}(undef)
    ijk2coarsevirtual = MVector{Ndim,Int64}(undef)
    for d=1:Ndim
        ijk1coarsevirtual[d] = minimum(ijksrccorn[:,d]) - noderadius
        ijk2coarsevirtual[d] = maximum(ijksrccorn[:,d]) + noderadius
    end

    # if hitting borders
    ijk1coarse = MVector{Ndim,Int64}(undef)
    ijk2coarse = MVector{Ndim,Int64}(undef)
    for d=1:Ndim
        # define outijk...
        outijkmin[d] = ijk1coarsevirtual[d] < 1
        outijkmax[d] = ijk2coarsevirtual[d] > grsize_coarse[d]
        # reset ijk1coarse, etc. following outijkmin/max
        outijkmin[d] ? ijk1coarse[d]=1  : ijk1coarse[d]=ijk1coarsevirtual[d]
        outijkmax[d] ? ijk2coarse[d]=grsize_coarse[d] : ijk2coarse[d]=ijk2coarsevirtual[d]
    end

    ##
    ## Refined grid parameters
    ##
    grsize_fine = Tuple((ijk2coarse.-ijk1coarse).*downscalefactor.+1)
    
    ##
    ## Get the vel around the source on the coarse grid
    ##
    velcoarsegrd = view(vel,[ijk1coarse[d]:ijk2coarse[d] for d=1:Ndim]...)    
    #velcoarsegrd = view(vel,i1coarse:i2coarse,j1coarse:j2coarse)    

    ##
    ## Nearest neighbor interpolation for velocity on finer grid
    ##
    grsize_window_coarse = Tuple(ijk2coarse.-ijk1coarse.+1)
    # n1_window_coarse = i2coarse-i1coarse+1
    # n2_window_coarse = j2coarse-j1coarse+1

    #nearneigh_oper = spzeros(n1_fine*n2_fine, n1_window_coarse*n2_window_coarse)
    nearneigh_oper = spzeros(prod(grsize_fine), prod(grsize_window_coarse))
    nearneigh_idxcoarse = zeros(Int64,size(nearneigh_oper,1))


    caind = CartesianIndices(grsize_fine)
    linind_fine = LinearIndices(grsize_fine)
    linind_coarse = LinearIndices(grsize_window_coarse)
    i_coarse = MVector{Ndim,Int64}(undef)
    Nax = ndims(caind)

    for ci_fine in caind
        # loop over dimensions
        for d=1:Nax
            i_fine = ci_fine[d]
            di=div(i_fine-1,downscalefactor)
            ri=i_fine - di*downscalefactor
            i_coarse[d] = ri>=downscalefactor/2+1 ? di+2 : di+1           
        end

        irow = linind_fine[ci_fine]
        jcol = linind_coarse[CartesianIndex(i_coarse...)]
        nearneigh_oper[irow,jcol] = 1.0     

        # track column index for gradient calculations
        nearneigh_idxcoarse[irow] = jcol

    end

    ##--------------------------------------------------
    ## get the interpolated velocity for the fine grid
    tmp_vel_fine = nearneigh_oper * vec(velcoarsegrd)
    vel_fine = reshape(tmp_vel_fine,grsize_fine...)

    if simtype==:cartesian
        if Ndim==2
            # set origin of the fine grid
            xinit = grd.x[ijk1coarse[1]]
            yinit = grd.y[ijk1coarse[2]]
            dh = grd.hgrid/downscalefactor
            # fine grid
            grdfine = Grid2DCart(hgrid=dh,cooinit=(xinit,yinit),
                                 grsize=grsize_fine)

        elseif Ndim==3
            # set origin of the fine grid
            xinit = grd.x[ijk1coarse[1]]
            yinit = grd.y[ijk1coarse[2]]
            zinit = grd.z[ijk1coarse[3]]
            dh = grd.hgrid/downscalefactor
            # fine grid
            grdfine = Grid3DCart(hgrid=dh,cooinit=(xinit,yinit,zinit),
                                 grsize=grsize_fine)
        end

    elseif simtype==:spherical
        
        if Ndim==2
            # set origin of the fine grid
            rinit = grd.r[ijk1coarse[1]]
            θinit = grd.θ[ijk1coarse[2]]
            dr = grd.Δr/downscalefactor
            dθ = grd.Δθ/downscalefactor
            # fine grid
            grdfine = Grid2DSphere(Δr=dr,Δθ=dθ,grsize=grsize_fine,cooinit=(rinit,θinit))

        elseif Ndim==3
            
            error("createfinegrid(): spherical coordinates in 3D still work in progress...")
            
        end
    end

    ##
    srcrefvars = SrcRefinVars(downscalefactor,
                              Tuple(ijk1coarse),
                              Tuple(outijkmin),Tuple(outijkmax),
                              nearneigh_oper,nearneigh_idxcoarse,vel_fine)

    return grdfine,srcrefvars
end

###########################################################


@inline gridspacing(grd::Grid2DCart)   = SVector(grd.hgrid, grd.hgrid)
@inline gridspacing(grd::Grid3DCart)   = SVector(grd.hgrid, grd.hgrid, grd.hgrid)
@inline gridspacing(grd::Grid2DSphere) = SVector(grd.Δr, grd.Δθ)
@inline gridspacing(grd::Grid3DSphere) = SVector(grd.Δr, grd.Δθ, grd.Δφ)

@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid2DCart, ijkpt::CartesianIndex{2})
    xyzpt[1] = grd.x[ijkpt[1]]
    xyzpt[2] = grd.y[ijkpt[2]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid3DCart, ijkpt::CartesianIndex{3})
    xyzpt[1] = grd.x[ijkpt[1]]
    xyzpt[2] = grd.y[ijkpt[2]]
    xyzpt[3] = grd.z[ijkpt[3]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid2DSphere, ijkpt::CartesianIndex{2})
    xyzpt[1] = grd.r[ijkpt[1]]
    xyzpt[2] = grd.θ[ijkpt[2]]
    return nothing
end
@inline function gridpointcoords!(xyzpt::AbstractVector{Float64}, grd::Grid3DSphere, ijkpt::CartesianIndex{3})
    xyzpt[1] = grd.r[ijkpt[1]]
    xyzpt[2] = grd.θ[ijkpt[2]]
    xyzpt[3] = grd.φ[ijkpt[3]]
    return nothing
end

"""
    findenclosingbox_with_meta(grd::AbstractGridEik, xyzsrc::AbstractVector)

Find the enclosing box of grid nodes around `xyzsrc`. When `xyzsrc` lies on (or within
`reltol = 1e-2` grid spacings of) a grid line/plane/node along dimension `d`, include the
symmetric 1-node neighborhood `max(1, i_near - 1) : min(grsize[d], i_near + 1)` along `d`
so that both velocity and source-location sensitivities are well-posed and free of
cell-boundary discontinuities.
"""
function findenclosingbox_with_meta(grd::AbstractGridEik, xyzsrc::AbstractVector)
    grsize = SVector(grd.grsize...)
    xyzinit = SVector(grd.cooinit...)
    gridspac = gridspacing(grd)
    Ndim = length(xyzsrc)

    reltol = 1e-2
    i_near = MVector{Ndim,Int64}(undef)
    is_buffered = MVector{Ndim,Bool}(undef)
    ranges = Vector{UnitRange{Int64}}(undef, Ndim)

    for d = 1:Ndim
        ξ = (xyzsrc[d] - xyzinit[d]) / gridspac[d]
        inear_d = clamp(round(Int64, ξ) + 1, 1, grsize[d])
        i_near[d] = inear_d
        if abs(ξ - Float64(inear_d - 1)) <= reltol
            is_buffered[d] = true
            ranges[d] = max(1, inear_d - 1):min(grsize[d], inear_d + 1)
        else
            is_buffered[d] = false
            i0 = clamp(floor(Int64, ξ) + 1, 1, grsize[d] - 1)
            ranges[d] = i0:(i0 + 1)
        end
    end

    Ncorn = prod(length, ranges)
    ijksrccorn = Matrix{Int64}(undef, Ncorn, Ndim)
    if Ndim == 2
        row = 1
        for j in ranges[2], i in ranges[1]
            ijksrccorn[row, 1] = i
            ijksrccorn[row, 2] = j
            row += 1
        end
    elseif Ndim == 3
        row = 1
        for k in ranges[3], j in ranges[2], i in ranges[1]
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
function findenclosingbox(grd::AbstractGridEik,xyzsrc::AbstractVector)::AbstractMatrix{<:Int}
    ijksrccorn, _, _ = findenclosingbox_with_meta(grd, xyzsrc)
    return ijksrccorn
end

#############################################################

"""
$(TYPEDSIGNATURES)

 Define the "box" of nodes around/including the source.
"""
function sourceboxloctt!(fmmvars::AbstractFMMVars,vel::Array{Float64,N},srcpos::AbstractVector,
                         grd::AbstractGridEik ) where N

    Ndim = length(srcpos)
    grsize = SVector(grd.grsize...)
    xyzinit = SVector(grd.cooinit...)
    gridspac = gridspacing(grd)

    ## If the source is halfway between grid points along any dimension,
    ## shift it slightly (with distinct per-axis factors) so FMM heap ties
    ## along symmetry lines/planes do not drop multi-dimensional derivatives.
    eff_srcpos = Vector{Float64}(undef, Ndim)
    issrchalfway = MVector{Ndim,Bool}(undef)
    halfway_factors = SA[1.0e-4, 1.37e-4, 1.73e-4]
    for d = 1:Ndim
        ξ_raw = (srcpos[d] - xyzinit[d]) / gridspac[d]
        frac = ξ_raw - floor(ξ_raw)
        if abs(frac - 0.5) <= 6e-5
            issrchalfway[d] = true
            eff_srcpos[d] = clamp(srcpos[d] + halfway_factors[d] * gridspac[d],
                                  xyzinit[d], xyzinit[d] + (grsize[d] - 1) * gridspac[d])
        else
            issrchalfway[d] = false
            eff_srcpos[d] = srcpos[d]
        end
    end
    if any(issrchalfway)
        whichdir = findall(issrchalfway)
        srcshift = 1e-4 * minimum(gridspac)
        @warn "sourceboxloctt(): Shifting the source position along dimension(s) $(whichdir) by ~$(round(srcshift,sigdigits=3)) [1e-4*grd.hgrid] "
    end

    ## Get the enclosing box (with symmetric neighborhood when on/near grid nodes/lines)
    ijkcorn, i_near, is_buffered = findenclosingbox_with_meta(grd, eff_srcpos)
    Ncorn = size(ijkcorn, 1)

    if size(fmmvars.srcboxpar.ijksrc, 1) != Ncorn
        fmmvars.srcboxpar.ijksrc      = zeros(Int64, Ncorn, Ndim)
        fmmvars.srcboxpar.velcorn     = zeros(Float64, Ncorn)
        fmmvars.srcboxpar.distcorn    = zeros(Float64, Ncorn)
        fmmvars.srcboxpar.srcweights  = zeros(Float64, Ncorn)
        fmmvars.srcboxpar.dsrcweights = zeros(Float64, Ncorn, Ndim)
    end

    fmmvars.srcboxpar.ijksrc .= ijkcorn
    fmmvars.srcboxpar.xyzsrc .= eff_srcpos

    ## Compute C1-smooth cubic Hermite interpolation weights for slowness at the source.
    ## On a grid node t_d = 0 or 1, phi'(t_d) = 0, weight = 1 at the source node and 0 elsewhere.
    c0 = MVector{Ndim,Int64}(undef)
    c1 = MVector{Ndim,Int64}(undef)
    phi = MVector{Ndim,Float64}(undef)
    dphi = MVector{Ndim,Float64}(undef)
    for d = 1:Ndim
        ξ = clamp((eff_srcpos[d] - xyzinit[d]) / gridspac[d], 0.0, Float64(grsize[d] - 1))
        c0_d = clamp(floor(Int64, ξ) + 1, 1, grsize[d] - 1)
        c0[d] = c0_d
        c1[d] = c0_d + 1
        t = ξ - Float64(c0_d - 1)
        phi[d] = t * t * (3.0 - 2.0 * t)
        dphi[d] = 6.0 * t * (1.0 - t) / gridspac[d]
    end

    w1d = MVector{Ndim,Float64}(undef)
    dw1d = MVector{Ndim,Float64}(undef)
    for l = 1:Ncorn
        incell = true
        for d = 1:Ndim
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
            for d = 1:Ndim
                wprod *= w1d[d]
            end
            fmmvars.srcboxpar.srcweights[l] = wprod
            for r = 1:Ndim
                dwprod = dw1d[r]
                for d = 1:Ndim
                    if d != r
                        dwprod *= w1d[d]
                    end
                end
                fmmvars.srcboxpar.dsrcweights[l, r] = dwprod
            end
        else
            fmmvars.srcboxpar.srcweights[l] = 0.0
            for r = 1:Ndim
                fmmvars.srcboxpar.dsrcweights[l, r] = 0.0
            end
        end
    end

    ## Corner velocities and distances from source
    xyzpt = MVector{Ndim,Float64}(undef)
    slowsrc = 0.0
    for l = 1:Ncorn
        ijkpt = CartesianIndex(Tuple(ijkcorn[l, :]))
        gridpointcoords!(xyzpt, grd, ijkpt)
        dist_l = distance2points(grd, xyzpt, eff_srcpos)
        vel_l = vel[ijkpt]
        fmmvars.srcboxpar.velcorn[l] = vel_l
        fmmvars.srcboxpar.distcorn[l] = dist_l
        slowsrc += fmmvars.srcboxpar.srcweights[l] / vel_l
    end

    ## Set traveltime using path-averaged slowness 0.5 * (1/v_src + 1/v_s) * d_s,
    ## and mark source-aligned apex/ridge nodes with status = 3 (accepted for 1st-order,
    ## excluded as 2nd-order back-nodes so 2nd-order stencils do not cross the source cone).
    for l = 1:Ncorn
        ijkpt = CartesianIndex(Tuple(ijkcorn[l, :]))
        dist_l = fmmvars.srcboxpar.distcorn[l]
        vel_l = fmmvars.srcboxpar.velcorn[l]
        fmmvars.ttime[ijkpt] = 0.5 * dist_l * (slowsrc + 1.0 / vel_l)

        is_apex = any(is_buffered)
        if is_apex
            for d = 1:Ndim
                if is_buffered[d] && ijkcorn[l, d] != i_near[d]
                    is_apex = false
                    break
                end
            end
        end
        fmmvars.status[ijkpt] = is_apex ? UInt8(3) : UInt8(2)
    end

    return
end 

#############################################
