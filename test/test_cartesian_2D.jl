
#####################################################

function test_fwdtt_2D_constvel()

    Ntests = 4
    Ndim = 2
    
    maxerr = Vector{Float64}(undef,Ntests)

    # Create a grid and a velocity model
    grd = Grid2DCart(hgrid=250.0,cooinit=(0.0,0.0),grsize=(111,121))
    nx,ny = grd.grsize

    coordsrcs = [[grd.hgrid+grd.x[nx÷2]  grd.hgrid+grd.y[ny÷2]],
                 [grd.hgrid/2+grd.x[nx÷2]  grd.hgrid/2+grd.y[ny÷2]]]

    tolerr = [0.032895,
              0.022000,
              0.053850,
              0.026170]

    tolnorm = [2.37,
               1.60,
               5.15, #3.24,
               2.14] #1.53]               

    r=0
    for coordsrc in coordsrcs

        for refinearoundsrc in [false,true]
            
            extrapars = ExtraParams(refinearoundsrc=refinearoundsrc)
            
            #--------------------------------------
            ## Traveltime forward
            #printstyled("  Traveltime $(Ndim)-D vs. analytical solution (constant velocity), refin.=$refinearoundsrc.\n",bold=true,color=:cyan)

            constvelmod = 2500.0 .* ones(nx,ny)
            coordrec = [[grd.x[2] grd.y[3]]]
            
            _,ttime = eiktraveltime(constvelmod,grd,coordsrc,coordrec,
                                    returntt=true,extraparams=extrapars)
            
            # analytical solution for constant velocity
            xsrc,ysrc=coordsrc[1,1],coordsrc[1,2]
            ttanalconstvel = zeros(nx,ny)
            diffttanalconstvel = zeros(nx,ny)
            for j=1:ny
                for i=1:nx
                    ttanalconstvel[i,j] = sqrt((grd.x[i]-xsrc)^2+(grd.y[j]-ysrc)^2)/constvelmod[i,j]
                    diffttanalconstvel[i,j] = ttime[1][i,j] - ttanalconstvel[i,j]
                end
            end

            r+=1
            maxerr = maximum(abs.(diffttanalconstvel))
            normerr = norm(abs.(diffttanalconstvel))

            # @show maxerr, tolerr[r]
            # @show normerr, tolnorm[r]

            @test all( (maxerr <= tolerr[r], normerr<=tolnorm[r]) )
        end
    end
    
    return 
end

#############################################


function analyticalsollingrad2D(grd::Grid2DCart,xsrcpos::Float64,ysrcpos::Float64)
    ##################################
    ## linear gradient of velocity
    nx,ny = grd.grsize

    ## source must be *on* the top surface
    #@show ysrcpos
    @assert (ysrcpos == 0.0)

    # position of the grid nodes
    xgridpos = grd.x #[(i-1)*grd.hgrid for i=1:nx] .+ grd.xinit
    ygridpos = grd.y #[(i-1)*grd.hgrid for i=1:ny] .+ grd.yinit
    # base velocity
    vel0 = 2.0
    # gradient of velociy
    gr = 0.05
    ## construct the 2D velocity model
    velmod = zeros(nx,ny) 
    for i=1:nx
        velmod[i,:] = vel0 .+ gr .* (ygridpos .- ysrcpos)
    end

    # https://pubs.geoscienceworld.org/books/book/1011/lessons-in-seismic-computing
    # Lesson No. 41: Linear Distribution of Velocity—V. The Wave-Fronts 

    ## Analytic solution
    ansol2d  = zeros(nx,ny)
    for j=1:ny, i=1:nx
        x = xgridpos[i]-xsrcpos
        h = ygridpos[j]-ysrcpos
        ansol2d[i,j] = 1/gr * acosh( 1 + (gr^2*(x^2+h^2))/(2*vel0*velmod[i,j]) )
    end
    return ansol2d,velmod
end

########################################################f

function test_fwdtt_2D_lingrad()

    
    Ntests = 4
    Ndim = 2
    
    maxerr = Vector{Float64}(undef,Ntests)

    tolerr = [1.95,
              2.65,
              2.65,
              2.65]

    tolnorm = [67.0,
               67.5,
               182.0,
               76.0]
                  
    #--------------------------------------
    # Create a grid and a velocity model
    grd = Grid2DCart(hgrid=15.0,cooinit=(0.0,0.0),grsize=(111,121))
    nx,ny = grd.grsize

    #########################
    # Analytical solution
    #
    ## source must be *on* the top surface for analytic solution
    coordsrcs = [[grd.x[end÷2]+grd.hgrid  0.0],
                 [grd.x[end÷2]+0.253*grd.hgrid  0.0]]

    coordrec = [[2.0 3.0]]

    r=0
    for coordsrc in coordsrcs

        ansol2d,velanaly = analyticalsollingrad2D(grd,coordsrc[1,1],coordsrc[1,2])

        for refinearoundsrc in [false,true]
            
            extrapars = ExtraParams(refinearoundsrc=refinearoundsrc)

            _,ttime = eiktraveltime(velanaly,grd,coordsrc,coordrec,
                                    returntt=true,extraparams=extrapars)

            r+=1
            maxerr = maximum(abs.(ttime[1].-ansol2d))
            normerr = norm(abs.(ttime[1].-ansol2d))

            # @show r,maxerr,tolerr[r]
            # @show r,normerr,tolnorm[r]
            @test all((maxerr<=tolerr[r], normerr<=tolnorm[r]))
        end
    end
    return
end

###################################

function test_gradvel_2D()

    # create the Grid2D struct
    grd = Grid2DCart(hgrid=20.0,
                     cooinit=(0.0,0.0),
                     grsize=(50,30))
    nx,ny = grd.grsize

    nrec = 7
    coordrec = [[grd.hgrid.*LinRange(3.73,nx-4.34,nrec)  grd.hgrid.*3.7.*ones(nrec);
                 grd.hgrid*(nx÷2)+0.6*grd.hgrid/2  grd.hgrid*(ny÷2)+0.5*grd.hgrid/2;
                 grd.hgrid.*LinRange(2.73,nx-3.34,nrec)  grd.hgrid.*(ny-4)*ones(nrec)]]

    velmod = 2500.0 .* ones(nx,ny)
    for i=1:ny
        velmod[:,i] = 23.6 * i .+ velmod[:,i]
    end

    coordsrc1 = [grd.hgrid*(nx÷2)+0.23*grd.hgrid  grd.hgrid*(ny÷2)-0.6*grd.hgrid]

    ## 4th-order FD with dh=0.1 below: errors ~9e-8 (max) and ~6e-7 (norm); a 2nd-order
    ##  FD with a small step is dominated by round-off (~1e-5) instead
    tolerr = [3.0e-7,
              3.0e-7]

    tolnorm = [2.0e-6
               2.0e-6]

    r=0
    for refinesrc in [false,true]
    
        extraparams=ExtraParams(refinearoundsrc=refinesrc,
                                radiussmoothgradsrc = 0 )

        ttpicks = eiktraveltime(velmod,grd,coordsrc1,coordrec,
                                extraparams=extraparams)

        # standard deviation of error on observed data
        stdobs = [0.0001.*ones(size(ttpicks[1])) for i=1:size(coordsrc1,1)]
        # generate a "noise" array to simulate real data
        #noise = [stdobs[i].^2 .* randn(size(stdobs[i])) for i=1:nsrc]
        # add the noise to the synthetic traveltime data
        dobs = ttpicks #.+ noise

        # # create a guess/"current" model
        vel0 = 2200.0 .* ones(nx,ny)
        ## increasing velocity with depth...
        for i=1:ny
           vel0[:,i] = 32.5 * i .+ vel0[:,i]
        end

        coordsrc2 = copy(coordsrc1)

        ## calculate the gradient of the misfit function
        gradvel,misf1 = eikgradient(vel0,grd,coordsrc2,coordrec,dobs,stdobs,
                                :gradvel,extraparams=extraparams)

        misf2 = eikttimemisfit(vel0,grd,coordsrc2,
                               coordrec,dobs,stdobs;
                               extraparams=extraparams)
        ## 4th-order central finite differences
        dh = 0.1
        misfdh(i,j,δ) = (velδ = copy(vel0); velδ[i,j] += δ;
                         eikttimemisfit(velδ,grd,coordsrc2,coordrec,dobs,stdobs;
                                        extraparams=extraparams))

        gradvel_FD = similar(gradvel)
        for j=1:ny
            for i=1:nx
                gradvel_FD[i,j] = (8.0*(misfdh(i,j,dh) - misfdh(i,j,-dh)) -
                                   (misfdh(i,j,2dh) - misfdh(i,j,-2dh))) / (12*dh)
            end
        end

        r+=1
        normerr = norm(abs.(gradvel.-gradvel_FD))
        maxerr = maximum(abs.(gradvel.-gradvel_FD))
        # @show normerr
        # @show maxerr
        
        @test misf1≈misf2
        @test all((maxerr<=tolerr[r] && normerr<=tolnorm[r] ))
    end

    return
end


###################################

function test_gradsrc_2D()

    # create the Grid2D struct
    grd = Grid2DCart(hgrid=20.0,
                     cooinit=(0.0,0.0),
                     grsize=(50,30))
    nx,ny = grd.grsize

    nrec = 7
    coordrec = [[grd.hgrid.*LinRange(3.73,nx-4.34,nrec)  grd.hgrid.*3.7.*ones(nrec);
                 grd.hgrid*(nx÷2)+0.6*grd.hgrid/2  grd.hgrid*(ny÷2)+0.5*grd.hgrid/2;
                 grd.hgrid.*LinRange(2.73,nx-3.34,nrec)  grd.hgrid.*(ny-4)*ones(nrec)]]

    velmod = 2500.0 .* ones(nx,ny)

    for i=1:ny
        velmod[:,i] = 23.6 * i .+ velmod[:,i]
    end

    coordsrc1 = [grd.hgrid*(nx÷2)+0.23*grd.hgrid  grd.hgrid*(ny÷2)-0.6*grd.hgrid]

    tolerr = [3.83e-4,
              2.26e-4]

    tolnorm = [5.23e-4
               3.13e-4]

    r=0
    for refinesrc in [false,true]
    
        extraparams=ExtraParams(refinearoundsrc=refinesrc,
                                radiussmoothgradsrc = 0 )

        ttpicks = eiktraveltime(velmod,grd,coordsrc1,coordrec,
                                extraparams=extraparams)

        # standard deviation of error on observed data
        stdobs = [0.0001.*ones(size(ttpicks[1])) for i=1:size(coordsrc1,1)]
        # generate a "noise" array to simulate real data
        #noise = [stdobs[i].^2 .* randn(size(stdobs[i])) for i=1:nsrc]
        # add the noise to the synthetic traveltime data
        dobs = ttpicks #.+ noise

        # # create a guess/"current" model
        vel0 = 2200.0 .* ones(nx,ny)
        ## increasing velocity with depth...
        for i=1:ny
           vel0[:,i] = 32.5 * i .+ vel0[:,i]
        end

        coordsrc2 = similar(coordsrc1)
        for s=1:size(coordsrc2,1)
            coordsrc2[s,:] = coordsrc1[s,:] .+ [3.45*grd.hgrid, -9.45*grd.hgrid]
        end

        ## calculate the gradient of the misfit function
        gradsrcloc,misf1 = eikgradient(vel0,grd,coordsrc2,coordrec,dobs,stdobs,
                                   :gradsrcloc,extraparams=extraparams)

        misf2 = eikttimemisfit(vel0,grd,coordsrc2,
                                  coordrec,dobs,stdobs;
                                  extraparams=extraparams)


        ## 4th-order central FD: the misfit can be strongly curved w.r.t. the source
        ##  position, 2nd-order FD would need a step so small that round-off dominates
        dh = 0.001

        gradsrcloc_FD = similar(gradsrcloc)
        Ndim = 2
        ∂ψ∂xysrc = zeros(size(coordsrc2,1),Ndim)
        for s=1:size(coordsrc2,1)
            for axis=1:2
                function misfshift(δ)
                    coordsrc_dx = copy(coordsrc2[s:s,:])
                    coordsrc_dx[axis] += δ
                    return eikttimemisfit(vel0,grd,coordsrc_dx,
                                          coordrec,dobs,stdobs;
                                          extraparams=extraparams)
                end
                gradsrcloc_FD[s,axis] = (8.0*(misfshift(dh)-misfshift(-dh)) -
                                         (misfshift(2dh)-misfshift(-2dh)))/(12*dh)
            end
        end
               

        r+=1
        normerr = norm(abs.(gradsrcloc.-gradsrcloc_FD))
        maxerr = maximum(abs.(gradsrcloc.-gradsrcloc_FD))

        # @show gradsrcloc
        # @show gradsrcloc_FD
        # @show normerr #-tolnorm[r]
        # @show maxerr #-tolerr[r]

        @test misf1≈misf2
        @test all((maxerr<=tolerr[r] && normerr<=tolnorm[r] ))
    end

    return
end

###################################

function test_grad_ongrid_2D()
    grd = Grid2DCart(hgrid=20.0, cooinit=(0.0, 0.0), grsize=(20, 18))
    nx, ny = grd.grsize

    veltrue = 2500.0 .* ones(nx, ny)
    vel0    = 2200.0 .* ones(nx, ny)
    for j = 1:ny
        veltrue[:, j] .+= 23.6 * j
        vel0[:, j]    .+= 32.5 * j
    end

    coordrec = [[grd.hgrid * 3.3  grd.hgrid * 3.7;
                 grd.hgrid * 16.4 grd.hgrid * 4.2;
                 grd.hgrid * 15.8 grd.hgrid * 14.6;
                 grd.hgrid * 4.1  grd.hgrid * 14.3]]
    src_obs = [grd.x[12] + 5.3  grd.y[8] + 7.1]

    test_sources = [
        ((10, 9), [grd.x[10] grd.y[9]]),                # interior grid node
        ((10, 1), [grd.x[10] grd.y[1]]),                # boundary grid node
        ((10, 9), [grd.x[10] grd.y[9] + 0.2*grd.hgrid]) # x-grid line (and fine-grid node)
    ]

    for refinesrc in [false, true]
        ep = ExtraParams(refinearoundsrc=refinesrc, radiussmoothgradsrc=0)
        dobs = eiktraveltime(veltrue, grd, src_obs, coordrec, extraparams=ep)
        stdobs = [0.01 .* ones(size(dobs[1]))]

        for ((isrc, jsrc), coordsrc) in test_sources
            gradvel, gradsrc, misf1 = eikgradient(vel0, grd, coordsrc, coordrec, dobs, stdobs,
                                                  :gradvelandsrcloc, extraparams=ep)
            misf2 = eikttimemisfit(vel0, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
            @test misf1 ≈ misf2

            # Source-node velocity gradient must be physically non-zero (not 0 from d_s = 0)
            @test abs(gradvel[isrc, jsrc]) > 1e-6
            # Source-location gradient components must not collapse to identical values
            @test !isapprox(gradsrc[1, 1], gradsrc[1, 2]; rtol=1e-3)

            # Check velocity gradient against central finite differences across the whole grid
            dh_v = 1e-2
            gradvel_FD = similar(gradvel)
            for j = 1:ny, i = 1:nx
                velp = copy(vel0); velp[i, j] += dh_v
                velm = copy(vel0); velm[i, j] -= dh_v
                mp = eikttimemisfit(velp, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
                mm = eikttimemisfit(velm, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
                gradvel_FD[i, j] = (mp - mm) / (2 * dh_v)
            end
            @test maximum(abs.(gradvel .- gradvel_FD)) <= 1e-7

            # Check source-location gradient against central finite differences
            dh_s = 1e-4
            gradsrc_FD = similar(gradsrc)
            for axis = 1:2
                sp = copy(coordsrc); sp[1, axis] += dh_s
                sm = copy(coordsrc); sm[1, axis] -= dh_s
                # Keep boundary test inside domain if on y = y[1]
                maxbound = (grd.x[end], grd.y[end])[axis]
                if sp[1, axis] <= maxbound && sm[1, axis] >= grd.cooinit[axis]
                    mp = eikttimemisfit(vel0, grd, sp, coordrec, dobs, stdobs; extraparams=ep)
                    mm = eikttimemisfit(vel0, grd, sm, coordrec, dobs, stdobs; extraparams=ep)
                    gradsrc_FD[1, axis] = (mp - mm) / (2 * dh_s)
                    @test abs(gradsrc[1, axis] - gradsrc_FD[1, axis]) <= 1e-6
                else
                    # One-sided FD at domain boundary
                    m0 = misf2
                    mp = eikttimemisfit(vel0, grd, sp, coordrec, dobs, stdobs; extraparams=ep)
                    gradsrc_FD[1, axis] = (mp - m0) / dh_s
                    @test abs(gradsrc[1, axis] - gradsrc_FD[1, axis]) <= 1e-4
                end
            end
        end

        # Verify smooth continuity across an interior grid node
        src0 = [grd.x[10] grd.y[9]]
        srcp = [grd.x[10] + 1e-3 grd.y[9] + 2e-3]
        gv0, gs0, _ = eikgradient(vel0, grd, src0, coordrec, dobs, stdobs, :gradvelandsrcloc, extraparams=ep)
        gvp, gsp, _ = eikgradient(vel0, grd, srcp, coordrec, dobs, stdobs, :gradvelandsrcloc, extraparams=ep)
        @test isapprox(gv0[10, 9], gvp[10, 9]; rtol=1e-2)
        @test isapprox(gs0, gsp; rtol=1e-2)

        # Verify multi-source gradient equals the sum of individual source gradients
        srcs_multi = [grd.x[10] grd.y[9]; grd.x[13] + 3.0 grd.y[11] + 4.0]
        recs_multi = [coordrec[1], coordrec[1]]
        dobs_multi = [dobs[1], dobs[1]]
        std_multi  = [stdobs[1], stdobs[1]]
        gv_m, gs_m, mf_m = eikgradient(vel0, grd, srcs_multi, recs_multi, dobs_multi, std_multi,
                                       :gradvelandsrcloc, extraparams=ep)
        gv_1, gs_1, mf_1 = eikgradient(vel0, grd, srcs_multi[1:1, :], recs_multi[1:1], dobs_multi[1:1], std_multi[1:1],
                                       :gradvelandsrcloc, extraparams=ep)
        gv_2, gs_2, mf_2 = eikgradient(vel0, grd, srcs_multi[2:2, :], recs_multi[2:2], dobs_multi[2:2], std_multi[2:2],
                                       :gradvelandsrcloc, extraparams=ep)
        @test gv_m ≈ (gv_1 .+ gv_2)
        @test gs_m ≈ vcat(gs_1, gs_2)
        @test mf_m ≈ (mf_1 + mf_2)
    end
    return
end

###################################

# function test_fwdtt_2D_alternative()
    
#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod2D()

#     #--------------------------------------
#     ## Traveltime forward
#     ttalgos = ["ttFS_podlec","ttFMM_podlec","ttFMM_hiord"]
#     for ttalgo in ttalgos
#         println("Traveltime 2D using $ttalgo")
#         ttpicks = traveltime2Dalt(velmod,grd,coordsrc,coordrec,ttalgo=ttalgo)
#     end
    
#     #########################
#     # Analytical solution
#     # 
#     ## source must be *on* the top surface for analytic solution
#     coordsrc=[31.0 0.0;]
#     # @show coordsrc
#     ansol2d,velanaly = analyticalsollingrad2D(grd,coordsrc[1,1],coordsrc[1,2])
#     ## contour(permutedims(ansol2d),colors="black")

#     ## Numerical traveltime
#     mae = Dict()
#     colors = ["red","blue","green"]
#     ttalgos = ["ttFS_podlec","ttFMM_podlec","ttFMM_hiord"]
#     i=0
#     for ttalgo in ttalgos
#         i+=1
#         println("Traveltime 2D using $ttalgo versus analytic solution")
#         ttpicks,ttime = traveltime2Dalt(velanaly,grd,coordsrc[1:1,:],coordrec[1:1],ttalgo=ttalgo,returntt=true)
#         # mean average error
#         if ttalgo in ["ttFS_podlec","ttFMM_podlec"]
#             ttime = (ttime[1:end-1,1:end-1].+ttime[2:end,1:end-1] .+
#                 ttime[1:end-1,2:end].+ttime[2:end,2:end]) ./ 4.0
#         end        
#         mae[ttalgo] = (sum(abs.(ttime[:,:,1]-ansol2d)))/length(ansol2d)
        
#     end

#     @show mae
#     cerr = [er for er in values(mae)]
#     if all(cerr.<=[0.21,0.24,0.24])
#         return true
#     else
#         return false
#     end
# end 

# #############################################


# function test_fwdtt_3D_FMM2ndord()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod3D()
    
#     #--------------------------------------
#     ## Traveltime forward
#     println("Traveltime 3D using default algo")
#     ttpicks = traveltime3D(velmod,grd,coordsrc,coordrec)
                           
#     return true
# end

# #############################################

# function test_fwdtt_3D_alternative()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod3D()
    
#     #--------------------------------------
#     ## Traveltime forward
#     ttalgos = ["ttFS_podlec","ttFMM_podlec","ttFMM_hiord"]
#     for ttalgo in ttalgos
#         println("Traveltime 3D using $ttalgo")
#         ttpicks = traveltime3Dalt(velmod,grd,coordsrc,coordrec,ttalgo=ttalgo)
#     end
    
#     return true
# end 

# #############################################

# function test_gradtt_2D_FMM2ndord()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod2D()

#     #--------------------------------------
#     # Gradient of misfit
#     ttpicks = traveltime2D(velmod,grd,coordsrc,coordrec)
#     stdobs = deepcopy(ttpicks)
#     dobs = deepcopy(ttpicks)
#     for i=1:length(ttpicks)
#         stdobs[i] .= 0.15
#         dobs[i] = ttpicks[i] .+ stdobs[i].^2 .* randn(size(ttpicks[i]))
#     end
#     flatmod = 2.8 .+ zeros(nx,ny) 
    
#     println("Gradient 2D using default algo")
#     grad = gradttime2D(flatmod,grd,coordsrc,coordrec,dobs,stdobs)

#     return true
# end


# #############################################

# function test_gradtt_2D_alternative()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod2D()

#     #--------------------------------------
#     # Gradient of misfit
#     ttpicks = traveltime2D(velmod,grd,coordsrc,coordrec)
#     stdobs = deepcopy(ttpicks)
#     dobs = deepcopy(ttpicks)
#     for i=1:length(ttpicks)
#         stdobs[i] .= 0.15
#         dobs[i] = ttpicks[i] .+ stdobs[i].^2 .* randn(size(ttpicks[i]))
#     end
#     flatmod = 2.8 .+ zeros(nx,ny) 
    
#     gradalgos = ["gradFS_podlec","gradFMM_podlec","gradFMM_hiord"]
#     for gradalgo in gradalgos
#         println("Gradient 2D using $gradalgo")
#         grad = gradttime2Dalt(flatmod,grd,coordsrc,coordrec,dobs,stdobs,gradttalgo=gradalgo)
#     end

#     return true
# end 

# #############################################
    
# function test_gradtt_3D_FMM2ndord()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod3D()

#     #--------------------------------------
#     # Gradient of misfit
#     ttpicks = traveltime3D(velmod,grd,coordsrc,coordrec)

#     nsrc = 3
#     stdobs = [0.15.*ones(size(ttpicks[1])) for i=1:nsrc]
#     noise = [stdobs[i].^2 .* randn(size(stdobs[i])) for i=1:nsrc]
#     dobs = ttpicks .+ noise
    
#     flatmod = 2.8 .+ zeros(nx,ny,grd.nz) 
    
#     println("Gradient 3D using default algo")
#     grad = gradttime3D(flatmod,grd,coordsrc,coordrec,dobs,stdobs)
    
#     return true
# end 

# #############################################
    
# function test_gradtt_3D_alternative()

#     #--------------------------------------
#     # Create a grid and a velocity model
#     grd,coordsrc,coordrec,velmod = creategridmod3D()

#     #--------------------------------------
#     # Gradient of misfit
#     ttpicks = traveltime3D(velmod,grd,coordsrc,coordrec)

#     nsrc = 3
#     stdobs = [0.15.*ones(size(ttpicks[1])) for i=1:nsrc]
#     noise = [stdobs[i].^2 .* randn(size(stdobs[i])) for i=1:nsrc]
#     dobs = ttpicks .+ noise
    
#     flatmod = 2.8 .+ zeros(nx,ny,grd.nz) 
    
#     gradalgos = ["gradFS_podlec","gradFMM_podlec","gradFMM_hiord"]
#     for gradalgo in gradalgos
#         println("Gradient 3D using $gradalgo")
#         grad = gradttime3Dalt(flatmod,grd,coordsrc,coordrec,dobs,stdobs,gradttalgo=gradalgo)
#     end

#     return true
# end

# ######################################################
