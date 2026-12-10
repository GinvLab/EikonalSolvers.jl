
#####################################################

function test_fwdtt_3D_constvel()

    Ntests = 4
    
    maxerr = Vector{Float64}(undef,Ntests)

    # Create a grid and a velocity model
    grd = Grid3DCart(hgrid=250.0,cooinit=(0.0,0.0,0.0),
                     grsize=(30,31,32))
    nx,ny,nz = grd.grsize

    coordsrcs = [[grd.hgrid+grd.x[nx÷2]  grd.hgrid+grd.y[ny÷2]  grd.hgrid+grd.z[nz÷2]],
                 [grd.hgrid/2+grd.x[nx÷2]  grd.hgrid/2+grd.y[ny÷2]  grd.hgrid/2+grd.y[nz÷2]]]

    tolerr = [0.062135,
              0.157811,
              0.062500,
              0.023719]

    tolnorm = [7.75,
               1.50,
               5.82,
               3.05]

    r=0
    for coordsrc in coordsrcs

        for refinearoundsrc in [false,true]

            #printstyled("  Traveltime 3-D vs. analytical solution (constant velocity), refin.=$refinearoundsrc.\n",bold=true,color=:cyan)

            ## Traveltime forward
            extrapars = ExtraParams(refinearoundsrc=refinearoundsrc)
            
            constvelmod = 2500.0 .* ones(nx,ny,nz)
            coordrec = [[grd.x[2] grd.y[3] grd.y[3]]]
            
            _,ttime = eiktraveltime(constvelmod,grd,coordsrc,coordrec,
                                    returntt=true,extraparams=extrapars)
            
            # analytical solution for constant velocity
            xsrc,ysrc,zsrc=coordsrc[1,1],coordsrc[1,2],coordsrc[1,3]
            ttanalconstvel = zeros(nx,ny,nz)
            diffttanalconstvel = zeros(nx,ny,nz)
            for k=1:nz
                for j=1:ny
                    for i=1:nx
                        ttanalconstvel[i,j,k] = sqrt((grd.x[i]-xsrc)^2+(grd.y[j]-ysrc)^2+(grd.z[k]-zsrc)^2)/constvelmod[i,j,k]
                        diffttanalconstvel[i,j,k] = ttime[1][i,j,k] - ttanalconstvel[i,j,k]
                    end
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


function analyticalsollingrad3D(grd::Grid3DCart,xsrcpos::Float64,ysrcpos::Float64,zsrcpos::Float64)
    ##################################
    ## linear gradient of velocity
    nx,ny,nz = grd.grsize

    ## source must be *on* the top surface
    #@show ysrcpos
    @assert (zsrcpos == 0.0)

    # position of the grid nodes
    xgridpos = grd.x 
    ygridpos = grd.y
    zgridpos = grd.z
    # base velocity
    vel0 = 2.0
    # gradient of velociy
    gr = 0.05
    ## construct the 2D velocity model
    velmod = zeros(nx,ny,nz) 
    for j=1:ny, i=1:nx
        velmod[i,j,:] .= vel0 .+ gr .* (zgridpos .- zsrcpos)
    end

    # https://pubs.geoscienceworld.org/books/book/1011/lessons-in-seismic-computing
    # Lesson No. 41: Linear Distribution of Velocity—V. The Wave-Fronts 

    ## Analytic solution
    ansol2d  = zeros(nx,ny,nz)
    for k=1:nz, j=1:ny, i=1:nx
        x = sqrt( (xgridpos[i]-xsrcpos)^2+(ygridpos[j]-ysrcpos)^2 )
        h = zgridpos[k]-zsrcpos
        ansol2d[i,j,k] = 1/gr * acosh( 1 + (gr^2*(x^2+h^2))/(2*vel0*velmod[i,j,k]) )
    end
    return ansol2d,velmod
end

########################################################f

function test_fwdtt_3D_lingrad()
    

    tolerr = [3.83,
              3.19,
              4.00,
              3.15]
              
    tolnorm = [148.90,
               192.21,
               346.95,
               190.00]
                  
    #--------------------------------------
    # Create a grid and a velocity model
    grd = Grid3DCart(hgrid=15.0,cooinit=(0.0,0.0,0.0),
                     grsize=(40,41,32))
    nx,ny,nz = grd.grsize

    #########################
    # Analytical solution
    #
    ## source must be *on* the top surface for analytic solution
    coordsrcs = [[grd.x[end÷2]+grd.hgrid  grd.y[end÷2]+grd.hgrid  0.0],
                 [grd.x[end÷2]+0.253*grd.hgrid  grd.x[end÷2]+0.253*grd.hgrid  0.0]]

    coordrec = [[2.0 3.0 2.0]]

    r=1
    for coordsrc in coordsrcs

        ansol3d,velanaly = analyticalsollingrad3D(grd,coordsrc[1,1],coordsrc[1,2],coordsrc[1,3])

        for refinearoundsrc in [false,true]
            
            extrapars = ExtraParams(refinearoundsrc=refinearoundsrc)

            _,ttime = eiktraveltime(velanaly,grd,coordsrc,coordrec,
                                    returntt=true,extraparams=extrapars)

            maxerr = maximum(abs.(ttime[1].-ansol3d))
            normerr = norm(abs.(ttime[1].-ansol3d))

            # @show maxerr,tolerr[r]
            # @show normerr,tolnorm[r]
            @test all((maxerr<=tolerr[r], normerr<=tolnorm[r]))

            r+=1
        end
    end
    return
end

###################################

function test_gradvel_3D()

    # create the Grid2D struct
    grd = Grid3DCart(hgrid=20.0,
                     cooinit=(0.0,0.0,0.0),
                     grsize=(14,12,12))
    nx,ny,nz = grd.grsize

    # set receivers' positions
    nl = 5
    crec = zeros(nl*nl,3)
    xr = LinRange(grd.x[1],grd.x[end],nl)
    yr = LinRange(grd.y[1],grd.y[end],nl)
    zr = 1.34 * grd.z[1]
    l=1
    for j=1:nl
        for i=1:nl
            crec[l,:] .= (xr[i], yr[j], zr)
            l+=1
        end
    end
    coordrec = [crec]

      
    # velocity model 
    velmod = 2500.0 .* ones(grd.grsize...)
    ## increasing velocity with depth...
    for i=1:grd.grsize[3]
        velmod[:,:,i] = 25.4 * i .+ velmod[:,:,i]
    end


    # source coordinates
    coordsrc1 = [grd.hgrid*(grd.grsize[1]÷2)+0.312*grd.hgrid  grd.hgrid*(grd.grsize[2]÷2)-0.712*grd.hgrid  0.92*grd.z[end]]


    tolerr = [5.00e-6,
              3.90e-6]

    tolnorm = [3.01e-5,
               2.56e-5]

    r=0
    for refinesrc in [false,true]
    
        extraparams=ExtraParams(refinearoundsrc=refinesrc,
                                grdrefpars=GridRefinementPars(downscalefactor=3,noderadius=3),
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
        vel0 = 2200.0 .* ones(nx,ny,nz)
        ## increasing velocity with depth...
        for i=1:nz
           vel0[:,:,i] = 32.5 * i .+ vel0[:,:,i]
        end

        coordsrc2 = copy(coordsrc1)

        ## calculate the gradient of the misfit function
        gradvel,_ = eikgradient(vel0,grd,coordsrc2,coordrec,dobs,stdobs,
                                :gradvel,extraparams=extraparams)

        ##
        dh = 0.001

        N = prod(size(gradvel))
        gradvel_FD = similar(gradvel)
        for k=1:nz
            for j=1:ny                
                for i=1:nx
                    # print some info
                    l = i + nx*(j-1 + (k-1)*ny)
                    if l%10==0 
                        print("\r  Iteration $l of $N")
                    end
                    
                    velpdh = copy(vel0)
                    velpdh[i,j,k] += dh
                    velmdh = copy(vel0)
                    velmdh[i,j,k] -= dh
                    misf_pdh = eikttimemisfit(velpdh,grd,coordsrc2,coordrec,dobs,stdobs;
                                              extraparams=extraparams)
                    misf_mdh = eikttimemisfit(velmdh,grd,coordsrc2,coordrec,dobs,stdobs;
                                              extraparams=extraparams)
                    gradvel_FD[i,j,k] = (misf_pdh-misf_mdh)/(2*dh)
                end
            end
        end
        println()

        r+=1
        normerr = norm(abs.(gradvel.-gradvel_FD))
        maxerr = maximum(abs.(gradvel.-gradvel_FD))

        # @show maxerr,tolerr[r]
        # @show normerr,tolnorm[r]

        @test all((maxerr<=tolerr[r] && normerr<=tolnorm[r] ))
    end

    return
end


###################################

function test_gradsrc_3D()

    # create the Grid2D struct
    grd = Grid3DCart(hgrid=20.0,
                     cooinit=(0.0,0.0,0.0),
                     grsize=(18,17,16))
    nx,ny,nz = grd.grsize

    # set receivers' positions
    nl = 5
    crec = zeros(nl*nl,3)
    xr = LinRange(grd.x[1],grd.x[end],nl)
    yr = LinRange(grd.y[1],grd.y[end],nl)
    zr = 1.34 * grd.z[1]
    l=1
    for j=1:nl
        for i=1:nl
            crec[l,:] .= (xr[i], yr[j], zr)
            l+=1
        end
    end
    coordrec = [crec]

      
    # velocity model 
    velmod = 2500.0 .* ones(grd.grsize...)
    ## increasing velocity with depth...
    for i=1:grd.grsize[3]
        velmod[:,:,i] = 25.4 * i .+ velmod[:,:,i]
    end


    # source coordinates
    coordsrc1 = [grd.hgrid*(grd.grsize[1]÷2)+0.312*grd.hgrid  grd.hgrid*(grd.grsize[2]÷2)-0.712*grd.hgrid  0.92*grd.z[end]]


    ## The FD gradient is limited by round-off in the misfit (~1e-8 relative to
    ##  gradients of ~7e3; larger with refinement, which needs a smaller step):
    ##  observed errors up to ~5e-5 (no refinement) and ~6e-4 (refinement)
    tolerr = [1.2e-4,
              1.5e-3]

    tolnorm = [1.2e-4,
               1.5e-3]


    r=1
    for refinesrc in [false,true]
    
        extraparams=ExtraParams(refinearoundsrc=refinesrc,
                                grdrefpars=GridRefinementPars(downscalefactor=3,noderadius=3),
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
        vel0 = 2200.0 .* ones(nx,ny,nz)
        ## increasing velocity with depth...
        for i=1:nz
           vel0[:,:,i] = 32.5 * i .+ vel0[:,:,i]
        end

        coordsrc2 = similar(coordsrc1)
        for s=1:size(coordsrc2,1)
            coordsrc2[s,:] = coordsrc1[s,:] .+ [3.45*grd.hgrid, -4.45*grd.hgrid, -2.23*grd.hgrid]
        end

        ## calculate the gradient of the misfit function
        gradsrcloc,_ = eikgradient(vel0,grd,coordsrc2,coordrec,dobs,stdobs,
                                   :gradsrcloc,extraparams=extraparams)

        
        ## with refinement the misfit is strongly curved along x around this source
        ##  position, a smaller step is needed for the 2nd-order FD
        dh = refinesrc ? 0.0001 : 0.001

        gradsrcloc_FD = similar(gradsrcloc)
        Ndim = 3
        ∂ψ∂xysrc = zeros(size(coordsrc2,1),Ndim)
        for s=1:size(coordsrc2,1)
            for axis=1:Ndim
                coordsrc_plusdx  = copy(coordsrc2[s:s,:])
                coordsrc_minusdx = copy(coordsrc2[s:s,:])

                coordsrc_plusdx[axis] += dh
                misf_pdx = eikttimemisfit(vel0,grd,coordsrc_plusdx,
                                          coordrec,dobs,stdobs;
                                          extraparams=extraparams)
                coordsrc_minusdx[axis] -= dh
                misf_mdx = eikttimemisfit(vel0,grd,coordsrc_minusdx,
                                          coordrec,dobs,stdobs;
                                          extraparams=extraparams)
                gradsrcloc_FD[s,axis] = (misf_pdx-misf_mdx)/(2*dh)
            end
        end
               
        # @show extrema(gradsrcloc)
        # @show extrema(gradsrcloc_FD)

        normerr = norm(abs.(gradsrcloc.-gradsrcloc_FD))
        maxerr = maximum(abs.(gradsrcloc.-gradsrcloc_FD))

        # @show maxerr,tolerr[r]
        # @show normerr,tolnorm[r]

        @test all((maxerr<=tolerr[r] && normerr<=tolnorm[r] ))
        r+=1
    end

    return
end

###################################

function test_grad_ongrid_3D()
    grd = Grid3DCart(hgrid=20.0, cooinit=(0.0, 0.0, 0.0), grsize=(11, 10, 10))
    nx, ny, nz = grd.grsize

    veltrue = 2500.0 .* ones(nx, ny, nz)
    vel0    = 2200.0 .* ones(nx, ny, nz)
    for k = 1:nz
        veltrue[:, :, k] .+= 25.4 * k
        vel0[:, :, k]    .+= 32.5 * k
    end

    coordrec = [[grd.hgrid * 2.3  grd.hgrid * 2.4  grd.hgrid * 1.5;
                 grd.hgrid * 8.6  grd.hgrid * 2.7  grd.hgrid * 1.8;
                 grd.hgrid * 8.2  grd.hgrid * 7.8  grd.hgrid * 8.1;
                 grd.hgrid * 2.1  grd.hgrid * 7.5  grd.hgrid * 8.3]]
    src_obs = [grd.x[7] + 4.3  grd.y[5] + 6.1  grd.z[5] + 3.7]
    coordsrc = [grd.x[6]  grd.y[5]  grd.z[5]] # exact 3D grid node

    for refinesrc in [false, true]
        ep = ExtraParams(refinearoundsrc=refinesrc,
                         grdrefpars=GridRefinementPars(downscalefactor=3, noderadius=2),
                         radiussmoothgradsrc=0)
        dobs = eiktraveltime(veltrue, grd, src_obs, coordrec, extraparams=ep)
        stdobs = [0.01 .* ones(size(dobs[1]))]

        gradvel, gradsrc, misf1 = eikgradient(vel0, grd, coordsrc, coordrec, dobs, stdobs,
                                              :gradvelandsrcloc, extraparams=ep)
        misf2 = eikttimemisfit(vel0, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
        @test misf1 ≈ misf2

        # Source-node velocity gradient must be physically non-zero
        @test abs(gradvel[6, 5, 5]) > 1e-6

        # Check velocity gradient at the source node and its 3x3x3 neighborhood against FD
        dh_v = 1e-2
        for k = 4:6, j = 4:6, i = 5:7
            velp = copy(vel0); velp[i, j, k] += dh_v
            velm = copy(vel0); velm[i, j, k] -= dh_v
            mp = eikttimemisfit(velp, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
            mm = eikttimemisfit(velm, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
            fd_v = (mp - mm) / (2 * dh_v)
            @test abs(gradvel[i, j, k] - fd_v) <= 1e-7
        end

        # Check 3D source-location gradient against central finite differences
        dh_s = 1e-4
        for axis = 1:3
            sp = copy(coordsrc); sp[1, axis] += dh_s
            sm = copy(coordsrc); sm[1, axis] -= dh_s
            mp = eikttimemisfit(vel0, grd, sp, coordrec, dobs, stdobs; extraparams=ep)
            mm = eikttimemisfit(vel0, grd, sm, coordrec, dobs, stdobs; extraparams=ep)
            fd_s = (mp - mm) / (2 * dh_s)
            @test abs(gradsrc[1, axis] - fd_s) <= 1e-6
        end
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
