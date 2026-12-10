######################################################
##         Spherical coordinates (2D & 3D)          ##
######################################################

@inline function _sph2d_cart(r::Float64, θ::Float64)
    return (r * cosd(θ), r * sind(θ))
end

@inline function _sph3d_cart(r::Float64, θ::Float64, φ::Float64)
    sθ, cθ = sincosd(θ)
    sφ, cφ = sincosd(φ)
    return (r * sθ * cφ, r * sθ * sφ, r * cθ)
end

######################################################
## 2D Spherical Tests
######################################################

function test_fwdtt_2Dsphere_constvel()
    # Quasi-isotropic polar cells: r * deg2rad(Δθ) ≈ 1.85 ≈ Δr = 2.0
    grd = Grid2DSphere(Δr=2.0, Δθ=0.2, cooinit=(500.0, 20.0), grsize=(51, 61))
    nr, nθ = grd.grsize
    v0 = 5.0
    constvel = fill(v0, nr, nθ)
    coordrec = [[grd.r[4] grd.θ[5]]]

    coordsrcs = [
        [grd.r[nr÷2]               grd.θ[nθ÷2]],              # on-grid
        [grd.r[nr÷2] + 0.37*grd.Δr grd.θ[nθ÷2] + 0.41*grd.Δθ] # off-grid
    ]

    for coordsrc in coordsrcs
        errs = Float64[]
        for refinesrc in [false, true]
            ep = ExtraParams(refinearoundsrc=refinesrc,
                             grdrefpars=GridRefinementPars(downscalefactor=5, noderadius=4))
            _, ttime = eiktraveltime(constvel, grd, coordsrc, coordrec, returntt=true, extraparams=ep)

            xs, ys = _sph2d_cart(coordsrc[1, 1], coordsrc[1, 2])
            maxerr = 0.0
            for j = 1:nθ, i = 1:nr
                x, y = _sph2d_cart(grd.r[i], grd.θ[j])
                t_exact = hypot(x - xs, y - ys) / v0
                maxerr = max(maxerr, abs(ttime[1][i, j] - t_exact))
            end
            push!(errs, maxerr)
            @test maxerr <= (refinesrc ? 0.12 : 0.25)
        end
        @test errs[2] < errs[1]
    end

    # Ray tracing check in constant velocity: ray should stay close to straight chord
    src = [grd.r[12] + 0.6 grd.θ[15] + 0.07]
    rec = [[grd.r[42] - 0.5 grd.θ[48] - 0.08]]
    _, tt = eiktraveltime(constvel, grd, src, rec, returntt=true, extraparams=ExtraParams(refinearoundsrc=true))
    rays = tracerays(grd, tt, src, rec, steplen=0.1)
    path = rays[1][1]
    @test path[1, :] ≈ vec(rec[1])
    @test path[end, :] ≈ vec(src)
    p1 = collect(_sph2d_cart(rec[1][1, 1], rec[1][1, 2]))
    p2 = collect(_sph2d_cart(src[1, 1], src[1, 2]))
    dir = (p2 .- p1) ./ norm(p2 .- p1)
    max_dev = maximum(1:size(path, 1)) do s
        ps = collect(_sph2d_cart(path[s, 1], path[s, 2]))
        v = ps .- p1
        norm(v .- dot(v, dir) .* dir)
    end
    @test max_dev <= 2.0 * grd.Δr
    return
end

function test_grad_2Dsphere()
    grd = Grid2DSphere(Δr=15.0, Δθ=0.3, cooinit=(5500.0, 40.0), grsize=(18, 16))
    nr, nθ = grd.grsize

    veltrue = fill(6.0, nr, nθ)
    vel0    = fill(5.6, nr, nθ)
    for i = 1:nr
        veltrue[i, :] .+= 0.04 * i
        vel0[i, :]    .+= 0.055 * i
    end

    coordrec = [[grd.r[3] + 4.2   grd.θ[3] + 0.11;
                 grd.r[15] - 3.1  grd.θ[4] + 0.17;
                 grd.r[16] - 5.4  grd.θ[13] - 0.13;
                 grd.r[4] + 2.7   grd.θ[14] - 0.08]]
    src_obs = [grd.r[11] + 5.1 grd.θ[7] + 0.12]

    test_sources = [
        ((9, 8), [grd.r[9]                 grd.θ[8]]),                 # exact grid node
        ((9, 8), [grd.r[9] + 0.31*grd.Δr   grd.θ[8] - 0.42*grd.Δθ])   # off-grid
    ]

    for refinesrc in [false, true]
        ep = ExtraParams(refinearoundsrc=refinesrc, radiussmoothgradsrc=0)
        dobs = eiktraveltime(veltrue, grd, src_obs, coordrec, extraparams=ep)
        stdobs = [fill(0.05, size(dobs[1]))]

        for ((ir_s, iθ_s), coordsrc) in test_sources
            gradvel, gradsrc, misf1 = eikgradient(vel0, grd, coordsrc, coordrec, dobs, stdobs,
                                                  :gradvelandsrcloc, extraparams=ep)
            misf2 = eikttimemisfit(vel0, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
            @test misf1 ≈ misf2
            if coordsrc[1, 1] == grd.r[ir_s] && coordsrc[1, 2] == grd.θ[iθ_s]
                @test abs(gradvel[ir_s, iθ_s]) > 1e-6
            end

            # Velocity gradient vs. 4th-order central FD across entire 2D spherical grid
            #  (the misfit can be strongly curved, 2nd-order FD would need a step so
            #   small that round-off dominates)
            dh_v = 1e-3
            gradvel_FD = similar(gradvel)
            for j = 1:nθ, i = 1:nr
                mis(δ) = (velp = copy(vel0); velp[i, j] += δ;
                          eikttimemisfit(velp, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep))
                gradvel_FD[i, j] = (8.0 * (mis(dh_v) - mis(-dh_v)) - (mis(2dh_v) - mis(-2dh_v))) / (12 * dh_v)
            end
            @test maximum(abs.(gradvel .- gradvel_FD)) <= 1e-5

            # Source-location gradient (r, θ) vs. central FD
            dhs = (1e-3, 1e-5)
            for axis = 1:2
                dh_s = dhs[axis]
                sp = copy(coordsrc); sp[1, axis] += dh_s
                sm = copy(coordsrc); sm[1, axis] -= dh_s
                mp = eikttimemisfit(vel0, grd, sp, coordrec, dobs, stdobs; extraparams=ep)
                mm = eikttimemisfit(vel0, grd, sm, coordrec, dobs, stdobs; extraparams=ep)
                fd_s = (mp - mm) / (2 * dh_s)
                @test isapprox(gradsrc[1, axis], fd_s; rtol=1e-5, atol=1e-6)
            end
        end
    end
    return
end

######################################################
## 3D Spherical Tests
######################################################

function test_fwdtt_3Dsphere_constvel()
    # Quasi-isotropic 3D spherical cells: r*deg2rad(Δθ) ≈ 4.2, r*sind(θ)*deg2rad(Δφ) ≈ 4.1, Δr = 4.0
    grd = Grid3DSphere(Δr=4.0, Δθ=0.45, Δφ=0.5, cooinit=(500.0, 60.0, 10.0), grsize=(23, 23, 23))
    nr, nθ, nφ = grd.grsize
    v0 = 6.0
    constvel = fill(v0, nr, nθ, nφ)
    coordrec = [[grd.r[3] grd.θ[4] grd.φ[4]]]

    coordsrcs = [
        [grd.r[12]               grd.θ[12]               grd.φ[12]],              # on-grid
        [grd.r[12] + 0.33*grd.Δr grd.θ[12] + 0.27*grd.Δθ grd.φ[12] - 0.38*grd.Δφ] # off-grid
    ]

    for coordsrc in coordsrcs
        errs = Float64[]
        for refinesrc in [false, true]
            ep = ExtraParams(refinearoundsrc=refinesrc,
                             grdrefpars=GridRefinementPars(downscalefactor=3, noderadius=3))
            _, ttime = eiktraveltime(constvel, grd, coordsrc, coordrec, returntt=true, extraparams=ep)

            xs, ys, zs = _sph3d_cart(coordsrc[1, 1], coordsrc[1, 2], coordsrc[1, 3])
            maxerr = 0.0
            for k = 1:nφ, j = 1:nθ, i = 1:nr
                x, y, z = _sph3d_cart(grd.r[i], grd.θ[j], grd.φ[k])
                t_exact = sqrt((x - xs)^2 + (y - ys)^2 + (z - zs)^2) / v0
                maxerr = max(maxerr, abs(ttime[1][i, j, k] - t_exact))
            end
            push!(errs, maxerr)
            @test maxerr <= (refinesrc ? 0.20 : 0.46)
        end
        @test errs[2] < errs[1]
    end

    # 3D spherical ray tracing check in constant velocity
    src = [grd.r[6] + 1.2 grd.θ[6] + 0.13 grd.φ[6] + 0.14]
    rec = [[grd.r[18] - 1.1 grd.θ[18] - 0.12 grd.φ[17] - 0.15]]
    ep = ExtraParams(refinearoundsrc=true, grdrefpars=GridRefinementPars(downscalefactor=3, noderadius=3))
    _, tt = eiktraveltime(constvel, grd, src, rec, returntt=true, extraparams=ep)
    rays = tracerays(grd, tt, src, rec, steplen=0.1)
    path = rays[1][1]
    @test path[1, :] ≈ vec(rec[1])
    @test path[end, :] ≈ vec(src)
    p1 = collect(_sph3d_cart(rec[1][1, 1], rec[1][1, 2], rec[1][1, 3]))
    p2 = collect(_sph3d_cart(src[1, 1], src[1, 2], src[1, 3]))
    dir = (p2 .- p1) ./ norm(p2 .- p1)
    max_dev = maximum(1:size(path, 1)) do s
        ps = collect(_sph3d_cart(path[s, 1], path[s, 2], path[s, 3]))
        v = ps .- p1
        norm(v .- dot(v, dir) .* dir)
    end
    @test max_dev <= 2.5 * grd.Δr
    return
end

function test_grad_3Dsphere()
    grd = Grid3DSphere(Δr=25.0, Δθ=0.5, Δφ=0.5, cooinit=(5800.0, 55.0, 15.0), grsize=(11, 10, 10))
    nr, nθ, nφ = grd.grsize

    veltrue = fill(6.5, nr, nθ, nφ)
    vel0    = fill(6.0, nr, nθ, nφ)
    for i = 1:nr
        veltrue[i, :, :] .+= 0.06 * i
        vel0[i, :, :]    .+= 0.08 * i
    end

    coordrec = [[grd.r[2] + 5.0  grd.θ[2] + 0.2  grd.φ[2] + 0.2;
                 grd.r[9] - 4.0  grd.θ[3] + 0.1  grd.φ[8] - 0.15;
                 grd.r[9] - 6.0  grd.θ[8] - 0.2  grd.φ[3] + 0.25;
                 grd.r[3] + 7.0  grd.θ[8] - 0.1  grd.φ[8] - 0.2]]
    src_obs = [grd.r[7] + 6.3 grd.θ[6] + 0.17 grd.φ[5] + 0.21]

    test_sources = [
        ((6, 5, 5), [grd.r[6]               grd.θ[5]               grd.φ[5]]),              # exact 3D spherical grid node
        ((6, 5, 5), [grd.r[6] + 0.29*grd.Δr grd.θ[5] - 0.34*grd.Δθ grd.φ[5] + 0.38*grd.Δφ]) # off-grid
    ]

    for refinesrc in [false, true]
        ep = ExtraParams(refinearoundsrc=refinesrc,
                         grdrefpars=GridRefinementPars(downscalefactor=3, noderadius=2),
                         radiussmoothgradsrc=0)
        dobs = eiktraveltime(veltrue, grd, src_obs, coordrec, extraparams=ep)
        stdobs = [fill(0.05, size(dobs[1]))]

        for ((ir_s, iθ_s, iφ_s), coordsrc) in test_sources
            gradvel, gradsrc, misf1 = eikgradient(vel0, grd, coordsrc, coordrec, dobs, stdobs,
                                                  :gradvelandsrcloc, extraparams=ep)
            misf2 = eikttimemisfit(vel0, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
            @test misf1 ≈ misf2
            if coordsrc[1, 1] == grd.r[ir_s] && coordsrc[1, 2] == grd.θ[iθ_s] && coordsrc[1, 3] == grd.φ[iφ_s]
                @test abs(gradvel[ir_s, iθ_s, iφ_s]) > 1e-6
            end

            # Check 3D spherical velocity gradient against FD on a 3x3x3 neighborhood + interior sample
            dh_v = 1e-4
            for k = (iφ_s - 1):(iφ_s + 1), j = (iθ_s - 1):(iθ_s + 1), i = (ir_s - 1):(ir_s + 1)
                velp = copy(vel0); velp[i, j, k] += dh_v
                velm = copy(vel0); velm[i, j, k] -= dh_v
                mp = eikttimemisfit(velp, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
                mm = eikttimemisfit(velm, grd, coordsrc, coordrec, dobs, stdobs; extraparams=ep)
                fd_v = (mp - mm) / (2 * dh_v)
                @test isapprox(gradvel[i, j, k], fd_v; rtol=1e-5, atol=1e-6)
            end

            # Check 3D spherical source-location gradient (r, θ, φ) against central FD
            dhs = (1e-3, 1e-5, 1e-5)
            for axis = 1:3
                dh_s = dhs[axis]
                sp = copy(coordsrc); sp[1, axis] += dh_s
                sm = copy(coordsrc); sm[1, axis] -= dh_s
                mp = eikttimemisfit(vel0, grd, sp, coordrec, dobs, stdobs; extraparams=ep)
                mm = eikttimemisfit(vel0, grd, sm, coordrec, dobs, stdobs; extraparams=ep)
                fd_s = (mp - mm) / (2 * dh_s)
                @test isapprox(gradsrc[1, axis], fd_s; rtol=1e-5, atol=1e-6)
            end
        end
    end
    return
end
