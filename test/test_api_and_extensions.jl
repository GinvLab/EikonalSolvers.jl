######################################################
##   API, Parallelism, Rays, HMC, VTK & Heap Tests  ##
######################################################

function test_parallel_and_multisource()
    # 1. 2D Cartesian: 5 sources with ragged receiver counts (2, 4, 1, 3, 5)
    grd = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(21, 19))
    nx, ny = grd.grsize
    vel_true = [3.5 + 0.01 * grd.y[j] + 0.005 * grd.x[i] for i in 1:nx, j in 1:ny]
    vel_mod  = [3.2 + 0.012 * grd.y[j] for i in 1:nx, j in 1:ny]

    coordsrc = [
        32.0  44.0;
        155.0 38.0;
        95.0  92.0;
        44.0  142.0;
        162.0 135.0
    ]
    coordrec = [
        [150.0 140.0; 170.0 60.0],
        [25.0 30.0; 30.0 150.0; 80.0 160.0; 110.0 110.0],
        [175.0 155.0],
        [160.0 25.0; 130.0 80.0; 175.0 165.0],
        [20.0 20.0; 60.0 30.0; 25.0 120.0; 90.0 160.0; 45.0 85.0]
    ]

    ep_ser = ExtraParams(parallelkind=:serial,     refinearoundsrc=true, radiussmoothgradsrc=0)
    ep_thr = ExtraParams(parallelkind=:sharedmem,  refinearoundsrc=true, radiussmoothgradsrc=0)
    ep_dst = ExtraParams(parallelkind=:distribmem, refinearoundsrc=true, radiussmoothgradsrc=0)

    dobs_ser, tt_ser = eiktraveltime(vel_true, grd, coordsrc, coordrec, returntt=true, extraparams=ep_ser)
    dobs_thr, tt_thr = eiktraveltime(vel_true, grd, coordsrc, coordrec, returntt=true, extraparams=ep_thr)
    dobs_dst, tt_dst = eiktraveltime(vel_true, grd, coordsrc, coordrec, returntt=true, extraparams=ep_dst)

    for s in 1:size(coordsrc, 1)
        @test dobs_ser[s] ≈ dobs_thr[s]
        @test dobs_ser[s] ≈ dobs_dst[s]
        @test tt_ser[s]   ≈ tt_thr[s]
        @test tt_ser[s]   ≈ tt_dst[s]
    end

    stdobs = [fill(0.1, length(d)) for d in dobs_ser]
    m_ser = eikttimemisfit(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs; extraparams=ep_ser)
    m_thr = eikttimemisfit(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs; extraparams=ep_thr)
    m_dst = eikttimemisfit(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs; extraparams=ep_dst)
    @test m_ser ≈ m_thr
    @test m_ser ≈ m_dst

    gv_ser, gs_ser, mg_ser = eikgradient(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs, :gradvelandsrcloc, extraparams=ep_ser)
    gv_thr, gs_thr, mg_thr = eikgradient(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs, :gradvelandsrcloc, extraparams=ep_thr)
    gv_dst, gs_dst, mg_dst = eikgradient(vel_mod, grd, coordsrc, coordrec, dobs_ser, stdobs, :gradvelandsrcloc, extraparams=ep_dst)
    @test mg_ser ≈ m_ser
    @test mg_thr ≈ m_ser
    @test mg_dst ≈ m_ser
    @test gv_ser ≈ gv_thr
    @test gv_ser ≈ gv_dst
    @test gs_ser ≈ gs_thr
    @test gs_ser ≈ gs_dst

    # Verify multi-source sum equals sum of single-source misfits and gradients
    m_sum = 0.0
    gv_sum = zeros(size(vel_mod))
    gs_cat = zeros(size(coordsrc))
    for s in 1:size(coordsrc, 1)
        gvs, gss, ms = eikgradient(vel_mod, grd, coordsrc[s:s, :], [coordrec[s]],
                                   [dobs_ser[s]], [stdobs[s]], :gradvelandsrcloc, extraparams=ep_ser)
        m_sum += ms
        gv_sum .+= gvs
        gs_cat[s, :] .= gss[1, :]
    end
    @test m_sum  ≈ mg_ser
    @test gv_sum ≈ gv_ser
    @test gs_cat ≈ gs_ser

    # 2. Standalone :gradvel and :gradsrcloc vs :gradvelandsrcloc in 2D & 3D Spherical
    grd2s = Grid2DSphere(Δr=15.0, Δθ=0.4, cooinit=(5500.0, 40.0), grsize=(11, 11))
    vel2s = fill(6.0, 11, 11)
    src2s = [5565.0 41.8; 5610.0 42.7]
    rec2s = [[5520.0 40.5; 5630.0 43.4], [5530.0 43.2]]
    ep_s = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0)
    dobs2s = [v .+ 0.2 for v in eiktraveltime(vel2s, grd2s, src2s, rec2s, extraparams=ep_s)]
    std2s  = [fill(0.1, length(v)) for v in dobs2s]
    gv_both, gs_both, m_both = eikgradient(vel2s, grd2s, src2s, rec2s, dobs2s, std2s, :gradvelandsrcloc, extraparams=ep_s)
    gv_only, m_v = eikgradient(vel2s, grd2s, src2s, rec2s, dobs2s, std2s, :gradvel, extraparams=ep_s)
    gs_only, m_s = eikgradient(vel2s, grd2s, src2s, rec2s, dobs2s, std2s, :gradsrcloc, extraparams=ep_s)
    @test m_v ≈ m_both && m_s ≈ m_both
    @test gv_only ≈ gv_both
    @test gs_only ≈ gs_both

    grd3s = Grid3DSphere(Δr=20.0, Δθ=0.5, Δφ=0.5, cooinit=(5500.0, 80.0, 20.0), grsize=(8, 8, 8))
    vel3s = fill(6.0, 8, 8, 8)
    src3s = [5565.0 81.6 21.7; 5605.0 82.4 22.3]
    rec3s = [[5525.0 80.6 20.6], [5625.0 83.1 23.1; 5535.0 82.8 20.8]]
    dobs3s = [v .+ 0.15 for v in eiktraveltime(vel3s, grd3s, src3s, rec3s, extraparams=ep_s)]
    std3s  = [fill(0.1, length(v)) for v in dobs3s]
    gv3_both, gs3_both, m3_both = eikgradient(vel3s, grd3s, src3s, rec3s, dobs3s, std3s, :gradvelandsrcloc, extraparams=ep_s)
    gv3_only, m3_v = eikgradient(vel3s, grd3s, src3s, rec3s, dobs3s, std3s, :gradvel, extraparams=ep_s)
    gs3_only, m3_s = eikgradient(vel3s, grd3s, src3s, rec3s, dobs3s, std3s, :gradsrcloc, extraparams=ep_s)
    @test m3_v ≈ m3_both && m3_s ≈ m3_both
    @test gv3_only ≈ gv3_both
    @test gs3_only ≈ gs3_both
    return
end

######################################################

function test_cartesian_and_curved_rays()
    ep = ExtraParams(refinearoundsrc=true)

    # 1. 2D Cartesian straight ray in constant velocity
    grd2 = Grid2DCart(hgrid=5.0, cooinit=(0.0, 0.0), grsize=(61, 61))
    vel2 = fill(4.0, 61, 61)
    src2 = [52.0 63.0]
    rec2 = [[248.0 237.0]]
    _, tt2 = eiktraveltime(vel2, grd2, src2, rec2, returntt=true, extraparams=ep)
    rays2 = tracerays(grd2, tt2, src2, rec2, steplen=0.1)
    path2 = rays2[1][1]
    @test path2[1, :]   ≈ vec(rec2[1])
    @test path2[end, :] ≈ vec(src2)
    p1 = vec(rec2[1]); p2 = vec(src2); dir2 = (p2 .- p1) ./ norm(p2 .- p1)
    max_dev2 = maximum(1:size(path2, 1)) do s
        v = path2[s, :] .- p1
        norm(v .- dot(v, dir2) .* dir2)
    end
    @test max_dev2 < 1.5 * grd2.hgrid

    # 2. 3D Cartesian straight ray in constant velocity
    grd3 = Grid3DCart(hgrid=10.0, cooinit=(0.0, 0.0, 0.0), grsize=(21, 21, 21))
    vel3 = fill(4.0, 21, 21, 21)
    src3 = [32.0 43.0 37.0]
    rec3 = [[168.0 157.0 163.0]]
    _, tt3 = eiktraveltime(vel3, grd3, src3, rec3, returntt=true, extraparams=ep)
    rays3 = tracerays(grd3, tt3, src3, rec3, steplen=0.1)
    path3 = rays3[1][1]
    @test path3[1, :]   ≈ vec(rec3[1])
    @test path3[end, :] ≈ vec(src3)
    q1 = vec(rec3[1]); q2 = vec(src3); dir3 = (q2 .- q1) ./ norm(q2 .- q1)
    max_dev3 = maximum(1:size(path3, 1)) do s
        v = path3[s, :] .- q1
        norm(v .- dot(v, dir3) .* dir3)
    end
    @test max_dev3 < 1.5 * grd3.hgrid

    # 3. 2D Cartesian curved ray in linear velocity gradient v(y) = v0 + g*y
    # Exact ray between (x1, 0) and (x2, 0) is a circular arc centered at ((x1+x2)/2, -v0/g)
    # with radius R = sqrt(((x2-x1)/2)^2 + (v0/g)^2).
    v0 = 2.0
    g  = 0.02
    grd_lg = Grid2DCart(hgrid=2.5, cooinit=(0.0, 0.0), grsize=(161, 81))
    nx, ny = grd_lg.grsize
    vel_lg = [v0 + g * grd_lg.y[j] for i in 1:nx, j in 1:ny]
    src_lg = [50.0  0.0]
    rec_lg = [[350.0 0.0]]
    _, tt_lg = eiktraveltime(vel_lg, grd_lg, src_lg, rec_lg, returntt=true, extraparams=ep)
    rays_lg = tracerays(grd_lg, tt_lg, src_lg, rec_lg, steplen=0.1)
    path_lg = rays_lg[1][1]

    xc = 0.5 * (src_lg[1, 1] + rec_lg[1][1, 1])
    yc = -v0 / g
    R_exact = hypot(0.5 * (rec_lg[1][1, 1] - src_lg[1, 1]), v0 / g)
    y_turn_exact = yc + R_exact  # maximum depth of exact turning ray (≈ 80.28)
    @test maximum(path_lg[:, 2]) > 0.85 * y_turn_exact  # ray genuinely dives into high-v medium
    max_rad_err = maximum(1:size(path_lg, 1)) do s
        abs(hypot(path_lg[s, 1] - xc, path_lg[s, 2] - yc) - R_exact)
    end
    @test max_rad_err < 3.0 * grd_lg.hgrid
    return
end

######################################################

function test_gradient_smoothing()
    # 1. radiussmoothgradsrc > 0 attenuates gradient at/near source without altering far field
    # 2D Cart
    grd2c = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(21, 21))
    vel2c = fill(4.0, 21, 21)
    src2c = [grd2c.x[11] grd2c.y[11]]  # on-grid source
    rec2c = [[grd2c.x[2] grd2c.y[2]; grd2c.x[20] grd2c.y[20]]]
    ep0 = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0, smoothgradkern=0)
    epR = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=3, smoothgradkern=0)
    epK = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0, smoothgradkern=3)
    dobs = [eiktraveltime(vel2c, grd2c, src2c, rec2c, extraparams=ep0)[1] .+ 0.5]
    stdobs = [fill(0.1, 2)]

    g0, _ = eikgradient(vel2c, grd2c, src2c, rec2c, dobs, stdobs, :gradvel, extraparams=ep0)
    gR, _ = eikgradient(vel2c, grd2c, src2c, rec2c, dobs, stdobs, :gradvel, extraparams=epR)
    gK, _ = eikgradient(vel2c, grd2c, src2c, rec2c, dobs, stdobs, :gradvel, extraparams=epK)
    @test abs(g0[11, 11]) > 0.0
    @test gR[11, 11] == 0.0                  # exact zero at on-grid source when radius > 0
    @test gR[2, 2] == g0[2, 2]               # far field untouched
    @test all(isfinite, gK) && maximum(abs, gK) < maximum(abs, g0)

    # 3D Cart
    grd3c = Grid3DCart(hgrid=10.0, cooinit=(0.0, 0.0, 0.0), grsize=(11, 11, 11))
    vel3c = fill(4.0, 11, 11, 11)
    src3c = [grd3c.x[6] grd3c.y[6] grd3c.z[6]]
    rec3c = [[grd3c.x[2] grd3c.y[2] grd3c.z[2]]]
    dobs3 = [eiktraveltime(vel3c, grd3c, src3c, rec3c, extraparams=ep0)[1] .+ 0.5]
    std3  = [fill(0.1, 1)]
    g3_0, _ = eikgradient(vel3c, grd3c, src3c, rec3c, dobs3, std3, :gradvel, extraparams=ep0)
    g3_R, _ = eikgradient(vel3c, grd3c, src3c, rec3c, dobs3, std3, :gradvel, extraparams=epR)
    g3_K, _ = eikgradient(vel3c, grd3c, src3c, rec3c, dobs3, std3, :gradvel, extraparams=epK)
    @test g3_R[6, 6, 6] == 0.0 && g3_R[2, 2, 2] == g3_0[2, 2, 2]
    @test all(isfinite, g3_K) && maximum(abs, g3_K) <= maximum(abs, g3_0)

    # 2D & 3D Spherical radiussmoothgradsrc > 0
    grd2s = Grid2DSphere(Δr=10.0, Δθ=0.3, cooinit=(2000.0, 30.0), grsize=(11, 11))
    vel2s = fill(5.0, 11, 11)
    src2s = [grd2s.r[6] grd2s.θ[6]]
    rec2s = [[grd2s.r[2] grd2s.θ[2]]]
    dobs2s = [eiktraveltime(vel2s, grd2s, src2s, rec2s, extraparams=ep0)[1] .+ 0.4]
    g2s_R, _ = eikgradient(vel2s, grd2s, src2s, rec2s, dobs2s, std3, :gradvel, extraparams=epR)
    @test g2s_R[6, 6] == 0.0 && all(isfinite, g2s_R)

    grd3s = Grid3DSphere(Δr=15.0, Δθ=0.5, Δφ=0.5, cooinit=(2000.0, 80.0, 20.0), grsize=(9, 9, 9))
    vel3s = fill(5.0, 9, 9, 9)
    src3s = [grd3s.r[5] grd3s.θ[5] grd3s.φ[5]]
    rec3s = [[grd3s.r[2] grd3s.θ[2] grd3s.φ[2]]]
    dobs3s = [eiktraveltime(vel3s, grd3s, src3s, rec3s, extraparams=ep0)[1] .+ 0.4]
    g3s_R, _ = eikgradient(vel3s, grd3s, src3s, rec3s, dobs3s, std3, :gradvel, extraparams=epR)
    @test g3s_R[5, 5, 5] == 0.0 && all(isfinite, g3s_R)
    return
end

######################################################

function test_hmc_wrappers()
    ep = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0)

    # 1. 2D Cartesian: EikonalProbVel (linear & logVel), EikonalProbSrcLoc, EikonalProbVelAndSrcLoc
    grd2 = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(11, 11))
    vel_true = [4.0 + 0.01 * grd2.y[j] for i in 1:11, j in 1:11]
    vel0     = [3.7 + 0.015 * grd2.y[j] for i in 1:11, j in 1:11]
    src      = [33.0 44.0]
    rec      = [[85.0 82.0; 22.0 88.0; 88.0 24.0]]
    dobs     = eiktraveltime(vel_true, grd2, [35.0 45.0], rec, extraparams=ep)
    stdobs   = [fill(0.1, 3)]

    for use_log in (false, true)
        pvel = EikonalProbVel(grd=grd2, dobs=dobs, stdobs=stdobs, coordsrc=src,
                              coordrec=rec, whichgrad=:gradvel, logVel=use_log, extraparams=ep)
        x = use_log ? vec(log.(vel0)) : vec(vel0)
        fval = pvel(x, :nlogpdf)
        gval = pvel(x, :gradnlogpdf)
        @test fval ≈ eikttimemisfit(vel0, grd2, src, rec, dobs, stdobs; extraparams=ep)
        # Spot-check gradient via FD on 10 indices
        dh = 1e-5
        for idx in (1, 15, 37, 61, 88, 121)
            xp = copy(x); xp[idx] += dh
            xm = copy(x); xm[idx] -= dh
            fd = (pvel(xp, :nlogpdf) - pvel(xm, :nlogpdf)) / (2 * dh)
            @test abs(gval[idx] - fd) <= 1e-5
        end
        @test_throws ErrorException pvel(x, :invalid_kind)
    end

    psrc = EikonalProbSrcLoc(grd=grd2, dobs=dobs, stdobs=stdobs, coordrec=rec,
                             velmod=vel0, whichgrad=:gradsrcloc, extraparams=ep)
    xs = vec(src)
    @test psrc(xs, :nlogpdf) ≈ eikttimemisfit(vel0, grd2, src, rec, dobs, stdobs; extraparams=ep)
    gs = psrc(xs, :gradnlogpdf)
    for d in 1:2
        dh = 1e-4
        xp = copy(xs); xp[d] += dh
        xm = copy(xs); xm[d] -= dh
        fd = (psrc(xp, :nlogpdf) - psrc(xm, :nlogpdf)) / (2 * dh)
        @test abs(gs[d] - fd) <= 1e-5
    end
    @test_throws ErrorException psrc(xs, :invalid_kind)

    for use_log in (false, true)
        pboth = EikonalProbVelAndSrcLoc(grd=grd2, dobs=dobs, stdobs=stdobs, coordrec=rec,
                                        whichgrad=:gradvelandsrcloc, logVel=use_log, extraparams=ep)
        xb = vcat(use_log ? vec(log.(vel0)) : vec(vel0), vec(src))
        @test pboth(xb, :nlogpdf) ≈ eikttimemisfit(vel0, grd2, src, rec, dobs, stdobs; extraparams=ep)
        gb = pboth(xb, :gradnlogpdf)
        dh = 1e-5
        for idx in (1, 61, length(xb) - 1, length(xb))
            xp = copy(xb); xp[idx] += dh
            xm = copy(xb); xm[idx] -= dh
            fd = (pboth(xp, :nlogpdf) - pboth(xm, :nlogpdf)) / (2 * dh)
            @test abs(gb[idx] - fd) <= 1e-5
        end
        @test_throws ErrorException pboth(xb, :invalid_kind)
    end

    # 2. 3D Spherical: verify HMC wrappers accept Grid3DSphere & 3D velmod
    grd3s = Grid3DSphere(Δr=20.0, Δθ=0.5, Δφ=0.5, cooinit=(5500.0, 80.0, 20.0), grsize=(7, 7, 7))
    vel3s = fill(6.0, 7, 7, 7)
    src3s = [5555.0 81.4 21.6]
    rec3s = [[5605.0 82.6 22.4]]
    dobs3s = [eiktraveltime(vel3s, grd3s, src3s, rec3s, extraparams=ep)[1] .+ 0.2]
    std3s  = [fill(0.1, 1)]
    pb3 = EikonalProbVelAndSrcLoc(grd=grd3s, dobs=dobs3s, stdobs=std3s, coordrec=rec3s,
                                  whichgrad=:gradvelandsrcloc, logVel=true, extraparams=ep)
    xb3 = vcat(vec(log.(vel3s)), vec(src3s))
    gb3 = pb3(xb3, :gradnlogpdf)
    @test isfinite(pb3(xb3, :nlogpdf)) && all(isfinite, gb3)
    for idx in (1, 172, length(xb3) - 2, length(xb3) - 1, length(xb3))
        dh = 1e-5
        xp = copy(xb3); xp[idx] += dh
        xm = copy(xb3); xm[idx] -= dh
        fd = (pb3(xp, :nlogpdf) - pb3(xm, :nlogpdf)) / (2 * dh)
        @test abs(gb3[idx] - fd) <= 1e-4
    end
    return
end

######################################################

function test_vtk_extension()
    if Base.find_package("WriteVTK") === nothing
        @info "WriteVTK not installed in test environment; skipping VTK extension tests."
        return
    end
    @eval using WriteVTK

    mktempdir() do tmpdir
        # 2D Cart
        g2c = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(6, 5))
        d2c = Dict("vel" => fill(3.0, 6, 5))
        for kind in ("points", "cells")
            base = joinpath(tmpdir, "cart2d_$kind")
            savemodelvtk(base, g2c, d2c; kind=kind)
            @test isfile(base * ".vtr") && filesize(base * ".vtr") > 0
        end
        @test_throws ErrorException savemodelvtk(joinpath(tmpdir, "bad"), g2c, d2c; kind="bad")

        # 3D Cart
        g3c = Grid3DCart(hgrid=10.0, cooinit=(0.0, 0.0, 0.0), grsize=(5, 4, 4))
        d3c = Dict("vel" => fill(3.0, 5, 4, 4))
        for kind in ("points", "cells")
            base = joinpath(tmpdir, "cart3d_$kind")
            savemodelvtk(base, g3c, d3c; kind=kind)
            @test isfile(base * ".vtr") && filesize(base * ".vtr") > 0
        end

        # 2D Sphere
        g2s = Grid2DSphere(Δr=10.0, Δθ=1.0, cooinit=(500.0, 20.0), grsize=(6, 5))
        d2s = Dict("vel" => fill(5.0, 6, 5))
        for kind in ("points", "cells")
            base = joinpath(tmpdir, "sph2d_$kind")
            savemodelvtk(base, g2s, d2s; kind=kind)
            @test isfile(base * ".vts") && filesize(base * ".vts") > 0
        end

        # 3D Sphere
        g3s = Grid3DSphere(Δr=10.0, Δθ=1.0, Δφ=1.0, cooinit=(500.0, 80.0, 20.0), grsize=(5, 4, 4))
        d3s = Dict("vel" => fill(5.0, 5, 4, 4))
        for kind in ("points", "cells")
            base = joinpath(tmpdir, "sph3d_$kind")
            savemodelvtk(base, g3s, d3s; kind=kind)
            @test isfile(base * ".vts") && filesize(base * ".vts") > 0
        end
    end
    return
end

######################################################

function test_input_validation()
    # Grid constructor assertions
    @test_throws AssertionError Grid2DCart(hgrid=0.0, cooinit=(0.0, 0.0), grsize=(5, 5))
    @test_throws AssertionError Grid2DCart(hgrid=-1.0, cooinit=(0.0, 0.0), grsize=(5, 5))
    @test_throws AssertionError Grid2DCart(hgrid=1.0, cooinit=(0.0, 0.0), grsize=(0, 5))
    @test_throws AssertionError Grid3DCart(hgrid=-1.0, cooinit=(0.0, 0.0, 0.0), grsize=(5, 5, 5))

    @test_throws AssertionError Grid2DSphere(Δr=1.0, Δθ=1.0, cooinit=(0.0, 10.0), grsize=(5, 5))
    @test_throws AssertionError Grid2DSphere(Δr=1.0, Δθ=1.0, cooinit=(-5.0, 10.0), grsize=(5, 5))
    @test_throws AssertionError Grid2DSphere(Δr=1.0, Δθ=10.0, cooinit=(100.0, 350.0), grsize=(5, 5))

    @test_throws AssertionError Grid3DSphere(Δr=1.0, Δθ=1.0, Δφ=1.0, cooinit=(0.0, 45.0, 10.0), grsize=(5, 5, 5))
    @test_throws AssertionError Grid3DSphere(Δr=1.0, Δθ=1.0, Δφ=1.0, cooinit=(100.0, 0.0, 10.0), grsize=(5, 5, 5))
    @test_throws AssertionError Grid3DSphere(Δr=1.0, Δθ=10.0, Δφ=1.0, cooinit=(100.0, 150.0, 10.0), grsize=(5, 5, 5))
    @test_throws AssertionError Grid3DSphere(Δr=-1.0, Δθ=1.0, Δφ=1.0, cooinit=(100.0, 45.0, 10.0), grsize=(5, 5, 5))

    # Velocity positivity & bounds checks
    g2c = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(10, 10))
    vel_ok = fill(3.0, 10, 10)
    vel_zero = copy(vel_ok); vel_zero[3, 3] = 0.0
    vel_neg  = copy(vel_ok); vel_neg[3, 3] = -1.0
    src_ok = [20.0 20.0]
    rec_ok = [[50.0 50.0]]

    @test_throws AssertionError eiktraveltime(vel_zero, g2c, src_ok, rec_ok)
    @test_throws AssertionError eiktraveltime(vel_neg,  g2c, src_ok, rec_ok)
    @test_throws AssertionError eiktraveltime(vel_ok, g2c, [-1.0 20.0], rec_ok)     # src out of bounds
    @test_throws AssertionError eiktraveltime(vel_ok, g2c, [95.0 20.0], rec_ok)     # src > x[end]=90
    @test_throws AssertionError eiktraveltime(vel_ok, g2c, src_ok, [[95.0 50.0]])   # rec out of bounds
    @test_throws AssertionError eiktraveltime(vel_ok, g2c, [20.0 20.0; 30.0 30.0], rec_ok) # mismatched nsrc

    dobs = eiktraveltime(vel_ok, g2c, src_ok, rec_ok)
    stdobs = [fill(0.1, 1)]
    @test_throws AssertionError eikgradient(vel_ok, g2c, src_ok, rec_ok, dobs, stdobs, :invalid_grad_kind)

    # 3D Spherical out-of-bounds checks
    g3s = Grid3DSphere(Δr=10.0, Δθ=1.0, Δφ=1.0, cooinit=(500.0, 80.0, 20.0), grsize=(6, 6, 6))
    vel3s = fill(5.0, 6, 6, 6)
    @test_throws AssertionError eiktraveltime(vel3s, g3s, [499.0 82.0 22.0], [[520.0 82.0 22.0]])
    @test_throws AssertionError eiktraveltime(vel3s, g3s, [520.0 82.0 22.0], [[520.0 86.0 22.0]])
    return
end

######################################################

function test_binheaps()
    BH = EikonalSolvers.BinHeaps

    function check_minheap_invariants(h)
        nh = h.Nh[]
        for i in 1:nh
            @test h.idxhan[h.handles[i]] == i
            l = 2 * i
            r = 2 * i + 1
            if l <= nh
                @test h.nodes[i] <= h.nodes[l]
            end
            if r <= nh
                @test h.nodes[i] <= h.nodes[r]
            end
        end
    end

    function check_maxheap_invariants(h)
        nh = h.Nh[]
        for i in 1:nh
            @test h.idxhan[h.handles[i]] == i
            l = 2 * i
            r = 2 * i + 1
            if l <= nh
                @test h.nodes[i] >= h.nodes[l]
            end
            if r <= nh
                @test h.nodes[i] >= h.nodes[r]
            end
        end
    end

    # 1. MinHeap: insert, decrease-key, increase-key (including leaf), pop in ascending order
    N = 40
    hmin = BH.init_minheap(N)
    vals = [sin(1.7 * k) * 100.0 for k in 1:N]
    for k in 1:N
        BH.insert_minheap!(hmin, vals[k], k)
    end
    check_minheap_invariants(hmin)
    @test BH.topval_heap(hmin)[1] ≈ minimum(vals)

    # Decrease-key & increase-key updates (including root and last element)
    vals[10] -= 250.0; BH.update_node_minheap!(hmin, vals[10], 10)
    vals[20] += 300.0; BH.update_node_minheap!(hmin, vals[20], 20)
    top_h = BH.topval_heap(hmin)[2]
    vals[top_h] += 500.0; BH.update_node_minheap!(hmin, vals[top_h], top_h)
    last_h = hmin.handles[hmin.Nh[]]
    vals[last_h] += 10.0; BH.update_node_minheap!(hmin, vals[last_h], last_h)
    check_minheap_invariants(hmin)

    popped_vals = Float64[]
    while hmin.Nh[] > 0
        han, v = BH.pop_minheap!(hmin)
        @test hmin.idxhan[han] == 0
        @test v == vals[han]
        push!(popped_vals, v)
    end
    @test issorted(popped_vals) && length(popped_vals) == N

    # build_minheap!
    hmin2 = BH.build_minheap!(copy(vals), N, collect(1:N))
    check_minheap_invariants(hmin2)
    @test BH.topval_heap(hmin2)[1] == minimum(vals)

    # 2. MaxHeap: insert, increase-key, decrease-key, pop in descending order
    hmax = BH.init_maxheap(N)
    vals2 = [cos(2.3 * k) * 100.0 for k in 1:N]
    for k in 1:N
        BH.insert_maxheap!(hmax, vals2[k], k)
    end
    check_maxheap_invariants(hmax)
    @test BH.topval_heap(hmax)[1] ≈ maximum(vals2)

    vals2[5]  += 250.0; BH.update_node_maxheap!(hmax, vals2[5], 5)
    vals2[15] -= 300.0; BH.update_node_maxheap!(hmax, vals2[15], 15)
    check_maxheap_invariants(hmax)

    popped_max = Float64[]
    while hmax.Nh[] > 0
        han, v = BH.pop_maxheap!(hmax)
        @test hmax.idxhan[han] == 0
        @test v == vals2[han]
        push!(popped_max, v)
    end
    @test issorted(popped_max; rev=true) && length(popped_max) == N

    # build_maxheap!
    hmax2 = BH.build_maxheap!(copy(vals2), N, collect(1:N))
    check_maxheap_invariants(hmax2)
    @test BH.topval_heap(hmax2)[1] == maximum(vals2)
    return
end
