######################################################
##   Physics, Convergence & Edge-Case Tests         ##
######################################################

function test_grid_convergence()
    # Use refinearoundsrc=false so the physical discretization genuinely halves at each level
    # (fixed noderadius with refinement would cover 100% of the coarsest grid).
    ep = ExtraParams(refinearoundsrc=false)

    # 1. 2D Cartesian: constant velocity, halving h -> 40, 20, 10
    v0 = 3.0
    errs_2d_inf = Float64[]
    errs_2d_l2  = Float64[]
    for (h, n) in ((40.0, 21), (20.0, 41), (10.0, 81))
        grd = Grid2DCart(hgrid=h, cooinit=(0.0, 0.0), grsize=(n, n))
        vel = fill(v0, n, n)
        src = [400.0 400.0]
        rec = [[80.0 80.0]]
        _, tt = eiktraveltime(vel, grd, src, rec, returntt=true, extraparams=ep)
        diff = [tt[1][i, j] - hypot(grd.x[i] - 400.0, grd.y[j] - 400.0) / v0 for i in 1:n, j in 1:n]
        push!(errs_2d_inf, maximum(abs, diff))
        push!(errs_2d_l2, sqrt(sum(abs2, diff) / length(diff)))
    end
    @test errs_2d_inf[2] < errs_2d_inf[1] && errs_2d_inf[3] < errs_2d_inf[2]
    @test errs_2d_l2[2]  < errs_2d_l2[1]  && errs_2d_l2[3]  < errs_2d_l2[2]
    @test log2(errs_2d_l2[1] / errs_2d_l2[3]) / 2.0 > 0.75

    # 2. 3D Cartesian: constant velocity, halving h -> 80, 40, 20
    errs_3d_l2 = Float64[]
    for (h, n) in ((80.0, 9), (40.0, 17), (20.0, 33))
        grd = Grid3DCart(hgrid=h, cooinit=(0.0, 0.0, 0.0), grsize=(n, n, n))
        vel = fill(v0, n, n, n)
        src = [320.0 320.0 320.0]
        rec = [[80.0 80.0 80.0]]
        _, tt = eiktraveltime(vel, grd, src, rec, returntt=true, extraparams=ep)
        diff = [tt[1][i, j, k] - sqrt((grd.x[i] - 320.0)^2 + (grd.y[j] - 320.0)^2 + (grd.z[k] - 320.0)^2) / v0
                for i in 1:n, j in 1:n, k in 1:n]
        push!(errs_3d_l2, sqrt(sum(abs2, diff) / length(diff)))
    end
    @test errs_3d_l2[2] < errs_3d_l2[1] && errs_3d_l2[3] < errs_3d_l2[2]
    @test log2(errs_3d_l2[1] / errs_3d_l2[3]) / 2.0 > 0.55

    # 3. 2D Spherical: constant velocity, halving (Δr, Δθ)
    errs_s2d_l2 = Float64[]
    for (dr, dθ, nr, nθ) in ((8.0, 0.8, 13, 13), (4.0, 0.4, 25, 25), (2.0, 0.2, 49, 49))
        grd = Grid2DSphere(Δr=dr, Δθ=dθ, cooinit=(500.0, 20.0), grsize=(nr, nθ))
        vel = fill(5.0, nr, nθ)
        src = [548.0 24.8]
        rec = [[508.0 20.8]]
        _, tt = eiktraveltime(vel, grd, src, rec, returntt=true, extraparams=ep)
        xs, ys = _sph2d_cart(src[1, 1], src[1, 2])
        diff = [tt[1][i, j] - hypot(_sph2d_cart(grd.r[i], grd.θ[j])[1] - xs,
                                    _sph2d_cart(grd.r[i], grd.θ[j])[2] - ys) / 5.0
                for i in 1:nr, j in 1:nθ]
        push!(errs_s2d_l2, sqrt(sum(abs2, diff) / length(diff)))
    end
    @test errs_s2d_l2[2] < errs_s2d_l2[1] && errs_s2d_l2[3] < errs_s2d_l2[2]
    @test log2(errs_s2d_l2[1] / errs_s2d_l2[3]) / 2.0 > 0.55

    # 4. 3D Spherical: constant velocity, halving (Δr, Δθ, Δφ)
    errs_s3d_l2 = Float64[]
    for (dr, dθ, dφ, n) in ((16.0, 0.8, 0.8, 9), (8.0, 0.4, 0.4, 17))
        grd = Grid3DSphere(Δr=dr, Δθ=dθ, Δφ=dφ, cooinit=(1000.0, 80.0, 20.0), grsize=(n, n, n))
        vel = fill(5.0, n, n, n)
        src = [1064.0 83.2 23.2]
        rec = [[1016.0 80.8 20.8]]
        _, tt = eiktraveltime(vel, grd, src, rec, returntt=true, extraparams=ep)
        xs, ys, zs = _sph3d_cart(src[1, 1], src[1, 2], src[1, 3])
        diff = [begin
                    x, y, z = _sph3d_cart(grd.r[i], grd.θ[j], grd.φ[k])
                    tt[1][i, j, k] - sqrt((x - xs)^2 + (y - ys)^2 + (z - zs)^2) / 5.0
                end for i in 1:n, j in 1:n, k in 1:n]
        push!(errs_s3d_l2, sqrt(sum(abs2, diff) / length(diff)))
    end
    @test errs_s3d_l2[2] < errs_s3d_l2[1]
    return
end

######################################################

function test_reciprocity()
    ep = ExtraParams(refinearoundsrc=true)

    # 1. 2D Cartesian heterogeneous velocity (background gradient + low/high anomalies)
    grd2c = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(61, 51))
    nx, ny = grd2c.grsize
    vel2c = [3.0 + 0.004 * grd2c.y[j] +
             0.9 * exp(-((grd2c.x[i] - 250.0)^2 + (grd2c.y[j] - 220.0)^2) / 8000.0) -
             0.7 * exp(-((grd2c.x[i] - 420.0)^2 + (grd2c.y[j] - 310.0)^2) / 6000.0)
             for i in 1:nx, j in 1:ny]
    pts2c = [65.0 75.0; 525.0 415.0; 185.0 435.0; 485.0 95.0]
    for a in 1:3, b in (a+1):4
        t_ab = eiktraveltime(vel2c, grd2c, pts2c[a:a, :], [pts2c[b:b, :]], extraparams=ep)[1][1]
        t_ba = eiktraveltime(vel2c, grd2c, pts2c[b:b, :], [pts2c[a:a, :]], extraparams=ep)[1][1]
        @test abs(t_ab - t_ba) / t_ab < 5e-3
    end

    # 2. 3D Cartesian heterogeneous velocity
    grd3c = Grid3DCart(hgrid=20.0, cooinit=(0.0, 0.0, 0.0), grsize=(21, 21, 21))
    nx, ny, nz = grd3c.grsize
    vel3c = [3.5 + 0.003 * grd3c.z[k] +
             0.8 * exp(-((grd3c.x[i] - 180.0)^2 + (grd3c.y[j] - 200.0)^2 + (grd3c.z[k] - 220.0)^2) / 12000.0)
             for i in 1:nx, j in 1:ny, k in 1:nz]
    pA3 = [50.0 70.0 60.0]
    pB3 = [340.0 310.0 330.0]
    t_ab = eiktraveltime(vel3c, grd3c, pA3, [pB3], extraparams=ep)[1][1]
    t_ba = eiktraveltime(vel3c, grd3c, pB3, [pA3], extraparams=ep)[1][1]
    @test abs(t_ab - t_ba) / t_ab < 1e-2

    # 3. 2D Spherical heterogeneous velocity
    grd2s = Grid2DSphere(Δr=5.0, Δθ=0.5, cooinit=(500.0, 20.0), grsize=(31, 31))
    nr, nθ = grd2s.grsize
    vel2s = [4.0 + 0.015 * (grd2s.r[i] - 500.0) + 0.6 * sind(20.0 * (grd2s.θ[j] - 20.0))
             for i in 1:nr, j in 1:nθ]
    sA2 = [522.0 22.3]
    sB2 = [628.0 32.7]
    t_ab = eiktraveltime(vel2s, grd2s, sA2, [sB2], extraparams=ep)[1][1]
    t_ba = eiktraveltime(vel2s, grd2s, sB2, [sA2], extraparams=ep)[1][1]
    @test abs(t_ab - t_ba) / t_ab < 5e-3

    # 4. 3D Spherical heterogeneous velocity
    grd3s = Grid3DSphere(Δr=10.0, Δθ=0.5, Δφ=0.5, cooinit=(1000.0, 80.0, 20.0), grsize=(17, 17, 17))
    nr, nθ, nφ = grd3s.grsize
    vel3s = [4.5 + 0.01 * (grd3s.r[i] - 1000.0) + 0.5 * cosd(30.0 * (grd3s.θ[j] - 80.0)) * sind(30.0 * (grd3s.φ[k] - 20.0))
             for i in 1:nr, j in 1:nθ, k in 1:nφ]
    sA3 = [1025.0 81.3 21.4]
    sB3 = [1135.0 86.7 26.6]
    t_ab = eiktraveltime(vel3s, grd3s, sA3, [sB3], extraparams=ep)[1][1]
    t_ba = eiktraveltime(vel3s, grd3s, sB3, [sA3], extraparams=ep)[1][1]
    @test abs(t_ab - t_ba) / t_ab < 1e-2
    return
end

######################################################

function test_sharp_contrast_and_headwaves()
    # Two-layer refractor: v1 = 2.0 for z <= z0, v2 = 5.0 for z > z0
    v1, v2 = 2.0, 5.0
    z0 = 100.0
    grd = Grid2DCart(hgrid=5.0, cooinit=(0.0, 0.0), grsize=(201, 41))
    nx, ny = grd.grsize
    vel = [grd.y[j] <= z0 ? v1 : v2 for i in 1:nx, j in 1:ny]

    src = [50.0 0.0]
    # Offsets spanning both direct-arrival and refracted head-wave regimes
    # Critical crossover distance x_cross = 2*z0*sqrt((v2+v1)/(v2-v1)) ≈ 305.5
    offsets = [100.0, 200.0, 450.0, 650.0, 850.0]
    recs = hcat(src[1, 1] .+ offsets, zeros(length(offsets)))
    ep = ExtraParams(refinearoundsrc=true)
    ttpicks = eiktraveltime(vel, grd, src, [recs], extraparams=ep)[1]

    for (idx, x) in enumerate(offsets)
        t_direct = x / v1
        t_head = x / v2 + 2.0 * z0 * sqrt(v2^2 - v1^2) / (v1 * v2)
        t_exact = min(t_direct, t_head)
        @test abs(ttpicks[idx] - t_exact) / t_exact < 0.03
        if x > 400.0
            # Head wave must arrive strictly before the direct wave
            @test ttpicks[idx] < t_direct - 20.0
        end
    end

    # Adjoint gradient accuracy across a sharp velocity discontinuity (2D Cart)
    grd_g = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(21, 15))
    nx_g, ny_g = grd_g.grsize
    vel_true = [grd_g.y[j] <= 60.0 ? 2.5 : 5.0 for i in 1:nx_g, j in 1:ny_g]
    vel_mod  = [grd_g.y[j] <= 60.0 ? 2.3 : 4.7 for i in 1:nx_g, j in 1:ny_g]
    src_g = [33.0 14.0]
    rec_g = [[172.0 13.0; 155.0 112.0; 94.0 123.0]]
    ep_g = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0)
    dobs = eiktraveltime(vel_true, grd_g, [35.0 15.0], rec_g, extraparams=ep_g)
    stdobs = [fill(0.1, size(dobs[1]))]
    gvel, gsrc, _ = eikgradient(vel_mod, grd_g, src_g, rec_g, dobs, stdobs, :gradvelandsrcloc, extraparams=ep_g)

    dh_v = 1e-4
    max_vdiff = 0.0
    for j in 1:ny_g, i in 1:nx_g
        vp = copy(vel_mod); vp[i, j] += dh_v
        vm = copy(vel_mod); vm[i, j] -= dh_v
        fd = (eikttimemisfit(vp, grd_g, src_g, rec_g, dobs, stdobs; extraparams=ep_g) -
              eikttimemisfit(vm, grd_g, src_g, rec_g, dobs, stdobs; extraparams=ep_g)) / (2 * dh_v)
        max_vdiff = max(max_vdiff, abs(gvel[i, j] - fd))
    end
    @test max_vdiff <= 1e-4

    dh_s = 1e-4
    for d in 1:2
        sp = copy(src_g); sp[1, d] += dh_s
        sm = copy(src_g); sm[1, d] -= dh_s
        fd = (eikttimemisfit(vel_mod, grd_g, sp, rec_g, dobs, stdobs; extraparams=ep_g) -
              eikttimemisfit(vel_mod, grd_g, sm, rec_g, dobs, stdobs; extraparams=ep_g)) / (2 * dh_s)
        @test abs(gsrc[1, d] - fd) <= 1e-4
    end
    return
end

######################################################

function test_spherical_nonconstant_analytical()
    # Exact Earth-flattening analytical solution for radial velocity v(r) = a * r:
    # T(r, ψ) = (1/a) * sqrt( (ln(r / r_s))^2 + ψ^2 ), where ψ is central angle in radians.
    a = 0.01

    # 1. 2D Spherical
    grd2 = Grid2DSphere(Δr=5.0, Δθ=0.5, cooinit=(400.0, 20.0), grsize=(41, 41))
    nr, nθ = grd2.grsize
    vel2 = [a * grd2.r[i] for i in 1:nr, j in 1:nθ]
    src2 = [500.0 30.0]
    rec2 = [[420.0 22.0]]
    ep = ExtraParams(refinearoundsrc=true)
    _, tt2 = eiktraveltime(vel2, grd2, src2, rec2, returntt=true, extraparams=ep)
    rs, θs = src2[1, 1], src2[1, 2]
    maxerr2 = 0.0
    maxval2 = 0.0
    for j in 1:nθ, i in 1:nr
        ψ = abs(deg2rad(grd2.θ[j] - θs))
        t_ex = sqrt(log(grd2.r[i] / rs)^2 + ψ^2) / a
        maxerr2 = max(maxerr2, abs(tt2[1][i, j] - t_ex))
        maxval2 = max(maxval2, t_ex)
    end
    @test maxerr2 / maxval2 < 0.015

    # 2. 3D Spherical
    grd3 = Grid3DSphere(Δr=10.0, Δθ=0.6, Δφ=0.6, cooinit=(800.0, 80.0, 20.0), grsize=(21, 21, 21))
    nr, nθ, nφ = grd3.grsize
    vel3 = [a * grd3.r[i] for i in 1:nr, j in 1:nθ, k in 1:nφ]
    src3 = [900.0 86.0 26.0]
    rec3 = [[820.0 81.0 21.0]]
    _, tt3 = eiktraveltime(vel3, grd3, src3, rec3, returntt=true, extraparams=ep)
    rs, θs, φs = src3[1, 1], src3[1, 2], src3[1, 3]
    maxerr3 = 0.0
    maxval3 = 0.0
    for k in 1:nφ, j in 1:nθ, i in 1:nr
        sθ = sind(0.5 * (grd3.θ[j] - θs))
        sφ = sind(0.5 * (grd3.φ[k] - φs))
        hav = clamp(sθ * sθ + sind(grd3.θ[j]) * sind(θs) * sφ * sφ, 0.0, 1.0)
        ψ = 2.0 * asin(sqrt(hav))
        t_ex = sqrt(log(grd3.r[i] / rs)^2 + ψ^2) / a
        maxerr3 = max(maxerr3, abs(tt3[1][i, j, k] - t_ex))
        maxval3 = max(maxval3, t_ex)
    end
    @test maxerr3 / maxval3 < 0.025
    return
end

######################################################

function test_cartesian_vs_spherical_consistency()
    ep = ExtraParams(refinearoundsrc=true)

    # 2D: same physical heterogeneous velocity field v(x, y) evaluated on Grid2DCart and Grid2DSphere
    v_phys2(x, y) = 4.0 + 0.005 * (x - 500.0) + 0.003 * (y - 300.0)
    grd_s2 = Grid2DSphere(Δr=4.0, Δθ=0.4, cooinit=(500.0, 20.0), grsize=(36, 46))
    nr, nθ = grd_s2.grsize
    vel_s2 = [v_phys2(_sph2d_cart(grd_s2.r[i], grd_s2.θ[j])...) for i in 1:nr, j in 1:nθ]

    # Bounding Cartesian box covering the 2D spherical sector
    xs_all = [_sph2d_cart(grd_s2.r[i], grd_s2.θ[j])[1] for i in 1:nr, j in 1:nθ]
    ys_all = [_sph2d_cart(grd_s2.r[i], grd_s2.θ[j])[2] for i in 1:nr, j in 1:nθ]
    h2 = 4.0
    x0, y0 = floor(minimum(xs_all) - 20.0), floor(minimum(ys_all) - 20.0)
    nx2 = ceil(Int, (maximum(xs_all) + 20.0 - x0) / h2) + 1
    ny2 = ceil(Int, (maximum(ys_all) + 20.0 - y0) / h2) + 1
    grd_c2 = Grid2DCart(hgrid=h2, cooinit=(x0, y0), grsize=(nx2, ny2))
    vel_c2 = [v_phys2(grd_c2.x[i], grd_c2.y[j]) for i in 1:nx2, j in 1:ny2]

    src_s2 = [570.0 29.0]
    recs_s2 = [520.0 23.0; 620.0 35.0; 530.0 34.0; 610.0 24.0]
    src_c2 = hcat(_sph2d_cart(src_s2[1, 1], src_s2[1, 2])...)
    recs_c2 = reduce(vcat, [hcat(_sph2d_cart(recs_s2[r, 1], recs_s2[r, 2])...) for r in 1:size(recs_s2, 1)])

    tt_s2 = eiktraveltime(vel_s2, grd_s2, src_s2, [recs_s2], extraparams=ep)[1]
    tt_c2 = eiktraveltime(vel_c2, grd_c2, src_c2, [recs_c2], extraparams=ep)[1]
    @test maximum(abs.(tt_s2 .- tt_c2) ./ tt_c2) < 0.015

    # 3D: same physical heterogeneous velocity field v(x, y, z) on Grid3DCart and Grid3DSphere
    v_phys3(x, y, z) = 5.0 + 0.002 * (x - 950.0) - 0.0015 * (y - 400.0) + 0.0025 * (z - 100.0)
    grd_s3 = Grid3DSphere(Δr=8.0, Δθ=0.5, Δφ=0.5, cooinit=(1000.0, 82.0, 20.0), grsize=(19, 17, 17))
    nr, nθ, nφ = grd_s3.grsize
    vel_s3 = [v_phys3(_sph3d_cart(grd_s3.r[i], grd_s3.θ[j], grd_s3.φ[k])...)
              for i in 1:nr, j in 1:nθ, k in 1:nφ]

    pts3 = [_sph3d_cart(grd_s3.r[i], grd_s3.θ[j], grd_s3.φ[k]) for i in 1:nr, j in 1:nθ, k in 1:nφ]
    h3 = 8.0
    xc0 = floor(minimum(p -> p[1], pts3) - 16.0)
    yc0 = floor(minimum(p -> p[2], pts3) - 16.0)
    zc0 = floor(minimum(p -> p[3], pts3) - 16.0)
    nx3 = ceil(Int, (maximum(p -> p[1], pts3) + 16.0 - xc0) / h3) + 1
    ny3 = ceil(Int, (maximum(p -> p[2], pts3) + 16.0 - yc0) / h3) + 1
    nz3 = ceil(Int, (maximum(p -> p[3], pts3) + 16.0 - zc0) / h3) + 1
    grd_c3 = Grid3DCart(hgrid=h3, cooinit=(xc0, yc0, zc0), grsize=(nx3, ny3, nz3))
    vel_c3 = [v_phys3(grd_c3.x[i], grd_c3.y[j], grd_c3.z[k]) for i in 1:nx3, j in 1:ny3, k in 1:nz3]

    src_s3 = [1072.0 86.0 24.0]
    recs_s3 = [1024.0 83.5 21.5; 1120.0 88.5 26.5]
    src_c3 = hcat(_sph3d_cart(src_s3[1, 1], src_s3[1, 2], src_s3[1, 3])...)
    recs_c3 = reduce(vcat, [hcat(_sph3d_cart(recs_s3[r, 1], recs_s3[r, 2], recs_s3[r, 3])...) for r in 1:2])

    tt_s3 = eiktraveltime(vel_s3, grd_s3, src_s3, [recs_s3], extraparams=ep)[1]
    tt_c3 = eiktraveltime(vel_c3, grd_c3, src_c3, [recs_c3], extraparams=ep)[1]
    @test maximum(abs.(tt_s3 .- tt_c3) ./ tt_c3) < 0.02
    return
end

######################################################

function test_boundary_and_edge_cases()
    # 1. Boundary & corner sources (including refinearoundsrc = true where fine box clips)
    # 2D Cart
    grd2c = Grid2DCart(hgrid=10.0, cooinit=(0.0, 0.0), grsize=(17, 17))
    vel2c = fill(4.0, 17, 17)
    rec2c = [[120.0 130.0; 90.0 50.0]]
    boundary_srcs_2c = [
        [0.0   0.0],    # corner (min, min)
        [160.0 160.0],  # corner (max, max)
        [0.0   83.0],   # left edge
        [83.0  160.0],  # top edge
    ]
    for src in boundary_srcs_2c, ref in (false, true)
        ep = ExtraParams(refinearoundsrc=ref, radiussmoothgradsrc=0)
        tt = eiktraveltime(vel2c, grd2c, src, rec2c, extraparams=ep)
        @test all(isfinite, tt[1]) && all(>(0.0), tt[1])
        dobs = [tt[1] .+ 0.2]
        stdobs = [fill(0.1, 2)]
        gv, gs, m = eikgradient(vel2c, grd2c, src, rec2c, dobs, stdobs, :gradvelandsrcloc, extraparams=ep)
        @test isfinite(m) && all(isfinite, gv) && all(isfinite, gs)
    end

    # 3D Cart corner & face sources
    grd3c = Grid3DCart(hgrid=10.0, cooinit=(0.0, 0.0, 0.0), grsize=(11, 11, 11))
    vel3c = fill(4.0, 11, 11, 11)
    rec3c = [[75.0 65.0 85.0]]
    for src in ([0.0 0.0 0.0], [100.0 100.0 100.0], [0.0 53.0 47.0]), ref in (false, true)
        ep = ExtraParams(refinearoundsrc=ref, radiussmoothgradsrc=0)
        tt = eiktraveltime(vel3c, grd3c, src, rec3c, extraparams=ep)
        @test all(isfinite, tt[1]) && tt[1][1] > 0.0
        gv, m = eikgradient(vel3c, grd3c, src, rec3c, [tt[1] .+ 0.1], [fill(0.1, 1)], :gradvel, extraparams=ep)
        @test isfinite(m) && all(isfinite, gv)
    end

    # 3D Spherical boundary & corner sources
    grd3s = Grid3DSphere(Δr=15.0, Δθ=0.5, Δφ=0.5, cooinit=(1000.0, 80.0, 20.0), grsize=(9, 9, 9))
    vel3s = fill(5.0, 9, 9, 9)
    rec3s = [[1090.0 82.5 22.5]]
    for src in ([1000.0 80.0 20.0], [1120.0 84.0 24.0]), ref in (false, true)
        ep = ExtraParams(refinearoundsrc=ref, radiussmoothgradsrc=0)
        tt = eiktraveltime(vel3s, grd3s, src, rec3s, extraparams=ep)
        @test all(isfinite, tt[1]) && tt[1][1] > 0.0
    end

    # 2. Halfway-node sources (exercises halfway tie-breaking in sourceboxloctt!)
    half_src_2c = [grd2c.x[8] + 0.5 * grd2c.hgrid   grd2c.y[8] + 0.5 * grd2c.hgrid]
    for ref in (false, true)
        ep = ExtraParams(refinearoundsrc=ref, radiussmoothgradsrc=0)
        tt = eiktraveltime(vel2c, grd2c, half_src_2c, rec2c, extraparams=ep)
        @test all(isfinite, tt[1]) && all(>(0.0), tt[1])
        gv, gs, m = eikgradient(vel2c, grd2c, half_src_2c, rec2c, [tt[1] .+ 0.2], [fill(0.1, 2)],
                                :gradvelandsrcloc, extraparams=ep)
        @test isfinite(m) && all(isfinite, gv) && all(isfinite, gs)
    end

    half_src_3s = [grd3s.r[4] + 0.5 * grd3s.Δr  grd3s.θ[4] + 0.5 * grd3s.Δθ  grd3s.φ[4] + 0.5 * grd3s.Δφ]
    tt_h3s = eiktraveltime(vel3s, grd3s, half_src_3s, rec3s, extraparams=ExtraParams(refinearoundsrc=false))
    @test all(isfinite, tt_h3s[1]) && tt_h3s[1][1] > 0.0

    # 3. Coincident source and receiver (T == 0) & receiver on exact grid node
    src_on = [grd2c.x[9] grd2c.y[9]]
    tt_zero = eiktraveltime(vel2c, grd2c, src_on, [src_on], extraparams=ExtraParams(refinearoundsrc=false))
    @test tt_zero[1][1] ≈ 0.0 atol=1e-12
    src_off = [grd2c.x[9] + 3.2  grd2c.y[9] + 4.1]
    tt_near = eiktraveltime(vel2c, grd2c, src_off, [src_off], extraparams=ExtraParams(refinearoundsrc=false))
    @test tt_near[1][1] >= 0.0 && tt_near[1][1] < 0.75 * grd2c.hgrid / 4.0

    # 4. Spherical edge cases: near-pole θ, negative & high φ, anisotropic cells
    # 4a. Near-pole 3D spherical (θ ∈ [8°, 16°]) + negative longitude (φ ∈ [-20°, -4°])
    grd_pole = Grid3DSphere(Δr=20.0, Δθ=1.0, Δφ=2.0, cooinit=(2000.0, 8.0, -20.0), grsize=(9, 9, 9))
    vel_pole = fill(6.0, 9, 9, 9)
    src_pole = [2085.0 12.3 -11.4]
    rec_pole = [[2030.0 9.4 -17.2; 2145.0 14.7 -6.3]]
    ep_p_ref = ExtraParams(refinearoundsrc=true, radiussmoothgradsrc=0)
    tt_p = eiktraveltime(vel_pole, grd_pole, src_pole, rec_pole, extraparams=ep_p_ref)[1]
    for r in 1:2
        xs, ys, zs = _sph3d_cart(src_pole[1, 1], src_pole[1, 2], src_pole[1, 3])
        xr, yr, zr = _sph3d_cart(rec_pole[1][r, 1], rec_pole[1][r, 2], rec_pole[1][r, 3])
        t_ex = sqrt((xr - xs)^2 + (yr - ys)^2 + (zr - zs)^2) / 6.0
        @test abs(tt_p[r] - t_ex) / t_ex < 0.08
    end
    ep_p = ExtraParams(refinearoundsrc=false, radiussmoothgradsrc=0)
    tt_p_u = eiktraveltime(vel_pole, grd_pole, src_pole, rec_pole, extraparams=ep_p)[1]
    dobs_p = [tt_p_u .+ 0.3]
    std_p  = [fill(0.1, 2)]
    gv_p, gs_p, _ = eikgradient(vel_pole, grd_pole, src_pole, rec_pole, dobs_p, std_p,
                                :gradvelandsrcloc, extraparams=ep_p)
    for d in 1:3
        dh = 1e-4
        sp = copy(src_pole); sp[1, d] += dh
        sm = copy(src_pole); sm[1, d] -= dh
        fd = (eikttimemisfit(vel_pole, grd_pole, sp, rec_pole, dobs_p, std_p; extraparams=ep_p) -
              eikttimemisfit(vel_pole, grd_pole, sm, rec_pole, dobs_p, std_p; extraparams=ep_p)) / (2 * dh)
        @test abs(gs_p[1, d] - fd) <= 1e-4
    end

    # 4b. High longitude φ ∈ [340°, 360°]
    grd_hi = Grid3DSphere(Δr=20.0, Δθ=1.0, Δφ=2.5, cooinit=(2000.0, 80.0, 340.0), grsize=(9, 9, 9))
    tt_hi = eiktraveltime(fill(6.0, 9, 9, 9), grd_hi, [2080.0 84.0 350.0], [[2040.0 82.0 345.0]], extraparams=ep_p)
    @test isfinite(tt_hi[1][1]) && tt_hi[1][1] > 0.0

    # 4c. Anisotropic 2D spherical cells (r*Δθ_rad ≈ 3.5 * Δr)
    grd_aniso = Grid2DSphere(Δr=5.0, Δθ=1.0, cooinit=(1000.0, 30.0), grsize=(15, 13))
    vel_aniso = [5.0 + 0.03 * i for i in 1:15, j in 1:13]
    src_a = [1036.5 35.4]
    rec_a = [[1012.0 32.1; 1062.0 39.8]]
    dobs_a = [eiktraveltime(vel_aniso, grd_aniso, src_a, rec_a, extraparams=ep_p)[1] .+ 0.25]
    std_a  = [fill(0.1, 2)]
    gv_a, gs_a, _ = eikgradient(vel_aniso, grd_aniso, src_a, rec_a, dobs_a, std_a,
                                :gradvelandsrcloc, extraparams=ep_p)
    for d in 1:2
        dh = 1e-4
        sp = copy(src_a); sp[1, d] += dh
        sm = copy(src_a); sm[1, d] -= dh
        fd = (eikttimemisfit(vel_aniso, grd_aniso, sp, rec_a, dobs_a, std_a; extraparams=ep_p) -
              eikttimemisfit(vel_aniso, grd_aniso, sm, rec_a, dobs_a, std_a; extraparams=ep_p)) / (2 * dh)
        @test abs(gs_a[1, d] - fd) <= 1e-4
    end
    return
end
