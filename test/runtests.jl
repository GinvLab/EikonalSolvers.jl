

using Test
using EikonalSolvers
using Distributed
using LinearAlgebra

# Run tests

# get all the functions
include("test_cartesian_2D.jl")
include("test_cartesian_3D.jl")
include("test_spherical.jl")
include("test_physics_and_edgecases.jl")
include("test_api_and_extensions.jl")



nwor = nworkers()
println("Number of workers available: $nwor")

# 2D
@testset "Eikonal vs. analytical solutions const. vel. [2D Cart. coord.]" begin
    test_fwdtt_2D_constvel()
end
@testset "Eikonal vs. analytical sol., lin. grad. vel. [2D Cart. coord.]" begin
    test_fwdtt_2D_lingrad()
end

@testset "Gradient w.r.t. velocity vs. finite differences [2D Cart. coord.]" begin
    test_gradvel_2D()
end
@testset "Gradient w.r.t. source loc. vs. finite differences [2D Cart. coord.]" begin
    test_gradsrc_2D()
end
@testset "Gradients for source on grid point [2D Cart. coord.]" begin
    test_grad_ongrid_2D()
end

# 3D
@testset "Eikonal vs. analytical solutions const. vel. [3D Cart. coord.]" begin
    test_fwdtt_3D_constvel()
end

@testset "Eikonal vs. analytical sol., lin. grad. vel. [3D Cart. coord.]" begin
    test_fwdtt_3D_lingrad()
end

@testset "Gradient w.r.t. velocity vs. finite differences [3D Cart. coord.]" begin
    test_gradvel_3D()
end
@testset "Gradient w.r.t. source loc. vs. finite differences [3D Cart. coord.]" begin
    test_gradsrc_3D()
end
@testset "Gradients for source on grid point [3D Cart. coord.]" begin
    test_grad_ongrid_3D()
end

# Spherical 2D & 3D
@testset "Eikonal & ray tracing vs. analytical const. vel. [2D Spherical]" begin
    test_fwdtt_2Dsphere_constvel()
end
@testset "Gradients (vel & src loc, on/off grid) vs. FD [2D Spherical]" begin
    test_grad_2Dsphere()
end
@testset "Eikonal & ray tracing vs. analytical const. vel. [3D Spherical]" begin
    test_fwdtt_3Dsphere_constvel()
end
@testset "Gradients (vel & src loc, on/off grid) vs. FD [3D Spherical]" begin
    test_grad_3Dsphere()
end

# Physics, convergence, reciprocity & edge cases
@testset "Grid-refinement convergence [2D/3D Cart & Spherical]" begin
    test_grid_convergence()
end
@testset "Source-receiver reciprocity [2D/3D Cart & Spherical]" begin
    test_reciprocity()
end
@testset "Sharp velocity contrast, head waves & discontinuous gradients" begin
    test_sharp_contrast_and_headwaves()
end
@testset "Non-constant analytical radial velocity v(r)=a*r [2D/3D Spherical]" begin
    test_spherical_nonconstant_analytical()
end
@testset "Cartesian vs. Spherical physical consistency [2D & 3D]" begin
    test_cartesian_vs_spherical_consistency()
end
@testset "Boundary, corner, halfway-node & spherical edge cases" begin
    test_boundary_and_edge_cases()
end

# API, parallelism, ray tracing, HMC, VTK, validation & BinHeaps
@testset "Parallel consistency (:serial/:sharedmem/:distribmem) & multi-source" begin
    test_parallel_and_multisource()
end
@testset "Cartesian straight & linear-gradient curved ray tracing" begin
    test_cartesian_and_curved_rays()
end
@testset "Gradient smoothing (radiussmoothgradsrc & smoothgradkern)" begin
    test_gradient_smoothing()
end
@testset "HMC wrappers (EikonalProbVel, SrcLoc, VelAndSrcLoc & logVel)" begin
    test_hmc_wrappers()
end
@testset "VTK extension (savemodelvtk points & cells)" begin
    test_vtk_extension()
end
@testset "Input validation & error handling" begin
    test_input_validation()
end
@testset "Binary heaps (BinHeapMin & BinHeapMax invariants)" begin
    test_binheaps()
end

