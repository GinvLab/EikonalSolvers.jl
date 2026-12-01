

using Test
using EikonalSolvers
using Distributed
using LinearAlgebra

# Run tests

# get all the functions
include("test_cartesian_2D.jl")
include("test_cartesian_3D.jl")
include("test_spherical.jl")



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

