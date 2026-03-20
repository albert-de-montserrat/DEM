using Test
using DEM

@testset "DEM.jl" begin
    @testset "semiaxes constructors" begin
        ax_single = semiaxes(1.0, 2.0, 3.0)
        @test length(ax_single) == 1
        @test getfield(ax_single[1], :a1) == 1.0
        @test getfield(ax_single[1], :a2) == 2.0
        @test getfield(ax_single[1], :a3) == 3.0

        ax_grid = semiaxes(1.0, 2.0, 1.0, 3.0, 4.0, 1.0, 5.0, 6.0, 1.0)
        @test length(ax_grid) == 8

        ax_arrays = semiaxes([1.0, 2.0], [3.0], [4.0, 5.0])
        @test length(ax_arrays) == 4
    end

    @testset "tensor cleanup" begin
        C = [ones(6, 6)]
        cleantensor!(C)

        @test all(iszero, C[1][1:3, 4:6])
        @test all(iszero, C[1][4:6, 1:3])
        @test C[1][4, 5] == 0.0
        @test C[1][4, 6] == 0.0
        @test C[1][5, 4] == 0.0
        @test C[1][5, 6] == 0.0
        @test C[1][6, 4] == 0.0
        @test C[1][6, 5] == 0.0
    end

    @testset "basic DEM solve" begin
        AX = semiaxes(10.0, 5.0, 1.0)
        C, outAx, outVol = dem(1.0, 10.0, 0.02, 0.01, AX; n1=4, n2=4)

        @test length(C) == 3
        @test length(outAx) == 3
        @test outVol == [0.0, 0.01, 0.02]
        @test all(size.(C) .== Ref((6, 6)))
        @test all(ax -> ax == [10.0, 5.0, 1.0], outAx)
        @test all(M -> all(isfinite, M), C)
    end
end
@b dem(1.0, 10.0, 0.02, 0.01, AX; n1=4, n2=4)