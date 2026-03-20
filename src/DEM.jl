__precompile__(true)

module DEM

using LinearAlgebra, CSV, DataFrames, StaticArrays

export dem, semiaxes, saveIO, cleantensor!

const Tensor4 = SArray{Tuple{3,3,3,3},Float64,4,81}
const Matrix3 = SMatrix{3,3,Float64,9}
const Matrix4 = SMatrix{4,4,Float64,16}
const Matrix6 = SMatrix{6,6,Float64,36}
const Vector3 = SVector{3,Float64}
const VoigtMap = @SMatrix Int8[1 6 5; 6 2 4; 5 4 3]

struct Axis{T<:AbstractFloat}
    a1::T
    a2::T
    a3::T
end

struct Tcache
    n1::Int
    n2::Int
    sinθ::Vector{Float64}
    cosθ::Vector{Float64}
    sinϕ::Vector{Float64}
    cosϕ::Vector{Float64}
end

include("tensor_ops.jl")

@inline semiaxes(a1::Float64, a2::Float64, a3::Float64) = [Axis(a1, a2, a3)]
@inline semiaxes(a1::Real, a2::Real, a3::Real) = [Axis(float(a1), float(a2), float(a3))]

@inline function semiaxes(
    a10::Number,
    a1f::Number,
    Δ1::Number,
    a20::Number,
    a2f::Number,
    Δ2::Number,
    a30::Number,
    a3f::Number,
    Δ3::Number,
)
    a1 = collect(float.(range(a10, a1f; step=Δ1)))
    a2 = collect(float.(range(a20, a2f; step=Δ2)))
    a3 = collect(float.(range(a30, a3f; step=Δ3)))
    ax = Axis{Float64}[]
    sizehint!(ax, length(a1) * length(a2) * length(a3))
    for i1 in eachindex(a1), i2 in eachindex(a2), i3 in eachindex(a3)
        push!(ax, Axis(a1[i1], a2[i2], a3[i3]))
    end
    return ax
end

@inline function semiaxes(a10, a1f, a20, a2f, a30, a3f, da)
    a1 = collect(float.(range(a10, a1f; step=da)))
    a2 = collect(float.(range(a20, a2f; step=da)))
    a3 = collect(float.(range(a30, a3f; step=da)))
    ax = Axis{Float64}[]
    sizehint!(ax, length(a1) * length(a2) * length(a3))
    for i1 in eachindex(a1), i2 in eachindex(a2), i3 in eachindex(a3)
        push!(ax, Axis(a1[i1], a2[i2], a3[i3]))
    end
    return ax
end

@inline function semiaxes(a1::AbstractArray, a2::AbstractArray, a3::AbstractArray)
    ax = Axis{Float64}[]
    sizehint!(ax, length(a1) * length(a2) * length(a3))
    for i in eachindex(a1), j in eachindex(a2), k in eachindex(a3)
        push!(ax, Axis(float(a1[i]), float(a2[j]), float(a3[k])))
    end
    return ax
end

function dem(ηinc, ηmat, ϕf, dϕ, AX; n1=100, n2=100)
    ηincf = float(ηinc)
    ηmatf = float(ηmat)
    ϕ = collect(range(float(dϕ), float(ϕf); step=float(dϕ)))
    cache = getTcache(n1, n2)
    Js, Jd = identityFourthOrder()
    Citensor = (2 * ηincf) * Jd
    Cmtensor = (2 * ηmatf) * Jd

    nsteps = length(ϕ) + 1
    total = length(AX) * nsteps
    CdemVoigt = Matrix{Float64}[]
    outAx = Vector{Float64}[]
    outVol = Float64[]
    sizehint!(CdemVoigt, total)
    sizehint!(outAx, total)
    sizehint!(outVol, total)

    for axis in AX
        solvedem!(CdemVoigt, outAx, outVol, Js, Jd, Cmtensor, Citensor, axis, dϕ, ϕ, BASIS, cache)
    end

    return CdemVoigt, outAx, outVol
end

function solvedem!(CdemVoigt, outAx, outVol, Js, Jd, Cmtensor, Citensor, AX, dϕ, ϕ, β, cache)
    c0dem = Cmtensor

    push!(CdemVoigt, Matrix(tensor2voigt(c0dem)))
    push!(outAx, [AX.a1, AX.a2, AX.a3])
    push!(outVol, 0.0)

    for ϕi in ϕ
        c0dem = RK4(Js, Jd, Citensor, c0dem, β, ϕi, dϕ, AX, cache)
        push!(CdemVoigt, Matrix(tensor2voigt(c0dem)))
        push!(outAx, [AX.a1, AX.a2, AX.a3])
        push!(outVol, ϕi)
    end
end

@inline function RK4(Js, Jd, Cinc3, c0dem, β, ϕ, dϕ, AX, cache)
    ϕi = log(1 + dϕ / (1 - ϕ))
    dC1 = greenfunction(Js, Jd, c0dem, Cinc3, β, ϕi, AX, cache)
    c1 = c0dem + 0.5 * dC1
    dC2 = greenfunction(Js, Jd, c1, Cinc3, β, ϕi, AX, cache)
    c2 = c0dem + 0.5 * dC2
    dC3 = greenfunction(Js, Jd, c2, Cinc3, β, ϕi, AX, cache)
    c3 = c0dem + dC3
    dC4 = greenfunction(Js, Jd, c3, Cinc3, β, ϕi, AX, cache)
    return c0dem + (dC1 + 2.0 * dC2 + 2.0 * dC3 + dC4) / 6.0
end

@inline function greenfunction(Js, Jd, Ctemp, Cinc3, β, ϕ, AX, cache)
    T = interactiontensor(Ctemp, AX, cache)
    Ts = symmetricinteractiontensor(T)
    dC = Cinc3 - Ctemp
    SdC = contraction(Ts, dC)
    Ai = Js + SdC
    invAi = inversefourth(Ai, β)
    invAiDev = contraction(Jd, invAi)
    return contraction(dC, invAiDev) * ϕ
end

function getTcache(n1, n2)
    dθ, dϕ = π / n1, 2π / n2
    θ = collect(range(dθ; stop=π, length=n1))
    ϕ = collect(range(dϕ; stop=2π, length=n2))
    return Tcache(n1, n2, sin.(θ), cos.(θ), sin.(ϕ), cos.(ϕ))
end

 

function saveIO(C, outAx, outVol, outName)
    n = length(C)
    η11 = Vector{Float32}(undef, n)
    η22 = similar(η11)
    η33 = similar(η11)
    η44 = similar(η11)
    η55 = similar(η11)
    η66 = similar(η11)
    η12 = similar(η11)
    η13 = similar(η11)
    η23 = similar(η11)
    a1 = similar(η11)
    a2 = similar(η11)
    a3 = similar(η11)
    ϕ = similar(η11)

    Threads.@threads for i in 1:n
        a1[i] = outAx[i][1]
        a2[i] = outAx[i][2]
        a3[i] = outAx[i][3]
        ϕ[i] = outVol[i]
        η11[i] = C[i][1, 1]
        η22[i] = C[i][2, 2]
        η33[i] = C[i][3, 3]
        η44[i] = C[i][4, 4]
        η55[i] = C[i][5, 5]
        η66[i] = C[i][6, 6]
        η12[i] = C[i][1, 2]
        η13[i] = C[i][1, 3]
        η23[i] = C[i][2, 3]
    end

    df = DataFrame(;
        nu11=η11,
        nu22=η22,
        nu33=η33,
        nu44=η44,
        nu55=η55,
        nu66=η66,
        nu12=η12,
        nu13=η13,
        nu23=η23,
        a1=a1,
        a2=a2,
        a3=a3,
        phi=ϕ,
    )
    return CSV.write(outName, df)
end

function cleantensor!(C)
    @inbounds for ll in eachindex(C)
        for i in 1:3, j in 4:6
            C[ll][i, j] = 0.0
            C[ll][j, i] = 0.0
        end
        for i in 4:6, j in 4:6
            if i != j
                C[ll][i, j] = 0.0
            end
        end
    end
end


end
