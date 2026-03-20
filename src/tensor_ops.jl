@inline function interactiontensor(C::Tensor4, AX, cache)
    T = zero(Tensor4)
    surface = 0.0
    _a1, _a2, _a3 = inv(AX.a1), inv(AX.a2), inv(AX.a3)

    @inbounds for p in 1:cache.n1
        sinθp = cache.sinθ[p]
        cosθp = cache.cosθ[p]
        for q in 1:Int(cache.n2 ÷ 2)
            sinϕq = cache.sinϕ[q]
            cosϕq = cache.cosϕ[q]
            xi = Vector3(sinθp * cosϕq * _a1, sinθp * sinϕq * _a2, cosθp * _a3)
            Av = christoffelmatrix(C, xi)
            invAv = inv4x4(Av)
            T += tensorTcontribution(invAv, xi, sinθp)
            surface += sinθp
        end
    end

    return T / surface
end

@inline function voigt2tensor(A::AbstractMatrix{<:Real})
    return tensor_from_voigt(A)
end

@generated function tensor2voigt(A::Tensor4)
    entries = Any[]
    for r in 1:6, c in 1:6
        found = nothing
        for i in 1:3, j in 1:3, k in 1:3, l in 1:3
            if VoigtMap[i, j] == r && VoigtMap[k, l] == c
                found = :(A[$i, $j, $k, $l])
            end
        end
        push!(entries, found)
    end
    return :(Matrix6(tuple($(entries...))))
end

@generated function contraction(A::Tensor4, B::Tensor4)
    entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        terms = Any[]
        for m in 1:3, n in 1:3
            push!(terms, :(A[$i, $j, $m, $n] * B[$m, $n, $k, $l]))
        end
        push!(entries, foldl((x, y) -> :($x + $y), terms))
    end
    return :(Tensor4(tuple($(entries...))))
end

@inline function identityFourthOrder()
    return identity_fourth_order()
end

@generated function symmetricinteractiontensor(T::Tensor4)
    entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        push!(
            entries,
            :(0.25 * (T[$i, $j, $k, $l] + T[$j, $i, $k, $l] + T[$i, $j, $l, $k] + T[$j, $i, $l, $k])),
        )
    end
    return :(Tensor4(tuple($(entries...))))
end

@inline function inversefourth(X::Tensor4, β)
    Cab = cab_matrix(X, β)
    invCab = inv(Cab)
    return rebuild_tensor_from_basis(invCab, β)
end

@inline function βarray()
    b1 = @SMatrix [
        -1 / sqrt(6) 0.0 0.0
        0.0 -1 / sqrt(6) 0.0
        0.0 0.0 2 / sqrt(6)
    ]
    b2 = @SMatrix [
        -1 / sqrt(2) 0.0 0.0
        0.0 1 / sqrt(2) 0.0
        0.0 0.0 0.0
    ]
    b3 = @SMatrix [
        0.0 0.0 0.0
        0.0 0.0 1 / sqrt(2)
        0.0 1 / sqrt(2) 0.0
    ]
    b4 = @SMatrix [
        0.0 0.0 1 / sqrt(2)
        0.0 0.0 0.0
        1 / sqrt(2) 0.0 0.0
    ]
    b5 = @SMatrix [
        0.0 1 / sqrt(3) 0.0
        1 / sqrt(3) 0.0 0.0
        0.0 0.0 0.0
    ]
    b6 = @SMatrix [
        sqrt(3) 0.0 0.0
        0.0 sqrt(3) 0.0
        0.0 0.0 sqrt(3)
    ]
    return (b1, b2, b3, b4, b5, b6)
end

const BASIS = βarray()

@generated function christoffelmatrix(C::Tensor4, xi::Vector3)
    entries = Any[]
    for r in 1:4, t in 1:4
        if r == 4 && t == 4
            push!(entries, :(0.0))
        elseif r == 4 && t <= 3
            push!(entries, :(xi[$t]))
        elseif t == 4 && r <= 3
            push!(entries, :(xi[$r]))
        else
            terms = Any[]
            for u in 1:3, s in 1:3
                push!(terms, :(C[$r, $s, $t, $u] * xi[$s] * xi[$u]))
            end
            push!(entries, foldl((x, y) -> :($x + $y), terms))
        end
    end
    return :(Matrix4(tuple($(entries...))))
end

@generated function tensorTcontribution(invAv::Matrix4, xi::Vector3, sinθp::Float64)
    entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        push!(entries, :(invAv[$i, $k] * sinθp * xi[$j] * xi[$l]))
    end
    return :(Tensor4(tuple($(entries...))))
end

@generated function tensor_from_voigt(A)
    entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        push!(entries, :(Float64(A[VoigtMap[$i, $j], VoigtMap[$k, $l]])))
    end
    return :(Tensor4(tuple($(entries...))))
end

@generated function cab_matrix(X::Tensor4, β)
    entries = Any[]
    for Aidx in 1:6, Bidx in 1:6
        terms = Any[]
        for i in 1:3, j in 1:3, k in 1:3, l in 1:3
            push!(terms, :(X[$i, $j, $k, $l] * β[$Aidx][$i, $j] * β[$Bidx][$k, $l]))
        end
        push!(entries, foldl((x, y) -> :($x + $y), terms))
    end
    return :(Matrix6(tuple($(entries...))))
end

@generated function rebuild_tensor_from_basis(invCab::Matrix6, β)
    entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        terms = Any[]
        for Aidx in 1:6, Bidx in 1:6
            push!(terms, :(invCab[$Aidx, $Bidx] * β[$Aidx][$i, $j] * β[$Bidx][$k, $l]))
        end
        push!(entries, foldl((x, y) -> :($x + $y), terms))
    end
    return :(Tensor4(tuple($(entries...))))
end

@generated function identity_fourth_order()
    js_entries = Any[]
    jd_entries = Any[]
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        δik = i == k ? 1.0 : 0.0
        δil = i == l ? 1.0 : 0.0
        δjk = j == k ? 1.0 : 0.0
        δjl = j == l ? 1.0 : 0.0
        δij = i == j ? 1.0 : 0.0
        δkl = k == l ? 1.0 : 0.0
        js = 0.5 * (δik * δjl + δil * δjk)
        jd = js - δij * δkl / 3.0
        push!(js_entries, :($js))
        push!(jd_entries, :($jd))
    end
    return :((Tensor4(tuple($(js_entries...))), Tensor4(tuple($(jd_entries...)))))
end

@inline function det4x4(A)
    return @inbounds @fastmath (
        A[1, 1] * A[2, 2] * A[3, 3] * A[4, 4] +
        A[1, 1] * A[2, 3] * A[3, 4] * A[4, 2] +
        A[1, 1] * A[2, 4] * A[3, 2] * A[4, 3] - A[1, 1] * A[2, 4] * A[3, 3] * A[4, 2] -
        A[1, 1] * A[2, 3] * A[3, 2] * A[4, 4] - A[1, 1] * A[2, 2] * A[3, 4] * A[4, 3] -
        A[1, 2] * A[2, 1] * A[3, 3] * A[4, 4] - A[1, 3] * A[2, 1] * A[3, 4] * A[4, 2] -
        A[1, 3] * A[2, 1] * A[3, 2] * A[4, 3] +
        A[1, 4] * A[2, 1] * A[3, 3] * A[4, 2] +
        A[1, 3] * A[2, 1] * A[3, 2] * A[4, 4] +
        A[1, 2] * A[2, 1] * A[3, 4] * A[4, 3] +
        A[1, 2] * A[2, 3] * A[3, 1] * A[4, 4] +
        A[1, 3] * A[2, 4] * A[3, 1] * A[4, 2] +
        A[1, 4] * A[2, 2] * A[3, 1] * A[4, 3] - A[1, 4] * A[2, 3] * A[3, 1] * A[4, 2] -
        A[1, 3] * A[2, 2] * A[3, 1] * A[4, 4] - A[1, 2] * A[2, 4] * A[3, 1] * A[4, 3] -
        A[1, 2] * A[2, 3] * A[3, 4] * A[4, 1] - A[1, 3] * A[2, 4] * A[3, 2] * A[4, 1] -
        A[1, 4] * A[2, 2] * A[3, 3] * A[4, 1] +
        A[1, 4] * A[2, 3] * A[3, 2] * A[4, 1] +
        A[1, 3] * A[2, 2] * A[3, 4] * A[4, 1] +
        A[1, 2] * A[2, 4] * A[3, 3] * A[4, 1]
    )
end

@inline @fastmath function adjA(A)
    a11 = @inbounds (
        A[2, 2] * A[3, 3] * A[4, 4] +
        A[2, 3] * A[3, 4] * A[4, 2] +
        A[2, 4] * A[3, 2] * A[4, 3] - A[2, 4] * A[3, 3] * A[4, 2] -
        A[2, 3] * A[3, 2] * A[4, 4] - A[2, 2] * A[3, 4] * A[4, 3]
    )
    a12 = @inbounds (
        -A[1, 2] * A[3, 3] * A[4, 4] - A[1, 3] * A[3, 4] * A[4, 2] -
        A[1, 4] * A[3, 2] * A[4, 3] +
        A[1, 4] * A[3, 3] * A[4, 2] +
        A[1, 3] * A[3, 2] * A[4, 4] +
        A[1, 2] * A[3, 4] * A[4, 3]
    )
    a13 = @inbounds (
        A[1, 2] * A[2, 3] * A[4, 4] +
        A[1, 3] * A[2, 4] * A[4, 2] +
        A[1, 4] * A[2, 2] * A[4, 3] - A[1, 4] * A[2, 3] * A[4, 2] -
        A[1, 3] * A[2, 2] * A[4, 4] - A[1, 2] * A[2, 4] * A[4, 3]
    )
    a14 = @inbounds (
        -A[1, 2] * A[2, 3] * A[3, 4] - A[1, 3] * A[2, 4] * A[3, 2] -
        A[1, 4] * A[2, 2] * A[3, 3] +
        A[1, 4] * A[2, 3] * A[3, 2] +
        A[1, 3] * A[2, 2] * A[3, 4] +
        A[1, 2] * A[2, 4] * A[3, 3]
    )
    a21 = @inbounds (
        -A[2, 1] * A[3, 3] * A[4, 4] - A[2, 3] * A[3, 4] * A[4, 1] -
        A[2, 4] * A[3, 1] * A[4, 3] +
        A[2, 4] * A[3, 3] * A[4, 1] +
        A[2, 3] * A[3, 1] * A[4, 4] +
        A[2, 1] * A[3, 4] * A[4, 3]
    )
    a22 = @inbounds (
        A[1, 1] * A[3, 3] * A[4, 4] +
        A[1, 3] * A[3, 4] * A[4, 2] +
        A[1, 4] * A[3, 1] * A[4, 3] - A[1, 4] * A[3, 3] * A[4, 1] -
        A[1, 3] * A[3, 1] * A[4, 4] - A[1, 1] * A[3, 4] * A[4, 3]
    )
    a23 = @inbounds (
        -A[1, 1] * A[2, 3] * A[4, 4] - A[1, 3] * A[2, 4] * A[4, 1] -
        A[1, 4] * A[2, 1] * A[4, 3] +
        A[1, 4] * A[2, 3] * A[4, 1] +
        A[1, 3] * A[2, 1] * A[4, 4] +
        A[1, 1] * A[2, 4] * A[4, 3]
    )
    a24 = @inbounds (
        A[1, 1] * A[2, 3] * A[3, 4] +
        A[1, 3] * A[2, 4] * A[3, 1] +
        A[1, 4] * A[2, 1] * A[3, 3] - A[1, 4] * A[2, 3] * A[3, 1] -
        A[1, 3] * A[2, 1] * A[3, 4] - A[1, 1] * A[2, 4] * A[3, 3]
    )
    a31 = @inbounds (
        A[2, 1] * A[3, 2] * A[4, 4] +
        A[2, 2] * A[3, 4] * A[4, 1] +
        A[2, 4] * A[3, 1] * A[4, 2] - A[2, 4] * A[3, 2] * A[4, 1] -
        A[2, 2] * A[3, 1] * A[4, 4] - A[2, 1] * A[3, 4] * A[4, 2]
    )
    a32 = @inbounds (
        -A[1, 1] * A[3, 2] * A[4, 4] - A[1, 2] * A[3, 4] * A[4, 1] -
        A[1, 4] * A[3, 1] * A[4, 2] +
        A[1, 4] * A[3, 2] * A[4, 1] +
        A[1, 2] * A[3, 1] * A[4, 4] +
        A[1, 1] * A[3, 4] * A[4, 2]
    )
    a33 = @inbounds (
        A[1, 1] * A[2, 2] * A[4, 4] +
        A[1, 2] * A[2, 4] * A[4, 1] +
        A[1, 4] * A[2, 1] * A[4, 2] - A[1, 4] * A[2, 2] * A[4, 1] -
        A[1, 2] * A[2, 1] * A[4, 4] - A[1, 1] * A[2, 4] * A[4, 2]
    )
    a34 = @inbounds (
        -A[1, 1] * A[2, 2] * A[3, 4] - A[1, 2] * A[2, 4] * A[3, 1] -
        A[1, 4] * A[2, 1] * A[3, 2] +
        A[1, 4] * A[2, 2] * A[3, 1] +
        A[1, 2] * A[2, 1] * A[3, 4] +
        A[1, 1] * A[2, 4] * A[3, 2]
    )
    a41 = @inbounds (
        -A[2, 1] * A[3, 2] * A[4, 3] - A[2, 2] * A[3, 3] * A[4, 1] -
        A[2, 3] * A[3, 1] * A[4, 2] +
        A[2, 3] * A[3, 2] * A[4, 1] +
        A[2, 2] * A[3, 1] * A[4, 3] +
        A[2, 1] * A[3, 3] * A[4, 2]
    )
    a42 = @inbounds (
        A[1, 1] * A[3, 2] * A[4, 3] +
        A[1, 2] * A[3, 3] * A[4, 1] +
        A[1, 3] * A[3, 1] * A[4, 2] - A[1, 3] * A[3, 2] * A[4, 1] -
        A[1, 2] * A[3, 1] * A[4, 3] - A[1, 1] * A[3, 3] * A[4, 2]
    )
    a43 = @inbounds (
        -A[1, 1] * A[2, 2] * A[4, 3] - A[1, 2] * A[2, 3] * A[4, 1] -
        A[1, 3] * A[2, 1] * A[4, 2] +
        A[1, 3] * A[2, 2] * A[4, 1] +
        A[1, 2] * A[2, 1] * A[4, 3] +
        A[1, 1] * A[2, 3] * A[4, 2]
    )
    a44 = @inbounds (
        A[1, 1] * A[2, 2] * A[3, 3] +
        A[1, 2] * A[2, 3] * A[3, 1] +
        A[1, 3] * A[2, 1] * A[3, 2] - A[1, 3] * A[2, 2] * A[3, 1] -
        A[1, 2] * A[2, 1] * A[3, 3] - A[1, 1] * A[2, 3] * A[3, 2]
    )
    return Matrix4((a11, a12, a13, a14, a21, a22, a23, a24, a31, a32, a33, a34, a41, a42, a43, a44))
end

@inline function inv4x4(A)
    adj = adjA(A)
    d = det4x4(A)
    return adj / d
end
