# Light indices: how the light BVH and the emitting triangles name a light
#
# The light set's slots (`light_set`) are numbered flat, `LightData` first, for the
# light BVH's tables; a triangle names its light by `SetKey`.

# ============================================================================
# flat_to_light_index - Convert flat index to SetKey
# ============================================================================

"""
    flat_to_light_index(lights::StaticMultiTypeSet, flat_idx::Int32) -> SetKey

Convert a flat 1-based index to a SetKey (SetKey) for StaticMultiTypeSet.
The flat index counts across all typed arrays in order.
"""
@propagate_inbounds @generated function flat_to_light_index(
    lights::Raycore.StaticMultiTypeSet{Data, Textures}, flat_idx::Int32
) where {Data<:Tuple, Textures}
    N = length(Data.parameters)
    if N == 0
        return :(SetKey())
    end

    # Build cumulative length checks
    # For each type slot i, check if flat_idx <= cumsum[i]
    branches = Expr[]
    for i in 1:N
        # Compute cumulative sum up to slot i
        cumsum_expr = if i == 1
            :(Int32(length(lights.data[1])))
        else
            foldl((a, j) -> :(Int32(length(lights.data[$j])) + $a),
                  1:i, init=:(Int32(0)))
        end

        prev_cumsum = if i == 1
            :(Int32(0))
        else
            foldl((a, j) -> :(Int32(length(lights.data[$j])) + $a),
                  1:(i-1), init=:(Int32(0)))
        end

        push!(branches, quote
            if flat_idx <= $cumsum_expr
                vec_idx = UInt32(flat_idx - $prev_cumsum)
                return SetKey(UInt32($i), vec_idx)
            end
        end)
    end

    quote
        $(branches...)
        # Fallback - return last valid index
        return SetKey(UInt32($N), UInt32(length(lights.data[$N])))
    end
end

# ============================================================================
# Area-light ids: how an emissive triangle names its light
# ============================================================================
#
# A triangle names its light by `SetKey`, packed into the one UInt32 its
# `TriangleMeta` has for it: type slot in the top byte, index within the slot
# below. Not by flat index: the flat order is by type slot, so a light appended
# to an earlier slot (a constant emitter after a textured one) renumbers every
# light behind it, and the triangles that stored the old numbers then shine
# with their neighbour's light. A `SetKey` never moves. 0 means "no light".

const AREALIGHT_VEC_BITS = 24

function pack_arealight(k::SetKey)
    k.vec_idx < (UInt32(1) << AREALIGHT_VEC_BITS) ||
        error("more than $(2^AREALIGHT_VEC_BITS - 1) area lights of one type")
    k.type_idx < (UInt32(1) << (32 - AREALIGHT_VEC_BITS)) || error("too many light types")
    return (k.type_idx << AREALIGHT_VEC_BITS) | k.vec_idx
end

@propagate_inbounds arealight_key(id::UInt32) =
    SetKey(id >> AREALIGHT_VEC_BITS, id & ((UInt32(1) << AREALIGHT_VEC_BITS) - UInt32(1)))

"""
    light_flat_index(lights, key) -> Int32

The flat index of `key` in the set as it is now: the lengths of the type slots
before it plus its place in its own. The inverse of `flat_to_light_index`, for
the flat-indexed light BVH tables.
"""
@propagate_inbounds @generated function light_flat_index(
    lights::Raycore.StaticMultiTypeSet{Data, Textures}, key::SetKey
) where {Data<:Tuple, Textures}
    N = length(Data.parameters)
    branches = [quote
        if key.type_idx == UInt32($i)
            return $(foldl((a, j) -> :(Int32(length(lights.data[$j])) + $a), 1:(i-1); init = :(Int32(0)))) +
                   Int32(key.vec_idx)
        end
    end for i in 1:N]
    return quote
        $(branches...)
        return Int32(0)
    end
end

# For light bounds: pbrt-v4's bounds and powers take a spectrum's maximum.
@propagate_inbounds function luminance(s::RGBIlluminantSpectrum)
    # Use MaxValue() matching pbrt-v4's approach for light bounds/power estimation:
    # scale * rsp.MaxValue() * illuminant->MaxValue()
    max_value(s)
end
