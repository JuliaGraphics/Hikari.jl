# What kind of light the kernels see is a `LightData`'s `kind` (light-data.jl). An emitting
# triangle, the light set's other type, is at a finite place.
is_infinite_light(::Light) = false

"""The ray types `light` is hidden from, as `hidden_rays(::Visibility)`."""
@inline hidden_rays(light::Light) = light.hidden
"""`light` hidden from the ray types `hidden`."""
with_hidden(light::L, hidden::UInt8) where {L <: Light} = Base.typename(L).wrapper(light, hidden)
