# DiffuseAreaLight - Per-triangle area light following pbrt-v4
#
# Each emissive triangle gets its own DiffuseAreaLight stored in scene.lights.
# Replaces EmissiveMaterial — emission now lives entirely on the light side.

"""
    DiffuseAreaLight

Per-triangle area light for emissive surfaces. Following pbrt-v4's DiffuseAreaLight,
stores triangle geometry for sampling and the emission for evaluation. Each emissive
triangle creates one, in the second data slot of the scene's light set (`light_set`). The
light BVH includes these for importance sampling, enabling MIS with BSDF sampling.

One concrete type whatever the triangle emits: an image is an index into the light set's
texture slot `LIGHT_IMAGES`, not a texture type of its own.

# Fields
- `vertices`: Triangle vertex positions (for uniform sampling)
- `normal`: Geometric normal of the triangle
- `area`: Triangle area (precomputed)
- `uv`: Vertex UV coordinates (for texture evaluation via barycentric interpolation)
- `Le`: Emitted radiance, where `image` is 0
- `image`: The emitted radiance's image (`light_texture!`), looked up at the hit's uv; 0 for none
- `scale`: Intensity multiplier applied to the emitted radiance
- `two_sided`: If true, emits from both sides of the surface
- `hidden`: Ray types its light is hidden from (see [`Visibility`](@ref))
"""
struct DiffuseAreaLight <: Light
    vertices::SVector{3, Point3f}
    normal::Normal3f
    area::Float32
    uv::SVector{3, Point2f}
    Le::RGBSpectrum
    image::Int32
    scale::Float32
    two_sided::Bool
    hidden::UInt8
end

"""`light` emitting what `emission` (`face_emission!`) says, with `scale` and `two_sided`."""
DiffuseAreaLight(light::DiffuseAreaLight, emission::Tuple{RGBSpectrum, Int32}, scale, two_sided) =
    DiffuseAreaLight(light.vertices, light.normal, light.area, light.uv, emission..., scale, two_sided, light.hidden)

with_hidden(l::DiffuseAreaLight, hidden::UInt8) =
    DiffuseAreaLight(l.vertices, l.normal, l.area, l.uv, l.Le, l.image, l.scale, l.two_sided, hidden)

# ============================================================================
# Emission Evaluation (pbrt-v4 DiffuseAreaLight::L)
# ============================================================================

"""
    arealight_Le(light::DiffuseAreaLight, lights, table, wo, n, uv, lambda) -> SpectralRadiance

Evaluate spectral emission at a surface point on this area light.
Following pbrt-v4 DiffuseAreaLight::L().
- `lights`: the light set, whose textures hold the emitted image
- `table`: RGBToSpectrumTable for spectral uplift
- `wo`: outgoing direction (toward camera)
- `n`: surface normal at hit point
- `uv`: texture coordinates at hit point
- `lambda`: sampled wavelengths
"""
@propagate_inbounds function arealight_Le(
    light::DiffuseAreaLight, lights,
    table::RGBToSpectrumTable, wo::Vec3f, n::Vec3f, uv::Point2f, lambda::Wavelengths
)
    # One-sided check
    if !light.two_sided && dot(wo, n) < 0f0
        return SpectralRadiance()
    end
    Le = light.image == Int32(0) ? light.Le : sample_texture_data(lights.textures[LIGHT_IMAGES][light.image], uv)
    # Area light emission uses illuminant spectrum (D65-weighted), matching pbrt-v4.
    # The caller must apply photometric normalization to light.scale for pbrt compat.
    return uplift_rgb_illuminant(table, Le * light.scale, lambda)
end

@inline needs_u(::DiffuseAreaLight) = true

# RGBSpectrum doesn't need GPU conversion
to_gpu(::Any, le::RGBSpectrum) = le
