# ============================================================================
# The lights as the kernels see them: two types, whatever a scene holds
# ============================================================================
#
# A light set with a type per kind of light (and per spectrum type of each) gave
# every kernel that reads lights a signature of its own per combination a scene
# had: a scene with a sun compiled other kernels than one with a point light. As
# in pbrt-v4 and Cycles, the kernels see a closed set instead. Every light but the
# emitting triangles is a `LightData`, one flat struct whose `kind` says what it
# is, and every emitting triangle a `DiffuseAreaLight`. A scene's light set has a
# slot for each from the start (`light_set`), and an environment's image and
# sampling tables are indices into the set's texture slots, which are fixed too
# (`LIGHT_TEXTURES`). The light types a user builds (`PointLight`, `SunLight`,
# ...) describe a light; storing one in a light set turns it into a `LightData`.

"""The kinds of light a [`LightData`](@ref Hikari.LightData) is, its `kind`."""
module LightKind
const NONE        = UInt8(0)
const POINT       = UInt8(1)
const SPOT        = UInt8(2)
const DIRECTIONAL = UInt8(3)
const SUN         = UInt8(4)
const AMBIENT     = UInt8(5)
const ENVIRONMENT = UInt8(6)
end

"""
The texture slots of every scene's light set, as `(element type, dimensions)`, in this order: images
(an environment's, an emitting triangle's), and the 2D and the 1D sampling tables of environments.
"""
const LIGHT_TEXTURES = ((RGBSpectrum, 2), (Float32, 2), (Float32, 1))
const LIGHT_IMAGES = 1
const LIGHT_TABLES_2D = 2
const LIGHT_TABLES_1D = 3

"""
Where an environment's sampling distribution (a [`Distribution2D`](@ref)) is: its tables as indices
into the texture slots `LIGHT_TABLES_2D` and `LIGHT_TABLES_1D` of the light set.
"""
struct DistributionTextures
    conditional_func::Int32
    conditional_cdf::Int32
    conditional_func_int::Int32
    marginal_func::Int32
    marginal_cdf::Int32
    marginal_func_int::Float32
    nu::Int32
    nv::Int32
end
DistributionTextures() = DistributionTextures(0, 0, 0, 0, 0, 0f0, 0, 0)

"""
    LightData

Every light but an emitting triangle, as a light set stores it and the kernels read it: what it
is (`kind`, a [`LightKind`](@ref)) and the fields of all kinds, of which each kind reads its own.
"""
struct LightData <: Light
    kind::UInt8
    """Ray types its light is hidden from (see [`Visibility`](@ref))."""
    hidden::UInt8
    """What the light emits, radiance or intensity; an environment's is its image."""
    i::RGBIlluminantSpectrum
    scale::Float32
    """
    The `luminance` of the spectrum the light was given, which its power is estimated from (an
    `RGBSpectrum`'s is not its illuminant spectrum's); an environment's is its scale's.
    """
    brightness::Float32
    """Where a point or spot light is."""
    position::Point3f
    """The way a directional light or the sun shines; a spot light's axis."""
    direction::Vec3f
    """A spot light's world to light space, its cone around +z; the rotation of an environment's map."""
    rotation::Mat3f
    cos_total_width::Float32
    cos_falloff_start::Float32
    """The sun's angular size, in radians."""
    angular_diameter::Float32
    corona_falloff::Float32
    """An environment's image, in texture slot `LIGHT_IMAGES`."""
    image::Int32
    """An environment's sampling tables."""
    tables::DistributionTextures
end

function LightData(kind::UInt8, hidden::UInt8, i::Spectrum, scale::Float32;
                   brightness::Float32 = luminance(i), position::Point3f = Point3f(0), direction::Vec3f = Vec3f(0, 0, 1),
                   rotation::Mat3f = Mat3f(I), cos_total_width::Float32 = 0f0, cos_falloff_start::Float32 = 0f0,
                   angular_diameter::Float32 = 0f0, corona_falloff::Float32 = 0f0, image::Int32 = Int32(0),
                   tables::DistributionTextures = DistributionTextures())
    return LightData(kind, hidden, illuminant(i), scale, brightness, position, direction, rotation, cos_total_width,
                     cos_falloff_start, angular_diameter, corona_falloff, image, tables)
end

"""No light: what a vacated slot holds."""
LightData() = LightData(LightKind.NONE, 0x00, RGBSpectrum(0f0), 0f0)

"""`l` with the fields named in `changes` replaced."""
LightData(l::LightData; changes...) = LightData((get(changes, f, getfield(l, f)) for f in fieldnames(LightData))...)

"""The illuminant spectrum the kernels uplift: what they made of an `RGBSpectrum` on every lookup."""
illuminant(s::RGBIlluminantSpectrum) = s
illuminant(s::RGBSpectrum) = rgb_illuminant_spectrum(get_srgb_table(), s.c[1], s.c[2], s.c[3])

LightData(l::PointLight) = LightData(LightKind.POINT, l.hidden, l.i, l.scale; position = l.position)
LightData(l::SpotLight) =
    LightData(LightKind.SPOT, l.hidden, l.i, l.scale; position = l.position,
              direction = normalize(l.light_to_world(Vec3f(0, 0, 1))),
              rotation = l.world_to_light.m[Vec(1, 2, 3), Vec(1, 2, 3)],
              cos_total_width = l.cos_total_width, cos_falloff_start = l.cos_falloff_start)
LightData(l::DirectionalLight) = LightData(LightKind.DIRECTIONAL, l.hidden, l.i, l.scale; direction = l.direction)
LightData(l::SunLight) =
    LightData(LightKind.SUN, l.hidden, l.i, l.scale; direction = l.direction,
              angular_diameter = l.angular_diameter, corona_falloff = l.corona_falloff)
LightData(l::AmbientLight) = LightData(LightKind.AMBIENT, l.hidden, l.i, l.scale)

"""
    LightData(set, light, old = LightData())

`light` as `set` stores it, its textures stored in `set`: in the texture slots of `old`, the light
it replaces, where `old` has them.
"""
LightData(::Raycore.MultiTypeSet, l::Light, ::LightData = LightData()) = LightData(l)
LightData(::Raycore.MultiTypeSet, l::LightData, ::LightData = LightData()) = l

function LightData(set::Raycore.MultiTypeSet, l::EnvironmentLight, old::LightData = LightData())
    env = l.env_map
    d = env.distribution
    t = old.tables
    tables = DistributionTextures(
        light_texture!(set, LIGHT_TABLES_2D, d.conditional_func, t.conditional_func),
        light_texture!(set, LIGHT_TABLES_2D, d.conditional_cdf, t.conditional_cdf),
        light_texture!(set, LIGHT_TABLES_1D, d.conditional_func_int, t.conditional_func_int),
        light_texture!(set, LIGHT_TABLES_1D, d.marginal_func, t.marginal_func),
        light_texture!(set, LIGHT_TABLES_1D, d.marginal_cdf, t.marginal_cdf),
        d.marginal_func_int, d.nu, d.nv)
    # Only the scale's first channel scales the map, as it always did.
    return LightData(LightKind.ENVIRONMENT, l.hidden, RGBSpectrum(0f0), l.scale.c[1];
                     brightness = luminance(l.scale), rotation = env.rotation,
                     image = light_texture!(set, LIGHT_IMAGES, env.data, old.image), tables)
end

"""
    light_texture!(set, slot, data, idx = 0) -> Int32

Store `data` in texture slot `slot` of the light set `set`, over its texture `idx` if that is not 0,
and return where it is in the slot.
"""
function light_texture!(set::Raycore.MultiTypeSet, slot::Int, data::AbstractArray, idx::Int32 = Int32(0))
    T, N = LIGHT_TEXTURES[slot]
    array = convert(Array{T, N}, data)
    if idx == Int32(0)
        ref = Raycore.store_texture(set, array)
        texture_slot(ref) == slot || error("a light texture of $(typeof(array)) landed in texture slot ",
                                           texture_slot(ref), ", not $slot: the set is not a `light_set`")
        return Int32(ref.idx)
    end
    AT = set.texture_order[slot]
    Raycore.copyto_texture!(set, Raycore.TextureRef{AT, eltype(AT), ndims(AT), slot}(Int(idx)), array)
    return idx
end

texture_slot(::Raycore.TextureRef{AT, T, N, S}) where {AT, T, N, S} = S

with_hidden(l::LightData, hidden::UInt8) = LightData(l; hidden)

"""
    rescaled(light::LightData, scale::RGBSpectrum) -> LightData

The stored environment `light` with its map scaled by `scale` instead, as `EnvironmentLight`'s
`scale`: a sky that only got brighter or dimmer keeps its map and texture slots
(`update_light!` with it).
"""
rescaled(l::LightData, scale::RGBSpectrum) = LightData(l; scale = scale.c[1], brightness = luminance(scale))

# A light set converts what it stores through these, as a material set does materials
# (`maybe_convert_field` in dispatch.jl): `push!(scene.lights, light)` stores a `LightData`, and an
# update of one reuses its texture slots.
Raycore.maybe_convert_field(set::Raycore.MultiTypeSet, l::Light) = LightData(set, l)
Raycore.maybe_convert_field(::Raycore.MultiTypeSet, l::LightData) = l
Raycore.maybe_convert_field(::Raycore.MultiTypeSet, l::DiffuseAreaLight) = l
Raycore.update_item(set::Raycore.MultiTypeSet, old::LightData, new::Light) = LightData(set, new, old)
Raycore.update_item(::Raycore.MultiTypeSet, ::LightData, new::LightData) = new

"""
    light_set(backend) -> MultiTypeSet

An empty light set, as a scene's is: a slot for `LightData` (1) and for `DiffuseAreaLight` (2), and
the texture slots `LIGHT_TEXTURES`, from the start. So every scene's light set has the same type.
"""
light_set(backend) = MultiTypeSet(backend; data = (LightData, DiffuseAreaLight), textures = LIGHT_TEXTURES)

"""The `LightData` of a light set, every light but the emitting triangles."""
@inline flat_lights(lights::Raycore.StaticMultiTypeSet) = lights.data[1]
flat_lights(lights::Raycore.MultiTypeSet) = lights.data_vectors[LightData]::Vector{LightData}

# ============================================================================
# What kind of light
# ============================================================================

"""Whether a light of `kind` emits from one point or along one direction, so that no ray hits it."""
is_δ_light(kind::UInt8) =
    kind == LightKind.POINT || kind == LightKind.SPOT || kind == LightKind.DIRECTIONAL || kind == LightKind.SUN

"""
    needs_u(light) -> Bool

Whether sampling `light` reads the 2D sample `u` of `sample_light_spectral`: an environment, a sun
or directional light with a disc, and an emitting triangle do. For the others the path tracer does
not draw it: the Sobol sample took a tenth of a shading kernel's time in a scene of point lights.
"""
@inline needs_u(l::LightData) =
    l.kind == LightKind.ENVIRONMENT ||
    ((l.kind == LightKind.SUN || l.kind == LightKind.DIRECTIONAL) && l.angular_diameter > 0f0)

"""Whether a light is at infinity: environments, the sun, directional and ambient lights."""
@inline is_infinite_light(l::LightData) =
    l.kind == LightKind.DIRECTIONAL || l.kind == LightKind.SUN || l.kind == LightKind.AMBIENT ||
    l.kind == LightKind.ENVIRONMENT

"""
    paints_escaped_rays(light) -> Bool

Whether a ray that hits nothing comes back carrying THIS light's radiance.

Narrower than `is_infinite_light` and not a synonym for it. Both a directional light and an
environment are at infinity, but only the environment map is *visible* along an escaped ray: a
directional light is a delta light in direction, so its `Le` is zero for every ray that misses
everything.

The distinction is what decides whether a background colour is composited behind the render.
Asking `is_infinite_light` instead reported that a scene lit by one directional light already had
its background painted, and it does not: the sky came out black whatever `backgroundcolor` said.
"""
paints_escaped_rays(l::LightData) = l.kind == LightKind.AMBIENT || l.kind == LightKind.ENVIRONMENT

"""
Whether light sampling can find `light`. The ambient light is the same from everywhere, which paths
that escape find as well as any sampling (see `sample_light_spectral`).
"""
light_sampled(l::LightData) = l.kind != LightKind.AMBIENT && l.kind != LightKind.NONE

"""
The environment map of an environment light, from the textures of `lights`: a value on the device,
whose arrays are the slots' entries.
"""
@propagate_inbounds function environment_map(l::LightData, lights)
    images = lights.textures[LIGHT_IMAGES]
    tables_2d = lights.textures[LIGHT_TABLES_2D]
    tables_1d = lights.textures[LIGHT_TABLES_1D]
    t = l.tables
    distribution = Distribution2D(
        tables_2d[t.conditional_func], tables_2d[t.conditional_cdf], tables_1d[t.conditional_func_int],
        tables_1d[t.marginal_func], tables_1d[t.marginal_cdf], t.marginal_func_int, t.nu, t.nv)
    return EnvironmentMap(images[l.image], l.rotation, distribution)
end
