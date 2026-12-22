# Spectral light sampling interface
# Wraps Hikari's existing light types and converts to spectral domain

# ============================================================================
# Spectral Light Sample Result
# ============================================================================

"""
    LightSampleSpectral

Result of sampling a light source with spectral radiance.
"""
struct LightSampleSpectral
    Li::SpectralRadiance   # Spectral incident radiance
    wi::Vec3f              # Direction to light
    pdf::Float32           # Probability density
    p_light::Point3f       # Point on light (for shadow ray)
    is_delta::Bool         # True for point/distant lights (no MIS needed)
end

@propagate_inbounds LightSampleSpectral() = LightSampleSpectral(
    SpectralRadiance(0f0),
    Vec3f(0f0, 0f0, 1f0),
    0f0,
    Point3f(0f0, 0f0, 0f0),
    false
)

# ============================================================================
# Light Sampling
# All functions take rgb2spec_table for GPU-compatible spectral conversion
# ============================================================================

@propagate_inbounds function sample_light_spectral(
    light::LightData, table::RGBToSpectrumTable, lights, p::Point3f, lambda::Wavelengths, u::Point2f
)::LightSampleSpectral
    k = light.kind
    k == LightKind.ENVIRONMENT && return sample_environment(light, table, lights, p, lambda, u)
    # No sample of the uniform sky, as pbrt-v4's `UniformInfiniteLight::SampleLi` with
    # `allowIncompletePDF`, what its path tracers ask: sampling the BSDF or phase function finds it
    # at least as well, and its density for those samples is zero too (`env_light_pdf_single`).
    # Combined with the BSDF's samples instead, the light came out up to 2 % brighter than pbrt's on
    # a layered BSDF, whose stochastic `f` and sampled paths do not agree exactly.
    (k == LightKind.AMBIENT || k == LightKind.NONE) && return LightSampleSpectral()
    # A delta light: point, spot, directional, sun.
    wi, p_light, falloff = delta_light_direction(light, p, u)
    falloff > 0f0 || return LightSampleSpectral()
    Li = (light.scale * falloff) * uplift_rgb_illuminant(table, light.i, lambda)
    return LightSampleSpectral(Li, wi, 1f0, p_light, true)
end

"""
    delta_light_direction(light, p, u) -> (wi, p_light, falloff)

The direction from `p` to a point, spot, directional or sun light, the point a shadow ray goes to,
and how much of the light's intensity arrives there: the spot's falloff over the squared distance
for a light at a place, 1 for one at infinity.
"""
@propagate_inbounds function delta_light_direction(light::LightData, p::Point3f, u::Point2f)
    if light.kind == LightKind.DIRECTIONAL || light.kind == LightKind.SUN
        # A directional light is a sun without a disc.
        wi = sun_disc_direction(light, u)
        return wi, Point3f(p + 1f6 * wi), 1f0
    end
    to_light = Vec3f(light.position - p)
    dist_sq = dot(to_light, to_light)
    dist = sqrt(dist_sq)
    dist < 1f-6 && return Vec3f(0f0, 0f0, 1f0), light.position, 0f0
    wi = to_light / dist
    falloff = light.kind == LightKind.SPOT ? spot_falloff(light, wi) : 1f0
    return wi, light.position, falloff / dist_sq
end

"""How much of a spot light's intensity leaves it towards `-wi`: 1 in its inner cone, 0 outside the outer one."""
@propagate_inbounds function spot_falloff(light::LightData, wi::Vec3f)
    cos_theta = normalize(light.rotation * Vec3f(-wi))[3]
    cos_theta < light.cos_total_width && return 0f0
    cos_theta >= light.cos_falloff_start && return 1f0
    delta = (cos_theta - light.cos_total_width) / (light.cos_falloff_start - light.cos_total_width)
    return delta * delta * (3f0 - 2f0 * delta)  # SmoothStep (pbrt-v4 math.h:273)
end

"""
    sun_disc_direction(light::LightData, u::Point2f) -> Vec3f

A direction toward a uniformly chosen point of the sun's disc, `light.angular_diameter`
across. The sun stays a delta light carrying its whole irradiance in each sample; only
its direction spreads, which is what turns hard shadow edges into penumbrae.
"""
@propagate_inbounds function sun_disc_direction(light::LightData, u::Point2f)
    centre = -light.direction
    light.angular_diameter > 0f0 || return centre
    x, y = coordinate_system(centre)
    # Sampled in angle, not via cos θ: across the sun, cos θ spans only ~200 Float32 steps.
    θ = light.angular_diameter / 2f0 * sqrt(u[1])
    ϕ = 2f0 * Float32(π) * u[2]
    return normalize(centre * cos(θ) + (x * cos(ϕ) + y * sin(ϕ)) * sin(θ))
end

@propagate_inbounds function sample_environment(
    light::LightData, table::RGBToSpectrumTable, lights, p::Point3f, lambda::Wavelengths, u::Point2f
)::LightSampleSpectral
    env = environment_map(light, lights)
    uv, map_pdf = sample_continuous(env.distribution, u, lights)
    wi = uv_to_direction(uv, env.rotation)
    pdf = map_pdf / (4f0 * Float32(π))
    if pdf <= 0f0
        return LightSampleSpectral()
    end
    Li_rgb = lookup_uv(env, uv, lights)
    p_light = Point3f(p + 1f6 * wi)
    # Scale AFTER spectral uplift — sigmoid is nonlinear, so scale must be outside
    Li = light.scale * uplift_rgb_illuminant(table, Li_rgb, lambda)
    return LightSampleSpectral(Li, wi, pdf, p_light, false)
end

@propagate_inbounds function sample_light_spectral(
    light::DiffuseAreaLight, table::RGBToSpectrumTable, lights, p::Point3f, lambda::Wavelengths, u::Point2f
)::LightSampleSpectral
    b0, b1 = if u[1] < u[2]
        _b0 = u[1] / 2f0
        _b1 = u[2] - _b0
        (_b0, _b1)
    else
        _b1 = u[2] / 2f0
        _b0 = u[1] - _b1
        (_b0, _b1)
    end
    b2 = 1f0 - b0 - b1
    p_light = Point3f(
        b0 * Vec3f(light.vertices[1]) + b1 * Vec3f(light.vertices[2]) + b2 * Vec3f(light.vertices[3])
    )
    to_light = Vec3f(p_light - p)
    dist_sq = dot(to_light, to_light)
    if dist_sq < 1f-12
        return LightSampleSpectral()
    end
    dist = sqrt(dist_sq)
    wi = Vec3f(to_light / dist)
    cos_theta = abs(dot(Vec3f(light.normal), -wi))
    if cos_theta < 1f-6
        return LightSampleSpectral()
    end
    pdf = dist_sq / (cos_theta * light.area)
    uv_sample = Point2f(
        b0 * Vec2f(light.uv[1]) + b1 * Vec2f(light.uv[2]) + b2 * Vec2f(light.uv[3])
    )
    wo = Vec3f(-wi[1], -wi[2], -wi[3])
    Le = arealight_Le(light, lights, table, wo, Vec3f(light.normal), uv_sample, lambda)
    if is_black(Le)
        return LightSampleSpectral()
    end
    return LightSampleSpectral(Le, wi, pdf, p_light, false)
end

# ============================================================================
# StaticMultiTypeSet Dispatch
# ============================================================================

@propagate_inbounds function sample_light_spectral(
    table::RGBToSpectrumTable,
    lights::Raycore.StaticMultiTypeSet,
    idx::SetKey,
    p::Point3f,
    lambda::Wavelengths,
    u::Point2f
)
    return with_index(sample_light_spectral, lights, idx, table, lights, p, lambda, u)
end

"""
    light_sample_u(lights, flat_idx, sobol_rng, px, py, sample_idx, dim) -> Point2f

The 2D sample `u` of `sample_light_spectral` for light `flat_idx` of `lights`, Sobol dimension
`dim` of the path's sample: drawn only for a light that reads it (`needs_u`).
"""
@propagate_inbounds function light_sample_u(lights::Raycore.StaticMultiTypeSet, flat_idx::Int32,
                                            sobol_rng, px, py, sample_idx, dim::Int32)
    Raycore.with_index(needs_u, lights, flat_to_light_index(lights, flat_idx)) || return Point2f(0f0, 0f0)
    ux, uy = sample_2d(sobol_rng, px, py, sample_idx, dim)
    return Point2f(ux, uy)
end

@propagate_inbounds function sample_light_spectral(
    table::RGBToSpectrumTable,
    lights::Raycore.StaticMultiTypeSet,
    flat_idx::Int32,
    p::Point3f,
    lambda::Wavelengths,
    u::Point2f
)
    idx = flat_to_light_index(lights, flat_idx)
    return with_index(sample_light_spectral, lights, idx, table, lights, p, lambda, u)
end

# ============================================================================
# Environment Light Evaluation (for escaped rays)
# ============================================================================

"""What a ray escaping along `ray_d` gets of `light`: an environment's map or the ambient light."""
@propagate_inbounds function evaluate_environment_spectral(
    light::LightData, lights, table::RGBToSpectrumTable, ray_d::Vec3f, lambda::Wavelengths
)::SpectralRadiance
    if light.kind == LightKind.ENVIRONMENT
        Le_rgb = environment_map(light, lights)(ray_d, lights)
        return light.scale * uplift_rgb_illuminant(table, Le_rgb, lambda)
    elseif light.kind == LightKind.AMBIENT
        return light.scale * uplift_rgb_illuminant(table, light.i, lambda)
    end
    return SpectralRadiance(0f0)
end

"""
The radiance of the lights a ray of `ray_type` that escapes along `ray_d` sees: all of them for `0x00`.
Only `LightData` can be at infinity, so the emitting triangles are not looked at.
"""
@propagate_inbounds function evaluate_escaped_ray_spectral(
    table::RGBToSpectrumTable, lights::Raycore.StaticMultiTypeSet, ray_d::Vec3f, lambda::Wavelengths,
    ray_type::UInt8 = 0x00,
)::SpectralRadiance
    L = SpectralRadiance(0f0)
    flat = flat_lights(lights)
    for j in eachindex(flat)
        @inbounds L += evaluate_visible_environment(flat[j], lights, table, ray_d, lambda, ray_type)
    end
    return L
end

@propagate_inbounds evaluate_visible_environment(light, lights, table, ray_d, lambda, ray_type::UInt8) =
    sees_light(hidden_rays(light), ray_type) ? evaluate_environment_spectral(light, lights, table, ray_d, lambda) :
    SpectralRadiance(0f0)

"""
The density of sampling `light` in direction `wi` (per solid angle): an environment's, by its map.
The ambient light is not sampled (see `sample_light_spectral`), and the others are delta lights or
triangles, which an escaped ray does not reach.
"""
@propagate_inbounds function env_light_pdf_single(light::LightData, lights, wi::Vec3f)::Float32
    light.kind == LightKind.ENVIRONMENT || return 0f0
    env = environment_map(light, lights)
    uv = direction_to_uv(wi, env.rotation)
    return pdf(env.distribution, uv, lights) / (4f0 * Float32(π))
end

@propagate_inbounds env_light_pdf_single(::DiffuseAreaLight, lights, ::Vec3f)::Float32 = 0f0

@propagate_inbounds function compute_env_light_pdf(lights::Raycore.StaticMultiTypeSet, ray_d::Vec3f)::Float32
    total = 0f0
    flat = flat_lights(lights)
    for j in eachindex(flat)
        @inbounds total += env_light_pdf_single(flat[j], lights, ray_d)
    end
    return total
end

# What the kernels ask of every light with `with_index`; the light set's other slot, `LightData`,
# never emits from a surface.
@propagate_inbounds arealight_Le(::LightData, lights, table, wo, n, uv, lambda) = SpectralRadiance()

# ============================================================================
# MIS and Direct Lighting
# ============================================================================

@propagate_inbounds function mis_weight_spectral(pdf_f::Float32, pdf_g::Float32)
    if pdf_f <= 0f0
        return 0f0
    end
    f2 = pdf_f * pdf_f
    g2 = pdf_g * pdf_g
    return f2 / (f2 + g2 + 1f-10)
end

"""
    DirectLightingResult

Result of direct lighting calculation for one light sample.
"""
struct DirectLightingResult
    ray_origin::Point3f
    ray_direction::Vec3f
    t_max::Float32
    Ld::SpectralRadiance
    r_u::SpectralRadiance
    r_l::SpectralRadiance
    valid::Bool
end

@propagate_inbounds DirectLightingResult() = DirectLightingResult(
    Point3f(0f0, 0f0, 0f0),
    Vec3f(0f0, 0f0, 1f0),
    0f0,
    SpectralRadiance(0f0),
    SpectralRadiance(1f0),
    SpectralRadiance(1f0),
    false
)

"""
    compute_direct_lighting_spectral(p, ng, ns, wo, beta, r_u, lambda, light_sample, bsdf_f, bsdf_pdf, clearance)

Compute direct lighting contribution from a light sample with MIS.
Following pbrt-v4 surfscatter.cpp lines 288-316 + interaction.h:
  - cos_theta = AbsDot(wi, shading.n)  — uses SHADING normal (bumped)
  - OffsetRayOrigin uses GEOMETRIC normal  — to dodge the real triangle plane

`ng` is the geometric (face) normal; `ns` is the (possibly bumped) shading normal; `clearance` is
how far off the surface the shadow ray starts (see [`surface_clearance`](@ref)).
"""
@propagate_inbounds function compute_direct_lighting_spectral(
    p::Point3f,
    ng::Vec3f,
    ns::Vec3f,
    wo::Vec3f,
    beta::SpectralRadiance,
    r_u::SpectralRadiance,
    lambda::Wavelengths,
    ls::LightSampleSpectral,
    bsdf_f::SpectralRadiance,
    bsdf_pdf::Float32,
    clearance::Float32 = surface_clearance(p)
)::DirectLightingResult
    if ls.pdf <= 0f0 || is_black(ls.Li)
        return DirectLightingResult()
    end
    if is_black(bsdf_f)
        return DirectLightingResult()
    end
    cos_theta = abs(dot(ls.wi, ns))
    Ld = beta * bsdf_f * ls.Li * cos_theta
    if is_black(Ld)
        return DirectLightingResult()
    end
    ray_origin = offset_surface_origin(p, ng, ls.wi, clearance)
    # Aimed from where the ray leaves, as pbrt's `SpawnRayTo`: `ls.wi` is from the hit, and
    # the shadow point is off it, so along `ls.wi` the ray would end beside the light point,
    # past a light the hit faces at an angle, and the light itself would shadow it.
    to_light = Vec3f(ls.p_light - ray_origin)
    dist = sqrt(dot(to_light, to_light))
    # Short of the light, which would block it, by more than the ray's end rounds: with the
    # distance, as pbrt's `ShadowEpsilon`.
    t_max = dist - max(1f-3, 1f-4 * dist)
    new_bsdf_pdf = if ls.is_delta
        0f0
    else
        bsdf_pdf
    end
    new_r_u = r_u * new_bsdf_pdf
    new_r_l = r_u * ls.pdf
    return DirectLightingResult(
        ray_origin,
        to_light / dist,
        t_max,
        Ld,
        new_r_u,
        new_r_l,
        true
    )
end
