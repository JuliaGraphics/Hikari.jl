# VolPath Integrator - Volumetric Path Tracing with Participating Media
# Wavefront implementation following pbrt-v4's VolPathIntegrator

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const
import KernelAbstractions as KA


# ============================================================================
# VolPath Integrator
# ============================================================================

"""
    VolPath <: Integrator

Volumetric path tracer using hero wavelength sampling and wavefront architecture.

Extends path tracing with support for participating media (fog, smoke, clouds).
Uses delta tracking with null scattering for efficient medium traversal.

The main loop follows pbrt-v4's structure:
1. If ray is in medium: run delta tracking
   - Absorption → terminate
   - Real scatter → sample direct light + phase function → continue
   - Null scatter → continue tracking
   - Escape medium → proceed to intersection
2. Intersect with scene
3. Handle surface (emission + BSDF) or environment light
"""
mutable struct VolPath <: Integrator
    max_depth::Int32
    samples_per_pixel::Int32
    russian_roulette_depth::Int32
    regularize::Bool  # Apply BSDF regularization after first non-specular bounce
    max_component_value::Float32  # Firefly suppression: clamp RGB components (pbrt-v4 style)
    filter_params::GPUFilterParams  # Filter for pixel reconstruction (pbrt-v4 style)
    filter_sampler_data::Union{Nothing, GPUFilterSamplerData}  # Tabulated data for importance sampling
    accumulation_eltype::DataType  # Element type for RGB/weight accumulators (Float64 or Float32)

    # Hardware ray tracing flag — when true, RayMakie creates HWTLAS instead of software TLAS
    hw_accel::Bool

    # Pixel sensor: spectral → RGB conversion with ISO, white balance, exposure
    sensor::PixelSensor

    # Cached render state
    state::Union{Nothing, VolPathState}

    # Cached initial medium detection (avoids per-sample GPU alloc + flush).
    # `initial_medium_camera_pos === nothing` means invalid.
    initial_medium_camera_pos::Any  # Point3f or nothing
    initial_medium_key::Any         # SetKey or nothing

    # Cached GPU-adapted filter sampler data (avoids re-uploading every sample).
    # nothing = not yet adapted.
    filter_sampler_gpu::Any

    # Cull mask passed to trace_closest_hits! / trace_closest_hits_indirect!.
    # ANDed against each TLAS instance's instance_mask; only instances where
    # (cull_mask & instance_mask) != 0 are visible to rays from this integrator.
    # Default 0xFF matches all instances (identical to old hard-coded behavior).
    cull_mask::UInt32

    # The scene this integrator's plans listen to: `sync!` and the scene
    # mutators drop the plans of every listening integrator, which is what lets
    # a render compare nothing. `nothing` until the first `render!` registers.
    listening_to::Any

    # The adapted scene behind those plans. `Adapt.adapt(backend, scene)` is a
    # bag of VIEWS over the scene's device arrays, so a mutation that writes
    # in place (a refit, a surgical same-type `push!`) is visible through it,
    # and one that changes shape announces itself through `notify_scene_changed`
    # — which drops this via `invalidate!`. Rebuilding it per sample is a few
    # hundred bytes of wrapper construction for nothing.
    adapted::Any

    # The per-run refs of the current plans, typed (see `PerRun`): `nothing`
    # until the first `render!` builds plans, and again when they are dropped.
    # The plans own the object; this is the typed handle to it.
    perrun::Union{Nothing, PerRun{PerspectiveCamera}, PerRun{MatrixCamera}}
    path_limit::Int
end

"""
    VolPath(; max_depth=8, samples=64, russian_roulette_depth=3, regularize=true,
            max_component_value=10, filter=GaussianFilter(),
            accumulation_eltype=Float32, hw_accel=nothing)

Create a VolPath integrator for volumetric path tracing.

# Arguments
- `max_depth`: Maximum path depth
- `samples`: Number of samples per pixel
- `russian_roulette_depth`: Depth at which to start Russian roulette
- `regularize`: Apply BSDF regularization to reduce fireflies (default: true).
  When enabled, near-specular BSDFs are roughened after the first non-specular
  bounce, following pbrt-v4's approach.
- `max_component_value`: Maximum RGB component value before clamping (default: 10).
  When set to a finite value, RGB values are scaled down if any component exceeds this.
  This is pbrt-v4's firefly suppression mechanism. Try values like 10.0 or 100.0.
- `filter`: Pixel reconstruction filter (default: GaussianFilter with radius 1.5, sigma 0.5).
  Supports BoxFilter, TriangleFilter, GaussianFilter, MitchellFilter, LanczosSincFilter.
  All filters use importance sampling with weight≈1 (pbrt-v4 compatible).
- `accumulation_eltype`: Element type for RGB/weight accumulators (default: Float32).
  Use Float64 on backends that support double precision for higher accumulation precision.
- `hw_accel`: Enable hardware ray tracing (default: false).
  When true and using LavaBackend, RayMakie creates an HWTLAS for hardware BVH traversal
  instead of software BVH. Dispatch happens on the accel type, not this flag.

Sensor simulation (ISO, exposure_time, white_balance) is applied during rendering
via the PixelSensor on the integrator state, matching pbrt-v4. The framebuffer
contains sensor-calibrated linear sRGB. Postprocessing is purely display mapping
(exposure, tonemapping, gamma).
"""
function VolPath(;
    max_depth::Int = 8,
    samples::Int = 64,
    russian_roulette_depth::Int = 3,
    regularize::Bool = true,
    max_component_value::Real = 10f0,
    filter::AbstractFilter = GaussianFilter(),  # pbrt-v4 default: Gaussian(1.5, 0.5)
    accumulation_eltype::DataType = Float32,
    hw_accel::Bool = false,
    sensor::PixelSensor = PixelSensor(),
    cull_mask::UInt32 = UInt32(0xFF)
)
    @assert accumulation_eltype in (Float32, Float64) "accumulation_eltype must be Float32 or Float64"
    # Build filter sampler data for importance sampling (nothing for Box/Triangle)
    sampler_data = GPUFilterSamplerData(filter)
    vp = VolPath(
        Int32(max_depth),
        Int32(samples),
        Int32(russian_roulette_depth),
        regularize,
        Float32(max_component_value),
        GPUFilterParams(filter),
        sampler_data,
        accumulation_eltype,
        hw_accel,
        sensor,
        nothing,           # state
        nothing,           # initial_medium_camera_pos
        nothing,           # initial_medium_key
        nothing,           # filter_sampler_gpu
        cull_mask,
        nothing,           # listening_to
        nothing,           # adapted
        nothing,           # perrun
        0,                 # path_limit, selected with the first state
    )
    # No GC finalizer — the VolPathState is shared with scene_state.integrator_state,
    # so proactive free! from a finalizer would free arrays still in use by the render loop.
    # GPU memory is freed by: explicit close(screen), or LavaArray's own DataRef finalizers.
    return vp
end

"""
    invalidate!(vp::VolPath)

Drop the plans `vp` recorded — and the adapted scene they were built from —
so the next `render!` adapts and builds again. Scene edits do this themselves
— `sync!(scene)` and the scene mutators notify every integrator listening to
the scene. The adaptation goes WITH the plans: a software TLAS is adapted as a
snapshot of its node and instance arrays, and an edit that rebuilds it makes
new ones, so plans rebuilt from the cached adaptation traced the geometry from
before the edit (nine spheres after the scene was down to one) and the
accel's dirty flag was never consumed. What has no verb is the integrator's own
fields: `max_depth`, `regularize`, `samples_per_pixel`, `max_component_value`,
`filter_params` and `filter_sampler_data` are baked into the plans at
`record!`, so a caller who reassigns them between renders calls this once.
(The per-run values — camera, initial medium, filter params, sample index —
are `GPURef`s and never need this: they are written per run, not baked.)
"""
function invalidate!(vp::VolPath)
    # The adaptation first, whether or not there are plans: it is what an edit
    # made stale, and `render!` re-adapts (which is the `sync!` that consumes
    # the accel's flag) when it finds none. The medium the camera starts in was
    # detected through it, so that goes too.
    vp.adapted = nothing
    vp.initial_medium_key = nothing
    st = vp.state
    (st === nothing || st.plans === nothing) && return nothing
    # Same contract as `rebuild_plans!`: the plans go back
    # without a wait; their regions are retired, not released.
    free!(st.plans)
    st.plans = nothing
    vp.perrun = nothing
    return nothing
end

# The scene-side verb (see `notify_scene_changed` in scene.jl).
invalidate_plans!(vp::VolPath) = invalidate!(vp)

"""
    refresh_lights!(vp::VolPath, scene)

A light changed its values in place (`update_light!`). The plans read the
lights from the scene's buffers, where the new values already are; what `vp`
holds of its own is the light BVH the sampler walks, built from where the
lights were. It is built again and written over the old one, and the plans
stay. (Dropping the plans, as a light change used to, rebuilt them around the
OLD BVH: the state that holds it is only remade when the film or the number of
lights changes.) A BVH of another shape, or other counts, remakes the state.
"""
function refresh_lights!(vp::VolPath, scene::AbstractScene)
    st = vp.state
    (st === nothing || st.num_lights == 0) && return nothing
    sampler = BVHLightSampler(scene.lights; scene_radius = world_radius(scene))
    # `upload!` gave an empty array one element (a kernel needs an address).
    fits(dev, host) = length(dev) == max(1, length(host))
    if fits(st.bvh_nodes, sampler.nodes) && fits(st.light_to_bit_trail, sampler.light_to_bit_trail) &&
       fits(st.infinite_light_indices, sampler.infinite_light_indices) &&
       sampler.num_bvh_lights == st.num_bvh_lights && sampler.num_infinite_lights == st.num_infinite_lights &&
       sampler.sky_lit == st.sky_lit
        for (dev, host) in ((st.bvh_nodes, sampler.nodes), (st.light_to_bit_trail, sampler.light_to_bit_trail),
                            (st.infinite_light_indices, sampler.infinite_light_indices))
            isempty(host) || copyto!(dev, 1, host, 1, length(host))
        end
    else
        invalidate!(vp)
        free!(st)
        vp.state = nothing
    end
    return nothing
end

"""
    Base.close(vp::VolPath)

Release all GPU memory held by the integrator's cached render state and adapted scene.
"""
function Base.close(vp::VolPath)
    # Proactively free the GPU buffers backing vp.state — bare `vp.state = nothing`
    # relies on Julia GC to run finalizers, which races the next render's
    # allocation (peak memory becomes 2× state and can OOM on big scenes).
    # Symmetric with the integrator-change branch in RayMakie's
    # apply_screen_config!.  Same precondition: caller ensures GPU is idle.
    if vp.state !== nothing
        free!(vp.state)
    end
    vp.filter_sampler_gpu = nothing
    vp.state = nothing
    vp.initial_medium_camera_pos = nothing
    vp.initial_medium_key = nothing
    vp.listening_to = nothing
    vp.adapted = nothing
    vp.perrun = nothing
    vp.path_limit = 0
    return nothing
end

# Whether the accel carries a topology change nothing has announced yet. Scene
# mutators notify themselves; this reads the flag Raycore's accel-level
# `push!`/`delete!` set, for callers who mutated below the scene API.
# `transforms_dirty` is deliberately excluded: a refit writes the same buffers
# in place, and a recorded plan survives it.
scene_dirty(scene::Scene) = scene.accel.dirty

# Scene adaptation dispatch — overridden for AdaptedAccel in hikari_integration.jl
adapt_scene_for_render(backend, scene, ::VolPath) = Adapt.adapt(backend, scene)

# Camera medium detection dispatch — overridden for AdaptedAccel in hikari_integration.jl
detect_initial_medium(backend, accel, media_interfaces, camera_pos, ::VolPath) =
    detect_camera_medium(DeviceMemory(backend), accel, media_interfaces, camera_pos)

"""
    clear!(integrator::VolPath)

Clear the integrator's internal state (RGB and weight accumulators) for restarting progressive rendering.
"""
function Hikari.clear!(vp::VolPath)
    if vp.state !== nothing
        KernelAbstractions.fill!(vp.state.pixel_rgb, zero(eltype(vp.state.pixel_rgb)))
        KernelAbstractions.fill!(vp.state.pixel_weight_sum, zero(eltype(vp.state.pixel_weight_sum)))
    end
end

"""
    clear!(g::Mantle.Graph, vp::VolPath)

Declare into graph `g` what restarts `vp`'s progressive rendering: the accumulators and the
device's sample count go back to zero. `vp` must have rendered once, which builds its state.
"""
function Hikari.clear!(g::Mantle.Graph, vp::VolPath)
    state = vp.state::VolPathState
    for acc in (state.pixel_rgb, state.pixel_weight_sum)
        Mantle.dispatch!(g, vp_clear_kernel!, (acc, zero(eltype(acc))), length(acc); name = "clear accumulators")
    end
    Mantle.dispatch!(g, vp_clear_kernel!, (vp.perrun.sample_idx, Int32(0)), 1; group = 1, name = "clear sample count")
    return g
end

# ============================================================================
# Camera Ray Generation
# ============================================================================

"""
    generate_camera_work!(...)

Generate camera rays with per-pixel wavelength sampling and filter weight computation.
Following pbrt-v4's GetCameraSample: samples the filter, computes offset and weight.
"""
@inline function generate_camera_work!(
    wavelengths_per_pixel,
    pdf_per_pixel,
    filter_weight_per_pixel,
    height::Int32,
    camera_ref,
    sample_idx_ref,
    initial_medium_ref,
    filter_params_ref,
    filter_sampler_data,
    rng,
    idx::Int32,
)
    # The sample index is a `Mantle.GPURef`, a one-element device array whose
    # ADDRESS the recorded commands hold, so one recording renders every sample.
    # So are the camera, the initial medium and the filter params — per-run
    # values the recorded commands hold the ADDRESS of, written by an `Update`
    # in the run's own submission. What a run changes never rebuilds the plan.
    sample_idx = sample_idx_ref[Int32(1)]
    camera = camera_ref[Int32(1)]
    initial_medium_idx = initial_medium_ref[Int32(1)]
    filter_params = filter_params_ref[Int32(1)]
    # The effects flags were computed CPU-side and passed as arguments; with the
    # camera behind a ref they would need refs of their own. They are two field
    # reads on a value already in registers, so the kernel computes them.
    camera_needs_time = camera_uses_motion_blur(camera)  # shutter_open != shutter_close
    camera_needs_lens = camera_uses_lens(camera)         # lens_radius > 0
    @inbounds begin
        x, y, path_sample = path_pixel_sample(rng, Int32(idx), sample_idx)

        # ZSobol sampling: deterministic low-discrepancy samples based on (pixel, sample_index)
        # Matches PBRT-v4's ZSobolSampler for better convergence.  Skip the
        # lens 2D sample for pinhole cameras and the time 1D sample for
        # shutter-stopped cameras. The flags are shared by every ray of
        # the camera, so these branches are uniform across the workgroup.
        pixel_sample = compute_pixel_sample(rng, x, y, path_sample,
                                            camera_needs_time, camera_needs_lens)
        wavelength_u = pixel_sample.wavelength_u

        # Sample the filter to get offset and weight (pbrt-v4 style)
        # The filter sample uses the pixel jitter values as the 2D random input
        filter_u = Point2f(pixel_sample.jitter_x, pixel_sample.jitter_y)
        fs = filter_sample(filter_params, filter_sampler_data, filter_u)

        # Store filter weight for this sample (used in accumulation)
        filter_weight_per_pixel[idx] = fs.weight

        # Sample wavelengths for this pixel
        lambda = sample_wavelengths_visible(wavelength_u)

        # Store wavelengths and PDFs
        base = (idx - Int32(1)) * Int32(4)
        wavelengths_per_pixel[base + Int32(1)] = lambda.lambda[1]
        wavelengths_per_pixel[base + Int32(2)] = lambda.lambda[2]
        wavelengths_per_pixel[base + Int32(3)] = lambda.lambda[3]
        wavelengths_per_pixel[base + Int32(4)] = lambda.lambda[4]
        pdf_per_pixel[base + Int32(1)] = lambda.pdf[1]
        pdf_per_pixel[base + Int32(2)] = lambda.pdf[2]
        pdf_per_pixel[base + Int32(3)] = lambda.pdf[3]
        pdf_per_pixel[base + Int32(4)] = lambda.pdf[4]

        # Film position with filter offset (flip Y for camera convention)
        # pbrt-v4: cs.pFilm = pPixel + fs.p + Vector2f(0.5f, 0.5f)
        # x,y are 1-based; convert to 0-based pixel center: (x-1)+0.5 = x-0.5
        p_film = Point2f(
            Float32(x) - 0.5f0 + fs.p[1],
            Float32(height) - Float32(y) + 0.5f0 + fs.p[2]
        )

        camera_sample = CameraSample(p_film, Point2f(pixel_sample.lens_u, pixel_sample.lens_v), pixel_sample.time)
        ray, weight = generate_ray(camera, camera_sample)

        raycore_ray = Raycore.Ray(o=ray.o, d=ray.d, t_max=ray.t_max)

        work_item = VPRayWorkItem(
            raycore_ray,
            Int32(0),  # depth
            lambda,
            Int32(idx),
            SpectralRadiance(1f0),  # beta
            SpectralRadiance(1f0),  # r_u
            SpectralRadiance(1f0),  # r_l
            Point3f(0f0),          # prev_intr_p
            Vec3f(0f0, 0f0, 1f0),  # prev_intr_n
            1f0,                   # eta_scale
            false,                 # specular_bounce
            false,                 # any_non_specular_bounces
            initial_medium_idx,
            CAMERA_RAYS
        )
        return work_item, weight
    end
end

@kernel inbounds=true function vp_generate_camera_rays_kernel!(
    ray_queue, wavelengths_per_pixel, pdf_per_pixel, filter_weight_per_pixel,
    @Const(height::Int32), @Const(camera_ref), @Const(sample_idx_ref),
    @Const(initial_medium_ref), @Const(filter_params_ref), filter_sampler_data, rng,
)
    idx = @index(Global)
    if idx <= rng.pixels * rng.lanes
        work, weight = generate_camera_work!(wavelengths_per_pixel, pdf_per_pixel,
            filter_weight_per_pixel, height, camera_ref, sample_idx_ref, initial_medium_ref,
            filter_params_ref, filter_sampler_data, rng, Int32(idx))
        weight > 0f0 && push!(ray_queue, work)
    end
end

@kernel inbounds=true function vp_generate_primary_rays_kernel!(
    ray_queue, wavelengths_per_pixel, pdf_per_pixel, filter_weight_per_pixel,
    @Const(height::Int32), @Const(camera_ref), @Const(sample_idx_ref),
    @Const(initial_medium_ref), @Const(filter_params_ref), filter_sampler_data, rng, trace_args,
)
    idx = @index(Global)
    if idx <= rng.pixels * rng.lanes
        work, weight = generate_camera_work!(wavelengths_per_pixel, pdf_per_pixel,
            filter_weight_per_pixel, height, camera_ref, sample_idx_ref, initial_medium_ref,
            filter_params_ref, filter_sampler_data, rng, Int32(idx))
        if weight > 0f0
            vp_trace!(work, Int32(idx), PrimaryRayStore(ray_queue.items), trace_args...)
        end
    end
end

# ============================================================================
# Inline Sobol samples
# ============================================================================
#
# Each consumer (surface_direct_lighting_inner!, evaluate_material_inner!,
# medium_direct_lighting_inner!, medium_scatter_inner!) generates only the Sobol
# dimensions it needs, inline from `(work.pixel_index, sample_idx,
# work.depth)`.
#
# Pre-filling five `pixel_samples_*` SOA buffers (direct_uc, direct_u,
# indirect_uc, indirect_u, indirect_rr) in a kernel of its own per bounce
# measured 58 % of GPU time on killeroo native HW RT, against 0.1 % in the
# actual path-tracing kernels (per-kernel dispatch timing). Inline costs no
# dispatch, no barrier per bounce, no SOA write of ~13 floats per pixel and no
# read of them in the next dispatch: ~150 MB of memory traffic per bounce on a
# 1.4 Mpx scene.


# ============================================================================
# Film Accumulation
# ============================================================================

"""
    vp_accumulate_to_rgb_kernel!(...)

Accumulate spectral radiance to RGB with filter weight support.
Following pbrt-v4's film accumulation pattern:
- Convert spectral L to XYZ using CIE matching functions
- Convert XYZ to linear sRGB
- Apply maxComponentValue clamping for firefly suppression
- Accumulate weighted RGB: rgbSum += weight * rgb
- Accumulate weight: weightSum += weight

Sensor imaging_ratio is applied here during spectral-to-RGB conversion, matching
pbrt-v4's PixelSensor::ToSensorRGB. White balance is handled via the output_matrix.
"""
@kernel inbounds=true function vp_accumulate_to_rgb_kernel!(
    pixel_rgb,
    pixel_weight_sum,
    @Const(pixel_L),
    @Const(wavelengths_per_pixel),
    @Const(pdf_per_pixel),
    @Const(filter_weight_per_pixel),
    @Const(cie_x), @Const(cie_y), @Const(cie_z),
    @Const(n_pixels::Int32),
    @Const(lanes::Int32),
    @Const(max_component_value::Float32),
    @Const(output_matrix::Mat3f),
    @Const(imaging_ratio::Float32),
)
    pixel_idx = @index(Global)

    # Reconstruct CIE table from passed arrays
    cie_table = CIEXYZTable(cie_x, cie_y, cie_z)

    @inbounds if pixel_idx <= n_pixels
        rgb_base = (pixel_idx - Int32(1)) * Int32(3)
        # The pixel's samples of the wave, one per lane (see `path_pixel_sample`), each added
        # on its own as pbrt-v4's `AddSample`: summed first, a wave of samples rounds
        # differently from the same samples rendered one at a time.
        for lane in Int32(0):lanes - Int32(1)
            slot = pixel_idx + lane * n_pixels
            base = (slot - Int32(1)) * Int32(4)

            L = load(pixel_L, base + Int32(1), SpectralRadiance)

            lambda_tuple = load(wavelengths_per_pixel, base + Int32(1), NTuple{4, Float32})
            pdf_tuple = load(pdf_per_pixel, base + Int32(1), NTuple{4, Float32})

            lambda = Wavelengths(lambda_tuple, pdf_tuple)

            # Convert spectral to response (CIE XYZ or sensor RGB)
            response = spectral_to_xyz(cie_table, L, lambda)
            sensor_rgb = max.(0f0, response) * imaging_ratio

            # Apply maxComponentValue clamping in sensor space (pbrt-v4: before output matrix)
            m = maximum(sensor_rgb)
            if m > max_component_value
                sensor_rgb = sensor_rgb * (max_component_value / m)
            end

            # Convert sensor RGB → output sRGB
            rgb = output_matrix * sensor_rgb

            # Filter-weighted (pbrt-v4: pixel.rgbSum[c] += weight * rgb[c], pixel.weightSum += weight)
            weight = filter_weight_per_pixel[slot]
            weighted = weight * Vec3f(rgb[1], rgb[2], rgb[3])
            Atomix.@atomic :monotonic pixel_rgb[rgb_base + Int32(1)] += weighted[1]
            Atomix.@atomic :monotonic pixel_rgb[rgb_base + Int32(2)] += weighted[2]
            Atomix.@atomic :monotonic pixel_rgb[rgb_base + Int32(3)] += weighted[3]
            Atomix.@atomic :monotonic pixel_weight_sum[pixel_idx] += weight
        end
    end
end

"""
    vp_finalize_film_kernel!(...)

Finalize film by dividing weighted RGB sum by weight sum.
Following pbrt-v4's RGBFilm::GetPixelRGB:
- rgb = rgbSum / weightSum (if weightSum != 0)
"""
@kernel inbounds=true function vp_finalize_film_kernel!(
    framebuffer,
    @Const(pixel_rgb),
    @Const(pixel_weight_sum),
    @Const(width::Int32), @Const(height::Int32)
)
    pixel_idx = @index(Global)

    @inbounds if pixel_idx <= width * height
        px = ((pixel_idx - Int32(1)) % width) + Int32(1)
        py = ((pixel_idx - Int32(1)) ÷ width) + Int32(1)

        rgb_base = (pixel_idx - Int32(1)) * Int32(3)
        weight_sum = pixel_weight_sum[pixel_idx]

        # Normalize by weight sum (pbrt-v4 style).
        # Use zero/one relative to weight_sum's type so the kernel stays in Float32
        # when accumulation_eltype=Float32 (the GPU-compatible default).
        if weight_sum > zero(weight_sum)
            inv_weight = one(weight_sum) / weight_sum
            r = Float32(pixel_rgb[rgb_base + Int32(1)] * inv_weight)
            g = Float32(pixel_rgb[rgb_base + Int32(2)] * inv_weight)
            b = Float32(pixel_rgb[rgb_base + Int32(3)] * inv_weight)
        else
            r = 0f0
            g = 0f0
            b = 0f0
        end

        # Store linear HDR values (no clamping, no gamma)
        # Postprocessing will handle tonemapping and gamma correction
        framebuffer[py, px] = RGB{Float32}(r, g, b)
    end
end

# ============================================================================
# Main Render Function
# ============================================================================

"""
    finalize_film!(vp::VolPath, film::Film)

Run the per-pixel `pixel_rgb / pixel_weight_sum` divide and write the result
to `film.framebuffer`.  Called automatically at the end of `render!` unless
`finalize_framebuffer=false` is passed (used by batched callers that finalize
once after all samples).
"""
function finalize_film!(vp::VolPath, film::Film)
    state = vp.state
    state === nothing && return nothing
    plans = state.plans
    plans === nothing && throw(ArgumentError(
        "finalize_film!: no plans yet — the divide is a graph pass, and the graph " *
        "is built by the first `render!`. Render a sample before finalizing."))
    run_finalize!(plans, film.framebuffer)
    return nothing
end

function sample_passes!(g, vp::VolPath)
    state = vp.state::VolPathState
    plans = state.plans::VPPlans
    return sample_passes!(g, state, plans.refs, plans.rounds; plans.has_media, plans.has_lights)
end

"""
    finalize_film!(g::Mantle.Graph, vp::VolPath, film)

Declare the divide of [`finalize_film!`](@ref) into graph `g`.
"""
finalize_film!(g::Mantle.Graph, vp::VolPath, film::Film) =
    finalize_passes!(g, vp.state::VolPathState, film.framebuffer)

# The barrier `runsample!` is, for the finalize plan: `VolPathState.plans` is
# `Any`, so the framebuffer check and the `run!` would otherwise be dynamic
# reads at this level. Inside, the plan is concrete.
function run_finalize!(plans::VPPlans, fb)
    plans.framebuffer === fb || throw(ArgumentError(
        "finalize_film!: this film is not the one the plans were built for. A pass " *
        "names its target when the plan is compiled, so finalizing into another " *
        "film would write the one that was rendered. Render this film first."))
    Mantle.run!(plans.finalize)
    return nothing
end

"""
    render!(vp::VolPath, scene, film, camera; samples = 1)

Render `samples` samples per pixel using volumetric spectral wavefront path
tracing, accumulating them in the film. The iteration index is read from and
incremented in `film.iteration_index`.

The samples are traced in waves that each hold several samples of every pixel
(see [`wave_lanes`](@ref)): a GPU keeps more paths in flight that way, which
makes each one cheaper. A different `samples` than the last call's builds the
render state again, so a progressive caller keeps it fixed.

For progressive rendering, call this repeatedly. For complete rendering,
use the main call function `(vp::VolPath)(scene, film, camera)`.
"""
function render!(
    vp::VolPath,
    scene::AbstractScene,
    film::Film,
    camera::Camera;
    samples::Integer = 1,
    # When `false`, skip the per-sample `vp_finalize_film_kernel!` dispatch
    # (which divides accumulated RGB by weight and writes the framebuffer).
    # The caller must run `finalize_film!(vp, film)` itself after the last
    # sample.  For batched offline rendering (RayMakie's `colorbuffer` loop)
    # the intermediate framebuffers are never observed, so skipping all but
    # the last call saves one full-resolution dispatch per sample —
    # measured ~17 % of captured GPU time on killeroo 32 spp.  Defaults to
    # `true` so live-preview callers (Makie's renderloop) keep getting
    # per-sample updates.
    finalize_framebuffer::Bool = true,
)
    prepare!(vp, scene, film, camera; samples)
    state = vp.state::VolPathState
    plans = state.plans
    initial_medium = vp.initial_medium_key::SetKey
    lanes = wave_lanes(state)

    # The film's count of samples taken is the caller's; the device keeps its
    # own, incremented by the sample plan's first pass (see `resetsamples!`).
    # Zero here is the one thing the host has to say about it: a film that was
    # cleared starts the device's count over.
    film.iteration_index[] == 0 && resetsamples!(vp.perrun)

    # A sample's whole host input to the recorded plans: the per-run values
    # that CHANGED, stored through their refs — nothing at all for a still
    # scene. Through `vp.perrun`, typed as a union over the camera type, so
    # the compare is static and boxes nothing; `plans` is `Any`.
    storechanged!(vp.perrun, camera, initial_medium, vp.filter_params)
    # A wave is one plan: setup, the bounce loop, accumulate. The loop's exit
    # test runs on the device — `Mantle.repeat!` gated on the ray queue's live
    # count — so there is no chunking, no host read of that count, and nothing
    # to wait for between rounds.
    for _ in 1:(samples ÷ lanes)
        film.iteration_index[] += Int32(lanes)
        runsample!(plans)
    end

    # Update film: divide weighted sum by weight sum (pbrt-v4 style).
    # The kwarg lets batched callers (RayMakie's colorbuffer loop) skip the
    # intermediate framebuffer writes between samples and only finalize once
    # at the end — saves a 1.4 Mpx dispatch per sample on killeroo.
    if finalize_framebuffer
        finalize_film!(vp, film)
    end

    return nothing
end

"""
    prepare!(vp::VolPath, scene, film, camera; samples = 1) -> vp

What [`render!`](@ref) does before it traces: adapt the scene and build the render state
and the plans for this film and camera, when they changed. Nothing is traced, so the
device memory holds only what the state starts from; a caller that declares the sample
into its own graph ([`sample_passes!`](@ref)) needs nothing else.
"""
function prepare!(vp::VolPath, scene::AbstractScene, film::Film, camera::Camera; samples::Integer = 1)
    img = film.framebuffer
    height, width = size(img)
    backend = KA.get_backend(img)

    # Scene edits announce themselves: the mutators and `sync!` call
    # `notify_scene_changed`, which drops this integrator's plans. The one
    # channel that cannot notify is a mutation of the accel BELOW the scene API
    # (Raycore's `push!`/`delete!` set a flag and know nothing of Hikari), so
    # that flag is read here, once, before `adapt`'s internal `sync!` consumes
    # it. Two field reads; no value is compared.
    scene_dirty(scene) && notify_scene_changed(scene)
    # Registration makes this integrator a listener, so the notifications above
    # reach its plans. One pointer compare on the hit path. A DIFFERENT scene
    # drops the cached adaptation with the registration.
    if vp.listening_to !== scene
        vp.adapted = nothing
        listen_scene!(scene, vp)
        vp.listening_to = scene
    end

    # The adapted scene views, cached on the integrator. One nothing-check on
    # the hit path; the medium detect below reads through it, and a scene
    # mutation drops it with the plans.
    adapted = vp.adapted
    if adapted === nothing
        adapted = adapt_scene_for_render(backend, scene, vp)
        vp.adapted = adapted
    end

    # The medium the camera starts in can change with the camera — a call
    # argument, not an event. One compare on the hit; the detect runs once per
    # distinct position. Before the branch: the build needs the key.
    camera_pos = get_camera_position(camera)
    initial_medium = if vp.initial_medium_camera_pos === camera_pos && vp.initial_medium_key !== nothing
        vp.initial_medium_key::SetKey
    else
        # A scene without media has no medium to start in: no probe to trace.
        key = isempty(adapted.media) ? SetKey() :
              detect_initial_medium(backend, adapted.accel, adapted.media_interfaces, camera_pos, vp)::SetKey
        vp.initial_medium_camera_pos = camera_pos
        vp.initial_medium_key = key
        key
    end

    # The reads that remain: plans built for THIS film, holding a ref of THIS
    # camera's type. Everything else — the state, the queues, the build itself
    # — hangs off the rebuild branch, which an event takes (`invalidate!` drops
    # the state) or a first call. The film and the camera are call ARGUMENTS,
    # which cannot announce themselves; scene mutation never comes through here
    # at all.
    # Avoid a dynamic device lookup on the steady-state render path.
    path_limit = vp.state === nothing ?
        wave_path_limit(vp, mantle_device(backend))::Int : vp.path_limit
    lanes = wave_lanes(samples, width * height, path_limit)
    plans = vp.state === nothing ? nothing : vp.state.plans
    if plans === nothing || plans.framebuffer !== img || !holdscamera(vp.perrun, camera) ||
       wave_lanes(vp.state) != lanes
        rebuild_render_state!(vp, scene, film, camera, backend, initial_medium, lanes, path_limit)
    end
    return vp
end

"""The most paths a wave holds: what its queues and buffers are sized for."""
# Larger waves amortize fixed wavefront dispatch costs. Keep the conservative
# bound on unknown devices. Scale smaller reported budgets to leave room for
# scene assets and temporary allocations; an estimated four KiB per path
# includes that headroom. A reported budget of at least 12 GiB supports the
# larger wave with four million paths.
# Full-resolution films retain at least one lane even beyond the path bound.
const WAVE_PATHS = 1 << 21
wave_path_limit(dev)::Int = wave_path_limit(Mantle.capacity(dev))
function wave_path_limit(budget::Integer)
    budget == typemax(Int) && return WAVE_PATHS
    budget >= (12 << 30) && return 2 * WAVE_PATHS
    return clamp(budget ÷ 4096, 1, WAVE_PATHS)
end
# Other GPU allocations can change the reported budget between frames. Keep
# the original bound for this state instead of repeatedly rebuilding its plans.
wave_path_limit(vp::VolPath, dev)::Int = vp.state === nothing ? wave_path_limit(dev) : vp.path_limit

"""
    wave_lanes(samples, n_pixels, path_limit=WAVE_PATHS) -> Int

How many samples of every pixel one wave of paths holds when `samples` are taken: the most that
divide `samples` and keep a wave within `path_limit` paths.
"""
function wave_lanes(samples::Integer, n_pixels::Integer, path_limit::Integer = WAVE_PATHS)
    most = clamp(path_limit ÷ n_pixels, 1, samples)
    return findlast(k -> samples % k == 0, 1:most)
end

# What `state` was built for. Not inlined, so it runs for the state's concrete type: read
# through `VolPath`'s `state` field, whose type is abstract, the sampler came back boxed,
# 32 bytes a sample.
@noinline wave_lanes(state::VolPathState) = state.sobol_rng.lanes

"""
Whether a ray can reach anything that emits: a light that is not a point or a direction (an
area light, the sky), or a material's own emission (`emits`). Of the lights, the host's set:
what kind a light is is in its value, not its type.
"""
emission_reachable(lights::Raycore.MultiTypeSet, materials::Raycore.StaticMultiTypeSet) =
    !isempty(lights.data_vectors[DiffuseAreaLight]) || any(l -> !is_δ_light(l.kind), flat_lights(lights)) ||
    reduce(|, map(v -> emits(eltype(v)), materials.data); init = false)

"""Whether a ray can pass a surface without scattering: an interface without a material."""
has_crossings(media_interfaces) = any(mi -> !Raycore.is_valid(mi.material), Array(media_interfaces))

"""
    rebuild_render_state!(vp, scene, film, camera, backend, initial_medium, lanes, path_limit)

Build everything a sample needs that does not change between samples: the
`VolPathState`, the per-material queues, the filter sampler's device copy and
the plans themselves. Reached from `render!` on the first sample and after an
invalidation event — never on the reuse path, so there is nothing to check
here; the state-rebuild condition answers the film the plans were just dropped
for.
"""
function rebuild_render_state!(vp::VolPath, scene::AbstractScene, film::Film,
                               camera::Camera, backend, initial_medium, lanes::Integer,
                               path_limit::Integer)
    img = film.framebuffer
    height, width = size(img)
    adapted = vp.adapted::Scene  # set by render! just above
    accel = adapted.accel
    materials = adapted.materials
    media = adapted.media
    media_interfaces = adapted.media_interfaces
    lights = adapted.lights

    # Note: Rebuild state if lights changed (num_lights mismatch) to update light sampler
    n_lights = length(lights)
    has_media = !isempty(media)
    n_paths = width * height * lanes
    if vp.state === nothing ||
       vp.state.width != width ||
       vp.state.height != height ||
       wave_lanes(vp.state) != lanes ||
       vp.state.num_lights != n_lights ||
       # Queues allocated as capacity-1 placeholders (the medium queues and the
       # arrivals of a scene without media) must grow if a scene that needs them
       # shows up on a reused integrator.
       (has_media && Int(vp.state.medium_sample_queue.capacity) < n_paths)
        # The previous state's regions go back before the new ones are taken,
        # so a resize does not hold two states' worth at once. No synchronize
        # and no finalizer race: nothing finalizes, and `free!` retires.
        accumulators = nothing
        if vp.state !== nothing
            previous = vp.state
            if previous.plans !== nothing && previous.plans.framebuffer === img &&
               previous.width == width && previous.height == height &&
               eltype(previous.pixel_rgb) === vp.accumulation_eltype
                # A different sample batch resizes path queues, not the film's
                # progressive history. Transfer its owner without copying or
                # retiring the two per-pixel accumulator buffers.
                accumulators = (previous.accumulation_memory, previous.pixel_rgb, previous.pixel_weight_sum)
                previous.accumulation_memory = DeviceMemory()
            end
            free!(previous)
        end
        # Use original scene.lights (MultiTypeSet) for PowerLightSampler (needs .backend)
        # Ensure SobolRNG has enough bits for progressive rendering:
        # When samples_per_pixel=1 (interactive mode), log2_spp=0 causes sample_idx
        # bits to collide with pixel morton code bits, making every sample identical.
        # Use at least 4096 so log2_spp=12, supporting up to 4096 progressive samples.
        sobol_spp = max(Int(vp.samples_per_pixel), 4096)
        vp.state = VolPathState(backend, width, height, scene.lights;
                                max_depth=vp.max_depth,
                                rr_depth=vp.russian_roulette_depth,
                                lanes=lanes,
                                scene_radius=world_radius(scene),
                                samples_per_pixel=sobol_spp,
                                sampler_seed=UInt32(0),
                                accumulation_eltype=vp.accumulation_eltype,
                                accumulators=accumulators,
                                sensor=vp.sensor,
                                has_media=has_media)
    end
    vp.path_limit = path_limit
    state = vp.state

    n_pixels = width * height

    # Build (or refresh) the material queues from the adapted materials set:
    # every surface hit goes through them.
    ensure_material_queues!(state, materials, n_paths, shader_input_layout(scene.materials))

    # Adapt filter sampler data to GPU — cache on struct to avoid re-uploading
    if vp.filter_sampler_gpu === nothing
        vp.filter_sampler_gpu = Adapt.adapt(backend, vp.filter_sampler_data)
    end

    # The camera effects flags are computed on the device and not passed as
    # arguments: with the camera behind a `GPURef` they would need refs of their
    # own, and they are two field reads on a value already in registers.
    rebuild_plans!(state, film, backend,
                   accel, media_interfaces, media, materials, lights,
                   camera,
                   initial_medium, vp.filter_params, vp.filter_sampler_gpu,
                   vp.regularize, Int32(vp.samples_per_pixel),
                   vp.max_component_value, vp.max_depth;
                   has_media = has_media,
                   has_lights = length(lights) > 0,
                   emitters_reachable = emission_reachable(scene.lights, materials),
                   crossings = has_crossings(media_interfaces))
    # The typed handle to what the plans just made. The union names the camera
    # types a sample can be rendered with; another is a plan the field cannot
    # hold, said here rather than as a TypeError.
    pr = (state.plans::VPPlans).perrun
    pr isa Union{PerRun{PerspectiveCamera}, PerRun{MatrixCamera}} || throw(ArgumentError(
        "VolPath renders with a PerspectiveCamera or a MatrixCamera, not a $(typeof(camera))"))
    vp.perrun = pr
    return nothing
end

"""
    (vp::VolPath)(scene, film, camera)

Render using volumetric spectral wavefront path tracing.

Media are automatically extracted from `MediumInterface` materials during scene
construction and stored in `scene.media`.

The render loop follows pbrt-v4's VolPathIntegrator:
1. Generate camera rays (possibly in a medium)
2. For each bounce:
   a. Delta tracking for rays in media → scatter or pass through
   b. Trace rays to find intersections
   c. Handle escaped rays (environment light)
   d. Handle surface hits (emission + direct lighting + BSDF sampling)
3. Accumulate spectral samples to RGB
"""
function (vp::VolPath)(
    scene::AbstractScene,
    film::Film,
    camera::Camera
)
    # Reset iteration counter for fresh render
    film.iteration_index[] = Int32(0)
    # Clear RGB and weight accumulators for fresh render
    clear!(vp)
    backend = KA.get_backend(film.framebuffer)
    dev = mantle_device(backend)
    # Each recorded plan already submits bounded work. Waiting after every
    # wave drains the queue without making those submissions any smaller.
    render!(vp, scene, film, camera; samples = Int(vp.samples_per_pixel))
    Mantle.waitidle(dev)

    postprocess!(film)
    return film.postprocess
end
