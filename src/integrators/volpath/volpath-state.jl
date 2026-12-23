# VolPath state container
# Uses the unified WorkQueue from integrators/workqueue.jl

import KernelAbstractions as KA

# ============================================================================
# SOA Override for VolPath Work Items
# ============================================================================

# Override should_use_soa for VolPath work items that benefit from SOA layout.
#
# pbrt-v4's wavefront integrator declares its work items in a .soa DSL
# (wavefront/workitems.soa) that the build system expands into per-field
# SOA<T> templates. The reason: every queue is large enough (≥ scene-pixel-
# count entries) and each shading kernel reads many fields out of each work
# item across many threads — the AOS stride wastes most of the memory
# bandwidth on cache lines whose other fields the warp doesn't need this
# pass. SOA fixes this by giving each field its own coalesced array.
#
# The big items (≥ 64 B) are the ones where the bandwidth difference shows
# up at render scale. The defaults below cover every queue that's heavy
# enough to matter: the ray queues (and the arrivals, which hold the same
# items), shadow, escaped, and the two medium queues. A `VPSurfaceHit` is 40 B
# and read whole by the shading kernel, so it stays an array of structs. Trait dispatch is read by
# `WorkQueue{T}(backend, capacity)` which defaults `soa=should_use_soa(T)` —
# so flagging a new work-item type here is sufficient to opt it in.
should_use_soa(::Type{VPRayWorkItem}) = true
should_use_soa(::Type{VPShadowRayWorkItem}) = true
should_use_soa(::Type{VPEscapedRayWorkItem}) = true
should_use_soa(::Type{VPMediumSampleWorkItem}) = true
should_use_soa(::Type{VPMediumScatterWorkItem}) = true
# No hint for a per-pixel Sobol cache: samples are computed inline in each
# consumer, so there is no such buffer.

# ============================================================================
# VolPath State Container
# ============================================================================

"""
    VolPathState

Contains all work queues and buffers for VolPath wavefront rendering.
"""
mutable struct VolPathState{Backend}
    backend::Backend

    # Path-state allocations come from here and go back through it.
    # See `device-memory.jl`: nothing in this package finalizes a GPU resource.
    memory::DeviceMemory

    # Ray queues (double-buffered for iteration)
    ray_queue_a::WorkQueue{VPRayWorkItem}
    ray_queue_b::WorkQueue{VPRayWorkItem}

    # Medium sample queue (rays in medium with bounded t_max from intersection)
    medium_sample_queue::WorkQueue{VPMediumSampleWorkItem}

    # Medium scatter queue (real scattering events from delta tracking)
    medium_scatter_queue::WorkQueue{VPMediumScatterWorkItem}

    # Shared surface-hit store. Every surface hit (the trace's and the ones
    # delta tracking delivers) is written here ONCE; the per-material typed
    # queues hold 4-byte `TypedHitRef{T}` indices into it.
    surface_hits::WorkQueue{VPSurfaceHit}

    # The path state of rays a medium delivered to their surface, with its
    # transmittance applied; a `VPSurfaceHit` with a negative `path` points here.
    arrivals::WorkQueue{VPRayWorkItem}

    # Shadow ray queue
    shadow_queue::WorkQueue{VPShadowRayWorkItem}
    shadow_values::Union{Nothing,AbstractVector{SpectralRadiance}}

    # Escaped ray queue
    escaped_queue::WorkQueue{VPEscapedRayWorkItem}

    # Film buffer (spectral radiance per pixel, 4 wavelengths)
    pixel_L::AbstractVector{Float32}

    # Accumulators for progressive rendering (moved from main loop)
    # NOTE: Default Float64 matches pbrt-v4's double precision accumulators (film.h:304-305)
    # Use Float32 for OpenCL backends that don't support double precision atomics
    # Kept when a different batch size resizes the path queues.
    accumulation_memory::DeviceMemory
    pixel_rgb::AbstractVector  # n_pixels * 3 (RGB accumulator)
    pixel_weight_sum::AbstractVector  # n_pixels (filter weight accumulator)
    wavelengths_per_pixel::AbstractVector{Float32}  # n_pixels * 4 (wavelength samples)
    pdf_per_pixel::AbstractVector{Float32}  # n_pixels * 4 (wavelength PDFs)
    filter_weight_per_pixel::AbstractVector{Float32}  # n_pixels (filter weight per sample)

    # RGB to spectrum table
    rgb2spec_table::RGBToSpectrumTable

    # Spectral response table (CIE XYZ or camera sensor curves)
    cie_table::CIEXYZTable

    # Sensor output: response → output RGB matrix + exposure scaling
    output_matrix::Mat3f
    imaging_ratio::Float32

    # BVH Light Sampler data (spatially-aware importance sampling)
    bvh_nodes::AbstractVector{LightBVHNode}           # BVH node array (GPU)
    light_to_bit_trail::AbstractVector{UInt32}         # Per-light bit trail (GPU)
    infinite_light_indices::AbstractVector{Int32}       # Flat indices of infinite lights (GPU)
    num_bvh_lights::Int32                               # Count of bounded lights in BVH
    num_infinite_lights::Int32                          # Count of the infinite lights that are sampled
    sky_lit::Bool                                       # Whether an escaping ray finds light
    num_lights::Int32

    # Render parameters
    max_depth::Int32
    rr_depth::Int32
    width::Int32
    height::Int32

    # Sobol RNG for low-discrepancy sampling (allocated once, reused across frames)
    sobol_rng::SobolRNG

    # The surface hits waiting for their material's shading kernel, a segment per
    # slot of the scene's materials (`MaterialQueues`). Built on the first render
    # from the scene's adapted `StaticMultiTypeSet` of materials, and again when
    # its types change: a segment per slot, and which slots emit.
    material_queues::Any                 # MaterialQueues | nothing
    material_queues_signature::Any       # types and shader input layout, used as freshness check
    # What the shaders' values kernels hand their closure kernels per hit (`ShaderInputs`).
    shader_inputs::Any                   # ShaderInputs | nothing
    shader_partition::Any                # ShaderCapacityPartition | nothing

    # Their own `DeviceMemory` and not the one above, because they have their own
    # lifetime: a scene with different material types replaces them, and regions
    # that go back on a rebuild must not be mixed in with the ones that live as
    # long as the state. One `free!` per group is the whole reason this is a
    # second allocator rather than a second list.
    per_material_memory::DeviceMemory

    # The compiled Mantle plans for a sample (see graph.jl). Here rather than on
    # the integrator because they name this state's queues and accumulators: a
    # state that is rebuilt takes its plans with it.  `Any` for the same reason
    # the queues above are — the concrete type carries the scene's material
    # types and the adapted scene's.
    plans::Any                           # VPPlans{...} | nothing
end

# The default `show` printed every work queue element by element, each one a read
# of device memory: printing one state (a failing test's operand) ran for longer
# than 20 minutes. What is worth seeing is its shape and whether it is live.
function Base.show(io::IO, state::VolPathState)
    print(io, "VolPathState(", state.width, "×", state.height, ", ", state.num_lights,
          " lights, max_depth ", state.max_depth, ", ",
          nallocations(state.memory) + nallocations(state.accumulation_memory) +
          nallocations(state.per_material_memory), " allocations, ",
          state.plans === nothing ? "no plans" : "plans recorded", ")")
end

"""
    free!(state::VolPathState)

Release all GPU memory held by the VolPath render state (work queues,
pixel buffers, tables).

No precondition: the regions are retired, not released, so calling this with a
render still in flight is fine.
"""
function free!(state::VolPathState)
    # The plans first: they name the buffers below, and a plan gives its own pool
    # regions back rather than freeing anything the state owns.
    state.plans === nothing || free!(state.plans)
    state.plans = nothing
    # Then everything at once. The queues, the accumulators, the light BVH and
    # the Sobol matrices are all regions of one pool, so there is no order to get
    # right and nothing here to keep in step with the constructor.
    free!(state.memory)
    free!(state.accumulation_memory)
    free!(state.per_material_memory)
    return nothing
end

function VolPathState(
    backend,
    width::Integer,
    height::Integer,
    lights::Raycore.MultiTypeSet;  # MultiTypeSet of lights (has backend for GPU allocation)
    max_depth::Integer = 8,
    rr_depth::Integer = 1,
    # Samples of every pixel one wave of paths holds (see `path_pixel_sample`).
    lanes::Integer = 1,
    queue_capacity::Integer = width * height * lanes,
    scene_radius::Float32 = 10f0,  # Scene bounding sphere radius for light power estimation
    samples_per_pixel::Integer = 1,  # For SobolRNG parameter computation
    sampler_seed::UInt32 = UInt32(0),  # Scrambling seed for Sobol
    accumulation_eltype::DataType = Float32,  # Element type for accumulators (Float32 for OpenCL)
    accumulators = nothing,
    sensor::PixelSensor = PixelSensor(),  # Pixel sensor for spectral → RGB conversion
    # Scenes without participating media never push to the medium queues or
    # the arrivals; allocating them at full pixel capacity is wasted memory on a
    # large render. `has_media=false` allocates capacity-1 placeholders. The
    # freshness check in `render!` rebuilds the state when a scene with media
    # shows up.
    has_media::Bool = true,
)
    mem = DeviceMemory(backend)
    n_pixels = width * height
    medium_capacity = has_media ? queue_capacity : 1

    # Create work queues
    ray_queue_a = WorkQueue{VPRayWorkItem}(mem, queue_capacity)
    ray_queue_b = WorkQueue{VPRayWorkItem}(mem, queue_capacity)
    medium_sample_queue = WorkQueue{VPMediumSampleWorkItem}(mem, medium_capacity)
    medium_scatter_queue = WorkQueue{VPMediumScatterWorkItem}(mem, medium_capacity)
    surface_hits = WorkQueue{VPSurfaceHit}(mem, queue_capacity)
    arrivals = WorkQueue{VPRayWorkItem}(mem, medium_capacity)
    # One shadow ray per path and round at most: a path's surface or its scatter event.
    shadow_queue = WorkQueue{VPShadowRayWorkItem}(mem, queue_capacity)
    shadow_values = if Mantle.syncbackend(mem.dev) isa Mantle.WebGPUAPI
        alloc!(mem, SpectralRadiance, queue_capacity)
    else
        nothing
    end
    escaped_queue = WorkQueue{VPEscapedRayWorkItem}(mem, medium_capacity)

    n_paths = n_pixels * lanes

    # The radiance of every path of a wave, at its 4 wavelengths
    pixel_L = alloc!(mem, Float32, n_paths * 4, 0f0)

    # Accumulators for progressive rendering (configurable eltype for OpenCL compatibility)
    accumulation_memory, pixel_rgb, pixel_weight_sum = if accumulators === nothing
        owner = DeviceMemory(backend)
        (owner, alloc!(owner, accumulation_eltype, n_pixels * 3, zero(accumulation_eltype)),
                alloc!(owner, accumulation_eltype, n_pixels, zero(accumulation_eltype)))
    else
        accumulators
    end
    wavelengths_per_pixel = alloc!(mem, Float32, n_paths * 4, 0f0)
    pdf_per_pixel = alloc!(mem, Float32, n_paths * 4, 0f0)
    filter_weight_per_pixel = alloc!(mem, Float32, n_paths, 0f0)

    # Load lookup tables to GPU (sensor determines response curves)
    rgb2spec_table = to_gpu(mem, get_srgb_table())
    cie_table = to_gpu(mem, sensor_response_table(sensor.sensor_name))

    # Build BVH light sampler (spatially-aware importance sampling)
    n_lights = length(lights)
    if n_lights > 0
        bvh_sampler = BVHLightSampler(lights; scene_radius=scene_radius)
        bvh_gpu = bvh_to_gpu(mem, bvh_sampler)
        bvh_nodes = bvh_gpu.nodes
        light_to_bit_trail = bvh_gpu.light_to_bit_trail
        infinite_light_indices = bvh_gpu.infinite_light_indices
        num_bvh_lights = bvh_gpu.num_bvh_lights
        num_infinite_lights = bvh_gpu.num_infinite_lights
        sky_lit = bvh_gpu.sky_lit
    else
        bvh_nodes = alloc!(mem, LightBVHNode, 1)
        light_to_bit_trail = alloc!(mem, UInt32, 1)
        infinite_light_indices = alloc!(mem, Int32, 1)
        num_bvh_lights = Int32(0)
        num_infinite_lights = Int32(0)
        sky_lit = false
    end

    # Create SobolRNG (allocated once, reused across frames)
    sobol_rng = SobolRNG(sampler_seed, width, height, samples_per_pixel; lanes)

    return VolPathState(
        backend,
        mem,
        ray_queue_a, ray_queue_b,
        medium_sample_queue, medium_scatter_queue,
        surface_hits, arrivals, shadow_queue, shadow_values, escaped_queue,
        pixel_L, accumulation_memory, pixel_rgb, pixel_weight_sum,
        wavelengths_per_pixel, pdf_per_pixel, filter_weight_per_pixel,
        rgb2spec_table, cie_table,
        sensor.output_from_sensor, sensor.imaging_ratio,
        bvh_nodes, light_to_bit_trail, infinite_light_indices,
        num_bvh_lights, num_infinite_lights, sky_lit, Int32(n_lights),
        Int32(max_depth), Int32(rr_depth), Int32(width), Int32(height),
        sobol_rng,
        # The material queues (built once the scene's adapted materials are
        # known).
        nothing, nothing, nothing, nothing, DeviceMemory(backend),
        # Plans (built lazily on the first render, once the scene shape and the
        # film are known).
        nothing,
    )
end

"""
    ensure_material_queues!(state, materials_static, capacity, layout)

Build the material queues for the scene's adapted `StaticMultiTypeSet` of materials, and the
shader input layout (`shader_input_layout`), again when its types or input layout changed; a
no-op otherwise. Called on every rebuild of the render state.
"""
function ensure_material_queues!(state::VolPathState, materials_static, capacity::Integer, layout)
    sig = (; types = typeof(materials_static).parameters[1], layout...)
    if state.material_queues === nothing || state.material_queues_signature != sig
        # The previous scene's queues go back before the new ones are taken, so
        # switching scenes does not accumulate a set per scene. No wait: the
        # regions are retired, and the allocator that wants them next is the one
        # that decides whether the device is done with them.
        state.material_queues === nothing || free!(state.per_material_memory)
        state.material_queues = MaterialQueues(materials_static, capacity, state.per_material_memory)
        state.shader_inputs = ShaderInputs(state.surface_hits.capacity, layout, state.per_material_memory)
        backend = Mantle.syncbackend(state.memory.dev)
        needs_partition = any(enumerate(slot_types(materials_static))) do (slot, T)
            count_ones(layout.capacity_masks[slot]) > 1 && splits(T) &&
                has_capacity_classes(bsdf_kernel_nodes(bsdf_nodes(T), backend))
        end
        state.shader_partition = needs_partition ? ShaderCapacityPartition(capacity, state.per_material_memory) : nothing
        state.material_queues_signature = sig
    end
    return state.material_queues
end

# ============================================================================
# State Helpers
# ============================================================================


