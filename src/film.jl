# GPU-safe integer conversion helpers (avoid InexactError)
u_int32(x) = Base.unsafe_trunc(Int32, x)

# Unchecked unsigned div/rem, for operands known to be non-negative.
#
# `div`/`mod` on signed integers emit a div-by-zero guard and an INT_MIN/-1
# guard. Both are throw paths, and a throw cannot exist on a GPU: it compiles
# to error-reporting machinery that can never run, and — per Lava's own note in
# `device/quirks.jl` — the resulting control flow is a pattern NVIDIA's shader
# compiler miscompiles. So this is a correctness fix as much as a speed one.
#
# Every caller feeds a pixel index (>= 0, it is `pixel_index - 1` with
# `pixel_index >= 1`) and an image width (> 0), so the unsigned reading is the
# correct one.
@inline u_div(a::Int32, b::Int32) =
    Base.bitcast(Int32, Base.udiv_int(Base.bitcast(UInt32, a), Base.bitcast(UInt32, b)))
@inline u_mod(a::Int32, b::Int32) =
    Base.bitcast(Int32, Base.urem_int(Base.bitcast(UInt32, a), Base.bitcast(UInt32, b)))
u_int(x) = Base.unsafe_trunc(Int, x)
u_uint32(x) = Base.unsafe_trunc(UInt32, x)
u_uint64(x) = Base.unsafe_trunc(UInt64, x)
floor_int32(x) = Base.unsafe_trunc(Int32, floor(x))
floor_int(x) = Base.unsafe_trunc(Int, floor(x))
round_int32(x) = Base.unsafe_trunc(Int32, round(x))

struct Film{
    FB<:AbstractMatrix{RGB{Float32}},
    PP<:AbstractMatrix{RGBA{Float32}},
    AB<:AbstractMatrix{RGB{Float32}},
    NB<:AbstractMatrix{Vec3f},
    DB<:AbstractMatrix{Float32},
    FS<:Union{Nothing, GPUFilterSamplerData},
}
    resolution::Point2f
    crop_bounds::Bounds2
    diagonal::Float32

    # Filter parameters (for pixel reconstruction in wavefront integrator)
    filter_table::Matrix{Float32}
    filter_table_width::Int32
    filter_radius::Point2f
    filter_params::GPUFilterParams
    # `filter_params`' importance-sampling tables, which the guide rays draw
    # their positions from. Uploaded once with the film: built per guide fill,
    # they were a device allocation every frame.
    filter_sampler::FS
    scale::Float32

    # Sensor-calibrated linear HDR output (written by integrator)
    # Contains raw linear sRGB with imaging_ratio already applied.
    # Equivalent to pbrt-v4's GetPixelRGB output.
    framebuffer::FB

    # Auxiliary buffers for denoising (first-hit data)
    albedo::AB
    normal::NB
    depth::DB

    # Display-ready output (written by postprocess!)
    postprocess::PP

    # Progressive rendering state
    iteration_index::Base.RefValue{Int32}

    # The denoiser's compiled plan and its ping-pong scratch (see `denoise!`).
    # Kept across frames rather than rebuilt per call, and `Any` so the plan's
    # type stays out of `Film`'s.
    denoise_plan::Base.RefValue{Any}

    # Every device array above comes from here and goes back through it. See
    # `device-memory.jl`: nothing in this package finalizes a GPU resource.
    memory::DeviceMemory
end

"""
    Film(resolution; filter, crop_bounds, diagonal, scale, filter_table_width)

Create a film buffer for rendering.

- `resolution`: Image size in pixels, e.g. `Point2f(1920, 1080)`
- `filter`: Pixel reconstruction filter (default: LanczosSinc)
- `crop_bounds`: Region to render in [0,1] range (default: full image)
"""
function Film(
        resolution::Point2f;
        filter=Hikari.LanczosSincFilter(Point2f(1f0), 3f0),
        crop_bounds::Bounds2=Hikari.Bounds2(Point2f(0f0), Point2f(1f0)),
        diagonal=1f0, scale=1f0,
        tile_size=4, filter_table_width=16,
    )
    crop_bounds = Bounds2(
        ceil.(resolution .* crop_bounds.p_min) .+ 1.0f0,
        ceil.(resolution .* crop_bounds.p_max),
    )
    crop_resolution = Int32.(inclusive_sides(crop_bounds))

    # Precompute filter weight table
    filter_table = Matrix{Float32}(undef, filter_table_width, filter_table_width)
    r = filter.radius ./ filter_table_width
    for y in 0:filter_table_width-1, x in 0:filter_table_width-1
        p = Point2f((x + 0.5f0) * r[1], (y + 0.5f0) * r[2])
        filter_table[y+1, x+1] = filter(p)
    end

    # The host film is plain arrays: it is the template `Film(backend, film)`
    # uploads from, and Mantle has no host device to pool them in. Its
    # `DeviceMemory` owns nothing, so `free!` on it is a no-op and the GC
    # reclaims the arrays.
    mem = DeviceMemory()
    pixel_size = (Int(crop_resolution[end]), Int(crop_resolution[begin]))
    framebuffer = zeros(RGB{Float32}, pixel_size)
    albedo = zeros(RGB{Float32}, pixel_size)
    normal = zeros(Vec3f, pixel_size)
    depth = zeros(Float32, pixel_size)
    postprocess = zeros(RGBA{Float32}, pixel_size)

    return Film(
        resolution,
        crop_bounds,
        diagonal * 0.001f0,
        filter_table,
        Int32(filter_table_width),
        filter.radius,
        GPUFilterParams(filter),
        GPUFilterSamplerData(filter),
        scale,
        framebuffer,
        albedo,
        normal,
        depth,
        postprocess,
        Ref(Int32(0)),
        Ref{Any}(nothing),
        mem,
    )
end

"""
    Film(backend, film::Film) -> Film

`film`'s layers on `backend`, in memory this film owns.

Replaces `Adapt.adapt(backend, film)`, which was doing the allocating — `adapt`
converts, and a conversion that reaches for an allocator has nowhere to put one,
which is why the result could only ever be freed by the GC. `free!(film)`
releases these; forgetting it retires them instead of losing them.

`filter_table` stays on the host: it is read when the plans are built, never by a
kernel. `iteration_index` is shared with `film`, as it was before — it is the
progressive sample counter, and two films disagreeing about it is the bug.
"""
function Film(backend, film::Film)
    mem = DeviceMemory(backend)
    return Film(
        film.resolution,
        film.crop_bounds,
        film.diagonal,
        film.filter_table,
        film.filter_table_width,
        film.filter_radius,
        film.filter_params,
        upload!(mem, film.filter_sampler),
        film.scale,
        upload!(mem, film.framebuffer),
        upload!(mem, film.albedo),
        upload!(mem, film.normal),
        upload!(mem, film.depth),
        upload!(mem, film.postprocess),
        film.iteration_index,
        # A fresh slot, not the source film's: the plan names the buffers it
        # filters, and this film's are these.
        Ref{Any}(nothing),
        mem,
    )
end

upload!(mem::DeviceMemory, ::Nothing) = nothing
upload!(mem::DeviceMemory, data::GPUFilterSamplerData) = GPUFilterSamplerData(
    upload!(mem, data.func), upload!(mem, data.marginal_cdf), upload!(mem, data.marginal_func),
    upload!(mem, data.conditional_cdf), data.domain_min, data.domain_max, data.nx, data.ny,
    data.func_integral)

function clear!(film::Film)
    film.iteration_index[] = Int32(0)
    fill!(film.albedo, RGB{Float32}(0, 0, 0))
    fill!(film.normal, Vec3f(0, 0, 0))
    fill!(film.depth, 0.0f0)
end

# ============================================================================
# Auxiliary Buffer Filling (for denoising)
# ============================================================================

"""
The depth written where a primary ray hit nothing.

Finite, not `Inf`, when the scene has an infinite light: the denoiser filters
across depth, and a difference against `Inf` is `NaN` — with a sky there, the
missed pixel is content to be filtered, not missing data. Without one, `Inf` is
kept because it is the honest answer and nothing downstream reads it.

Both are far beyond any scene, so [`missed`](@ref) reads either, and every
consumer asks that instead of testing for one of the two. Testing `isinf`
directly is what made a transparent background come out opaque: with an
`AmbientLight` in the scene the misses were 1f30, no pixel counted as escaped,
and the alpha the compositing caller reads was 1 everywhere.
"""
const MISS_DEPTH = 1.0f30

"Whether the primary ray at this depth hit nothing — see [`MISS_DEPTH`](@ref)."
missed(depth::Real) = depth >= MISS_DEPTH

"""
    fill_aux_buffers!(film, scene, camera; has_infinite_lights=false, grid=GUIDE_GRID, guides=true)

Fill auxiliary buffers (albedo, normal, depth) by tracing primary rays.
These are used by `denoise!` for edge-aware filtering. The albedo and normal are filtered with
the film's pixel filter, over `grid`² rays per pixel. `grid = 1` is one ray per pixel, for a
camera that is still moving. Set `guides=false` to fill only the centre-ray depth.
"""
function fill_aux_buffers!(film::Film, scene, camera; has_infinite_lights::Bool=false,
                           grid::Integer=GUIDE_GRID, guides::Bool=true)
    if guides
        launch_aux_buffers!(film, scene, camera; has_infinite_lights, grid)
        Mantle.waitidle(mantle_device(KA.get_backend(film.albedo)))
        return film
    end
    backend = KA.get_backend(film.albedo)
    accel = Adapt.adapt(backend, scene.accel)
    miss_depth = has_infinite_lights ? MISS_DEPTH : Inf32
    return fill_depth_buffer!(film, backend, accel, camera, miss_depth)
end

function launch_aux_buffers!(film::Film, scene, camera; has_infinite_lights::Bool, grid::Integer)
    backend = KA.get_backend(film.albedo)
    accel = Adapt.adapt(backend, scene.accel)
    miss_depth = has_infinite_lights ? MISS_DEPTH : Inf32
    return launch_guide_rays!(film, backend, accel, camera, miss_depth, Int32(grid),
                              Adapt.adapt(backend, scene.materials), Adapt.adapt(backend, scene.media_interfaces))
end

"""
    launch_guide_rays!(film, backend, accel, camera, miss_depth, grid, materials, interfaces; rays = 1 << 22)

Trace the guides' `grid`² rays per pixel, at most `rays` of them in one submission. Drivers end
work that runs for about two seconds, and the device is lost with it: the 81 rays a pixel of an
offscreen frame are 168 million at 1920x1080, several seconds even on a fast GPU.
"""
function launch_guide_rays!(film::Film, backend, accel, camera, miss_depth::Float32, grid::Int32, materials, interfaces;
                            rays::Integer = 1 << 22)
    pixels = length(film.albedo)
    piece = clamp(rays ÷ grid^2, 1, pixels)
    kernel! = aux_buffer_kernel!(backend)
    for skipped in 0:piece:(pixels - 1)
        skipped > 0 && Mantle.waitidle(mantle_device(backend))
        kernel!(film.albedo, film.normal, film.depth, accel, camera, film.filter_params, film.filter_sampler,
                miss_depth, grid, materials, interfaces, Int32(skipped); ndrange = min(piece, pixels - skipped))
    end
    return nothing
end

"""Launch exact one-ray guides, compiling material evaluation independently for each slot."""
function launch_single_ray_guides!(film::Film, scene, camera; has_infinite_lights::Bool)
    backend = KA.get_backend(film.albedo)
    accel = Adapt.adapt(backend, scene.accel)
    materials = Adapt.adapt(backend, scene.materials)
    interfaces = Adapt.adapt(backend, scene.media_interfaces)
    miss_depth = has_infinite_lights ? MISS_DEPTH : Inf32
    if isempty(materials.data)
        return launch_aux_buffers!(film, scene, camera; has_infinite_lights, grid=1)
    end
    kernel! = single_ray_guide_kernel!(backend)
    for slot in eachindex(materials.data)
        kernel!(film.albedo, film.normal, film.depth, accel, camera, film.filter_params,
                film.filter_sampler, miss_depth, materials, interfaces, Val(slot);
                ndrange=length(film.albedo))
    end
    return nothing
end

"""
    launch_single_ray_guides!(g::Mantle.Graph, film, scene, camera; has_infinite_lights)

Declare the guides of [`launch_single_ray_guides!`](@ref) into graph `g`. `camera` may be a
`Mantle.GPURef` of one, which an earlier pass of the run can move.
"""
function launch_single_ray_guides!(g::Mantle.Graph, film::Film, scene, camera; has_infinite_lights::Bool)
    backend = KA.get_backend(film.albedo)
    accel = Adapt.adapt(backend, scene.accel)
    materials = Adapt.adapt(backend, scene.materials)
    interfaces = Adapt.adapt(backend, scene.media_interfaces)
    miss_depth = has_infinite_lights ? MISS_DEPTH : Inf32
    if isempty(materials.data)
        Mantle.dispatch!(g, aux_buffer_kernel!,
                         (film.albedo, film.normal, film.depth, accel, camera, film.filter_params,
                          film.filter_sampler, miss_depth, Int32(1), materials, interfaces, Int32(0)),
                         length(film.albedo); name = "guides")
        return g
    end
    for slot in eachindex(materials.data)
        Mantle.dispatch!(g, single_ray_guide_kernel!,
                         (film.albedo, film.normal, film.depth, accel, camera, film.filter_params,
                          film.filter_sampler, miss_depth, materials, interfaces, Val(slot)),
                         length(film.albedo); name = "guides $slot")
    end
    return g
end

"""
The raster position of the centre of film pixel (`row`, `col`), as `vp_generate_camera_rays_kernel!`
places it: film rows run downward, camera raster y runs upward. Guides off by even one pixel
from the radiance leave the denoiser a halo on one side of every edge.
"""
@inline pixel_centre(row, col, height) = Point2f(Float32(col) - 0.5f0, Float32(height - row) + 0.5f0)

function fill_depth_buffer!(film, backend, accel, camera, miss_depth)
    primary_depth_kernel!(backend)(film.depth, accel, camera, film.filter_params,
        film.filter_sampler, miss_depth; ndrange = length(film.depth))
    Mantle.waitidle(mantle_device(backend))
    return film
end

@kernel inbounds=true function primary_depth_kernel!(depth, accel, camera, filter, filter_data, miss_depth)
    idx = @index(Global)
    h = size(depth, 1)
    row = ((idx - 1) % h) + 1
    col = ((idx - 1) ÷ h) + 1
    midpoint = Point2f(0.5f0, 0.5f0)
    offset = filter_sample(filter, filter_data, midpoint).p
    ray, weight = generate_ray(camera, CameraSample(pixel_centre(row, col, h) + offset, midpoint, 0.0f0))
    value = miss_depth
    if weight > 0.0f0
        hit, _, distance, _, _ = Raycore.closest_hit(accel, ray, CAMERA_RAYS)
        value = hit ? distance : miss_depth
    end
    depth[idx] = value
end

@kernel inbounds=true function aux_buffer_kernel!(albedo, normal, depth, accel, camera, filter, filter_data, miss_depth::Float32, grid::Int32, materials, interfaces, skipped::Int32)
    idx = @index(Global) + skipped

    h, _ = size(albedo)
    row = ((idx - 1) % h) + 1
    col = ((idx - 1) ÷ h) + 1
    a, n, d, _ = pixel_guides(accel, materials, interfaces, camera, filter, filter_data,
                               pixel_centre(row, col, h), miss_depth, grid)
    albedo[idx], normal[idx], depth[idx] = a, n, d
end

@kernel inbounds=true function single_ray_guide_kernel!(albedo, normal, depth, accel, camera, filter, filter_data,
                                                       miss_depth::Float32, materials, interfaces, slot::Val{S}) where {S}
    idx = @index(Global)
    h = size(albedo, 1)
    row = ((idx - 1) % h) + 1
    col = ((idx - 1) ÷ h) + 1
    a, n, d, matched = pixel_guides(accel, materials, interfaces, camera, filter, filter_data,
                                    pixel_centre(row, col, h), miss_depth, Int32(1), slot)
    # The first slot supplies depth and initializes misses. The others only
    # replace guides for pixels whose accepted hit belongs to them.
    if S == 1 || matched
        albedo[idx], normal[idx] = a, n
    end
    if S == 1
        depth[idx] = d
    end
end

# ============================================================================
# Resource Cleanup
# ============================================================================

"""
    free!(film::Film)

Release GPU memory held by the film.

No precondition: the regions are retired, so the pool decides when they are
safe rather than the caller.
"""
function free!(film::Film)
    # The denoiser first: it holds a compiled plan and its own scratch, and both
    # are its to give back. `filter_table` appears nowhere because it is a host
    # `Matrix{Float32}`: freeing it here would read as releasing GPU memory and
    # do nothing.
    dp = film.denoise_plan[]
    if dp !== nothing
        free!(dp)
        film.denoise_plan[] = nothing
    end
    free!(film.memory)
    return nothing
end
