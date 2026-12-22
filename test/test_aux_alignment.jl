using Test, Hikari, GeometryBasics
import Adapt
import Raycore
import Mantle
import KernelAbstractions as KA
using Statistics: mean
include("software_backend.jl")

# An off-centre emitter makes a Y flip observable. Compare independently
# rendered radiance with primary-hit depth, not with a copy of the indexing
# expression under test. Run the same check on CPU and the hardware RT path.
function test_aux_alignment(backend; hw_accel = false)
    scene = Hikari.Scene(; backend, hw_accel)
    object = normal_mesh(GeometryBasics.Tessellation(Sphere(Point3f(0, 0.55, 0), 0.30f0), 24))
    push!(scene, object, Hikari.Emission(; color = (1, 1, 1), strength = 1, two_sided = true))
    Hikari.sync!(scene)
    film = Hikari.Film(Point2f(48, 48))
    camera = Hikari.PerspectiveCamera(Point3f(0, 0, 3), Point3f(0), film; fov = 45f0)
    film = Hikari.Film(backend, film)
    Hikari.clear!(film)
    integrator = Hikari.VolPath(; samples = 64, max_depth = 2, hw_accel)
    integrator(scene, film, camera)
    adapted = Adapt.adapt(backend, scene)
    Hikari.fill_aux_buffers!(film, adapted, camera)
    radiance = Array(film.framebuffer)
    depth = Array(film.depth)
    fill!(film.depth, 0f0)
    Hikari.fill_aux_buffers!(film, adapted, camera; guides = false)
    @test all(isapprox.(Array(film.depth), depth))
    luminance = map(c -> c.r + c.g + c.b, radiance)
    # Half intensity measures the silhouette rather than the reconstruction
    # filter's low-energy fringe around it.
    lit = luminance .> 0.5f0 * maximum(luminance)
    hit = isfinite.(depth)
    @test count(lit) > 10
    @test count(hit) > 10
    litrow = mean(i[1] for i in findall(lit))
    hitrow = mean(i[1] for i in findall(hit))
    @test abs(litrow - 24.5) > 4
    # The radiance pass is spectrally sampled and filtered; the depth pass is
    # a single centre ray. Allow the resulting boundary fringe at 48 px.
    @test abs(litrow - hitrow) < 1.5
    @test count(lit .& hit) / count(lit .| hit) > 0.65
    @test count(lit .& reverse(hit; dims = 1)) == 0
    Hikari.free!(film)
    close(integrator)
end

@testset "Auxiliary buffers align with radiance" begin
    reference = software_reference_backend()
    if reference === nothing
        @test_skip false # No CPU Vulkan driver installed.
    else
        test_aux_alignment(reference)
    end
    backend = Mantle.defaultbackend()
    if !Mantle.supports_hwtlas(backend)
        @test_skip false
    else
        test_aux_alignment(backend; hw_accel = true)
    end
end

function emitter_beauty_and_guide(backend; hw_accel = false, guide_kwargs...)
    scene = Hikari.Scene(; backend, hw_accel)
    object = normal_mesh(GeometryBasics.Tessellation(Sphere(Point3f(0), 0.6f0), 64))
    push!(scene, object, Hikari.Emission(; color = (1, 1, 1), strength = 1, two_sided = true))
    Hikari.sync!(scene)
    filter = Hikari.GaussianFilter()
    film = Hikari.Film(Point2f(32, 32); filter)
    camera = Hikari.PerspectiveCamera(Point3f(0, 0, 3), Point3f(0), film; fov = 45f0)
    film = Hikari.Film(backend, film)
    Hikari.clear!(film)
    integrator = Hikari.VolPath(; samples = 256, max_depth = 1, hw_accel, filter)
    integrator(scene, film, camera)
    Hikari.fill_aux_buffers!(film, Adapt.adapt(backend, scene), camera; guide_kwargs...)
    luminance = map(c -> c.r + c.g + c.b, Array(film.framebuffer))
    albedo = map(c -> c.g, Array(film.albedo))
    hits = Float32.(isfinite.(Array(film.depth)))
    Hikari.free!(film)
    close(integrator)
    return luminance ./ maximum(luminance), albedo, hits
end

@testset "Guide albedo is filtered like the image" begin
    backend = Mantle.defaultbackend()
    for hw_accel in (Mantle.supports_hwtlas(backend) ? (false, true) : (false,))
        coverage, albedo, _ = emitter_beauty_and_guide(backend; hw_accel)
        @test maximum(abs.(albedo .- coverage)) < 0.05f0
    end
end

# A guide fill runs once per offscreen frame. It built and uploaded the film
# filter's sampling tables on every call, four device arrays only the GC could
# free; past the pool's soft cap each one started a full collection, which cost
# crown every other render 0.25-0.45 s. The film uploads them once now.
livecount(pool) = sum(b -> length(b.live), Iterators.flatten(values(pool.blocks)); init = 0)

@testset "A guide fill allocates no device memory" begin
    backend = Mantle.defaultbackend()
    pool = Mantle.pool(Hikari.mantle_device(backend))
    for hw_accel in (Mantle.supports_hwtlas(backend) ? (false, true) : (false,))
        scene = Hikari.Scene(; backend, hw_accel)
        push!(scene, normal_mesh(GeometryBasics.Tessellation(Sphere(Point3f(0), 0.6f0), 16)),
              Hikari.Diffuse(color = (0.5, 0.5, 0.5)))
        Hikari.sync!(scene)
        film = Hikari.Film(Point2f(16, 16); filter = Hikari.GaussianFilter())
        camera = Hikari.PerspectiveCamera(Point3f(0, 0, 3), Point3f(0), film; fov = 45f0)
        film = Hikari.Film(backend, film)
        # Adapted per fill, as RayMakie's `refresh_guides!` does.
        Hikari.fill_aux_buffers!(film, Adapt.adapt(backend, scene), camera; grid = 1)
        before = livecount(pool)
        Hikari.fill_aux_buffers!(film, Adapt.adapt(backend, scene), camera; grid = 1)
        @test livecount(pool) == before
        Hikari.free!(film)
    end
end

@testset "One guide ray per pixel with grid = 1" begin
    backend = Mantle.defaultbackend()
    for hw_accel in (Mantle.supports_hwtlas(backend) ? (false, true) : (false,))
        _, albedo, hits = emitter_beauty_and_guide(backend; hw_accel, grid = 1)
        @test albedo == hits
    end
end

@testset "Separate material guide passes match the single dispatch" begin
    backend = Mantle.defaultbackend()
    scene = Hikari.Scene(; backend, hw_accel=false)
    sphere(x) = normal_mesh(GeometryBasics.Tessellation(Sphere(Point3f(x, 0, 0), 0.45f0), 24))
    push!(scene, sphere(-0.5f0), Hikari.Diffuse(color=(0.25, 0.5, 0.75)))
    push!(scene, sphere(0.5f0), Hikari.Emission(color=(1, 1, 1), strength=1, two_sided=true))
    Hikari.sync!(scene)
    host_film = Hikari.Film(Point2f(40, 32); filter=Hikari.GaussianFilter())
    camera = Hikari.PerspectiveCamera(Point3f(0, 0, 3), Point3f(0), host_film; fov=45f0)
    film = Hikari.Film(backend, host_film)
    try
        adapted = Adapt.adapt(backend, scene)
        Hikari.fill_aux_buffers!(film, adapted, camera; grid=1)
        albedo, normal, depth = Array(film.albedo), Array(film.normal), Array(film.depth)
        Hikari.launch_single_ray_guides!(film, adapted, camera; has_infinite_lights=false)
        @test Array(film.albedo) ≈ albedo
        @test Array(film.normal) ≈ normal
        @test all(isapprox.(Array(film.depth), depth))
        @test any(isinf, depth) && any(isfinite, depth)
    finally
        Hikari.free!(film)
    end
end


# All of an offscreen frame's guide rays in one submission ran for seconds at 1920x1080, and
# drivers that end long work took the device with it.
@testset "Guides traced in pieces are the guides traced at once" begin
    backend = Mantle.defaultbackend()
    for hw_accel in (Mantle.supports_hwtlas(backend) ? (false, true) : (false,))
        scene = Hikari.Scene(; backend, hw_accel)
        push!(scene, normal_mesh(GeometryBasics.Tessellation(Sphere(Point3f(0.2, 0.1, 0), 0.6f0), 24)),
              Hikari.Diffuse(color = (0.7, 0.5, 0.3)))
        Hikari.sync!(scene)
        film = Hikari.Film(Point2f(37, 23); filter = Hikari.GaussianFilter())
        camera = Hikari.PerspectiveCamera(Point3f(0, 0, 3), Point3f(0), film; fov = 45f0)
        film = Hikari.Film(backend, film)
        adapted = Adapt.adapt(backend, scene)
        function guides(rays)
            for buffer in (film.albedo, film.normal, film.depth)
                fill!(buffer, zero(eltype(buffer)))
            end
            Hikari.launch_guide_rays!(film, backend, Adapt.adapt(backend, scene.accel), camera, Inf32, Int32(9),
                                      adapted.materials, adapted.media_interfaces; rays)
            Mantle.waitidle(Hikari.mantle_device(backend))
            return Array(film.albedo), Array(film.normal), Array(film.depth)
        end
        whole = guides(typemax(Int))
        @test any(isfinite, whole[3]) && any(!iszero, whole[1])
        # 100 pixels a piece, which does not divide the film's 851; then a pixel at a time at the least.
        @test guides(8100) == whole
        @test guides(1) == whole
        Hikari.free!(film)
    end
end
