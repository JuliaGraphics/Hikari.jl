"""
A sample is one `run!`, with no additional work on the host for a still scene.

Every per-sample value reaches the recorded plans through a `GPURef`, stored
only when it changed (`storechanged!`); the sample index is not even that — the
sample plan's first pass increments it on the device, and the host stores to it
only to start the count over (`resetsamples!`). So after the first sample of a
still scene nothing is dirty, a `render!` leaves nothing dirty, and a moved
camera stores the camera and nothing else. `test_plan_invalidation.jl` pins that
the same plans object answers a moved camera; this pins WHAT the host did for
it.

The last testset checks one immediate submission and no per-sample allocation
above the backend's native wrappers. A run appended to a batch that allocates
a segment and submits later violates this contract.
"""

using Test, Hikari, Mantle, Raycore, GeometryBasics
using GeometryBasics: normal_mesh, Tesselation, Sphere, Point3f, Point2f

# Bound by runtests.jl; bound here so the file also works standalone.

function onerun_scene(backend)
    scene = Hikari.Scene(; backend = backend)
    sphere = normal_mesh(Tesselation(Sphere(Point3f(0, 0, 0), 0.5f0), 8))
    push!(scene, sphere, Hikari.Diffuse(color = Hikari.RGBSpectrum(0.7f0, 0.4f0, 0.4f0)))
    push!(scene, Hikari.PointLight(Point3f(0, -2, 3), Hikari.RGBSpectrum(30f0)))
    Hikari.sync!(scene)
    return scene
end

onerun_camera(film, x) = Hikari.PerspectiveCamera(
    Point3f(x, -3, 1.5f0), Point3f(0, 0, 0.5f0), film; fov = 50f0)

"""The device's sample count, read back."""
devicesamples(plans) = (Mantle.waitfor!(plans.sample);
                        Array(Mantle.storage(plans.perrun.sample_idx))[1])

@testset "complete rendering preserves progressive samples and resets" begin
    backend = Mantle.defaultbackend()
    scene = onerun_scene(backend)
    a = Hikari.Film(backend, Hikari.Film(Point2f(16, 16)))
    b = Hikari.Film(backend, Hikari.Film(Point2f(16, 16)))
    camera = onerun_camera(a, 0f0)
    complete = Hikari.VolPath(samples = 4, max_depth = 2)
    progressive = Hikari.VolPath(samples = 4, max_depth = 2)
    try
        complete(scene, a, camera)
        for _ in 1:4
            Hikari.render!(progressive, scene, b, camera; samples = 1)
        end
        expected = Array(b.framebuffer)
        actual = Array(a.framebuffer)
        @test a.iteration_index[] == b.iteration_index[] == 4
        @test devicesamples(complete.state.plans) == 4
        @test devicesamples(progressive.state.plans) == 4
        @test all(isapprox(x.r, y.r; rtol = 5f-5, atol = 2f-5) &&
                  isapprox(x.g, y.g; rtol = 5f-5, atol = 2f-5) &&
                  isapprox(x.b, y.b; rtol = 5f-5, atol = 2f-5)
                  for (x, y) in zip(actual, expected))
        complete(scene, a, camera)
        @test Array(a.framebuffer) == actual
        @test a.iteration_index[] == devicesamples(complete.state.plans) == 4
    finally
        close(complete)
        close(progressive)
        Hikari.free!(a)
        Hikari.free!(b)
    end
end

@testset "a still scene stores nothing per sample" begin
    backend = Mantle.defaultbackend()
    scene = onerun_scene(backend)
    film = Hikari.Film(backend, Hikari.Film(Point2f(16, 16)))
    vp = Hikari.VolPath(samples = 1, max_depth = 2)
    cam = onerun_camera(film, 0f0)

    Hikari.render!(vp, scene, film, cam)
    plans = vp.state.plans
    # The per-sample refs are among what the sample plan can land a store into,
    # and none holds one: the first sample compared against what the refs were
    # made with and stored nothing.
    hw = plans.sample.hostwritten
    @test any(r -> r === plans.perrun.camera, hw)
    @test any(r -> r === plans.perrun.sample_idx, hw)
    @test !Mantle.anydirty(hw)
    @test !Mantle.anydirty(plans.finalize.hostwritten)

    # The same values again: identity says nothing changed, nothing is stored.
    Hikari.storechanged!(vp.perrun, cam, vp.perrun.stored_medium, vp.perrun.stored_filter)
    @test !Mantle.anydirty(hw)

    Hikari.render!(vp, scene, film, cam)
    @test vp.state.plans === plans
    @test !Mantle.anydirty(hw)

    # The device counted both samples, and agrees with the film's count.
    @test film.iteration_index[] == 2
    @test devicesamples(plans) == 2
end

@testset "a moved camera stores the camera and nothing else" begin
    backend = Mantle.defaultbackend()
    scene = onerun_scene(backend)
    film = Hikari.Film(backend, Hikari.Film(Point2f(16, 16)))
    vp = Hikari.VolPath(samples = 1, max_depth = 2)
    cam = onerun_camera(film, 0f0)
    Hikari.render!(vp, scene, film, cam)
    plans = vp.state.plans

    cam2 = onerun_camera(film, 1f0)
    Hikari.storechanged!(vp.perrun, cam2, vp.perrun.stored_medium, vp.perrun.stored_filter)
    @test Mantle.isdirty(plans.perrun.camera)
    @test !Mantle.isdirty(plans.perrun.initial_medium)
    @test !Mantle.isdirty(plans.perrun.filter_params)
    @test !Mantle.isdirty(plans.perrun.sample_idx)
    @test plans.perrun.stored_camera === cam2

    # The render lands it, in the run's own submission, and leaves nothing.
    Hikari.render!(vp, scene, film, cam2)
    @test vp.state.plans === plans
    @test !Mantle.anydirty(plans.sample.hostwritten)

    # A cleared film is the one event the sample counter hears: the next
    # sample is sample one again, on the device as on the host.
    Hikari.clear!(film)
    @test film.iteration_index[] == 0
    Hikari.render!(vp, scene, film, cam2)
    @test film.iteration_index[] == 1
    @test devicesamples(plans) == 1
end

function sample_allocations(vp, scene, film, cam, warmup)
    sample() = Hikari.render!(vp, scene, film, cam; finalize_framebuffer = false)
    for _ in 1:warmup
        sample()
    end
    Mantle.waitfor!(vp.state.plans.sample)
    GC.gc()
    # Drain retirements before measuring steady-state launches.
    for _ in 1:20
        sample()
    end
    old_gc = GC.enable(false)
    bytes = try
        [(@allocated sample()) for _ in 1:20]
    finally
        GC.enable(old_gc)
    end
    # A queue wait can yield to unrelated tasks, which share the allocation counter.
    return sort!(bytes)[10]
end

@testset "a sample is one submission with no host work above device wrappers" begin
    backend = Mantle.defaultbackend()
    scene = onerun_scene(backend)
    film = Hikari.Film(backend, Hikari.Film(Point2f(16, 16)))
    vp = Hikari.VolPath(samples = 1, max_depth = 2)
    cam = onerun_camera(film, 0f0)
    for _ in 1:3
        Hikari.render!(vp, scene, film, cam; finalize_framebuffer = false)
    end
    plans = vp.state.plans
    Mantle.waitfor!(plans.sample)

    dev = Hikari.mantle_device(backend)
    before = Mantle.submissions(dev)
    Hikari.render!(vp, scene, film, cam; finalize_framebuffer = false)
    # One sample, one submission: the sample plan's recording, handed over the
    # moment `run!` is called.
    @test Mantle.submissions(dev) - before == 1 skip = ismissing(before)

    # And the sample adds no per-sample HOST work at all: `render!` of a still
    # scene allocates nothing above the backend wrappers. Three sources of overhead are
    # pinned here by the same number: a run re-walking the recording's
    # `IdSet{Any}` of pins (~640 B; `Recording.sync` snapshots them typed at
    # `record!`); `sync_access!` stamped each synced buffer with a boxed
    # `(queue, value)` tuple (48 B a buffer, 2.3 KB a sample on the materials
    # scene; two plain fields now, see `VkManagedBuffer.last_write_bq`); and
    # `storechanged!` was a dynamic call through the `Any`-typed plans that
    # boxed the camera it compared (684 B; it goes through `VolPath.perrun`
    # now, a union over the camera type). Measured on `render!`, not
    # `runsample!`, so the compare is in the count.
    ismetal = Mantle.syncbackend(dev) isa Mantle.MetalAPI
    # Metal 3's command buffer and encoder wrappers allocate 32 bytes each.
    # Warm past the cached UInt64 submission tokens to expose any boxing.
    bytes = sample_allocations(vp, scene, film, cam, ismetal ? 1100 : 20)
    @test bytes <= (ismetal ? 64 : 0)
    Mantle.waitfor!(plans.sample)
    @test !Mantle.anydirty(plans.sample.hostwritten)   # no store landed
end
