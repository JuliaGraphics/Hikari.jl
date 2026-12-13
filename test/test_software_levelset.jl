using Test, Hikari, Mantle, GeometryBasics, Adapt, KernelAbstractions

@kernel function trace_test_levelset!(result, accel, rays)
    i = @index(Global)
    rec = Hikari.Raycore.closest_hit_record(accel, @inbounds(rays[i]), 0xff)
    normal = rec.kind == Hikari.Raycore.HIT_GENERATED ?
        Hikari.Raycore.hit_primitive(accel, rec).normals[1][3] : 0f0
    @inbounds result[i] = (Float32(rec.kind), rec.t, normal)
end

@kernel function trace_test_levelset_shadow!(result, accel, ray)
    hits = Hikari.Raycore.transparent_hits(accel, ray, 0xff, Val(2), 2)
    @inbounds result[1] = (UInt32(hits.blocked), hits.count, UInt32(hits.hits[1].kind))
end

@testset "NanoVDB level-set intersections" begin
    cpu = KernelAbstractions.CPU()
    device = Mantle.Device()
    origins = Vec{3,Int32}[Vec{3,Int32}(0), Vec{3,Int32}(8,0,0)]
    values = Float32[z < height for height in (4,3) for x in 0:7 for y in 0:7 for z in 0:7]
    tree = Hikari.NanoTree(Mantle.devicearray(cpu, origins), Mantle.devicearray(cpu, values),
        Point3f(0), 1f0; backend=cpu)
    rays = [Hikari.Raycore.Ray(; o=Point3f(x,3.5,10), d=Vec3f(0,0,-1), t_min, t_max)
        for (x,t_min,t_max) in ((3.5,0f0,10f0), (11.5,0f0,10f0), (8.0,0f0,10f0),
                               (3.5,0f0,5f0), (3.5,6.1f0,10f0))]
    result = Mantle.devicearray(device, NTuple{3,Float32}, length(rays))
    gpu_rays = Mantle.devicearray(device, rays)
    modes = Mantle.supports_procedural_traversal(device) ? (false, true) : (false,)
    for hw_accel in modes
        @testset "hw_accel=$hw_accel" begin
            scene = Hikari.Scene(; backend=device, procedural=true, hw_accel)
            levelset = push!(scene, Hikari.LevelSetSurface(Hikari.Diffuse(), tree; iso=0.5f0, rising=true))
            Hikari.sync!(scene)
            accel = Adapt.adapt(device, scene.accel)
            @test (accel isa Mantle.SoftwareAccel) == !hw_accel
            trace_test_levelset!(device)(result, accel, gpu_rays; ndrange=length(rays))
            hits = Array(result)
            @test first.(hits) == [2f0, 2f0, 2f0, 0f0, 0f0]
            @test getindex.(hits[1:3], 2) ≈ [6f0, 7f0, 6.5f0] atol=1f-3
            @test last.(hits[1:3]) ≈ [1f0, 1f0, inv(sqrt(5f0))] atol=1f-3
            if !hw_accel
                mesh = normal_mesh(Rect3f(Vec3f(2, 2, 7), Vec3f(3, 3, 1)))
                triangle = push!(scene, mesh, Hikari.Diffuse())
                Hikari.sync!(scene)
                accel = Adapt.adapt(device, scene.accel)
                @test length(accel.tlas.nodes) == 5 # two boxes and one triangle instance
                @test KernelAbstractions.get_backend(scene.accel.tlas.nodes) == device
                trace_test_levelset!(device)(result, accel, gpu_rays; ndrange=length(rays))
                mixed = Array(result)
                @test first(mixed[1]) == Float32(Hikari.Raycore.HIT_TRIANGLE)
                @test mixed[1][2] ≈ 2f0
                @test all(i -> all(isapprox.(mixed[i], hits[i])), 2:3)

                below = Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -6, 1)
                Hikari.Raycore.update_transform!(scene.accel, triangle.geometry, below)
                Hikari.sync!(scene)
                accel = Adapt.adapt(device, scene.accel)
                trace_test_levelset!(device)(result, accel, gpu_rays; ndrange=length(rays))
                @test all(isapprox.(Array(result)[1], hits[1]))

                shadow_ray = Hikari.Raycore.Ray(rays[1]; t_max=7f0)
                shadow_result = Mantle.devicearray(device, NTuple{3,UInt32}, 1)
                trace_test_levelset_shadow!(device)(shadow_result, accel, shadow_ray; ndrange=1)
                @test isone(only(Array(shadow_result))[1])

                @test delete!(scene.accel, levelset.geometry)
                interface = Hikari.MediumInterface(Hikari.Diffuse(); shadows=1f0)
                levelset = push!(scene, Hikari.LevelSetSurface(interface, tree; iso=0.5f0, rising=true))
                Hikari.sync!(scene)
                accel = Adapt.adapt(device, scene.accel)
                trace_test_levelset_shadow!(device)(shadow_result, accel, shadow_ray; ndrange=1)
                @test only(Array(shadow_result)) == (0, 1, Hikari.Raycore.HIT_GENERATED)

                @test delete!(scene.accel, levelset.geometry)
                Hikari.sync!(scene)
                accel = Adapt.adapt(device, scene.accel)
                @test accel isa Hikari.Raycore.StaticTLAS
                @test length(accel.nodes) == 1
            end
        end
    end
end
