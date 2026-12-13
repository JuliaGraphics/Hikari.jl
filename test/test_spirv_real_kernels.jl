# Hikari's production types through Lava's SPIR-V emitter.
#
# These test that the emitter handles production-grade nested structs, complex
# control flow and atomic patterns: each kernel is compiled and its module put
# through the vendor-safety checks (PSB accesses aligned, no CrossDevice atomics,
# no OpUnreachable, structured merges followed by their branch) and through a
# spirv-opt round trip with validation after every pass. The checks are Lava's
# (`test/spirv_test_utils.jl` in Lava).
#
# Moved here from Mantle's `test/vulkan/test_real_kernels.jl`, which no runner
# included. The first six kernels compile from types alone and need no device.

using Test
using Hikari, Lava, Mantle
using Raycore
using GeometryBasics
using GeometryBasics: normal_mesh, Tesselation
import KernelAbstractions as KA

# Where there is no Vulkan loader, Lava builds no compiler (macOS), and there is no
# SPIR-V to check: said so, as Lava's own suite does.
@static if !Lava.Vulkan.HAS_LOADER
@testset "Real Kernel Compilation" begin
    @test_skip Lava.Vulkan.HAS_LOADER
end
else

if !@isdefined(SPIRVTestUtils)
    include(joinpath(pkgdir(Lava), "test", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, check_not, check_vendor_safety, spirv_opt_roundtrip

@testset "Real Kernel Compilation" begin

    # ── Test 1: VPRayWorkItem kernel (14 fields) ──
    @testset "VPRayWorkItem — deep struct read/write" begin
        function ray_work_kernel(items, output)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                item = items[i]
                # Access nested fields: ray, wavelengths, spectral radiance
                ox = item.ray.o[1]
                dx = item.ray.d[1]
                w1 = item.lambda.lambda[1]
                b1 = item.beta.data[1]
                r1 = item.r_u.data[1]
                result = ox * dx + w1 * b1 + r1 + item.eta_scale
                output[i] = result
            end
            return nothing
        end

        WI = Hikari.VPRayWorkItem
        r = Lava.lava_compile(ray_work_kernel,
                              Tuple{Lava.LavaDeviceArray{WI, 1},
                                    Lava.LavaDeviceArray{Float32, 1}})
        @test !isempty(r.spirv_bytes)
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 2: VPMediumSampleWorkItem kernel (path state and a nested hit record) ──
    @testset "VPMediumSampleWorkItem — nested hit record" begin
        function medium_sample_kernel(items, output)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                item = items[i]
                result = if Hikari.has_surface_hit(item)
                    # Access the nested hit record, its tuple and its indices
                    item.hit.t + item.hit.a[1] + item.hit.a[2] +
                    Float32(item.hit.primitive) + Float32(item.hit.custom)
                else
                    item.ray.o[1] + item.t_max + item.eta_scale
                end
                output[i] = result
            end
            return nothing
        end

        WI = Hikari.VPMediumSampleWorkItem
        r = Lava.lava_compile(medium_sample_kernel,
                              Tuple{Lava.LavaDeviceArray{WI, 1},
                                    Lava.LavaDeviceArray{Float32, 1}})
        @test !isempty(r.spirv_bytes)
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 3: VPMaterialEvalWorkItem kernel (27 fields with SVector) ──
    @testset "VPMaterialEvalWorkItem — SVector + SetKey" begin
        function material_eval_kernel(items, output)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                item = items[i]
                # Dot product of shading normal and outgoing direction
                dot_val = item.ns[1] * item.wo[1] +
                          item.ns[2] * item.wo[2] +
                          item.ns[3] * item.wo[3]
                # Access SVector barycentrics
                bary_sum = item.bary[1] + item.bary[2] + item.bary[3]
                output[i] = dot_val + bary_sum + item.eta_scale
            end
            return nothing
        end

        WI = Hikari.VPMaterialEvalWorkItem
        r = Lava.lava_compile(material_eval_kernel,
                              Tuple{Lava.LavaDeviceArray{WI, 1},
                                    Lava.LavaDeviceArray{Float32, 1}})
        @test !isempty(r.spirv_bytes)
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 4: Atomic WorkQueue push pattern ──
    @testset "atomic WorkQueue push — Device scope" begin
        function atomic_push_kernel(counter, items, values)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                val = values[i]
                if val > 0.0f0
                    # `:monotonic`, as `push!(::WorkQueue, ...)` reserves its slot: Vulkan's
                    # memory model has no sequentially consistent ordering, which the
                    # macro's default asks for, and Lava refuses it.
                    idx = Lava.Atomix.@atomic :monotonic counter[1] += Int32(1)
                    items[idx + Int32(1)] = val
                end
            end
            return nothing
        end

        r = Lava.lava_compile(atomic_push_kernel,
                              Tuple{Lava.LavaDeviceArray{Int32, 1},
                                    Lava.LavaDeviceArray{Float32, 1},
                                    Lava.LavaDeviceArray{Float32, 1}})
        @test !isempty(r.spirv_bytes)
        # Verify Device scope atomics (not CrossDevice)
        check(r.spirv_disasm, "OpAtomicIAdd")
        check_not(r.spirv_disasm, "CrossDevice")
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 5: BVH traversal-like kernel (while-loop with break, Mat4f) ──
    @testset "BVH traversal — structured CF stress" begin
        function bvh_traverse_kernel(nodes, rays, hits)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                ray_ox = rays[i]
                # Simulate BVH stack walk with while loop + break
                stack_top = Int32(0)
                best_t = Float32(1.0e10)
                node_idx = Int32(1)
                while node_idx > Int32(0)
                    node_val = nodes[node_idx]
                    # AABB test: simple min/max
                    t_enter = max(node_val - ray_ox, 0.0f0)
                    t_exit = min(node_val + ray_ox, best_t)
                    if t_enter < t_exit
                        if node_val < 0.0f0
                            # Leaf: update best hit
                            best_t = t_enter
                            break
                        else
                            # Internal: descend
                            node_idx = unsafe_trunc(Int32, node_val)
                        end
                    else
                        # Pop stack (simplified)
                        stack_top -= Int32(1)
                        node_idx = stack_top
                    end
                end
                hits[i] = best_t
            end
            return nothing
        end

        r = Lava.lava_compile(bvh_traverse_kernel,
                              Tuple{Lava.LavaDeviceArray{Float32, 1},
                                    Lava.LavaDeviceArray{Float32, 1},
                                    Lava.LavaDeviceArray{Float32, 1}})
        @test !isempty(r.spirv_bytes)
        check(r.spirv_disasm, "OpLoopMerge")
        check(r.spirv_disasm, "OpSelectionMerge")
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 6: Multi-field output kernel (write large structs through BDA) ──
    @testset "large struct write — PSB alignment" begin
        function struct_write_kernel(input, output)
            i = Lava.lava_global_invocation_id_x()
            @inbounds begin
                val = input[i]
                # Create a VPShadowRayWorkItem and write it
                ray = Raycore.Ray(Point3f(val, 0.0f0, 0.0f0),
                                  Vec3f(0.0f0, 0.0f0, 1.0f0),
                                  0.0f0, 1000.0f0, 0.0f0)
                lambda = Hikari.SampledWavelengths{4}(
                    NTuple{4, Float32}((400.0f0, 500.0f0, 600.0f0, 700.0f0)),
                    NTuple{4, Float32}((0.25f0, 0.25f0, 0.25f0, 0.25f0)))
                ld = Hikari.SampledSpectrum{4}(NTuple{4, Float32}((val, val, val, val)))
                item = Hikari.VPShadowRayWorkItem(
                    ray, 100.0f0, lambda, ld, ld, ld,
                    Int32(i), Raycore.SetKey(UInt32(0), UInt32(0)), false, Hikari.SHADOW_RAYS)
                output[i] = item
            end
            return nothing
        end

        WI = Hikari.VPShadowRayWorkItem
        r = Lava.lava_compile(struct_write_kernel,
                              Tuple{Lava.LavaDeviceArray{Float32, 1},
                                    Lava.LavaDeviceArray{WI, 1}})
        @test !isempty(r.spirv_bytes)
        @testset "vendor safety" begin
            check_vendor_safety(r.spirv_disasm)
        end
        @testset "spirv-opt roundtrip" begin
            opt = spirv_opt_roundtrip(r.spirv_bytes)
            @test !isempty(opt)
        end
    end

    # ── Test 7: vp_shade_kernel! for a Conductor{PiecewiseLinearSpectrum{56}} ──
    # Regression test for retype_allocas bug: LLVM emits a float access (f32/f64) wider than the
    # alloca's chosen integer element type (e.g. T=i8), hitting the decomposition branch that
    # only handled int→int.  Fix: pick_uniform_type bails when decomp would involve non-integer types.
    #
    # Framed against `vp_sample_surface_direct_lighting_kernel!`, which Hikari fused
    # into `vp_shade_surface_hits_kernel!`, split per material type, and now `vp_shade_kernel!`
    # once per concrete material type. The retype_allocas path is exercised the
    # same way — heavy struct access through Conductor{PiecewiseLinearSpectrum{56}}.
    #
    # The argument types are the ones a render compiles, taken from the compile job
    # of a render of a gold sphere (the measured-spectrum preset) on the software
    # BVH. In Mantle's suite they were spelled out by hand, 25 of them, and had
    # drifted from the kernel: `Conductor` gained a type parameter, the software
    # accelerator is Raycore's `StaticTLAS` rather than an `AdaptedAccel`, and the
    # sample index and camera arrive as one-element device arrays (`GPURef`s), so
    # the tuple no longer named a concrete signature.
    @testset "vp_shade_kernel! — Conductor PiecewiseLinearSpectrum" begin
        if :vulkan ∉ Mantle.availablebackends()
            @test_skip "Capturing the rendered shader requires a Vulkan backend"
        else
            backend = Mantle.defaultbackend()
            scene = Hikari.Scene(; backend)
            push!(scene, normal_mesh(Tesselation(Sphere(Point3f(0), 0.5f0), 16)),
                  Hikari.Gold(roughness = 0.1f0))
            push!(scene, Hikari.PointLight(Point3f(0f0, 2f0, -2f0), Hikari.RGBSpectrum(8f0)))
            Hikari.sync!(scene)
            film = Hikari.Film(Point2f(16, 16))
            camera = Hikari.PerspectiveCamera(Point3f(0f0, 0f0, -3f0), Point3f(0f0), film; fov = 40f0)
            film = Hikari.Film(backend, film)
            Hikari.clear!(film)

            # Every compile job of the render, as GPUCompiler's reflection sees them.
            # Mantle compiles a graph's kernels on parallel tasks, so the hook takes a lock.
            jobs = Any[]
            jobslock = ReentrantLock()
            hook(job) = @lock jobslock push!(jobs, job)
            Base.ScopedValues.with(Lava.GPUCompiler.compile_hook => hook) do
                Hikari.VolPath(samples = 1, max_depth = 2)(scene, film, camera)
                KA.synchronize(backend)
            end
            isshade(job) = job isa Lava.LavaCompilerJob &&
                job.source.specTypes.parameters[1] === typeof(Hikari.gpu_vp_shade_kernel!)
            job = only(unique(filter(isshade, jobs)))
            # Native presets now enter the same material graph. The queue's BSDF
            # adapter must still carry the measured-spectrum conductor schema.
            queue_type = job.source.specTypes.parameters[3]
            @test queue_type <: Hikari.ClosureQueue
            nodes = queue_type.parameters[1]
            @test only(nodes.parameters) <: Hikari.PbrtBSDF{Hikari.Conductor}
            @test (:spectrum, 56, 0) in only(nodes.parameters).parameters[2]

            bytes = Lava.compile_or_lookup(job).spirv_bytes
            @test !isempty(bytes)
            @testset "vendor safety" begin
                check_vendor_safety(Lava.disassemble_spirv(bytes))
            end
            @testset "spirv-opt roundtrip" begin
                opt = spirv_opt_roundtrip(bytes)
                @test !isempty(opt)
            end
        end
    end
end

end  # @static if Lava.Vulkan.HAS_LOADER
