# The ambient light takes no light samples. It is the same from everywhere, so paths that escape find
# it as well as any sampling, and light sampling returns nothing for it. Counted as one of the
# infinite lights it still got their even share: half the light samples of a scene of lamps, which
# doubled the noise power of every RayMakie render, for a Makie scene always has an ambient light.

using Test, Hikari, Mantle, GeometryBasics
using Statistics: mean, std

"A grey floor under a small lamp, and under `sky`."
function lamp_over_floor(sky; hw_accel, lamp = true)
    scene = Hikari.Scene(; backend = Mantle.defaultbackend(), hw_accel)
    push!(scene, GeometryBasics.normal_mesh(Rect3f(Vec3f(-20, -20, -0.5), Vec3f(40, 40, 0.5))), Hikari.Diffuse(color = (0.5, 0.5, 0.5)))
    lamp && push!(scene, GeometryBasics.normal_mesh(Tesselation(Sphere(Point3f(0, 0, 4), 0.2f0), 16)),
                  Hikari.Emission(color = (1, 1, 1), strength = 100))
    sky === nothing || push!(scene, sky)
    Hikari.sync!(scene)
    return scene
end

"Mean and relative pixel noise of the floor beside the lamp."
function floor_light(scene; hw_accel, samples = 64)
    film = Hikari.Film(Mantle.defaultbackend(), Hikari.Film(Point2f(48, 48)))
    camera = Hikari.PerspectiveCamera(Point3f(0, -3, 3), Point3f(0, 0, 0), film; up = Vec3f(0, 0, 1), fov = 20f0)
    vp = Hikari.VolPath(; samples, max_depth = 3, hw_accel, max_component_value = Inf32)
    vp(scene, film, camera)
    img = [p.g for p in Array(film.framebuffer)]
    close(vp)
    return mean(img), std(img) / mean(img)
end

@testset "the ambient light is not sampled" begin
    ambient() = Hikari.AmbientLight(Hikari.RGBSpectrum(0.1f0))
    # An image's pixels are radiances as they are, the ambient light's `i` is one over the D65 white's.
    map() = Hikari.EnvironmentLight(Hikari.EnvironmentMap(fill(Hikari.RGBSpectrum(0.1f0 / Hikari.D65_PHOTOMETRIC), 16, 16)))

    sampler(scene) = Hikari.BVHLightSampler(scene.lights)
    lit = sampler(lamp_over_floor(ambient(); hw_accel = false))
    @test lit.num_infinite_lights == 0 && lit.sky_lit
    mapped = sampler(lamp_over_floor(map(); hw_accel = false))
    @test mapped.num_infinite_lights == 1 && mapped.sky_lit
    dark = sampler(lamp_over_floor(nothing; hw_accel = false))
    @test dark.num_infinite_lights == 0 && !dark.sky_lit

    @testset "$(hw_accel ? "hardware" : "software") tracing" for hw_accel in (false, true)
        light(sky; kw...) = floor_light(lamp_over_floor(sky; hw_accel, kw...); hw_accel)
        alone, noise = light(nothing)
        both, grain = light(ambient())
        @test grain < 1.15 * noise
        # What the sky adds is there: as much as an image of it adds, which is sampled.
        only_sky, _ = light(ambient(); lamp = false)
        @test only_sky > 0
        @test both ≈ alone + only_sky rtol = 0.02
        @test both ≈ first(light(map())) rtol = 0.02
    end
end
