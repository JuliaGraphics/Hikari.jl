# Light through glass that passes shadow rays counts once: smooth thin glass, as in Cycles, and
# solid glass whose `MediumInterface` has `shadows`.
#
# Light sampling at a wall reaches a lamp through the glass in front of it. A path from the wall
# that crossed the glass and met the lamp added it again at full weight, as after any specular
# bounce, and so did the light sampling at rough glass itself. The wall came out nearly twice as
# bright as it is, in rare bright samples: a window frame lit through its pane was grainy at 1024
# samples per pixel. And a shadow ray going straight through solid glass counted as totally
# reflected in it past 42 degrees.

using Test, Hikari, Mantle, GeometryBasics
using Statistics: mean, std

"""
Mean and pixel noise (relative) of a grey wall of albedo 0.5, seen from between it and a `pane`
of glass, under a white sky or lit by a lamp of radius `lamp` behind the pane.
"""
function wall_behind(pane; lamp = 0f0, hw_accel, samples = 256, visibility = Hikari.Visibility(), kw...)
    backend = Mantle.defaultbackend()
    scene = Hikari.Scene(; backend, hw_accel)
    slab(lo, hi) = GeometryBasics.normal_mesh(Rect3f(Vec3f(lo), Vec3f(hi) - Vec3f(lo)))
    push!(scene, slab((-30, 0, -30), (30, 0.6, 30)), Hikari.Diffuse(color = (0.5, 0.5, 0.5)))
    # Thin glass is one sheet, solid glass a slab.
    sheet = GeometryBasics.normal_mesh(GeometryBasics.Mesh(
        Point3f[(-30, -10, -30), (30, -10, -30), (30, -10, 30), (-30, -10, 30)], GLTriangleFace[(1, 2, 3), (1, 3, 4)]))
    pane === nothing || push!(scene, Hikari.opaque(pane) || !thin(pane) ? slab((-30, -10.04, -30), (30, -10, 30)) : sheet, pane)
    if lamp > 0
        ball = GeometryBasics.normal_mesh(Tesselation(Sphere(Point3f(0, -15, 0), lamp), 24))
        push!(scene, ball, Hikari.MediumInterface(Hikari.NullMaterial(); emission = Hikari.Emission(; color = (1, 1, 1), strength = 10f0));
              visibility)
    else
        # An image, which the light sampling samples, as it does not an `AmbientLight`.
        push!(scene, Hikari.EnvironmentLight(Hikari.EnvironmentMap(fill(Hikari.RGBSpectrum(1f0), 16, 16))))
    end
    Hikari.sync!(scene)
    film = Hikari.Film(backend, Hikari.Film(Point2f(48, 36)))
    camera = Hikari.PerspectiveCamera(Point3f(-6, -7, 0), Point3f(0, 0, 0), film; up = Vec3f(0, 0, 1), fov = 30f0)
    vp = Hikari.VolPath(; samples, max_depth = 24, max_component_value = Inf32, hw_accel, kw...)
    vp(scene, film, camera)
    img = [p.g for p in Array(film.framebuffer)]
    close(vp)
    return mean(img), std(img) / mean(img)
end

thin(::Hikari.MediumInterface) = false
thin(m::Hikari.Principled) = m.thin_wall
solid_pane(shadows; roughness = 0) = Hikari.MediumInterface(Hikari.Glass(; ior = 1.5, roughness); shadows)
thin_pane() = Hikari.Glass(ior = 1.5, thin_wall = true)

@testset "light through glass counts once ($(hw_accel ? "hardware" : "software") tracing)" for hw_accel in (false, true)
    # Glass that blocks shadow rays, as pbrt-v4's and Cycles' solid glass does: only paths find
    # the light, here a sky and a lamp large enough for them.
    sky_reference, _ = wall_behind(solid_pane(0); hw_accel, regularize = false, samples = 1024)
    lamp_reference, _ = wall_behind(solid_pane(0); hw_accel, regularize = false, samples = 4096, lamp = 4f0)
    clear, noise = wall_behind(nothing; hw_accel, lamp = 0.5f0)
    @testset "$name, regularize $regularize" for (name, pane) in ("thin glass" => thin_pane(), "solid glass" => solid_pane(1.5)),
        regularize in (false, true)
        # Regularization roughens solid glass, inside which light is reflected otherwise.
        rtol = name == "solid glass" && regularize ? 0.06 : 0.015
        @test first(wall_behind(pane; hw_accel, regularize)) ≈ sky_reference rtol = rtol
        @test first(wall_behind(pane; hw_accel, regularize, lamp = 4f0)) ≈ lamp_reference rtol = 0.02
        # A small lamp, which paths hardly find, is as smooth through the glass as without it.
        lit, grain = wall_behind(pane; hw_accel, regularize, lamp = 0.5f0)
        @test 0.85 < lit / clear < 0.97
        @test grain < (regularize && name == "solid glass" ? 3 : 1.3) * noise
    end
    # Through the pane the wall's rays are still diffuse ones, as in Cycles.
    @testset "a lamp hidden from some rays" begin
        lamp_through(; hidden...) = first(wall_behind(thin_pane(); hw_accel, lamp = 4f0, visibility = Hikari.Visibility(; hidden...)))
        @test lamp_through(diffuse = false) == 0
        @test lamp_through(transmission = false) ≈ lamp_through() rtol = 0.005
    end
end
