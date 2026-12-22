# A picture does not depend on the unit its scene is modelled in, nor on where a mesh stands.
#
# A shadow ray left its surface by a fixed 1e-4 and stopped 1e-3 short of its light. A few metres
# modelled in millimetres have coordinates in the thousands, where Float32 rounds by more than
# that: part of the shadow rays started behind the wall they left, or reached into the light they
# were meant for, and that light was lost. How many depended on the rounding of the device's
# triangle test, so every GPU drew the scene at a different brightness. On a Radeon 8060S the
# slanted wall under the lamp below came out at 0.192 in millimetres and 0.250 in metres.

using Test, Hikari, Mantle, GeometryBasics
using LinearAlgebra: cross, dot, normalize
using Statistics: mean

const SCALE_LAMP = Hikari.MediumInterface(Hikari.NullMaterial();
                                          emission = Hikari.Emission(; color = (1, 1, 1), strength = 100f0, two_sided = true))

"A grey wall, 6.4 x 3.7 at `scale` 1, under a white sky or lit by a lamp close to it; `turn` places the scene."
function wall_brightness(scale, turn; lamp, instance, hw_accel)
    backend = Mantle.defaultbackend()
    scene = Hikari.Scene(; backend, hw_accel)
    place(p) = Point3f(scale * turn(Vec3f(p)))
    quad(points) = GeometryBasics.Mesh(points, GLTriangleFace[(1, 2, 3), (1, 3, 4)])
    wall = Point3f[(-3.2, 0, -1.2), (3.2, 0, -1.2), (3.2, 0, 2.5), (-3.2, 0, 2.5)]
    grey = Hikari.Diffuse(color = (0.5, 0.5, 0.5))
    if instance
        o = turn(Vec3f(0))
        axes = [turn(Vec3f(1, 0, 0)) - o, turn(Vec3f(0, 1, 0)) - o, turn(Vec3f(0, 0, 1)) - o]
        transform = Mat4f(axes[1]..., 0, axes[2]..., 0, axes[3]..., 0, (scale * o)..., 1)
        push!(scene, quad(Point3f.(scale .* wall)), grey; transform)
    else
        push!(scene, quad(place.(wall)), grey)
    end
    lamp ? push!(scene, quad(place.(Point3f[(-2, -1.5, 1.4), (-1.6, -1.5, 1.4), (-1.6, -1.3, 1.8), (-2, -1.3, 1.8)])), SCALE_LAMP) :
           push!(scene, Hikari.AmbientLight(Hikari.RGBSpectrum(1f0)))
    Hikari.sync!(scene)
    film = Hikari.Film(backend, Hikari.Film(Point2f(48, 27)))
    up = turn(Vec3f(0, 0, 1)) - turn(Vec3f(0))
    camera = Hikari.PerspectiveCamera(place((-0.1, -2.7, 0.56)), place((0, 0, 0.56)), film; up, fov = 36f0)
    vp = Hikari.VolPath(; samples = 64, max_depth = 3, hw_accel)
    vp(scene, film, camera)
    img = Array(film.framebuffer)
    close(vp)
    return mean(p.g for p in img)
end

"A rotation about a slanted axis, then a move."
function slanted(p; axis = normalize(Vec3f(0.3, 1, 0.5)), angle = 0.9f0, move = Vec3f(1.5, -0.8, 2))
    return Vec3f(p * cos(angle) + cross(axis, p) * sin(angle) + axis * dot(axis, p) * (1 - cos(angle)) + move)
end

@testset "the same light at every scale ($(hw ? "hardware" : "software") tracing)" for hw in (false, true)
    @testset "$name" for (name, turn, instance) in (("upright", identity, false), ("slanted mesh", slanted, false), ("slanted instance", slanted, true))
        metres = wall_brightness(1f0, turn; lamp = true, instance, hw_accel = hw)
        @test metres > 0
        for scale in (1f0, 1000f0, 10000f0)
            @test wall_brightness(scale, turn; lamp = false, instance, hw_accel = hw) ≈ 0.5 rtol = 0.002
            @test wall_brightness(scale, turn; lamp = true, instance, hw_accel = hw) ≈ metres rtol = 0.005
        end
    end
end

@testset "a wide ground plane keeps the smallest clearance" begin
    ground = Hikari.surface_clearance(Point3f(0.3, 0.2, 0), Vec3f(0, 0, 1), Vec3f(200, 200, 0))
    @test ground == 1f-4
end
