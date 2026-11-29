using Test, Hikari, GeometryBasics, LinearAlgebra

# Well below the horizon: past its fade (`HORIZON_FADE`) by more than the bilinear reach of a 64²
# map's texels, which are stretched along the octahedral map's diagonals.
below = [normalize(Vec3f(x, y, -0.4)) for (x, y) in ((1, 0), (0, 1), (-1, -0.5), (0.3, -1))]
sky_at(light, d) = light.env_map(d)

@testset "a sky without a ground is dark below the horizon" begin
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.1)), ground_enabled = false, resolution = 64)
    @test all(d -> sky_at(sky, d) == Hikari.RGBSpectrum(0f0), below)
    @test Hikari.luminance(sky_at(sky, Vec3f(0, 0, 1))) > 0
end

@testset "a sky with a ground shows the ground below the horizon" begin
    ground = Hikari.RGBSpectrum(0.25f0)
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.1)), ground_albedo = ground, resolution = 64)
    @test all(d -> sky_at(sky, d) == ground * 0.3f0, below)
end

@testset "the sky fades into the ground just below the horizon" begin
    ground = Hikari.RGBSpectrum(0.02f0)
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.3)), ground_albedo = ground, resolution = 256)
    L(z) = Hikari.luminance(sky_at(sky, normalize(Vec3f(0, 1, z))))
    drop = L(0f0) - L(-0.2f0)
    # a hard step put the whole drop between two neighbouring directions, drawn as a sawtooth band
    @test maximum(abs, diff(L.(range(0.02f0, -0.12f0; length = 15)))) < 0.4 * drop
    @test L(-0.2f0) ≈ Hikari.luminance(ground * 0.3f0)
end

@testset "the sky bakes the same on every run (rows on all threads)" begin
    bake() = first(Hikari.sunsky_to_envlight(direction = normalize(Vec3f(0.3, 1, 0.2)), resolution = 128)).env_map.data
    @test bake() == bake()
end
