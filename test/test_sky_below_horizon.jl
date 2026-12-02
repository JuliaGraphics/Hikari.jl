using Test, Hikari, GeometryBasics, LinearAlgebra

below = [normalize(Vec3f(x, y, -0.2)) for (x, y) in ((1, 0), (0, 1), (-1, -0.5), (0.3, -1))]
sky_at(light, d) = light.env_map(d)

@testset "a sky without a ground is dark below the horizon" begin
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.1)), ground_enabled = false, resolution = 64)
    @test all(d -> sky_at(sky, d) == Hikari.RGBSpectrum(0f0), below)
    @test Hikari.luminance(sky_at(sky, Vec3f(0, 0, 1))) > 0
end

@testset "a sky with a ground shows the ground below the horizon" begin
    ground = Hikari.RGBSpectrum(0.25f0)
    # 128²: on a 64² map the fade below the horizon (`horizon_fade`, three texels) reaches these directions
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.1)), ground_albedo = ground, resolution = 128)
    @test all(d -> sky_at(sky, d) == ground * 0.3f0, below)
end

@testset "the sky fades into the ground just below the horizon" begin
    ground = Hikari.RGBSpectrum(0.02f0)
    res = 128
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 0, 0.3)), ground_albedo = ground, resolution = res)
    data = sky.env_map.data
    z(i, j) = Hikari.equal_area_square_to_sphere(Point2f((j - 0.5f0) / res, (i - 0.5f0) / res))[3]
    fading = [data[i, j] for i in 1:res, j in 1:res if -Hikari.horizon_fade(res) < z(i, j) < 0]
    # a hard step to the ground ran along the map's diagonals as a texel staircase: a sawtooth horizon
    @test !isempty(fading)
    @test all(c -> Hikari.luminance(c) > Hikari.luminance(ground * 0.3f0), fading)
    @test all(data[i, j] == ground * 0.3f0 for i in 1:res, j in 1:res if z(i, j) < -Hikari.horizon_fade(res))
end

@testset "the horizon color extends below the ground" begin
    sky, _ = Hikari.sunsky_to_envlight(direction = normalize(Vec3f(1, 2, 8)),
        below_horizon = :horizon)
    for (x, y) in ((1, 0), (0, 1), (-1, -0.5), (0.3, -1))
        rgb_at(z) = Hikari.rgb(sky_at(sky, normalize(Vec3f(x, y, z))))
        @test rgb_at(-1f-4) ≈ rgb_at(1f-4) rtol=0.01
        near = rgb_at(-0.2f0)
        @test all(>(0), near)
        for z in (-0.5f0, -1f0)
            @test rgb_at(z) ≈ near rtol=0.01
        end
    end
end
