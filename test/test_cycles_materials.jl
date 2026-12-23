# Hikari's materials against Blender 5.2.1's Cycles, as #47 checked them: the Principled BSDF input by
# input, Blender's other BSDF nodes, and mixes and sums of them. The mean colour of each sphere of
# `cycles/material_cases.jl` against Cycles' (OptiX, 4096 samples, filter glossy off; how they were
# made is in `cycles/export_scene.jl`), within a tolerance per case.
#
# Most cases agree within 0.5 % at 512 samples. The tolerance is that agreement at 64 samples and at
# 512, whichever is further off, plus 1 %, at least 1.5 %. Further off are coloured materials that
# light scatters through or off several times, transmission, subsurface, translucency, a rough
# metal: each pass takes the colour again, and the product of uplifted spectra is not the uplift of
# the RGB product (spectral vs RGB, up to 8 % in one channel). Their grey versions agree within 0.5 %.
#
# What this comparison found: every dielectric Principled rendered with a black diffuse base (-95 %)
# when the shading kernels' view of the material set had no `lookup_tables` method; a Transparent
# BSDF let light through untinted (+26 % red on a bluish one), its colour reduced to a coverage; and,
# with regularization on, a rough glass lost 3 % of the light (`test_white_furnace.jl` pins that).
# Regularization is off here, as Cycles' filter glossy is off in the references.
using Test, Hikari, Mantle, GeometryBasics
using GeometryBasics: Point2f
include(joinpath(@__DIR__, "cycles", "material_cases.jl"))

const CYCLES_REFERENCE = Dict(
    "default" =>            ((0.29463, 0.29076, 0.29076), 0.015),
    "base_red" =>           ((0.36839, 0.08958, 0.08958), 0.015),
    "rough0" =>             ((0.36729, 0.36382, 0.36382), 0.015),
    "rough1" =>             ((0.28995, 0.28971, 0.28971), 0.015),
    "diffuse_rough" =>      ((0.17979, 0.1797, 0.1797), 0.015),
    "ior_low" =>            ((0.22242, 0.22234, 0.22234), 0.015),
    "ior_high" =>           ((0.23719, 0.23708, 0.23707), 0.015),
    "alpha" =>              ((0.16685, 0.16669, 0.16669), 0.015),
    "metal" =>              ((0.36536, 0.24063, 0.08042), 0.015),
    "metal_rough" =>        ((0.40761, 0.25379, 0.09692), 0.04),
    "metal_tint" =>         ((0.44553, 0.30398, 0.11969), 0.015),
    "aniso" =>              ((0.30113, 0.29865, 0.29477), 0.015),
    "aniso_rot" =>          ((0.23738, 0.23712, 0.2368), 0.015),
    "spec0" =>              ((0.2222, 0.22209, 0.22197), 0.015),
    "spec1" =>              ((0.22898, 0.22882, 0.22869), 0.015),
    "spec_tint" =>          ((0.20713, 0.19989, 0.19973), 0.015),
    "glass" =>              ((0.13456, 0.13467, 0.13525), 0.015),
    "glass_rough" =>        ((0.15627, 0.16166, 0.17646), 0.015),
    "glass_color" =>        ((0.13099, 0.06919, 0.07235), 0.055),
    "glass_gray" =>         ((0.0892, 0.08538, 0.08334), 0.015),
    "half_transmission" =>  ((0.14287, 0.14336, 0.14467), 0.02),
    "coat" =>               ((0.05003, 0.10068, 0.22904), 0.015),
    "coat_rough" =>         ((0.04834, 0.09887, 0.22698), 0.015),
    "coat_tint" =>          ((0.18628, 0.10543, 0.04793), 0.015),
    "coat_ior" =>           ((0.09626, 0.15806, 0.29516), 0.025),
    "coat_metal" =>         ((0.5161, 0.33698, 0.14287), 0.025),
    "sheen" =>              ((0.12541, 0.27918, 0.11698), 0.025),
    "sheen_rough" =>        ((0.08039, 0.2209, 0.0789), 0.015),
    "sheen_tint" =>         ((0.07335, 0.1622, 0.05851), 0.025),
    "emission" =>           ((1.23198, 0.72835, 0.42494), 0.015),
    "thin_film" =>          ((0.15663, 0.1476, 0.13983), 0.02),
    "thin_film_metal" =>    ((0.23347, 0.22684, 0.1888), 0.02),
    "sss" =>                ((0.31039, 0.26051, 0.21398), 0.085),
    "sss_gray" =>           ((0.36824, 0.35854, 0.352), 0.02),
    "sss_aniso" =>          ((0.25976, 0.25859, 0.25909), 0.015),
    "sss_ior" =>            ((0.29103, 0.2905, 0.29704), 0.015),
    "sss_scale" =>          ((0.20591, 0.20787, 0.16565), 0.095),
    "sss_half" =>           ((0.26108, 0.1988, 0.1682), 0.045),
    "glass_spec" =>         ((0.15865, 0.15769, 0.15841), 0.015),
    "rough_spec" =>         ((0.14235, 0.14185, 0.21212), 0.015),
    "diffuse_node" =>       ((0.24889, 0.17798, 0.10809), 0.015),
    "diffuse_node_rough" => ((0.25685, 0.17435, 0.10275), 0.02),
    "glossy_node" =>        ((0.37436, 0.36646, 0.36069), 0.015),
    "glossy_node_tint" =>   ((0.30858, 0.18154, 0.08142), 0.015),
    "glass_node" =>         ((0.10044327, 0.09589446, 0.09156011), 0.02),
    "metallic_node" =>      ((0.18949, 0.17553, 0.16318), 0.015),
    "translucent_node" =>   ((0.14775, 0.08024, 0.03473), 0.05),
    "sheen_node" =>         ((0.00043, 0.00042, 0.00042), 0.02),
    "transparent_node" =>   ((0.06611, 0.08263, 0.10185), 0.02),
    "mix_diffuse_glossy" => ((0.34186, 0.16972, 0.17481), 0.015),
    "add_diffuse_sheen" =>  ((0.15496, 0.13191, 0.24683), 0.02),
    "mix_glass_diffuse" =>  ((0.14848722, 0.14840329, 0.15103259), 0.02),
    "mix_metallic_glossy" => ((0.20334, 0.15844, 0.16006), 0.015),
    "add_glossy_glossy" =>  ((0.15541, 0.11405, 0.13644), 0.015),
    "metallic_rough" =>     ((0.24415, 0.08076, 0.05761), 0.06),
    "glass_node_tint" =>    ((0.05047133, 0.06497825, 0.08007453), 0.07),
    "thin_wall_glass" =>    ((0.12624, 0.12547, 0.12541), 0.015),
    "thin_wall_glass_color" => ((0.09768, 0.02611, 0.0206), 0.075),
    "thin_wall_sss" =>      ((0.27258, 0.19578, 0.16402), 0.025),
    # Glass is the canonical Principled transmission preset. Its spectral thin-film
    # path differs from the new Cycles Principled reference by 2.23% red at 64 spp
    # and 2.10% at 512 spp; retain that measured difference plus the usual margin.
    "glass_node_film" =>    ((0.12353033, 0.13130050, 0.12998871), 0.035),
    "glass_node_film_rough" => ((0.16458708, 0.16421955, 0.16423585), 0.035),
    "metallic_node_film" => ((0.19717271, 0.20066447, 0.24872870), 0.045),
    # Strongly coloured thin-film metals differ more than plain RGB metals:
    # fitting the complex IOR and evaluating interference after RGB-to-spectrum
    # conversion does not commute with Cycles' per-RGB-channel calculation.
    # A direct 1nm integration of this substrate at normal incidence gives
    # RGB red 0.76773 versus spectral red 0.65932 (-14.1%); the rendered sphere
    # differs by 15.3%. This case records that spectral limitation explicitly.
    # The F82 interface itself has independent, tight tests in test_shader_material.
    "metallic_node_film_tint" => ((0.31183529, 0.13597366, 0.04308292), 0.17),
    "toon_diffuse" =>       ((0.34610169, 0.34632216, 0.34654118), 0.015),
    "toon_diffuse_smooth" => ((0.06453134, 0.16133001, 0.25812733), 0.015),
    "toon_glossy" =>        ((0.36588239, 0.36741225, 0.36894404), 0.02),
    "toon_glossy_smooth" => ((0.19346430, 0.19346974, 0.19347365), 0.015),
    "mix_subsurface_nodes" => ((0.23269447, 0.23269447, 0.23269447), 0.015),
    "add_subsurface_nodes" => ((0.50359048, 0.50359048, 0.50359062), 0.015),
    "subsurface_node" => ((0.29179828, 0.28876894, 0.28837572), 0.026),
    "subsurface_node_inputs" => ((0.31176228, 0.31059843, 0.31093441), 0.015),
    "subsurface_node_zero_channel" => ((0.34665405, 0.34221945, 0.35082311), 0.028),
    "mix_subsurface_diffuse" => ((0.22544353, 0.23685347, 0.2621893), 0.015),
    "sss_zero_radius_diffuse" => ((0.20486622, 0.20482743, 0.20487508), 0.015),
    "refraction_node" => ((0.12225219, 0.12226039, 0.12226633), 0.015),
    "refraction_beckmann_rough" => ((0.14029882, 0.14033358, 0.14035522), 0.015),
    "refraction_ggx_rough" => ((0.11959254, 0.1198234, 0.11996028), 0.015),
    "refraction_node_tint" => ((0.05949425, 0.09894281, 0.1225911), 0.045),
    "mix_refraction_glossy" => ((0.15345955, 0.15348487, 0.1534998), 0.015),
    "glossy_anisotropic" => ((0.21577768, 0.21577772, 0.21577768), 0.015),
    "glossy_anisotropic_negative" => ((0.2870853, 0.2870853, 0.2870853), 0.015),
    "metallic_anisotropic_rough" => ((0.18221029, 0.18221029, 0.18221036), 0.015),
    "principled_anisotropic_rough" => ((0.15090874, 0.15090874, 0.15090874), 0.015),
    "glossy_ggx" => ((0.15402619, 0.15404563, 0.15406099), 0.015),
    "glossy_beckmann_anisotropic" => ((0.34355261, 0.34362446, 0.34367045), 0.015),
    "glass_ggx" => ((0.12449886, 0.12495614, 0.12498380), 0.025),
    "glass_beckmann" => ((0.12330159, 0.12353942, 0.12405397), 0.015),
    "metallic_ggx" => ((0.11103971, 0.11104051, 0.11104309), 0.015),
    "metallic_beckmann_anisotropic" => ((0.17549248, 0.17556473, 0.17569356), 0.015),
    "glass_beckmann_film" => ((0.13129033, 0.13589387, 0.13863782), 0.03),
    "metallic_ggx_film" => ((0.10928626, 0.14351861, 0.13278424), 0.035),
    "principled_ggx_diffuse" => ((0.21951596, 0.21953132, 0.21953170), 0.015),
    "principled_ggx_metal" => ((0.22274090, 0.22281086, 0.22279365), 0.015),
    "principled_ggx_glass" => ((0.15995931, 0.16005724, 0.16008982), 0.015),
    "principled_ggx_layers" => ((0.15302282, 0.15357069, 0.15434407), 0.015),
    # From Blender 5.3.1: 5.3 corrected how rough thin glass lets light through (3.7 % less here).
    "principled_ggx_thin_wall" => ((0.14955635, 0.14955816, 0.14955927), 0.015),
    "principled_ggx_emission" => ((0.44318060, 0.44318746, 0.44319098), 0.015),
    "principled_ggx_subsurface" => ((0.26079181, 0.26118074, 0.26121715), 0.015),
    # Thin-film interference evaluated spectrally differs by 2% red from Cycles RGB.
    "principled_ggx_film_metal" => ((0.12635433, 0.16221073, 0.14470078), 0.03),
    "physical_metallic_default" => ((0.23290099, 0.21655925, 0.20191124), 0.015),
    "physical_metallic_rough" => ((0.40181067, 0.39862148, 0.39789108), 0.015),
    "physical_metallic_anisotropic" => ((0.39990510, 0.39275357, 0.39090293), 0.015),
    "physical_metallic_ggx" => ((0.07987367, 0.07991697, 0.08151329), 0.015),
    "physical_metallic_beckmann" => ((0.13169666, 0.13165798, 0.13168341), 0.015),
    "physical_metallic_film" => ((0.30142902, 0.30470268, 0.30111283), 0.015),
    # A 1nm D65 integration of this complex IOR gives 3.18% more red after
    # spectral uplift, versus independent RGB Fresnel; the sphere differs by 3.0%.
    "physical_metallic_color" => ((0.30953281, 0.20219082, 0.16571336), 0.04),
    "add_physical_glossy" => ((0.19881534, 0.20805021, 0.24664555), 0.015),
)

function render_cycles_batch(cases; samples)
    backend = Mantle.defaultbackend()
    scene = Hikari.Scene(; backend)
    for ((name, (material, _)), c) in zip(cases, CYCLES_CENTERS)
        push!(scene, cycles_sphere(c), material(Hikari))
    end
    push!(scene, cycles_ground(), Hikari.Diffuse(color = (0.5, 0.5, 0.5)))
    push!(scene, cycles_light(), Hikari.Emission(strength = CYCLES_SCENE.light.strength, two_sided = true))
    push!(scene, Hikari.AmbientLight(Hikari.RGBSpectrum(CYCLES_SCENE.world)))
    Hikari.sync!(scene)
    film = Hikari.Film(backend, Hikari.Film(Point2f(CYCLES_SCENE.res, CYCLES_SCENE.res)))
    cam = CYCLES_SCENE.camera
    camera = Hikari.PerspectiveCamera(cam.position, cam.lookat, film; up = cam.up, fov = cam.fov)
    # Cycles disables direct and indirect clamping in the reference render.
    vp = Hikari.VolPath(; samples, max_depth = CYCLES_SCENE.max_depth, regularize = false, max_component_value = Inf32)
    vp(scene, film, camera)
    img = Array(film.framebuffer)
    close(vp)
    return img
end

@testset "materials against Cycles" begin
    pixels = [cycles_sphere_pixels(k) for k in eachindex(CYCLES_CENTERS)]
    for (batch, cases) in enumerate(cycles_batches())
        @info "Cycles reference batch" batch cases = first.(cases)
        img = render_cycles_batch(cases; samples = 64)
        for (k, (name, _)) in enumerate(cases)
            reference, tolerance = CYCLES_REFERENCE[name]
            mean = cycles_mean(img, pixels[k])
            @testset "$name" begin
                for ch in 1:3
                    @test mean[ch] ≈ reference[ch] rtol = tolerance
                end
            end
        end
    end
end
