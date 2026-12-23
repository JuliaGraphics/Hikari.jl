# Ported from Blender Cycles v5.2.1: intern/cycles/kernel/closure/bsdf.h, bsdf_sheen.h,
# bsdf_oren_nayar.h, copyright 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0;
# and bsdf_microfacet.h, adapted by Cycles from Open Shading Language, copyright 2009-2010 Sony
# Pictures Imageworks Inc., et al. All Rights Reserved, copyright 2011-2022 Blender Foundation,
# SPDX-License-Identifier: BSD-3-Clause. Modified: rewritten in Julia, spectral. See
# LICENSES/Apache-2.0.txt and LICENSES/BSD-3-Clause.txt.

# ============================================================================
# ShaderMaterial: a material that is a shader graph
# ============================================================================

"""
    ShaderMaterial(shader)

What Hikari renders Blender's BSDFs with (`surface_material`): a shader graph, as Blender's
Material Output takes one, of BSDF nodes combined by mixes and sums, with node textures and `bump`
at any of their inputs. The graph's values are compiled to one program, and its BSDF nodes are the
material's type (`bsdf_nodes`). Cycles BSDF kernels use bounded local
storage (`bsdf_kernel_nodes`), shared across node combinations and orderings.
pbrt component and layered estimators use their graph adapters.
A shader with transparency holds a second
program, of its transparency alone (`transparency_graph`), which is all an alpha test runs.

On the device it also names its BSDF program (`closure_program`): its BSDF nodes read
`inputs` floats gathered by the values kernel. Constant graphs skip that pass. A single
pbrt node with elementary arithmetic or texture reads runs both programs in one small
kernel; more involved graphs retain separate values and BSDF kernels so changes to
their value-node families leave the BSDF kernel unchanged.
"""
struct ShaderMaterial{ProgT, AlphaT, Nodes} <: Material
    program::ProgT
    alpha::AlphaT
    closures::Int32
    inputs::Int32
    capacity_hint::UInt8
end

ShaderMaterial(shader::ShaderNode) = ShaderMaterial(ShaderGraph(shader))

function ShaderMaterial(graph::ShaderGraph)
    alpha = has_transparency(graph) ? transparency_graph(graph) : nothing
    return ShaderMaterial{ShaderGraph, typeof(alpha), bsdf_nodes(graph)}(graph, alpha, Int32(0), Int32(0), 0x00)
end

"""
    bind_mesh(mesh, material) -> (mesh, material)

The mesh and material to push for the surface material `material` on `mesh`: for a shader that
reads mesh attributes, the mesh in triangles and the shader with the attributes of its corners;
otherwise both as they are. `push!(scene, mesh, material)` does this; call it yourself, on
`surface_material(material)`, to update a material in a slot.
"""
bind_mesh(mesh::GeometryBasics.Mesh, material::Material) = (mesh, material)
function bind_mesh(mesh::GeometryBasics.Mesh, mi::MediumInterface)
    bound_mesh, material = bind_mesh(mesh, mi.material)
    return (
        bound_mesh, MediumInterface(
            material; inside = mi.inside, outside = mi.outside, emission = mi.emission,
            shadows = mi.shadows
        ),
    )
end
function bind_mesh(mesh::GeometryBasics.Mesh, mat::ShaderMaterial{ShaderGraph})
    isempty(_attribute_cores(mat.program)) && return (mesh, mat)
    triangles = GeometryBasics.mesh(GeometryBasics.expand_faceviews(mesh); facetype = GLTriangleFace)
    return (triangles, ShaderMaterial(bind_attributes(mat.program, triangles)))
end

# Both programs are placed with one `Places`, so the images and attributes the transparency reads
# are stored once.
function to_device_material(dhv, mat::ShaderMaterial{ShaderGraph, A, M}) where {A, M}
    placed = Places()
    store_lookup_tables!(dhv)
    c = compiled(mat.program)
    program = device_shader_program(mat.program, c, last(stored_program!(dhv, c, placed)))
    alpha = shader_program(dhv, mat.alpha, placed)
    closures, inputs = closure_program(c)
    return ShaderMaterial{typeof(program), typeof(alpha), M}(
        program, alpha, Int32(last(stored!(dhv, closures))),
        Int32(inputs), UInt8(closure_capacity_hint(first(closures)))
    )
end

"""
    update_item(dhv, old::ShaderMaterial, new::ShaderMaterial)

A stored shader material updated to a new graph: each program where `old`'s is, with the images
and attributes it reads where that one's are (`updated_program!`). The set takes no array and
keeps its layout, so the scene keeps its recorded plans.

A graph of other node families, other BSDF nodes or another transparency is another material
type, compiled into other kernels: `new` itself, which `Raycore.store!` gives a slot of its type.
"""
function Raycore.update_item(
        dhv::Raycore.MultiTypeSet, old::ShaderMaterial{P, A, M},
        new::ShaderMaterial{ShaderGraph, AG, M}
    ) where {P <: Union{ShaderProgram, FusedShaderProgram}, A, AG, M}
    # Both compiled, and so checked, before anything is placed: compiling stores nothing.
    program, alpha = compiled(new.program), compiled(new.alpha)
    (compiles_over(old.program, program) && compiles_over(old.alpha, alpha)) || return new
    typeof(device_shader_program(new.program, program, old.program.idx)) === P || return new
    placed = Places()
    closures, inputs = closure_program(program)
    return ShaderMaterial{P, A, M}(
        updated_program!(dhv, old.program, program, placed),
        updated_program!(dhv, old.alpha, alpha, placed),
        updated_closures!(dhv, old.closures, closures), Int32(inputs),
        UInt8(closure_capacity_hint(first(closures)))
    )
end

"""The shader inputs and closure programs a render plan must account for."""
function shader_input_layout(materials::Raycore.MultiTypeSet)
    width = 0
    programs = zeros(Int32, length(materials.data_order))
    values_required = fill(false, length(materials.data_order))
    capacity_masks = zeros(UInt8, length(materials.data_order))
    for (slot, T) in enumerate(materials.data_order)
        T <: ShaderMaterial{<:ShaderProgram} || continue
        programs[slot] = Int32(length(programs))
        vacant = get(materials.vacant, T, nothing)
        for (index, m) in enumerate(materials.data_vectors[T])
            push!(programs, m.closures)
            width = max(width, Int(m.inputs))
            values_required[slot] |= m.inputs > 0
            if vacant === nothing || !(index in vacant)
                capacity_masks[slot] |= 0x01 << (capacity_bin(m.capacity_hint) - 1)
            end
        end
    end
    return (; width, programs, values_required, capacity_masks)
end

"""The most floats any stored shader's BSDF nodes read of computed values."""
shader_inputs_width(materials::Raycore.MultiTypeSet) = shader_input_layout(materials).width

"""The slot of the set `dhv` that holds the closure programs, which every shader's are of one type."""
closure_slot(dhv::Raycore.MultiTypeSet) = findfirst(AT -> eltype(AT) === NodeInstr{NodeFeature.CLOSURES}, dhv.texture_order)

"""The closure program `instructions` in place of the one at index `idx`, by the rule programs are placed by."""
function updated_closures!(dhv::Raycore.MultiTypeSet, idx::Int32, instructions)
    place = (closure_slot(dhv), Int(idx))
    return Int32(last(holds(dhv, place, instructions) ? copied_program!(dhv, place, instructions) : stored!(dhv, instructions)))
end

Raycore.update_item(::Raycore.MultiTypeSet, ::ShaderMaterial{<:Union{ShaderProgram, FusedShaderProgram}}, new::ShaderMaterial{ShaderGraph}) = new

"""The node families of the programs the shading of a material of device type `T` runs, its colour's and its transparency's."""
program_families(::Type) = ()
program_families(::Type{ShaderMaterial{ShaderProgram{F}, A, M}}) where {F, A, M} = (F, alpha_families(ShaderMaterial{ShaderProgram{F}, A, M})...)
program_families(::Type{ShaderMaterial{FusedShaderProgram{F}, A, M}}) where {F, A, M} =
    (F, alpha_families(ShaderMaterial{FusedShaderProgram{F}, A, M})...)

"""The node families of the transparency program of a material of device type `T`: none but a shader's with one."""
alpha_families(::Type) = ()
alpha_families(::Type{<:ShaderMaterial{P, ShaderProgram{F}}}) where {P, F} = (F,)

function compiled(g::ShaderGraph)
    c = compile_shader(g.closures)
    return length(g.closures) == 1 ? canonical_node_program(first(g.closures).data, c) : c
end
canonical_node_program(data, c) = c
compiled(::Nothing) = nothing

"""Whether the compiled program `c` can replace the stored program `old`: of `old`'s node families."""
compiles_over(::ShaderProgram{F}, ::CompiledProgram{F}) where {F} = true
compiles_over(::FusedShaderProgram{F}, ::CompiledProgram{F}) where {F} = true
compiles_over(::Nothing, ::Nothing) = true
compiles_over(old, c) = false

updated_program!(dhv::Raycore.MultiTypeSet, old::ShaderProgram{F}, c::CompiledProgram{F}, placed::Places) where {F} =
    ShaderProgram(c, last(updated_program!(dhv, (program_slot(dhv, old), Int(old.idx)), c, placed)))
updated_program!(dhv::Raycore.MultiTypeSet, old::FusedShaderProgram{F}, c::CompiledProgram{F}, placed::Places) where {F} =
    FusedShaderProgram(c, last(updated_program!(dhv, (program_slot(dhv, old), Int(old.idx)), c, placed)))
updated_program!(::Raycore.MultiTypeSet, ::Nothing, ::Nothing, ::Places) = nothing

@propagate_inbounds function shader_context(work, camera, samples_per_pixel::Int32, bump = nothing)
    return shader_context(work, camera, samples_per_pixel, bump, Val(true))
end
@propagate_inbounds function shader_context(work, camera, samples_per_pixel::Int32, bump, ::Val{Camera}) where {Camera}
    dpdx, dpdy = approximate_dp_dxy(work.pi, work.n, camera, samples_per_pixel)
    dudx, dudy, dvdx, dvdy = compute_uv_derivatives(work.dpdu, work.dpdv, dpdx, dpdy)
    tfc = TextureFilterContext(work.uv, dudx, dudy, dvdx, dvdy, work.face_idx, work.bary, work.pi, work.ns)
    tangent_sign = dot(cross(work.ns, work.dpdus), work.dpdv) < 0.0f0 ? -1.0f0 : 1.0f0
    p_camera, window = Camera ? camera_coordinates(camera, work.pi) : (Vec3f(0), Point2f(0))
    return ShaderContext(tfc, work.wo, dpdx, dpdy, work.dpdus, work.n, tangent_sign, p_camera, window, bump)
end

"""
    material_bxdf(mat, table, textures, work, camera, samples_per_pixel, lambda, regularize)

The BSDF of `mat` at the hit `work`: `get_bxdf` with the hit's texture filter context and shading
frame, and for a shader the lobes its BSDF nodes produce there from what its program computes.
"""
@propagate_inbounds function material_bxdf(
        mat, table, textures, work, camera, samples_per_pixel::Int32,
        lambda::Wavelengths, regularize::Bool
    )
    tfc = compute_texture_filter_context(work, camera, samples_per_pixel)
    return get_bxdf(mat, table, textures, tfc, lambda, regularize, work.wo, work.ns, work.dpdus)
end

@propagate_inbounds material_bxdf(
    mi::MediumInterface, table, textures, work, camera, samples_per_pixel::Int32,
    lambda::Wavelengths, regularize::Bool
) =
    material_bxdf(mi.material, table, textures, work, camera, samples_per_pixel, lambda, regularize)

@propagate_inbounds function material_bxdf(
        mat::ShaderMaterial{P, T, M}, table, textures, work, camera,
        samples_per_pixel::Int32, lambda::Wavelengths,
        regularize::Bool, bump = nothing
    ) where {P, T, M <: Tuple}
    sc = program_context(mat.program, work, camera, samples_per_pixel, bump)
    return shader_bsdf(M, shader_programs(textures, mat.program)[mat.program.idx], textures, sc, regularize, table, lambda)
end
@inline program_context(program, work, camera, samples_per_pixel, bump) = shader_context(work, camera, samples_per_pixel, bump)
@inline program_context(::FusedShaderProgram{F}, work, camera, samples_per_pixel, bump) where {F} =
    shader_context(work, camera, samples_per_pixel, bump, Val(F & NodeFeature.VECTOR != 0))
@inline material_bxdf(
    mat, table, textures, work, camera, samples_per_pixel::Int32, lambda::Wavelengths,
    regularize::Bool, bump
) =
    material_bxdf(mat, table, textures, work, camera, samples_per_pixel, lambda, regularize)

"""
    add_emission!(pixel_L, bsdf, work)

Add what the surface at `work` emits towards the path. Only a shader emits this way: the other
emitters are area lights, which the emitter kernel handles.
"""
@inline add_emission!(pixel_L, bsdf, work) = nothing
"""Whether a hit on a material can add what it emits (`add_emission!`): a shader with an Emission node."""
emits(mat::Material) = emits(typeof(mat))
emits(::Type{<:Material}) = false
emits(::Type{<:MediumInterface{M}}) where {M} = emits(M)
emits(::Type{<:ShaderMaterial{P, T, M}}) where {P, T, M} = emits(M)
@inline _uplift(table, c::Vec3f, lambda) = uplift_rgb(table, RGBSpectrum(c[1], c[2], c[3]), lambda)
"""A positive colour that is not a reflectance, such as a mean free path, lifted by its shape and scaled back."""
@inline function _uplift_unbounded(table, c::Vec3f, lambda)
    m = _max(c)
    m > 0.0f0 || return SpectralRadiance(0.0f0)
    return _uplift(table, c / m, lambda) * m
end

"""OpenPBR's dispersion: the Cauchy IOR at `lambda` nm through the d line's `ior` and the Abbe number."""
@inline function _dispersed_ior(ior::Float32, inv_abbe::Float32, lambda::Float32)
    inside = ior < 1.0f0
    n = inside ? 1.0f0 / ior : ior
    fac = 1.0f0 / (1.0f0 / 0.4861f0^2 - 1.0f0 / 0.6563f0^2)
    B = (n - 1.0f0) * inv_abbe * fac
    A = n - B / 0.5876f0^2
    n = A + B / (lambda * 1.0f-3)^2
    return inside ? 1.0f0 / n : n
end

# ── Alpha and guides ────────────────────────────────────────────────────────

@propagate_inbounds surface_transparency(mat::ShaderMaterial{P, <:ShaderProgram}, textures, tfc::TextureFilterContext) where {P} =
    alpha_program_transparency(mat, textures, tfc, tfc.n, false)
@propagate_inbounds shadow_transparency(mat::ShaderMaterial{P, <:ShaderProgram}, textures, tfc::TextureFilterContext, wo::Vec3f) where {P} =
    alpha_program_transparency(mat, textures, tfc, wo, true)

@propagate_inbounds function alpha_program_transparency(
        mat::ShaderMaterial{P, A, M}, textures, tfc::TextureFilterContext, wo::Vec3f, shadow::Bool
    ) where {P, A <: ShaderProgram, M}
    sc = ShaderContext(tfc, wo, Vec3f(0), Vec3f(0), Vec3f(0), tfc.n, 1.0f0, Vec3f(0), Point2f(0))
    t = program_transparency(shader_programs(textures, mat.alpha)[mat.alpha.idx], textures, sc, Val(has_pane(M)), shadow)
    return clamp.(t, 0.0f0, 1.0f0)
end

"""Whether shadow rays pass `material`, as `push!` stores it, straight through its glass (`clear_pane`)."""
clear_pane(::Material) = false
clear_pane(material::ShaderMaterial{ShaderGraph}) = any(clear_pane, material.program.closures)

@propagate_inbounds function guide_material(mat::ShaderMaterial{P, A, M}, materials, tfc, ::Val{D}) where {P, A, M <: Tuple, D}
    sc = ShaderContext(tfc, tfc.n, Vec3f(0), Vec3f(0), Vec3f(0), tfc.n, 1.0f0, Vec3f(0), Point2f(0))
    a, _ = shader_guides(M, shader_programs(materials, mat.program)[mat.program.idx], materials, sc, Val(D))
    return guide_rgb(RGBSpectrum(a[1], a[2], a[3]))
end
@inline shader_guide(w::Weighted, depth) = w.sample_weight > 0.0f0 ? guide_albedo(w.lobe, w.weight) : Vec3f(0)

# Native parameter readers carry their value stack in each term. Freeze it
# before constructing those readers, so the mutable evaluation stack cannot
# escape into a GPU heap allocation.
@noinline function shader_guides(::Type{M}, prog, textures, sc, depth) where {M <: Tuple}
    s, i = run_values(prog, textures, sc)
    terms, _, _ = node_lobes(M, SVector(s), prog, i, sc, LobeSetup(lookup_tables(textures), false))
    albedo = reduce(+, map(w -> shader_guide(w, depth), terms); init = Vec3f(0))
    normal = reduce(+, map(shader_guide_normal, terms); init = Vec3f(0))
    return albedo, normal
end
