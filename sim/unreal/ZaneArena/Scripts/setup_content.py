"""Make the Zane Arena's four materials (Unreal's own Python, not CPython).

sim/unreal/build.py runs it headless:

    UnrealEditor-Cmd.exe ZaneArena.uproject -run=pythonscript -script=Scripts/setup_content.py

Everything else -- meshes, textures, colours -- arrives at runtime from the
simulator's scene folder; these materials are the only assets the project
needs, and they are rebuilt from this script, never edited by hand.
"""
import unreal

FOLDER = '/Game/Zane'
tools = unreal.AssetToolsHelpers.get_asset_tools()
lib = unreal.MaterialEditingLibrary
assets = unreal.EditorAssetLibrary
MP = unreal.MaterialProperty
COLOR = unreal.MaterialSamplerType.SAMPLERTYPE_COLOR
NORMAL = unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL
WHITE = unreal.load_asset('/Engine/EngineResources/WhiteSquareTexture')
FLAT = unreal.load_asset('/Engine/EngineMaterials/DefaultNormal')


def fresh(name):
    path = f'{FOLDER}/{name}'
    if assets.does_asset_exist(path):
        assets.delete_asset(path)
    return tools.create_asset(name, FOLDER, unreal.Material, unreal.MaterialFactoryNew())


def node(mat, cls, x, y, **props):
    e = lib.create_material_expression(mat, cls, x, y)
    for k, v in props.items():
        e.set_editor_property(k, v)
    return e


def scalar(mat, name, value, x, y):
    return node(mat, unreal.MaterialExpressionScalarParameter, x, y,
                parameter_name=name, default_value=value)


def vector(mat, name, rgba, x, y):
    return node(mat, unreal.MaterialExpressionVectorParameter, x, y,
                parameter_name=name, default_value=unreal.LinearColor(*rgba))


def texture(mat, name, default, sampler, x, y):
    return node(mat, unreal.MaterialExpressionTextureSampleParameter2D, x, y,
                parameter_name=name, texture=default, sampler_type=sampler)


def mul(mat, a, a_out, b, b_out, x, y):
    e = node(mat, unreal.MaterialExpressionMultiply, x, y)
    lib.connect_material_expressions(a, a_out, e, 'A')
    lib.connect_material_expressions(b, b_out, e, 'B')
    return e


def lerp(mat, x, y, alpha, alpha_out='', a=None, a_out='', b=None, b_out='',
         const_a=0.0, const_b=1.0):
    e = node(mat, unreal.MaterialExpressionLinearInterpolate, x, y,
             const_a=const_a, const_b=const_b)
    if a is not None:
        lib.connect_material_expressions(a, a_out, e, 'A')
    if b is not None:
        lib.connect_material_expressions(b, b_out, e, 'B')
    lib.connect_material_expressions(alpha, alpha_out, e, 'Alpha')
    return e


def finish(mat):
    lib.recompile_material(mat)
    assets.save_loaded_asset(mat)
    unreal.log(f'zane: made {mat.get_path_name()}')


def lit():
    """Everything solid: a colour, optionally times a texture, PBR scalars."""
    m = fresh('M_ZaneLit')
    base = vector(m, 'BaseColor', (0.5, 0.5, 0.5, 1.0), -700, -250)
    uv = node(m, unreal.MaterialExpressionTextureCoordinate, -1400, 0)
    scale = scalar(m, 'UVScale', 1.0, -1400, 120)
    tex = texture(m, 'Tex', WHITE, COLOR, -950, 0)
    lib.connect_material_expressions(mul(m, uv, '', scale, '', -1200, 40), '', tex, 'UVs')
    use = scalar(m, 'UseTex', 0.0, -950, 250)
    mixed = lerp(m, -600, 0, use, b=tex, b_out='RGB', const_a=1.0)
    lib.connect_material_property(mul(m, base, '', mixed, '', -350, -100), '', MP.MP_BASE_COLOR)
    lib.connect_material_property(scalar(m, 'Roughness', 0.5, -350, 100), '', MP.MP_ROUGHNESS)
    lib.connect_material_property(scalar(m, 'Metallic', 0.0, -350, 200), '', MP.MP_METALLIC)
    lib.connect_material_property(scalar(m, 'Specular', 0.5, -350, 300), '', MP.MP_SPECULAR)
    finish(m)


def glass():
    """The arena's glass walls."""
    m = fresh('M_ZaneGlass')
    m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
    m.set_editor_property('two_sided', True)
    m.set_editor_property('translucency_lighting_mode',
                          unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    lib.connect_material_property(vector(m, 'BaseColor', (0.8, 0.9, 1.0, 1.0), -400, -100), '',
                                  MP.MP_BASE_COLOR)
    lib.connect_material_property(scalar(m, 'Opacity', 0.12, -400, 50), '', MP.MP_OPACITY)
    lib.connect_material_property(scalar(m, 'Roughness', 0.05, -400, 150), '', MP.MP_ROUGHNESS)
    lib.connect_material_property(scalar(m, 'Metallic', 0.0, -400, 250), '', MP.MP_METALLIC)
    lib.connect_material_property(scalar(m, 'Specular', 1.0, -400, 350), '', MP.MP_SPECULAR)
    finish(m)


def sand():
    """The bed: the simulator's albedo (zone paint included), and close up
    the M-sand grains themselves -- a 20 cm tile of them (colour and relief,
    from unreal_link.grain_mosaic) that modulates the albedo about its own
    mean, so from afar it fades to the bed's colour. Vertex colour marks
    what the rover did: R pressed by a tyre (darker, smoother), G freshly
    dumped (paler), B dug."""
    m = fresh('M_ZaneSand')
    albedo = texture(m, 'Albedo', WHITE, COLOR, -1100, -400)
    wp = node(m, unreal.MaterialExpressionWorldPosition, -1900, 200)
    xy = node(m, unreal.MaterialExpressionComponentMask, -1700, 200, r=True, g=True, b=False, a=False)
    lib.connect_material_expressions(wp, '', xy, '')
    scale = scalar(m, 'DetailScale', 0.033, -1700, 350)
    detail = texture(m, 'DetailNormal', FLAT, NORMAL, -1150, 200)
    tile_uv = mul(m, xy, '', scale, '', -1450, 250)
    lib.connect_material_expressions(tile_uv, '', detail, 'UVs')
    grains = texture(m, 'DetailAlbedo', WHITE, COLOR, -1150, -150)
    lib.connect_material_expressions(tile_uv, '', grains, 'UVs')
    mean = vector(m, 'DetailMean', (1.0, 1.0, 1.0, 1.0), -1150, 0)
    ratio = node(m, unreal.MaterialExpressionDivide, -900, -150)
    lib.connect_material_expressions(grains, 'RGB', ratio, 'A')
    lib.connect_material_expressions(mean, '', ratio, 'B')
    flat = node(m, unreal.MaterialExpressionConstant3Vector, -900, 120,
                constant=unreal.LinearColor(0.0, 0.0, 1.0, 0.0))
    strength = scalar(m, 'DetailStrength', 0.8, -900, 420)
    normal = lerp(m, -600, 250, strength, a=flat, b=detail, b_out='RGB')
    lib.connect_material_property(normal, '', MP.MP_NORMAL)

    vc = node(m, unreal.MaterialExpressionVertexColor, -1100, 700)
    pressed = lerp(m, -800, 600, vc, 'R', const_a=1.0, const_b=0.84)
    dumped = lerp(m, -800, 720, vc, 'G', const_a=1.0, const_b=1.08)
    dug = lerp(m, -800, 840, vc, 'B', const_a=1.0, const_b=0.96)
    shade = mul(m, mul(m, pressed, '', dumped, '', -600, 650), '', dug, '', -450, 700)
    textured = mul(m, albedo, 'RGB', ratio, '', -500, -300)
    lib.connect_material_property(mul(m, textured, '', shade, '', -300, -300), '', MP.MP_BASE_COLOR)
    rough = lerp(m, -500, 900, vc, 'R', const_a=0.93, const_b=0.78)
    lib.connect_material_property(rough, '', MP.MP_ROUGHNESS)
    spec = node(m, unreal.MaterialExpressionConstant, -500, 1000, r=0.35)
    lib.connect_material_property(spec, '', MP.MP_SPECULAR)
    finish(m)


def grain():
    """Loose particles, each a clump of M-sand grains: every grain's colour
    from the rock's mineral palette (its UV picks the entry), times a slight
    tint per particle."""
    m = fresh('M_ZaneGrain')
    m.set_editor_property('used_with_instanced_static_meshes', True)
    palette = texture(m, 'Palette', WHITE, COLOR, -800, -100)
    tint = node(m, unreal.MaterialExpressionPerInstanceCustomData3Vector, -800, 150, data_index=0)
    lib.connect_material_property(mul(m, palette, 'RGB', tint, '', -500, 0), '', MP.MP_BASE_COLOR)
    lib.connect_material_property(scalar(m, 'Roughness', 0.82, -500, 200), '', MP.MP_ROUGHNESS)
    finish(m)


lit()
glass()
sand()
grain()
unreal.log('ZANE_SETUP_OK')
