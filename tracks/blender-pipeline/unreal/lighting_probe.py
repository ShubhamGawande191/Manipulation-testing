"""UE 5.5 Python commandlet smoke test in a blank disposable project. No saves or renders."""

import unreal as u

actors = u.get_editor_subsystem(u.EditorActorSubsystem)
spawn = actors.spawn_actor_from_class
sun = spawn(u.DirectionalLight, u.Vector(0, 0, 200))
sun.light_component.set_mobility(u.ComponentMobility.MOVABLE)
sun.light_component.set_editor_property("light_source_angle", 0.53)
cube = u.load_asset("/Engine/BasicShapes/Cube")
for z in range(20, 90, 7):
    slat = spawn(u.StaticMeshActor, u.Vector(53, 70, z))
    slat.static_mesh_component.set_static_mesh(cube)
    slat.set_actor_scale3d(u.Vector(0.035, 0.7, 0.003))
decal = spawn(u.DecalActor, u.Vector(20, 0, 1))
mat = u.AssetToolsHelpers.get_asset_tools().create_asset(
    "Residue", "/Game", u.Material, u.MaterialFactoryNew()
)
mat.set_editor_property("material_domain", u.MaterialDomain.MD_DEFERRED_DECAL)
mat.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
lib = u.MaterialEditingLibrary
for prop, val in [(u.MaterialProperty.MP_ROUGHNESS, 0.9), (u.MaterialProperty.MP_OPACITY, 0.25)]:
    node = lib.create_material_expression(mat, u.MaterialExpressionConstant)
    node.set_editor_property("r", val)
    assert lib.connect_material_property(node, "", prop)
decal.decal.set_decal_material(mat)
u.log("HOME_CHECK_OK")
