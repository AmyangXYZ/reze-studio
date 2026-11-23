"""Colour the hair by how much physics drives it: red = rigid on the head bone
(cannot swing), green = fully driven by a physics chain."""
import bpy, sys, os, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, out = argv[0], argv[1]
matpat = argv[2] if len(argv) > 2 else "头发"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08,
                               types={'MESH', 'ARMATURE', 'PHYSICS'}, clean_model=False, log_level='ERROR')

obj = max((o for o in bpy.data.objects if o.type == 'MESH' and o.mmd_type == 'NONE'),
          key=lambda o: len(o.data.vertices))
me = obj.data

# Bones that carry a rigidbody are the ones that can actually swing.
phys_bones = set()
for o in bpy.data.objects:
    if o.mmd_type == 'RIGID_BODY':
        bn = o.mmd_rigid.bone
        if bn:
            phys_bones.add(bn)
head_names = {"頭", "head"}
print("physics bones:", len(phys_bones))

vg = {g.index: g.name for g in obj.vertex_groups}
score = []
for v in me.vertices:
    tot = sum(g.weight for g in v.groups) or 1.0
    dyn = sum(g.weight for g in v.groups if vg.get(g.group) in phys_bones and vg.get(g.group) not in head_names)
    score.append(min(1.0, dyn / tot))

col = me.color_attributes.new(name="physmap", type='FLOAT_COLOR', domain='POINT')
for i, s in enumerate(score):
    col.data[i].color = (1.0 - s, s, 0.12, 1.0)

# Flat emission of the vertex colour, so nothing but the weight shows.
mat = bpy.data.materials.new("PHYS")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = "physmap"
em = nt.nodes.new('ShaderNodeEmission')
outn = nt.nodes.new('ShaderNodeOutputMaterial')
nt.links.new(attr.outputs['Color'], em.inputs['Color'])
nt.links.new(em.outputs['Emission'], outn.inputs['Surface'])

names = [m.name if m else "" for m in me.materials]
keep = [i for i, n in enumerate(names) if matpat in n]
print("hair material indices:", keep, [names[i] for i in keep])
me.materials.append(mat)
pidx = len(me.materials) - 1
# Everything that is not hair is deleted, so the head does not hide the map.
bpy.context.view_layer.objects.active = obj
bpy.ops.object.mode_set(mode='OBJECT')
for p in me.polygons:
    p.select = p.material_index not in keep
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_mode(type='FACE')
bpy.ops.mesh.delete(type='FACE')
bpy.ops.object.mode_set(mode='OBJECT')
for p in me.polygons:
    p.material_index = pidx

lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for v in me.vertices:
    w = obj.matrix_world @ v.co
    lo = Vector((min(lo[i], w[i]) for i in range(3)))
    hi = Vector((max(hi[i], w[i]) for i in range(3)))
center = (lo + hi) / 2
span = max(hi.x - lo.x, hi.z - lo.z)

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 460
scene.render.resolution_y = 460
scene.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("W"); scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.08, 0.08, 0.10, 1)

cd = bpy.data.cameras.new("C"); cd.lens = 70
cam = bpy.data.objects.new("C", cd); scene.collection.objects.link(cam); scene.camera = cam
dist = (span * 0.5 * 1.2) / math.tan(math.atan((cd.sensor_width * 0.5) / cd.lens))
for tag, ang in (("front", 0), ("side", 90), ("back", 180)):
    a = math.radians(ang)
    cam.location = (center.x + math.sin(a) * dist, center.y - math.cos(a) * dist, center.z)
    cam.rotation_euler = (center - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = out + "_" + tag + ".png"
    bpy.ops.render.render(write_still=True)
    print("WROTE", scene.render.filepath)
