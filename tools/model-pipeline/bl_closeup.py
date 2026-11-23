"""Close-up of one material, optionally wireframed, to judge tessellation."""
import bpy, sys, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, out, matname = argv[0], argv[1], argv[2]
wire = len(argv) > 3 and argv[3] == "wire"
angle = float(argv[4]) if len(argv) > 4 else 25.0

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH'}, clean_model=False, log_level='ERROR')

obj = next(o for o in bpy.data.objects if o.type == 'MESH')
me = obj.data
names = [m.name if m else "" for m in me.materials]
mi = names.index(matname)

lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for p in me.polygons:
    if p.material_index != mi:
        continue
    for v in p.vertices:
        w = obj.matrix_world @ me.vertices[v].co
        lo = Vector((min(lo[i], w[i]) for i in range(3)))
        hi = Vector((max(hi[i], w[i]) for i in range(3)))
center = (lo + hi) / 2
span = max(hi.x - lo.x, hi.z - lo.z)
print("MAT %s bbox span %.3f center %s" % (matname, span, tuple(round(c, 2) for c in center)))

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.eevee.taa_render_samples = 24
scene.render.resolution_x = 620
scene.render.resolution_y = 620
scene.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("W"); scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.12, 0.13, 0.16, 1)

if wire:
    m = obj.modifiers.new("wf", 'WIREFRAME')
    m.thickness = 0.0016
    m.use_replace = False
    m.material_offset = len(me.materials)
    wm = bpy.data.materials.new("WIRE")
    wm.use_nodes = True
    bsdf = wm.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.05, 0.9, 0.35, 1)
    bsdf.inputs["Emission Color"].default_value = (0.05, 0.9, 0.35, 1)
    bsdf.inputs["Emission Strength"].default_value = 1.2
    me.materials.append(wm)

def light(loc, e):
    d = bpy.data.lights.new("L", 'AREA'); d.energy = e; d.size = 4
    o = bpy.data.objects.new("L", d); scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (center - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
light((center.x + 2, center.y - 3, center.z + 2), 400)
light((center.x - 2, center.y - 2, center.z + 1), 180)
light((center.x, center.y + 3, center.z + 2), 260)

cd = bpy.data.cameras.new("C"); cd.lens = 80
cam = bpy.data.objects.new("C", cd); scene.collection.objects.link(cam); scene.camera = cam
dist = (span * 0.5 * 1.25) / math.tan(math.atan((cd.sensor_width * 0.5) / cd.lens))
a = math.radians(angle)
cam.location = (center.x + math.sin(a) * dist, center.y - math.cos(a) * dist, center.z)
cam.rotation_euler = (center - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("WROTE", out)
