"""Contact sheet: the face with each named morph driven to 1.0."""
import bpy, sys, os, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, outdir, morphs = argv[0], argv[1], argv[2].split(",")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH', 'MORPHS'},
                               clean_model=False, log_level='ERROR')

obj = max((o for o in bpy.data.objects if o.type == 'MESH' and o.mmd_type == 'NONE'),
          key=lambda o: len(o.data.vertices))
me = obj.data
kbs = me.shape_keys.key_blocks

lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for c in obj.bound_box:
    w = obj.matrix_world @ Vector(c)
    lo = Vector((min(lo[i], w[i]) for i in range(3)))
    hi = Vector((max(hi[i], w[i]) for i in range(3)))
height = hi.z - lo.z
center = (lo + hi) / 2

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.eevee.taa_render_samples = 16
scene.render.resolution_x = 340
scene.render.resolution_y = 400
scene.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("W"); scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.13, 0.14, 0.17, 1)

target = Vector((center.x, center.y, lo.z + height * 0.935))

def light(loc, e):
    d = bpy.data.lights.new("L", 'AREA'); d.energy = e; d.size = 6
    o = bpy.data.objects.new("L", d); scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (target - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
light((center.x + 2.5, center.y - 4, center.z + 2.5), 700)
light((center.x - 3, center.y - 2.5, center.z + 1), 300)
light((center.x, center.y + 4, center.z + 2.5), 400)

cd = bpy.data.cameras.new("C"); cd.lens = 85
cam = bpy.data.objects.new("C", cd); scene.collection.objects.link(cam); scene.camera = cam
zoom = height * 0.135
dist = (zoom * 0.5 * 1.12) / math.tan(math.atan((cd.sensor_width * 0.5) / cd.lens))
cam.location = (target.x, target.y - dist, target.z)
cam.rotation_euler = (target - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()

os.makedirs(outdir, exist_ok=True)
for name in morphs:
    for k in kbs[1:]:
        k.value = 0.0
    tag = name
    if name != "_rest":
        k = kbs.get(name)
        if k is None:
            print("MISSING MORPH", name)
            continue
        k.value = 1.0
    safe = "".join(c if c.isalnum() or c in "_-" else "%%%02x" % ord(c) for c in tag)[:40]
    scene.render.filepath = os.path.join(outdir, safe + ".png")
    bpy.ops.render.render(write_still=True)
    print("SHOT", tag, "->", scene.render.filepath)
