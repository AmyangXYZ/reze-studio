"""Render the head with one texture datablock repointed, to judge a swap by eye."""
import bpy, sys, os, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, out, oldtex, newtex = argv[0], argv[1], argv[2], argv[3]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH', 'ARMATURE'},
                               clean_model=False, log_level='ERROR')

if oldtex != "-":
    hit = 0
    for img in bpy.data.images:
        if os.path.basename(bpy.path.abspath(img.filepath)).lower() == oldtex.lower():
            img.filepath = os.path.join(os.path.dirname(pmx), "textures", newtex)
            img.reload()
            hit += 1
    print("REPOINTED", oldtex, "->", newtex, "on", hit, "datablocks")

meshes = [o for o in bpy.data.objects if o.type == 'MESH']
lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector((min(lo[i], w[i]) for i in range(3)))
        hi = Vector((max(hi[i], w[i]) for i in range(3)))
center = (lo + hi) / 2
height = hi.z - lo.z

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.eevee.taa_render_samples = 16
scene.render.resolution_x = 500
scene.render.resolution_y = 640
scene.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("W"); scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.13, 0.14, 0.17, 1)

def light(loc, e):
    d = bpy.data.lights.new("L", 'AREA'); d.energy = e; d.size = 8
    o = bpy.data.objects.new("L", d); scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector((center.x, center.y, center.z + height * .4)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
light((center.x + 3, center.y - 5, center.z + 3), 900)
light((center.x - 4, center.y - 3, center.z + 1), 350)
light((center.x, center.y + 5, center.z + 3), 500)

cd = bpy.data.cameras.new("C"); cd.lens = 85
cam = bpy.data.objects.new("C", cd); scene.collection.objects.link(cam); scene.camera = cam
target = Vector((center.x, center.y, lo.z + height * 0.925))
zoom = height * 0.15
dist = (zoom * 0.5 * 1.12) / math.tan(math.atan((cd.sensor_width * 0.5) / cd.lens))
# slight 3/4 so the hair highlight band is visible rather than edge-on
a = math.radians(20)
cam.location = (target.x + math.sin(a) * dist, target.y - math.cos(a) * dist, target.z + zoom * 0.05)
cam.rotation_euler = (target - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("WROTE", out)
