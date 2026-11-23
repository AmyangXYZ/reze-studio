"""Front + 3/4 turntable render of a PMX, headless. Flat-ish lighting so what
you see is the model's own colour and silhouette, not a lighting rig."""
import bpy, sys, os, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, out = argv[0], argv[1]
res = int(argv[2]) if len(argv) > 2 else 640

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH', 'ARMATURE', 'MORPHS'},
                               clean_model=False, log_level='ERROR')

meshes = [o for o in bpy.data.objects if o.type == 'MESH']
lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9))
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
scene.render.film_transparent = False
scene.render.resolution_x = res
scene.render.resolution_y = int(res * 1.6)
scene.view_settings.view_transform = 'Standard'

world = bpy.data.worlds.new("W"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.13, 0.14, 0.17, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0

def add_light(name, loc, energy, size=8.0):
    d = bpy.data.lights.new(name, 'AREA'); d.energy = energy; d.size = size
    o = bpy.data.objects.new(name, d); scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o

add_light("key", (center.x + 3, center.y - 5, center.z + 3), 900)
add_light("fill", (center.x - 4, center.y - 3, center.z + 1), 350)
add_light("rim", (center.x, center.y + 5, center.z + 3), 500)

cam_d = bpy.data.cameras.new("C"); cam_d.lens = 85
cam = bpy.data.objects.new("C", cam_d); scene.collection.objects.link(cam)
scene.camera = cam

def shoot(angle_deg, target, zoom_h, tag):
    a = math.radians(angle_deg)
    # Fit `zoom_h` of world height into the frame: the sensor fits to the larger
    # render dimension, which is vertical here, so it is the sensor height that
    # sets the vertical FOV.
    half_fov = math.atan((cam_d.sensor_width * 0.5) / cam_d.lens)
    dist = (zoom_h * 0.5 * 1.12) / math.tan(half_fov)
    cam.location = (target.x + math.sin(a) * dist, target.y - math.cos(a) * dist, target.z)
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = out + tag + ".png"
    bpy.ops.render.render(write_still=True)
    print("WROTE", scene.render.filepath)

# full body, front and three-quarter
shoot(0, center, height, "_front")
shoot(35, center, height, "_34")
# head close-up -- where expression quality lives
head = Vector((center.x, center.y, lo.z + height * 0.90))
shoot(0, head, height * 0.16, "_face")
