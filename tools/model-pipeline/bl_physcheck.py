"""Simulate the model's physics rig and report anything that runs away.

The static validator passed a hair re-rig that exploded into flat sheets the
moment the studio loaded it: the skinning was normalised, every joint referenced
a real body, and every chain reached a kinematic anchor. None of that says the
solver is STABLE. This actually steps the sim and measures how far each dynamic
body travels from its rest position.

  blender --background --python bl_physcheck.py -- model.pmx [frames]

Exits non-zero when a body leaves a sane radius, so it can gate a build.
"""
import bpy, sys, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx = argv[0]
FRAMES = int(argv[1]) if len(argv) > 1 else 60
# Calibrated against reze's stock rig, which settles at 0.043 blender units of
# drift over 40 frames. A hair re-rig that drifted 0.62 -- a third of the model's
# height -- looked fine to a 1.0 threshold and exploded on load, so the gate sits
# just above real settling instead.
LIMIT = float(argv[2]) if len(argv) > 2 else 0.15    # blender units

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08,
                               types={'MESH', 'ARMATURE', 'PHYSICS'},
                               clean_model=False, log_level='ERROR')

root = next(o for o in bpy.data.objects if o.mmd_type == 'ROOT')
bpy.context.view_layer.objects.active = root
try:
    bpy.ops.mmd_tools.build_rig()
    print("[phys] rig built")
except Exception as e:
    print("[phys] build_rig failed:", e)

rigids = [o for o in bpy.data.objects if o.mmd_type == 'RIGID_BODY']
dynamic = [o for o in rigids if o.mmd_rigid.type != '0']
print(f"[phys] {len(rigids)} rigidbodies, {len(dynamic)} dynamic")
if not dynamic:
    print("[phys] nothing dynamic to test")
    raise SystemExit(0)

rest = {o.name: o.matrix_world.translation.copy() for o in dynamic}

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = FRAMES
if scene.rigidbody_world:
    scene.rigidbody_world.point_cache.frame_start = 1
    scene.rigidbody_world.point_cache.frame_end = FRAMES

worst = {}
for f in range(1, FRAMES + 1):
    scene.frame_set(f)
    for o in dynamic:
        d = (o.matrix_world.translation - rest[o.name]).length
        if not math.isfinite(d):
            d = float("inf")
        if d > worst.get(o.name, 0.0):
            worst[o.name] = d

bad = sorted(((n, d) for n, d in worst.items() if d > LIMIT), key=lambda x: -x[1])
ok = [d for d in worst.values() if d <= LIMIT]
print(f"[phys] simulated {FRAMES} frames at rest pose (gravity only)")
drifts = sorted(worst.values())
print(f"[phys] drift p50 {drifts[len(drifts)//2]:.4f}  p90 {drifts[int(len(drifts)*0.9)]:.4f}  max {drifts[-1]:.4f} blender units (limit {LIMIT})")
if bad:
    print(f"[phys] {len(bad)} RUNAWAY bodies (drift > {LIMIT}):")
    for n, d in bad[:15]:
        print(f"        {n:<28} drift {d if math.isfinite(d) else float('inf'):.3f}")
    print("[phys] FAIL -- this rig will explode on load")
    raise SystemExit(1)
print("[phys] OK -- no runaway bodies")
