"""Geometry-quality audit of a PMX, run headless in Blender + mmd_tools.

Reports the things that actually decide whether a toon model reads as clean:
silhouette tessellation, normal continuity, degenerate/duplicate geometry,
and UV sanity -- per material, since a model is only as good as its worst part.
"""
import bpy, sys, math, bmesh
from collections import defaultdict
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx = argv[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH', 'ARMATURE', 'MORPHS'},
                               clean_model=False, log_level='ERROR')

obj = next(o for o in bpy.data.objects if o.type == 'MESH')
me = obj.data
print("=" * 92)
print(pmx.split("/")[-1])
print("=" * 92)

bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
bm.edges.ensure_lookup_table()

# ---- whole-mesh health ----
loose_v = sum(1 for v in bm.verts if not v.link_edges)
nonmanifold_e = sum(1 for e in bm.edges if not e.is_manifold)
boundary_e = sum(1 for e in bm.edges if e.is_boundary)
degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-9)
ngons = sum(1 for f in bm.faces if len(f.verts) > 4)

# duplicate verts at identical positions (a real seam vs a mistake is judged by count)
buckets = defaultdict(int)
for v in bm.verts:
    buckets[(round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))] += 1
dupe_groups = sum(1 for k, c in buckets.items() if c > 1)
dupe_verts = sum(c - 1 for c in buckets.values() if c > 1)

print(f"  verts {len(bm.verts)}  faces {len(bm.faces)}  edges {len(bm.edges)}")
print(f"  loose verts {loose_v} | non-manifold edges {nonmanifold_e} | boundary edges {boundary_e}")
print(f"  degenerate faces {degenerate} | ngons {ngons}")
print(f"  co-located vert groups {dupe_groups} ({dupe_verts} redundant) -- UV/normal seams + true doubles")

# ---- normals ----
has_custom = me.has_custom_normals if hasattr(me, "has_custom_normals") else False
sharp = sum(1 for e in me.edges if e.use_edge_sharp)
print(f"  custom split normals: {has_custom} | edges flagged sharp: {sharp}")

# Faceting proxy: share of manifold edges whose face pair meets above 40 deg
# while still shaded smooth -- those are the visible creases on a toon silhouette.
hard = 0
smooth_polys = sum(1 for p in me.polygons if p.use_smooth)
for e in bm.edges:
    if len(e.link_faces) == 2:
        a = e.calc_face_angle(0.0)
        if a > math.radians(40):
            hard += 1
print(f"  smooth-shaded polys {smooth_polys}/{len(me.polygons)} | edges with >40deg face angle: {hard}")

# ---- shape keys ----
kb = me.shape_keys.key_blocks if me.shape_keys else []
dead = []
for k in kb[1:]:
    moved = 0
    for i in range(len(me.vertices)):
        if (k.data[i].co - kb[0].data[i].co).length > 1e-6:
            moved += 1
            if moved > 0:
                break
    if moved == 0:
        dead.append(k.name)
print(f"  shape keys {len(kb)} | keys that move NOTHING: {len(dead)}")
if dead:
    print(f"     {' '.join(dead)}")

# ---- per material ----
print(f"  --- per material ---")
print(f"      {'material':<24}{'tris':>7}{'area':>9}{'edge_len_med':>14}{'tri/area':>10}{'uv_area':>9}{'seams':>7}")
by_mat = defaultdict(list)
for f in bm.faces:
    by_mat[f.material_index].append(f)
uv_layer = bm.loops.layers.uv.active
for mi, faces in sorted(by_mat.items()):
    name = me.materials[mi].name if mi < len(me.materials) and me.materials[mi] else f"<{mi}>"
    area = sum(f.calc_area() for f in faces)
    lens = sorted(e.calc_length() for f in faces for e in f.edges)
    med = lens[len(lens) // 2] if lens else 0
    uva = 0.0
    for f in faces:
        ls = f.loops
        for i in range(1, len(ls) - 1):
            a, b, c = ls[0][uv_layer].uv, ls[i][uv_layer].uv, ls[i + 1][uv_layer].uv
            uva += abs((b - a).cross(c - a)) * 0.5
    seams = sum(1 for f in faces for e in f.edges if e.seam)
    print(f"      {name[:22]:<24}{len(faces):>7}{area:>9.3f}{med:>14.4f}{len(faces)/area if area else 0:>10.0f}{uva:>9.3f}{seams:>7}")

bm.free()
