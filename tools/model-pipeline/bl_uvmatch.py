"""Does a candidate texture belong to this mesh's UVs?

Rasterise a material's UV islands into a mask, then ask how much of each
candidate image's *content* (non-transparent, non-flat pixels) sits inside that
mask. A texture authored for these UVs lights up the islands and leaves the
gutters empty; a texture from a different model scores near the background rate.
"""
import bpy, sys, os
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, texdir = argv[0], argv[1]
targets = argv[2].split(",")          # material names to test
cands = argv[3].split(",")            # candidate texture filenames
RES = 512

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, types={'MESH'}, clean_model=False, log_level='ERROR')

obj = next(o for o in bpy.data.objects if o.type == 'MESH')
me = obj.data
uvl = me.uv_layers.active.data
matnames = [m.name if m else "" for m in me.materials]


def uv_mask(matname):
    """Barycentric-free scanline fill of every triangle's UV footprint."""
    idx = matnames.index(matname)
    mask = np.zeros((RES, RES), dtype=bool)
    for p in me.polygons:
        if p.material_index != idx:
            continue
        pts = [uvl[li].uv for li in p.loop_indices]
        for i in range(1, len(pts) - 1):
            tri = [pts[0], pts[i], pts[i + 1]]
            xs = [t.x % 1.0 for t in tri]
            ys = [t.y % 1.0 for t in tri]
            x0, x1 = int(min(xs) * (RES - 1)), int(max(xs) * (RES - 1))
            y0, y1 = int(min(ys) * (RES - 1)), int(max(ys) * (RES - 1))
            if x1 - x0 > RES // 2 or y1 - y0 > RES // 2:
                continue  # island wraps the seam; skip rather than smear
            mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


def content_map(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    lum = px[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    alpha = px[:, :, 3]
    bpy.data.images.remove(img)
    # Downsample to RES by block-max of local variation, so thin strokes survive.
    fy, fx = h // RES, w // RES
    if fy < 1 or fx < 1:
        return None
    lum = lum[:fy * RES, :fx * RES].reshape(RES, fy, RES, fx)
    alpha = alpha[:fy * RES, :fx * RES].reshape(RES, fy, RES, fx)
    spread = lum.max(axis=(1, 3)) - lum.min(axis=(1, 3))
    opaque = alpha.max(axis=(1, 3)) > 0.5
    # "Content" = opaque AND locally varying (not flat background fill)
    return (spread > 0.03) & opaque


print(f"{'material':<24}{'candidate':<32}{'in-island':>11}{'in-gutter':>11}{'ratio':>9}  verdict")
print("-" * 100)
for t in targets:
    if t not in matnames:
        print(f"  {t}: NOT A MATERIAL ({matnames})")
        continue
    m = uv_mask(t)
    cover = m.mean()
    for c in cands:
        p = os.path.join(texdir, c)
        if not os.path.exists(p):
            print(f"  {t:<22}{c:<32}  missing")
            continue
        cm = content_map(p)
        if cm is None:
            print(f"  {t:<22}{c:<32}  too small")
            continue
        inside = cm[m].mean() if m.any() else 0
        outside = cm[~m].mean() if (~m).any() else 0
        ratio = inside / outside if outside > 1e-6 else float('inf')
        verdict = "MATCH" if ratio > 1.8 and inside > 0.15 else ("weak" if ratio > 1.15 else "MISMATCH")
        print(f"  {t:<22}{c:<32}{inside:>11.3f}{outside:>11.3f}{ratio:>9.2f}  {verdict}   (uv covers {cover*100:.0f}%)")
