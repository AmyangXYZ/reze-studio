"""Rebuild reze.pmx: repair morphs, bake the anti-clip morph, retessellate the
blouse, and wire up the toon/sphere maps the materials already ask for.

Every stage prints what it actually changed -- a stage that silently does
nothing is the failure mode worth catching here, since the model looks the same
either way until you render it.
"""
import bpy, sys, os, math
from mathutils import Vector, kdtree

argv = sys.argv[sys.argv.index("--") + 1:]
SRC, DST = argv[0], argv[1]
STAGES = set(argv[2].split(",")) if len(argv) > 2 else {"all"}
def on(s): return "all" in STAGES or s in STAGES

TEXDIR = os.path.join(os.path.dirname(SRC), "textures")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mmd_tools")
bpy.ops.mmd_tools.import_model(filepath=SRC, scale=0.08,
                               types={'MESH', 'ARMATURE', 'PHYSICS', 'MORPHS', 'DISPLAY'},
                               clean_model=False, log_level='ERROR')

# Rigidbodies import as mesh objects too, so pick the real model mesh:
# mmd_type NONE and by far the most vertices.
obj = max((o for o in bpy.data.objects if o.type == 'MESH' and o.mmd_type == 'NONE'),
          key=lambda o: len(o.data.vertices))
me = obj.data
root = next(o for o in bpy.data.objects if o.mmd_type == 'ROOT')
kbs = me.shape_keys.key_blocks
basis = kbs[0]
N = len(me.vertices)
print(f"[load] {N} verts, {len(kbs)} shape keys, {len(me.materials)} materials")


# ---------------------------------------------------------------- morph utils
def deltas(name):
    """Sparse {vertex: Vector} offset of a shape key from the basis."""
    k = kbs.get(name)
    if k is None:
        return None
    out = {}
    for i in range(N):
        d = k.data[i].co - basis.data[i].co
        if d.length_squared > 1e-12:
            out[i] = d.copy()
    return out


def write_key(name, d):
    """Set a shape key to basis + d, creating nothing (the key must exist)."""
    k = kbs.get(name)
    if k is None:
        return 0
    for i in range(N):
        k.data[i].co = basis.data[i].co
    for i, v in d.items():
        k.data[i].co = basis.data[i].co + v
    return len(d)


def measure_asymmetry():
    """Mirroring the BASIS should be a no-op. Whatever it moves is the mesh's own
    left/right asymmetry, and it contaminates every mirrored shape key by the
    same amount -- so measure it once and subtract it back out."""
    bpy.context.view_layer.objects.active = obj
    tmp = obj.shape_key_add(name="___asym", from_mix=False)
    obj.active_shape_key_index = list(me.shape_keys.key_blocks).index(tmp)
    bpy.ops.object.shape_key_mirror(use_topology=False)
    A = {}
    for i in range(N):
        d = tmp.data[i].co - basis.data[i].co
        if d.length_squared > 1e-12:
            A[i] = d.copy()
    obj.shape_key_remove(tmp)
    mag = sorted(v.length for v in A.values())
    print(f"[mirror] mesh asymmetry: {len(A)}/{N} verts move when the basis is mirrored "
          f"(median {mag[len(mag)//2]:.5f}, max {mag[-1]:.5f} blender units)" if A else
          "[mirror] mesh is perfectly symmetric")
    return A


ASYM = {}


def mirror_into(src, dst):
    """Copy src's shape into dst, flip it across X, then remove the asymmetry
    baseline so only the real mirrored expression survives."""
    ks, kd_ = kbs.get(src), kbs.get(dst)
    if ks is None or kd_ is None:
        print(f"[morphs] skip mirror {src}->{dst}: key missing")
        return 0
    sd = deltas(src) or {}
    if not sd:
        print(f"[morphs] skip mirror {src}->{dst}: source empty")
        return 0
    # Anything smaller than a tenth of the source's median motion is noise.
    smag = sorted(v.length for v in sd.values())
    floor = max(smag[len(smag) // 2] * 0.1, 1e-5)

    bpy.context.view_layer.objects.active = obj
    for i in range(N):
        kd_.data[i].co = ks.data[i].co
    obj.active_shape_key_index = list(kbs).index(kd_)
    bpy.ops.object.shape_key_mirror(use_topology=False)

    kept = 0
    for i in range(N):
        d = kd_.data[i].co - basis.data[i].co - ASYM.get(i, Vector((0, 0, 0)))
        if d.length >= floor:
            kd_.data[i].co = basis.data[i].co + d
            kept += 1
        else:
            kd_.data[i].co = basis.data[i].co
    print(f"[morphs] mirrored {src} -> {dst}: {kept} offsets (source had {len(sd)})")
    return kept


# ------------------------------------------------------- stage: repair morphs
if on("morphs"):
    ASYM = measure_asymmetry()

    # Halves that exist only on one side: mirror the live one onto the dead one.
    MIRROR_PAIRS = [("ｷﾘｯ_R", "ｷﾘｯ_L"), ("下_R", "下_L"), ("びっくり_L", "びっくり_R"),
                    ("Pupil_R_L", "Pupil_R_R"), ("Pupil_Up_R", "Pupil_Up_L"),
                    ("Pupil_Odorok2_R", "Pupil_Odorok2_L"), ("Eye_Rotate_L", "Eye_Rotate_R")]
    for src, dst in MIRROR_PAIRS:
        mirror_into(src, dst)

    # Whole-face morphs rebuilt by summing their live left/right halves.
    COMBOS = [
        ("まばたき", ["ウィンク２", "ウィンク２右"]),       # neutral blink -- the most-keyed morph in any VMD
        ("笑い", ["ウィンク", "ウィンク右"]),               # smiling eyes closed
        ("じと目", ["じと目_L", "じと目_R"]),
        ("ｷﾘｯ", ["ｷﾘｯ_R", "ｷﾘｯ_L"]),
        ("真面目", ["真面目_L", "真面目_R"]),
        ("困る", ["困る_L", "困る_R"]),
        ("にこり", ["にこり_L", "にこり_R"]),
        ("上", ["上_L", "上_R"]),
        ("下", ["下_R", "下_L"]),
        ("びっくり", ["びっくり_L", "びっくり_R"]),
        # 眉頭左/眉頭右 are deliberately NOT rebuilt from 困る_L/困る_R: those two
        # halves carry 45 and 1695 offsets, so 困る_R is plainly a whole-face
        # shape rather than one eyebrow, and reusing it would move the mouth.
    ]
    # `い` has no left/right halves to sum and no mirror partner -- it is simply
    # absent. It is also the single most-keyed track in the bundled lip-sync VMD
    # (542 keys, peak 0.80), so leaving it dead is the most visible hole in the
    # model. A vowel shape is a jaw/width trade: `え` is the same mouth opened
    # further and narrower, so scale its offsets per axis -- wider in X, much
    # less jaw drop in Z. Blender is Z-up here, so Z is the jaw axis.
    #                target  source  (sx,  sy,   sz)
    DERIVE = [("い", "え", (1.35, 0.70, 0.40))]
    for target, src, (sx, sy, sz) in DERIVE:
        d = deltas(src)
        if not d:
            print(f"[morphs] skip derive {target}: source {src} is empty")
            continue
        scaled = {i: Vector((v.x * sx, v.y * sy, v.z * sz)) for i, v in d.items()}
        n = write_key(target, scaled)
        print(f"[morphs] derived {target} from {src} "
              f"(x*{sx} y*{sy} z*{sz}) -> {n} offsets")

    for target, parts in COMBOS:
        acc = {}
        ok = True
        for p in parts:
            d = deltas(p)
            if not d:
                print(f"[morphs] skip {target}: part {p} is empty")
                ok = False
                break
            for i, v in d.items():
                acc[i] = acc.get(i, Vector((0, 0, 0))) + v
        if ok:
            n = write_key(target, acc)
            print(f"[morphs] rebuilt {target} = {' + '.join(parts)} -> {n} offsets")


# --------------------------------------------------- stage: bake the anti-clip
if on("bake"):
    W = float(os.environ.get("BAKE_W", "0.6"))
    d = deltas("抗穿模")
    if not d:
        print("[bake] 抗穿模 has no offsets -- nothing baked")
    else:
        # Shape keys store absolute positions. Shifting the basis by W*offset and
        # every OTHER key by the same amount keeps their relative shapes intact;
        # 抗穿模 itself is left alone, so weight 1 still reaches its original
        # extreme while weight 0 now sits at W.
        for k in kbs:
            if k.name == "抗穿模":
                continue
            for i, v in d.items():
                k.data[i].co = k.data[i].co + v * W
        # The rest pose the mesh actually renders at is the basis, so move the
        # underlying vertices too.
        for i, v in d.items():
            me.vertices[i].co = me.vertices[i].co + v * W
        print(f"[bake] baked 抗穿模 at {W} into the base mesh ({len(d)} verts moved); "
              f"morph still reaches full strength at weight 1")


# ------------------------------------------------------ stage: blouse topology
if on("blouse"):
    MAT = "GT Bow Button Blouse"
    names = [m.name if m else "" for m in me.materials]
    if MAT not in names:
        print(f"[blouse] material {MAT} not found")
    else:
        mi = names.index(MAT)
        before = sum(1 for p in me.polygons if p.material_index == mi)
        oldN = len(me.vertices)
        # Guard the assumption below: if a morph already moved blouse vertices,
        # pinning the new ones to the basis would be wrong.
        blouse_verts = {v for p in me.polygons if p.material_index == mi for v in p.vertices}
        touched = [k.name for k in kbs[1:]
                   if any((k.data[i].co - basis.data[i].co).length_squared > 1e-12
                          for i in blouse_verts)]
        if touched:
            print(f"[blouse] NOTE: morphs already deform the blouse: {touched}")
        bpy.context.view_layer.objects.active = obj
        # Subdividing while a MORPH is the active shape key makes Blender place
        # the new vertices in that morph's space and interpolate every other key
        # around it -- which silently gave all 108 morphs ~1720 bogus offsets.
        # Topology edits belong on the Basis, with nothing else mixed in.
        obj.active_shape_key_index = 0
        obj.show_only_shape_key = False
        for k in kbs[1:]:
            k.value = 0.0
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        for p in me.polygons:
            if p.material_index == mi:
                p.select = True
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='FACE')
        # smoothness=1 pulls new midpoints onto the implied smooth surface, which
        # is what rounds the hem and armhole silhouette rather than just adding
        # co-planar triangles.
        bpy.ops.mesh.subdivide(number_cuts=1, smoothness=float(os.environ.get("BLOUSE_SMOOTH", "1.0")))
        # Subdividing alone made the bust look blotchy, and it was not AO, not the
        # fabric pass, not the sphere map and not the split normals -- it is the
        # blouse's own surface. The original 1264 big flat triangles hid how
        # irregular the vertex positions are; at 5056 the shading interpolates
        # across that irregularity and reads as grey smudges. Relax the surface so
        # the extra density describes a smooth garment instead of the noise.
        bpy.ops.mesh.vertices_smooth(factor=float(os.environ.get("BLOUSE_RELAX", "0.25")),
                                     repeat=int(os.environ.get("BLOUSE_RELAX_N", "1")))
        bpy.ops.object.mode_set(mode='OBJECT')
        after = sum(1 for p in me.polygons if p.material_index == mi)

        # `smoothness` displaces the new midpoints off the flat interpolation,
        # but only in the layer being edited -- every other shape key keeps the
        # un-smoothed midpoint, which reads on export as a real morph offset on
        # each new vertex. That handed all 108 morphs ~1720 bogus offsets and
        # made the blouse twitch on every expression. Nothing in this model
        # morphs the blouse, so pin the new vertices to the basis in every key.
        # Pin EVERY blouse vertex, not just the new ones. The relax pass moves
        # existing vertices too, and it moves them in the active layer (Basis)
        # only -- which handed all 108 morphs ~845 offsets on vertices no morph
        # should touch. The `touched` guard above already established that
        # nothing morphs this material.
        newN = len(me.vertices)
        pin = {v for p_ in me.polygons if p_.material_index == mi for v in p_.vertices}
        pin.update(range(oldN, newN))
        moved = 0
        for k in kbs[1:]:
            for i in pin:
                if (k.data[i].co - basis.data[i].co).length_squared > 1e-12:
                    k.data[i].co = basis.data[i].co
                    moved += 1
        # This mesh ships CUSTOM SPLIT NORMALS, authored for the original low-poly
        # cage. Subdividing leaves Blender interpolating those authored normals
        # across vertices that did not exist when they were written, and the
        # result is soft shading blotches over the bust that look like stains on
        # the white fabric -- they survived turning AO off, turning the fabric
        # blotch down, and dropping smoothness to 0, because none of those were
        # the cause. Recompute clean smooth normals for THIS material's loops
        # only, leaving the authored normals on the face and hair untouched.
        corner = [tuple(n.vector) for n in me.corner_normals]
        fixed = 0
        for p_ in me.polygons:
            if p_.material_index != mi:
                continue
            for li in p_.loop_indices:
                corner[li] = tuple(me.vertices[me.loops[li].vertex_index].normal)
                fixed += 1
        me.normals_split_custom_set(corner)
        print(f"[blouse] rebuilt {fixed} corner normals on {MAT} "
              f"(subdivision had invalidated the authored split normals)")

        print(f"[blouse] subdivided {MAT}: {before} -> {after} faces, "
              f"{oldN} -> {newN} verts; re-pinned {moved} spurious morph offsets "
              f"across {len(kbs)-1} keys")


# ------------------------------------------------------------ stage: materials
if on("materials"):
    from bl_ext.blender_org.mmd_tools.core.material import FnMaterial

    def local(p):
        return os.path.join(TEXDIR, p)

    # toon index -> the ramp the material meant, now resolved inside this model
    HAIR_TOON = os.environ.get("HAIR_TOON", "toon3.png")
    TOON = {"头发": HAIR_TOON, "头发.001": HAIR_TOON, "cloth01": "toon2.png"}
    # sphere maps: every one of these materials already declares additive sphere
    # blending; they just had no image, so the request did nothing.
    HAIR_SPH = os.environ.get("HAIR_SPH", "hair_spa.png")
    SPHERE = {"头发": HAIR_SPH, "头发.001": HAIR_SPH,
              "Leather": "mc1.png", "Rubber": "mc1.png",
              "cloth01": "mc3.png", "cloth01.001": "mc3.png",
              "GT Bow Button Blouse": "mc3.png"}

    for mat in me.materials:
        if mat is None:
            continue
        mm = mat.mmd_material
        fn = FnMaterial(mat)
        n = mat.name
        if n in TOON and os.path.exists(local(TOON[n])):
            mm.is_shared_toon_texture = False
            mm.toon_texture = local(TOON[n])
            fn.update_toon_texture()
            print(f"[materials] {n}: toon -> textures/{TOON[n]}")
        if n in SPHERE and os.path.exists(local(SPHERE[n])):
            fn.create_sphere_texture(local(SPHERE[n]), obj)
            if mm.sphere_texture_type == '0':
                mm.sphere_texture_type = '2'
            fn.update_sphere_texture_type(obj)
            print(f"[materials] {n}: sphere -> textures/{SPHERE[n]} (mode {mm.sphere_texture_type})")


# ------------------------------------------------------------------- stage: AO
if on("ao"):
    import numpy as np

    # Where the depth actually comes from in the reference models: their clothing
    # maps carry baked occlusion, so folds and layer boundaries read as form even
    # under flat light. Reze's carry almost none -- 2.png is 54 unique colours
    # over 99.5% flat pixels. Bake the occlusion this mesh implies and multiply it
    # into the diffuse.
    #
    # Skin, face and eyes are deliberately excluded: anime faces are flat by
    # design and AO would just draw creases around the nose and eye sockets.
    # cloth01.png is excluded for the same reason -- it is shared with `skin`,
    # which owns 7128 of its 7804 triangles.
    # Hair is excluded on purpose. Hair cards sit inside a dense self-occluding
    # mass, so the bake there is genuinely near-black (mean 0.02) -- correct, and
    # useless: it would flatten the hair to a silhouette. The references get their
    # hair depth from painted strand shading, not occlusion.
    AO_STRENGTH = {
        "材質1": 0.45,                     # shorts, the largest garment
        # The blouse gets NO AO. It is a thin white shell lying on the body, so
        # nearly all its occlusion is body contact, and even an 11% darkening
        # reads as grey stains on white fabric rather than as form. Its depth
        # comes from the poplin weave and the sphere map instead.
        "Leather": 0.45, "Rubber": 0.45,   # shoes
        "siwa": 0.40, "bozi": 0.35,
    }
    # AO alone barely touches the shorts and blouse (3.6% / 7.1% of texels are
    # occluded at all) because they are mostly convex outer surfaces. What those
    # maps actually lack is surface: 2.png carries 54 unique colours over 99.5%
    # flat pixels, against 8116 colours at 53.9% flat for the reference's 衣服.png.
    # So each garment also gets woven fabric structure and low-frequency tonal
    # drift, which is the difference between "a colour" and "a material".
    #   (weave_px, weave_amp, twill, grain_amp, blotch_amp, blotch_px)
    #
    # grain_amp is 0 everywhere on purpose. Per-pixel noise is nearly invisible
    # at these texel densities and it is catastrophic for PNG: with grain on,
    # 2.png went 224KB -> 3.6MB and iRon 384KB -> 3.7MB, which this app pays for
    # over the network on every load. Periodic weave and smooth tonal drift buy
    # the same "this is cloth" read and still compress.
    FABRIC = {
        # blotch_amp is deliberately tiny on the pale fabrics. A +-5% low-frequency
        # drift is invisible on black denim but reads as grey stains on a white
        # blouse -- that is what smudged the bust, not the AO bake (whose map is
        # almost entirely white there).
        "材質1":                 (6.0, 0.070, True,  0.0, 0.060, 220),   # denim twill
        "GT Bow Button Blouse": (5.0, 0.035, False, 0.0, 0.008, 180),   # cotton poplin
        "Leather":              (0.0, 0.000, False, 0.0, 0.060, 150),
        "Rubber":               (0.0, 0.000, False, 0.0, 0.045, 150),
        "siwa":                 (7.0, 0.050, False, 0.0, 0.045, 200),
        "bozi":                 (7.0, 0.040, False, 0.0, 0.055, 200),
    }
    # Oversized for what they cover: 2.png is 4096x2048 for a garment whose UVs
    # use a small corner of it, and the reference dresses an entire outfit off a
    # single 2048x2048. Halving both is invisible and pays for the rewrite.
    DOWNSCALE = {"2.png": 2, "iRon0129_4505.png": 2}
    AO_RES = int(os.environ.get("AO_RES", "2048"))
    AO_FLOOR = float(os.environ.get("AO_FLOOR", "0.35"))
    AO_BLUR = int(os.environ.get("AO_BLUR", "6"))

    def _boxblur(a, r):
        """Separable moving average via cumulative sums -- no scipy in Blender."""
        if r < 1:
            return a
        for axis in (0, 1):
            n = a.shape[axis]
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r, r)
            b = np.pad(a, pad, mode="wrap")
            c = np.cumsum(b, axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            hi = np.take(c, np.arange(2 * r, 2 * r + n), axis=axis)
            a = (hi - lo) / (2 * r)
        return a

    def fabric_factor(w, h, params, seed):
        """A multiplicative detail field centred on 1.0: weave + grain + drift."""
        weave_px, weave_amp, twill, grain_amp, blotch_amp, blotch_px = params
        rng = np.random.default_rng(seed)
        f = np.ones((h, w), dtype=np.float32)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)

        if weave_amp > 0 and weave_px > 0:
            if twill:
                # Denim reads as a diagonal twill line, not a square grid.
                f *= 1.0 + weave_amp * np.sin((x + y) * (2 * np.pi / weave_px))
                f *= 1.0 + weave_amp * 0.4 * np.sin((x - y) * (2 * np.pi / (weave_px * 2.7)))
            else:
                f *= 1.0 + weave_amp * (np.sin(x * (2 * np.pi / weave_px)) *
                                        np.sin(y * (2 * np.pi / weave_px)))
        if grain_amp > 0:
            g = rng.random((h, w)).astype(np.float32) - 0.5
            f *= 1.0 + grain_amp * 2.0 * _boxblur(g, 1)

        if blotch_amp > 0:
            gh = max(2, h // blotch_px)
            gw = max(2, w // blotch_px)
            small = rng.random((gh, gw)).astype(np.float32) - 0.5
            up = np.repeat(np.repeat(small, h // gh + 1, 0), w // gw + 1, 1)[:h, :w]
            f *= 1.0 + blotch_amp * 2.0 * _boxblur(up, max(2, blotch_px // 2))
        return f

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    # Low sample counts show up directly as blotching on the garments, because
    # their occlusion is a smooth gradient the noise sits on top of.
    scene.cycles.samples = int(os.environ.get("AO_SAMPLES", "256"))
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = False

    # Cycles bakes every material on the object into that material's ACTIVE image
    # node, so each one needs a target -- including the materials whose result
    # gets thrown away.
    groups = {}          # diffuse image name -> AO image
    node_of = {}
    for mat in me.materials:
        if mat is None or not mat.use_nodes:
            continue
        # mmd_tools names the diffuse node "mmd_base_tex"; sphere and toon live
        # in their own nodes, and matching by type alone would grab those.
        base = mat.node_tree.nodes.get("mmd_base_tex")
        fn_img = base.image if base and base.image else None
        key = fn_img.name if fn_img else "__none__"
        if key not in groups:
            im = bpy.data.images.new(f"AO_{key}", AO_RES, AO_RES, float_buffer=False)
            # Bake ONTO white with use_clear off: texels outside every UV island
            # then stay 1.0 (no occlusion) instead of baking to black, so they
            # need no guessing later and cannot bleed dark under filtering.
            im.generated_color = (1.0, 1.0, 1.0, 1.0)
            groups[key] = im
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = groups[key]
        node.select = True
        mat.node_tree.nodes.active = node
        node_of[mat.name] = (node, key, fn_img)

    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    print(f"[ao] baking ambient occlusion at {AO_RES}px, {scene.cycles.samples} samples, "
          f"{len(groups)} texture groups ...")
    bpy.ops.object.bake(type='AO', margin=16, use_clear=False)
    print("[ao] bake complete")

    outdir = os.path.join(os.path.dirname(DST), "textures")
    os.makedirs(outdir, exist_ok=True)

    def as_array(img):
        w, h = img.size
        return np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4), w, h

    done = {}
    for mat in me.materials:
        if mat is None or mat.name not in node_of:
            continue
        s = AO_STRENGTH.get(mat.name)
        fab = FABRIC.get(mat.name)
        node, key, diff = node_of[mat.name]
        if (not s and not fab) or diff is None:
            continue
        if key in done:
            continue
        D, dw, dh = as_array(diff)
        out = D.copy()
        note = []

        if s:
            A, aw, ah = as_array(groups[key])
            ch = A[:, :, 0]
            # Garments here are thin shells lying directly on the body, so almost
            # all of their occlusion is body contact -- soft shading under the
            # bust, which is exactly the form the reference maps carry. Raw, it
            # arrives as high-frequency blotches that read as stains rather than
            # shading, so blur it into the smooth gradient it is meant to be.
            # Islands were baked with a 16px margin, so a blur this size stays
            # inside them and cannot drag the background in.
            if AO_BLUR > 0:
                ch = _boxblur(ch, AO_BLUR)
            if os.environ.get("AO_DEBUG"):
                dbg = bpy.data.images.new(f"dbg_{key}", aw, ah, alpha=True)
                rgba = np.dstack([ch, ch, ch, np.ones_like(ch)])
                dbg.pixels = rgba.ravel().tolist()
                dbg.filepath_raw = os.path.join(outdir, f"DEBUG_ao_{mat.name}.png")
                dbg.file_format = 'PNG'
                dbg.save()
                print(f"[ao] wrote DEBUG_ao_{mat.name}.png")
            yi = (np.arange(dh) * ah // dh).clip(0, ah - 1)
            xi = (np.arange(dw) * aw // dw).clip(0, aw - 1)
            ao = ch[yi][:, xi]
            # Floor the occlusion: a fully enclosed texel bakes to 0, and letting
            # that through paints solid black where cloth tucks under cloth.
            occ = AO_FLOOR + (1.0 - AO_FLOOR) * ao
            out[:, :, :3] *= ((1.0 - s) + s * occ)[:, :, None]
            shaded = ao < 0.995
            note.append(f"AO {s:.2f} on {shaded.mean()*100:.0f}% of texels")

        if fab:
            f = fabric_factor(dw, dh, fab, seed=abs(hash(mat.name)) % (2**31))
            # Applied as an offset, not a multiply. The shorts are near-black, and
            # scaling black by 0.95..1.05 is still black -- the first pass moved
            # 2.png from 54 unique colours to 62. Offsetting by (f-1) * (colour +
            # FLOOR) gives dark cloth a real weave while bright cloth still scales
            # proportionally, which is how a black denim reads as denim at all.
            FLOOR = 0.10
            out[:, :, :3] += (f - 1.0)[:, :, None] * (out[:, :, :3] + FLOOR)
            note.append(f"fabric +-{(f.max()-f.min())/2*100:.1f}%")

        np.clip(out, 0.0, 1.0, out)

        src_name = os.path.basename(diff.filepath_raw or diff.name)
        f = DOWNSCALE.get(src_name)
        if f and dw % f == 0 and dh % f == 0:
            out = out.reshape(dh // f, f, dw // f, f, 4).mean(axis=(1, 3))
            dw, dh = dw // f, dh // f
            note.append(f"downscaled /{f} -> {dw}x{dh}")

        stem = os.path.splitext(os.path.basename(diff.filepath_raw or diff.name))[0]
        newname = f"{stem}_d.png"
        newpath = os.path.join(outdir, newname)
        ni = bpy.data.images.new(newname, dw, dh, alpha=True)
        ni.pixels = out.ravel().tolist()
        ni.filepath_raw = newpath
        ni.file_format = 'PNG'
        ni.save()
        done[key] = newpath
        # Unique colours is the number the audit compared against the references,
        # so report the same one -- it is the whole point of this stage.
        before = len(np.unique((D[:, :, :3] * 63).astype(np.uint8).reshape(-1, 3), axis=0))
        after = len(np.unique((out[:, :, :3] * 63).astype(np.uint8).reshape(-1, 3), axis=0))
        print(f"[ao] {mat.name:<22} {os.path.basename(diff.name):<26} -> {newname}"
              f"  [{', '.join(note)}]  colours {before} -> {after}")

    # Repoint every material that shared a rewritten texture, then drop the
    # scratch bake nodes so they cannot confuse the exporter.
    for mat in me.materials:
        if mat is None or mat.name not in node_of:
            continue
        node, key, diff = node_of[mat.name]
        mat.node_tree.nodes.remove(node)
        if key in done and diff is not None:
            diff.filepath = done[key]
            diff.filepath_raw = done[key]
            diff.reload()
            print(f"[ao] {mat.name}: diffuse -> textures/{os.path.basename(done[key])}")

    scene.render.engine = 'BLENDER_EEVEE'




# ---------------------------------------------------------------- stage: hair
if on("hair"):
    import math as _m
    from bl_ext.blender_org.mmd_tools.core.rigid_body import FnRigidBody
    from bl_ext.blender_org.mmd_tools.core.model import Model as MMDModel
    from mathutils import Euler

    # reze's bob is rigid: 55.8% of its hair vertices are weighted straight to 頭
    # and only four thin strands (yb_/e_/zb_/cefa) carry rigidbodies, which is why
    # only those strands move. 塞尔凯特 runs 80.7% physics-driven -- rigid at the
    # scalp cap, everything below swinging. This builds the missing chains.
    #
    # Every parameter below is copied from reze's OWN working chains rather than
    # invented, so the new hair swings like the strands that already work:
    # capsule r=0.15, damping 0.999, mass falling down the chain, group 9,
    # root joint locked to the 頭 body, ±0.17 rad per link after that.
    NSECT = int(os.environ.get("HAIR_SECTORS", "10"))
    ANCHOR_PCT = float(os.environ.get("HAIR_ANCHOR", "0.55"))   # keep top 55% of height rigid
    SEG_LEN = float(os.environ.get("HAIR_SEG", "0.042"))         # BLENDER units per bone
    MAX_SEG = int(os.environ.get("HAIR_MAXSEG", "4"))
    MIN_VERTS = 25

    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    scale = obj.matrix_world.to_scale()[0]      # pmx -> blender (0.08)

    hair_idx = [i for i, mt in enumerate(me.materials) if mt and "头发" in mt.name]
    hair_verts = sorted({v for p in me.polygons if p.material_index in hair_idx for v in p.vertices})
    print(f"[hair] {len(hair_verts)} hair vertices across materials "
          f"{[me.materials[i].name for i in hair_idx]}")

    # Bones that already carry a rigidbody = already swinging.
    phys_bone_names = set()
    for o in bpy.data.objects:
        if o.mmd_type == 'RIGID_BODY' and o.mmd_rigid.bone:
            phys_bone_names.add(o.mmd_rigid.bone)
    phys_bone_names.discard("頭")

    gname = {g.index: g.name for g in obj.vertex_groups}

    def dyn_frac(vi):
        # mmd_tools keeps bookkeeping in ordinary vertex groups -- mmd_edge_scale
        # and mmd_vertex_order carry real weights and are NOT bones. Counting them
        # in the total pushed every hair vertex under the threshold, so the stage
        # classified all 4361 as rigid and would have stripped the four strands
        # that already work.
        v = me.vertices[vi]
        real = [g for g in v.groups if not (gname.get(g.group) or "").startswith("mmd_")]
        tot = sum(g.weight for g in real)
        if tot <= 0:
            return 0.0
        return sum(g.weight for g in real if gname.get(g.group) in phys_bone_names) / tot

    cand = [v for v in hair_verts if dyn_frac(v) < 0.5]
    print(f"[hair] {len(cand)} rigid (re-riggable), {len(hair_verts)-len(cand)} already physics-driven")

    zs = sorted(me.vertices[v].co.z for v in cand)
    top, bot = zs[-1], zs[0]
    anchor_z = bot + (top - bot) * ANCHOR_PCT
    xs = [me.vertices[v].co.x for v in cand]
    ys = [me.vertices[v].co.y for v in cand]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    print(f"[hair] hair spans z {bot:.3f}..{top:.3f}; anchoring rigid above z={anchor_z:.3f}")

    # Sector by azimuth around the head axis: a bob swings as lobes, and this is
    # the segmentation that gives each lobe its own chain without needing to
    # identify individual strands in a welded shell.
    sectors = {}
    for v in cand:
        co = me.vertices[v].co
        if co.z >= anchor_z:
            continue
        a = _m.atan2(co.x - cx, co.y - cy)
        s = int((a + _m.pi) / (2 * _m.pi) * NSECT) % NSECT
        sectors.setdefault(s, []).append(v)
    sectors = {k: v for k, v in sectors.items() if len(v) >= MIN_VERTS}
    print(f"[hair] {len(sectors)} sectors with >={MIN_VERTS} verts: "
          f"{ {k: len(v) for k, v in sorted(sectors.items())} }")

    # ---- build bone chains ----
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    head_eb = eb.get("頭")
    chains = {}
    for s, verts in sorted(sectors.items()):
        co = [me.vertices[v].co for v in verts]
        zlo = min(c.z for c in co)
        length = anchor_z - zlo
        nseg = max(1, min(MAX_SEG, int(round(length / SEG_LEN))))
        # Follow the lobe: at each level take the centroid of the verts near it,
        # so the chain sits inside the hair instead of on a straight vertical.
        levels = []
        for k in range(nseg + 1):
            z = anchor_z - length * k / nseg
            band = [c for c in co if abs(c.z - z) < max(length / nseg, 1e-4)]
            if not band:
                band = co
            levels.append(Vector((sum(c.x for c in band) / len(band),
                                  sum(c.y for c in band) / len(band), z)))
        names = []
        parent = head_eb
        for k in range(nseg):
            b = eb.new(f"hf_{s}_{k}")
            b.head = levels[k]
            b.tail = levels[k + 1]
            b.parent = parent
            b.use_connect = False
            b.use_deform = True
            parent = b
            names.append(b.name)
        chains[s] = names
    bpy.ops.object.mode_set(mode='OBJECT')
    total_new = sum(len(v) for v in chains.values())
    print(f"[hair] created {total_new} bones in {len(chains)} chains: "
          f"{ {k: len(v) for k, v in sorted(chains.items())} }")

    # ---- weight the mesh onto them ----
    for s, names in chains.items():
        for n in names:
            if n not in obj.vertex_groups:
                obj.vertex_groups.new(name=n)
    head_vg = obj.vertex_groups.get("頭")

    pb = arm.pose.bones
    bone_z = {n: arm.data.bones[n].head_local.z for names in chains.values() for n in names}

    reweighted = 0
    for s, verts in sectors.items():
        names = chains[s]
        zt = [bone_z[n] for n in names]
        for v in verts:
            z = me.vertices[v].co.z
            # Which segment does this vertex fall in, and how far through it?
            i = 0
            while i < len(names) - 1 and z < zt[i + 1]:
                i += 1
            if i < len(names) - 1:
                span = zt[i] - zt[i + 1]
                t = 0.0 if span <= 0 else min(1.0, max(0.0, (zt[i] - z) / span))
                w = {names[i]: 1.0 - t, names[i + 1]: t}
            else:
                w = {names[i]: 1.0}
            # Blend back to the head across the band just under the anchor, so the
            # scalp does not show a hard seam where physics takes over.
            band = (anchor_z - z) / max(1e-6, SEG_LEN * 1.2)
            hw = max(0.0, 1.0 - band)
            if hw > 0:
                w = {k: val * (1.0 - hw) for k, val in w.items()}
            # Strip every previous influence on this vertex, then write the new set.
            for g in list(me.vertices[v].groups):
                obj.vertex_groups[g.group].remove([v])
            for n, val in w.items():
                if val > 1e-4:
                    obj.vertex_groups[n].add([v], val, 'REPLACE')
            if hw > 1e-4 and head_vg:
                head_vg.add([v], hw, 'REPLACE')
            reweighted += 1
    print(f"[hair] reweighted {reweighted} vertices onto the new chains")

    # ---- rigidbodies + joints ----
    mmd = MMDModel(root)
    rigid_grp = mmd.rigidGroupObject()
    joint_grp = mmd.jointGroupObject()
    ctx = bpy.context

    head_rb = None
    for o in bpy.data.objects:
        if o.mmd_type == 'RIGID_BODY' and o.mmd_rigid.bone == "頭":
            head_rb = o
            break
    print(f"[hair] anchor rigidbody: {head_rb.name if head_rb else 'NONE'}")

    made_rb, made_j = 0, 0
    for s, names in sorted(chains.items()):
        prev = head_rb
        for k, n in enumerate(names):
            bone = arm.data.bones[n]
            centre = (bone.head_local + bone.tail_local) / 2
            length = (bone.tail_local - bone.head_local).length
            # Capsule oriented along the bone; mmd_rigid.size is (radius, height, -)
            # in PMX units, and the object lives in Blender units.
            d = (bone.tail_local - bone.head_local).normalized()
            rot = d.to_track_quat('Y', 'Z').to_euler('YXZ')
            rb = FnRigidBody.new_rigid_body_object(ctx, rigid_grp)
            FnRigidBody.setup_rigid_body_object(
                rb, shape_type=2,                       # capsule, as the existing chains use
                location=arm.matrix_world @ centre,
                rotation=rot,
                size=Vector((0.15, max(0.05, length / scale), 0.0)),
                dynamics_type=1,                        # physics-driven
                collision_group_number=9,
                collision_group_mask=[i not in (9,) for i in range(16)],
                name=n, name_e=n, bone=n,
                friction=0.0, mass=max(0.5, 8.0 * (0.7 ** k)),
                angular_damping=0.999, linear_damping=0.999, bounce=0.0)
            made_rb += 1

            if prev is not None:
                j = FnRigidBody.new_joint_object(ctx, joint_grp, mmd.armature().scale[0])
                # Root link is locked so the chain hangs off the skull; every link
                # below gets the same +-0.17 rad the working strands use.
                lim = 0.0 if k == 0 else 0.17
                FnRigidBody.setup_joint_object(
                    j, location=arm.matrix_world @ bone.head_local, rotation=Euler((0, 0, 0), 'YXZ'),
                    rigid_a=prev, rigid_b=rb,
                    maximum_location=Vector((0, 0, 0)), minimum_location=Vector((0, 0, 0)),
                    maximum_rotation=Euler((lim, lim, lim), 'YXZ'),
                    minimum_rotation=Euler((-lim, -lim, -lim), 'YXZ'),
                    spring_angular=Vector((0, 0, 0)), spring_linear=Vector((0, 0, 0)),
                    name=n, name_e=n)
                made_j += 1
            prev = rb
    print(f"[hair] added {made_rb} rigidbodies and {made_j} joints")


# ---------------------------------------------------------------- stage: export
bpy.ops.object.select_all(action='DESELECT')
root.select_set(True)
bpy.context.view_layer.objects.active = root
os.makedirs(os.path.dirname(DST), exist_ok=True)
bpy.ops.mmd_tools.export_pmx(filepath=DST, scale=12.5, copy_textures_mode="SKIP_EXISTING",
                             normal_handling="PRESERVE_ALL_NORMALS", sort_vertices="NONE",
                             sort_materials=False, log_level='ERROR')
print("EXPORTED", DST)
