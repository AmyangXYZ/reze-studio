# -*- coding: utf-8 -*-
"""makima-qipao's legs below the thigh: lingguang's lace socks (`袜子`) and shoes
(`鞋子`) off, 沉醉旖旎's black stockings and heels on, in 沉醉旖旎's own leg shape.

    python3 tools/zzz2pmx/qipaolegs.py <in.pmx> <out.pmx>

The first attempt (makimaqipao.legs) carried every donor vertex onto lingguang's
skeleton bone by bone (`graftmaterial.transforms`). The two skeletons stand differently:
lingguang's feet are posed in taller heels -- ankle at y 2.05, toe 1.9 below and in
front of it -- where 沉醉旖旎's ankle is at 1.37 with a toe 1.5 away. Fitted bone to
bone, the shin was squashed to 0.91 of its length and the foot stretched 1.38 times
along a steeper line, so the heel came out long and tipped, and each vertex weighted
between two bones was dragged between two different similarities: the knee and ankle
sheared. The legs arrived neither hers nor the donor's.

Here the legs are not fitted to the skeleton; the skeleton is fitted to the legs.
Each leg is one similarity (uniform scale = the ratio of the hip heights, one rotation
of about 3 degrees) taking the donor leg's cross-section where lingguang's thigh skin
ends onto that rim, and the donor ankle onto hers in plan; the foot is only translated
and scaled, so the heels keep 沉醉旖旎's shape and stand flat on the floor. Then
lingguang's knee, ankle, toe and IK bones move to where the donor's land, and the leg
rigid bodies and the qipao's leg colliders follow. Over the last stretch below the
join the stocking is drawn onto lingguang's own thigh surface and weights, its top
edge laid on her skin's rim, and sewn there. Her garter (the part of `袜子` above the
rim on her right thigh) stays, and so does everything of hers above the socks: her
hips and thighs keep their geometry and materials.
"""
import os
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headswap
import holefill
from pmx import PMX
from pmxw import write_pmx
from surface import Mesh

LEGS = 'public/models/【深空之眼】幽月·塞勒涅-沉醉旖旎_by_Chiyuri_6dbfe0ca0200e0a1f88bbcd4d159cd48 (2)/沉醉旖旎.pmx'
FOOT = r'足首|つま先|ひざD'
FOOT_BONES = ('足首', '足首D', 'つま先', '足先EX')
BAND = 1.6            # how far below the join the stocking is drawn onto her thigh
GARTER_Y = 11.65      # 袜子 pieces wholly above this are her garter, kept
LEG_R = (0.045, 0.035)
PREFIX = 'chenzui_'
THIGH = ('皮肤', 'skin_legs')


def _faces(m, T):
    """Faces rebuilt from {material: tris}; materials with none dropped."""
    mats, out = [], []
    for x in m.materials:
        t = np.asarray(T.get(x['name'], np.zeros((0, 3))), int).reshape(-1, 3)
        if not len(t):
            continue
        x['fcount'] = len(t) * 3
        mats.append(x)
        out.append(t)
    m.materials = mats
    m.faces = np.concatenate(out).ravel().tolist()


def _components(V, T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = holefill.weld(V)
    W = w[T]
    n = w.max() + 1
    g = coo_matrix((np.ones(W.size), (W.ravel(), np.roll(W, 1, 1).ravel())), shape=(n, n))
    return connected_components(g, directed=False)[1][W[:, 0]]


def _weights(v):
    ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
    return [(int(b), float(w)) for b, w in zip(v[5], ws) if w > 0 and b >= 0]


def _rot_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _centre(V, T, y, side):
    import dressgen
    P = dressgen.surface_points(V, T, 0.02)
    P = P[(np.abs(P[:, 1] - y) < 0.02) & (P[:, 0] * side > 0.05)]
    return (P.min(0) + P.max(0)) / 2


def legs(m, base, hips=False):
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    # her thigh and hip skin: `皮肤` as lingguang has it (qipaosimple), `skin_legs` as
    # makimaqipao renames it. It is not touched: the stockings are sewn to its rim.
    thigh = next(k for k in THIGH if k in sl)
    if 'stockings' in sl:
        raise SystemExit('already has stockings')
    B = {b['name']: i for i, b in enumerate(m.bones)}
    old_leg = np.concatenate([sl['袜子'], sl[thigh]])
    # her thighs' bottom rims, where the stockings will meet them
    rims = {}
    for L in holefill.boundary_loops(V, sl[thigh]):
        c = V[L].mean(0)
        if c[1] < 12.0:
            s = 1 if c[0] > 0 else -1
            if s not in rims or c[1] < V[rims[s]].mean(0)[1]:
                rims[s] = list(L)
    waist = None
    if hips:
        # her whole lower body goes: the pantyhose comes up to where her hip skin met
        # her torso's (`皮肤1` overlaps it there, closed) and stops on that line
        waist = list(max(holefill.boundary_loops(V, sl[thigh]), key=lambda L: V[L][:, 1].mean()))
        print(f'  her hips, garter, socks and shoes off; waist at y {V[waist][:, 1].min():.2f}-{V[waist][:, 1].max():.2f}')
    # the garter stays; the socks and shoes go
    T = sl['袜子']
    lab = _components(V, T)
    high = {c: V[T[lab == c]][:, :, 1].min() > GARTER_Y for c in np.unique(lab)}
    keep = np.array([high[c] for c in lab], bool)
    if hips:
        sl[thigh] = np.zeros((0, 3), int)
        sl['袜子'] = np.zeros((0, 3), int)
    else:
        sl['袜子'] = T[keep]
        print(f'  socks and shoes off, {int(keep.sum())} triangles of garter kept')
    sl['鞋子'] = np.zeros((0, 3), int)

    d = PMX(LEGS)
    headswap.hatsplit(d, 'cloth01', 'shoes_cloth', on=FOOT, hair=r'^$^')
    headswap.hatsplit(d, 'metal', 'shoes_metal', on=FOOT, hair=r'^$^')
    DV0 = np.array([v[0] for v in d.vertices])
    dsl = holefill.slices(d)
    DB = {b['name']: i for i, b in enumerate(d.bones)}
    dn = [b['name'] for b in d.bones]
    fb = {s_ + f for s_ in '左右' for f in FOOT_BONES}
    foot = np.array([sum(w for b, w in _weights(v) if b < len(dn) and dn[b] in fb) for v in d.vertices])
    dpos = lambda n: np.array(d.bones[DB[n]]['pos'])
    mpos = lambda n: np.array(m.bones[B[n]]['pos'])

    DV = DV0.copy()
    rotN = np.tile(np.eye(3), (len(DV0), 1, 1))
    maps = {}
    for side, sname in ((1, '左'), (-1, '右')):
        s = mpos(sname + '足')[1] / dpos(sname + '足')[1]
        join_l = V[rims[side]].mean(0)
        join_d = _centre(DV0, dsl['stocking'], join_l[1] / s, side)
        ank_d = dpos(sname + '足首')
        ank_l = mpos(sname + '足首').copy()
        ank_l[1] = s * ank_d[1]
        R = _rot_between(ank_d - join_d, ank_l - join_l)
        A = lambda p, R=R, s=s, jd=join_d, jl=join_l: jl + s * (np.asarray(p) - jd) @ R.T
        ank_new = A(ank_d)
        F = lambda p, s=s, ad=ank_d, an=ank_new: an + s * (np.asarray(p) - ad)
        sel = DV0[:, 0] * side > 0
        f = foot[sel][:, None]
        DV[sel] = (1 - f) * A(DV0[sel]) + f * F(DV0[sel])
        rotN[sel] = R
        # heels flat on the floor
        shoe = np.unique(np.concatenate([dsl['shoes_cloth'], dsl['shoes_metal']]))
        shoe = shoe[sel[shoe]]
        dy = -DV[shoe, 1].min()
        DV[sel, 1] += dy * foot[sel]
        Fy = lambda p, F=F, dy=dy: F(p) + [0, dy, 0]
        maps[side] = (A, Fy, s, join_l, R)
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        print(f'  {sname}: scale {s:.4f}, turned {ang:.2f} deg, heels lifted {dy:+.3f} to the floor, '
              f'ankle {np.round(ank_new, 3)} (was {np.round(mpos(sname + "足首"), 3)})')
    st = np.unique(dsl['stocking'])
    y0 = min(maps[s_][3][1] for s_ in (1, -1))
    if hips:
        # the pelvis as one piece, not two legs: each leg's own similarity would pull the
        # two halves across each other at the middle. The legs' below the band, this
        # one above it.
        s = np.mean([maps[s_][2] for s_ in (1, -1)])
        cd = (dpos('左足') + dpos('右足')) / 2
        cl = (mpos('左足') + mpos('右足')) / 2
        Hp = cl + s * (DV0[st] - cd)
        t = np.clip((Hp[:, 1] - (y0 - BAND)) / BAND, 0, 1)
        h = (t * t * (3 - 2 * t))[:, None]
        DV[st] = (1 - h) * DV[st] + h * Hp
    # the stocking drawn onto her own surface: over the band below her thigh skin's rim
    # and, with `hips`, wholly above it -- the pantyhose takes the shape of her hips and
    # thighs as they are. Positions and normals here, weights after the transplant.
    old = Mesh(V, old_leg)
    NV = np.array([v[1] for v in m.vertices], float)
    SV, SN, ST, shape = V, NV, old_leg, old
    if hips:
        # her right thigh wears a garter over a gap in her skin, standing off it; drawn
        # on that, the hose took the band's boxed edge, a dent seen through the qipao's
        # slit. Her legs are otherwise mirror images (within 0.002 above the garter, 0
        # at the waist), so both are drawn on her left leg and its mirror.
        Lt = old_leg[V[old_leg].mean(1)[:, 0] > 0]
        flip = np.array([-1.0, 1.0, 1.0])
        SV, SN = np.concatenate([V, V * flip]), np.concatenate([NV, NV * flip])
        ST = np.concatenate([Lt, Lt[:, ::-1] + len(V)])
        shape = Mesh(SV, ST)
    ids = st[DV[st, 1] > y0 - BAND]
    t = np.clip((DV[ids, 1] - (y0 - BAND)) / BAND, 0, 1)
    w = t * t * (3 - 2 * t)
    _, ti, bc = shape.closest(DV[ids])
    q = np.einsum('ij,ijk->ik', bc, SV[ST[ti]])
    DV[ids] += w[:, None] * (q - DV[ids])
    nq = np.einsum('ij,ijk->ik', bc, SN[ST[ti]])
    drawn_n = {int(i): (float(x), n) for i, x, n in zip(ids, w, nq)}
    for i, v in enumerate(d.vertices):
        n = rotN[i] @ np.asarray(v[1], float)
        if i in drawn_n:
            x, nn = drawn_n[i]
            n = (1 - x) * n + x * nn / (np.linalg.norm(nn) + 1e-12)
        d.vertices[i] = (v[0], [float(x) for x in n / (np.linalg.norm(n) + 1e-12)]) + tuple(v[2:])
    # 沉醉旖旎 weights her forefoot to つま先, the toe-IK target, a child of 足首; the rest
    # of the foot is on 足首D, which only inherits 足首's rotation. Under a pointed foot
    # (the toe IK turning 足首) the two disagree and the forefoot tore off the shoe.
    # lingguang's own feet had their toes on 足先EX, in the D chain with the rest:
    # so do these.
    toe = {DB[s_ + 'つま先']: DB[s_ + '足先EX'] for s_ in '左右'}
    moved = 0
    for i, v in enumerate(d.vertices):
        if any(b in toe for b in v[5]):
            d.vertices[i] = tuple(v[:5]) + ([toe.get(b, b) for b in v[5]],) + tuple(v[6:])
            moved += 1
    print(f'  {moved} forefoot points from つま先 to 足先EX')

    # what comes across: the legs of the stockings, the heels, the ankle metal
    take = {}
    T = dsl['stocking']
    ytop = y0
    if hips:
        take['stocking'] = T[(DV[T][:, :, 1] <= V[waist][:, 1].min()).all(1)]
    else:
        take['stocking'] = T[(DV[T][:, :, 1] <= ytop + 0.02).all(1)]
    take['shoes_cloth'] = dsl['shoes_cloth']
    take['shoes_metal'] = dsl['shoes_metal']
    T = dsl['stocking_metal']
    take['stocking_metal'] = T[(DV[T][:, :, 1] < 3.0).all(1)]
    # the stockings' top edge laid on her rim
    for L in holefill.boundary_loops(DV, take['stocking']):
        c = DV[L].mean(0)
        if c[1] < ytop - BAND:
            continue
        if hips and c[1] < 13.5:
            continue
        rim = V[waist] if hips else V[rims[1 if c[0] > 0 else -1]]
        seg_a, seg_b = rim, np.roll(rim, -1, 0)
        for i in L:
            p = DV[i]
            ab = seg_b - seg_a
            t = np.clip(np.einsum('ij,ij->i', p - seg_a, ab) / np.einsum('ij,ij->i', ab, ab), 0, 1)
            pts = seg_a + t[:, None] * ab
            DV[i] = pts[np.argmin(np.linalg.norm(pts - p, axis=1))]

    _faces(m, sl)
    n0 = len(m.vertices)
    took, sewn = holefill.transplant(m, d, Mesh(DV, np.concatenate(list(take.values()))), take, [k for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back') if k in holefill.slices(m) and len(holefill.slices(m)[k])] if hips else [thigh], limit=0.3)
    # her weights over the band, so the join bends with her thigh
    W2 = np.array([v[0] for v in m.vertices])
    ids = np.unique(took['stocking'])
    ids = ids[(ids >= n0) & (W2[ids, 1] > ytop - BAND)]
    _, ti, bc = old.closest(W2[ids])
    for i, t3, b3 in zip(ids, old_leg[ti], bc):
        t = np.clip((W2[i, 1] - (ytop - BAND)) / BAND, 0, 1)
        w = t * t * (3 - 2 * t)
        acc = {}
        for b, x in _weights(m.vertices[int(i)]):
            acc[b] = acc.get(b, 0.0) + (1 - w) * x
        for j, bw in zip(t3, b3):
            for b, x in _weights(m.vertices[int(j)]):
                acc[b] = acc.get(b, 0.0) + w * bw * x
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        v = list(m.vertices[int(i)])
        v[4] = 2
        v[5] = [b for b, _ in top] + [0] * (4 - len(top))
        v[6] = [x / tot for _, x in top] + [0.0] * (4 - len(top))
        m.vertices[int(i)] = tuple(v)
    print(f'  {sum(len(t) for t in took.values())} triangles of 沉醉旖旎 on, {sewn} sewn to her thighs, '
          f'{len(ids)} points of the join on her weights')

    # their materials, sheets beside the model
    src = os.path.dirname(LEGS)
    names = {'stocking': 'stockings', 'shoes_cloth': 'shoes_cloth', 'shoes_metal': 'shoes_metal',
             'stocking_metal': 'ankle_metal'}
    for k, T in took.items():
        T = np.asarray(T, int).reshape(-1, 3)
        if not len(T):
            continue
        proto = next(x for x in d.materials if x['name'] == k)
        new = dict(proto)
        new['name'] = new['name_en'] = names[k]
        new['tex'] = _texture(m, d, src, base, proto['tex'], PREFIX)
        new['sph'], new['sph_mode'] = -1, 0
        if not new['toon_shared']:
            new['toon'] = _texture(m, d, src, base, proto['toon'], '')
        new['fcount'] = len(T) * 3
        m.materials.append(new)
        m.faces = list(m.faces) + T.ravel().tolist()
    if hips:
        panty(m, base)
    return maps, d


PANTY_SEEDS = ((1950, 1300), (1950, 1500))   # (row, col) texels inside the brief, 沉醉旖旎's cloth01.png
PANTY_DARK = 80       # her pantyhose's painted lines: the brief's waistband and leg edges
PANTY_ROUNDS = 4      # halvings of the triangles the brief's edge crosses


def panty(m, base):
    """The brief of 沉醉旖旎's pantyhose on its own cloth material: the site shades by
    material name, and as `stockings` it read as sheer hose. On her sheet the brief is
    the region below the painted waistband line, bounded by that line and the leg
    edges: flood-filled from a texel inside it, with the dark lines beside it taken in
    and softened a little, it gives a field over the UVs. The triangles its edge crosses
    are halved until a few texels across (`dressgen.refine`) and the surface cut along
    the field's zero (`dressgen.split_along`), so the edge follows the painted one."""
    import dressgen
    from PIL import Image, ImageDraw
    from scipy import ndimage
    x = next(x for x in m.materials if x['name'] == 'stockings')
    img = np.asarray(Image.open(os.path.join(base, m.textures[x['tex']].replace(chr(92), '/'))).convert('RGB'), float)
    H, W = img.shape[:2]
    T = holefill.slices(m)['stockings']
    UV = np.array([v[2] for v in m.vertices])
    cov = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(cov)
    for t in T:
        o = np.floor(UV[t].mean(0)[0])
        dr.polygon([((UV[i, 0] - o) * W, UV[i, 1] * H) for i in t], fill=255)
    cov = np.asarray(cov) > 0
    dark = (img @ [0.299, 0.587, 0.114] < PANTY_DARK) & cov
    lab, _ = ndimage.label(cov & ~dark)
    brief = np.isin(lab, [lab[r, c] for r, c in PANTY_SEEDS if lab[r, c] > 0])
    brief |= dark & ndimage.binary_dilation(brief, iterations=12)
    g = ndimage.gaussian_filter(brief.astype(float), 1.5)

    def field(uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        return 0.5 - ndimage.map_coordinates(g, [uv[:, 1] % 1 * H - 0.5, uv[:, 0] % 1 * W - 0.5], order=1, mode='nearest')

    V = np.array([v[0] for v in m.vertices])
    hip = V[T][:, :, 1].min(1) > 10.5
    rest, T = T[~hip], T[hip]
    for _ in range(PANTY_ROUNDS):
        UV = np.array([v[2] for v in m.vertices])
        a, b, c = UV[T[:, 0]], UV[T[:, 1]], UV[T[:, 2]]
        S = np.stack([field(q) for q in (a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2)], 1)
        hot = (S < 0).any(1) & (S >= 0).any(1)
        if not hot.any():
            break
        # a UV seam is two edges in one place: halve one and the triangle across it
        # must be halved too, or a crack opens at the T
        w = holefill.weld(np.array([v[0] for v in m.vertices]))
        by_edge = {}
        sides = lambda t: ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
        for k, (t, r) in enumerate(zip(w[T], T)):
            for e, f_ in zip(sides(t), sides(r)):
                by_edge.setdefault((min(e), max(e)), []).append((k, (min(f_), max(f_))))
        todo = list(np.where(hot)[0])
        while todo:
            k = todo.pop()
            for e, f_ in zip(sides(w[T[k]]), sides(T[k])):
                for j, g_ in by_edge[(min(e), max(e))]:
                    if g_ != (min(f_), max(f_)) and not hot[j]:
                        hot[j] = True
                        todo.append(j)
        T = dressgen.refine(m, T, lambda P, hot=hot: hot, rounds=1)
    f = field(np.array([v[2] for v in m.vertices]))
    # and a seam vertex whose copies read the sheet on either side of the brief's edge
    # (where the brief meets the legs' sheet) is on the edge: both copies cut alike
    w = holefill.weld(np.array([v[0] for v in m.vertices]))
    ids = np.unique(T)
    lo = np.full(w.max() + 1, np.inf)
    hi = np.full(w.max() + 1, -np.inf)
    np.minimum.at(lo, w[ids], f[ids])
    np.maximum.at(hi, w[ids], f[ids])
    mixed = (lo[w] < 0) & (hi[w] >= 0)
    f[mixed] = 0.0
    # points on the edge are on it (eps): cut through exactly, they left zero-area slivers
    cloth, hose, _, _ = dressgen.split_along(m, T, f, [], eps=1e-4)
    sl = holefill.slices(m)
    sl['stockings'] = np.concatenate([rest, hose])
    sl['panty_cloth'] = cloth
    new = dict(x)
    new['name'] = new['name_en'] = 'panty_cloth'
    new['edge_color'] = [0.0, 0.0, 0.0, 1.0]
    m.materials.insert(m.materials.index(x) + 1, new)
    _faces(m, sl)
    print(f'  panty: {len(cloth)} triangles of the brief on panty_cloth')


def _texture(m, d, src, base, i, prefix):
    if i < 0:
        return i
    tex = d.textures[i].replace(chr(92), '/')
    dst = prefix + os.path.basename(tex)
    rel = 'textures' + chr(92) + dst
    if not os.path.exists(os.path.join(base, 'textures', dst)):
        shutil.copyfile(os.path.join(src, tex), os.path.join(base, 'textures', dst))
    if rel not in m.textures:
        m.textures.append(rel)
    return m.textures.index(rel)


def skeleton(m, d, maps):
    """Her knees, ankles, toes and IK bones where the donor's landed; the leg bodies and
    the qipao's leg colliders along the new segments."""
    B = {b['name']: i for i, b in enumerate(m.bones)}
    DB = {b['name']: i for i, b in enumerate(d.bones)}
    old = {n: np.array(m.bones[i]['pos']) for n, i in B.items()}
    for side, sname in ((1, '左'), (-1, '右')):
        A, F = maps[side][0], maps[side][1]
        for n, f in (('ひざ', A), ('ひざD', A), ('足首', F), ('足首D', F), ('足ＩＫ', F),
                     ('つま先', F), ('足先EX', F), ('つま先ＩＫ', F), ('足IK親', F)):
            n = sname + n
            if n in B and n in DB:
                m.bones[B[n]]['pos'] = [float(x) for x in f(d.bones[DB[n]]['pos'])]
    new = {n: np.array(m.bones[i]['pos']) for n, i in B.items()}
    names = [b['name'] for b in m.bones]
    for r in m.rigids:
        bn = names[r['bone']] if 0 <= r['bone'] < len(names) else ''
        side = bn[:1]
        if side not in '左右' or not bn:
            continue
        key = bn[1:].rstrip('D')
        seg = {'足': ('足', 'ひざ'), 'ひざ': ('ひざ', '足首')}.get(key)
        if not seg:
            continue
        a0, b0 = old[side + seg[0]], old[side + seg[1]]
        a1, b1 = new[side + seg[0]], new[side + seg[1]]
        if np.allclose(b0, b1) and np.allclose(a0, a1):
            continue
        u0, u1 = b0 - a0, b1 - a1
        Q = _rot_between(u0, u1)
        k = np.linalg.norm(u1) / np.linalg.norm(u0)
        p = np.array(r['pos'])
        t = (p - a0) @ u0 / (u0 @ u0)
        r['pos'] = [float(x) for x in a1 + t * u1 + Q @ (p - a0 - t * u0)]
        rx, ry, rz = r['rot']
        M = Q @ Rotation.from_euler('YXZ', [ry, rx, rz]).as_matrix()
        ry, rx, rz = Rotation.from_matrix(M).as_euler('YXZ')
        r['rot'] = [float(rx), float(ry), float(rz)]
        if r['shape'] == 2 and key == 'ひざ':
            r['size'] = [r['size'][0], float(r['size'][1] * k), r['size'][2]]
    # the qipao's leg colliders no fatter than fits under its panels at rest, as built
    import re
    chain = set(i for i, b in enumerate(m.bones) if re.match(r'(qh|qzq)_\d+_\d+$', b['name']))
    mine = [r for r in m.rigids if r['bone'] in chain and r['mode'] != 0]
    L = np.linalg.norm(new['左足'] - new['左足首'])
    for r in m.rigids:
        if not r['name'].startswith('qipao_leg'):
            continue
        bn = names[r['bone']]
        Rm = Rotation.from_euler('YXZ', [r['rot'][1], r['rot'][0], r['rot'][2]]).as_matrix()
        ax = Rm[:, 1] * r['size'][1] / 2
        a, b = np.array(r['pos']) + ax, np.array(r['pos']) - ax
        u = b - a
        rad = 0.12 * L if 'ひざ' not in bn else 0.15 * L
        for q in mine:
            c = np.array(q['pos'])
            t = np.clip((c - a) @ u / (u @ u), 0, 1)
            half = q['size'][0] if q['shape'] != 1 else min(q['size'])
            rad = min(rad, np.linalg.norm(c - (a + t * u)) - half - 0.10)
        rad = max(rad, LEG_R[0] * L if 'ひざ' not in bn else LEG_R[1] * L)
        r['size'] = [float(rad), r['size'][1], r['size'][2]]
    print('  bones moved: ' + ', '.join(f'{n} {np.round(old[n], 2)}->{np.round(new[n], 2)}'
                                       for n in ('左ひざ', '左足首', '左つま先') if n in new))
    print(f'  collider radii: {[round(x["size"][0], 2) for x in m.rigids if x["name"].startswith("qipao_leg")]}')


def main(src, dst):
    base = os.path.dirname(os.path.abspath(dst))
    os.makedirs(os.path.join(base, 'textures'), exist_ok=True)
    sd = os.path.dirname(os.path.abspath(src))
    if sd != base and os.path.isdir(os.path.join(sd, 'textures')):
        shutil.copytree(os.path.join(sd, 'textures'), os.path.join(base, 'textures'), dirs_exist_ok=True)
    m = PMX(src)
    maps, d = legs(m, base, hips='--legs-only' not in sys.argv)
    skeleton(m, d, maps)
    write_pmx(dst, m)
    print(f'  wrote {dst}')


if __name__ == '__main__':
    main(*[a for a in sys.argv[1:] if not a.startswith('--')][:2])
