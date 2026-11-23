# -*- coding: utf-8 -*-
"""Makima in reze-lingguang's qipao, the plain way.

    python3 tools/zzz2pmx/qipaosimple.py            # -> public/models/makima-dress/

1. Makima's head as published goes on reze-lingguang (`headswap`).
2. Her ornaments come off (衣饰, 腰饰, 肩饰, 头饰), and from the qipao the chest
   tassel and the bow with its two strands down the back.
3. The qipao is painted black on its own copy of its sheet; the texels it paints in
   skin tone (its cutouts' edges) keep their colour.

Everything else -- her body, arms, gloves, legs, socks, shoes, the qipao's shape and
its rig -- is hers, untouched. Reads its donors and never writes them.
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headswap
import holefill
import qipaotrim
import roundring
from pmx import PMX
from pmxw import write_pmx

M = 'public/models/'
HOST = M + 'reze-lingguang/reze-lingguang.pmx'
HEAD = M + 'makima/makima.pmx'
OUT = M + 'makima-dress'
PATH = OUT + '/makima-dress.pmx'
PREP = M + '_makima_qipao_host'
TAKE = ['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情', 'hair_front', 'hair_braid']
DECOR = ['衣饰', '腰饰', '肩饰', '头饰', '手套1']
QIPAO = 'qipao_dress'


def _set(m, name, T):
    F = np.array(m.faces).reshape(-1, 3)
    out, at = [], 0
    for x in m.materials:
        n = x['fcount'] // 3
        blk = F[at:at + n]
        at += n
        if x['name'] == name:
            blk = np.asarray(T, int).reshape(-1, 3)
            x['fcount'] = len(blk) * 3
        out.append(blk)
    m.faces = np.concatenate(out).ravel().tolist()


def head():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(PREP, ignore_errors=True)
    shutil.copytree(os.path.dirname(HOST), PREP)
    host = os.path.join(PREP, os.path.basename(HOST))
    m = PMX(host)
    drop = [x['name'] for x in m.materials if headswap.HEAD.search(x['name']) or x['name'] in ('头发', 'hair')] + DECOR
    headswap.main(host, OUT, drop=drop, rename={}, head=HEAD, take=TAKE)
    shutil.rmtree(PREP, ignore_errors=True)


def trim(path):
    """The chest tassel and the back bow with its strands: loose shells of the qipao's
    own material."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)[QIPAO]
    drop = set()
    for vs in roundring.shells(V, T).values():
        c = V[vs].mean(0)
        if len(vs) < 100 and 15.0 < c[1] < 17.5 and c[2] < -1.8 and abs(c[0]) > 0.8:
            drop.update(int(i) for i in vs)
    gone = np.array([any(int(i) in drop for i in t) for t in T]) | qipaotrim.back_strands(V, T, verbose=False)
    _set(m, QIPAO, T[~gone])
    write_pmx(path, m)
    print(f'  trim: {int(gone.sum())} tassel, bow and strand triangles off')


def black(path):
    """The qipao's sheet painted black (its print kept faint, its skin-tone texels as
    they were), as its own file."""
    from PIL import Image
    m = PMX(path)
    x = next(x for x in m.materials if x['name'] == QIPAO)
    base = os.path.dirname(path)
    img = np.array(Image.open(os.path.join(base, m.textures[x['tex']].replace(chr(92), '/'))).convert('RGBA')).astype(float)
    # one flat black, every texel: no print, no skin-tone panels
    img[..., 0], img[..., 1], img[..., 2] = 14.0, 14.0, 15.0
    rel = 'textures' + chr(92) + 'qipao_black.png'
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'qipao_black.png'))
    if rel not in m.textures:
        m.textures.append(rel)
    x['tex'] = m.textures.index(rel)
    x['sph'], x['sph_mode'] = -1, 0
    write_pmx(path, m)
    print('  black: qipao painted black')


BACK_BOTTOM = 14.6     # the opening's lowest point, at the small of the back
BACK_TOP = 17.9        # where it meets the band below the neck
BACK_W = 1.0           # its half-width there
BACK_P = 0.55          # how it widens: under 1 a rounded U, 0.5 a parabola
BACK_ROUND = 0.25      # the radius its top corners are rounded by


def back_field(V):
    """Negative inside the back opening: a smooth U, |x| < w(y) with w rising from
    nothing at BACK_BOTTOM to BACK_W at BACK_TOP, its top corners rounded. Only the
    back of the body (z > -0.2) is in it."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    t = np.clip((y - BACK_BOTTOM) / (BACK_TOP - BACK_BOTTOM), 0, None)
    w = BACK_W * np.minimum(t, 1.0) ** BACK_P
    a = np.abs(x) - w                      # outside the sides
    a = np.where(y < BACK_BOTTOM, BACK_BOTTOM - y + np.abs(x), a)
    b = y - BACK_TOP                       # above the top
    r = BACK_ROUND
    # a rounded maximum of the two, so the top corners are arcs
    f = np.where((a > -r) & (b > -r), np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) - r, np.maximum(a, b))
    return np.where(z > -0.2, f, 1.0)


def back(path):
    """lingguang's open back, leaf-edged, cut instead to one smooth U: the cloth split
    finer near the line, cut along it, everything inside (the leaf shapes with it)
    off. Her back's own skin is under it."""
    import dressgen
    global BACK_W, BACK_P, BACK_BOTTOM
    m = PMX(path)
    T = holefill.slices(m)[QIPAO]
    # the U sized to the opening it replaces: the narrowest one that holds every
    # hole the qipao has on the back (the opening and the gaps between its leaves)
    V = np.array([v[0] for v in m.vertices])
    pts = []
    for L in holefill.boundary_loops(V, T):
        P = V[L]
        if P[:, 2].mean() > 0.1 and 14.0 < P[:, 1].min() and P[:, 1].max() < BACK_TOP + 0.3 and np.abs(P[:, 0]).max() < 1.4:
            pts.append(P)
    P = np.concatenate(pts)
    BACK_BOTTOM = float(P[:, 1].min()) - 0.08
    best = None
    for p in np.arange(0.25, 0.81, 0.01):
        t = np.clip((P[:, 1] - BACK_BOTTOM) / (BACK_TOP - BACK_BOTTOM), 1e-6, 1)
        W = float(np.max((np.abs(P[:, 0]) + 0.06) / t ** p))
        area = W / (1 + p)
        if best is None or area < best[0]:
            best = (area, W, p)
    _, BACK_W, BACK_P = best
    print(f'  back: U from y {BACK_BOTTOM:.2f}, {BACK_W:.2f} wide each side at {BACK_TOP}, power {BACK_P:.2f}')
    T = dressgen.refine(m, T, lambda C: np.abs(back_field(C)) < 0.08, rounds=3)
    V = np.array([v[0] for v in m.vertices])
    gone, keep, _, _ = dressgen.split_along(m, T, back_field(V), [])
    _set(m, QIPAO, keep)
    write_pmx(path, m)
    print(f'  back: {len(gone)} triangles inside the smooth opening off')


LG = M + '深空之眼—陵光2.0/陵光1.0.pmx'


def hands(path):
    """陵光1.0's own hands in place of her gloves: the same body (its hand and finger
    bones sit exactly where hers do), so its skin and nails go on unmoved, cut at the
    plane of her arm's wrist edge and sewn there. Its sleeves are not taken."""
    from surface import Mesh
    m = PMX(path)
    d = PMX(LG)
    DV = np.array([v[0] for v in d.vertices])
    V = np.array([v[0] for v in m.vertices])
    HB = {b['name']: np.array(b['pos']) for b in m.bones}
    dsl = holefill.slices(d)
    arm = holefill.slices(m)['皮肤1']
    take = {'皮肤': [], '指甲': []}
    for side in ('左', '右'):
        wr, el = HB[side + '手首'], HB[side + 'ひじ']
        ax = (wr - el) / np.linalg.norm(wr - el)
        rims = [L for L in holefill.boundary_loops(V, arm) if np.linalg.norm(V[L].mean(0) - wr) < 1.0]
        rc = V[max(rims, key=len)].mean(0)
        for k in take:
            T = dsl[k]
            P = DV[T]
            near = T[(np.linalg.norm(P - wr, axis=2) < 3.0).all(1)]
            if k == '皮肤':
                # the hand as the whole piece it is in 陵光: its own clean ring at the
                # wrist, not a plane's ragged cut through it
                keep = []
                for vs in roundring.shells(DV, near).values():
                    vs = np.asarray(list(vs))
                    if (DV[vs].mean(0) - wr) @ ax > 0:
                        keep.append(vs)
                ok = np.zeros(len(DV), bool)
                ok[np.concatenate(keep)] = True
                take[k].append(near[ok[near].all(1)])
            else:
                take[k].append(near[(((DV[near] - rc) @ ax) > -0.02).all(1)])
        # the hand's wrist brought onto hers: 陵光's sits 0.05 off and is fatter (her
        # arm is slimmer), so its edge is moved onto her rim -- her centre, her radius
        # at every angle round the arm -- and the change fades out 0.8 up the hand
        hand = take['皮肤'][-1]
        dl = [L for L in holefill.boundary_loops(DV, hand) if np.linalg.norm(DV[L].mean(0) - wr) < 1.0]
        hl = max(rims, key=len)
        cd = DV[max(dl, key=len)].mean(0)
        e1 = np.cross(ax, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)

        def polar(P, c):
            R = P - c
            R = R - np.outer(R @ ax, ax)
            return np.arctan2(R @ e2, R @ e1), np.linalg.norm(R, axis=1), R

        def radius_at(L, c):
            a, r, _ = polar(V[L] if L is hl else DV[L], c)
            o = np.argsort(a)
            return lambda q: np.interp(q, a[o], r[o], period=2 * np.pi)

        r_her = radius_at(hl, rc)
        r_lg = radius_at(max(dl, key=len), cd)
        ids = np.unique(hand)
        s = (DV[ids] - cd) @ ax
        w = np.clip(1 - s / 1.2, 0, 1)
        w = w * w * (3 - 2 * w)
        a, r, R = polar(DV[ids], cd)
        k = r_her(a) / np.maximum(r_lg(a), 1e-6)
        DV[ids] = DV[ids] + w[:, None] * ((rc - cd) - np.outer(s * 0, ax) + R * (k - 1)[:, None])
    take = {k: np.concatenate(v) for k, v in take.items()}
    took, _ = holefill.transplant(m, d, Mesh(DV, np.concatenate(list(take.values()))), take, ['皮肤1'], limit=0.0)
    # each wrist sewn ring to ring, all the way round: her arm's edge to the hand's
    W_ = np.array([v[0] for v in m.vertices])
    H_ = np.asarray(took['皮肤'], int).reshape(-1, 3)
    A_ = holefill.slices(m)['皮肤1']
    bridges = []
    for side in ('左', '右'):
        wr, el = HB[side + '手首'], HB[side + 'ひじ']
        ax = (wr - el) / np.linalg.norm(wr - el)
        ra = max([L for L in holefill.boundary_loops(W_, A_) if np.linalg.norm(W_[L].mean(0) - wr) < 1.0], key=len)
        rh = max([L for L in holefill.boundary_loops(W_, H_) if np.linalg.norm(W_[L].mean(0) - wr) < 1.0], key=len)
        ra, rh = [int(i) for i in ra], [int(i) for i in rh]
        c = W_[ra].mean(0)
        turn = lambda L: np.cross(W_[L[0]] - c, W_[L[len(L) // 4]] - c) @ ax
        if np.sign(turn(ra)) != np.sign(turn(rh)):
            rh = rh[::-1]
        j = int(np.argmin(np.linalg.norm(W_[rh] - W_[ra[0]], axis=1)))
        rh = rh[j:] + rh[:j]
        # the hand's ring laid onto her wrist edge itself: each point moved to the
        # nearest point of her edge, so the stitch between them has no width
        Ra = W_[ra]
        for i in rh:
            p = W_[i]
            best, bd = p, 1e9
            for q in range(len(Ra)):
                a_, b_ = Ra[q], Ra[(q + 1) % len(Ra)]
                e = b_ - a_
                c = a_ + np.clip((p - a_) @ e / (e @ e), 0, 1) * e
                dd = np.linalg.norm(p - c)
                if dd < bd:
                    best, bd = c, dd
            v = list(m.vertices[i])
            v[0] = [float(x) for x in best]
            m.vertices[i] = tuple(v)
        W_ = np.array([v[0] for v in m.vertices])
        # the stitch's own copies of her edge points, with the hand's texture places
        # (the nearest point of its ring): it is drawn with the hand's sheet
        from scipy.spatial import cKDTree as _K
        ring_tree = _K(W_[rh])
        dup = {}
        for i in ra:
            v = list(m.vertices[i])
            v[2] = list(m.vertices[rh[ring_tree.query(W_[i])[1]]][2])
            m.vertices.append(tuple(v))
            dup[i] = len(m.vertices) - 1
        W_ = np.array([v[0] for v in m.vertices])
        tris = holefill._bridge([dup[i] for i in ra], rh, W_)
        # facing out of the arm
        P = W_[np.array(tris)]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        out = P.mean(1) - c
        out -= np.outer(out @ ax, ax)
        if (fn * out).sum() < 0:
            tris = [[a, cc, b] for a, b, cc in tris]
        bridges += tris
        print(f'  hands: {side} wrist sewn ring to ring ({len(ra)} to {len(rh)} points, {len(tris)} triangles)')
    took['皮肤'] = np.concatenate([H_, np.array(bridges, int)])
    # the join's weights made one: each hand point near the wrist takes her nearest
    # wrist-edge point's weights, fading to its own over 0.6 up the hand, so the two
    # edges move together and the wrist bends a little into the hand, as skin does
    from scipy.spatial import cKDTree
    W_ = np.array([v[0] for v in m.vertices])
    for side in ('左', '右'):
        wr, el = HB[side + '手首'], HB[side + 'ひじ']
        ax = (wr - el) / np.linalg.norm(wr - el)
        ra = max([L for L in holefill.boundary_loops(W_, A_) if np.linalg.norm(W_[L].mean(0) - wr) < 1.0], key=len)
        rc = W_[ra].mean(0)
        tree = cKDTree(W_[ra])
        hid = np.unique(H_)
        hid = hid[np.linalg.norm(W_[hid] - wr, axis=1) < 3.0]
        s = (W_[hid] - rc) @ ax
        for i, si in zip(hid, s):
            if si > 0.6:
                continue
            k = float(np.clip(si / 0.6, 0, 1))
            k = k * k * (3 - 2 * k)
            j = int(ra[tree.query(W_[i])[1]])
            mix = holefill.mix(m, [j, int(i)], [1 - k, k])
            v = list(m.vertices[int(i)])
            v[4], v[5], v[6] = mix[4], mix[5], mix[6]
            m.vertices[int(i)] = tuple(v)
    sewn = len(bridges)
    base = os.path.dirname(path)
    F = np.array(m.faces).reshape(-1, 3)
    # 陵光's skin tone matched to hers: the hand's sheet scaled, channel by channel, so
    # its skin near the wrist is the colour of her forearm's
    from PIL import Image
    def tone(img_path, uvs):
        im = np.array(Image.open(img_path).convert('RGB')).astype(float)
        h_, w_ = im.shape[:2]
        c = im[(uvs[:, 1] % 1 * h_).astype(int).clip(0, h_ - 1), (uvs[:, 0] % 1 * w_).astype(int).clip(0, w_ - 1)]
        sk = (c[:, 0] > 165) & (c[:, 0] > c[:, 2] + 18) & (c[:, 1] > 115)
        return np.median(c[sk], axis=0)
    Wm = np.array([v[0] for v in m.vertices])
    UVm = np.array([v[2] for v in m.vertices])
    xa = next(x for x in m.materials if x['name'] == '皮肤1')
    near_arm = np.unique(A_)
    near_arm = near_arm[np.min([np.linalg.norm(Wm[near_arm] - HB[s + '手首'], axis=1) for s in ('左', '右')], 0) < 1.5]
    hers = tone(os.path.join(base, m.textures[xa['tex']].replace(chr(92), '/')), UVm[near_arm])
    DUV = np.array([v[2] for v in d.vertices])
    hand_ids = np.unique(take['皮肤'])
    lgtex = os.path.join(os.path.dirname(LG), d.textures[next(x for x in d.materials if x['name'] == '皮肤')['tex']].replace(chr(92), '/'))
    theirs = tone(lgtex, DUV[hand_ids[np.min([np.linalg.norm(DV[hand_ids] - HB[s + '手首'], axis=1) for s in ('左', '右')], 0) < 1.5]])
    gain = hers / np.maximum(theirs, 1)
    print(f'  hands: 陵光 skin tone {np.round(theirs).tolist()} matched to hers {np.round(hers).tolist()}')
    for k, name in (('皮肤', '皮肤_hands'), ('指甲', '指甲')):
        proto = next(x for x in d.materials if x['name'] == k)
        new = dict(proto)
        new['name'] = new['name_en'] = name
        tex = d.textures[proto['tex']]
        dst = 'lg_hand_' + os.path.basename(tex.replace(chr(92), '/'))
        pic = np.array(Image.open(os.path.join(os.path.dirname(LG), tex.replace(chr(92), '/'))).convert('RGBA')).astype(float)
        pic[..., :3] = np.clip(pic[..., :3] * gain, 0, 255)
        Image.fromarray(pic.astype(np.uint8)).save(os.path.join(base, 'textures', dst))
        rel = 'textures' + chr(92) + dst
        if rel not in m.textures:
            m.textures.append(rel)
        new['tex'] = m.textures.index(rel)
        own = next(x for x in m.materials if x['name'] == '皮肤1')
        new['toon_shared'], new['toon'] = own['toon_shared'], own['toon']
        new['sph'], new['sph_mode'] = -1, 0
        T = np.asarray(took[k], int).reshape(-1, 3)
        new['fcount'] = len(T) * 3
        m.materials.append(new)
        F = np.concatenate([F, T])
    m.faces = F.ravel().tolist()
    _set(m, '手套', np.zeros((0, 3), int))
    m.materials = [x for x in m.materials if x['name'] != '手套']
    # one smooth shading across arm, stitch and hand near each wrist
    sl = holefill.slices(m)
    R = np.concatenate([sl['皮肤1'], sl['皮肤_hands']])
    W = np.array([v[0] for v in m.vertices])
    near = np.unique(R[np.min([np.linalg.norm(W[R] - HB[s + '手首'], axis=2).max(1) for s in ('左', '右')], 0) < 1.0])
    holefill.renormal(m, R, near)
    write_pmx(path, m)
    print(f'  hands: 陵光 hands on ({len(took["皮肤"])} skin, {len(took["指甲"])} nail triangles), {sewn} sewn at the wrists; gloves off')


def back_paint(path):
    """A clean open back by painting, no geometry changed. lingguang's back opening
    is edged with leaves painted on her skin's sheet and cut into the qipao. Each
    texel is placed on the body (through its triangle) and painted by one smooth U
    (`back_field`): inside it, skin -- her own skin texels kept, the leaves and any
    cloth reaching in painted her skin colour; outside it, her skin painted the
    qipao's black, so the leaves' gaps read as cloth."""
    from PIL import Image
    m = PMX(path)
    base = os.path.dirname(path)
    V = np.array([v[0] for v in m.vertices])
    UV = np.array([v[2] for v in m.vertices])
    sl = holefill.slices(m)
    BLACK = np.array([14.0, 14.0, 15.0])

    def sheet(name, newfile):
        x = next(x for x in m.materials if x['name'] == name)
        img = np.array(Image.open(os.path.join(base, m.textures[x['tex']].replace(chr(92), '/'))).convert('RGBA')).astype(float)
        rel = 'textures' + chr(92) + newfile
        return x, img, rel

    def texels(T):
        """Every texel inside each triangle, with its place on the body."""
        H, W = shape
        for t in T:
            uv = UV[t] % 1.0 * [W, H]
            lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
            xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
            P = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
            a, b, c = uv
            M_ = np.array([b - a, c - a]).T
            if abs(np.linalg.det(M_)) < 1e-9:
                continue
            l = np.linalg.solve(M_, (P - a).T).T
            w = np.stack([1 - l.sum(1), l[:, 0], l[:, 1]], 1)
            ok = (w > -0.02).all(1)
            if not ok.any():
                continue
            X = w[ok] @ V[t]
            yield ys.ravel()[ok].clip(0, H - 1), xs.ravel()[ok].clip(0, W - 1), X

    def on_back(T):
        c = V[T].mean(1)
        return T[(c[:, 2] > -0.2) & (c[:, 1] > BACK_BOTTOM - 0.5) & (c[:, 1] < BACK_TOP + 0.6) & (np.abs(c[:, 0]) < BACK_W + 0.8)]

    # her skin: inside the U skin, outside it black
    x, img, rel = sheet('皮肤1', 'body_back.png')
    shape = img.shape[:2]
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    is_skin = (r > 165) & (r > b + 18) & (g > 115)
    T = on_back(sl['皮肤1'])
    tone = np.median(img[..., :3][is_skin], axis=0)
    n_in = n_out = 0
    for ys, xs, X in texels(T):
        f = back_field(X)
        inside = f < 0
        fix = inside & ~is_skin[ys, xs]
        img[ys[fix], xs[fix], :3] = tone
        img[ys[~inside], xs[~inside], :3] = BLACK
        n_in += int(fix.sum())
        n_out += int((~inside).sum())
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'body_back.png'))
    if rel not in m.textures:
        m.textures.append(rel)
    x['tex'] = m.textures.index(rel)
    # the qipao: any of it inside the U painted her skin colour
    q, qimg, qrel = sheet(QIPAO, 'qipao_black.png')
    shape = qimg.shape[:2]
    n_q = 0
    for ys, xs, X in texels(on_back(sl[QIPAO])):
        inside = back_field(X) < 0
        qimg[ys[inside], xs[inside], :3] = tone
        n_q += int(inside.sum())
    Image.fromarray(np.clip(qimg, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'qipao_black.png'))
    write_pmx(path, m)
    print(f'  back: painted clean -- {n_in} leaf texels to skin, {n_out} skin texels outside the opening to black, {n_q} qipao texels inside it to skin')


def back_black(path):
    """Her back black where the qipao opens on it, so the opening and its leaves read
    as the dress: her skin's back triangles moved into their own material with the
    qipao's black sheet and settings, named as a dress (the site shades by material
    name, and its skin shader does not draw a black skin texture black). No geometry
    changes."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)['皮肤1']
    c = V[T].mean(1)
    back = (c[:, 2] > 0.05) & (c[:, 1] > 13.8) & (c[:, 1] < 18.4) & (np.abs(c[:, 0]) < 1.6)
    _set(m, '皮肤1', T[~back])
    q = next(x for x in m.materials if x['name'] == QIPAO)
    new = dict(q)
    new['name'] = new['name_en'] = 'dress_back'
    new['fcount'] = int(back.sum()) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + T[back].ravel().tolist()
    write_pmx(path, m)
    print(f'  back: {int(back.sum())} back skin triangles moved to a black dress material')


CZ = M + '【深空之眼】幽月·塞勒涅-沉醉旖旎_by_Chiyuri_6dbfe0ca0200e0a1f88bbcd4d159cd48 (2)/沉醉旖旎.pmx'


def arms(path):
    """沉醉旖旎's whole arms, shoulder to fingertips, in place of hers and her gloves:
    hers had holes where ornaments sat, and a hand grafted at the wrist never met it
    cleanly. Each arm comes over unchanged, moved so its shoulder joint (腕) lands on
    hers; her elbow, wrist, twist and finger bones (and the arms' rigid bodies) move
    to where the new arm's are, so it bends where its mesh does. Her arm is its own
    piece of skin under the qipao's sleeve, so nothing is sewn."""
    import dressgen
    from surface import Mesh
    m = PMX(path)
    d = PMX(CZ)
    DV = np.array([v[0] for v in d.vertices])
    dsh = dressgen.arm_share(d, dressgen.weights_of(d))
    T = holefill.slices(d)['skin']
    DB = {b['name']: np.array(b['pos']) for b in d.bones}
    share = dressgen.arm_share(m, dressgen.weights_of(m))
    S = holefill.slices(m)['皮肤1']
    _set(m, '皮肤1', S[~(share[S] > 0.02).any(1)])
    _set(m, '手套', np.zeros((0, 3), int))
    m.materials = [x for x in m.materials if x['name'] != '手套']
    out = DV.copy()
    take = []
    for side in ('左', '右'):
        HB = {b['name']: np.array(b['pos']) for b in m.bones}
        shift = HB[side + '腕'] - DB[side + '腕']
        sel = (DV[:, 0] > 0) if side == '左' else (DV[:, 0] < 0)
        out[sel] += shift
        take.append(T[sel[T].all(1) & (dsh[T] > 0.3).all(1)])
        moved = 0
        for b in m.bones:
            n = b['name']
            if n.startswith(side) and n in DB and dressgen.ARM.search(n) and n != side + '腕':
                b['pos'] = [float(x) for x in DB[n] + shift]
                moved += 1
        for r in m.rigids:
            nm = m.bones[r['bone']]['name'] if 0 <= r['bone'] < len(m.bones) else ''
            if nm in (side + 'ひじ', side + '手首') and nm in DB:
                kid = side + ('手首' if nm.endswith('ひじ') else '中指１')
                r['pos'] = [float(x) for x in (DB[nm] + DB[kid]) / 2 + shift]
        print(f'  arms: {side} 沉醉旖旎 arm on, moved {np.round(shift, 2).tolist()}; {moved} of her arm bones moved to it')
    take = {'skin': np.concatenate(take)}
    took, _ = holefill.transplant(m, d, Mesh(out, take['skin']), take, ['皮肤1'], limit=0.0)
    base = os.path.dirname(path)
    proto = next(x for x in d.materials if x['name'] == 'skin')
    new = dict(proto)
    new['name'] = new['name_en'] = 'skin_arms'
    tex = d.textures[proto['tex']]
    dst = 'cz_' + os.path.basename(tex.replace(chr(92), '/'))
    shutil.copyfile(os.path.join(os.path.dirname(CZ), tex.replace(chr(92), '/')), os.path.join(base, 'textures', dst))
    rel = 'textures' + chr(92) + dst
    if rel not in m.textures:
        m.textures.append(rel)
    new['tex'] = m.textures.index(rel)
    own = next(x for x in m.materials if x['name'] == '皮肤1')
    new['toon_shared'], new['toon'] = own['toon_shared'], own['toon']
    new['sph'], new['sph_mode'] = -1, 0
    A = np.asarray(took['skin'], int).reshape(-1, 3)
    new['fcount'] = len(A) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + A.ravel().tolist()
    write_pmx(path, m)
    print(f'  arms: {len(A)} triangles of 沉醉旖旎 arms and hands; her arms and gloves off')


def back_mirror(path, mirror=True):
    """Her back in a material of its own (`skin_back`), split from 皮肤1 with no
    geometry changed, and its left half mirrored onto the right: the leaves painted
    on her skin sit mostly on the right. The mirror's points on the centre line are
    hers; its bones are the left's, mirrored by name."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)['皮肤1']
    c = V[T].mean(1)
    back = (c[:, 2] > 0.05) & (c[:, 1] > 13.8) & (c[:, 1] < 18.4) & (np.abs(c[:, 0]) < 1.6)
    B = T[back]
    cb = V[B].mean(1)
    left = B[cb[:, 0] > 0]
    names = [b['name'] for b in m.bones]
    idx = {n: i for i, n in enumerate(names)}
    swap = lambda n: ''.join({'左': '右', '右': '左'}.get(ch, ch) for ch in n)
    flip = [idx.get(swap(n), i) for i, n in enumerate(names)]
    new = {}
    for i in np.unique(left):
        i = int(i)
        if abs(V[i][0]) < 1e-3:
            new[i] = i
            continue
        v = list(m.vertices[i])
        v[0] = [-float(V[i][0]), float(V[i][1]), float(V[i][2])]
        n = v[1]
        v[1] = [-float(n[0]), float(n[1]), float(n[2])]
        v[5] = [flip[b] if 0 <= b < len(flip) else b for b in v[5]]
        m.vertices.append(tuple(v))
        new[i] = len(m.vertices) - 1
    mirrored = np.array([[new[int(a)], new[int(cc)], new[int(b)]] for a, b, cc in left])
    if not mirror:
        # her own back as it is: the mirrored half met her right side with steps
        left, mirrored = B, np.zeros((0, 3), int)
    _set(m, '皮肤1', T[~back])
    x = next(x for x in m.materials if x['name'] == '皮肤1')
    d = dict(x)
    d['name'] = d['name_en'] = 'skin_back'
    d['fcount'] = (len(left) + len(mirrored)) * 3
    m.materials.append(d)
    m.faces = list(m.faces) + np.concatenate([left, mirrored]).ravel().tolist()
    write_pmx(path, m)
    if mirror:
        print(f'  back: {int(back.sum())} back triangles split out as skin_back; right half ({int((cb[:, 0] <= 0).sum())}) replaced by the left ({len(left)}) mirrored')
    else:
        print(f'  back: {int(back.sum())} back triangles split out as skin_back, her own')


SIDE_X = 0.95      # the side of the ribs and the shoulder begin this far out


def arm_mirror(path):
    """Her right arm replaced by her left, mirrored: the left part of 皮肤1 -- the arm,
    the shoulder and the side of the ribs (everything the arm bones move, and the
    body skin further out than SIDE_X) -- copied across x = 0, the right part
    removed. Where the mirror's edge lands on her own right-side points (within 0.03)
    it takes them, so it joins her body; its bones are the left's, mirrored by name."""
    import dressgen
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)['皮肤1']
    sh = dressgen.arm_share(m, dressgen.weights_of(m))
    c = V[T].mean(1)
    part = ((sh[T] > 0.02).any(1) | (np.abs(c[:, 0]) > SIDE_X)) & (c[:, 1] > 13.0)
    left, right = T[part & (c[:, 0] > 0)], T[part & (c[:, 0] < 0)]
    keep = T[~(part & (c[:, 0] < 0))]
    names = [b['name'] for b in m.bones]
    idx = {n: i for i, n in enumerate(names)}
    swap = lambda n: ''.join({'左': '右', '右': '左'}.get(ch, ch) for ch in n)
    flip = [idx.get(swap(n), i) for i, n in enumerate(names)]
    kept = np.unique(keep)
    tree = cKDTree(V[kept])
    new, joined = {}, 0
    for i in np.unique(left):
        i = int(i)
        p = V[i] * [-1, 1, 1]
        dd, k = tree.query(p)
        if dd < 0.03:
            new[i] = int(kept[k])
            joined += 1
            continue
        v = list(m.vertices[i])
        v[0] = [float(p[0]), float(p[1]), float(p[2])]
        n = v[1]
        v[1] = [-float(n[0]), float(n[1]), float(n[2])]
        v[5] = [flip[b] if 0 <= b < len(flip) else b for b in v[5]]
        m.vertices.append(tuple(v))
        new[i] = len(m.vertices) - 1
    mirrored = np.array([[new[int(a)], new[int(cc)], new[int(b)]] for a, b, cc in left])
    _set(m, '皮肤1', np.concatenate([keep, mirrored]))
    write_pmx(path, m)
    print(f'  arm: right arm, shoulder and side ({len(right)} triangles) replaced by the left mirrored ({len(left)}); {joined} points joined to her body')


def back_leaves(path):
    """The qipao's leaves off its back opening, now that her back under it is clean:
    the opening becomes its own outline -- the convex envelope, seen from behind, of
    the opening and every gap between its leaves -- and the cloth inside it on the back is cut away along that line (split finer near it
    first, so the edge is a curve, not the triangles' teeth)."""
    import dressgen
    from scipy.spatial import ConvexHull
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)[QIPAO]
    pts = []
    for L in holefill.boundary_loops(V, T):
        P = V[L]
        if P[:, 2].mean() > 0.1 and 14.0 < P[:, 1].min() and P[:, 1].max() < 18.2 and np.abs(P[:, 0]).max() < 1.4:
            pts.append(P[:, :2])
    P2 = np.concatenate(pts)
    P2 = np.concatenate([P2, P2 * [-1, 1]])     # symmetric: the outline of both sides
    H = P2[ConvexHull(P2).vertices]
    def field(C):
        # signed distance to the hull in x-y, on the back only
        Q = C[:, :2]
        n = len(H)
        inside = np.ones(len(Q), bool)
        dist = np.full(len(Q), np.inf)
        for i in range(n):
            a, b = H[i], H[(i + 1) % n]
            e = b - a
            w = Q - a
            cr = e[0] * w[:, 1] - e[1] * w[:, 0]
            inside &= cr >= 0
            t_ = np.clip((w @ e) / (e @ e), 0, 1)
            dist = np.minimum(dist, np.linalg.norm(w - np.outer(t_, e), axis=1))
        f = np.where(inside, -dist, dist)
        return np.where(C[:, 2] > 0.1, f, 1.0)

    T = dressgen.refine(m, T, lambda C: np.abs(field(C)) < 0.06, rounds=3)
    V = np.array([v[0] for v in m.vertices])
    gone, keep, _, _ = dressgen.split_along(m, T, field(V), [])
    # small loose pieces of cloth left on the back by the cut: off
    V = np.array([v[0] for v in m.vertices])
    drop = np.zeros(len(keep), bool)
    for vs in roundring.shells(V, keep).values():
        vs = np.asarray(list(vs))
        c = V[vs].mean(0)
        if len(vs) < 80 and c[2] > 0.0 and 13.8 < c[1] < 18.5 and abs(c[0]) < 1.4:
            drop |= np.isin(keep, vs).all(1)
    keep = keep[~drop]
    print(f'  back: {int(drop.sum())} triangles of loose cloth pieces off')
    _set(m, QIPAO, keep)
    write_pmx(path, m)
    lo, hi = P2.min(0), P2.max(0)
    print(f'  back: leaves off -- opening outlined from {len(P2)} edge points (x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}), {len(gone)} cloth triangles inside it off')


def qipao_mirror(path):
    """The qipao's right sleeve and shoulder replaced by its left, mirrored, so both
    sides match: the cloth above y 15.5 that the arm bones move, or that lies further
    out than SIDE_X, copied across x = 0, the right side's removed. Where the
    mirror's edge lands on the qipao's own right-side points (within 0.03) it takes
    them; its bones are the left's, mirrored by name. The skirt is not touched."""
    import dressgen
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)[QIPAO]
    sh = dressgen.arm_share(m, dressgen.weights_of(m))
    c = V[T].mean(1)
    # the arm and shoulder (what the arm bones move) and the side of the ribs down to
    # the waist (further out than the back opening's edge, so the opening is not cut)
    part = ((sh[T] > 0.02).any(1) | (np.abs(c[:, 0]) > 1.15)) & (c[:, 1] > 14.5)
    # the back panel (around the opening) stays hers
    part &= ~((c[:, 2] > 0.1) & (np.abs(c[:, 0]) < 1.3))
    left, right = T[part & (c[:, 0] > 0)], T[part & (c[:, 0] < 0)]
    keep = T[~(part & (c[:, 0] < 0))]
    names = [b['name'] for b in m.bones]
    idx = {n: i for i, n in enumerate(names)}
    swap = lambda n: ''.join({'左': '右', '右': '左'}.get(ch, ch) for ch in n)
    flip = [idx.get(swap(n), i) for i, n in enumerate(names)]
    kept = np.unique(keep)
    tree = cKDTree(V[kept])
    new, joined = {}, 0
    for i in np.unique(left):
        i = int(i)
        p = V[i] * [-1, 1, 1]
        dd, k = tree.query(p)
        if dd < 0.03:
            new[i] = int(kept[k])
            joined += 1
            continue
        v = list(m.vertices[i])
        v[0] = [float(p[0]), float(p[1]), float(p[2])]
        n = v[1]
        v[1] = [-float(n[0]), float(n[1]), float(n[2])]
        v[5] = [flip[b] if 0 <= b < len(flip) else b for b in v[5]]
        m.vertices.append(tuple(v))
        new[i] = len(m.vertices) - 1
    mirrored = np.array([[new[int(a)], new[int(cc)], new[int(b)]] for a, b, cc in left])
    _set(m, QIPAO, np.concatenate([keep, mirrored]))
    write_pmx(path, m)
    print(f'  qipao: right sleeve and shoulder ({len(right)} triangles) replaced by the left mirrored ({len(left)}); {joined} points joined')


def close_skin(path, most=40):
    """Small holes in her upper-body skin (皮肤1, skin_back) closed: the qipao's
    shoulders and leaves had covered two at the shoulder blades, and taking the
    leaves off showed them. Each is filled from its own centre; the neck's top (the
    head sits there) and the wrists (the hands are sewn there) are not holes."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    fills = {}
    for k in ('皮肤1', 'skin_back'):
        T = sl[k]
        out = []
        for L in holefill.boundary_loops(V, T):
            P = V[L]
            if len(L) > most or P[:, 1].min() > 18.5 or np.abs(P[:, 0]).max() > 4.0 or P[:, 1].max() < 13.0:
                continue
            m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
            c = len(m.vertices) - 1
            v = list(m.vertices[c])
            v[0] = [float(x) for x in P.mean(0)]
            m.vertices[c] = tuple(v)
            N = np.array([m.vertices[int(i)][1] for i in L]).mean(0)
            L = [int(i) for i in L]
            f = [(L[j], L[(j + 1) % len(L)], c) for j in range(len(L))]
            if np.cross(V[L[1]] - V[L[0]], P.mean(0) - V[L[0]]) @ N < 0:
                f = [(a, cc, b) for a, b, cc in f]
            out += f
        if out:
            fills[k] = np.concatenate([T, np.array(out, int)])
            print(f'  skin: {len(out)} triangles close the small holes in {k}')
    for k, T in fills.items():
        _set(m, k, T)
    write_pmx(path, m)


def fill_back(path, step=0.1):
    """The hole in her back skin closed. Her skin has none under the qipao's opening
    -- what showed through it was the inside of her front -- so the opening is
    skinned: a grid of points inside its outline (seen from behind), triangulated with
    the rim, and relaxed with the rim held until it is the smoothest surface that
    meets her back all round. Weights, UVs and normals come from the rim."""
    from scipy.spatial import Delaunay
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    S = np.concatenate([sl[k] for k in ('skin_back', '皮肤1')])
    loops = [L for L in holefill.boundary_loops(V, S)
             if V[L][:, 2].mean() > 0.1 and len(L) > 30 and 13.5 < V[L][:, 1].min() and V[L][:, 1].max() < 18.4]
    if not loops:
        return
    L = [int(i) for i in max(loops, key=len)]
    P = V[L]
    poly = P[:, :2]
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    inside, dist = holefill._inside(poly, G)
    G = G[inside & (dist > step * 0.6)]
    ids = list(L)
    for g in G:
        d = np.maximum(np.linalg.norm(poly - g, axis=1), 1e-6)
        w = 1.0 / d ** 2
        m.vertices.append(holefill.mix(m, L, w))
        j = len(m.vertices) - 1
        v = list(m.vertices[j])
        v[0] = [float(g[0]), float(g[1]), float((P[:, 2] * w).sum() / w.sum())]
        m.vertices[j] = tuple(v)
        ids.append(j)
    pts = np.concatenate([poly, G])
    tri = Delaunay(pts).simplices
    good, _ = holefill._inside(poly, pts[tri].mean(1))
    F = np.array([[ids[a], ids[b], ids[c]] for a, b, c in tri[good]])
    # relax the inside to a smooth surface, the rim held
    W = np.array([v[0] for v in m.vertices])
    free = np.array(ids[len(L):])
    nbr = {int(i): set() for i in free}
    for a, b, c in F:
        for p_, q_ in ((a, b), (b, c), (c, a)):
            if p_ in nbr:
                nbr[p_].add(int(q_))
            if q_ in nbr:
                nbr[q_].add(int(p_))
    for _ in range(300):
        for i, js in nbr.items():
            W[i, 2] = W[list(js), 2].mean()
    for i in free:
        v = list(m.vertices[int(i)])
        v[0] = [float(x) for x in W[int(i)]]
        m.vertices[int(i)] = tuple(v)
    # facing out of her back (+z)
    W = np.array([v[0] for v in m.vertices])
    fn = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]])
    F = np.where((fn[:, 2] < 0)[:, None], F[:, [0, 2, 1]], F)
    T = np.concatenate([sl['skin_back'], F])
    _set(m, 'skin_back', T)
    holefill.renormal(m, T, np.unique(F))
    write_pmx(path, m)
    print(f'  back: the hole in her back skin ({len(L)}-point rim) closed with {len(F)} triangles over {len(free)} points')


QIPAO_WAIST = 14.2     # the upper qipao is mirrored above this (the skirt's chains start below 13.8)
CENTRE_EPS = 1e-4      # a point this near the cut is on it (her centre line's points sit at x 1e-5, not 0)


def qipao_symmetric(path):
    """The qipao's upper part made symmetric: cut at the waist (y = QIPAO_WAIST) and at
    the centre line (x = 0), its left half mirrored onto the right, the right half
    removed -- the leaves round the back opening, the ornament's shoulder and the
    holes go with it. The centre line's points are shared; at the waist the mirrored
    half is sewn to her own right skirt edge all along. Its bones are the left's,
    mirrored by name. The skirt below the waist is hers."""
    import dressgen
    m = PMX(path)
    T = holefill.slices(m)[QIPAO]
    V = np.array([v[0] for v in m.vertices])
    lower, upper, _, _ = dressgen.split_along(m, T, V[:, 1] - QIPAO_WAIST, [], eps=CENTRE_EPS)
    V = np.array([v[0] for v in m.vertices])
    # the points already on the centre line stay as they are, shared by both halves
    right, left, _, _ = dressgen.split_along(m, upper, V[:, 0], [], eps=CENTRE_EPS)
    V = np.array([v[0] for v in m.vertices])
    names = [b['name'] for b in m.bones]
    idx = {n: i for i, n in enumerate(names)}
    swap = lambda n: ''.join({'左': '右', '右': '左'}.get(ch, ch) for ch in n)
    flip = [idx.get(swap(n), i) for i, n in enumerate(names)]
    new = {}
    for i in np.unique(left):
        i = int(i)
        if abs(V[i][0]) <= CENTRE_EPS:
            new[i] = i
            continue
        v = list(m.vertices[i])
        v[0] = [-float(V[i][0]), float(V[i][1]), float(V[i][2])]
        n = v[1]
        v[1] = [-float(n[0]), float(n[1]), float(n[2])]
        v[5] = [flip[b] if 0 <= b < len(flip) else b for b in v[5]]
        m.vertices.append(tuple(v))
        new[i] = len(m.vertices) - 1
    # a triangle lying in the centre plane would mirror onto itself, face turned
    mirrored = np.array([[new[int(a)], new[int(c)], new[int(b)]] for a, b, c in left
                         if not (new[int(a)] == int(a) and new[int(b)] == int(b) and new[int(c)] == int(c))])
    # the waist seam on the right: the mirrored half's lower edge to her skirt's top edge
    W = np.array([v[0] for v in m.vertices])
    on_cut = lambda F: np.unique(F[np.abs(W[F][:, :, 1] - QIPAO_WAIST) <= CENTRE_EPS])
    a_ = [int(i) for i in on_cut(lower) if W[int(i)][0] < 1e-5]
    b_ = [int(i) for i in on_cut(mirrored) if W[int(i)][0] < 1e-5]
    cz = W[np.unique(T)][:, 2].mean()
    # round her right side from the front centre to the back centre, without a jump
    ang = lambda L: sorted(L, key=lambda i: np.arctan2(min(W[i][0], -1e-9), W[i][2] - cz))
    A, B = ang(a_), ang(b_)
    seam = []
    i = j = 0
    d = lambda p, q: float(np.linalg.norm(W[p] - W[q]))
    while i < len(A) - 1 or j < len(B) - 1:
        if j >= len(B) - 1 or (i < len(A) - 1 and d(A[i + 1], B[j]) <= d(A[i], B[j + 1])):
            seam.append([A[i], A[i + 1], B[j]])
            i += 1
        else:
            seam.append([A[i], B[j + 1], B[j]])
            j += 1
    seam = np.array(seam, int).reshape(-1, 3)
    if len(seam):
        fn = np.cross(W[seam[:, 1]] - W[seam[:, 0]], W[seam[:, 2]] - W[seam[:, 0]])
        out = W[seam].mean(1) - [0, 0, cz]
        out[:, 1] = 0
        seam = np.where(((fn * out).sum(1) < 0)[:, None], seam[:, [0, 2, 1]], seam)
    Q = np.concatenate([lower, left, mirrored, seam])
    # small loose pieces of cloth inside the back opening (leaf tips): off
    W = np.array([v[0] for v in m.vertices])
    drop = np.zeros(len(Q), bool)
    for vs in roundring.shells(W, Q).values():
        vs = np.asarray(list(vs))
        c = W[vs].mean(0)
        if len(vs) < 120 and c[2] > 0.0 and 14.0 < c[1] < 18.5 and abs(c[0]) < 1.3:
            drop |= np.isin(Q, vs).all(1)
    print(f'  qipao: {int(drop.sum())} triangles of loose pieces in the back opening off')
    _set(m, QIPAO, Q[~drop])
    write_pmx(path, m)
    print(f'  qipao: upper half made symmetric -- right ({len(right)}) replaced by the left mirrored ({len(left)}); waist seam {len(A)} to {len(B)} points, {len(seam)} triangles')


# the bare back: the original opening's clean (left) shape -- a teardrop, its sides
# rising straight from a point at y 14.5 to 1.06 each side at y 16.9, then curving
# shut at y 17.9 -- drawn smooth, symmetric and a little smaller
OPEN_BOTTOM = 14.8     # the point, at the small of the back
OPEN_WIDE = 16.7       # where it is widest
OPEN_TOP = 17.85       # its top point, as the original's
OPEN_W = 0.9           # its half-width at the widest
OPEN_TIP = 0.08        # how soft the bottom point is
OPEN_BLEND = 0.12      # how softly the straight sides meet the rounded top


def open_width(y, bottom=None, wide=None, top=None, width=None):
    OPEN_BOTTOM_, OPEN_WIDE_, OPEN_TOP_, OPEN_W_ = (bottom or OPEN_BOTTOM, wide or OPEN_WIDE, top or OPEN_TOP, width or OPEN_W)
    k = OPEN_W_ / (OPEN_WIDE_ - OPEN_BOTTOM_)
    d = y - OPEN_BOTTOM_
    low = k * (np.sqrt(d * d + OPEN_TIP ** 2) - OPEN_TIP)
    low = np.where(d > 0, low, 0.0)
    u = np.clip((y - OPEN_WIDE_) / (OPEN_TOP_ - OPEN_WIDE_), -10, 1)
    top = OPEN_W_ * np.clip(1 - np.maximum(u, 0) ** 2, 0, 1)        # comes to a point at the top
    top = np.where(u < 0, OPEN_W_ * 3, top)
    # a smooth minimum of the two
    h = np.clip(0.5 + 0.5 * (top - low) / OPEN_BLEND, 0, 1)
    w = top * (1 - h) + low * h - OPEN_BLEND * h * (1 - h)
    return np.where((y > OPEN_BOTTOM_) & (y < OPEN_TOP_), np.maximum(w, 0), 0.0)


def open_field(V):
    """Negative inside the bare back: |x| < open_width(y), on the back only."""
    f = np.abs(V[:, 0]) - open_width(V[:, 1])
    f = np.where(open_width(V[:, 1]) <= 0, np.abs(V[:, 0]) + 0.05, f)
    # her back curves round past z = 0 towards her sides: the line would step there
    return np.where(V[:, 2] > -0.4, f, 1.0)


def back_shrink(path):
    """The bare back made smaller, to one smooth teardrop (`open_field`): her back skin
    outside it becomes the dress -- split along the curve (the skin finer near it
    first) and moved into a black material with the qipao's sheet and settings, named
    as a dress so the site shades it as cloth. Nothing is removed."""
    import dressgen
    m = PMX(path)
    T = holefill.slices(m)['skin_back']
    T = dressgen.refine(m, T, lambda C: np.abs(open_field(C)) < 0.1, rounds=5)
    V = np.array([v[0] for v in m.vertices])
    bare, dress, _, _ = dressgen.split_along(m, T, open_field(V), [])
    _set(m, 'skin_back', bare)
    # the qipao cut along the same curve: where its own opening's edge (leaf remnants
    # at the shoulder) reached inside, it showed as notches in the line
    q = next(x for x in m.materials if x['name'] == QIPAO)
    new = dict(q)
    new['name'] = new['name_en'] = 'dress_back'
    new['fcount'] = len(dress) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + np.asarray(dress, int).ravel().tolist()
    # small holes right through her back (one at the bottom point showed the
    # background): closed in the dress's black
    V = np.array([v[0] for v in m.vertices])
    fill = []
    for _ in range(3):
      sl = holefill.slices(m)
      more = []
      for L in holefill.boundary_loops(V, np.concatenate([sl['skin_back'], sl['dress_back']])):
        P = V[L]
        if np.ptp(P, 0).max() > 0.7 or P[:, 2].mean() < 0.0:
            continue
        # a fan from the hole's own centre
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        V = np.array([v[0] for v in m.vertices])
        L = [int(i) for i in L]
        f = [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]
        f = [(a, cc, b) if np.cross(V[b] - V[a], V[cc] - V[a])[2] < 0 else (a, b, cc) for a, b, cc in f]
        # inside the bare back a hole is filled with skin, outside with the dress
        more += [(f, open_field(P.mean(0)[None])[0] < 0)]
      if not more:
        break
      skin_f = [t_ for f, s in more if s for t_ in f]
      dress_f = [t_ for f, s in more if not s for t_ in f]
      if skin_f:
          _set(m, 'skin_back', np.concatenate([sl['skin_back'], np.array(skin_f, int)]))
      if dress_f:
          _set(m, 'dress_back', np.concatenate([sl['dress_back'], np.array(dress_f, int)]))
      fill += skin_f + dress_f
    if fill:
        print(f'  back: {len(fill)} triangles close the small holes through her back')
    write_pmx(path, m)
    print(f'  back: bare back shrunk to a smooth teardrop (y {OPEN_BOTTOM}-{OPEN_TOP}, {OPEN_W} each side at its widest); {len(dress)} skin triangles now black dress')


def back_lg(path):
    """Her back skin replaced by the 陵光1.0 back: the same body on the same skeleton,
    but whole (no holes), exactly symmetric, evenly laid out and free of the leaves
    painted on hers. The region (waist to band, out to x 1.6, the back side) is taken
    off her and the 陵光 back laid in, its weights by bone name, sewn to her round the
    edge (under the qipao). Then the bare back is painted, not cut: every texel of it
    outside the teardrop (`open_field`) black, inside it skin (any cloth texel there
    in her skin tone), on the back's own copy of the sheet."""
    from PIL import Image
    from surface import Mesh
    m = PMX(path)
    d = PMX(LG)
    V = np.array([v[0] for v in m.vertices])
    DV = np.array([v[0] for v in d.vertices])
    box = lambda C: (C[:, 2] > 0.05) & (C[:, 1] > 13.8) & (C[:, 1] < 18.4) & (np.abs(C[:, 0]) < 1.6)
    T = holefill.slices(m)['皮肤1']
    _set(m, '皮肤1', T[~box(V[T].mean(1))])
    D = holefill.slices(d)['皮肤']
    take = {'皮肤': D[box(DV[D].mean(1))]}
    took, sewn = holefill.transplant(m, d, Mesh(DV, take['皮肤']), take, ['皮肤1'], limit=0.4)
    B = np.asarray(took['皮肤'], int).reshape(-1, 3)
    base = os.path.dirname(path)
    proto = next(x for x in d.materials if x['name'] == '皮肤')
    src = os.path.join(os.path.dirname(LG), d.textures[proto['tex']].replace(chr(92), '/'))
    pic = Image.open(src).convert('RGBA')
    pic = pic.resize((pic.width * 2, pic.height * 2), Image.LANCZOS)   # finer steps along the curve
    img = np.array(pic).astype(float)
    H, W_ = img.shape[:2]
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    is_skin = (r > 165) & (r > b + 18) & (g > 115)
    tone = np.median(img[..., :3][is_skin], axis=0)
    W = np.array([v[0] for v in m.vertices])
    UV = np.array([v[2] for v in m.vertices])
    # two layers, no cut: her back as skin (cloth texels inside the teardrop in her
    # skin tone), and over it, lifted 0.003, a black layer whose sheet is black outside
    # the teardrop and clear inside it, the edge soft over about a texel. The skin is
    # lit as skin, the black as cloth (the site's skin shader lifts black to grey).
    over = np.zeros((H, W_, 4))
    over[..., :3] = (14.0, 14.0, 15.0)
    n_black = n_skin = 0
    for t3 in B:
        uv = UV[t3] % 1.0 * [W_, H]
        lo, hi = np.floor(uv.min(0)).astype(int) - 1, np.ceil(uv.max(0)).astype(int) + 1
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        P2 = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
        a_, b_, c_ = uv
        M_ = np.array([b_ - a_, c_ - a_]).T
        if abs(np.linalg.det(M_)) < 1e-12:
            continue
        l = np.linalg.solve(M_, (P2 - a_).T).T
        w = np.stack([1 - l.sum(1), l[:, 0], l[:, 1]], 1)
        ok = (w > -0.08).all(1)
        if not ok.any():
            continue
        X = w[ok] @ W[t3]
        yy, xx = ys.ravel()[ok].clip(0, H - 1), xs.ravel()[ok].clip(0, W_ - 1)
        f = open_field(X)
        e1, e2 = W[t3[1]] - W[t3[0]], W[t3[2]] - W[t3[0]]
        px = np.sqrt((np.linalg.norm(np.cross(e1, e2)) / 2) / max(abs(np.linalg.det(M_)) / 2, 1e-9))
        a = np.clip(0.5 + f / (1.5 * px), 0, 1)
        over[yy, xx, 3] = np.maximum(over[yy, xx, 3], a * 255)
        cloth = (f < 0.02) & ~is_skin[yy, xx]
        img[yy[cloth], xx[cloth], :3] = tone
        n_black += int((a > 0.5).sum())
        n_skin += int(cloth.sum())
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'lg_back.png'))
    Image.fromarray(np.clip(over, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'lg_back_black.png'))
    own = next(x for x in m.materials if x['name'] == '皮肤1')
    for name, file in (('skin_back', 'lg_back.png'), ('back_dress', 'lg_back_black.png')):
        rel = 'textures' + chr(92) + file
        if rel not in m.textures:
            m.textures.append(rel)
        new = dict(proto)
        new['name'] = new['name_en'] = name
        new['tex'] = m.textures.index(rel)
        new['toon_shared'], new['toon'] = own['toon_shared'], own['toon']
        new['sph'], new['sph_mode'] = -1, 0
        if name == 'back_dress':
            new['flag'] = new['flag'] & ~0x10           # no outline on the overlay
            # its own points, lifted off the skin along the normal
            ids = np.unique(B)
            lift = {}
            for i in ids:
                v = list(m.vertices[int(i)])
                n = np.array(v[1])
                v[0] = [float(x) for x in np.array(v[0]) + 0.003 * n / (np.linalg.norm(n) + 1e-9)]
                m.vertices.append(tuple(v))
                lift[int(i)] = len(m.vertices) - 1
            F = np.array([[lift[int(a)], lift[int(b)], lift[int(c)]] for a, b, c in B])
        else:
            F = B
        new['fcount'] = len(F) * 3
        m.materials.append(new)
        m.faces = list(m.faces) + F.ravel().tolist()
    write_pmx(path, m)
    print(f'  back: her back skin replaced by the 陵光1.0 back ({len(B)} triangles, {sewn} sewn); '
          f'a black layer over it, clear inside the teardrop ({n_black} black texels); {n_skin} cloth texels inside it skin')


def glove_hands(path):
    """Her own gloves as her hands. The glove is her hand's shape (within 0.07 of a
    bare hand on the same bones everywhere) and meets her arm at the wrist as the
    model always had it; its extras -- the cuff pieces, loose shells standing 0.14
    off the hand -- come off. It is given the 陵光1.0 skin: each glove point takes the
    texture place of the nearest point on the 陵光 hand, so it reads as a hand, not
    cloth. Triangles that would span a seam in that sheet take one place for all
    three points instead of stretching across it."""
    from surface import Mesh
    m = PMX(path)
    d = PMX(LG)
    V = np.array([v[0] for v in m.vertices])
    G = holefill.slices(m)['手套']
    keep = np.zeros(len(G), bool)
    for vs in roundring.shells(V, G).values():
        if len(vs) >= 200:
            keep |= np.isin(G, np.asarray(list(vs))).all(1)
    G = G[keep]
    DV = np.array([v[0] for v in d.vertices])
    DUV = np.array([v[2] for v in d.vertices])
    D = holefill.slices(d)['皮肤']
    HB = {b['name']: np.array(b['pos']) for b in d.bones}
    H = D[(np.linalg.norm(DV[D] - HB['左手首'], axis=2) < 3).all(1) | (np.linalg.norm(DV[D] - HB['右手首'], axis=2) < 3).all(1)]
    mesh = Mesh(DV, H)

    def uv_at(P):
        _, tri, bary = mesh.closest(P)
        return (DUV[H[tri]] * bary[:, :, None]).sum(1)

    ids = np.unique(G)
    uv = uv_at(V[ids])
    for i, u in zip(ids, uv):
        v = list(m.vertices[int(i)])
        v[2] = [float(u[0]), float(u[1])]
        m.vertices[int(i)] = tuple(v)
    # triangles spanning a seam of the sheet: their own points, one place each
    UV = np.array([v[2] for v in m.vertices])
    W = np.array([v[0] for v in m.vertices])
    a3 = np.linalg.norm(np.cross(W[G[:, 1]] - W[G[:, 0]], W[G[:, 2]] - W[G[:, 0]]), axis=1)
    a2 = np.abs(np.cross(UV[G[:, 1]] - UV[G[:, 0]], UV[G[:, 2]] - UV[G[:, 0]]))
    r = a2 / np.maximum(a3, 1e-12)
    seam = r > 6 * np.median(r)
    cu = uv_at(W[G[seam]].mean(1))
    for k, (t3, u) in zip(np.where(seam)[0], zip(G[seam], cu)):
        row = []
        for i in t3:
            v = list(m.vertices[int(i)])
            v[2] = [float(u[0]), float(u[1])]
            m.vertices.append(tuple(v))
            row.append(len(m.vertices) - 1)
        G[k] = row
    _set(m, '手套', G)
    base = os.path.dirname(path)
    proto = next(x for x in d.materials if x['name'] == '皮肤')
    tex = d.textures[proto['tex']]
    dst = 'lg_' + os.path.basename(tex.replace(chr(92), '/'))
    shutil.copyfile(os.path.join(os.path.dirname(LG), tex.replace(chr(92), '/')), os.path.join(base, 'textures', dst))
    rel = 'textures' + chr(92) + dst
    if rel not in m.textures:
        m.textures.append(rel)
    x = next(x for x in m.materials if x['name'] == '手套')
    own = next(y for y in m.materials if y['name'] == '皮肤1')
    x.update(name='皮肤_hands', name_en='皮肤_hands', tex=m.textures.index(rel), diffuse=list(own['diffuse']),
             ambient=list(own['ambient']), specular=list(own['specular']), shininess=own['shininess'],
             toon_shared=own['toon_shared'], toon=own['toon'], sph=-1, sph_mode=0)
    write_pmx(path, m)
    print(f'  hands: her gloves as her hands, {int((~keep).sum())} cuff triangles off; '
          f'陵光 skin on them ({int(seam.sum())} triangles across sheet seams given one place)')


def neckline(path):
    """The qipao's collar cut to makima-dress's neckline (`dressgen.neck_field`: an
    oval round the base of the neck, a sharp V in front, a shallower curve behind),
    the cloth split finer near the line first so the edge is a curve."""
    import dressgen
    m = PMX(path)
    T = holefill.slices(m)[QIPAO]
    T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
    V = np.array([v[0] for v in m.vertices])
    keep, gone, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
    _set(m, QIPAO, keep)
    write_pmx(path, m)
    print(f'  neckline: collar cut to the dress neckline, {len(gone)} triangles off')


def paint_top(path):
    """Her skin painted black like makima-dress's: everything of 皮肤1 below the
    neckline -- shoulders, the sides of the ribs, the arms to the wrists -- cut along
    the same neckline and moved into a black material with the qipao's sheet, named as
    a dress so the site draws it black (its skin shader lifts black to grey). The neck
    above the line and the hands stay skin."""
    import dressgen
    m = PMX(path)
    painted, kept = [], 0
    for k in ('皮肤1', '皮肤_neck'):
        if k not in holefill.slices(m):
            continue
        T = holefill.slices(m)[k]
        T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
        V = np.array([v[0] for v in m.vertices])
        p_, n_, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
        _set(m, k, n_)
        painted.append(np.asarray(p_, int).reshape(-1, 3))
        kept += len(n_)
    paint = np.concatenate(painted)
    # her back's black (the teardrop step) reaches up past the neckline's back curve:
    # split it along the neckline too, the part inside the line her back skin again
    if 'dress_back' in holefill.slices(m):
        T = holefill.slices(m)['dress_back']
        T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
        V = np.array([v[0] for v in m.vertices])
        stay, back_skin, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
        _set(m, 'dress_back', stay)
        _set(m, 'skin_back', np.concatenate([holefill.slices(m)['skin_back'], np.asarray(back_skin, int).reshape(-1, 3)]))
    neck = range(kept)
    q = next(x for x in m.materials if x['name'] == QIPAO)
    new = dict(q)
    new['name'] = new['name_en'] = 'dress_top'
    new['fcount'] = len(paint) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + np.asarray(paint, int).ravel().tolist()
    dressgen.smooth_normals(m, np.asarray(paint, int))
    write_pmx(path, m)
    print(f'  paint: {len(paint)} skin triangles from the neckline to the wrists painted black; {len(neck)} left skin (the neck)')


def neck_clean(path, fill=False):
    """The collar area cleaned after the neckline cut: thin strips the qipao's old
    collar left along the line (its inner layer, cut exactly there) and small loose
    bits of the black paint on the shoulders come off; holes in her skin round the
    neck and at the shoulder tops are filled from their own centres -- with skin
    inside the neckline, with the black below it."""
    import dressgen
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    f = dressgen.neck_field(m, V)
    sl = holefill.slices(m)
    Q = sl[QIPAO]
    drop = np.zeros(len(Q), bool)
    for vs in roundring.shells(V, Q).values():
        vs = np.asarray(list(vs))
        if V[vs][:, 1].min() > 17.0 and (f[vs] > -0.15).all():
            drop |= np.isin(Q, vs).all(1)
    _set(m, QIPAO, Q[~drop])
    P_ = sl['dress_top']
    pd = np.zeros(len(P_), bool)
    for vs in roundring.shells(V, P_).values():
        vs = np.asarray(list(vs))
        if len(vs) < 60 and V[vs][:, 1].mean() > 17.5:
            pd |= np.isin(P_, vs).all(1)
    _set(m, 'dress_top', P_[~pd])
    sl = holefill.slices(m)
    layers = [k for k in ('皮肤_neck', '皮肤1', 'skin_back', 'dress_back', 'dress_top') if k in sl and len(sl[k])]
    S = np.concatenate([sl[k] for k in layers])
    skin_mat = '皮肤_neck' if '皮肤_neck' in layers else '皮肤1'
    add = {skin_mat: [], 'dress_top': []}
    for L in (holefill.boundary_loops(V, S) if fill else []):
        P = V[L]
        if P[:, 1].max() < 17.5 or P[:, 1].min() > 19.0 or np.ptp(P, 0).max() > 1.1 or len(L) > 40 or np.abs(P[:, 0]).max() > 2.0:
            continue
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        V = np.array([v[0] for v in m.vertices])
        L = [int(i) for i in L]
        N = np.array([m.vertices[i][1] for i in L]).mean(0)
        tris = [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]
        tris = [(a, c, b) if np.cross(V[b] - V[a], V[c] - V[a]) @ N < 0 else (a, b, c) for a, b, c in tris]
        inside = dressgen.neck_field(m, P.mean(0)[None])[0] > 0
        add[skin_mat if inside else 'dress_top'] += tris
    for k, T in add.items():
        if T:
            _set(m, k, np.concatenate([holefill.slices(m)[k], np.array(T, int)]))
    write_pmx(path, m)
    print(f'  neck: {int(drop.sum())} triangles of collar strips and {int(pd.sum())} of loose paint off; '
          f'holes filled ({len(add[skin_mat])} skin, {len(add["dress_top"])} black triangles)')


YZ = M + '巡天·英招-听风消夏/英招泳装.pmx'


def neck_fill(path):
    """Her neck and collarbones replaced by 英招's (英招泳装): lingguang has no skin under
    where her collar was and paints the collar into what she has; 英招 wears a swimsuit,
    so hers is whole bare skin on its own clean sheet, and it is the same body -- its
    neck ends at the top in the same 22-point ring, where Makima's head sits. Her neck
    and upper chest (above 17.2, the back's own region excepted) come off; 英招's go in,
    moved so its top ring lands on hers, its weights by bone name, sewn to her below
    (under the qipao and the black), on its sheet matched to her tone, as `皮肤_neck`."""
    from PIL import Image
    from surface import Mesh
    m = PMX(path)
    d = PMX(YZ)
    V = np.array([v[0] for v in m.vertices])
    DV = np.array([v[0] for v in d.vertices])
    sl = holefill.slices(m)
    dsl = holefill.slices(d)
    top = lambda W, T: max([L for L in holefill.boundary_loops(W, T) if W[L][:, 1].mean() > 19.2], key=len)
    hers_top = V[top(V, sl['皮肤1'])].mean(0)
    DV = DV + (hers_top - DV[top(DV, dsl['skin'])].mean(0))
    # one whole piece round the neck: its lower edge below the neckline everywhere --
    # from 17.2 in front, from 18.0 behind (above the bare back, below the back's U)
    # her own skin is kept; 英招's patches only where she has none (further than 0.05
    # from any skin or black of hers), sewn to her edges
    region = lambda C: (C[:, 1] < 19.95) & (np.abs(C[:, 0]) < 1.45) & (C[:, 1] > 16.8)
    T = sl['皮肤1']
    off = np.zeros(len(T), bool)
    mine = Mesh(V, np.concatenate([sl[k] for k in ('皮肤1', 'skin_back', 'dress_back') if k in sl and len(sl[k])]))
    D = dsl['skin']
    D = D[region(DV[D].mean(1))]
    ids = np.unique(D)
    far = np.zeros(len(DV), bool)
    far[ids] = mine.closest(DV[ids])[0] > 0.05
    take = {'skin': D[far[D].any(1)]}
    took, sewn = holefill.transplant(m, d, Mesh(DV, take['skin']), take, ['皮肤1', 'skin_back', 'dress_back'], limit=0.4)
    N = np.asarray(took['skin'], int).reshape(-1, 3)
    # 英招's own small holes at the back of the neck, closed from their centres
    W = np.array([v[0] for v in m.vertices])
    extra = []
    for L in holefill.boundary_loops(W, N):
        P = W[L]
        if len(L) > 16 or np.ptp(P, 0).max() > 0.5:
            continue
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        L = [int(i) for i in L]
        n_ = np.array([m.vertices[i][1] for i in L]).mean(0)
        f_ = [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]
        W = np.array([v[0] for v in m.vertices])
        extra += [(a, c, b) if np.cross(W[b] - W[a], W[c] - W[a]) @ n_ < 0 else (a, b, c) for a, b, c in f_]
    if extra:
        N = np.concatenate([N, np.array(extra, int)])
    base = os.path.dirname(path)
    proto = next(x for x in d.materials if x['name'] == 'skin')
    src = os.path.join(os.path.dirname(YZ), d.textures[proto['tex']].replace(chr(92), '/'))
    pic = np.array(Image.open(src).convert('RGBA')).astype(float)

    def tone(im, uvs):
        h_, w_ = im.shape[:2]
        cc = im[(uvs[:, 1] % 1 * h_).astype(int).clip(0, h_ - 1), (uvs[:, 0] % 1 * w_).astype(int).clip(0, w_ - 1)][:, :3]
        sk = (cc[:, 0] > 165) & (cc[:, 0] > cc[:, 2] + 18) & (cc[:, 1] > 115)
        return np.median(cc[sk], axis=0)
    xa = next(x for x in m.materials if x['name'] == '皮肤1')
    hers_img = np.array(Image.open(os.path.join(base, m.textures[xa['tex']].replace(chr(92), '/'))).convert('RGB')).astype(float)
    UVm = np.array([v[2] for v in m.vertices])
    near = np.unique(T)
    hers = tone(hers_img, UVm[near[np.linalg.norm(V[near] - V[near].mean(0), axis=1) < 99][np.abs(V[near[np.linalg.norm(V[near] - V[near].mean(0), axis=1) < 99]][:, 1] - 18.3) < 1.0]])
    DUV = np.array([v[2] for v in d.vertices])
    theirs = tone(pic, DUV[np.unique(take['skin'])])
    pic[..., :3] = np.clip(pic[..., :3] * (hers / np.maximum(theirs, 1)), 0, 255)
    dst = 'yz_neck_' + os.path.basename(src)
    Image.fromarray(pic.astype(np.uint8)).save(os.path.join(base, 'textures', dst))
    rel = 'textures' + chr(92) + dst
    if rel not in m.textures:
        m.textures.append(rel)
    new = dict(proto)
    new['name'] = new['name_en'] = '皮肤_neck'
    new['tex'] = m.textures.index(rel)
    new['toon_shared'], new['toon'] = xa['toon_shared'], xa['toon']
    new['sph'], new['sph_mode'] = -1, 0
    new['fcount'] = len(N) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + N.ravel().tolist()
    write_pmx(path, m)
    print(f'  neck: her skin kept; {len(N)} triangles of the 英招 neck patch where she had none, {sewn} sewn; '
          f'tone {np.round(theirs).tolist()} matched to hers {np.round(hers).tolist()}')


def neckline(path):
    """The qipao's collar cut to makima-dress's neckline (`dressgen.neck_field`: an
    oval round the base of the neck, a sharp V in front, a shallower curve behind),
    the cloth split finer near the line first so the edge is a curve."""
    import dressgen
    m = PMX(path)
    T = holefill.slices(m)[QIPAO]
    T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
    V = np.array([v[0] for v in m.vertices])
    keep, gone, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
    _set(m, QIPAO, keep)
    write_pmx(path, m)
    print(f'  neckline: collar cut to the dress neckline, {len(gone)} triangles off')


def paint_top(path):
    """Her skin painted black like makima-dress's: everything of 皮肤1 below the
    neckline -- shoulders, the sides of the ribs, the arms to the wrists -- cut along
    the same neckline and moved into a black material with the qipao's sheet, named as
    a dress so the site draws it black (its skin shader lifts black to grey). The neck
    above the line and the hands stay skin."""
    import dressgen
    m = PMX(path)
    painted, kept = [], 0
    for k in ('皮肤1', '皮肤_neck'):
        if k not in holefill.slices(m):
            continue
        T = holefill.slices(m)[k]
        T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
        V = np.array([v[0] for v in m.vertices])
        p_, n_, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
        _set(m, k, n_)
        painted.append(np.asarray(p_, int).reshape(-1, 3))
        kept += len(n_)
    paint = np.concatenate(painted)
    # her back's black (the teardrop step) reaches up past the neckline's back curve:
    # split it along the neckline too, the part inside the line her back skin again
    if 'dress_back' in holefill.slices(m):
        T = holefill.slices(m)['dress_back']
        T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)
        V = np.array([v[0] for v in m.vertices])
        stay, back_skin, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])
        _set(m, 'dress_back', stay)
        _set(m, 'skin_back', np.concatenate([holefill.slices(m)['skin_back'], np.asarray(back_skin, int).reshape(-1, 3)]))
    neck = range(kept)
    q = next(x for x in m.materials if x['name'] == QIPAO)
    new = dict(q)
    new['name'] = new['name_en'] = 'dress_top'
    new['fcount'] = len(paint) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + np.asarray(paint, int).ravel().tolist()
    dressgen.smooth_normals(m, np.asarray(paint, int))
    write_pmx(path, m)
    print(f'  paint: {len(paint)} skin triangles from the neckline to the wrists painted black; {len(neck)} left skin (the neck)')


def neck_clean(path, fill=False):
    """The collar area cleaned after the neckline cut: thin strips the qipao's old
    collar left along the line (its inner layer, cut exactly there) and small loose
    bits of the black paint on the shoulders come off; holes in her skin round the
    neck and at the shoulder tops are filled from their own centres -- with skin
    inside the neckline, with the black below it."""
    import dressgen
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    f = dressgen.neck_field(m, V)
    sl = holefill.slices(m)
    Q = sl[QIPAO]
    drop = np.zeros(len(Q), bool)
    for vs in roundring.shells(V, Q).values():
        vs = np.asarray(list(vs))
        if V[vs][:, 1].min() > 17.0 and (f[vs] > -0.15).all():
            drop |= np.isin(Q, vs).all(1)
    _set(m, QIPAO, Q[~drop])
    P_ = sl['dress_top']
    pd = np.zeros(len(P_), bool)
    for vs in roundring.shells(V, P_).values():
        vs = np.asarray(list(vs))
        if len(vs) < 60 and V[vs][:, 1].mean() > 17.5:
            pd |= np.isin(P_, vs).all(1)
    _set(m, 'dress_top', P_[~pd])
    sl = holefill.slices(m)
    layers = [k for k in ('皮肤_neck', '皮肤1', 'skin_back', 'dress_back', 'dress_top') if k in sl and len(sl[k])]
    S = np.concatenate([sl[k] for k in layers])
    skin_mat = '皮肤_neck' if '皮肤_neck' in layers else '皮肤1'
    add = {skin_mat: [], 'dress_top': []}
    for L in (holefill.boundary_loops(V, S) if fill else []):
        P = V[L]
        if P[:, 1].max() < 17.5 or P[:, 1].min() > 19.0 or np.ptp(P, 0).max() > 1.1 or len(L) > 40 or np.abs(P[:, 0]).max() > 2.0:
            continue
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        V = np.array([v[0] for v in m.vertices])
        L = [int(i) for i in L]
        N = np.array([m.vertices[i][1] for i in L]).mean(0)
        tris = [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]
        tris = [(a, c, b) if np.cross(V[b] - V[a], V[c] - V[a]) @ N < 0 else (a, b, c) for a, b, c in tris]
        inside = dressgen.neck_field(m, P.mean(0)[None])[0] > 0
        add[skin_mat if inside else 'dress_top'] += tris
    for k, T in add.items():
        if T:
            _set(m, k, np.concatenate([holefill.slices(m)[k], np.array(T, int)]))
    write_pmx(path, m)
    print(f'  neck: {int(drop.sum())} triangles of collar strips and {int(pd.sum())} of loose paint off; '
          f'holes filled ({len(add[skin_mat])} skin, {len(add["dress_top"])} black triangles)')


def sleeve_weights(path):
    """The qipao's shoulders and sleeves follow the arm. lingguang's qipao weights them
    to the torso and shoulder bones only, so lifting an arm pushed the arm (black,
    weighted to it) up through the cloth. Each qipao point out past the side of the
    chest, above the bust, takes the skin weights of the body point under it, blended
    in from |x| 0.9 to 1.3 so the change has no edge."""
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    # the skin right under each point (arm, shoulder or side), so the cloth moves
    # exactly as the body beneath it does
    body = np.unique(np.concatenate([sl[k] for k in ('dress_top', '皮肤1') if k in sl and len(sl[k])]))
    tree = cKDTree(V[body])
    Q = np.unique(sl[QIPAO])
    P = V[Q]
    sel = Q[(np.abs(P[:, 0]) > 0.9) & (P[:, 1] > 16.6)]
    done = 0
    for i in sel:
        k = float(np.clip((abs(V[i][0]) - 0.9) / 0.4, 0, 1))
        k = k * k * (3 - 2 * k)
        j = int(body[tree.query(V[i])[1]])
        mix = holefill.mix(m, [j, int(i)], [k, 1 - k])
        v = list(m.vertices[int(i)])
        v[4], v[5], v[6] = mix[4], mix[5], mix[6]
        m.vertices[int(i)] = tuple(v)
        done += 1
    write_pmx(path, m)
    print(f'  qipao: {done} shoulder and sleeve points now follow the arm under them')


def armpits(path):
    """The openings in her torso at the armpits closed. lingguang's torso skin is open
    where the arm joins (an 80-point rim each side, x 1.04, y 16.9-18.4); her qipao's
    armhole always hid it, and once the sleeve follows the arm, lifting the arm
    showed it. Each is laid with the 陵光1.0 body's own surface there (the same body,
    the same skeleton; `holefill.patch` bends it at the rim onto hers), in the black."""
    from surface import Mesh
    m = PMX(path)
    d = PMX(LG)
    DV = np.array([v[0] for v in d.vertices])
    ref = Mesh(DV, holefill.slices(d)['皮肤'])
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    S = np.concatenate([sl[k] for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back') if k in sl and len(sl[k])])
    new = []
    for L in holefill.boundary_loops(V, S):
        P = V[L]
        c = P.mean(0)
        if not (15 <= len(L) <= 120 and 0.8 < abs(c[0]) < 1.4 and 16.5 < c[1] < 18.6):
            continue
        tris = holefill.patch(m, [int(i) for i in L], ref, margin=0.03, behind=0.6, blend=0.4)
        new += tris
        print(f'  armpit: {len(L)}-point opening at x {c[0]:.2f} closed, {len(tris)} triangles')
    if new:
        # its own black material, so it can be told apart and tuned
        q = next(x for x in m.materials if x['name'] == 'dress_top')
        nm = dict(q)
        nm['name'] = nm['name_en'] = 'dress_armpit'
        nm['fcount'] = len(new) * 3
        m.materials.append(nm)
        m.faces = list(m.faces) + np.array(new, int).ravel().tolist()
        holefill.renormal(m, np.concatenate([holefill.slices(m)['dress_top'], np.array(new, int)]), np.unique(np.array(new)))
    write_pmx(path, m)


CLOTH_TOP_Y = 17.7      # the qipao smoothed above this, round the neckline and over the upper back
CLOTH_CLEAR = 0.03      # ... where it stands at least this far off her body


def smooth_cloth_top(path, rounds=20):
    """The qipao's own creases round the neckline smoothed: its collar base, the fold
    where its stand collar met the shoulders, the X of creases over the back opening
    where its bow sat. Taubin rounds along the normals (`smooth_yoke`), every edge
    held -- the neckline the skin goes on from, the armholes, the back opening -- and
    only where the cloth stands clear of her body, so none of it is pushed into her."""
    from surface import Mesh
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    Q = sl[QIPAO]
    c = V[Q].mean(1)
    T = Q[(c[:, 1] > CLOTH_TOP_Y) & (np.hypot(c[:, 0] - nk[0], c[:, 2] - nk[2]) < 1.3)]
    body = np.concatenate([sl[k] for k in ('dress_top', 'skin_back', '皮肤1') if k in sl and len(sl[k])])
    BM = Mesh(V, body)
    clear = lambda P: (BM.closest(P)[0] > CLOTH_CLEAR) & (P[:, 1] > CLOTH_TOP_Y + 0.05)
    n = smooth_yoke(m, T, rounds=rounds, moving=clear)
    write_pmx(path, m)
    print(f'  cloth: the qipao smoothed round the neckline and over the upper back')


SHADE_Y = (17.2, 17.6)   # normals kept below the first, smoothed above the second, faded between
SHADE_H = 0.06           # the radius (Gaussian sigma) the shading is averaged over
SHADE_LAYERS = (('皮肤_neck', 'skin_collar', QIPAO), ('dress_top', 'skin_back', '皮肤1'))


def smooth_shading(path, h=SHADE_H):
    """The neck, yoke and shoulders shaded smooth. Their surfaces are pieced: the
    英招 column's coarse rings, the band sewing it on, the qipao's collar base cut and
    split along the neckline (sliver bands beside the cut), lingguang's shoulder tops
    that her collar and sleeve hid. Each vertex normal there is rebuilt as the
    area-weighted mean of the face normals within ~2.5 h of it (h widened to the
    point's own longest edge where the mesh is coarse), faces turned away from it (the
    other side of an armpit) left out; per layer, the cloth over the body never mixed
    with the body under it. Points at one position get one normal. Positions are not
    touched, so no layer can pass through another. Under the chin, where the column
    meets the face, the normals are kept."""
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    N = np.array([v[1] for v in m.vertices], float)
    sl = holefill.slices(m)
    w = holefill.weld(V)
    face_pts = V[np.unique(sl['face01'])]
    near_face = cKDTree(face_pts)
    done = 0
    for names in SHADE_LAYERS:
        T = np.concatenate([sl[k] for k in names if k in sl and len(sl[k])])
        T = T[V[T][:, :, 1].max(1) > SHADE_Y[0] - 0.5]
        P = V[T]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        fn *= np.where((fn * N[T].sum(1)).sum(1) < 0, -1.0, 1.0)[:, None]
        area = np.linalg.norm(fn, axis=1)
        fu = fn / np.maximum(area, 1e-12)[:, None]
        cen = P.mean(1)
        tree = cKDTree(cen)
        # each welded point: its copies, its longest edge
        ids = np.unique(T)
        ids = ids[V[ids, 1] > SHADE_Y[0]]
        groups = {}
        for i in ids:
            groups.setdefault(int(w[i]), []).append(int(i))
        reach = np.zeros(w.max() + 1)
        for k in range(3):
            e = np.linalg.norm(P[:, k] - P[:, (k + 1) % 3], axis=1)
            np.maximum.at(reach, w[T[:, k]], e)
            np.maximum.at(reach, w[T[:, (k + 1) % 3]], e)
        for g, mem in groups.items():
            p = V[mem[0]]
            n0 = N[mem].sum(0)
            n0 /= np.linalg.norm(n0) + 1e-12
            hh = max(h, 0.5 * reach[g])
            nb = np.array(tree.query_ball_point(p, 2.5 * hh), int)
            if not len(nb):
                continue
            d2 = ((cen[nb] - p) ** 2).sum(1)
            wt = area[nb] * np.exp(-d2 / (2 * hh * hh)) * (fu[nb] @ n0 > 0.2)
            n = (wt[:, None] * fu[nb]).sum(0)
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            t = np.clip((p[1] - SHADE_Y[0]) / (SHADE_Y[1] - SHADE_Y[0]), 0, 1)
            s = t * t * (3 - 2 * t)
            df, _ = near_face.query(p)
            s *= np.clip(df / 0.1, 0, 1)
            n = (1 - s) * n0 + s * n
            n /= np.linalg.norm(n) + 1e-12
            for i in mem:
                v = list(m.vertices[i])
                v[1] = [float(x) for x in n]
                m.vertices[i] = tuple(v)
            done += 1
    write_pmx(path, m)
    print(f'  shading: neck, yoke and shoulders smoothed at {done} points (radius {h})')


def black_sleeves(path):
    """Her arms black like sleeves, from the shoulder to the wrist seam: every triangle
    of her skin (皮肤1) the arm bones move, and the shoulder tops beside them, moved
    into a black material with the qipao's sheet and settings, named as a dress so the
    site draws it black (its skin shader lifts black to grey). It ends where the hand
    is sewn on; the hands, neck, chest and back stay skin."""
    import dressgen
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sh = dressgen.arm_share(m, dressgen.weights_of(m))
    T = holefill.slices(m)['皮肤1']
    c = V[T].mean(1)
    arm = (sh[T] > 0.02).any(1) | ((np.abs(c[:, 0]) > 0.95) & (c[:, 1] > 16.5))
    _set(m, '皮肤1', T[~arm])
    # her back outside the bare teardrop (`dress_back`, back_shrink) is the same black
    # and meets the sleeves over the shoulders: as two materials the join was a jagged
    # line of triangles there, and the sleeve's normals, rebuilt from its own side only,
    # met the back's up to 21 degrees apart -- a crease. One material, one surface.
    sl = holefill.slices(m)
    back = sl['dress_back'] if 'dress_back' in sl else np.zeros((0, 3), int)
    if len(back):
        _set(m, 'dress_back', np.zeros((0, 3), int))
        m.materials = [x for x in m.materials if x['name'] != 'dress_back']
    q = next(x for x in m.materials if x['name'] == QIPAO)
    new = dict(q)
    new['name'] = new['name_en'] = 'dress_top'
    black = np.concatenate([T[arm], back])
    new['fcount'] = len(black) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + black.ravel().tolist()
    # normals: the sleeves' rebuilt as one surface, and the back's points on the join
    # from both sides; the rest of the back keeps its own
    w = holefill.weld(V)
    ids = np.unique(T[arm])
    if len(back):
        b = np.unique(back)
        ids = np.union1d(ids, b[np.isin(w[b], w[ids])])
    # each face counted the way its own points face (as smooth_normals did)
    P = V[black]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    NV = np.array([v[1] for v in m.vertices])
    rev = (fn * NV[black].sum(1)).sum(1) < 0
    n = holefill.renormal(m, np.where(rev[:, None], black[:, ::-1], black), ids)
    if rev.any():
        print(f'  sleeves: {int(rev.sum())} faces wound against their points, counted turned')
    write_pmx(path, m)
    print(f'  sleeves: {int(arm.sum())} arm and shoulder skin triangles black, to the wrist seam, one material with '
          f'the black back ({len(back)}); normals rebuilt at {n} points')


NECK_W_REGION = (18.2, 19.0, 0.75)   # y from, y to, radius from the neck's axis
NECK_W_ROUNDS = 25
NECK_W_CLEAR = 0.12     # how far above the neckline (in height) the smoothing stops


def smooth_neck_weights(path, rounds=NECK_W_ROUNDS):
    """The skin weights at the foot of the neck smoothed. The neck's column turns with
    首 and the yoke hardly at all, and the change began at once at the ring the band
    meets the yoke on: a nod folded the skin there in one straight crease. Averaged
    with their neighbours (half and half, `rounds` times) over the neck, the band, the
    yoke and the qipao's black beside it, points at one position kept identical, the
    turn now fades in over the foot of the neck. The points under the chin, where the
    neck meets her face, keep the head's weights, and so does the strip along the
    neckline; the rest of her is untouched."""
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    T = np.concatenate([sl[k] for k in ('皮肤_neck', 'skin_collar', QIPAO) if k in sl and len(sl[k])])
    w = holefill.weld(V)
    ids = np.unique(T)
    y0, y1, rr = NECK_W_REGION
    dface, _ = cKDTree(V[np.unique(sl['face01'])]).query(V[ids])
    r = np.hypot(V[ids, 0] - nk[0], V[ids, 2] - nk[2])
    # and clear of the neckline: the cut left its strip in triangles 0.01 across, which
    # a bend spread down to them turned over
    clear = cut_field(m, V[ids]) > NECK_W_CLEAR
    region = ids[(V[ids, 1] > y0) & (V[ids, 1] < y1) & (r < rr) & (dface > 0.12) & clear]
    groups = {}
    for i in region:
        groups.setdefault(int(w[i]), []).append(int(i))
    nbr = {g: set() for g in groups}
    for a, b, c in w[T]:
        for p, q in ((a, b), (b, c), (c, a)):
            if p in nbr:
                nbr[p].add(int(q))
            if q in nbr:
                nbr[q].add(int(p))
    pos_w = {}
    for i in ids:
        g = int(w[i])
        if g in pos_w:
            continue
        v = m.vertices[int(i)]
        ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
        d = {}
        for b, x in zip(v[5], ws):
            if x > 0:
                d[b] = d.get(b, 0.0) + float(x)
        pos_w[g] = d
    # neighbours weighed by nearness: an even mean put as big a step across an edge
    # 0.01 long as across one 0.1 long, and a turn of the head flipped the short ones
    P = {}
    for i in ids:
        P.setdefault(int(w[i]), V[i])
    near = {g: [(n, 1.0 / max(np.linalg.norm(P[n] - P[g]), 1e-4)) for n in nbr[g] if n in pos_w] for g in groups}
    for _ in range(rounds):
        new = {}
        for g in groups:
            acc = {b: 0.5 * x for b, x in pos_w[g].items()}
            tot = sum(k for _, k in near[g]) or 1.0
            for n, k in near[g]:
                for b, x in pos_w[n].items():
                    acc[b] = acc.get(b, 0.0) + 0.5 * x * k / tot
            new[g] = acc
        pos_w.update(new)
    for g, members in groups.items():
        top = sorted(pos_w[g].items(), key=lambda t: -t[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        bones = [b for b, _ in top] + [0] * (4 - len(top))
        wts = [x / tot for _, x in top] + [0.0] * (4 - len(top))
        for i in members:
            v = list(m.vertices[i])
            v[4], v[5], v[6] = 2, bones, wts
            m.vertices[i] = tuple(v)
    write_pmx(path, m)
    print(f'  weights: smoothed over {len(groups)} positions at the foot of the neck')


def smooth_shoulder_weights(path, rounds=12):
    """The skin weights round the shoulders and armpits smoothed: lingguang's own change
    steeply there (neighbours 0.1 apart following the arm 24% and 85%), which her
    qipao and gloves hid; lifting an arm stretched those triangles to spikes. Each
    point's weights are averaged with its neighbours' (half and half, `rounds` times),
    over every skin and black layer, points at one position kept identical so no seam
    opens; at most four bones are kept."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    T = np.concatenate([sl[k] for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back') if k in sl and len(sl[k])])
    w = holefill.weld(V)
    ids = np.unique(T)
    region = ids[(np.abs(V[ids, 0]) > 0.8) & (np.abs(V[ids, 0]) < 2.6) & (V[ids, 1] > 16.0) & (V[ids, 1] < 18.8)]
    groups = {}
    for i in region:
        groups.setdefault(int(w[i]), []).append(int(i))
    nbr = {g: set() for g in groups}
    for a, b, c in w[T]:
        for p, q in ((a, b), (b, c), (c, a)):
            if p in nbr:
                nbr[p].add(int(q))
            if q in nbr:
                nbr[q].add(int(p))
    # each welded position's weights
    pos_w = {}
    for i in ids:
        g = int(w[i])
        if g in pos_w:
            continue
        v = m.vertices[int(i)]
        ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
        d = {}
        for b, x in zip(v[5], ws):
            if x > 0:
                d[b] = d.get(b, 0.0) + float(x)
        pos_w[g] = d
    for _ in range(rounds):
        new = {}
        for g in groups:
            acc = {b: 0.5 * x for b, x in pos_w[g].items()}
            ns = [n for n in nbr[g] if n in pos_w]
            for n in ns:
                for b, x in pos_w[n].items():
                    acc[b] = acc.get(b, 0.0) + 0.5 * x / len(ns)
            new[g] = acc
        pos_w.update(new)
    for g, members in groups.items():
        top = sorted(pos_w[g].items(), key=lambda t: -t[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        bones = [b for b, _ in top] + [0] * (4 - len(top))
        wts = [x / tot for _, x in top] + [0.0] * (4 - len(top))
        for i in members:
            v = list(m.vertices[i])
            v[4], v[5], v[6] = 2, bones, wts
            m.vertices[i] = tuple(v)
    write_pmx(path, m)
    print(f'  weights: smoothed over {len(groups)} skin positions round the shoulders and armpits')


def unfold_shoulders(path, angles=(100, 120), rings=2, rounds=6, passes=4):
    """Folds at the shoulders smoothed out of the weights. With the arm raised high
    (100-120 deg) lingguang's skin on the top of the shoulder and at the back of the
    armpit folds over -- its weights go from body to arm too abruptly there. Each pass
    raises both arms in a linear-blend pose of the model's own weights, finds the
    triangles that turn over, and smooths the weights on their points and `rings`
    rings round them (half own, half the neighbours', `rounds` times; points at one
    position kept identical), until no fold is left or it stops improving."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    T = np.concatenate([sl[k] for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back') if k in sl and len(sl[k])])
    names = [b['name'] for b in m.bones]
    par = [b['parent'] for b in m.bones]
    BP = np.array([b['pos'] for b in m.bones])

    def desc(root):
        out, grew = {root}, True
        while grew:
            grew = False
            for i, p in enumerate(par):
                if p in out and i not in out:
                    out.add(i)
                    grew = True
        return out
    moved = {s: desc(names.index(s + '腕')) for s in ('左', '右')}
    w = holefill.weld(V)
    ids = np.unique(T)
    # weights per welded position
    pos_w = {}
    for i in ids:
        g = int(w[i])
        if g not in pos_w:
            v = m.vertices[int(i)]
            ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
            pos_w[g] = {b: float(x) for b, x in zip(v[5], ws) if x > 0}
    nbr = {}
    for a, b, c in w[T]:
        for p, q in ((a, b), (b, c), (c, a)):
            nbr.setdefault(int(p), set()).add(int(q))
            nbr.setdefault(int(q), set()).add(int(p))
    G = w[T]

    def pose(deg):
        P = np.zeros((w.max() + 1, 3))
        P[w[ids]] = V[ids]
        for g, d in pos_w.items():
            p0 = V[ids[np.searchsorted(w[ids], g)]] if False else None
        Pg = {}
        rep = {}
        for i in ids:
            rep.setdefault(int(w[i]), int(i))
        for g, i in rep.items():
            x = V[i]
            acc, tot = np.zeros(3), 0.0
            for b, wt in pos_w[g].items():
                q = x
                for s, sg in (('左', 1), ('右', -1)):
                    if b in moved[s]:
                        a = np.radians(deg) * sg
                        cz, sz = np.cos(a), np.sin(a)
                        R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
                        o = BP[names.index(s + '腕')]
                        q = o + R @ (x - o)
                acc += wt * q
                tot += wt
            P[g] = acc / tot
        return P

    def folds():
        bad = set()
        P0 = np.zeros((w.max() + 1, 3))
        for i in ids:
            P0[w[i]] = V[i]
        n0 = np.cross(P0[G[:, 1]] - P0[G[:, 0]], P0[G[:, 2]] - P0[G[:, 0]])
        for deg in angles:
            P = pose(deg)
            n1 = np.cross(P[G[:, 1]] - P[G[:, 0]], P[G[:, 2]] - P[G[:, 0]])
            f = (n0 * n1).sum(1) < 0
            bad |= set(int(x) for x in np.unique(G[f]))
        return bad
    start = None
    for k in range(passes):
        bad = folds()
        if start is None:
            start = len(bad)
        if not bad:
            break
        zone = set(bad)
        for _ in range(rings):
            zone |= set(n for g in list(zone) for n in nbr.get(g, ()))
        for _ in range(rounds):
            new = {}
            for g in zone:
                acc = {b: 0.5 * x for b, x in pos_w[g].items()}
                ns = [n for n in nbr.get(g, ()) if n in pos_w]
                for n in ns:
                    for b, x in pos_w[n].items():
                        acc[b] = acc.get(b, 0.0) + 0.5 * x / len(ns)
                new[g] = acc
            pos_w.update(new)
        print(f'  unfold: pass {k + 1}, {len(bad)} folding points, {len(zone)} smoothed')
    left = folds()
    touched = 0
    for i in ids:
        g = int(w[i])
        top = sorted(pos_w[g].items(), key=lambda t: -t[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        v = list(m.vertices[int(i)])
        nb = [b for b, _ in top] + [0] * (4 - len(top))
        nw = [x / tot for _, x in top] + [0.0] * (4 - len(top))
        if (v[5], [round(x, 6) for x in v[6][:4]]) != (nb, [round(x, 6) for x in nw]):
            touched += 1
        v[4], v[5], v[6] = 2, nb, nw
        m.vertices[int(i)] = tuple(v)
    write_pmx(path, m)
    print(f'  unfold: folding points {start} -> {len(left)} (arms {angles} deg)')


def shoulder_helpers(path, reach=1.6):
    """A helper bone at each shoulder that turns half as far as the upper arm (MMD's
    付与, inherited rotation), and the skin where the shoulder blends from body to arm
    weighted to it. Raised high, an arm folded the skin on the top of the shoulder and
    at the back of the armpit over: in a linear blend the skin between body and arm
    takes a straight-line average of two rotations. Moved onto a bone that turns half
    way, it bends in two half steps. A point the arm moves by a (0..1, from 腕 alone)
    gives 2*min(a, 1-a) of itself to the helper, half taken from the arm and half
    from the body bones -- all of a point midway, nothing at either end."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    idx = {b['name']: i for i, b in enumerate(m.bones)}
    sl = holefill.slices(m)
    mats = [k for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back', QIPAO) if k in sl and len(sl[k])]
    ids = np.unique(np.concatenate([sl[k] for k in mats]))
    done = 0
    for side in ('左', '右'):
        arm, shoulder_c = idx[side + '腕'], m.bones[idx[side + '腕']]['parent']
        name = side + '腕補助'
        if name not in idx:
            m.bones.append(dict(name=name, name_en=('L' if side == '左' else 'R') + '_arm_helper',
                                pos=list(m.bones[arm]['pos']), parent=shoulder_c, layer=m.bones[arm]['layer'],
                                flag=274, tail_offset=[0.0, 0.0, 0.0], grant=(arm, 0.5)))
            idx[name] = len(m.bones) - 1
        h = idx[name]
        j = np.array(m.bones[arm]['pos'])
        near = ids[np.linalg.norm(V[ids] - j, axis=1) < reach]
        for i in near:
            v = list(m.vertices[int(i)])
            ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
            d = {}
            for b, x in zip(v[5], ws):
                if x > 0:
                    d[b] = d.get(b, 0.0) + float(x)
            a = d.get(arm, 0.0)
            body = sum(x for b, x in d.items() if b != arm and b != h)
            if a <= 0.0 or body <= 0.0:
                continue
            g = 2 * min(a, body)                    # all of a point midway, none at the ends
            take_a, take_b = min(a, g / 2), min(body, g / 2)
            d[arm] = a - take_a
            for b in list(d):
                if b != arm and b != h:
                    d[b] -= take_b * d[b] / body
            d[h] = d.get(h, 0.0) + take_a + take_b
            top = sorted(((b, x) for b, x in d.items() if x > 1e-6), key=lambda t: -t[1])[:4]
            tot = sum(x for _, x in top)
            v[4] = 2
            v[5] = [b for b, _ in top] + [0] * (4 - len(top))
            v[6] = [x / tot for _, x in top] + [0.0] * (4 - len(top))
            m.vertices[int(i)] = tuple(v)
            done += 1
    write_pmx(path, m)
    print(f'  shoulders: half-turn helper bones at both shoulders; {done} skin and cloth points share onto them')


COLLAR_SIDE = 1.15      # the neckline's sides, this far from the neck (makima-dress's)
COLLAR_MARGIN = 0.15    # the new neck reaches this far past the neckline, under the cloth
NECK_X = 0.98           # ... and this far to each side, where her shoulder begins (under the cloth)
COLLAR_Y = 18.38        # where the sides cross the shoulders (makima-dress's)
COLLAR_V = 17.88        # the bottom of the V in front


def collar_line():
    """makima-dress's neckline (`dressgen.neck_field`: a U down the front to a sharp V,
    a shallow U across the back) with its sides drawn in to the qipao's collar base
    corners, where the stand-up collar meets the shoulders."""
    import dressgen
    dressgen.NECK_W = COLLAR_SIDE
    dressgen.BACK_DEPTH = 0.25


def neck_yz(path, margin=COLLAR_MARGIN):
    """One whole neck from 英招 (英招泳装) inside the neckline. lingguang has no skin
    under where her collar was and paints the collar into what she has; 英招's neck and
    upper chest are whole bare skin on a clean sheet, on the same body -- its neck ends
    at the top in the same 22-point ring where Makima's head sits. Everything of hers
    inside the neckline and `margin` past it (her skin, her back skin) comes off;
    英招's, moved so its top ring lands on hers, goes in -- the joins all under the
    cloth. Its weights come by bone name; its small holes at the back of the neck are
    closed; its sheet is matched to her tone and it takes her skin's shading."""
    import dressgen
    from PIL import Image
    from surface import Mesh
    m = PMX(path)
    d = PMX(YZ)
    V = np.array([v[0] for v in m.vertices])
    DV = np.array([v[0] for v in d.vertices])
    sl = holefill.slices(m)
    dsl = holefill.slices(d)
    top = lambda W, T: max([L for L in holefill.boundary_loops(W, T) if W[L][:, 1].mean() > 19.2], key=len)
    DV = DV + (V[top(V, sl['皮肤1'])].mean(0) - DV[top(DV, dsl['skin'])].mean(0))
    # the neck and the middle of the upper chest only: her own shoulders, outside |x|
    # NECK_X, stay hers (英招's are another shape, and conformed they folded)
    inside = lambda C: (dressgen.neck_field(m, C) > -margin) & (C[:, 1] > 16.9) & (C[:, 1] < 19.95) & (np.abs(C[:, 0]) < NECK_X)
    removed = 0
    for k in ('皮肤1', 'skin_back', 'dress_back'):
        if k in sl and len(sl[k]):
            T = holefill.slices(m)[k]
            off = inside(V[T].mean(1))
            removed += int(off.sum())
            _set(m, k, T[~off])
    # 英招's piece taken wider than the hole cut in her skin, so it always covers it
    # (its shoulders sit differently from hers); the overlap lies under the cloth
    wide = lambda C: (dressgen.neck_field(m, C) > -(margin + 0.25)) & (C[:, 1] > 16.9) & (C[:, 1] < 19.95) & (np.abs(C[:, 0]) < NECK_X + 0.08)
    D = dsl['skin']
    take = {'skin': D[wide(DV[D].mean(1))]}
    took, sewn = holefill.transplant(m, d, Mesh(DV, take['skin']), take, ['皮肤1', 'skin_back', 'dress_back'], limit=0.3)
    N = np.asarray(took['skin'], int).reshape(-1, 3)
    # 英招's neck skin is cut all the way round where its choker sat (y 18.58-18.76):
    # the ring above and the ring below are sewn to each other, not each fanned shut
    W = np.array([v[0] for v in m.vertices])
    extra = []
    rings = sorted([L for L in holefill.boundary_loops(W, N)
                    if abs(W[L][:, 0].mean()) < 0.1 and 18.3 < W[L][:, 1].mean() < 19.0 and np.ptp(W[L], 0).max() < 1.0],
                   key=lambda L: W[L][:, 1].mean())
    sewn_rings = set()
    if len(rings) >= 2:
        A, B = [int(i) for i in rings[0]], [int(i) for i in rings[1]]
        c = W[A + B].mean(0)
        up = np.array([0.0, 1.0, 0.0])
        turn = lambda L: np.cross(W[L[0]] - c, W[L[len(L) // 4]] - c) @ up
        if np.sign(turn(A)) != np.sign(turn(B)):
            B = B[::-1]
        j = int(np.argmin(np.linalg.norm(W[B] - W[A[0]], axis=1)))
        B = B[j:] + B[:j]
        band = holefill._bridge(A, B, W)
        P_ = W[np.array(band)]
        fn = np.cross(P_[:, 1] - P_[:, 0], P_[:, 2] - P_[:, 0])
        out = P_.mean(1) - c
        out[:, 1] = 0
        if (fn * out).sum() < 0:
            band = [[a, cc, b] for a, b, cc in band]
        extra += band
        sewn_rings = {tuple(sorted(rings[0])), tuple(sorted(rings[1]))}
        print(f'  neck: the choker band sewn shut, ring to ring ({len(A)} to {len(B)} points)')
    for L in holefill.boundary_loops(W, N):
        if tuple(sorted(L)) in sewn_rings:
            continue
        P = W[L]
        # its own holes: the slots its swimsuit straps passed through at the back of the
        # shoulders (1.1 long) and smaller ones
        if len(L) > 16 or np.ptp(P, 0).max() > 1.3 or P[:, 1].mean() > 19.2:
            continue
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        W = np.array([v[0] for v in m.vertices])
        L = [int(i) for i in L]
        n_ = np.array([m.vertices[i][1] for i in L]).mean(0)
        extra += [(a, c, b) if np.cross(W[b] - W[a], W[c] - W[a]) @ n_ < 0 else (a, b, c)
                  for a, b, c in [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]]
    if extra:
        N = np.concatenate([N, np.array(extra, int)])
    base = os.path.dirname(path)
    proto = next(x for x in d.materials if x['name'] == 'skin')
    src = os.path.join(os.path.dirname(YZ), d.textures[proto['tex']].replace(chr(92), '/'))
    pic = np.array(Image.open(src).convert('RGBA')).astype(float)

    def tone(im, uvs):
        h_, w_ = im.shape[:2]
        cc = im[(uvs[:, 1] % 1 * h_).astype(int).clip(0, h_ - 1), (uvs[:, 0] % 1 * w_).astype(int).clip(0, w_ - 1)][:, :3]
        sk = (cc[:, 0] > 165) & (cc[:, 0] > cc[:, 2] + 18) & (cc[:, 1] > 115)
        return np.median(cc[sk], axis=0)
    xa = next(x for x in m.materials if x['name'] == '皮肤1')
    hers_img = np.array(Image.open(os.path.join(base, m.textures[xa['tex']].replace(chr(92), '/'))).convert('RGB')).astype(float)
    UVm = np.array([v[2] for v in m.vertices])
    S1 = np.unique(holefill.slices(m)['皮肤1'])
    hers = tone(hers_img, UVm[S1[np.abs(V[S1, 1] - 17.8) < 0.8]])
    DUV = np.array([v[2] for v in d.vertices])
    theirs = tone(pic, DUV[np.unique(take['skin'])])
    pic[..., :3] = np.clip(pic[..., :3] * (hers / np.maximum(theirs, 1)), 0, 255)
    dst = 'yz_neck_' + os.path.basename(src)
    Image.fromarray(pic.astype(np.uint8)).save(os.path.join(base, 'textures', dst))
    rel = 'textures' + chr(92) + dst
    if rel not in m.textures:
        m.textures.append(rel)
    new = dict(xa)
    new['name'] = new['name_en'] = '皮肤_neck'
    new['tex'] = m.textures.index(rel)
    new['fcount'] = len(N) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + N.ravel().tolist()
    write_pmx(path, m)
    print(f'  neck: {removed} of her triangles inside the neckline off; the 英招 neck in ({len(N)} triangles, '
          f'{len(extra)} closing its holes), {sewn} sewn; tone {np.round(theirs).tolist()} matched to hers {np.round(hers).tolist()}')


def fit_neck(path, margin=0.03, reach=0.8, rounds=8):
    """The new neck kept under the qipao. 英招's upper chest is fuller than lingguang's,
    so where the qipao covers it, it stood out through the cloth in teeth along the
    neckline. Every point of it that lies under the qipao (its nearest cloth point not
    on an open edge) and is not `margin` inside is moved in along the cloth's normal;
    the moves are then smoothed over the piece so no dent shows."""
    from scipy.spatial import cKDTree
    from surface import Mesh
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    N = np.array([v[1] for v in m.vertices])
    sl = holefill.slices(m)
    Q = sl[QIPAO]
    rim = np.unique(np.concatenate(holefill.boundary_loops(V, Q)))
    edge = cKDTree(V[rim])
    mesh = Mesh(V, Q)
    T = sl['皮肤_neck']
    ids = np.unique(T)
    d, tri, bary = mesh.closest(V[ids])
    f = Q[tri]
    foot = (V[f] * bary[:, :, None]).sum(1)
    n = (N[f] * bary[:, :, None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    sg = ((V[ids] - foot) * n).sum(1)
    # under the cloth: below the neckline (the opening is above it)
    import dressgen
    under = (d < reach) & (dressgen.neck_field(m, V[ids]) < -0.01)
    D = np.zeros((len(ids), 3))
    need = under & (sg > -margin)
    D[need] = -n[need] * (sg[need] + margin)[:, None]
    # smooth the moves over the piece, never letting a needed move shrink
    pos = {int(i): k for k, i in enumerate(ids)}
    nbr = [set() for _ in ids]
    for a, b, c in T:
        for p, q in ((a, b), (b, c), (c, a)):
            nbr[pos[int(p)]].add(pos[int(q)])
            nbr[pos[int(q)]].add(pos[int(p)])
    for _ in range(rounds):
        S = np.array([D[list(js)].mean(0) if js else D[k] for k, js in enumerate(nbr)])
        keep = np.linalg.norm(D, axis=1) >= np.linalg.norm(S, axis=1)
        D = np.where((need & keep)[:, None], D, 0.5 * D + 0.5 * S)
    for k, i in enumerate(ids):
        v = list(m.vertices[int(i)])
        v[0] = [float(x) for x in V[i] + D[k]]
        m.vertices[int(i)] = tuple(v)
    write_pmx(path, m)
    print(f'  neck: {int(need.sum())} points of the new neck moved under the qipao (largest {np.linalg.norm(D, axis=1).max():.3f})')


def smooth_neck(path, lo=18.35, hi=19.0, rounds=20, lam=0.5, mu=-0.53):
    """The new neck's throat smoothed. 英招's neck is cut round where its choker sat and
    the ring below is wider than the ring above: sewn together they made a ridge at
    the front of the throat, like an Adam's apple. Taubin's two-step smoothing (it
    does not shrink) over welded points between `lo` and `hi`, its open edges held."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)['皮肤_neck']
    w = holefill.weld(V)
    rim = set(int(w[i]) for L in holefill.boundary_loops(V, T) for i in L)
    ids = np.unique(T)
    P = {}
    for i in ids:
        P[int(w[i])] = V[i]
    move = [g for g in P if lo < P[g][1] < hi and g not in rim]
    nbr = {g: set() for g in move}
    for a, b, c in w[T]:
        for p, q in ((a, b), (b, c), (c, a)):
            if p in nbr:
                nbr[p].add(int(q))
            if q in nbr:
                nbr[q].add(int(p))
    for _ in range(rounds):
        for f in (lam, mu):
            D = {g: np.mean([P[n] for n in nbr[g]], axis=0) - P[g] for g in move if nbr[g]}
            for g, dv in D.items():
                P[g] = P[g] + f * dv
    for i in ids:
        g = int(w[i])
        if g in nbr:
            v = list(m.vertices[int(i)])
            v[0] = [float(x) for x in P[g]]
            m.vertices[int(i)] = tuple(v)
    holefill.renormal(m, T, ids)
    write_pmx(path, m)
    print(f'  neck: throat smoothed over {len(move)} points ({lo}-{hi})')


def conform_neck(path, inner=0.5, blend=0.25, under=0.03):
    """The new neck's shoulders and upper chest laid on lingguang's: 英招's are higher and
    squarer, and inside a wide neckline they showed as boxy steps against the qipao's
    edge. Before the collar is cut, every point of the piece further than `inner` from
    the neck's axis (blended in over `blend`) is moved to `under` beneath the qipao --
    her body's shape -- so the cloth's cut edge sits on it as on makima-dress. The neck
    column itself stays 英招's."""
    from surface import Mesh
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    N = np.array([v[1] for v in m.vertices])
    sl = holefill.slices(m)
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    Q = sl[QIPAO]
    # not the stand-up collar (it is cut away next): its wall drew points onto it
    cq = V[Q].mean(1)
    Q = Q[~((cq[:, 1] > 18.4) & (np.hypot(cq[:, 0] - nk[0], cq[:, 2] - nk[2]) < 0.65))]
    mesh = Mesh(V, Q)
    ids = np.unique(sl['皮肤_neck'])
    r = np.hypot(V[ids, 0] - nk[0], V[ids, 2] - nk[2])
    k = np.clip((r - inner) / blend, 0, 1)
    k = k * k * (3 - 2 * k)
    k[V[ids, 1] > 19.0] = 0.0
    # only where it meets or goes under the cloth's edge: inside the opening 英招's own
    # smooth shape stays (the qipao's shoulder top is uneven, and followed, it folded)
    import dressgen
    e = np.clip((0.15 - dressgen.neck_field(m, V[ids])) / 0.2, 0, 1)
    k = k * e * e * (3 - 2 * e)
    d, tri, bary = mesh.closest(V[ids])
    f = Q[tri]
    foot = (V[f] * bary[:, :, None]).sum(1)
    n = (N[f] * bary[:, :, None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    target = foot - under * n
    P = V[ids] * (1 - k[:, None]) + target * k[:, None]
    for i, p in zip(ids, P):
        v = list(m.vertices[int(i)])
        v[0] = [float(x) for x in p]
        m.vertices[int(i)] = tuple(v)
    holefill.renormal(m, sl['皮肤_neck'], ids)
    write_pmx(path, m)
    print(f'  neck: shoulders and upper chest laid under the qipao ({int((k > 0).sum())} points, largest move {np.linalg.norm(P - V[ids], axis=1).max():.3f})')


MD = M + 'makima-dress/makima-dress.pmx'
_MDF = {}


def md_neck_field(m, C):
    """makima-dress's own neckline, carried onto this model: the edge where its skin
    meets its black top (a 62-point loop round the neck), moved by the difference of
    the two 首 bones. A point is measured on makima-dress's body (its nearest point
    there): how far from that edge, positive on the skin side, negative on the black.
    Its formula drew a different line on the qipao's flatter, higher chest; this is
    the line itself."""
    from scipy.spatial import cKDTree
    from surface import Mesh
    if 'mesh' not in _MDF:
        d = PMX(MD)
        DB = {b['name']: np.array(b['pos']) for b in d.bones}
        MB = {b['name']: np.array(b['pos']) for b in m.bones}
        DV = np.array([v[0] for v in d.vertices]) + (MB['首'] - DB['首'])
        sl = holefill.slices(d)
        near = lambda T: T[(DV[T].mean(1)[:, 1] > 16.3) & (np.abs(DV[T].mean(1)[:, 0]) < 2.2)]
        S, D = near(sl['skin']), np.concatenate([near(sl['dress_top']), near(sl['dress_cloth'])])
        loop = max([L for L in holefill.boundary_loops(DV, S) if np.ptp(DV[L], 0).max() > 1.0 and DV[L][:, 1].min() > 17.0], key=len)
        P = DV[loop]
        s_ = np.linspace(0, 1, 12, endpoint=False)[:, None]
        pts = np.concatenate([P[i] + (P[(i + 1) % len(P)] - P[i]) * s_ for i in range(len(P))])
        _MDF['mesh'] = Mesh(DV, np.concatenate([S, D]))
        _MDF['skin'] = np.r_[np.ones(len(S), bool), np.zeros(len(D), bool)]
        _MDF['edge'] = cKDTree(pts)
    _, tri, bary = _MDF['mesh'].closest(C)
    foot = (_MDF['mesh'].V[_MDF['mesh'].F[tri]] * bary[:, :, None]).sum(1)
    dist = _MDF['edge'].query(foot)[0]
    f = np.where(_MDF['skin'][tri], dist, -dist)
    return np.where(C[:, 1] < 17.0, -1.0, f)


NL_W = 0.95          # the neckline reaches this far to each side (makima-dress's, about 1.0)
NL_SIDE = 18.4       # its height there, on the qipao's shoulder top
NL_U = 18.05         # the bottom of the front's U, before the V (shallow: 0.25 below the sides)
NL_P = 2.6           # how the U rises: flat across the middle, up near the sides
NL_V = 17.80         # the bottom of the V (0.25 below the U)
NL_V_W = 0.1         # the V's half-width at the top: narrow and sharp
NL_BACK = 0.12       # how far the back's U dips below the sides


def cut_field(m, C):
    """The neckline drawn as it is seen: in front a U from the shoulders (NL_SIDE at
    NL_W to each side) down to NL_U, with a sharp V at the centre down to NL_V; behind a
    shallow U, NL_BACK deep. Positive above the line (the opening), negative below and
    beyond the sides. Drawn as a height over x for each side of the body, it stays a
    clean U and V whatever the chest under it is like -- the formula that measured
    distance round the neck drew a flat line on the qipao's chest."""
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    x, y, z = C[:, 0] - nk[0], C[:, 1], C[:, 2] - nk[2]
    t = np.clip(np.abs(x) / NL_W, 0, 1)
    past = np.maximum(np.abs(x) - NL_W, 0) * 3.0     # beyond the sides it keeps rising: no wall
    front = NL_U + (NL_SIDE - NL_U) * t ** NL_P - (NL_U - NL_V) * np.clip(1 - np.abs(x) / NL_V_W, 0, 1) + past
    back = NL_SIDE - NL_BACK * (1 - t ** 2) + past
    phi = np.arctan2(x, -z)
    u = np.clip((np.cos(phi) + 0.25) / 0.5, 0, 1)
    u = u * u * (3 - 2 * u)
    edge = u * front + (1 - u) * back
    f = y - edge
    return np.where(y < 17.0, -1.0, f)


def close_neck(path):
    """The last holes in the new neck closed, after it has been laid on her body: the
    slots 英招's swimsuit straps ran through over each shoulder, and small ones at the
    back of the neck. Each is fanned from its own centre; the ring at the top, where
    the head sits, is left."""
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    T = holefill.slices(m)['皮肤_neck']
    new = []
    for L in holefill.boundary_loops(V, T):
        P = V[L]
        if P[:, 1].mean() > 19.2 or np.ptp(P, 0).max() > 1.4 or len(L) > 48:
            continue
        ev = np.linalg.svd(P - P.mean(0), compute_uv=False)
        if len(L) >= 8 and ev[0] > 3.0 * ev[1]:
            # long and thin (a strap's slot): zipped shut, side to side, like a seam
            L = [int(i) for i in L]
            Dm = np.linalg.norm(P[:, None] - P[None], axis=2)
            i0, j0 = np.unravel_index(np.argmax(Dm), Dm.shape)
            i0, j0 = min(i0, j0), max(i0, j0)
            A, B = L[i0:j0 + 1], (L[j0:] + L[:i0 + 1])[::-1]
            W = np.array([v[0] for v in m.vertices])
            dd = lambda p, q: float(np.linalg.norm(W[p] - W[q]))
            ia = ib = 0
            zip_ = []
            while ia < len(A) - 1 or ib < len(B) - 1:
                if ib >= len(B) - 1 or (ia < len(A) - 1 and dd(A[ia + 1], B[ib]) <= dd(A[ia], B[ib + 1])):
                    zip_.append((A[ia], A[ia + 1], B[ib]))
                    ia += 1
                else:
                    zip_.append((A[ia], B[ib + 1], B[ib]))
                    ib += 1
            n_ = np.array([m.vertices[i][1] for i in L]).mean(0)
            new += [(a, c, b) if np.cross(W[b] - W[a], W[c] - W[a]) @ n_ < 0 else (a, b, c) for a, b, c in zip_]
            continue
        m.vertices.append(holefill.mix(m, L, np.ones(len(L))))
        ci = len(m.vertices) - 1
        v = list(m.vertices[ci])
        v[0] = [float(x) for x in P.mean(0)]
        m.vertices[ci] = tuple(v)
        W = np.array([v[0] for v in m.vertices])
        L = [int(i) for i in L]
        n_ = np.array([m.vertices[i][1] for i in L]).mean(0)
        new += [(a, c, b) if np.cross(W[b] - W[a], W[c] - W[a]) @ n_ < 0 else (a, b, c)
                for a, b, c in [(L[j], L[(j + 1) % len(L)], ci) for j in range(len(L))]]
    if new:
        T = np.concatenate([T, np.array(new, int)])
        _set(m, '皮肤_neck', T)
        holefill.renormal(m, T, np.unique(np.array(new)))
    write_pmx(path, m)
    print(f'  neck: {len(new)} triangles close its last holes')


def shoulder_join(path, margin=0.05):
    """The new neck joined to her shoulders in one clean seam. The piece stops at |x|
    NECK_X and her own shoulders begin there; both were cut along triangles, so inside
    the opening the join was teeth and gaps. Now both are cut along the same planes,
    |x| = NECK_X (her skin keeps the outside, the piece the inside), and on each side
    the two edges -- the parts of them inside the neckline, and `margin` past it --
    are zipped together front to back over the shoulder. The zip is drawn with the
    piece's sheet: her edge points are copied for it with the piece's nearest texture
    places."""
    import dressgen
    from scipy.spatial import cKDTree
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    f_side = lambda W: np.abs(W[:, 0]) - NECK_X
    zone = lambda C: (C[:, 1] > 17.3) & (C[:, 1] < 19.3) & (np.abs(np.abs(C[:, 0]) - NECK_X) < 0.4)
    # her skin: the part inside the planes, in the zone, goes (the piece is there)
    for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back'):
        sl = holefill.slices(m)
        if k not in sl or not len(sl[k]):
            continue
        T = sl[k]
        z = zone(V[T].mean(1))
        V = np.array([v[0] for v in m.vertices])
        inner, outer, _, _ = dressgen.split_along(m, T[z], f_side(np.array([v[0] for v in m.vertices])), [])
        V = np.array([v[0] for v in m.vertices])
        ci = V[np.asarray(inner, int).reshape(-1, 3)].mean(1) if len(inner) else np.zeros((0, 3))
        drop = (dressgen.neck_field(m, ci) > -0.4) if len(ci) else np.zeros(0, bool)
        keep_inner = np.asarray(inner, int).reshape(-1, 3)[~drop]
        _set(m, k, np.concatenate([T[~z], np.asarray(outer, int).reshape(-1, 3), keep_inner]))
    # the piece: the part outside the planes goes
    N = holefill.slices(m)['皮肤_neck']
    V = np.array([v[0] for v in m.vertices])
    inner, outer, _, _ = dressgen.split_along(m, N, f_side(V), [])
    _set(m, '皮肤_neck', inner)
    # zip, side by side
    V = np.array([v[0] for v in m.vertices])
    UV = np.array([v[2] for v in m.vertices])
    sl = holefill.slices(m)
    her = np.concatenate([sl[k] for k in ('皮肤1', 'dress_top', 'skin_back', 'dress_back') if k in sl and len(sl[k])])
    P_ = np.asarray(inner, int).reshape(-1, 3)
    on_plane = lambda ids: ids[np.abs(f_side(V[ids])) < 1e-4]
    edge_of = lambda T: np.unique(np.concatenate(holefill.boundary_loops(V, T))) if len(T) else np.array([], int)
    hers_e, piece_e = on_plane(edge_of(her)), on_plane(edge_of(P_))
    piece_tree = cKDTree(V[piece_e]) if len(piece_e) else None
    zip_all = []
    for s in (1, -1):
        A = [int(i) for i in hers_e if np.sign(V[i, 0]) == s and dressgen.neck_field(m, V[i][None])[0] > -margin]
        B = [int(i) for i in piece_e if np.sign(V[i, 0]) == s and dressgen.neck_field(m, V[i][None])[0] > -margin]
        if len(A) < 2 or len(B) < 2:
            continue
        c = V[A + B].mean(0)
        key = lambda i: np.arctan2(V[i, 1] - c[1] + 1.0, V[i, 2] - c[2])
        A, B = sorted(A, key=key), sorted(B, key=key)
        dup = {}
        for i in A:
            v = list(m.vertices[i])
            v[2] = list(m.vertices[int(piece_e[piece_tree.query(V[i])[1]])][2])
            m.vertices.append(tuple(v))
            dup[i] = len(m.vertices) - 1
        A = [dup[i] for i in A]
        W = np.array([v[0] for v in m.vertices])
        dd = lambda p, q: float(np.linalg.norm(W[p] - W[q]))
        ia = ib = 0
        z_ = []
        while ia < len(A) - 1 or ib < len(B) - 1:
            if ib >= len(B) - 1 or (ia < len(A) - 1 and dd(A[ia + 1], B[ib]) <= dd(A[ia], B[ib + 1])):
                z_.append([A[ia], A[ia + 1], B[ib]]); ia += 1
            else:
                z_.append([A[ia], B[ib + 1], B[ib]]); ib += 1
        z_ = np.array(z_, int)
        fn = np.cross(W[z_[:, 1]] - W[z_[:, 0]], W[z_[:, 2]] - W[z_[:, 0]])
        up = W[z_].mean(1) - np.array([0.0, 17.0, W[:, 2].mean()])
        z_ = np.where(((fn * up).sum(1) < 0)[:, None], z_[:, [0, 2, 1]], z_)
        zip_all.append(z_)
        print(f'  neck: {"left" if s > 0 else "right"} shoulder zipped ({len(A)} to {len(B)} points, {len(z_)} triangles)')
    if zip_all:
        P2 = np.concatenate([holefill.slices(m)['皮肤_neck']] + zip_all)
        _set(m, '皮肤_neck', P2)
        holefill.renormal(m, P2, np.unique(np.concatenate(zip_all)))
    write_pmx(path, m)


COLLAR_BASE = 18.45     # the stand-up collar rises from the yoke here
COLLAR_R = 0.65         # ... within this radius of the neck
YOKE_ROUNDS = 20        # how smooth the skin of the yoke is made
COLLAR_WALL = 0.5       # the collar's wall stands this far from the neck
COLLAR_SLOPE = 1.0      # the cut rises this much for each unit further out
NECK_STRIP = 0.15       # the black this far outside the neckline is smoothed with the skin
COLUMN_FOOT = 18.83     # the neck's foot, at its axis ...
COLUMN_TILT = 0.26      # ... rising this much for each unit toward the back


def ring_bridge(W, A, B, axis_c, up=np.array([0.0, 1.0, 0.0])):
    """Two closed rings sewn to each other, facing out from `axis_c`."""
    turn = lambda L: np.cross(W[L[0]] - axis_c, W[L[len(L) // 4]] - axis_c) @ up
    if np.sign(turn(A)) != np.sign(turn(B)):
        B = B[::-1]
    j = int(np.argmin(np.linalg.norm(W[B] - W[A[0]], axis=1)))
    B = B[j:] + B[:j]
    band = holefill._bridge(A, B, W)
    P = W[np.array(band)]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    out = P.mean(1) - axis_c
    out[:, 1] = 0
    if (fn * out).sum() < 0:
        band = [[a, c, b] for a, b, c in band]
    return band


def smooth_yoke(m, T, rounds=YOKE_ROUNDS, lam=0.5, mu=-0.53, moving=None, slide=None):
    """The skin of the yoke made smooth. Under the stand-up collar the qipao was never
    meant to be seen, and its creases came out as facets in the skin. Taubin rounds
    (one forward, one back, so it does not shrink) on its inner points, each moved only
    along its normal so the points do not slide; welded by place, so the copies at a
    seam move together; every point on an edge -- the neckline the black shares, the
    ring the neck stands on, the shoulders' edges -- held."""
    from collections import Counter
    W = np.array([v[0] for v in m.vertices])
    w = holefill.weld(W)
    Tw = w[T]
    Tw = Tw[(Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])]
    ec = Counter()
    for a, b, c in Tw:
        for p_, q_ in ((a, b), (b, c), (c, a)):
            ec[(min(p_, q_), max(p_, q_))] += 1
    held = {x for e, n in ec.items() if n == 1 for x in e}
    nb = {}
    for (p_, q_) in ec:
        nb.setdefault(p_, set()).add(q_)
        nb.setdefault(q_, set()).add(p_)
    first = {}
    for i, x in enumerate(w):
        first.setdefault(int(x), i)
    free = np.array(sorted(i for i in nb if i not in held), int)
    if moving is not None and len(free):
        free = free[moving(W[[first[int(i)] for i in free]])]
    if not len(free):
        return 0
    P = {int(x): W[first[int(x)]].copy() for x in nb}
    lists = {int(i): np.array(sorted(nb[i]), int) for i in free}
    sliding = set()
    if slide is not None and len(free):
        sliding = set(int(i) for i in free[slide(np.array([P[int(i)] for i in free]))])
    for _ in range(rounds):
        for fct in (lam, mu):
            # normals from the faces as they now are
            Pa = np.array([P[int(x)] for x in Tw.ravel()]).reshape(-1, 3, 3)
            fn = np.cross(Pa[:, 1] - Pa[:, 0], Pa[:, 2] - Pa[:, 0])
            acc = {}
            for k in range(3):
                for x, n_ in zip(Tw[:, k], fn):
                    acc[int(x)] = acc.get(int(x), 0) + n_
            D = {}
            for i, L in lists.items():
                n_ = acc[i] / (np.linalg.norm(acc[i]) + 1e-12)
                # each neighbour weighed by how near it is: where fine triangles meet
                # coarse ones, an even mean pushed the points in and out in a crumple
                Q_ = np.array([P[int(j)] for j in L])
                wt = 1.0 / np.maximum(np.linalg.norm(Q_ - P[i], axis=1), 1e-6)
                d = (Q_ * wt[:, None]).sum(0) / wt.sum() - P[i]
                D[i] = fct * (d if i in sliding else (d @ n_) * n_)
            for i, d in D.items():
                P[i] = P[i] + d
    moved = 0.0
    freeset = set(int(i) for i in free)
    for i in range(len(m.vertices)):
        x = int(w[i])
        if x in freeset:
            v = list(m.vertices[i])
            moved = max(moved, float(np.linalg.norm(np.array(v[0]) - P[x])))
            v[0] = [float(c) for c in P[x]]
            m.vertices[i] = tuple(v)
    print(f'  collar: the yoke smoothed, {len(free)} points ({len(held)} on its edges held), largest move {moved:.3f}')
    return len(free)


def fit_yoke(m, T, moving=None, k=16, passes=2):
    """The yoke's inner points laid on a smooth surface fitted round each of them: the k
    nearest points of the yoke (by place, not by edge), weighed by nearness, fitted
    with a quadric over their own plane, and the point moved along that plane's normal
    onto it. Smoothing by edges took the uneven mesh -- fine triangles along the
    neckline against the coarse cloth beyond -- for shape, and left a crumple where
    they meet; a fit by place does not see the triangles at all."""
    from collections import Counter
    from scipy.spatial import cKDTree
    W = np.array([v[0] for v in m.vertices])
    w = holefill.weld(W)
    Tw = w[T]
    Tw = Tw[(Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])]
    ec = Counter()
    for a, b, c in Tw:
        for p_, q_ in ((a, b), (b, c), (c, a)):
            ec[(min(p_, q_), max(p_, q_))] += 1
    held = {x for e, n in ec.items() if n == 1 for x in e}
    first = {}
    for i, x in enumerate(w):
        first.setdefault(int(x), i)
    groups = np.unique(Tw)
    P = W[[first[int(g)] for g in groups]].copy()
    free = np.array([j for j, g in enumerate(groups) if int(g) not in held])
    if moving is not None and len(free):
        free = free[moving(P[free])]
    moved = np.zeros(len(P))
    for _ in range(passes):
        tree = cKDTree(P)
        new = P.copy()
        for j in free:
            d, nb = tree.query(P[j], k=k)
            Q = P[nb] - P[j]
            h = max(d.max(), 1e-6)
            wt = np.exp(-2.0 * (d / h) ** 2)
            c = (Q * wt[:, None]).sum(0) / wt.sum()
            _, _, vt = np.linalg.svd((Q - c) * np.sqrt(wt)[:, None])
            u, v, n = vt[0], vt[1], vt[2]
            x, y, z = Q @ u, Q @ v, Q @ n
            A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
            sw = np.sqrt(wt)
            coef = np.linalg.lstsq(A * sw[:, None], z * sw, rcond=None)[0]
            new[j] = P[j] + coef[0] * n
        moved = np.maximum(moved, np.linalg.norm(new - P, axis=1))
        P = new
    at = {int(g): j for j, g in enumerate(groups)}
    fs = set(int(j) for j in free)
    for i in range(len(m.vertices)):
        j = at.get(int(w[i]))
        if j is not None and j in fs:
            v = list(m.vertices[i])
            v[0] = [float(c) for c in P[j]]
            m.vertices[i] = tuple(v)
    print(f'  collar: the yoke laid on a fitted surface, {len(free)} points, largest move {moved.max():.3f}')


def flip_slivers(m, T, passes=8):
    """The yoke's triangles made even by turning edges (Delaunay): wherever the two
    corners facing an inner edge add up to more than a half turn, the edge is turned to
    join them instead, so long thin triangles -- where the fine strip along the neckline
    meets the coarse cloth -- become fuller ones. No point moves; the shading, smeared
    along the slivers in streaks, follows the surface again. An edge is turned only
    where both its triangles share it by index (not across a texture seam) and the two
    new triangles face the way the old ones did."""
    W = np.array([v[0] for v in m.vertices])
    T = [list(map(int, t)) for t in T]
    nrm = lambda t: np.cross(W[t[1]] - W[t[0]], W[t[2]] - W[t[0]])
    ang = lambda p, a, b: np.arccos(np.clip(np.dot(W[a] - W[p], W[b] - W[p]) /
                                           (np.linalg.norm(W[a] - W[p]) * np.linalg.norm(W[b] - W[p]) + 1e-12), -1, 1))
    total = 0
    for _ in range(passes):
        edges = {}
        for f, (a, b, c) in enumerate(T):
            for p_, q_, r_ in ((a, b, c), (b, c, a), (c, a, b)):
                edges.setdefault((p_, q_), (f, r_))
        done = set()
        flips = 0
        for (a, b), (f1, c) in list(edges.items()):
            if (b, a) not in edges or f1 in done:
                continue
            f2, d = edges[(b, a)]
            if f2 in done or c == d or (c, d) in edges or (d, c) in edges:
                continue
            if ang(c, a, b) + ang(d, a, b) <= np.pi + 1e-3:
                continue
            n0 = nrm(T[f1]) + nrm(T[f2])
            t1, t2 = [a, d, c], [b, c, d]
            n1, n2 = nrm(t1), nrm(t2)
            if n1 @ n0 <= 0 or n2 @ n0 <= 0:
                continue
            u0 = n0 / (np.linalg.norm(n0) + 1e-12)
            if min(n1 @ u0 / (np.linalg.norm(n1) + 1e-12), n2 @ u0 / (np.linalg.norm(n2) + 1e-12)) < 0.8:
                continue
            T[f1], T[f2] = t1, t2
            done.update((f1, f2))
            flips += 1
        total += flips
        if not flips:
            break
    print(f'  collar: {total} edges of the yoke turned to even its triangles')
    return np.array(T, int)


NECK_LOOPS = 2          # Loop subdivisions of the neck column and its band
# the neck and yoke whose shape hers takes: the original makima-dress (selene's body),
# kept in backups since public/models/makima-dress became this build
REF_MODEL = 'backups/makima-dress/2026-11-06_selene-dress_original/model/makima-dress.pmx'
REF_BLEND = 0.25        # over this far from the neckline the skin goes from that shape to the qipao's
REF_FACE = 0.08         # ... and from where the neck is laid on her face
REF_STEPS = 4           # steps it is carried onto that shape in
REF_EVEN = 30           # rounds each step's movement is evened out over the mesh


def phong_closest(PV, PN, T, X, alpha=0.75):
    """The closest points to X on the surface T (points PV, normals PN), taken on its
    Phong-tessellated curve rather than its flat faces (Boubekeur and Alexa): the
    surface through the same points, bent to the normals there, so a coarse mesh gives
    a round shape and not its facets. With the normals there, interpolated."""
    from surface import Mesh
    _, ti, bc = Mesh(PV, T).closest(X)
    P, N = PV[T[ti]], PN[T[ti]]
    q = np.einsum('ij,ijk->ik', bc, P)
    pi = q[:, None, :] - ((q[:, None, :] - P) * N).sum(2)[:, :, None] * N
    p = (1 - alpha) * q + alpha * np.einsum('ij,ijk->ik', bc, pi)
    n = np.einsum('ij,ijk->ik', bc, N)
    return p, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def reshape_to_reference(m, T):
    """The skin of the neck and yoke (triangles T) given makima-dress's shape. The head
    is the same mesh in the same place over its neck (moved as one, 0.44 back), so its
    neck and yoke are the shape this head was made to stand on: wider under the jaw
    than 英招's column, rounder into the shoulders than the qipao's collar base. Every
    point is carried onto that surface (`phong_closest`), fully on the neck, less
    towards the rim of T -- the neckline, where the qipao's black goes on from it, and
    the ring laid on her face under the chin -- and not at all on it, so nothing that
    joins T moves. Only the skin there of makima-dress counts: below the head, facing
    out (its skin also runs up inside the head). Returns each point's share."""
    from scipy.spatial import cKDTree
    d = PMX(REF_MODEL)
    DV = np.array([v[0] for v in d.vertices])
    DN = np.array([v[1] for v in d.vertices], float)
    ds = holefill.slices(d)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    fo, fd = np.unique(sl['face01']), np.unique(ds['face01'])
    off = (V[fo] - DV[fd]).mean(0)
    if np.abs(V[fo] - DV[fd] - off).max() > 1e-3:
        raise SystemExit('reshape: the head is not placed alike')
    DV = DV + off
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    R = ds['skin']
    c = DV[R].mean(1)
    fn = np.cross(DV[R[:, 1]] - DV[R[:, 0]], DV[R[:, 2]] - DV[R[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    rad = c - np.stack([np.full(len(c), nk[0]), c[:, 1], np.full(len(c), nk[2])], 1)
    rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12
    r = np.hypot(c[:, 0] - nk[0], c[:, 2] - nk[2])
    R = R[(r < 1.6) & (c[:, 1] > 17.2) & (c[:, 1] < 19.6) & ((c[:, 1] < 18.6) | ((fn * rad).sum(1) > 0.2))]
    # each welded point of T, its distance to T's rim and to her face
    w = holefill.weld(V)
    rep = np.zeros(w.max() + 1, int)
    rep[w[::-1]] = np.arange(len(w))[::-1]
    Tr = rep[w[np.asarray(T, int)]]
    rim = []
    for L in holefill.boundary_loops(V, Tr):
        P = V[L]
        for a_, b_ in zip(P, np.roll(P, -1, 0)):
            k = max(2, int(np.linalg.norm(b_ - a_) / 0.005))
            rim.append(a_ + np.linspace(0, 1, k, endpoint=False)[:, None] * (b_ - a_))
    rim = cKDTree(np.concatenate(rim))
    face = cKDTree(V[fo])
    g = np.unique(Tr)
    X = V[g]
    s = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    share = s((rim.query(X)[0] - 0.02) / REF_BLEND) * s((face.query(X)[0] - 0.01) / REF_FACE)
    # carried there as a smooth field, a few steps over: each step finds how far every
    # point is from the surface, evens that out over the mesh (neighbours weighed by
    # nearness) and moves by it. Taken point by point, the nearest point on the surface
    # jumped where the two shapes differ most, and the neck folded.
    from scipy import sparse
    at = {int(x): k for k, x in enumerate(g)}
    rows, cols = [], []
    for a_, b_, c_ in Tr:
        for p_, q_ in ((a_, b_), (b_, c_), (c_, a_)):
            rows += [at[int(p_)], at[int(q_)]]
            cols += [at[int(q_)], at[int(p_)]]
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(g), len(g))).tocsr()
    A.sum_duplicates()
    r_, c_ = A.nonzero()
    A = sparse.csr_matrix((1.0 / np.maximum(np.linalg.norm(X[r_] - X[c_], axis=1), 1e-4), (r_, c_)), shape=A.shape)
    A = sparse.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-12)) @ A
    new = X.copy()
    for _ in range(REF_STEPS):
        p, _ = phong_closest(DV, DN, R, new)
        D = share[:, None] * (p - new)
        for _ in range(REF_EVEN):
            D = 0.5 * D + 0.5 * (A @ D)
            D[share == 0] = 0
        new = new + D
    for gi, q in zip(g, new):
        for i in np.where(w == w[gi])[0]:
            v = list(m.vertices[int(i)])
            v[0] = [float(x) for x in q]
            m.vertices[int(i)] = tuple(v)
    moved = np.linalg.norm(new - X, axis=1)
    # no face may have turned over
    ti = np.array([[at[int(x)] for x in t] for t in Tr])
    n0 = np.cross(X[ti[:, 1]] - X[ti[:, 0]], X[ti[:, 2]] - X[ti[:, 0]])
    n1 = np.cross(new[ti[:, 1]] - new[ti[:, 0]], new[ti[:, 2]] - new[ti[:, 0]])
    cosang = (n0 * n1).sum(1) / (np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1) + 1e-18)
    print(f'  neck: {len(g)} points given makima-dress\'s neck and yoke (moved up to {moved.max():.3f}, '
          f'median {np.median(moved[share > 0.99]):.3f} where wholly); faces turned over 60 deg: {int((cosang < 0.5).sum())}')
    return cKDTree(new), share


def loop_subdivide(m, T, levels=1):
    """Triangles T made finer and smoother by Loop subdivision, on welded positions (a
    UV seam is not an edge here). Each inner edge gets a point (3/8 its ends, 1/8 the
    two opposite corners), each inner point moves to its Loop average; the rim -- its
    points and edges -- is left exactly as it was, so whatever T is sewn to there still
    fits: a triangle on the rim is cut in three, not four. New points carry their edge's
    two ends' weights half and half. Returns the triangles and, for each, the index of
    the triangle of T it came from."""
    T = np.asarray(T, int).reshape(-1, 3)
    src = np.arange(len(T))
    for _ in range(levels):
        V = np.array([v[0] for v in m.vertices])
        w = holefill.weld(V)
        Tw = w[T]
        ok = (Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 2] != Tw[:, 0])
        T, Tw, src = T[ok], Tw[ok], src[ok]
        opp = {}
        for a, b, c in Tw:
            for p, q, o in ((a, b, c), (b, c, a), (c, a, b)):
                opp.setdefault((min(p, q), max(p, q)), []).append(o)
        rim = {x for e, o in opp.items() if len(o) == 1 for x in e}
        nbr = {}
        for (p, q) in opp:
            nbr.setdefault(p, set()).add(q)
            nbr.setdefault(q, set()).add(p)
        first = {}
        for i in T.ravel():
            first.setdefault(int(w[i]), int(i))
        P = {g: V[first[g]] for g in first}
        # inner points to their Loop average
        moved = {}
        for g, ns in nbr.items():
            if g in rim:
                continue
            n = len(ns)
            beta = 3.0 / 16 if n == 3 else 3.0 / (8 * n)
            moved[g] = (1 - n * beta) * P[g] + beta * np.sum([P[x] for x in ns], 0)
        # a point on every inner edge
        mid = {}
        for e, o in opp.items():
            if len(o) != 2:
                continue
            a, b = e
            v = list(holefill.mix(m, [first[a], first[b]], [0.5, 0.5]))
            v[0] = [float(x) for x in 0.375 * (P[a] + P[b]) + 0.125 * (P[o[0]] + P[o[1]])]
            m.vertices.append(tuple(v))
            mid[e] = len(m.vertices) - 1
        for g, p in moved.items():
            for i in np.where(w == g)[0]:
                v = list(m.vertices[int(i)])
                v[0] = [float(x) for x in p]
                m.vertices[int(i)] = tuple(v)
        out, osrc = [], []
        for t, tw, s in zip(T, Tw, src):
            e = [mid.get((min(tw[k], tw[(k + 1) % 3]), max(tw[k], tw[(k + 1) % 3]))) for k in range(3)]
            n = sum(x is not None for x in e)
            if n == 3:
                i, j, k = t
                ab, bc, ca = e
                new = [(i, ab, ca), (ab, j, bc), (ca, bc, k), (ab, bc, ca)]
            elif n == 0:
                new = [tuple(t)]
            else:
                # turn the triangle so its first edge is one left whole (on the rim)
                r = next(k for k in range(3) if e[k] is None)
                i, j, k = t[r], t[(r + 1) % 3], t[(r + 2) % 3]
                bc, ca = e[(r + 1) % 3], e[(r + 2) % 3]
                if bc is not None and ca is not None:
                    new = [(i, j, bc), (i, bc, ca), (ca, bc, k)]
                elif bc is not None:
                    new = [(i, j, bc), (i, bc, k)]
                else:
                    new = [(i, j, ca), (ca, j, k)]
            out += new
            osrc += [s] * len(new)
        T, src = np.array(out, int), np.array(osrc, int)
    return T, src


def collar_skin(path):
    """The collar as skin and black, with no holes. lingguang has no skin under her
    collar, and patching another body in left teeth and gaps wherever the two met. So:
    the stand-up collar comes off on a cone (COLLAR_BASE where its wall stands, rising
    outward so the shoulders stay), one smooth ring; her own neck skin comes off; the
    neck of 英招 (英招泳装) stands in its place, its foot trimmed level with the neck, its
    top tucked under Makima's jaw and laid on her face's edge under the chin; a band of
    three blended rings sews its foot to the ring; and the qipao's own yoke is split
    along the neckline (`cut_field`: a flat U and a sharp V, as makima-dress's) --
    inside skin, outside the black it is. The skin is smoothed, fitted and its
    triangles evened, and the neck, band and yoke share one plain sheet of her tone."""
    import dressgen
    from PIL import Image
    from surface import Mesh
    m = PMX(path)
    V = np.array([v[0] for v in m.vertices])
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    r_of = lambda C: np.hypot(C[:, 0] - nk[0], C[:, 2] - nk[2])
    top_her = V[[int(i) for i in max([L for L in holefill.boundary_loops(V, holefill.slices(m)['皮肤1'])
                                       if V[L][:, 1].mean() > 19.2], key=len)]].mean(0)
    # 1. the collar off, on a cone: COLLAR_BASE high where the collar stands (COLLAR_WALL
    # from the neck), rising outward so the shoulders stay. It meets the collar's wall
    # in one smooth ring; a level cut ran out over the shoulders' tops at the sides, and
    # what was left of the yoke above it came off triangle by triangle, in teeth
    Q = holefill.slices(m)[QIPAO]
    zone = r_of(V[Q].mean(1)) < COLLAR_R + 0.2
    cone = lambda W: W[:, 1] - (COLLAR_BASE + COLLAR_SLOPE * (r_of(W) - COLLAR_WALL))
    below, above, _, _ = dressgen.split_along(m, Q[zone], cone(V), [], eps=1e-5)
    V = np.array([v[0] for v in m.vertices])
    collar = np.asarray(above, int).reshape(-1, 3)
    Q = np.concatenate([Q[~zone], np.asarray(below, int).reshape(-1, 3)])
    _set(m, QIPAO, Q)
    # 2. her own neck skin off (the column replaces it)
    S = holefill.slices(m)['皮肤1']
    cs = V[S].mean(1)
    _set(m, '皮肤1', S[~((cs[:, 1] > COLLAR_BASE - 0.1) & (r_of(cs) < COLLAR_R + 0.1))])
    # 3. the neck column of 英招: from its top ring down to above its choker
    d = PMX(YZ)
    DV = np.array([v[0] for v in d.vertices])
    dS = holefill.slices(d)['skin']
    dtop = max([L for L in holefill.boundary_loops(DV, dS) if DV[L][:, 1].mean() > 19.2], key=len)
    DV = DV + (top_her - DV[dtop].mean(0))
    dc = DV[dS].mean(1)
    col = dS[(dc[:, 1] > 18.72) & (dc[:, 1] < 19.95) & (np.hypot(dc[:, 0] - nk[0], dc[:, 2] - nk[2]) < 0.75)]
    took, _ = holefill.transplant(m, d, Mesh(DV, col), {'skin': col}, ['皮肤1'], limit=0.0)
    C_ = np.asarray(took['skin'], int).reshape(-1, 3)
    # its foot trimmed on a plane tilted with the neck, above the notch 英招's choker
    # left on one side: a clean, even ring for the band to start from
    W = np.array([v[0] for v in m.vertices])
    _, C_, _, _ = dressgen.split_along(m, C_, W[:, 1] - (COLUMN_FOOT + COLUMN_TILT * (W[:, 2] - nk[2])), [], eps=1e-5)
    C_ = np.asarray(C_, int).reshape(-1, 3)
    # its top tucked under her jaw: 英招's neck is wider there, and its corners stood out
    # past Makima's face in two small points. Wherever the neck is outside the face
    # (further from the neck's axis than the face just by it), it is drawn in, the pull
    # fading out over 0.1 below the face
    W = np.array([v[0] for v in m.vertices])
    face = Mesh(W, holefill.slices(m)['face01'])
    ids = np.unique(C_)
    _, ft, fb = face.closest(W[ids])
    foot = (face.V[face.F[ft]] * fb[:, :, None]).sum(1)
    dist = np.linalg.norm(W[ids] - foot, axis=1)
    out = r_of(W[ids]) - r_of(foot)
    pull = np.maximum(out + 0.01, 0) * np.clip(1 - (dist - 0.06) / 0.1, 0, 1)
    for i, pl in zip(ids, pull):
        if pl > 0:
            p_ = W[i]
            rad = np.array([p_[0] - nk[0], 0.0, p_[2] - nk[2]])
            rad /= np.linalg.norm(rad) + 1e-12
            v = list(m.vertices[int(i)])
            v[0] = [float(x) for x in p_ - rad * pl]
            m.vertices[int(i)] = tuple(v)
    print(f'  collar: the neck tucked under her jaw at {int((pull > 0).sum())} points (most {pull.max():.3f})')
    # the throat: 英招's neck curves forward at its top into its own chin, and under
    # Makima's it stood out in a lip (lingguang's own neck had the same), a slot behind
    # it up to her face's edge. Its top at the front is laid on that edge, with the
    # face's weights so the two move as one, and the neck under it eased to meet it
    W = np.array([v[0] for v in m.vertices])
    FL = max(holefill.boundary_loops(W, holefill.slices(m)['face01']), key=len)
    FL = np.array([int(i) for i in FL])
    under = FL[r_of(W[FL]) < 0.6]                    # the edge under the chin; the rest runs up under her hair
    ang = lambda P: np.arctan2(P[:, 0] - nk[0], -(P[:, 2] - nk[2]))
    o = np.argsort(ang(W[under]))
    under = under[o]
    fa = ang(W[under])
    # found and moved by place, not by index: the neck has a texture seam down the
    # throat, two points at each place on it, and both must go
    wg = holefill.weld(W)
    first = {}
    for i, g in enumerate(wg):
        first.setdefault(int(g), i)
    rep = np.array([first[int(g)] for g in wg])
    copies = {}
    for i in np.unique(C_):
        copies.setdefault(int(rep[i]), []).append(int(i))
    top = [int(i) for i in max(holefill.boundary_loops(W, rep[C_]), key=lambda L: W[L][:, 1].mean())]
    laid = []
    for i in top:
        a_ = ang(W[[i]])[0]
        if fa[0] <= a_ <= fa[-1]:
            p_ = np.array([np.interp(a_, fa, W[under][:, k]) for k in range(3)])
            fv = m.vertices[int(under[np.argmin(np.abs(fa - a_))])]
            for c in copies[i]:
                v = list(m.vertices[c])
                v[0] = [float(x) for x in p_]
                v[4], v[5], v[6] = fv[4], list(fv[5]), list(fv[6])
                m.vertices[c] = tuple(v)
                laid.append(c)
    W = np.array([v[0] for v in m.vertices])
    throat = lambda P: (np.abs(ang(P)) < np.radians(60)) & (P[:, 1] > W[laid][:, 1].min() - 0.25)
    smooth_yoke(m, C_, rounds=20, moving=throat)
    print(f'  collar: the neck laid on the edge of her face under the chin at {len(laid)} points')
    W = np.array([v[0] for v in m.vertices])
    bottom = min([L for L in holefill.boundary_loops(W, C_) if len(L) > 6], key=lambda L: W[L][:, 1].mean())
    # 4. the yoke inside the neckline is skin
    Q = holefill.slices(m)[QIPAO]
    Q = dressgen.refine(m, Q, lambda Cc: np.abs(dressgen.neck_field(m, Cc)) < 0.08, rounds=4)
    W = np.array([v[0] for v in m.vertices])
    black, skin, _, _ = dressgen.split_along(m, Q, dressgen.neck_field(m, W), [], eps=1e-5)
    _set(m, QIPAO, black)
    skin = np.asarray(skin, int).reshape(-1, 3)
    # the ring the neck stands on, found again now the yoke is cut: the refining split
    # some of its edges, and a band sewn to it before then met them at a T -- a slit
    W = np.array([v[0] for v in m.vertices])
    rings = [L for L in holefill.boundary_loops(W, skin)
             if abs(W[L][:, 1].mean() - COLLAR_BASE) < 0.15 and r_of(W[L]).max() < COLLAR_R + 0.15 and len(L) > 8]
    base_ring = [int(i) for i in max(rings, key=len)]
    centre = np.array([nk[0], W[base_ring][:, 1].mean(), nk[2]])
    # the band from the column (13 points) to the yoke's ring (40): three rings in
    # between, each blended from the two and relaxed smooth, sewn ring to ring -- one
    # long cone of thin triangles was faceted
    A_, B_ = [int(i) for i in bottom], base_ring
    ang = lambda P: np.arctan2(P[:, 0] - centre[0], P[:, 2] - centre[2])

    def at(L, th):
        P = W[L]
        a = ang(P)
        o = np.argsort(a)
        return np.stack([np.interp(th, a[o], P[o, k], period=2 * np.pi) for k in range(3)], 1)
    n_ = max(len(A_), len(B_))
    th = np.linspace(-np.pi, np.pi, n_, endpoint=False)
    pa, pb = at(A_, th), at(B_, th)
    ta, tb = holefill.weld(W), None
    from scipy.spatial import cKDTree
    ka, kb = cKDTree(W[A_]), cKDTree(W[B_])
    rings_ = [A_]
    for k_, t_ in enumerate((0.25, 0.5, 0.75)):
        ring = []
        for j in range(n_):
            p = pa[j] * (1 - t_) + pb[j] * t_
            ia, ib = A_[ka.query(pa[j])[1]], B_[kb.query(pb[j])[1]]
            v = list(holefill.mix(m, [ia, ib], [1 - t_, t_]))
            v[0] = [float(x) for x in p]
            m.vertices.append(tuple(v))
            ring.append(len(m.vertices) - 1)
        rings_.append(ring)
    rings_.append(B_)
    W = np.array([v[0] for v in m.vertices])
    # relax the three new rings, the column's and the yoke's held
    free = [i for r_ in rings_[1:-1] for i in r_]
    nb = {i: set() for i in free}
    for r0, r1 in zip(rings_[:-1], rings_[1:]):
        for tri in ring_bridge(W, r0, r1, centre):
            for p_, q_ in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if p_ in nb:
                    nb[p_].add(q_)
                if q_ in nb:
                    nb[q_].add(p_)
    for r_ in rings_[1:-1]:
        for j, i in enumerate(r_):
            nb[i].update((r_[j - 1], r_[(j + 1) % len(r_)]))
    for _ in range(20):
        for fct in (0.5, -0.53):
            D = {i: W[list(nb[i])].mean(0) - W[i] for i in free}
            for i, dv in D.items():
                W[i] = W[i] + fct * dv
    for i in free:
        v = list(m.vertices[i])
        v[0] = [float(x) for x in W[i]]
        m.vertices[i] = tuple(v)
    band = []
    for r0, r1 in zip(rings_[:-1], rings_[1:]):
        band += ring_bridge(W, r0, r1, centre)
    band = np.array(band, int)
    # the neck and its band made finer and rounder (Loop subdivision): 英招's column has
    # 24 points round and rings 0.2 apart, and under a toon light its edge of light and
    # shade zigzagged across those big faces and its outline showed the corners. The
    # rims stay as they are: the ring under her chin and the ring the yoke ends in.
    CB, src = loop_subdivide(m, np.concatenate([C_, band]), levels=NECK_LOOPS)
    C_, band = CB[src < len(C_)], CB[src >= len(C_)]
    W = np.array([v[0] for v in m.vertices])
    # materials: the neck, the band and the yoke all on one plain sheet of her skin's
    # tone (the neck's own detailed sheet showed as a seam where it met the yoke)
    base = os.path.dirname(path)
    xa = next(x for x in m.materials if x['name'] == '皮肤1')
    hers_img = np.array(Image.open(os.path.join(base, m.textures[xa['tex']].replace(chr(92), '/'))).convert('RGB')).astype(float)
    UVm = np.array([v[2] for v in m.vertices])
    S1 = np.unique(holefill.slices(m)['皮肤1'])

    def tone(im, uvs):
        h_, w_ = im.shape[:2]
        cc = im[(uvs[:, 1] % 1 * h_).astype(int).clip(0, h_ - 1), (uvs[:, 0] % 1 * w_).astype(int).clip(0, w_ - 1)][:, :3]
        sk = (cc[:, 0] > 165) & (cc[:, 0] > cc[:, 2] + 18) & (cc[:, 1] > 115)
        return np.median(cc[sk], axis=0)
    hers = tone(hers_img, UVm[S1])
    flat =np.zeros((16, 16, 4), np.uint8)
    flat[..., :3] = np.round(hers).astype(np.uint8)
    flat[..., 3] = 255
    Image.fromarray(flat).save(os.path.join(base, 'textures', 'collar_skin.png'))
    yoke = np.concatenate([skin, np.array(band, int)])
    # the shape: makima-dress's neck and yoke, blended into the qipao's own surface
    # towards the neckline; what the blend leaves of the qipao's creases there smoothed
    # (its edges held), then the long thin triangles evened out
    W = np.array([v[0] for v in m.vertices])
    near = black[dressgen.neck_field(m, W[black].mean(1)) > -NECK_STRIP]
    where, share = reshape_to_reference(m, np.concatenate([yoke, C_]))
    smooth_yoke(m, np.concatenate([yoke, C_]), moving=lambda P: share[where.query(P)[1]] < 0.98)
    yoke = flip_slivers(m, yoke)
    # one plain tone for all of it: the column's own detailed sheet showed as a seam
    for name, file, tris in (('皮肤_neck', 'collar_skin.png', C_), ('skin_collar', 'collar_skin.png', yoke)):
        rel = 'textures' + chr(92) + file
        if rel not in m.textures:
            m.textures.append(rel)
        new = dict(xa)
        new['name'] = new['name_en'] = name
        new['tex'] = m.textures.index(rel)
        new['fcount'] = len(tris) * 3
        m.materials.append(new)
        m.faces = list(m.faces) + np.asarray(tris, int).ravel().tolist()
    allskin = np.concatenate([C_, yoke])
    # the skin's points from its own faces and, at the neckline, the black's beside them
    holefill.renormal(m, np.concatenate([allskin, near]), np.unique(allskin))
    write_pmx(path, m)
    print(f'  collar: off on a cone from y {COLLAR_BASE} ({len(collar)} triangles); the 英招 neck column ({len(C_)}) sewn to its ring '
          f'({len(bottom)} to {len(base_ring)} points); the yoke inside the neckline skin ({len(skin)} triangles), outside black')


def main():
    head()
    arm_mirror(PATH)
    hands(PATH)
    trim(PATH)
    qipao_symmetric(PATH)
    black(PATH)
    back_mirror(PATH)
    back_shrink(PATH)
    # the collar: the dress neckline drawn from the collar's base corners, measured
    # once off her skin as it is, the collar above it cut away, 英招's neck inside it
    import dressgen
    dressgen.neck_field = cut_field                 # the neckline as drawn: U, V, shallow U behind
    collar_skin(PATH)
    black_sleeves(PATH)
    smooth_cloth_top(PATH)
    smooth_neck_weights(PATH)
    smooth_shading(PATH)
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qipaolegs.py'), PATH, PATH], check=True)
    # the bust is lingguang's own. Of qipaobust (reshaping it after 庚辰 or reze, all
    # rejected) only the seam of the skin window under the cleavage is kept: it met the
    # qipao 0.003 apart on her right, a light sliver
    import qipaobust
    m = PMX(PATH)
    print(f'  window under the cleavage sealed to the qipao at {qipaobust.seal_window(m)} points')
    write_pmx(PATH, m)
    describe(PATH)


VERSION = 'makima-dress 1.4'
NAME, NAME_EN = '玛奇玛·旗袍', 'Makima (qipao)'
COMMENT = f"""{VERSION}

玛奇玛 / Makima — 电锯人，黑色旗袍

素体与旗袍：深空之眼 - 陵光  模型编辑：神帝宇
手：深空之眼 - 陵光 1.0  模型编辑：神帝宇
头部：玛奇玛 makima 1.25（脸部与表情、刘海与侧发：深空之眼 - 英招；发辫：深空之眼 - 塞尔凯特）
颈部：深空之眼 - 英招（听风消夏）
黑丝袜、高跟鞋与内衬：深空之眼 - 塞勒涅「沉醉旖旎」  作者：Chiyuri
旗袍染黑、领口与颈部、背部开口、发色与瞳孔，改造：黯灭小羊 AmyangXYZ

原模型条款：允许改造 / 请勿二次配布 / 请勿商用 / 请勿用于18禁、极端宗教宣传、血腥恐怖猎奇、人身攻击等作品
他人使用本模型所造成的一切不良后果，由使用者承担
版权所属 深空之眼
"""
COMMENT_EN = f"""{VERSION}

玛奇玛 / Makima (Chainsaw Man), in a black qipao.

Body and qipao mainly from Aethergazer's Lingguang (陵光), edited by 神帝宇; hands from
its 1.0 release. Head from makima 1.25: face, expressions, fringe and side locks from
Aethergazer's Yingzhao, braid from Aethergazer's Selket. Neck from Yingzhao (听风消夏).
Black stockings, heels and the brief from Aethergazer's Selene outfit 沉醉旖旎 by Chiyuri.
Qipao dyed black, neckline, neck, back opening, hair colour, irises and rework by
黯灭小羊 (AmyangXYZ).

Source models are shared on their own terms: modification allowed; no redistribution, no
commercial use, nothing R18, extremist, gory or defamatory. Whoever uses it answers for
that use. Copyright remains with Aethergazer.
"""


def describe(path):
    """Her own name and description, crediting where each part comes from (the host's
    were lingguang's, and the build's markers sat in it)."""
    m = PMX(path)
    m.name, m.name_en = NAME, NAME_EN
    m.comment, m.comment_en = COMMENT.replace('\n', '\r\n'), COMMENT_EN.replace('\n', '\r\n')
    write_pmx(path, m)
    print(f'  described: {NAME} / {NAME_EN}, {VERSION}')


if __name__ == '__main__':
    main()
