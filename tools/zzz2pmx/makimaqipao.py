# -*- coding: utf-8 -*-

"""Makima in reze-lingguang's qipao, on the whole bare 塞勒涅 body.



    python3 tools/zzz2pmx/makimaqipao.py            # -> public/models/makima-qipao/



reze-lingguang's own body is incomplete under her costume -- no skin under the collar,

her arms cut where the gloves were, her legs ending at the hips -- so the qipao is

taken off her instead, onto the body makima-dress wears (`bare.py`'s closed 塞勒涅,

the same frame lingguang is built on, Makima's head as published):



1. the body and head, as makimadress.swap builds them (its small holes, the wrists'

   among them, fanned shut);

2. 沉醉旖旎's stockings (thigh-high) and heels in place of the bare legs (`legs`);

3. the qipao and its skirt chains -- bones, rigid bodies, joints -- from lingguang

   (`chaingraft`, `graftmaterial`), then black on its own sheet, its chest tassel off

   (`black_qipao`), its collar cut to the dress's neckline (`neckline`);

4. the body skin the qipao covers removed (`hide_covered`);

5. the arms painted black to the wrist, the hands left skin (`dressgen.paint_arms`);

6. leg colliders the qipao's chains meet, fat enough to keep the legs inside it

   (`colliders`).



Reads its donors and never writes them.

"""

import os

import re

import shutil

import sys



import numpy as np



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chaingraft

import graftmaterial

import headswap

import holefill

import makimadress

from pmx import PMX

from pmxw import write_pmx



M = 'public/models/'

DONOR = M + 'reze-lingguang/reze-lingguang.pmx'

LEGS = M + '【深空之眼】幽月·塞勒涅-沉醉旖旎_by_Chiyuri_6dbfe0ca0200e0a1f88bbcd4d159cd48 (2)/沉醉旖旎.pmx'

OUT = M + 'makima-qipao'

PATH = OUT + '/makima-qipao.pmx'

QIPAO = 'qipao_dress'

FOOT = r'足首|つま先|ひざD'

LEG = re.compile(r'足|ひざ|つま先')

LEG_R = (0.045, 0.035)       # thigh and shin radius floors, as fractions of the leg's length

STOCKING_TOP = 11.6          # the stockings stop where her own thigh skin does

COLLIDER_GROUP = 14          # leg colliders only the qipao's chains meet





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





HOST = DONOR

BARE = M + 'selene-bare/reze-bare.pmx'

HEAD = M + 'makima/makima.pmx'

PREP = M + '_makima_qipao_host'

TAKE = ['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情', 'hair_front', 'hair_braid']

DECOR = ['衣饰', '腰饰', '肩饰', '头饰', '手套', '手套1']   # her socks and shoes stay

RENAME = {'皮肤1': 'skin', '皮肤': 'skin_legs'}

SKINS = ('skin', 'skin_fill', 'skin_arms', 'skin_legs')

FILL_GAP = 0.12              # bare skin this far from hers fills a hole in it





def retarget(d, t):

    """Every vertex of donor `d` carried onto `t`'s skeleton: each bone moves its own

    segment of the donor onto the matching segment of ours (`graftmaterial.transforms`),

    and a vertex follows its bones by its weights."""

    import graftmaterial

    T = graftmaterial.transforms(d, t)

    names = [b['name'] for b in d.bones]

    V = np.array([v[0] for v in d.vertices])

    out = V.copy()

    for i, v in enumerate(d.vertices):

        ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]

        acc, tot = np.zeros(3), 0.0

        for b, w in zip(v[5], ws):

            if w <= 0 or not (0 <= b < len(names)) or names[b] not in T:

                continue

            a0, b0, s, R, _ = T[names[b]]

            acc += w * (b0 + s * (R @ (V[i] - a0)))

            tot += w

        if tot > 1e-6:

            out[i] = acc / tot

    return out





def leg_weight(m):

    names = [b['name'] for b in m.bones]

    return np.array([sum(w for b, w in zip(v[5], v[6][:len(v[5])] if len(v[5]) > 1 else [1.0])

                         if 0 <= b < len(names) and LEG.search(names[b])) for v in m.vertices])





def _material(m, d, src_dir, proto_name, name, T, base):

    """A transplanted piece's own material, its sheet copied beside the model."""

    proto = next(x for x in d.materials if x['name'] == proto_name)

    new = dict(proto)

    new['name'] = new['name_en'] = name

    tex = d.textures[proto['tex']]

    dst = name + '_' + os.path.basename(tex.replace(chr(92), '/'))

    shutil.copyfile(os.path.join(src_dir, tex.replace(chr(92), '/')), os.path.join(base, 'textures', dst))

    rel = 'textures' + chr(92) + dst

    if rel not in m.textures:

        m.textures.append(rel)

    new['tex'] = m.textures.index(rel)

    new['sph'], new['sph_mode'] = -1, 0

    if name.endswith('_fill'):

        # her skin's shadow ramp: the donor's toon index names some other sheet here

        own = next(x for x in m.materials if x['name'] == 'skin')

        new['toon_shared'], new['toon'] = own['toon_shared'], own['toon']

        new['ambient'] = list(own['ambient'])

    new['fcount'] = len(T) * 3

    m.materials.append(new)

    m.faces = list(m.faces) + np.asarray(T, int).ravel().tolist()





def fill(m, base):

    """Her skin's holes filled from the bare 塞勒涅 body carried onto her bones: the

    hands (her gloves were them), the back and waist under the qipao, the broken thigh.

    Bare skin is taken wherever hers is not within FILL_GAP, legs below the stockings'

    top excepted, and sewn to her rims."""

    from surface import Mesh

    d = PMX(BARE)

    DV = retarget(d, m)

    dsl = holefill.slices(d)

    V = np.array([v[0] for v in m.vertices])

    sl = holefill.slices(m)

    mine = Mesh(V, np.concatenate([sl[k] for k in ('skin', 'skin_legs', '袜子', '鞋子')]))

    lw = leg_weight(d)

    take = {}

    hs_d = __import__('dressgen').hand_share(d)
    for k in ('skin',):

        T = dsl[k]

        ids = np.unique(T)

        far = np.zeros(len(d.vertices), bool)

        far[ids] = mine.closest(DV[ids])[0] > FILL_GAP

        keep = far[T].all(1)

        keep &= ~((lw[T] > 0.5).any(1) & (DV[T][:, :, 1] < STOCKING_TOP + 0.2).any(1))

        keep &= DV[T][:, :, 1].mean(1) < 18.6            # the neck is hers, the head Makima's
        keep &= ~(hs_d[T] > 0.05).any(1)                   # hands: reze's, placed whole (`hands`)

        take[k] = T[keep]

    took, sewn = holefill.transplant(m, d, Mesh(DV, np.concatenate(list(take.values()))), take, ['skin', 'skin_legs'], limit=0.6)

    # each on its own sheet: the body's skin and its hands are drawn from two

    n = 0

    for k, T in took.items():

        T = np.asarray(T, int).reshape(-1, 3)

        _material(m, d, os.path.dirname(BARE), k, {'skin': 'skin_fill'}[k], T, base)

        n += len(T)

    print(f'  fill: {n} triangles of the bare body in her holes, {sewn} sewn')





REZE = M + 'reze2/reze.pmx'
HAND_BONES = ('手首', '親指１', '人指１', '中指１', '薬指１', '小指１', '人指３', '小指３')


def hands(m, base):
    """reze's hands on her wrists, each placed whole: one rotation, position and size
    fitted from the wrist and finger bones (the series shares one hand), so the hand
    keeps its own shape -- carried bone by bone, each finger turned by its own
    amount and the hand crumpled. Sewn to her wrist."""
    import dressgen
    from surface import Mesh
    d = PMX(REZE)
    DV = np.array([v[0] for v in d.vertices])
    hs = dressgen.hand_share(d)
    T = holefill.slices(d)['skin']
    DB = {b['name']: np.array(b['pos']) for b in d.bones}
    HB = {b['name']: np.array(b['pos']) for b in m.bones}
    out = DV.copy()
    take = []
    for side in ('左', '右'):
        names = [side + n for n in HAND_BONES if side + n in DB and side + n in HB]
        A = np.array([DB[n] for n in names])
        B = np.array([HB[n] for n in names])
        ca, cb = A.mean(0), B.mean(0)
        U, S, Wt = np.linalg.svd((A - ca).T @ (B - cb))
        R = (U @ Wt).T
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = (U @ Wt).T
        s = np.sqrt(((B - cb) ** 2).sum() / ((A - ca) ** 2).sum())
        sel = (DV[:, 0] > 0) if side == '左' else (DV[:, 0] < 0)
        out[sel] = (s * (R @ (DV[sel] - ca).T)).T + cb
        # cut at her own wrist edge: the plane through the rim her arm ends in, across
        # her forearm, so the two edges meet at one place and one size
        V = np.array([v[0] for v in m.vertices])
        wr, el = HB[side + '手首'], HB[side + 'ひじ']
        ax = (wr - el) / np.linalg.norm(wr - el)
        rims = [L_ for L_ in holefill.boundary_loops(V, holefill.slices(m)['skin'])
                if np.linalg.norm(V[L_].mean(0) - wr) < 1.0]
        rc = V[max(rims, key=len)].mean(0) if rims else wr
        P = out[T]
        hand = T[sel[T].all(1) & (((P - rc) @ ax) > -0.01).all(1) & (np.linalg.norm(P - wr, axis=2) < 2.5).all(1)]
        take.append(hand)
        res = np.linalg.norm((s * (R @ (A - ca).T)).T + cb - B, axis=1)
        print(f'  hands: {side} placed from {len(names)} bones, scale {s:.3f}, bone fit within {res.max():.3f}')
    take = {'skin': np.concatenate(take)}
    took, sewn = holefill.transplant(m, d, Mesh(out, take['skin']), take, ['skin'], limit=0.6)
    _material(m, d, os.path.dirname(REZE), 'skin', 'skin_hands', np.asarray(took['skin'], int).reshape(-1, 3), base)
    print(f'  hands: {len(took["skin"])} triangles of reze hands, {sewn} sewn at the wrists')


ARM_FIT = ('ひじ', '手首', '親指１', '人指１', '中指１', '薬指１', '小指１', '中指３')


def arms(m, base):
    """reze's arms, shoulder to fingertips, in place of hers: each put on whole -- one
    rotation and size about her shoulder joint (腕), fitted to her hand -- so the arm
    keeps reze's own shape, wrist and hand with it, and nothing is sewn below the
    shoulder. Her arm bones (elbow, wrist, fingers, the twist bones) and the arms'
    rigid bodies move to where reze's land, so the arm bends where its mesh does.
    Her own arm skin -- holed where her ornaments sat -- comes off."""
    import dressgen
    from surface import Mesh
    d = PMX(REZE)
    DV = np.array([v[0] for v in d.vertices])
    dsh = dressgen.arm_share(d, dressgen.weights_of(d))
    T = holefill.slices(d)['skin']
    DB = {b['name']: np.array(b['pos']) for b in d.bones}
    names = [b['name'] for b in m.bones]
    share = dressgen.arm_share(m, dressgen.weights_of(m))
    S = holefill.slices(m)['skin']
    _set(m, 'skin', S[~(share[S] > 0.02).any(1)])
    out = DV.copy()
    take = []
    for side in ('左', '右'):
        HB = {b['name']: np.array(b['pos']) for b in m.bones}
        o_d, o_h = DB[side + '腕'], HB[side + '腕']
        fit = [side + n for n in ARM_FIT if side + n in DB and side + n in HB]
        A = np.array([DB[n] for n in fit]) - o_d
        B = np.array([HB[n] for n in fit]) - o_h
        U, _, Wt = np.linalg.svd(A.T @ B)
        R = (U @ Wt).T
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = (U @ Wt).T
        s = float(np.sqrt((B ** 2).sum() / (A ** 2).sum()))
        place = lambda P: (s * (R @ (P - o_d).T)).T + o_h
        sel = (DV[:, 0] > 0) if side == '左' else (DV[:, 0] < 0)
        out[sel] = place(DV[sel])
        take.append(T[sel[T].all(1) & (dsh[T] > 0.15).all(1)])
        # her arm bones to where reze's land (the shoulder joint stays)
        moved = 0
        for i, b in enumerate(m.bones):
            n = b['name']
            if n.startswith(side) and n in DB and dressgen.ARM.search(n) and n != side + '腕':
                b['pos'] = [float(x) for x in place(DB[n][None])[0]]
                moved += 1
        for r in m.rigids:
            if r['name'] in (side + 'ひじ', side + '手') and 0 <= r['bone'] < len(m.bones):
                nm = names[r['bone']]
                kid = {side + 'ひじ': side + '手首', side + '手': side + '中指１'}[r['name']]
                if nm in DB and kid in DB:
                    a_, b_ = place(DB[nm][None])[0], place(DB[kid][None])[0]
                    r['pos'] = [float(x) for x in (a_ + b_) / 2]
        res = np.linalg.norm(place(np.array([DB[n] for n in fit])) - np.array([HB[n] for n in fit]), axis=1)
        print(f'  arms: {side} reze arm placed about her shoulder, scale {s:.3f}; {moved} bones moved '
              f'(elbow by {res[0]:.2f}, hand bones within {res[1:].max():.2f})')
    take = {'skin': np.concatenate(take)}
    took, sewn = holefill.transplant(m, d, Mesh(out, take['skin']), take, ['skin'], limit=0.6)
    _material(m, d, os.path.dirname(REZE), 'skin', 'skin_arms', np.asarray(took['skin'], int).reshape(-1, 3), base)
    print(f'  arms: {len(took["skin"])} triangles of reze arms and hands, {sewn} sewn at the shoulders')


def mirror_arm(m):

    """Her right arm replaced by her left, mirrored. The left is whole; the right had

    holes where an ornament sat at the shoulder. Her torso is symmetric to the vertex,

    so the mirrored arm's edge lands on her right shoulder's own vertices and is

    joined to them: one surface, no seam to sew."""

    import dressgen

    from scipy.spatial import cKDTree

    share = dressgen.arm_share(m, dressgen.weights_of(m))

    V = np.array([v[0] for v in m.vertices])

    T = holefill.slices(m)['skin']

    arm = (share[T] > 0.02).any(1)

    c = V[T].mean(1)

    left, right = T[arm & (c[:, 0] > 0)], T[arm & (c[:, 0] < 0)]

    keep = T[~(arm & (c[:, 0] < 0))]

    names = [b['name'] for b in m.bones]

    idx = {n: i for i, n in enumerate(names)}

    swap = lambda n: ''.join({'左': '右', '右': '左'}.get(ch, ch) for ch in n)
    flip = [idx.get(swap(n), i) for i, n in enumerate(names)]
    # her own right-side vertices the mirror lands on

    kept_ids = np.unique(keep)

    tree = cKDTree(V[kept_ids])

    new = {}

    for i in np.unique(left):

        p = V[i] * [-1, 1, 1]

        d, k = tree.query(p)

        if d < 1e-3:

            new[int(i)] = int(kept_ids[k])

            continue

        v = list(m.vertices[int(i)])

        v[0] = [float(p[0]), float(p[1]), float(p[2])]
        n = v[1]

        v[1] = [-float(n[0]), float(n[1]), float(n[2])]

        v[5] = [flip[b] if 0 <= b < len(flip) else b for b in v[5]]

        m.vertices.append(tuple(v))

        new[int(i)] = len(m.vertices) - 1

    mirrored = np.array([[new[int(a)], new[int(cc)], new[int(b)]] for a, b, cc in left])   # winding flipped

    _set(m, 'skin', np.concatenate([keep, mirrored]))

    joined = sum(1 for i in np.unique(left) if new[int(i)] < len(V))

    print(f'  arms: right arm ({len(right)} triangles) replaced by the left mirrored ({len(left)}), {joined} points joined to her shoulder')





def smooth_arms(m, n0, rounds=40, lam=0.5, mu=-0.53):

    """The bare arms smoothed where carrying them onto her bones creased them (at the

    elbow, where the two segments turn by different amounts): Taubin's two-step

    smoothing, which does not shrink the arm, over welded positions so no seam

    opens. Only what came in (`n0` on), the arm's own share over half and the hand

    left alone; the rims sewn to her stay put."""

    import dressgen

    V = np.array([v[0] for v in m.vertices])

    sh = dressgen.arm_share(m, dressgen.weights_of(m))

    hs = dressgen.hand_share(m)

    sl = holefill.slices(m)

    T = np.concatenate([sl[k] for k in ('skin', 'skin_fill', 'skin_hands') if k in sl])

    w = holefill.weld(V)

    rim = set(int(w[i]) for L in holefill.boundary_loops(V, T) for i in L)

    move = np.zeros(w.max() + 1, bool)

    idx = np.arange(len(V))

    # everything that came in, the hands excepted: the arms creased at the elbow, and

    # the back shows through the qipao's opening

    ok = (idx >= n0) & (hs < 0.3)

    move[w[ok]] = True

    for r in rim:

        move[r] = False

    nbr = [set() for _ in range(w.max() + 1)]

    for a, b, c in w[T]:

        nbr[a].update((b, c)); nbr[b].update((a, c)); nbr[c].update((a, b))

    P = np.zeros((w.max() + 1, 3))

    P[w] = V

    ids = np.where(move)[0]

    for _ in range(rounds):

        for f in (lam, mu):

            D = np.array([P[list(nbr[i])].mean(0) - P[i] if nbr[i] else np.zeros(3) for i in ids])

            P[ids] += f * D

    for i in np.where(move[w])[0]:

        v = list(m.vertices[int(i)])

        v[0] = [float(x) for x in P[w[i]]]

        m.vertices[int(i)] = tuple(v)

    print(f'  arms: {len(ids)} points of the bare arms smoothed')





def legs(m, base):

    """沉醉旖旎's stockings (thigh-high, to where her own thigh skin stops) and heels,

    carried onto her bones and sewn to her thighs."""

    from surface import Mesh

    d = PMX(LEGS)

    headswap.hatsplit(d, 'cloth01', 'shoes_cloth', on=FOOT, hair=r'^$^')

    headswap.hatsplit(d, 'metal', 'shoes_metal', on=FOOT, hair=r'^$^')

    DV = retarget(d, m)

    dsl = holefill.slices(d)

    take = {k: dsl[k] for k in ('stocking', 'shoes_cloth', 'shoes_metal') if k in dsl and len(dsl[k])}

    T = take['stocking']

    take['stocking'] = T[(DV[T][:, :, 1] < STOCKING_TOP + 0.15).all(1)]

    took, sewn = holefill.transplant(m, d, Mesh(DV, np.concatenate(list(take.values()))), take, ['skin_legs', 'skin_fill', 'skin_hands'], limit=1.0)

    for k, T in took.items():

        _material(m, d, os.path.dirname(LEGS), k, {'stocking': 'stockings'}.get(k, k), T, base)

    print(f'  legs: 沉醉旖旎 stockings and heels on, {sum(len(t) for t in took.values())} triangles, {sewn} sewn')





def prep():

    """lingguang without her ornaments, gloves, socks and shoes, her skin's holes filled

    and the new legs on."""

    shutil.rmtree(PREP, ignore_errors=True)

    shutil.copytree(os.path.join(os.path.dirname(HOST), 'textures'), os.path.join(PREP, 'textures'))

    m = PMX(HOST)

    for x in m.materials:

        if x['name'] in RENAME:

            x['name'] = x['name_en'] = RENAME[x['name']]

    F = np.array(m.faces).reshape(-1, 3)

    out, mats, at = [], [], 0

    for x in m.materials:

        n = x['fcount'] // 3

        blk = F[at:at + n]

        at += n

        if x['name'] in DECOR:

            continue

        out.append(blk)

        mats.append(x)

    m.materials = mats

    m.faces = np.concatenate(out).ravel().tolist()

    arms(m, PREP)



    n0 = len(m.vertices)
    fill(m, PREP)
    smooth_arms(m, n0)

    path = os.path.join(PREP, 'host.pmx')

    write_pmx(path, m)

    return path





def body():

    """lingguang as prepared, Makima's head on her (`headswap`)."""

    host = prep()

    m = PMX(host)

    drop = [x['name'] for x in m.materials if headswap.HEAD.search(x['name']) or x['name'] in ('头发', 'hair')]

    headswap.main(host, OUT, drop=drop, rename={}, head=HEAD, take=TAKE)

    shutil.rmtree(PREP, ignore_errors=True)





def qipao(path):

    """lingguang's qipao and the chains it hangs on, carried over by bone (the frames

    agree), its sheet copied beside it."""

    d = PMX(DONOR)

    x = next(x for x in d.materials if x['name'] == QIPAO)

    tex = d.textures[x['tex']]

    dst = 'qipao_' + os.path.basename(tex.replace(chr(92), '/'))

    shutil.copyfile(os.path.join(os.path.dirname(DONOR), tex.replace(chr(92), '/')),

                    os.path.join(os.path.dirname(path), 'textures', dst))

    chaingraft.main(DONOR, path, path, [QIPAO])

    rel = 'textures' + chr(92) + dst

    m = PMX(path)

    if rel not in m.textures:

        m.textures.append(rel)

        write_pmx(path, m)

    graftmaterial.main(DONOR, QIPAO, QIPAO, rel, target=path, out=path)





def black_qipao(path):

    """The qipao in black: its sheet recoloured into its own file (near-black, the

    print kept faint by its brightness), and the tassel hanging at the chest -- a

    loose shell of the qipao's own material -- taken off."""

    import roundring

    from PIL import Image

    m = PMX(path)

    sl = holefill.slices(m)

    V = np.array([v[0] for v in m.vertices])

    T = sl[QIPAO]

    drop = set()

    for vs in roundring.shells(V, T).values():

        P = V[vs]

        c = P.mean(0)

        if len(vs) < 100 and 15.0 < c[1] < 17.5 and c[2] < -1.8 and abs(c[0]) > 0.8:

            drop.update(int(i) for i in vs)

    gone = np.array([any(int(i) in drop for i in t) for t in T])
    # the bow and its two strands down the back (`qipaotrim`)
    import qipaotrim
    strands = qipaotrim.back_strands(V, T, verbose=False)
    print(f'  qipao: {int(strands.sum())} back bow and strand triangles off')
    gone |= strands

    x = next(x for x in m.materials if x['name'] == QIPAO)

    base = os.path.dirname(path)

    # the cloth lingguang paints skin onto (her cutouts' edges, the keyhole): off, so

    # the body's own skin shows there; recoloured black it was ragged dark patches

    import dressgen

    is_skin = dressgen.skin_toned(m, QIPAO, base)

    painted = is_skin(T).sum(1) >= 2

    print(f'  qipao: {int(painted.sum())} skin-painted triangles off')

    gone |= painted

    img = np.array(Image.open(os.path.join(base, m.textures[x['tex']].replace(chr(92), '/'))).convert('RGBA')).astype(float)

    L = img[..., :3] @ np.array([0.299, 0.587, 0.114])

    k = np.full_like(L, 14.0)          # flat black: no print

    img[..., 0], img[..., 1], img[..., 2] = k, k, k * 1.06

    rel = 'textures' + chr(92) + 'qipao_black.png'

    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(base, 'textures', 'qipao_black.png'))

    if rel not in m.textures:

        m.textures.append(rel)

    x['tex'] = m.textures.index(rel)

    x['sph'], x['sph_mode'] = -1, 0

    _set(m, QIPAO, T[~gone])

    write_pmx(path, m)

    print(f'  qipao: black sheet, {int(gone.sum())} tassel triangles off')





def cut_sleeves(path):

    """The qipao's sleeve caps off where the arm takes over (the arm bones' share at

    0.3, cut along that line): the left one had borne the shoulder ornament and was

    ragged without it. The arm painted black is the sleeve."""

    import dressgen

    m = PMX(path)

    sh = dressgen.arm_share(m, dressgen.weights_of(m))

    T = holefill.slices(m)[QIPAO]

    keep, gone, _, _ = dressgen.split_along(m, T, (sh - 0.3) * 10.0, [])

    _set(m, QIPAO, keep)

    write_pmx(path, m)

    print(f'  sleeves: {len(gone)} qipao triangles on the arms off')





def neckline(path):

    """The collar cut along the dress's neckline (`dressgen.neck_field`), the cloth split

    finer near the line first so the edge is a curve."""

    import dressgen

    m = PMX(path)

    T = holefill.slices(m)[QIPAO]

    T = dressgen.refine(m, T, lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)

    V = np.array([v[0] for v in m.vertices])

    keep, gone, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])

    _set(m, QIPAO, keep)

    write_pmx(path, m)

    print(f'  neckline: collar cut, {len(gone)} triangles off')





def close_back(path):

    """The qipao's back closed with its own cloth. lingguang's is open either side of a

    strip down the spine (her shawl lay over it), and taking off its skin-toned bits

    left small ragged holes beside it; on her the openings showed the bare body

    fitted in under it, lumpy where it had been carried onto her bones and pushed

    inside. Each opening is laid over her body's own surface (`holefill.patch`), the

    offset the rim stands off it carried in from the rim, so the cloth meets its

    edge without a step."""

    from surface import Mesh

    m = PMX(path)

    sl = holefill.slices(m)

    V = np.array([v[0] for v in m.vertices])

    body = Mesh(V, np.concatenate([sl[k] for k in SKINS if k in sl]))

    Q = sl[QIPAO]

    new = []

    for L in holefill.boundary_loops(V, Q):

        P = V[L]

        c = P.mean(0)

        if len(L) > 120 or c[2] < 0.15 or P[:, 1].min() < 14.4 or P[:, 1].max() > 18.1 or np.abs(c[0]) > 1.2:

            continue

        # the rim's normals face out of the back

        tris = holefill.patch(m, [int(i) for i in L], body, margin=0.04, behind=0.6, blend=0.5)

        new += tris

        print(f'  back: {len(L)}-vertex opening at y {P[:, 1].min():.2f}-{P[:, 1].max():.2f} closed, {len(tris)} triangles')

    if not new:

        return

    T = np.concatenate([Q, np.array(new, int)])

    _set(m, QIPAO, T)

    ids = np.unique(np.array(new))

    # the new cloth relaxed smooth, its rims held: laid over the fitted body it took

    # that body's lumps with it

    old_n = len(V)

    free = ids[ids >= old_n]

    if len(free):

        N_ = np.array(new, int)

        nbr = {int(i): set() for i in free}

        for a, b, c in N_:

            for p, q in ((a, b), (b, c), (c, a)):

                if p in nbr:

                    nbr[p].add(int(q))

                if q in nbr:

                    nbr[q].add(int(p))

        W = np.array([v[0] for v in m.vertices])

        for _ in range(30):

            W2 = W.copy()

            for i, js in nbr.items():

                if js:

                    W2[i] = 0.5 * W[i] + 0.5 * W[list(js)].mean(0)

            W = W2

        for i in free:

            v = list(m.vertices[int(i)])

            v[0] = [float(x) for x in W[int(i)]]

            m.vertices[int(i)] = tuple(v)

    V = np.array([v[0] for v in m.vertices])

    near = np.unique(T[np.isin(T, ids).any(1)])

    holefill.renormal(m, T, near)

    write_pmx(path, m)





def fit_body(path, margin=0.08, reach=1.2, ylo=10.0, rounds=6, radius=0.35):

    """The body brought inside the qipao. 塞勒涅's hips and waist are fuller than the

    body it was cut for, so at rest they stood out through it: every skin and stocking

    point above `ylo` that lies under the qipao (its closest point not on an open

    edge) and is not at least `margin` inside is moved in along the cloth's normal,

    the move spread smoothly over its neighbours so no crease shows."""

    from scipy.spatial import cKDTree

    from surface import Mesh

    m = PMX(path)

    sl = holefill.slices(m)

    V = np.array([v[0] for v in m.vertices])

    N = np.array([v[1] for v in m.vertices])

    Q = sl[QIPAO]

    rim = np.unique(np.concatenate(holefill.boundary_loops(V, Q)))

    edge_tree = cKDTree(V[rim])

    mesh = Mesh(V, Q)

    # only what came from the bare body: her own skin already fits her qipao

    ids = np.unique(np.concatenate([sl[k].ravel() for k in ('skin_fill', 'skin_hands') if k in sl]))

    ids = ids[V[ids, 1] > ylo]

    # the arms stay as they are: the sleeve fits them, and a point under the sleeve's

    # inner face reads as outside the body's side

    import dressgen

    share = dressgen.arm_share(m, dressgen.weights_of(m))

    ids = ids[share[ids] < 0.05]

    P = V[ids].copy()

    d, tri, bary = mesh.closest(P)

    f = Q[tri]

    n = (N[f] * bary[:, :, None]).sum(1)

    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9

    foot = (V[f] * bary[:, :, None]).sum(1)

    open_edge = edge_tree.query(foot)[0] < 0.05

    under = (d < reach) & ~open_edge

    tree = cKDTree(P)

    nb = tree.query_ball_point(P, radius)

    D = np.zeros_like(P)

    for _ in range(rounds):

        cur = P + D

        sg = ((cur - foot) * n).sum(1)

        need = under & (sg > -margin)

        D[need] -= n[need] * (sg[need] + margin)[:, None]

        # spread: each point takes the largest inward move near it, falling off with distance

        S = np.zeros_like(D)

        for i, js in enumerate(nb):

            js = np.asarray(js)

            if not np.any(D[js]):

                continue

            w = 1.0 - np.linalg.norm(P[js] - P[i], axis=1) / radius

            mag = np.linalg.norm(D[js], axis=1) * w

            k = js[np.argmax(mag)]

            S[i] = D[k] * w[np.argmax(mag)]

        D = np.where(np.linalg.norm(S, axis=1, keepdims=True) > np.linalg.norm(D, axis=1, keepdims=True), S, D)

    cur = P + D

    sg = ((cur - foot) * n).sum(1)

    for i, p in zip(ids, cur):

        v = list(m.vertices[int(i)])

        v[0] = [float(x) for x in p]

        m.vertices[int(i)] = tuple(v) if isinstance(m.vertices[int(i)], tuple) else v

    moved = np.linalg.norm(D, axis=1)

    print(f'  fit: {int((moved > 1e-4).sum())} body points moved in (largest {moved.max():.3f}); '

          f'{int((under & (sg > -margin + 1e-3)).sum())} still short of the margin')

    write_pmx(path, m)





def hide_covered(path, inside=0.06, edge=0.6):

    """Body skin under the qipao removed, measured against the qipao itself (signed

    distance): a point inside it, and not near any of its open edges (the slits, the

    cutouts, the neckline, the hem), goes."""

    from scipy.spatial import cKDTree

    from surface import Mesh

    m = PMX(path)

    sl = holefill.slices(m)

    V = np.array([v[0] for v in m.vertices])

    N = np.array([v[1] for v in m.vertices])

    Q = sl[QIPAO]

    rim = np.unique(np.concatenate(holefill.boundary_loops(V, Q)))

    edge_tree = cKDTree(V[rim])

    mesh = Mesh(V, Q)

    for name in ('skin_fill',):

        if name not in sl:

            continue

        T = sl[name]

        ids = np.unique(T)

        d, tri, bary = mesh.closest(V[ids])

        f = Q[tri]

        n = (N[f] * bary[:, :, None]).sum(1)

        foot = (V[f] * bary[:, :, None]).sum(1)

        sg = ((V[ids] - foot) * n).sum(1)

        far = edge_tree.query(V[ids])[0] > edge

        covered = np.zeros(len(V), bool)

        covered[ids[(sg < inside) & far & (d < 0.6)]] = True

        keep = T[~covered[T].all(1)]

        print(f'  covered: {len(T) - len(keep)} of {len(T)} {name} triangles under the qipao removed')

        _set(m, name, keep)

    write_pmx(path, m)





def paint_torso(path):

    """Her skin from the neckline down to the stockings' tops painted black with the

    arms (`dress_top`): lingguang's qipao is open across the back and at the waist (her

    shawl hid it), so the openings showed skin. Painted, they read as the dress's own

    black, and the qipao looks closed."""

    import dressgen

    m = PMX(path)

    total, painted = [], 0

    for name in ('skin', 'skin_fill', 'skin_hands'):

        sl = holefill.slices(m)

        if name not in sl or not len(sl[name]):

            continue

        T = dressgen.refine(m, sl[name], lambda C: np.abs(dressgen.neck_field(m, C)) < dressgen.NECK_REFINE, rounds=4)

        V = np.array([v[0] for v in m.vertices])

        below, neck, _, _ = dressgen.split_along(m, T, dressgen.neck_field(m, V), [])

        V = np.array([v[0] for v in m.vertices])

        # the legs stay skin: cut where the leg bones take over at the hip

        lw = leg_weight(m)

        paint, legs_, _, _ = dressgen.split_along(m, below, (lw - 0.5) * 10.0, [])

        # the hands stay skin

        hs = dressgen.hand_share(m)

        hs = np.concatenate([hs, np.zeros(len(m.vertices) - len(hs))])

        paint, hand, _, _ = dressgen.split_along(m, paint, (hs - 0.5) * 10.0, [])

        _set(m, name, np.concatenate([neck, legs_, hand]))

        top = holefill.slices(m)['dress_top']

        _set(m, 'dress_top', np.concatenate([top, paint]))

        painted += len(paint)

    dressgen.smooth_normals(m, holefill.slices(m)['dress_top'])

    write_pmx(path, m)

    print(f'  torso: {painted} skin triangles painted, neck to stocking tops')





def renormal(path):

    """Normals of everything carried onto her bones recomputed from its new shape: the

    retarget turned the hands and legs but not their normals, and the hands lit as if

    still facing the old way (pink, from behind)."""

    import dressgen

    m = PMX(path)

    sl = holefill.slices(m)

    for k in ('skin_arms', 'skin_fill'):

        if k in sl and len(sl[k]):

            dressgen.smooth_normals(m, sl[k])

    write_pmx(path, m)





def colliders(path):

    """The qipao's chains meet fat capsules on the thighs and shins, as the long-dress

    rigs do (a thigh 0.12 of the leg's length, a shin 0.15): the legs stay inside it."""

    import dressgen

    m = PMX(path)

    names = [b['name'] for b in m.bones]

    chain = set(i for i, b in enumerate(m.bones) if re.match(r'(qh|qzq)_\d+_\d+$', b['name']))

    mine = [r for r in m.rigids if r['bone'] in chain and r['mode'] != 0]

    groups = sorted(set(r['group'] for r in mine))

    B = {n: i for i, n in enumerate(names)}

    pos = lambda n: np.array(m.bones[B[n]]['pos'])

    L = np.linalg.norm(pos('左足') - pos('左足首'))

    added = 0

    for side in ('左', '右'):

        d_ = lambda n: side + n + ('D' if side + n + 'D' in B else '')

        for a, b, r, bn in ((pos(side + '足'), pos(side + 'ひざ'), 0.12 * L, d_('足')),

                            (pos(side + 'ひざ'), pos(side + '足首'), 0.15 * L, d_('ひざ'))):

            u = b - a

            h = np.linalg.norm(u)

            # as fat as fits under the qipao's panels at rest: a capsule starting inside

            # them threw the skirt off on the first frame. Never thinner than the leg.

            for q in mine:

                c = np.array(q['pos'])

                t = np.clip((c - a) @ u / (u @ u), 0, 1)

                half = q['size'][0] if q['shape'] != 1 else min(q['size'])

                r = min(r, np.linalg.norm(c - (a + t * u)) - half - 0.10)

            r = max(r, LEG_R[0] * L if 'ひざ' not in bn else LEG_R[1] * L)

            yv = -u / h

            zv = np.array([0.0, 0.0, -1.0]) - yv[2] * yv

            zv /= np.linalg.norm(zv)

            xv = np.cross(yv, zv)

            m.rigids.append(dict(name=f'qipao_leg_{side}{added}', name_en=f'qipao_leg_{added}', bone=B[bn],

                                 group=COLLIDER_GROUP, nocollide=sum(1 << g for g in groups), shape=2,

                                 size=[float(r), float(h), 0.0], pos=((a + b) / 2).tolist(),

                                 rot=dressgen.euler(np.stack([xv, yv, zv], 1)), mass=1.0, lin_damp=0.5,

                                 ang_damp=0.5, restitution=0.0, friction=0.0, mode=0))

            added += 1

    for r in mine:

        # meet the capsules, and the body's own bodies (group 0) as they did on

        # lingguang: chaingraft's group remap left that bit clear, and the centre-back

        # panel sagged in between the legs with nothing to rest on

        r['nocollide'] |= (1 << COLLIDER_GROUP) | 1

    # the body's own leg bodies as lingguang's, which her qipao was tuned against (the

    # frames agree): ours were fatter at the knee, and 32 panels started inside them

    d = PMX(DONOR)

    theirs = {r['name']: r for r in d.rigids if r['mode'] == 0}

    took = []

    for r in m.rigids:

        if r['mode'] == 0 and r['name'] in theirs and LEG.search(r['name']):

            t = theirs[r['name']]

            r.update(shape=t['shape'], size=list(t['size']), pos=list(t['pos']), rot=list(t['rot']))

            took.append(r['name'])

    print('  leg bodies as lingguang has them: ' + ', '.join(took))

    write_pmx(path, m)

    print(f'  collider radii: {[round(x["size"][0], 2) for x in m.rigids if x["name"].startswith("qipao_leg")]}')

    print(f'  colliders: {added} leg capsules in group {COLLIDER_GROUP}, met by {len(mine)} qipao bodies in groups {groups}')





def main():

    import dressgen

    shutil.rmtree(OUT, ignore_errors=True)

    body()

    black_qipao(PATH)

    cut_sleeves(PATH)

    neckline(PATH)
    fit_body(PATH, margin=0.03)


    hide_covered(PATH)

    dressgen.paint_arms(PATH, skins=('skin', 'skin_fill', 'skin_arms'), under=QIPAO)


    renormal(PATH)

    colliders(PATH)





if __name__ == '__main__':

    main()

