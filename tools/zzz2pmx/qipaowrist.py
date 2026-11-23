# -*- coding: utf-8 -*-
"""陵光1.0's bare hands on reze-lingguang's arms, welded at the wrist.

    import qipaowrist; qipaowrist.hands(path)

The same contract as qipaosimple.hands: a model after the head swap and the arm
mirror, still wearing lingguang's 手套, comes out with the gloves off and 陵光's
skin and nails on as `皮肤_hands` and `指甲`.

What it does at the join, and why:

- Her arm's skin was shaped to sit under the glove's cuff: over its last 0.65 it
  narrows to a small round rim (0.18-0.22) while 陵光's wrist there, and 陵光's own
  forearm, stay oval (0.19 across, 0.32 front to back). Squeezing the hand's ring
  onto that rim left a pinch at the wrist and the hand flaring out of it right
  after -- the step. Here the hand is left exactly as 陵光 made it; her arm's last
  0.65 is moved out (radially, per angle round the arm) to meet the hand's ring,
  arriving with the hand's own slope, by a Hermite blend that leaves her ring at
  -0.65 and everything above it untouched.
- The hand's first band (its 9-point ring to the next ring in) is taken off and
  sewn again from her 12 rim points: the hand's new edge is her rim's vertices
  themselves (copies with the hand's texture places, at the same positions, with
  the same weights), so there is no crack -- the old seam laid 9 points on a
  12-sided edge, T-junctions that show as a hairline -- and no gap however the
  wrist bends.
- The rim takes 陵光's wrist weights (about 80% 手捩, 20% 手首) rather than her
  glove-cuff 97/3, so the weight runs smoothly from her forearm into 陵光's hand.
- Normals are rebuilt across arm and hand together for the whole changed region,
  so the shading and the outline do not split at the ring.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import holefill
import roundring
from pmx import PMX
from pmxw import write_pmx

M = 'public/models/'
LG = M + '深空之眼—陵光2.0/陵光1.0.pmx'
ARM = '皮肤1'
REACH = 0.65      # how far up her forearm the arm is reshaped to meet the hand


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


class Frame:
    """Cylindrical coordinates round the forearm: s along it from her rim, the angle
    round it, the distance from its line."""

    def __init__(self, c, ax):
        self.c, self.ax = c, ax
        e1 = np.cross(ax, [0.0, 0.0, 1.0])
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(ax, self.e1)

    def of(self, P):
        R = np.atleast_2d(P) - self.c
        s = R @ self.ax
        R = R - np.outer(s, self.ax)
        return s, np.arctan2(R @ self.e2, R @ self.e1), np.linalg.norm(R, axis=1), R


def _round(a, r):
    """r as a periodic function of the angle, from samples."""
    o = np.argsort(a)
    a, r = np.asarray(a)[o], np.asarray(r)[o]
    return lambda q: np.interp(q, a, r, period=2 * np.pi)


def _hermite(t, d0, d1, L):
    """A change that is d0 with slope d1 at t=0 and gone, flat, at t=1 (s = t L)."""
    t = np.clip(t, 0, 1)
    return d0 * (2 * t ** 3 - 3 * t ** 2 + 1) + d1 * L * (t ** 3 - 2 * t ** 2 + t)


def _closest_uv(P, tri_P, tri_UV):
    """The texture place of the nearest point of some triangles, by barycentrics."""
    best, buv = 1e9, None
    for (a, b, c), (ua, ub, uc) in zip(tri_P, tri_UV):
        # closest point on the triangle (Ericson)
        ab, ac, ap = b - a, c - a, P - a
        d1, d2 = ab @ ap, ac @ ap
        if d1 <= 0 and d2 <= 0:
            w = (1, 0, 0)
        else:
            bp = P - b
            d3, d4 = ab @ bp, ac @ bp
            cp = P - c
            d5, d6 = ab @ cp, ac @ cp
            vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
            if d3 >= 0 and d4 <= d3:
                w = (0, 1, 0)
            elif vc <= 0 and d1 >= 0 and d3 <= 0:
                v = d1 / (d1 - d3)
                w = (1 - v, v, 0)
            elif d6 >= 0 and d5 <= d6:
                w = (0, 0, 1)
            elif vb <= 0 and d2 >= 0 and d6 <= 0:
                v = d2 / (d2 - d6)
                w = (1 - v, 0, v)
            elif va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
                v = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                w = (0, 1 - v, v)
            else:
                den = 1 / (va + vb + vc)
                v, u = vb * den, vc * den
                w = (1 - v - u, v, u)
        q = w[0] * a + w[1] * b + w[2] * c
        dd = np.linalg.norm(P - q)
        if dd < best:
            best, buv = dd, w[0] * ua + w[1] * ub + w[2] * uc
    return buv


def hands(path):
    """陵光1.0's own hands in place of her gloves, welded to her forearms."""
    from scipy.spatial import cKDTree
    from surface import Mesh
    m = PMX(path)
    d = PMX(LG)
    DV = np.array([v[0] for v in d.vertices])
    DUV = np.array([v[2] for v in d.vertices])
    V = np.array([v[0] for v in m.vertices])
    HB = {b['name']: np.array(b['pos']) for b in m.bones}
    hb = {b['name']: i for i, b in enumerate(m.bones)}
    dn = [b['name'] for b in d.bones]
    dsl = holefill.slices(d)
    arm = holefill.slices(m)[ARM]
    dw = holefill.weld(DV)
    take = {'皮肤': [], '指甲': []}
    sides = {}
    for side in ('左', '右'):
        wr, el = HB[side + '手首'], HB[side + 'ひじ']
        ax = (wr - el) / np.linalg.norm(wr - el)
        rim = max([L for L in holefill.boundary_loops(V, arm) if np.linalg.norm(V[L].mean(0) - wr) < 1.0], key=len)
        fr = Frame(V[rim].mean(0), ax)
        for k in take:
            T = dsl[k]
            near = T[(np.linalg.norm(DV[T] - wr, axis=2) < 3.0).all(1)]
            if k == '皮肤':
                # the hand as the whole piece it is in 陵光, with its own ring at the wrist
                keep = []
                for vs in roundring.shells(DV, near).values():
                    vs = np.asarray(list(vs))
                    if (DV[vs].mean(0) - wr) @ ax > 0:
                        keep.append(vs)
                ok = np.zeros(len(DV), bool)
                ok[np.concatenate(keep)] = True
                hand = near[ok[near].all(1)]
                ring0 = max([L for L in holefill.boundary_loops(DV, hand) if np.linalg.norm(DV[L].mean(0) - wr) < 1.0], key=len)
                # its first band off: it is sewn again from her rim's own points
                r0 = np.isin(dw, dw[ring0])
                band = hand[r0[hand].any(1)]
                rest = hand[~r0[hand].any(1)]
                ring1 = max([L for L in holefill.boundary_loops(DV, rest) if np.linalg.norm(DV[L].mean(0) - wr) < 1.0], key=len)
                take[k].append(rest)
                sides[side] = dict(fr=fr, rim=[int(i) for i in rim], ring0=[int(i) for i in ring0],
                                   ring1=[int(i) for i in ring1], band=band)
            else:
                take[k].append(near[((fr.of(DV[near].reshape(-1, 3))[0].reshape(-1, 3)) > -0.02).all(1)])
    take_all = {k: np.concatenate(v) for k, v in take.items()}
    took, _ = holefill.transplant(m, d, Mesh(DV, np.concatenate(list(take_all.values()))), take_all, [ARM], limit=0.0)
    # donor vertex -> its copy in the model
    nd = {}
    for k in take_all:
        for td, tm in zip(np.asarray(take_all[k]).reshape(-1), np.asarray(took[k]).reshape(-1)):
            nd[int(td)] = int(tm)

    def donor_weights(i):
        v = d.vertices[int(i)]
        wd = {}
        for bi, ww in zip(v[5], v[6]):
            if ww > 1e-5 and 0 <= bi < len(dn) and dn[bi] in hb:
                wd[hb[dn[bi]]] = wd.get(hb[dn[bi]], 0.0) + float(ww)
        top = sorted(wd.items(), key=lambda x: -x[1])[:4]
        tot = sum(x[1] for x in top) or 1.0
        return [x[0] for x in top] + [0] * (4 - len(top)), [x[1] / tot for x in top] + [0.0] * (4 - len(top))

    W = np.array([v[0] for v in m.vertices])
    arm_ids = np.unique(arm)
    bridges = []
    changed = []
    for side, S in sides.items():
        fr = S['fr']
        # 陵光's wrist: its ring's radius at each angle, and the slope of the hand
        # leaving it (to its next ring in)
        s0, a0, rr0, _ = fr.of(DV[S['ring0']])
        s1, a1, rr1, _ = fr.of(DV[S['ring1']])
        R0, R1 = _round(a0, rr0), _round(a1, rr1)
        ds_h = float(np.mean(s1) - np.mean(s0))
        slope_h = lambda q: (R1(q) - R0(q)) / ds_h
        # her forearm: every arm point within REACH of the rim moved out along its
        # angle so the rim lands on 陵光's ring with the hand's slope
        sa, aa, ra, _ = fr.of(W[S['rim']])
        Ra = _round(aa, ra)
        near = arm_ids[np.linalg.norm(W[arm_ids] - fr.c, axis=1) < REACH + 0.6]
        s, a, r, Rv = fr.of(W[near])
        sel = (s < 0.05) & (s > -REACH)
        # her own slope into the rim, from the ring just above it
        up = (s < -0.15) & (s > -0.45)
        R_up = _round(a[up], r[up])
        s_up = float(np.mean(s[up]))
        slope_a = lambda q: (Ra(q) - R_up(q)) / (0 - s_up)
        for i, si, ai, ri, Ri in zip(near[sel], s[sel], a[sel], r[sel], Rv[sel]):
            d0 = R0(ai) - Ra(ai)
            d1 = slope_h(ai) - slope_a(ai)
            # measured from the rim, up the arm: t runs 0 at the rim to 1 at REACH
            t = -min(si, 0.0) / REACH
            dr = _hermite(t, d0, -d1, REACH)
            v = list(m.vertices[int(i)])
            p = np.array(v[0]) + (Ri / max(ri, 1e-9)) * dr
            if si > -1e-3:
                # the rim itself onto the hand's ring exactly, across too
                p = p - si * fr.ax + np.mean(s0) * fr.ax
            v[0] = [float(x) for x in p]
            m.vertices[int(i)] = tuple(v)
            changed.append(int(i))
        W = np.array([v[0] for v in m.vertices])
        # the rim's weights 陵光's at its wrist (each point the nearest ring point's),
        # for her arm's rim points and the hand's copies of them alike
        rim_pos = holefill.weld(W)
        rim_all = arm_ids[np.isin(rim_pos[arm_ids], rim_pos[S['rim']])]
        tree0 = cKDTree(DV[S['ring0']])
        for i in rim_all:
            bones, wts = donor_weights(S['ring0'][tree0.query(W[int(i)])[1]])
            v = list(m.vertices[int(i)])
            v[4], v[5], v[6] = 2, bones, wts
            m.vertices[int(i)] = tuple(v)
        # the hand's new edge: her rim's points, copied with the hand's texture
        # places (the nearest point of the band they replace)
        band = S['band']
        dup = []
        for i in S['rim']:
            v = list(m.vertices[i])
            v[2] = [float(x) for x in _closest_uv(W[i], DV[band], DUV[band])]
            m.vertices.append(tuple(v))
            dup.append(len(m.vertices) - 1)
        W = np.array([v[0] for v in m.vertices])
        A = dup
        B = [nd[i] for i in S['ring1']]
        turn = lambda L: np.sum(np.diff(np.unwrap(fr.of(W[L])[1])))
        if np.sign(turn(A)) != np.sign(turn(B)):
            B = B[::-1]
        j = int(np.argmin(np.linalg.norm(W[B] - W[A[0]], axis=1)))
        B = B[j:] + B[:j]
        tris = holefill._bridge(A, B, W)
        # facing out of the arm
        P = W[np.array(tris)]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        out = fr.of(P.mean(1))[3]
        if (fn * out).sum() < 0:
            tris = [[x, z, y] for x, y, z in tris]
        bridges += tris
        # the hand's original UV span across the seam, so a stretched triangle shows
        uvs = np.array([v[2] for v in m.vertices])[np.array(tris)]
        span = np.max(np.ptp(uvs, axis=1))
        print(f'  hands: {side} wrist welded, her {len(A)} rim points to the hand\'s next ring of {len(B)} '
              f'({len(tris)} triangles, widest texture span {span:.3f}); her arm reshaped over {REACH} '
              f'(rim moved {np.abs(R0(aa) - ra).max():.3f} at most)')
    took['皮肤'] = np.concatenate([np.asarray(took['皮肤'], int).reshape(-1, 3), np.array(bridges, int)])
    _paint_and_add(m, d, path, took, take_all, DV, HB)
    # one smooth shading across arm, seam and hand over all that moved
    sl = holefill.slices(m)
    R = np.concatenate([sl[ARM], sl['皮肤_hands']])
    W = np.array([v[0] for v in m.vertices])
    near = np.unique(R[np.min([np.linalg.norm(W[R] - HB[s + '手首'], axis=2).max(1) for s in ('左', '右')], 0) < REACH + 1.2])
    holefill.renormal(m, R, near)
    write_pmx(path, m)
    print(f'  hands: 陵光 hands on ({len(took["皮肤"])} skin, {len(took["指甲"])} nail triangles), '
          f'{len(bridges)} at the wrists; gloves off')


def _paint_and_add(m, d, path, took, take, DV, HB):
    """陵光's sheets, toned to her skin, as the hands' two materials; gloves off."""
    from PIL import Image
    base = os.path.dirname(path)

    def tone(img_path, uvs):
        im = np.array(Image.open(img_path).convert('RGB')).astype(float)
        h_, w_ = im.shape[:2]
        c = im[(uvs[:, 1] % 1 * h_).astype(int).clip(0, h_ - 1), (uvs[:, 0] % 1 * w_).astype(int).clip(0, w_ - 1)]
        sk = (c[:, 0] > 165) & (c[:, 0] > c[:, 2] + 18) & (c[:, 1] > 115)
        return np.median(c[sk], axis=0)
    Wm = np.array([v[0] for v in m.vertices])
    UVm = np.array([v[2] for v in m.vertices])
    A_ = holefill.slices(m)[ARM]
    xa = next(x for x in m.materials if x['name'] == ARM)
    near_arm = np.unique(A_)
    near_arm = near_arm[np.min([np.linalg.norm(Wm[near_arm] - HB[s + '手首'], axis=1) for s in ('左', '右')], 0) < 1.5]
    hers = tone(os.path.join(base, m.textures[xa['tex']].replace(chr(92), '/')), UVm[near_arm])
    DUV = np.array([v[2] for v in d.vertices])
    hand_ids = np.unique(take['皮肤'])
    lgtex = os.path.join(os.path.dirname(LG), d.textures[next(x for x in d.materials if x['name'] == '皮肤')['tex']].replace(chr(92), '/'))
    theirs = tone(lgtex, DUV[hand_ids[np.min([np.linalg.norm(DV[hand_ids] - HB[s + '手首'], axis=1) for s in ('左', '右')], 0) < 1.5]])
    gain = hers / np.maximum(theirs, 1)
    print(f'  hands: 陵光 skin tone {np.round(theirs).tolist()} matched to hers {np.round(hers).tolist()}')
    F = np.array(m.faces).reshape(-1, 3)
    for k, name in (('皮肤', '皮肤_hands'), ('指甲', '指甲')):
        proto = next(x for x in d.materials if x['name'] == k)
        new = dict(proto)
        new['name'] = new['name_en'] = name
        tex = d.textures[proto['tex']]
        dst = 'lg_hand_' + os.path.basename(tex.replace(chr(92), '/'))
        pic = np.array(Image.open(os.path.join(os.path.dirname(LG), tex.replace(chr(92), '/'))).convert('RGBA')).astype(float)
        pic[..., :3] = np.clip(pic[..., :3] * gain, 0, 255)
        os.makedirs(os.path.join(base, 'textures'), exist_ok=True)
        Image.fromarray(pic.astype(np.uint8)).save(os.path.join(base, 'textures', dst))
        rel = 'textures' + chr(92) + dst
        if rel not in m.textures:
            m.textures.append(rel)
        new['tex'] = m.textures.index(rel)
        own = next(x for x in m.materials if x['name'] == ARM)
        new['toon_shared'], new['toon'] = own['toon_shared'], own['toon']
        new['sph'], new['sph_mode'] = -1, 0
        T = np.asarray(took[k], int).reshape(-1, 3)
        new['fcount'] = len(T) * 3
        m.materials.append(new)
        F = np.concatenate([F, T])
    m.faces = F.ravel().tolist()
    _set(m, '手套', np.zeros((0, 3), int))
    m.materials = [x for x in m.materials if x['name'] != '手套']


if __name__ == '__main__':
    hands(sys.argv[1])
