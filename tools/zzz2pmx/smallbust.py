"""Make a model's bust smaller without changing its shape, rig and all.

Each breast is scaled by one similarity about its upper attachment, the point
where the top of the cup meets the upper chest: the top line and the slope from
the neck stay put, the apex rises a little and the underbust lifts, so the
smaller bust sits as high as before instead of settling toward its base. The
skin, the cloth over it, the breast bones, their rigid bodies and joints all
take the same transform, so a layer that sat outside another still does, and
the physics fits the new mesh. The scale is exact inside each cup and eases to
nothing over a margin around it, so no crease shows where it meets the chest.

The field, for a point p:

    p' = p - a * W(p) * (p - C(p))            a = 1 - factor (per axis)

  W   1 inside either cup's ellipsoid about its centre, falling smoothly (C2)
      to 0 at --reach times its radii; the cups unite as 1 - (1-wL)(1-wR).
  C   the left pivot right of the midline, the right one left of it, blended
      smoothly across a strip --strip wide at x = 0, so between the breasts
      each side pulls toward its own pivot and the spacing stays natural.

The cup centres are the 胸 (breast) bones' x and y at --base along the bone's
axis 胸 -> 胸先 (the chest wall); the pivots sit --lift above and --depth in
front of the 胸 bone, on the surface where the upper pole begins. Since the
pivot is on the surface, the slope there is kept exactly. Vertices the head or
the arms carry are held back by their share, since those move with their own
bones. Normals turn with the field's Jacobian, vertex morphs inside the region
scale with it, SDEF points move.

    python tools/zzz2pmx/smallbust.py SRC.pmx OUT.pmx [factor=0.85]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmx import PMX
from pmxw import write_pmx


def smoother(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


class Field:
    def __init__(self, cl, cr, pl, pr, a, radii, back, reach, strip):
        # cl, cr: the cups' centres (where the region sits); pl, pr: the pivots
        self.cl, self.cr = np.asarray(cl, float), np.asarray(cr, float)
        self.pl, self.pr, self.a = np.asarray(pl, float), np.asarray(pr, float), np.asarray(a, float)
        self.rx, self.ry, self.rz = radii
        self.back, self.reach, self.strip = back, reach, strip

    def cup(self, P, c):
        d = P - c
        rz = np.where(d[:, 2] < 0, self.rz, self.back)   # front is -z
        rho = np.sqrt((d[:, 0] / self.rx) ** 2 + (d[:, 1] / self.ry) ** 2 + (d[:, 2] / rz) ** 2)
        return 1.0 - smoother((rho - 1.0) / (self.reach - 1.0))

    def weight(self, P):
        wl, wr = self.cup(P, self.cl), self.cup(P, self.cr)
        return 1.0 - (1.0 - wl) * (1.0 - wr)

    def centre(self, P):
        s = smoother((P[:, 0] + self.strip / 2) / self.strip)[:, None]
        return s * self.pl + (1 - s) * self.pr

    def disp(self, P, hold=None):
        W = self.weight(P)
        if hold is not None:
            W = W * hold
        return -self.a * W[:, None] * (P - self.centre(P)), W

    def apply(self, P, hold=None):
        d, W = self.disp(P, hold)
        return P + d, W

    def jacobian(self, P, hold=None, h=1e-4):
        J = np.empty((len(P), 3, 3))
        for k in range(3):
            e = np.zeros(3); e[k] = h
            J[:, :, k] = (self.apply(P + e, hold)[0] - self.apply(P - e, hold)[0]) / (2 * h)
        return J


def subtree(P, roots):
    kids = set(roots)
    grew = True
    while grew:
        grew = False
        for i, b in enumerate(P.bones):
            if b['parent'] in kids and i not in kids:
                kids.add(i); grew = True
    return kids


def main(a):
    P = PMX(a.src)
    names = [b['name'] for b in P.bones]
    s = a.factor
    S = np.array([s, a.sy if a.sy is not None else s, s])     # per-axis scale x, y, z
    kv = 1.0 - S
    k = 1.0 - S.prod() ** (1 / 3)                              # mean, for body sizes

    def cup(side):
        b, t = names.index(side + '胸'), names.index(side + '胸先')
        h, tl = np.array(P.bones[b]['pos']), np.array(P.bones[t]['pos'])
        c = h + a.base * (tl - h)
        # the pivot: the upper attachment, where the top of the cup meets the
        # upper chest, so the smaller cup keeps its top line and its apex rises
        # a little instead of the whole bust settling toward its base
        p = h + np.array([0.0, a.lift, -a.depth])
        return c, p
    (cl, pl), (cr, pr) = cup('左'), cup('右')
    F = Field(cl, cr, pl, pr, kv, (a.rx, a.ry, a.rz), a.back, a.reach, a.strip)

    # what the head and arms carry moves with them, not with the chest
    held = subtree(P, [names.index(n) for n in ('頭', '左腕', '右腕') if n in names])
    hold = np.array([1.0 - sum(w for b, w in zip(v[5], v[6][:len(v[5])]) if b in held and w > 0)
                     for v in P.vertices]).clip(0, 1)

    V = np.array([v[0] for v in P.vertices], float)
    N = np.array([v[1] for v in P.vertices], float)
    V2, W = F.apply(V, hold)
    on = W > 1e-7
    J = F.jacobian(V[on], hold[on])
    det = np.linalg.det(J)
    N2 = N.copy()
    n = np.einsum('vji,vj->vi', np.linalg.inv(J), N[on])        # J^-T n
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    N2[on] = n
    sdef = 0
    for i in np.where(on)[0]:
        v = list(P.vertices[i])
        v[0] = [float(x) for x in V2[i]]; v[1] = [float(x) for x in N2[i]]
        if v[4] == 3 and len(v) > 8:
            pts = np.array(v[8], float).reshape(3, 3)
            v[8] = [float(x) for x in F.apply(pts, np.full(3, hold[i]))[0].ravel()]
            sdef += 1
        P.vertices[i] = tuple(v)

    # vertex morphs: an offset is a difference, so it scales by the Jacobian
    Jfull = {int(i): J[q] for q, i in enumerate(np.where(on)[0])}
    touched = 0
    for m in P.morphs:
        if m['type'] != 1:
            continue
        out = []
        for o in m['offsets']:
            if o[0] in Jfull:
                out.append((o[0], [float(x) for x in Jfull[o[0]] @ np.array(o[1])])); touched += 1
            else:
                out.append(o)
        m['offsets'] = out

    # the breast rig: every 胸 bone and what hangs from it, their bodies, joints
    chain = subtree(P, [i for i, nm in enumerate(names) if '胸' in nm])
    for i in sorted(chain):
        b = P.bones[i]
        p = np.array([b['pos']], float)
        q, w = F.apply(p)
        b['pos'] = [float(x) for x in q[0]]
        if 'tail_offset' in b:
            Jb = F.jacobian(p)[0]
            b['tail_offset'] = [float(x) for x in Jb @ np.array(b['tail_offset'])]
    bodies = set()
    for j, r in enumerate(P.rigids):
        if r['bone'] in chain or '胸' in r['name']:
            bodies.add(j)
            q, w = F.apply(np.array([r['pos']], float))
            r['pos'] = [float(x) for x in q[0]]
            r['size'] = [float(x * (1 - k * w[0])) for x in r['size']]
    joints = 0
    for jt in P.joints:
        if jt['a'] in bodies or jt['b'] in bodies:
            jt['pos'] = [float(x) for x in F.apply(np.array([jt['pos']], float))[0][0]]
            joints += 1

    write_pmx(a.out, P)
    core = W > 1 - 1e-6
    print(f'{os.path.basename(a.out)}: bust x{np.round(S, 3).tolist()} about pivots L {np.round(pl, 3).tolist()} '
          f'R {np.round(pr, 3).tolist()} (cups centred L {np.round(cl, 3).tolist()})')
    print(f'  vertices: {int(core.sum())} scaled exactly, {int((on & ~core).sum())} in the margin, '
          f'{int(((hold < 1) & on).sum())} held back by head/arm share, {sdef} SDEF')
    print(f'  field Jacobian det over moved vertices: {det.min():.3f} .. {det.max():.3f} '
          f'(exact = {S.prod():.3f}; must stay > 0)')
    print(f'  rig: {len(chain)} bones, {len(bodies)} rigid bodies, {joints} joints; '
          f'{touched} morph offsets re-scaled')
    if det.min() <= 0:
        sys.exit('field folds space; widen --reach')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('src')
    p.add_argument('out')
    p.add_argument('factor', nargs='?', type=float, default=0.85)
    p.add_argument('--base', type=float, default=0.35,
                   help='cup centre depth as a fraction along 胸 -> 胸先 (0.35: the base on makima)')
    p.add_argument('--sy', type=float, default=None, help='height scale, if not the factor')
    p.add_argument('--lift', type=float, default=1.25,
                   help='pivot height above the 胸 bone: the upper attachment (1.25 on makima)')
    p.add_argument('--depth', type=float, default=0.45,
                   help='pivot forward of the 胸 bone: the chest wall there (0.45 on makima)')
    p.add_argument('--rx', type=float, default=0.8, help='cup radius across')
    p.add_argument('--ry', type=float, default=1.1, help='cup radius up/down')
    p.add_argument('--rz', type=float, default=1.35, help='cup radius forward of the pivot')
    p.add_argument('--back', type=float, default=0.6, help='cup radius behind the pivot')
    p.add_argument('--reach', type=float, default=1.6, help='where the ease ends, in cup radii')
    p.add_argument('--strip', type=float, default=0.5, help='width of the blend between sides at x=0')
    main(p.parse_args())
