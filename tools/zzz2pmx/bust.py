# -*- coding: utf-8 -*-
"""A smaller bust, in the original Makima's shape, as a step after a build.

    python tools/zzz2pmx/bust.py IN.pmx OUT.pmx
    import bust; bust.apply(path)                       # in place

The reference is the original Makima (public/models/makima): reze's body in her
shirt, so cloth over a breast, as the qipao is. reze's own files do not serve: her
skin is cut away under her tops, and the tops carry a bow and ribbons at the
sternum that read as bust. A model already done says so in its comment and is left
alone, so a second call does not shrink it again.

The bust is measured, not guessed: how far it stands out of its own chest wall, all
over the front, against how far the reference's stands out of hers.

THE FRAME. The two bodies are put in one frame first: height from the arm line (腕)
down, in units of 腕 -> 上半身2; width in units of 腕's x; depth in the mean of the two.
lingguang's torso is 0.93 of reze's in those terms and her legs much longer, so a
similarity on the skeleton would set the reference's bust a tenth too low on her.

THE BUST. In that frame each body is read in horizontal slices, in polar coordinates
about the torso's centre line (midway between its front and back, under the
collarbone and below the bust): R(theta, t) is the outermost surface of the torso's
materials along the ray at angle theta from straight ahead, at height t. Polar and
not a height field along z because a large bust is large to the side too -- in the
qipao it stands out to x 1.66 where the reference's ends at 1.38 -- and only a ray
that turns with the torso can measure and take that in. The chest wall, per ray, is
the straight line in t from the surface under the collarbone to the surface below the
underbust; the bust's EXCESS is the surface's distance out of that wall. The two
torsos are alike above and below the bust (their walls), so the difference in excess
is the difference in bust.

The reference's excess, carried over in frame units, is what the excess should be.
The ratio of the two is the shrink, per ray, never above 1: the bust only gets
smaller, its lower pole is not pulled down to where the reference's sits. The ratio
is smoothed and eased to 1 toward the collarbone, the waist and the sides, and is
made symmetric.

THE FIELD moves a point along its own ray, for a point at radius r out of a wall at Rw:

    e  = r - Rw(theta, t)                 how far it stands out of the wall
    r' = Rw + g(e)                        g(e) = e * (s + (1 - s) * exp(-e / E0))

g is e*s once clear of the wall and e itself at the wall, with slope 1 there, so the
surface leaves the wall as before and nothing inside the wall moves. g' >= s - 0.14
(1 - s) > 0, so along every ray r' is strictly increasing in r: the Jacobian's
determinant is (r'/r) g' > 0 everywhere -- no folds -- and a layer that lay outside
another along the ray still does, so the qipao stays over the skin. Skin, qipao, the
breast bones, their rigid bodies and joints all go through the same field. Normals
turn with J^-T, vertex morph offsets with J, SDEF points move. What the head or the
arms carry (hair, sleeves) is held back by its share.
"""
import argparse
import os
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter, distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import holefill
from pmx import PMX
from pmxw import write_pmx

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
REFS = {
    # the original Makima: reze's body in her shirt -- cloth over a breast, as the qipao is
    'makima': ('public/models/makima/makima.pmx', ('skin', 'shirt')),
}

# the grid: theta in radians from straight ahead (+ toward +x), t = (y - 腕.y) / (腕.y - 上半身2.y)
DQ = DT = 0.01
QS = np.arange(-1.9, 1.9 + DQ / 2, DQ)
TS = np.arange(-1.55, 0.35 + DT / 2, DT)
T0, T1 = 0.14, -1.28      # the wall's ends: under the collarbone, below the underbust
DEPTH = 0.55              # the centre line behind the front, frame units
QMAX = 1.6                # the region's half-width in theta (92 degrees)
EASE = (0.6, 0.95)        # the shrink eases to nothing between these region radii
E0 = 0.05                 # how soon g leaves the wall's slope, model units
SMOOTH = 0.06             # the ratio's blur, grid units of t and theta
FLOOR = 0.35              # never shrink a ray's excess below this


def smoother(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


def subtree(m, roots):
    kids = set(roots)
    grew = True
    while grew:
        grew = False
        for i, b in enumerate(m.bones):
            if b['parent'] in kids and i not in kids:
                kids.add(i)
                grew = True
    return kids


def held_share(m):
    """per vertex, the weight on what the head or the arms carry"""
    names = [b['name'] for b in m.bones]
    held = np.zeros(len(m.bones), bool)
    for i in subtree(m, [names.index(n) for n in ('頭', '左腕', '右腕') if n in names]):
        held[i] = True
    return np.array([sum(w for b, w in zip(v[5], v[6][:len(v[5])]) if b >= 0 and held[b] and w > 0)
                     for v in m.vertices]).clip(0, 1)


def torso_materials(m):
    sl = holefill.slices(m)
    hold = held_share(m)
    return [k for k, T in sl.items() if len(T) and hold[np.unique(T)].mean() < 0.5]


def raster(P, T, xs, ys):
    """the least P[:, 2] of the triangles T over the grid xs x ys (P[:, :2] in grid
    coordinates, any equal spacing per axis); nan where none"""
    hx, hy = xs[1] - xs[0], ys[1] - ys[0]
    G = np.stack([(P[:, 0] - xs[0]) / hx, (P[:, 1] - ys[0]) / hy, P[:, 2]], 1)
    A = G[T]
    Z = np.full((len(ys), len(xs)), np.inf)
    lo = np.maximum(np.floor(A[:, :, :2].min(1)).astype(int) + 1, 0)
    hi = np.minimum(np.floor(A[:, :, :2].max(1)).astype(int), [len(xs) - 1, len(ys) - 1])
    ok = (hi >= lo).all(1) & np.isfinite(A).all((1, 2))
    A, lo, hi = A[ok], lo[ok], hi[ok]
    K = 6

    def hit(q0, q1, q2, ix, iy):
        d = (q1[..., 0] - q0[..., 0]) * (q2[..., 1] - q0[..., 1]) - (q2[..., 0] - q0[..., 0]) * (q1[..., 1] - q0[..., 1])
        d = np.where(np.abs(d) < 1e-12, np.nan, d)
        w1 = ((ix - q0[..., 0]) * (q2[..., 1] - q0[..., 1]) - (q2[..., 0] - q0[..., 0]) * (iy - q0[..., 1])) / d
        w2 = ((q1[..., 0] - q0[..., 0]) * (iy - q0[..., 1]) - (ix - q0[..., 0]) * (q1[..., 1] - q0[..., 1])) / d
        w0 = 1 - w1 - w2
        ins = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        z = w0 * q0[..., 2] + w1 * q1[..., 2] + w2 * q2[..., 2]
        np.minimum.at(Z, (iy[ins], ix[ins]), z[ins])

    small = (hi - lo).max(1) < K
    a, l, u = A[small], lo[small], hi[small]
    for dx in range(K):
        for dy in range(K):
            ix, iy = l[:, 0] + dx, l[:, 1] + dy
            k = (ix <= u[:, 0]) & (iy <= u[:, 1])
            hit(a[k, 0], a[k, 1], a[k, 2], ix[k], iy[k])
    for i in np.where(~small)[0]:
        IX, IY = np.meshgrid(np.arange(lo[i, 0], hi[i, 0] + 1), np.arange(lo[i, 1], hi[i, 1] + 1))
        IX, IY = IX.ravel(), IY.ravel()
        q = [np.broadcast_to(A[i, j], (len(IX), 3)) for j in range(3)]
        hit(q[0], q[1], q[2], IX, IY)
    Z[~np.isfinite(Z)] = np.nan
    return Z


def fill(Z):
    bad = np.isnan(Z)
    if bad.any() and not bad.all():
        _, (iy, ix) = distance_transform_edt(bad, return_indices=True)
        Z = Z[iy, ix]
    return Z


class Frame:
    """the shared frame (u, t, w) and, in it, the torso's centre line wc(t)"""

    def __init__(self, m, V=None, T=None):
        names = [b['name'] for b in m.bones]
        B = lambda n: np.array(m.bones[names.index(n)]['pos'], float)
        arm, u2 = B('左腕'), B('上半身2')
        self.y0, self.H, self.X = arm[1], arm[1] - u2[1], arm[0]
        self.L = np.sqrt(self.H * self.X)
        # the centre line: DEPTH behind the front of the midline, at the wall's two
        # ends, straight between -- set off the front, so that the two bodies' rays
        # meet their fronts alike whatever their backs do
        P = self.to(V)
        us = np.array([-0.02, 0.0, 0.02])
        mid = fill(np.nanmean(raster(P, T, us, TS), axis=1)[:, None])[:, 0] + DEPTH
        j0, j1 = np.argmin(np.abs(TS - T0)), np.argmin(np.abs(TS - T1))
        self.c0, self.c1 = mid[j0], mid[j1]

    def wc(self, t):
        f = (t - T1) / (T0 - T1)
        return self.c1 + (self.c0 - self.c1) * f

    def to(self, P):
        P = np.asarray(P, float)
        return np.stack([P[:, 0] / self.X, (P[:, 1] - self.y0) / self.H, P[:, 2] / self.L], 1)

    def back(self, Q):
        return np.stack([Q[:, 0] * self.X, Q[:, 1] * self.H + self.y0, Q[:, 2] * self.L], 1)

    def polar(self, P):
        """model points -> (theta, t, r)"""
        Q = self.to(P)
        d = Q[:, 2] - self.wc(Q[:, 1])
        return np.stack([np.arctan2(Q[:, 0], -d), Q[:, 1], np.hypot(Q[:, 0], d)], 1)

    def cart(self, A):
        """(theta, t, r) -> model points"""
        Q = np.stack([A[:, 2] * np.sin(A[:, 0]), A[:, 1], self.wc(A[:, 1]) - A[:, 2] * np.cos(A[:, 0])], 1)
        return self.back(Q)


def outline(F, V, T):
    """R(theta, t): the outermost surface along each ray, symmetric in theta"""
    A = F.polar(V)
    keep = (np.abs(A[T][:, :, 0]).max(1) < 2.4) & ((A[T][:, :, 0].max(1) - A[T][:, :, 0].min(1)) < 1.0)
    R = -raster(A * [1, 1, -1], T[keep], QS, TS)
    R = np.where(np.isnan(R) | np.isnan(R[:, ::-1]), np.nan, (R + R[:, ::-1]) / 2)
    return fill(R)


def region_radius():
    Qg, Tg = np.meshgrid(QS, TS)
    tc, tb = (T0 + T1) / 2, (T0 - T1) / 2
    return (np.abs(Qg / QMAX) ** 4 + np.abs((Tg - tc) / tb) ** 4) ** 0.25


def wall_of(R):
    j0, j1 = np.argmin(np.abs(TS - T0)), np.argmin(np.abs(TS - T1))
    W = R.copy()
    f = ((TS[j1:j0 + 1] - TS[j1]) / (TS[j0] - TS[j1]))[:, None]
    W[j1:j0 + 1] = R[j1] * (1 - f) + R[j0] * f
    return W


def body(m, mats=None):
    mats = mats or torso_materials(m)
    sl = holefill.slices(m)
    T = np.concatenate([sl[k] for k in mats if k in sl and len(sl[k])])
    V = np.array([v[0] for v in m.vertices], float)
    F = Frame(m, V, T)
    R = outline(F, V, T)
    W = wall_of(R)
    return F, R, W, np.where(region_radius() < 1, R - W, 0.0), T, mats


class Field:
    def __init__(self, F, W, s):
        self.F = F
        self.W = RectBivariateSpline(TS, QS, W, kx=3, ky=3)
        self.S = RectBivariateSpline(TS, QS, s, kx=3, ky=3)
        self.E0 = E0 / F.L

    def apply(self, P, hold=None):
        P = np.asarray(P, float)
        A = self.F.polar(P)
        q, t, r = A[:, 0], A[:, 1], A[:, 2]
        inside = (q > QS[0]) & (q < QS[-1]) & (t > TS[0]) & (t < TS[-1])
        qc, tc = np.clip(q, QS[0], QS[-1]), np.clip(t, TS[0], TS[-1])
        W = self.W.ev(tc, qc)
        s = np.where(inside, np.clip(self.S.ev(tc, qc), FLOOR, 1.0), 1.0)
        if hold is not None:
            s = 1 - (1 - s) * hold
        e = r - W
        move = (e > 0) & (s < 1)
        if not move.any():
            return P.copy()
        e = np.maximum(e, 0)
        g = e * (s + (1 - s) * np.exp(-e / self.E0))
        B = A[move].copy()
        B[:, 2] = W[move] + g[move]
        out = P.copy()
        out[move] = self.F.cart(B)
        return out

    def jacobian(self, P, hold=None, h=1e-4):
        J = np.empty((len(P), 3, 3))
        for k in range(3):
            d = np.zeros(3); d[k] = h
            J[:, :, k] = (self.apply(P + d, hold) - self.apply(P - d, hold)) / (2 * h)
        return J


def design(m, ref='makima', log=print):
    """the field for model m: its wall, and the shrink that gives it the reference's bust"""
    path, mats = REFS[ref]
    FR, RR, WR, eR, _, _ = body(PMX(os.path.join(ROOT, path)), list(mats))
    F, R, W, e, T, used = body(m)
    # the excess, in frame units, is the shape: solve s through g so the surface lands
    # on the reference's excess
    E0n = E0 / F.L
    r = np.where(e > 1e-6, eR / np.maximum(e, 1e-6), 1.0)
    Ex = np.exp(-e / E0n)
    s = np.where(e > 2 * E0n, (r - Ex) / np.maximum(1 - Ex, 1e-6), 1.0)
    s = np.clip(s, FLOOR, 1.0)
    s = gaussian_filter(s, SMOOTH / DT, mode='nearest')
    w = 1 - smoother((region_radius() - EASE[0]) / (EASE[1] - EASE[0]))
    s = 1 - (1 - s) * w
    s = (s + s[:, ::-1]) / 2
    log(f'  frame: arm line y {F.y0:.3f}, unit {F.H:.3f} down, {F.X:.3f} across, {F.L:.3f} deep '
        f'(reference {FR.H:.3f}, {FR.X:.3f}, {FR.L:.3f}); torso read from {", ".join(used)}')
    return Field(F, W, s), dict(F=F, R=R, W=W, e=e, eR=eR, s=s, T=T)


def measure(F, R, log=None, lab=''):
    """the apex (the frontmost point of the +x side) and the bust's half-width there"""
    Qg, Tg = np.meshgrid(QS, TS)
    P = F.cart(np.stack([Qg.ravel(), Tg.ravel(), R.ravel()], 1)).reshape(len(TS), len(QS), 3)
    ok = (Qg > 0) & (region_radius() < 0.9)
    z = np.where(ok, P[:, :, 2], np.inf)
    j, i = np.unravel_index(np.argmin(z), z.shape)
    a = P[j, i]
    row = np.where(np.abs(QS) < 1.45, P[j, :, 0], -np.inf)
    o = dict(x=a[0], y=a[1], z=a[2], t=TS[j], width=row.max())
    if log:
        log(f'  {lab:9s} apex x {o["x"]:.3f}  y {o["y"]:.3f} (t {o["t"]:+.2f})  z {o["z"]:.3f}   '
            f'half-width at that height {o["width"]:.3f}')
    return o


def deform(m, ref='makima', log=print):
    Fd, fd = design(m, ref, log)
    F = fd['F']
    hold = 1.0 - held_share(m)
    V = np.array([v[0] for v in m.vertices], float)
    N = np.array([v[1] for v in m.vertices], float)
    V2 = Fd.apply(V, hold)
    on = np.abs(V2 - V).max(1) > 1e-7
    J = Fd.jacobian(V[on], hold[on])
    det = np.linalg.det(J)
    n = np.einsum('vji,vj->vi', np.linalg.inv(J), N[on])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    N2 = N.copy(); N2[on] = n
    sdef = 0
    for i in np.where(on)[0]:
        v = list(m.vertices[i])
        v[0] = [float(x) for x in V2[i]]; v[1] = [float(x) for x in N2[i]]
        if v[4] == 3 and len(v) > 8:
            pts = np.array(v[8], float).reshape(3, 3)
            v[8] = [float(x) for x in Fd.apply(pts, np.full(3, hold[i])).ravel()]
            sdef += 1
        m.vertices[i] = tuple(v)
    Jv = {int(i): J[q] for q, i in enumerate(np.where(on)[0])}
    touched = 0
    for mo in m.morphs:
        if mo['type'] != 1:
            continue
        out = []
        for o in mo['offsets']:
            if o[0] in Jv:
                out.append((o[0], [float(x) for x in Jv[o[0]] @ np.array(o[1])])); touched += 1
            else:
                out.append(o)
        mo['offsets'] = out

    # the breast rig: every 胸 bone and what hangs from it, their bodies and joints
    names = [b['name'] for b in m.bones]
    chain = subtree(m, [i for i, nm in enumerate(names) if '胸' in nm])
    moved = 0
    for i in sorted(chain):
        b = m.bones[i]
        p = np.array([b['pos']], float)
        q = Fd.apply(p)[0]
        moved += int(np.abs(q - p[0]).max() > 1e-6)
        if 'tail_offset' in b:
            b['tail_offset'] = [float(x) for x in Fd.jacobian(p)[0] @ np.array(b['tail_offset'])]
        b['pos'] = [float(x) for x in q]
    bodies = set()
    for j, rb in enumerate(m.rigids):
        if rb['bone'] in chain or '胸' in rb['name']:
            bodies.add(j)
            p = np.array([rb['pos']], float)
            k = max(np.linalg.det(Fd.jacobian(p)[0]), 0.05) ** (1 / 3)     # the local change of size
            rb['pos'] = [float(x) for x in Fd.apply(p)[0]]
            if rb['shape'] == 0:            # sphere: radius
                rb['size'] = [float(rb['size'][0] * k)] + [float(x) for x in rb['size'][1:]]
            elif rb['shape'] == 2:          # capsule: radius, height
                rb['size'] = [float(rb['size'][0] * k), float(rb['size'][1] * k), float(rb['size'][2])]
            else:
                rb['size'] = [float(x * k) for x in rb['size']]
    joints = 0
    for jt in m.joints:
        if jt['a'] in bodies or jt['b'] in bodies:
            jt['pos'] = [float(x) for x in Fd.apply(np.array([jt['pos']], float))[0]]
            joints += 1

    before = measure(F, fd['R'], log, 'before')
    refd = measure(F, fd['W'] + fd['eR'], log, 'reference')
    after = measure(F, np.where(region_radius() < 1, outline(F, V2, fd['T']), fd['R']), log, 'after')
    log(f'  vertices moved {int(on.sum())}, SDEF {sdef}, morph offsets {touched}; '
        f'rig: {len(chain)} breast bones ({moved} moved), {len(bodies)} bodies, {joints} joints')
    log(f'  field Jacobian det over moved vertices {det.min():.3f} .. {det.max():.3f} (must stay > 0); '
        f'excess kept {fd["s"].min():.3f} .. 1')
    if det.min() <= 0:
        raise RuntimeError('the bust field folds')
    return dict(det=det, before=before, reference=refd, after=after, moved=on, V0=V, V1=V2, fd=fd)


def apply(path, ref='makima', out=None, log=print):
    """give the PMX at `path` the reference's bust, in place (or written to `out`)"""
    m = PMX(path)
    mark = f'[bust.py: {ref}]'
    if mark in m.comment:
        log(f'bust: {os.path.basename(path)} already has the {ref} bust; left as it is')
        if out and os.path.abspath(out) != os.path.abspath(path):
            write_pmx(out, m)
        return None
    log(f'bust: {os.path.basename(path)} toward {ref}')
    res = deform(m, ref, log)
    m.comment = (m.comment.rstrip() + '\r\n' + mark).lstrip()
    write_pmx(out or path, m)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--ref', default='makima', choices=sorted(REFS))
    a = ap.parse_args()
    apply(a.src, a.ref, a.out)
