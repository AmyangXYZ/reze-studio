# -*- coding: utf-8 -*-
"""NOT PART OF THE BUILD. makima-dress keeps lingguang's own bust (2026-11-06): every reshape
here -- after 庚辰 (director) through its shirt, then its skin with its rig, then
lingguang's top curve held against gravity, then reze's shirt -- was rejected in the site.
qipaosimple uses only seal_window. Kept as the record; the drafts are in
backups/makima-dress/.

makima-dress: the qipao with the bust of reze (蕾塞, reze.design's own) as her shirt
shows it from the side, on 庚辰's (reze-director's) breast physics, through a lattice in
Blender.

    python tools/zzz2pmx/qipaobust.py IN.pmx [OUT.pmx]
    import qipaobust; qipaobust.apply(path)                 # in place

THE REFERENCE is reze's SHIRT, as it hangs in the site: her shape seen from the side, the
one tuned over many rounds -- a straight, gentle top from the collar to a high tip, and
under it a long smooth slope back to the waist, no deep fold. Before it, three shapes from
the Reze outfits failed: 庚辰's (director's) through its shirt guessed the under-cup, its
skin hung low, and lingguang's top curve on it made a ball. reze is another body (塞尔凯特's,
not the outfits' shared one), so she is laid on Makima's back with a scale as well
(align_scaled: 0.926, residual 0.07), and let settle on her own rig first (settle.mjs).
Her shirt below the bust hangs off to the waist; there it stands in front of the qipao and
the ratio, never above 1, leaves the qipao fitted.

THE FIELD, per breast, about its own pivot (the 胸 bone, deep in the chest): rays fan out
over the front (ALPHA x BETA, every GRID degrees), and along each the ratio s of how far
the reference's surface lies to how far Makima's does. Where the reference cannot say --
down the middle, where the qipao bridges what the skin dips into; its collar; below its
skin's end at the belt -- s is left open, and where Makima's surface is the yoke, the
neckline or the waist it is held at 1; the open part is filled from round it (harmonic),
and the whole smoothed (SIGMA). A point then moves toward the pivot by s along its own
ray, W of it: all of it in the bust and down the tent below it, none behind the pivot or
past the yoke and the waist. The two breasts' fields meet at x = 0.

THE LATTICE. The field is sampled at the points of a B-spline lattice round the bust and
Blender's lattice modifier carries every vertex (bust_blender.py): cloth, the yoke under
it, the window of skin under the cleavage, so a layer that sat outside another still does.
What the arms or head carry is held out. Normals turn with the lattice's Jacobian.

THE PHYSICS is director's (rig_from): every bone, rigid body and joint named 胸 as it has
them, moved by the same translation. lingguang's let the breasts turn 45 degrees and slide
0.28 on their joints, director's 5 and 0.15: in a dance lingguang's dropped half as far
again (apex below its rest, p95: 0.37 against 0.24), and swung faster.

FINER FIRST. The qipao over the bust is coarse; reshaped, its gentle bends showed as
corners in the outline. Its front is Loop-subdivided first, its rim kept so nothing opens
against the rest of the dress -- but not the underside, whose tight tuck under the breast
the rounding pulled open into a gap, nor round the window of skin, whose tip it folded.
Where the part made finer ends in a sharp corner (the tuck, the neckline's V) Loop's
averaging still pulled a point across the edge, folding a triangle over -- a dark crease
in the fold under each breast; those are relaxed open again (unfold). And lingguang's
window meets the qipao on her right 0.003 apart, a light sliver: sealed (seal_window).

THE OLD FOLD, SMOOTHED (smooth_under). reze's has no deep fold under the bust, but the
qipao still carried lingguang's tight tuck there; moved onto her long slope it stayed a
ridge, and the site outlined it -- a line under each breast, side and front. Over that band
(UNDER) the qipao is Taubin-smoothed (it does not shrink), its rim kept, and its normals
taken again from the surface, fading in and out at the band's edges.

HELD AGAINST GRAVITY (hold). On director's rig the breasts settle 0.07 lower at the tip
and the top sinks back 0.05: the shape drawn is not the shape seen, and in the site the
bust sagged out of it. So the rig is let settle (settle.mjs), and every point the breast
bones carry is set where that settling brings it back to the shape drawn: the inverse of
its own blend of their settled matrices, its normal with it. Settled, the bust is the
drawn shape; in motion it swings about that, as before. Only the 胸 bones are undone:
the hair and the skirt settle as they always have.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import holefill
from pmx import PMX
from pmxw import write_pmx

BLENDER = r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bust_blender.py')
SETTLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settle.mjs')
ENGINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'reze-engine', 'engine'))
SHAPE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'models', 'reze', 'reze.pmx'))
SHAPE_MATS = ('shirt',)         # her shirt: the shape followed
REF = os.path.join(os.path.expanduser('~'), 'Documents', 'reze-models', 'reze-director', 'reze-director.pmx')   # the breast rig
CLEAVAGE = 0.3                  # the qipao bridges the cleavage: nothing nearer the middle than this
REF_TOP = 17.95                 # nor its collar
HOST = ('qipao_dress', 'skin_collar', '皮肤1', 'dress_top', 'skin_back', '皮肤_neck')
HOLD_TOP = 17.95                # where Makima's surface is the yoke and neckline ...
HOLD_BOTTOM = 15.15             # ... or the waist, s = 1
ALPHA = (-90.0, 100.0)          # degrees about the pivot: in toward the middle .. out past the side
BETA = (-85.0, 85.0)            # down .. up
GRID = 2.0
SIGMA = 4.0                     # degrees: the ratio smoothed this much
S_RANGE = (0.5, 1.0)
TOP_Y = (17.9, 18.1)            # W fades out between these: the yoke and neckline stay
BOTTOM_Y = (14.95, 15.25)       # and at the waist
BEHIND = 0.3                    # W comes in over this in front of the pivot
STRIP = 0.12                    # the two sides meet over this either side of x = 0
GATE_FROM = 0.5                 # cloth carried less than this by the arms or head moves fully
LATTICE = (29, 37, 21)
UNDERSIDE = -0.8                # faces turned this far down are the tuck under the breast: not subdivided
FINER = 2                       # Loop subdivisions of the qipao's front over the bust
MARK = '[bust: qipaobust reze]'
UNDER = (15.8, 16.5, 0.12)      # the band the old fold is smoothed over: y from, to, fade
UNDER_ITERS = 40
WINDOW = '皮肤1'                 # the diamond of skin the qipao opens on under the cleavage
WINDOW_SEAM = 0.01              # its rim is snapped onto the qipao's where they lie this close
WINDOW_CLEAR = 0.1              # the qipao this near it is not subdivided: the rounding folded its tip
HELD_BONES = ('腕', 'ひじ', '手', '肩', '首', '頭', '指', '親指', '人指', '中指', '薬指', '小指')
BAND = (15.3, 18.0, 1.35)       # the torso band the reference is laid on: y range, half width


def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


def held_share(m):
    """Per vertex, how much of it the arms or the head carry."""
    bn = [b['name'] for b in m.bones]
    held = np.array([any(h in n for h in HELD_BONES) and '胸' not in n for n in bn])
    out = np.zeros(len(m.vertices))
    for i, v in enumerate(m.vertices):
        out[i] = sum(w for b, w in zip(v[5], v[6]) if 0 <= b < len(bn) and held[b])
    return out


def surface(m, mats, share=None):
    """Triangles of these materials (corner points), less those the arms or head carry."""
    V = np.array([v[0] for v in m.vertices], float)
    sl = holefill.slices(m)
    parts, names = [], []
    for k in mats:
        if k in sl and len(sl[k]):
            T = np.asarray(sl[k], int).reshape(-1, 3)
            if share is not None:
                T = T[(share[T] < 0.5).all(1)]
            parts.append(T)
            names += [k] * len(T)
    T = np.concatenate(parts)
    return V, T, np.array(names)


def sample(V, T, n, rng):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(T), n, p=ar / ar.sum())
    u, v = rng.random((n, 1)), rng.random((n, 1))
    f = (u + v) > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k])


def align(host, ref):
    """The translation laying the reference on the host: fitted to the back half of the torso."""
    rng = np.random.default_rng(0)
    Vh, Th, _ = surface(host, HOST)
    Vr, Tr, _ = surface(ref, [x['name'] for x in ref.materials
                              if not any(h in x['name'] for h in ('头发', 'face', '齿', '口腔', '舌', '唇', 'eye', '目白', '瞳'))])
    Xh, Xr = sample(Vh, Th, 300000, rng), sample(Vr, Tr, 300000, rng)
    band = lambda X: X[(X[:, 1] > BAND[0]) & (X[:, 1] < BAND[1]) & (np.abs(X[:, 0]) < BAND[2])]
    bh = band(Xh)
    Ah = bh[bh[:, 2] > np.median(bh[:, 2])]
    Bh = {b['name']: np.array(b['pos']) for b in host.bones}
    Br = {b['name']: np.array(b['pos']) for b in ref.bones}
    t = Bh['首'] - Br['首']
    t[0] = 0.0
    br = band(Xr + t)
    Ar = br[br[:, 2] > np.median(br[:, 2])] - t
    tree = cKDTree(Ah)
    for _ in range(40):
        d, j = tree.query(Ar + t)
        k = d < np.percentile(d, 80)
        t = t + (Ah[j[k]] - (Ar[k] + t)).mean(0)
    d, _ = tree.query(Ar + t)
    return t, float(np.median(d))


def align_scaled(host, ref):
    """The scale and translation laying another body on the host: fitted to the back half
    of the torso, neck base to waist (x held at 0)."""
    rng = np.random.default_rng(0)
    Bh = {b['name']: np.array(b['pos'], float) for b in host.bones}
    Br = {b['name']: np.array(b['pos'], float) for b in ref.bones}

    def back(m, mats, B):
        V, T, _ = surface(m, mats, held_share(m))
        X = sample(V, T, 400000, rng)
        X = X[(X[:, 1] > B['下半身'][1] + 0.3) & (X[:, 1] < B['首'][1] - 0.4) & (np.abs(X[:, 0]) < 1.2)]
        return X[X[:, 2] > np.median(X[:, 2])]
    Xh = back(host, HOST, Bh)
    Xr = back(ref, [x['name'] for x in ref.materials if x['name'] in ('skin', 'shirt')], Br)
    s = (Bh['首'][1] - Bh['下半身'][1]) / (Br['首'][1] - Br['下半身'][1])
    t = Bh['首'] - s * Br['首']
    t[0] = 0.0
    tree = cKDTree(Xh)
    for _ in range(60):
        d, j = tree.query(s * Xr + t)
        k = d < np.percentile(d, 80)
        A, B = Xr[k], Xh[j[k]]
        ca, cb = A.mean(0), B.mean(0)
        s = float(((A - ca) * (B - cb)).sum() / ((A - ca) ** 2).sum())
        t = cb - s * ca
        t[0] = 0.0
    d, _ = tree.query(s * Xr + t)
    return s, t, float(np.median(d))


def cast(O, D, tri, chunk=48):
    """Outermost hit of rays O + t D (t > 0) on triangles tri (n, 3, 3): t and the triangle, nan/-1 if none."""
    tri = tri.astype(np.float64)
    p0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    T = np.full(len(D), np.nan)
    I = np.full(len(D), -1)
    tv = np.asarray(O, float)[None] - p0                    # every ray starts at O: these are per triangle
    q = np.cross(tv, e1)
    tq = (e2 * q).sum(1)
    for s in range(0, len(D), chunk):
        d = D[s:s + chunk]
        p = np.cross(d[:, None, :], e2[None])
        det = np.einsum('tk,rtk->rt', e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        u = np.einsum('tk,rtk->rt', tv, p) * inv
        v = (d @ q.T) * inv
        t = tq[None] * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
        t = np.where(hit, t, -np.inf)
        j = t.argmax(1)
        best = t[np.arange(len(d)), j]
        got = np.isfinite(best)
        T[s:s + chunk][got] = best[got]
        I[s:s + chunk][got] = j[got]
    return T, I


def directions(side):
    """Unit rays over the grid, for the breast on this side (+1 left, -1 right): (A, B, 3)."""
    a = np.radians(np.arange(ALPHA[0], ALPHA[1] + 1e-6, GRID))
    b = np.radians(np.arange(BETA[0], BETA[1] + 1e-6, GRID))
    A, B = np.meshgrid(a, b, indexing='ij')
    fwd, out, up = np.array([0, 0, -1.0]), np.array([side, 0, 0.0]), np.array([0, 1.0, 0])
    D = (np.cos(B) * np.cos(A))[..., None] * fwd + (np.cos(B) * np.sin(A))[..., None] * out + np.sin(B)[..., None] * up
    return D, np.degrees(a), np.degrees(b)


def harmonic_fill(S, known, iters=8000):
    """The unknown cells of S filled smoothly from the known ones round them."""
    S = np.where(known, S, np.nanmean(S[known]))
    for _ in range(iters):
        P = np.pad(S, 1, mode='edge')
        avg = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
        S = np.where(known, S, avg)
    return S


class Breast:
    def __init__(self, m, Vr, Tr, side, share):
        B = {b['name']: np.array(b['pos'], float) for b in m.bones}
        self.side = side
        self.c = B[('左' if side > 0 else '右') + '胸']
        D, self.a, self.b = directions(side)
        rays = D.reshape(-1, 3)
        Vh, Th, _ = surface(m, HOST, share)
        # its own side only: a ray in toward the middle must not find the other breast
        near = lambda V, T: ((V[T][:, :, 1] > 15.0).all(1) & (V[T][:, :, 1] < 18.6).all(1)
                             & ((V[T][:, :, 0] * side) > -0.02).any(1) & (V[T][:, :, 2] < self.c[2] + 0.4).all(1))
        Th = Th[near(Vh, Th)]
        Tr = Tr[near(Vr, Tr)]
        rh, _ = cast(self.c, rays, Vh[Th])
        rr, ir = cast(self.c, rays, Vr[Tr])
        ph = self.c + rays * rh[:, None]
        pr = self.c + rays * rr[:, None]
        ok_r = np.isfinite(rr) & (pr[:, 0] * side > CLEAVAGE) & (pr[:, 1] < REF_TOP)
        ok_h = np.isfinite(rh) & (ph[:, 0] * side > 0)
        held = ok_h & ((ph[:, 1] > HOLD_TOP) | (ph[:, 1] < HOLD_BOTTOM))
        S = np.where(ok_r & ok_h, rr / np.where(ok_h, rh, 1.0), np.nan)
        S[held] = 1.0
        known = (ok_r & ok_h) | held
        shape = D.shape[:2]
        S, known = S.reshape(shape), known.reshape(shape)
        # never larger: where the reference stands further out (its shirt loose at the
        # side under the arm) it is a garment off the body, not a bigger bust
        S = np.where(known, np.clip(S, *S_RANGE), S)
        S = harmonic_fill(S, known)
        S = gaussian_filter(S, SIGMA / GRID, mode='nearest')
        self.S = np.clip(S, *S_RANGE)
        self.known = known
        self.ph, self.pr = ph.reshape(shape + (3,)), pr.reshape(shape + (3,))
        self.interp = RegularGridInterpolator((self.a, self.b), self.S, bounds_error=False, fill_value=1.0)

    def weight(self, P):
        front = smootherstep((self.c[2] - P[:, 2]) / BEHIND)
        top = 1 - smootherstep((P[:, 1] - TOP_Y[0]) / (TOP_Y[1] - TOP_Y[0]))
        bot = smootherstep((P[:, 1] - BOTTOM_Y[0]) / (BOTTOM_Y[1] - BOTTOM_Y[0]))
        return front * top * bot

    def ratio(self, P):
        d = P - self.c
        r = np.linalg.norm(d, axis=1) + 1e-12
        u = d / r[:, None]
        b = np.degrees(np.arcsin(np.clip(u[:, 1], -1, 1)))
        a = np.degrees(np.arctan2(u[:, 0] * self.side, -u[:, 2]))
        return self.interp(np.stack([a, b], 1))

    def field(self, P):
        S = 1 + (self.ratio(P) - 1) * self.weight(P)
        return self.c + (P - self.c) * S[:, None]


def field(P, breasts):
    P = np.asarray(P, float)
    left = smootherstep((P[:, 0] + STRIP) / (2 * STRIP))
    out = P.copy()
    for b, share in ((breasts[0], left), (breasts[1], 1 - left)):
        out += share[:, None] * (b.field(P) - P)
    return out


def symmetric(breasts):
    """Both sides' ratios averaged (the reference's shirt is not quite symmetric; Makima is)."""
    S = (breasts[0].S + breasts[1].S) / 2
    for b in breasts:
        b.S = S
        b.interp = RegularGridInterpolator((b.a, b.b), S, bounds_error=False, fill_value=1.0)


def settled_skin(m, frames=240):
    """Every bone's skin matrix once the model's physics has settled at rest, in the engine
    reze.design runs (settle.mjs): (bones, 4, 4), on column vectors."""
    tmp = tempfile.mkdtemp(prefix='qipaobust_settle_')
    path, out = os.path.join(tmp, 'm.pmx'), os.path.join(tmp, 'skin.json')
    write_pmx(path, m)
    env = dict(os.environ, REZE_ENGINE_DIST=os.path.join(ENGINE, 'dist'))
    register = 'file:///' + os.path.join(ENGINE, 'tests', 'register.mjs').replace(os.sep, '/')
    r = subprocess.run(['node', '--import', register, SETTLE, path, out, '', str(frames)],
                       env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit('bust: the settle run failed')
    js = json.load(open(out, encoding='utf-8'))
    M = np.tile(np.eye(4), (len(m.bones), 1, 1))
    for i, b in enumerate(m.bones):
        if b['name'] in js:
            M[i] = np.array(js[b['name']], float).reshape(4, 4).T
    return M


def skinned(m, V, M):
    """Points V carried by each vertex's bone weights (a linear blend) through skin matrices M."""
    B = np.zeros((len(V), 4), int)
    W = np.zeros((len(V), 4))
    for i, v in enumerate(m.vertices):
        for k, (b, w) in enumerate(zip(list(v[5])[:4], list(v[6])[:4])):
            if 0 <= b < len(M):
                B[i, k], W[i, k] = b, w
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    P = np.einsum('nkij,nj->nki', M[B][:, :, :3, :3], V) + M[B][:, :, :3, 3]
    return (W[..., None] * P).sum(1)


def smooth_under(m, cz):
    """The qipao's old fold under the bust smoothed away (see THE OLD FOLD): how many points
    moved, and the most."""
    from scipy.sparse import csr_matrix
    V = np.array([v[0] for v in m.vertices], float)
    N = np.array([v[1] for v in m.vertices], float)
    Q = np.asarray(holefill.slices(m)['qipao_dress'], int).reshape(-1, 3)
    w = holefill.weld(V)
    Tw = w[Q]
    G = int(w.max()) + 1
    first = np.full(G, -1)
    first[w[::-1]] = np.arange(len(w))[::-1]
    P = V[first.clip(0)]
    on = np.zeros(G, bool)
    on[Tw.ravel()] = True
    e = np.concatenate([Tw[:, [0, 1]], Tw[:, [1, 2]], Tw[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(G, G))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    y0, y1, fade = UNDER
    f = (smootherstep((P[:, 1] - y0) / fade) * (1 - smootherstep((P[:, 1] - (y1 - fade)) / fade))
         * smootherstep((cz - 0.2 - P[:, 2]) / 0.2) * on)
    f[np.unique(w[rim(V, Q)])] = 0.0
    P0 = P.copy()
    for _ in range(UNDER_ITERS):
        for lam in (0.5, -0.53):
            L = (A @ P) / np.maximum(deg, 1)[:, None] - P
            P = P + lam * f[:, None] * L
    # normals from the surface where it moved
    a, b, c = P[Tw[:, 0]], P[Tw[:, 1]], P[Tw[:, 2]]
    fn = np.cross(b - a, c - a)
    gn = np.zeros((G, 3))
    for k in range(3):
        np.add.at(gn, Tw[:, k], fn)
    gn /= np.linalg.norm(gn, axis=1, keepdims=True) + 1e-12
    g = np.clip(f * 3, 0, 1)                     # the normals come round over a band a little wider in
    idx = np.where(g[w] > 0)[0]
    n = g[w[idx], None] * gn[w[idx]] + (1 - g[w[idx], None]) * N[idx]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    moved = np.linalg.norm(P - P0, axis=1)
    for i, nn in zip(idx, n):
        v = list(m.vertices[int(i)])
        v[0] = [float(x) for x in P[w[i]]]
        v[1] = [float(x) for x in nn]
        m.vertices[int(i)] = tuple(v)
    return int((moved > 1e-4).sum()), float(moved.max())


def hold(m):
    """Every point the breast bones carry set where their settling brings it back to the
    shape drawn (see HELD AGAINST GRAVITY); normals with it. How many, and the most moved."""
    M = settled_skin(m)
    breast = np.array(['胸' in b['name'] for b in m.bones])
    M[~breast] = np.eye(4)
    V = np.array([v[0] for v in m.vertices], float)
    N = np.array([v[1] for v in m.vertices], float)
    on = [i for i, v in enumerate(m.vertices)
          if any(0 <= b < len(M) and w > 0 and breast[b] for b, w in zip(v[5], v[6]))]
    most = 0.0
    for i in on:
        v = m.vertices[i]
        A = np.zeros((4, 4))
        tw = 0.0
        for b, w in zip(list(v[5])[:4], list(v[6])[:4]):
            if 0 <= b < len(M) and w > 0:
                A += w * M[b]
                tw += w
        A /= tw
        p = np.linalg.solve(A[:3, :3], V[i] - A[:3, 3])
        n = A[:3, :3].T @ N[i]
        n /= np.linalg.norm(n) + 1e-12
        most = max(most, float(np.linalg.norm(p - V[i])))
        v = list(v)
        v[0], v[1] = [float(x) for x in p], [float(x) for x in n]
        m.vertices[i] = tuple(v)
    return len(on), most


def apply(path, out=None, shape_path=SHAPE, ref_path=REF):
    out = out or path
    m = PMX(path)
    if MARK in (m.comment or ''):
        print(f'  bust: {path} is already done')
        if out != path:
            write_pmx(out, m)
        return
    shape = PMX(shape_path)
    k, ts, fit = align_scaled(m, shape)
    print(f'  bust: {os.path.basename(shape_path)} laid on her back at {k:.3f} by {np.round(ts, 3)} (residual {fit:.3f})')
    Vs, Ts, _ = surface(shape, SHAPE_MATS, held_share(shape))
    Vs = k * skinned(shape, Vs, settled_skin(shape)) + ts         # as it hangs in the site
    share = held_share(m)
    breasts = [Breast(m, Vs, Ts, 1.0, share), Breast(m, Vs, Ts, -1.0, share)]
    symmetric(breasts)
    S = breasts[0].S
    print(f'  bust: the ratio over the front {S.min():.2f}..{S.max():.2f} (median {np.median(S[breasts[0].known]):.2f}); '
          f'{breasts[0].known.mean():.0%} of rays measured or held')
    shape = lambda P: field(P, breasts)
    print(f'  bust: the window under the cleavage sealed to the qipao at {seal_window(m)} points')
    V = np.array([v[0] for v in m.vertices], float)
    N = np.array([v[1] for v in m.vertices], float)
    sl = holefill.slices(m)
    if FINER:
        from qipaosimple import loop_subdivide
        Q = np.asarray(sl['qipao_dress'], int).reshape(-1, 3)
        moves = np.linalg.norm(shape(V[Q].reshape(-1, 3)) - V[Q].reshape(-1, 3), axis=1).reshape(-1, 3)
        down = N[Q].sum(1)
        down = down[:, 1] / (np.linalg.norm(down, axis=1) + 1e-12)
        zone = (moves > 1e-3).any(1) & (down > UNDERSIDE)
        if WINDOW in sl and len(sl[WINDOW]):
            near, _ = cKDTree(V[np.unique(np.asarray(sl[WINDOW], int))]).query(V[Q].reshape(-1, 3))
            zone &= (near.reshape(-1, 3) > WINDOW_CLEAR).all(1)
        before = np.cross(V[Q[zone][:, 1]] - V[Q[zone][:, 0]], V[Q[zone][:, 2]] - V[Q[zone][:, 0]])
        fine, src = loop_subdivide(m, Q[zone], levels=FINER)
        unfolded = unfold(m, fine, before[src])
        sl['qipao_dress'] = np.concatenate([Q[~zone], fine])
        F = np.concatenate([np.asarray(sl[x['name']], int).reshape(-1, 3) if x['name'] in sl else np.zeros((0, 3), int)
                            for x in m.materials])
        for x in m.materials:
            x['fcount'] = len(np.asarray(sl.get(x['name'], np.zeros((0, 3))), int).reshape(-1, 3)) * 3
        m.faces = F.ravel().tolist()
        V = np.array([v[0] for v in m.vertices], float)
        N = np.array([v[1] for v in m.vertices], float)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        sl = holefill.slices(m)
        share = held_share(m)
        print(f'  bust: the qipao over it made finer, {int(zone.sum())} triangles to {len(fine)} ({unfolded})')
    # what moves: the torso's materials, less whatever the arms or the head carry
    gate = np.zeros(len(V))
    torso = np.unique(np.concatenate([np.asarray(sl[k], int).ravel() for k in HOST if k in sl and len(sl[k])]))
    gate[torso] = 1.0 - smootherstep((share[torso] - GATE_FROM) / (1.0 - GATE_FROM))
    D0 = shape(V) - V
    reach = V[(np.linalg.norm(D0, axis=1) > 1e-4) & (gate > 0)]
    lo = reach.min(0) - 0.25
    hi = reach.max(0) + 0.25
    dims = np.array(LATTICE)
    g = [np.linspace(lo[k], hi[k], dims[k]) for k in range(3)]
    # Blender's order: u fastest, then v, then w
    C = np.array([[g[0][i], g[1][j], g[2][k]] for k in range(dims[2]) for j in range(dims[1]) for i in range(dims[0])])
    disp = shape(C) - C
    ii = np.array([[i, j, k] for k in range(dims[2]) for j in range(dims[1]) for i in range(dims[0])])
    disp[(ii == 0).any(1) | (ii == dims - 1).any(1)] = 0.0
    inbox = ((V > lo) & (V < hi)).all(1) & (gate > 0)
    moving = np.where(inbox)[0]
    eps = 0.01
    probes = np.concatenate([V[moving] + eps * e for e in np.eye(3)])
    rig = probes
    tmp = tempfile.mkdtemp(prefix='qipaobust_')
    src, dst, blend = (os.path.join(tmp, n) for n in ('in.npz', 'out.npz', 'cage.blend'))
    np.savez(src, V=V, gate=np.ones(len(V)), smooth=np.zeros(len(V)), box_lo=lo, box_hi=hi, dims=dims,
             disp=disp, mesh_names=np.array([], dtype=str), rig=rig, **{'lambda': 0.0, 'iterations': 0})
    r = subprocess.run([BLENDER, '--background', '--python', RUNNER, '--', src, dst, blend],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0 or not os.path.exists(dst):
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit('bust: the lattice run failed')
    d = np.load(dst)
    F = d['V']
    Fp = d['rig'].reshape(3, len(moving), 3)
    # the mesh: each point by its gate; its normal by the lattice's Jacobian there
    new = V + gate[:, None] * (F - V)
    J = np.stack([(Fp[k] - F[moving]) / eps for k in range(3)], 2)
    J = np.eye(3)[None] + gate[moving, None, None] * (J - np.eye(3)[None])
    n2 = np.einsum('nki,nk->ni', np.linalg.inv(J), N[moving])
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
    Nn = N.copy()
    Nn[moving] = n2
    for i in moving:
        v = list(m.vertices[int(i)])
        v[0] = [float(x) for x in new[i]]
        v[1] = [float(x) for x in Nn[i]]
        m.vertices[int(i)] = tuple(v)
    # the rig: director's own breasts, laid on her as its skin was. lingguang's swung its
    # breasts through 45 degrees and slid them 0.28 on their joints, so in motion they
    # dropped and hung; director's hold within 5 degrees and 0.15
    smoothed, most = smooth_under(m, breasts[0].c[2])
    print(f'  bust: the old fold under it smoothed: {smoothed} points, most {most:.3f}')
    ref = PMX(ref_path)
    t, _ = align(m, ref)
    moved_rig = rig_from(m, ref, t)
    held, lift = hold(m)
    m.comment = (m.comment or '') + '\r\n' + MARK
    write_pmx(out, m)
    moved = np.linalg.norm(new - V, axis=1)
    bust = (np.abs(V[:, 0]) > 0.4) & (np.abs(V[:, 0]) < 1.2) & (V[:, 1] > 16.2) & (V[:, 1] < 17.2) & (gate > 0)
    print(f'  bust: through a {dims[0]}x{dims[1]}x{dims[2]} lattice; {int((moved > 1e-4).sum())} points moved (most {moved.max():.3f}), '
          f"director's breast rig ({moved_rig}), {held} points held against its settling (most {lift:.3f}); "
          f'front of the bust now z {new[bust, 2].min():.3f} (was {V[bust, 2].min():.3f})')


def rim_edges(V, T):
    """The open edges of triangles T: pairs of point indices."""
    w = holefill.weld(V)
    count, edge = {}, {}
    for t in T:
        for k in range(3):
            i, j = int(t[k]), int(t[(k + 1) % 3])
            e = (min(w[i], w[j]), max(w[i], w[j]))
            count[e] = count.get(e, 0) + 1
            edge[e] = (i, j)
    return np.array([edge[e] for e, n in count.items() if n == 1], int).reshape(-1, 2)


def rim(V, T):
    """The points on the open edges of triangles T (every copy at their places), by index."""
    w = holefill.weld(V)
    g = np.unique(w[rim_edges(V, T)])
    return np.where(np.isin(w, g))[0]


def unfold(m, T, ref_n, iters=200):
    """Loop subdivision folds a few triangles where the part made finer ends in a sharp
    corner -- the tuck under each breast, the neckline's V -- by pulling an inner point
    across the edge. Those triangles' points and the ring round them to their neighbours'
    average until none faces against the triangle it came from; the rim stays put."""
    V = np.array([v[0] for v in m.vertices], float)
    w = holefill.weld(V)
    Tw = w[T]
    ref_n = ref_n / (np.linalg.norm(ref_n, axis=1, keepdims=True) + 1e-12)
    fixed = set(w[rim(V, T)].tolist())
    nbr = {}
    for a, b, c in Tw:
        for p, q in ((a, b), (b, c), (c, a)):
            nbr.setdefault(p, set()).add(q)
            nbr.setdefault(q, set()).add(p)
    first = {}
    for i, g in zip(T.ravel(), Tw.ravel()):
        first.setdefault(int(g), int(i))
    P = {g: V[i].copy() for g, i in first.items()}
    def folded():
        A = np.array([P[g] for g in Tw[:, 0]]); B = np.array([P[g] for g in Tw[:, 1]]); C = np.array([P[g] for g in Tw[:, 2]])
        n = np.cross(B - A, C - A)
        return (n * ref_n).sum(1) <= 0
    bad = folded()
    n0 = int(bad.sum())
    for _ in range(iters):
        if not bad.any():
            break
        move = {int(g) for g in Tw[bad].ravel()}
        move = (move | {x for g in move for x in nbr[g]}) - fixed
        for g in move:
            P[g] = np.mean([P[x] for x in nbr[g]], 0)
        bad = folded()
    for g in {int(g) for g in Tw.ravel()} - fixed:
        if np.any(P[g] != V[first[g]]):
            for i in np.where(w == g)[0]:
                v = list(m.vertices[int(i)])
                v[0] = [float(x) for x in P[g]]
                m.vertices[int(i)] = tuple(v)
    return f'{n0} folded triangles opened, {int(bad.sum())} left'


def seal_window(m):
    """lingguang's skin window under the cleavage meets the qipao's opening on her right
    0.003 apart, and with points the other side does not have: a light sliver at the tip
    of the cleavage. The window's rim points onto the qipao's, then the qipao's extra
    points onto the window's edges."""
    sl = holefill.slices(m)
    if WINDOW not in sl or not len(sl[WINDOW]):
        return 0
    V = np.array([v[0] for v in m.vertices], float)
    TW = np.asarray(sl[WINDOW], int).reshape(-1, 3)
    TQ = np.asarray(sl['qipao_dress'], int).reshape(-1, 3)
    a, b = rim(V, TW), rim(V, TQ)
    d, j = cKDTree(V[b]).query(V[a])
    moved = {}
    for i, dd, jj in zip(a, d, j):
        if 1e-6 < dd < WINDOW_SEAM:
            moved[int(i)] = V[b[jj]]
    for i, p in moved.items():
        V[i] = p
    # the qipao's points left between two of the window's: onto that edge
    E = rim_edges(V, TW)
    A, B = V[E[:, 0]], V[E[:, 1]]
    on = cKDTree(V[a]).query(V[b])[0] < 1e-6
    for i in b[~on]:
        u = np.clip(((V[i] - A) * (B - A)).sum(1) / ((B - A) ** 2).sum(1).clip(1e-12), 0, 1)
        P = A + u[:, None] * (B - A)
        dd = np.linalg.norm(P - V[i], axis=1)
        k = int(dd.argmin())
        if 1e-6 < dd[k] < WINDOW_SEAM and 0 < u[k] < 1:
            moved[int(i)] = P[k]
    for i, p in moved.items():
        v = list(m.vertices[i])
        v[0] = [float(x) for x in p]
        m.vertices[i] = tuple(v)
    return len(moved)


def rig_from(m, ref, t):
    """The breasts' bones, rigid bodies and joints (every item named 胸) as the reference has
    them, moved by t: their places, sizes, masses, damping and joint limits."""
    rb = {x['name']: x for x in ref.bones}
    rr = {x['name']: x for x in ref.rigids}
    rj = {x['name']: x for x in ref.joints}
    n = [0, 0, 0]
    for b in m.bones:
        src = rb.get(b['name'])
        if '胸' in b['name'] and src is not None:
            b['pos'] = [float(x) for x in np.array(src['pos']) + t]
            if 'tail_offset' in b and 'tail_offset' in src:
                b['tail_offset'] = list(src['tail_offset'])
            n[0] += 1
    for r in m.rigids:
        src = rr.get(r['name'])
        if '胸' in r['name'] and src is not None:
            for k in ('shape', 'size', 'rot', 'mass', 'lin_damp', 'ang_damp', 'restitution', 'friction', 'mode'):
                r[k] = list(src[k]) if isinstance(src[k], list) else src[k]
            r['pos'] = [float(x) for x in np.array(src['pos']) + t]
            n[1] += 1
    for j in m.joints:
        src = rj.get(j['name'])
        if '胸' not in j['name'] or src is None:
            continue
        # the same pair of bodies, by name
        assert (m.rigids[j['a']]['name'], m.rigids[j['b']]['name']) == (ref.rigids[src['a']]['name'], ref.rigids[src['b']]['name']), j['name']
        for k in ('type', 'rot', 'lin_min', 'lin_max', 'ang_min', 'ang_max', 'spring_lin', 'spring_ang'):
            j[k] = list(src[k]) if isinstance(src[k], list) else src[k]
        j['pos'] = [float(x) for x in np.array(src['pos']) + t]
        n[2] += 1
    return f'{n[0]} bones, {n[1]} bodies, {n[2]} joints'


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    apply(a[0], a[1] if len(a) > 1 else None)
