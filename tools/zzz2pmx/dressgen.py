# -*- coding: utf-8 -*-
"""A fitted, long-sleeved black dress, built on the body that wears it.

    python3 tools/zzz2pmx/dressgen.py <model.pmx> [settled.json]   # in place, as makimadress's last step

The host is a whole bare body (塞勒涅's, by `bare.py`). The dress is one cloth tube
from the hem to the neckline, plus painted sleeves.

**The body, slice by slice.** Every 0.05 up the figure the body is cut by a horizontal
plane. Below the waist the slice's convex hull is read as a radius per angle (the hull
is what cloth does over the hips: it bridges the spine and the gap between the legs).
Above the waist the body's own radius per angle is read instead (`polar_max`) and the
cloth sits `TOP_EASE` off it, the hull kept only across the cleavage and down the
spine (`BRIDGE_ANG`): a hull over the bust ran flat from breast to breast and out to
the ribs, and the bust came out a plane, too high and too large.

**Drape.** From under the bust the cloth falls, pulling in no faster than `SLOPE`;
below the widest hip it opens as an A-line, one smooth line per angle (`drape`), to a
mid-calf hem a little longer at the back. Hem and neckline edges are turned under.
The neckline is an oval dome over the base of the neck with a small sharp V in front
and a shallower U behind (`neck_field`, `neckline`).

**Sleeves** are her own arm skin painted black (`paint_top`): one surface on the
arm's own weights, cut at the wrist, running in under the tube's shoulder edge
(`ARM_PAINT`). Drafted as tubes of their own they met the bodice in a seam that
cracked when the arm moved.

**Rig.** Above `SKIRT_TOP` the tube takes the skin's weights. Below, it hangs on a
grid of bones carrying 不良夜灰's own skirt rig (`transplant_rig`): its bodies and
joints with their masses, damping and limits, carried into the frame of each node,
its rows taken by relative position so our hem row has its hem's freedom. Its panels
are boxes 1.4 wide on columns 0.3-0.9 apart, an overlapping wall; as capsules they
were rods with gaps a knee went through. Leg colliders (`leg_colliders`) are far
fatter than the legs, as its are, each fitted to the largest radius that stays inside
the drafted tube (`fit_inside`). Points are weighted down the rows by a quadratic
B-spline (`row_weights`) so the cloth bends in a curve between rows.

**Drape, baked.** makimadress builds the dress twice: the first, drafted, is let hang
in the engine reze.design runs (`settle.mjs`), and `bake` makes the shape it settled
into the rest shape the second is rigged on.

The skin the tube covers is removed, measured against the tube itself (signed
distance); the painted sleeves stay.
"""
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, grey_closing, maximum_filter1d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import holefill
from pmx import PMX
from pmxw import write_pmx
from surface import Mesh, transfer_weights

ARM_PAINT = 0.12          # with a drafted top, skin this much the arm's or more is painted (a sleeve),
                          # well in under the tube's shoulder edge; the tube hides the rest
ARM = re.compile(r'腕|ひじ|手|指')
SHOULDER_Y, ARM_SPLIT_HI = 17.0, 0.2   # above here, a point this much the arm's is the sleeve's
BODY = ('skin', 'skin_hands', 'underwear', 'bust_skin', 'stockings')
MAT = 'dress_cloth'
TEX = 'textures\\dress_black.png'

# the field
DY = 0.05                 # slice spacing
NT = 180                  # angles per slice
EASE = 0.015              # cloth off the skin, bodice: painted on
SEAM_REACH = 0.25          # how far from the bodice-sleeve crossing the seam is blended
NECK_W, NECK_L_FRONT, NECK_L_BACK = 1.15, 0.98, 0.60  # the paint's neckline, an oval round the neck
NECK_NOTCH, NECK_NOTCH_ANG = 0.25, 0.12               # ... and its V at the front: how much deeper, how wide
BACK_DEPTH = 0.5          # the back of the neckline dips this much of the front's dip
NECK_SOFT = 0.25           # how gently the neckline's dome rounds off at the neck's base
BUST_SLOPE = 1.4          # ... falling from the bust no faster than this, over the step under it
RIM_BAND = (15.95, 0.45)  # where the breasts are sewn on: height, and how far either side
BAND_RELAX = None          # (lo, hi) to smooth the paint over the zipped band; off: it tore the zip open
BUST_BLEND = 0.15         # ... and their weights blended across this distance, every layer as one
HIP_SMOOTH = 0.45         # the skirt between hip and waist smoothed over this much height
BELT = None               # (lo, hi): a separate band over the bust; the dress itself covers it now
_OLD_BELT = (15.2, 17.6)       # a band of cloth from the ribs over the bust, on its drafted surface
BELT_SMOOTH = 0.12        # ... and its surface smoothed over this much height
BELT_SINK = 0.15          # ... its edges sinking into the paint over this much, steeply: shallow, they flickered
BUST_LAY = False          # lay the paint itself on that surface (off: the belt is the surface)
NORMAL_UP = (14.4, 17.9, 0.85)   # painted torso normals flattened vertically between these heights, by this much
BUST_WBLEND = False       # blend bone weights across layers over the bust (a patched body needed it)
BUST_LO, BUST_HI = 15.4, 17.9   # the paint is laid on the drafted surface between these heights
NECK_REFINE = 0.12         # skin this near the neckline is split finer before it is cut
WAIST_BLEND = 0.4         # over this much below its top the cloth settles onto the skin and sinks in
DRAFT_TOP = True          # the dress above the waist is drafted cloth too, up to the neckline
TOP_EASE = 0.06           # ... this far off the body
BRIDGE_ANG = 0.6          # ... bridging the cleavage (and the spine) within this angle of the front/back
WAIST_Y = 15.0            # where 'above the waist' starts
PAINT_TOP = True          # the dress above the waist is her own skin painted black, not cloth
TUBE_TOP = 19.0           # the tube runs up to the neckline (top_line), cut there
SLEEVE_EASE = 0.015       # ... sleeves: painted on too
SLEEVE_LOOSE = 0.0
HOSE_HIDE = 11.0          # stockings above here are always under the skirt, and go
SEAT_HIDE = 11.6          # stockings above this, inside the dress, are removed
HIP_EASE = 0.05           # extra room over the seat
SLOPE = 1.6               # how fast cloth may pull in, going down from the bust
A_DEPTH = 0.10            # the A-line opens this much more per unit at the front and back
LEG_CLEAR = 0.12          # skirt off the colliders, below the hip (they are drafted into the body)
A_LINE, A_CURVE = 0.07, 0.007   # the skirt opens this much per unit below the hip, and curves out
# the neckline, by angle (0 front, pi back), and the hem
NECK_FRONT, NECK_SIDE, NECK_BACK = 18.12, 18.46, 18.05   # heights: straight across the front, up over the shoulders
NOTCH_DEPTH, NOTCH_HALF = 0.24, 0.09                      # the front notch: depth, half-width (rad)
HEM_FRONT, HEM_BACK = 3.9, 3.6     # mid-calf
# the mesh
NC = 120                  # columns around the tube
MDY = 0.09                # rows, about this far apart
SC = 40                   # columns around a sleeve
SDS = 0.08
FOLD = (0.025, 0.06)      # a turned edge: in, and back along the cloth
# the skirt rig
COLS = 20                 # skirt columns: the donor rig's (RIGS[RIG]['cols'])
ROWS = 13                 # bone rows: 1.0 apart hem to here, close to the donor's 1.36 at its scale
SKIRT_TOP = 15.4          # the cloth grid hangs from here: 2.2 above the hip joint, as 不良夜灰's top
                          # row is 1.7 above its (scaled by height); lower, a thigh swung through it
GROUP = 6
LEGS_TOP = -1e9          # the leg_blend cut-over: off, the skirt is not worn like trousers
LEG_MIX, LEG_MIX_END = 0.0, 10.0  # how much of the skirt's top follows the thighs, fading out by here
PANEL_DEPTH = 0.35        # skirt boxes at most this deep (half), scaled from the donor's
THIGH_R, SHIN_R, FOOT_R, SEAT_R = 0.085, 0.14, 0.045, 0.10   # colliders, as fractions of leg length
PANEL_R = 0.16            # skirt capsules; at 0.3 the leg colliders, kept out of them at rest,
                          # came out thin enough at the thigh for the legs through in miku
SWING = 0.9               # how far a panel may swing out from the one above
LEG_CAPS = True
LEG_PAD = 0.0             # leg colliders this much fatter than the leg
LEG_GROUP = 8             # colliders on her legs that only the skirt meets


def theta_dir(th):
    """Direction in the xz plane for angle th: 0 is the front (-z), pi/2 her left (+x)."""
    return np.stack([np.sin(th), -np.cos(th)], -1)


NECK = {}


def neckline(th):
    """Height of the neckline at angle th, once `neck_from_field` has drawn it."""
    g, y = NECK['grid'], NECK['y']
    return np.interp(np.asarray(th) % (2 * np.pi), np.concatenate([g, [2 * np.pi]]), np.concatenate([y, y[:1]]))


def neck_from_field(grid, ys, R):
    """A round neck: one smooth curve from the front, up over the shoulders to the
    neck's sides and round the back -- sin squared of the angle, which from the front
    reads as a shallow U with no shelf in it; then the notch, a sharp V at the front."""
    sn = np.abs(np.sin(grid))
    front = np.cos(grid) > 0
    t = sn ** 2          # one smooth round curve: from the front, a shallow U
    y = np.where(front, NECK_FRONT + (NECK_SIDE - NECK_FRONT) * t, NECK_BACK + (NECK_SIDE - NECK_BACK) * t)
    d = np.minimum(grid, 2 * np.pi - grid)
    y = y - NOTCH_DEPTH * np.clip(1 - d / NOTCH_HALF, 0, 1)
    NECK['grid'], NECK['y'] = grid, y
    print(f'  neckline: front {y[0]:.2f} (notch {NOTCH_DEPTH}), side {y[len(grid) // 4]:.2f}, back {y[len(grid) // 2]:.2f}')



def hemline(th):
    back = (1 - np.cos(th)) / 2
    return HEM_FRONT + (HEM_BACK - HEM_FRONT) * back ** 2


def polar_hull(Q, c, grid, gap):
    """Radius of the convex hull of 2D points Q about c, at each angle of `grid`,
    and whether a real point lies within `gap` of that angle."""
    if len(Q) < 4:
        return None, None
    try:
        h = ConvexHull(Q)
    except Exception:
        return None, None
    H = Q[h.vertices]
    E = np.concatenate([H, H[:1]])
    pts = np.concatenate([np.linspace(E[i], E[i + 1], 24, endpoint=False) for i in range(len(H))])
    d = pts - c
    ang = np.arctan2(d[:, 0], -d[:, 1]) % (2 * np.pi)
    rad = np.hypot(d[:, 0], d[:, 1])
    o = np.argsort(ang)
    ang, rad = ang[o], rad[o]
    r = np.interp(grid, np.concatenate([ang - 2 * np.pi, ang, ang + 2 * np.pi]), np.tile(rad, 3))
    dq = Q - c
    qa = np.sort(np.arctan2(dq[:, 0], -dq[:, 1]) % (2 * np.pi))
    qa = np.concatenate([qa - 2 * np.pi, qa, qa + 2 * np.pi])
    k = np.searchsorted(qa, grid)
    near = np.minimum(np.abs(qa[np.clip(k, 0, len(qa) - 1)] - grid), np.abs(qa[np.clip(k - 1, 0, len(qa) - 1)] - grid))
    return r, near < gap


FIELD = {}


def polar_max(Q, c, grid, hull):
    """The body's own radius at each angle of `grid`: the farthest point within a
    small window of the angle, as the convex hull is not -- it bridges the sternum
    under the bust and the spine. Angles no point falls in take the hull."""
    d = Q - c
    ang = np.arctan2(d[:, 0], -d[:, 1]) % (2 * np.pi)
    rad = np.hypot(d[:, 0], d[:, 1])
    nb = len(grid)
    k = np.minimum((ang / (2 * np.pi) * nb).astype(int), nb - 1)
    out = np.full(nb, -1.0)
    np.maximum.at(out, k, rad)
    out = maximum_filter1d(out, 3, mode='wrap')
    return np.where(out > 0, np.minimum(out, hull), hull)


def fill(R, ok):
    """Unsupported entries of a (rows, angles) field from the rows above and below."""
    R = R.copy()
    rows = np.arange(R.shape[0])
    for j in range(R.shape[1]):
        good = ok[:, j]
        if good.sum() >= 2:
            R[:, j] = np.interp(rows, rows[good], R[good, j])
    return R


def surface_points(V, T, spacing=0.03):
    """Points over triangles T, no farther apart than about `spacing`."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    L = np.maximum.reduce([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1),
                           np.linalg.norm(A - C, axis=1)])
    out = [V[np.unique(T)]]
    n = np.ceil(L / spacing).astype(int)
    for k in np.unique(n):
        if k < 2:
            continue
        sel = n == k
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        ok = i + j <= k
        u, v = (i[ok] / k)[None, :, None], (j[ok] / k)[None, :, None]
        a, b, c = A[sel][:, None], B[sel][:, None], C[sel][:, None]
        out.append((a + u * (b - a) + v * (c - a)).reshape(-1, 3))
    return np.concatenate(out)


def weights_of(m):
    W = []
    for v in m.vertices:
        d = {}
        for b, w in zip(v[5], v[6]):
            if w > 1e-6:
                d[int(b)] = d.get(int(b), 0.0) + float(w)
        W.append(d)
    return W


def arm_share(m, W):
    arm = np.array([bool(ARM.search(b['name'])) for b in m.bones])
    return np.array([sum(w for b, w in d.items() if arm[b]) for d in W])


# ---------------------------------------------------------------------------- torso

def torso_field(P, ys):
    """r[y, theta] of the body, and the slice centres (z) it is read about."""
    grid = np.linspace(0, 2 * np.pi, NT, endpoint=False)
    R = np.zeros((len(ys), NT))
    Sk = np.zeros((len(ys), NT))
    ok = np.zeros((len(ys), NT), bool)
    cz = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        band = P[np.abs(P[:, 1] - y) < DY * 1.2]
        if len(band) < 12:
            continue
        cz[i] = (band[:, 2].min() + band[:, 2].max()) / 2
    good = ~np.isnan(cz)
    cz = np.interp(np.arange(len(ys)), np.where(good)[0], cz[good])
    cz = gaussian_filter1d(cz, 8, mode='nearest')
    for i, y in enumerate(ys):
        band = P[np.abs(P[:, 1] - y) < DY * 1.2]
        r, s = polar_hull(band[:, [0, 2]], np.array([0.0, cz[i]]), grid, np.radians(7))
        if r is not None:
            R[i], ok[i] = r, s
            Sk[i] = polar_max(band[:, [0, 2]], np.array([0.0, cz[i]]), grid, r)
    R = fill(R, ok)
    Sk = fill(Sk, ok)
    FIELD['skin'] = gaussian_filter(Sk, (1.0, 1.0), mode=('nearest', 'wrap'))
    raw = R.copy()
    R = gaussian_filter(R, (1.5, 1.5), mode=('nearest', 'wrap'))
    return grid, R, cz, raw


def drape(R, ys, raw):
    """Cloth falls: from the bust down it pulls in no faster than SLOPE. Below the
    widest hip it is an A-line, as 不良夜灰's skirt is: it hangs from the hip ring and
    opens steadily to the hem, never pulling back in to trace the legs."""
    R = R + EASE
    top = len(ys) - 1
    hip = np.argmax(np.where((ys > 10.5) & (ys < 13.5), R.mean(1), 0))
    if DRAFT_TOP:
        # above the waist the cloth follows the body itself, at an even TOP_EASE off it,
        # not the slice's convex hull: the hull ran flat from breast to breast and out
        # to the ribs, and the bust came out a plane. The hull is kept only at the
        # front between the breasts (the cleavage bridged, as cloth does) and down the
        # spine; everywhere else the body's own radius
        sk = FIELD['skin'] + TOP_EASE
        th_ = np.linspace(0, 2 * np.pi, R.shape[1], endpoint=False)
        front = np.exp(-(np.minimum(th_, 2 * np.pi - th_) / BRIDGE_ANG) ** 2)
        back = np.exp(-((th_ - np.pi) / BRIDGE_ANG) ** 2)
        keep = np.clip(front + back, 0, 1)[None]
        above = (ys > WAIST_Y)[:, None]
        R = np.where(above, keep * np.maximum(R, sk) + (1 - keep) * sk, R)
        # smoothed round the body above the waist, so the bridge meets the cups in a
        # curve and no ridge stands where it hands over to the body's own radius
        Rs = gaussian_filter1d(R, 4.0, axis=1, mode='wrap')
        R = np.where(above, np.maximum(Rs, FIELD['skin'] + TOP_EASE * 0.6), R)
        # and from under the bust to the waist it falls, pulling in no faster than SLOPE
    for i in range(top - 1, -1, -1):
        R[i] = np.maximum(R[i], R[i + 1] - SLOPE * DY)
    # a little more room over the seat, where a step moves the hip under the cloth
    R = R + HIP_EASE * np.clip(1 - np.abs(ys - 12.2) / 1.6, 0, 1)[:, None]
    R = gaussian_filter(R, (1.0, 1.0), mode=('nearest', 'wrap'))
    # smoothing takes a bulge in at its crest: never closer to the skin than this
    R = np.maximum(R, raw + EASE)
    # below the hip each angle is one smooth line, opening just steeply enough to keep
    # LEG_CLEAR off the legs all the way down -- room for the skirt's panels, which
    # reach in from the cloth, to clear the leg colliders. Taking the larger of the
    # line and the legs instead traced knee and calf into the cloth; panels started
    # inside the colliders, and a leg moving fought its way out through the skirt.
    ring = R[hip].copy()
    d = (ys[hip] - ys[:hip])[:, None]
    u = np.clip(d / 2.0, 0, 1)
    clear = EASE + (LEG_CLEAR - EASE) * u * u * (3 - 2 * u)     # the full room from 2 down
    need = raw[:hip] + clear - ring[None] - A_CURVE * d * d
    need[ys[:hip] < min(HEM_FRONT, HEM_BACK) - 0.3] = -np.inf     # feet, under the hem
    need[d[:, 0] < 0.5] = -np.inf          # just under the hip the ring itself is the room
    # rounder than the body: more room ahead and behind, where a stride goes. Read off
    # the body, the skirt was a flat oval (0.13 leg-lengths deep, 0.21 wide, a quarter
    # down the leg); 不良夜灰's hangs nearly round (0.20 by 0.24) and the legs stay in
    th_ = np.linspace(0, 2 * np.pi, R.shape[1], endpoint=False)
    a = np.maximum(A_LINE + A_DEPTH * np.cos(th_) ** 2, (need / d).max(0))
    a = gaussian_filter1d(maximum_filter1d(a, 9, mode='wrap'), 3.0, mode='wrap')
    R[:hip] = np.maximum(ring[None] + a[None] * d + A_CURVE * d * d, raw[:hip] + EASE)
    R = gaussian_filter(R, (1.0, 0.0), mode=('nearest', 'wrap'))
    R[hip:] = np.maximum(R[hip:], raw[hip:] + EASE)
    print(f'  A-line: opens {a.min():.3f}..{a.max():.3f} per unit; at the hem {R[np.searchsorted(ys, HEM_BACK)].min():.2f}..{R[np.searchsorted(ys, HEM_BACK)].max():.2f} off the axis')
    return R, ys[hip]


def lookup(grid, ys, R, cz, y, th):
    """Points on the field at heights y and angles th."""
    fi = np.clip((y - ys[0]) / DY, 0, len(ys) - 1.001)
    i0 = fi.astype(int)
    a = fi - i0
    fj = (th % (2 * np.pi)) / (2 * np.pi) * NT
    j0 = fj.astype(int) % NT
    j1 = (j0 + 1) % NT
    b = fj - np.floor(fj)
    r = ((1 - a) * (1 - b) * R[i0, j0] + (1 - a) * b * R[i0, j1]
         + a * (1 - b) * R[i0 + 1, j0] + a * b * R[i0 + 1, j1])
    z0 = (1 - a) * cz[i0] + a * cz[i0 + 1]
    d = theta_dir(th)
    return np.stack([r * d[..., 0], y, z0 + r * d[..., 1]], -1)


# ---------------------------------------------------------------------------- sleeves

def arm_axis(m, side):
    B = {b['name']: np.array(b['pos']) for b in m.bones}
    return [B[side + '腕'], B[side + 'ひじ'], B[side + '手首']]


def along(axis, P):
    """Arc length along the polyline and the distance off it, for each point."""
    best_s = np.zeros(len(P))
    best_d = np.full(len(P), np.inf)
    at = 0.0
    for a, b in zip(axis[:-1], axis[1:]):
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        t = np.clip((P - a) @ u, 0, L)
        q = a + t[:, None] * u
        d = np.linalg.norm(P - q, axis=1)
        better = d < best_d
        best_s = np.where(better, at + t, best_s)
        best_d = np.where(better, d, best_d)
        at += L
    return best_s, best_d


def frame_at(axis, s):
    """Point, tangent and two normals on the arm polyline at arc length s (extended
    straight past either end); the tangent turns smoothly through the elbow."""
    L0 = np.linalg.norm(axis[1] - axis[0])
    u0 = (axis[1] - axis[0]) / L0
    u1 = (axis[2] - axis[1]) / np.linalg.norm(axis[2] - axis[1])
    p = axis[0] + u0 * s if s < L0 else axis[1] + u1 * (s - L0)
    w = np.clip((s - (L0 - 0.4)) / 0.8, 0, 1)
    t = (1 - w) * u0 + w * u1
    t /= np.linalg.norm(t)
    up = np.array([0.0, 1.0, 0.0])
    e1 = up - (up @ t) * t
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(t, e1)
    return p, t, e1, e2


def sleeve(m, side, P):
    axis = arm_axis(m, side)
    total = sum(np.linalg.norm(b - a) for a, b in zip(axis[:-1], axis[1:]))
    s_p, d_p = along(axis, P)
    s0, s1 = -0.45, total - 0.06
    # the hand is no part of a sleeve: past the wrist its points widened the cuff
    keep = (d_p < 1.3) & (s_p < s1 - 0.03)
    P, s_p = P[keep], s_p[keep]
    ss = np.arange(s0, s1 + 1e-9, SDS)
    ss[-1] = s1
    grid = np.linspace(0, 2 * np.pi, SC * 2, endpoint=False)
    R = np.zeros((len(ss), len(grid)))
    ok = np.zeros(R.shape, bool)
    frames = [frame_at(axis, s) for s in ss]
    for i, s in enumerate(ss):
        band = P[np.abs(s_p - s) < 0.07] if s > -0.05 else np.empty((0, 3))
        if len(band) < 8:
            continue
        p, t, e1, e2 = frames[i]
        Q = np.stack([(band - p) @ e2, -((band - p) @ e1)], 1)   # angle 0 at the top of the arm
        r, sup = polar_hull(Q, np.zeros(2), grid, np.radians(12))
        if r is not None:
            R[i], ok[i] = r, sup
    first = np.argmax(ok.any(1))
    ok[:first] = False
    R = fill(R, ok)
    for i in range(first):
        # in from the joint the sleeve is a cone sunk into the bodice, so the two meet
        # in a seam with no skin between; full width it rose above the shoulder line
        R[i] = R[first] * float(np.clip(1 + (ss[i] - ss[first]) / 0.6, 0.35, 1))
    # a dent where the arm is read thinly by the armpit: closed before smoothing
    R = np.maximum(R, grey_closing(R, size=(5, 7), mode='wrap'))
    R = gaussian_filter(R, (1.0, 1.5), mode=('nearest', 'wrap'))
    R += SLEEVE_EASE + SLEEVE_LOOSE * np.clip(ss / total, 0, 1)[:, None]
    phi = np.linspace(0, 2 * np.pi, SC, endpoint=False)
    rr = np.stack([np.interp(phi, np.concatenate([grid, [2 * np.pi]]), np.concatenate([R[i], R[i, :1]]))
                   for i in range(len(ss))])
    X = np.zeros((len(ss), SC, 3))
    for i, (p, t, e1, e2) in enumerate(frames):
        d = np.sin(phi)[:, None] * e2 + np.cos(phi)[:, None] * e1
        X[i] = p + rr[i][:, None] * d
    return X, ss


def cap_under(Xs, ss, X, reach=0.9, beyond=0.4, fall=0.7):
    """The sleeve's cap tucked under the bodice's shoulder line. Set in from the
    shoulder joint, its top stood above the bodice's and made a corner at each
    shoulder; a cap point is held under the bodice's top nearest it, and past the
    bodice's edge under that line falling away, fading out along the arm, so the
    shoulder runs on into the sleeve."""
    top = X[X[:, :, 1] > 16.8]
    tree = cKDTree(top[:, [0, 2]])
    Xs = Xs.copy()
    for i, sv in enumerate(ss):
        w = np.clip(1 - max(sv, 0) / reach, 0, 1)
        if w <= 0:
            continue
        P = Xs[i]
        near = tree.query_ball_point(P[:, [0, 2]], beyond)
        for c, nb in enumerate(near):
            if not nb:
                continue
            q = top[nb]
            d = np.linalg.norm(q[:, [0, 2]] - P[c, [0, 2]], axis=1)
            h = (q[:, 1] - fall * d).max() - 0.015
            if P[c, 1] > h:
                Xs[i, c, 1] = P[c, 1] + w * (h - P[c, 1])
    return Xs


# ---------------------------------------------------------------------------- mesh

def tube_faces(rows, cols, at, flip):
    F = []
    for i in range(rows - 1):
        for j in range(cols):
            a = at + i * cols + j
            b = at + i * cols + (j + 1) % cols
            c = a + cols
            d = b + cols
            F += [(a, c, b), (b, c, d)] if not flip else [(a, b, c), (b, d, c)]
    return F


def vertex_normals(X, F):
    N = np.zeros_like(X)
    F = np.asarray(F)
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def grid_tube(X, out_hint):
    """Faces of a (rows, cols) grid of points closed around, wound so its normals point
    away from `out_hint` (a point inside). Returns faces and normals."""
    rows, cols, _ = X.shape
    flat = X.reshape(-1, 3)
    F = tube_faces(rows, cols, 0, False)
    N = vertex_normals(flat, F)
    mid = flat[(rows // 2) * cols:(rows // 2 + 1) * cols]
    if (np.sum(N[(rows // 2) * cols:(rows // 2 + 1) * cols] * (mid - out_hint(mid)), 1) < 0).mean() > 0.5:
        F = tube_faces(rows, cols, 0, True)
        N = -N
    return F, N


def fold(X, N, end, inward, back):
    """A turned edge: the boundary ring of a grid, carried in by `inward` and back up
    the cloth by `back`. `end` is 0 (first row) or -1 (last row)."""
    ring = X[end]
    nxt = X[1] if end == 0 else X[-2]
    t = nxt - ring
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = N[end]
    return ring - inward * n + back * t


# ---------------------------------------------------------------------------- rig

DONOR = dict(   # 不良夜灰's skirt, 17 rows, top to bottom (rows 1..16)
    mass=[1.0, 1.42, 1.33, 1.24, 1.15, 1.06, 0.98, 0.89, 0.80, 0.71, 0.62, 0.53, 0.45, 0.36, 0.27, 0.18, 0.09],
    damp=[0.01, 0.07, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.53, 0.59, 0.65, 0.71, 0.77, 0.83, 0.89, 0.94],
    h_lin=[0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.38, 0.41, 0.44, 0.47],
    h_ang=[0.0, 0.031, 0.062, 0.093, 0.124, 0.154, 0.185, 0.218, 0.284, 0.35, 0.415, 0.481, 0.547, 0.612, 0.678,
           0.744, 0.81],
    v_ang=[0.062, 0.124, 0.185, 0.247, 0.309, 0.371, 0.432, 0.494, 0.556, 0.617, 0.679, 0.741, 0.803, 0.864, 0.926,
           0.988, 0.988],
)
SCALE = 22.14 / 15.06     # 沉醉旖旎's height over 不良夜灰's


SPRING_ANG = 0.0            # each joint pulls back to its rest angle this hard: with none, gravity
                          # and the limits left the skirt in lumps; at 300 legs came out of it
                          # in reze.design wherever a dance stepped wide
ROW_BLEND = 'linear'      # 'nearest' (one row per vertex), 'linear' (the two nearest), or 'blend' (B-spline, three)
SPLINE = True             # skirt weights: quadratic B-spline down the rows
ANG_SCALE = 1.0           # their joints' swing limits, scaled; halved, a kick went through the front
LIN_SLACK = 1.0           # the donor joints' sliding room, kept: 好柿花生's rows slide apart round a
                          # leg (its 'extensibility'); at 0 the skirt could only swing, and a knee went through
RIG_DONOR = 'public/models/不良夜灰-公配款_by_H2Cu阿相_b7f7f2a90468a2531d53ac8605d8fc2a/不良夜灰-红.pmx'
# skirt rigs to carry onto the grid. 'haoshi': 好柿花生 by 斜斜 (衣装模型制作：斜斜), a long
# dress -- 20 columns, 13 rows of box panels, heavy (8-15) and well damped (0.8-0.9),
# its columns locked stiff and its rows free to slide apart (horizontal joints
# +-0.5..2.1, +-0.09..0.35 rad): the skirt keeps its line and opens round a leg.
RIGS = {
    'bly': dict(path=RIG_DONOR, pat=r'Skirt_(\d+)_(\d+)$', field='name_en', min_w=0.5, cols=25),
    'haoshi': dict(path='public/models/haoshi/好柿花生（TAD比例）.pmx', pat=r'スカート_(\d+)_(\d+)$',
                   field='name', min_w=0.0, cols=20),
}
RIG = 'haoshi'


def bake(settled, names, Nodes, Wout, P, N, m, rows):
    """The skirt as gravity leaves it, made its rest shape. `settled` holds each skirt
    bone's skin matrix after the engine let the first build hang at rest; every skirt
    point and bone is moved there, and the rig is then built on that drape. Built on
    the drafted shape instead, the hem hung out wider than cloth hangs and sank on
    load -- the back, held out by her seat, most of all."""
    import json
    S = json.load(open(settled))
    Mb = {k: np.array(S[f'dress_{i}_{j}']).reshape(4, 4).T for (i, j), k in names.items()}
    moved = 0
    for idx, w in enumerate(Wout):
        if not any(b in Mb for b in w):
            continue
        tot = sum(w.values())
        p = np.append(P[idx], 1.0)
        q, n = np.zeros(4), np.zeros(3)
        for b, v in w.items():
            M = Mb.get(b, np.eye(4))
            q += v * (M @ p)
            n += v * (M[:3, :3] @ N[idx])
        P[idx] = q[:3] / tot
        N[idx] = n / (np.linalg.norm(n) + 1e-12)
        moved += 1
    old = Nodes.copy()
    for (i, j), k in names.items():
        Nodes[i, j] = (Mb[k] @ np.append(old[i, j], 1.0))[:3]
    for (i, j), k in names.items():
        child = Nodes[i + 1, j] if i + 1 < rows else Nodes[i, j] + (Nodes[i, j] - Nodes[i - 1, j]) * 0.5
        m.bones[k]['pos'] = Nodes[i, j].tolist()
        m.bones[k]['tail_offset'] = (child - Nodes[i, j]).tolist()
    d = np.linalg.norm(Nodes - old, axis=2)
    print(f'  drape baked: {moved} skirt points; nodes settled by {np.median(d):.3f} (max {d.max():.3f})')


def clear_skin(V, T, P, F, offset=0.012, deep=0.15, rounds=4, top=None, above=None):
    """Dress points within `deep` inside the skin, or nearer it than `offset`, moved
    out to `offset`, by a blurred lift. Only the bodice and sleeves (above the skirt's
    top); the skin's normals are read off its own stored winding."""
    from surface import _blur
    mesh = Mesh(V, T)
    out_sign = 1.0
    # which way is out: the body's centroid lies behind its surface
    c = V[np.unique(T)].mean(0)
    probe = np.unique(T)[::50]
    _, tri, _ = mesh.closest(V[probe])
    if np.mean(np.sum((V[probe] - c) * mesh.normal[tri], 1) < 0) > 0.5:
        out_sign = -1.0
    P = P.copy()
    sel = np.where(P[:, 1] > (SKIRT_TOP + 0.3 if above is None else above))[0]
    total = 0
    for _ in range(rounds):
        d, tri, bary = mesh.closest(P[sel])
        f = mesh.F[tri]
        q = (bary[:, 0:1] * V[f[:, 0]] + bary[:, 1:2] * V[f[:, 1]] + bary[:, 2:3] * V[f[:, 2]])
        n = mesh.normal[tri] * out_sign
        sg = ((P[sel] - q) * n).sum(1)
        need = (sg < offset) & (sg > -deep)
        if not need.any():
            break
        delta = np.zeros((len(sel), 3))
        delta[need] = n[need] * (offset - sg[need])[:, None]
        delta = _blur(P[sel], delta, 0.25)
        P[sel] += 0.8 * delta
        total = max(total, int(need.sum()))
    print(f'  clearance: up to {total} bodice and sleeve points lifted off the skin')
    return P


def node_frames(N, centre):
    """A frame at every grid node: Y up the column, Z out of the cloth, X along the row."""
    R, C = N.shape[:2]
    F = np.zeros((R, C, 3, 3))
    for i in range(R):
        for j in range(C):
            y = N[i - 1, j] - N[i, j] if i > 0 else N[0, j] - N[1, j]
            y /= np.linalg.norm(y)
            out = N[i, j] - centre(N[i, j])
            out[1] = 0
            z = out - (out @ y) * y
            z /= np.linalg.norm(z)
            F[i, j] = np.stack([np.cross(y, z), y, z], 1)
    return F


def transplant_rig(m, Nodes, names, root, centre, caps=()):
    """不良夜灰's skirt rig -- every body and joint, with its mass, damping, shape and
    limits -- carried onto this grid. Each keeps its offset and rotation in the frame of
    its node (its own bone's for a body, its first body's for a joint), with lengths
    scaled by how far apart the two grids' rows and columns are. Only the rows this
    skirt is long enough for come; the top row hangs from one body on 下半身, as there."""
    rig = RIGS[RIG]
    D = PMX(rig['path'])
    key = {}
    for b, r in enumerate(D.rigids):
        g = re.match(rig['pat'], r[rig['field']])
        if g and r['mode'] == 1 and r['size'][0] > rig['min_w']:
            key[b] = (int(g[1]), int(g[2]))
    DR = 1 + max(i for i, _ in key.values())
    DC = 1 + max(j for _, j in key.values())
    assert DC == COLS, (DC, COLS)
    dn = np.zeros((DR, DC, 3))
    for b, (i, j) in key.items():
        dn[i, j] = D.bones[D.rigids[b]['bone']]['pos']
    dcz = dn[:, :, 2].mean(1)
    dcentre = lambda p: np.array([0.0, p[1], float(np.interp(-p[1], -dn[:, 0, 1], dcz))])
    # their columns against ours, by angle (ours: column 0 at the front, turning to +x)
    da = np.arctan2(dn[5, :, 0], -(dn[5, :, 2] - dcz[5])) % (2 * np.pi)
    step = 1 if ((da[1] - da[0]) % (2 * np.pi)) < np.pi else -1
    j0 = int(np.argmin(np.minimum(da, 2 * np.pi - da)))
    col = {(j0 + step * j) % DC: j for j in range(COLS)}            # theirs -> ours
    Fd, Fn = node_frames(dn, dcentre), node_frames(Nodes, centre)
    K = Nodes.shape[0]

    def scale(i, di):
        """Our row and column spacing about row i over theirs about row di."""
        a, b = min(i, K - 2), min(di, DR - 2)
        sy = np.linalg.norm(Nodes[a] - Nodes[a + 1], axis=1).mean() / np.linalg.norm(dn[b] - dn[b + 1], axis=1).mean()
        sx = (np.linalg.norm(Nodes[a] - np.roll(Nodes[a], 1, 0), axis=1).mean()
              / np.linalg.norm(dn[b] - np.roll(dn[b], 1, 0), axis=1).mean())
        return np.array([sx, sy, sy])

    def carry_to(p, rot, i, di, jd):
        jn = col[jd]
        Md, Mn = Fd[di, jd], Fn[i, jn]
        local = Md.T @ (np.array(p) - dn[di, jd]) * scale(i, di)
        Rd = Rotation.from_euler('YXZ', [rot[1], rot[0], rot[2]]).as_matrix()
        return Nodes[i, jn] + Mn @ local, euler(Mn @ Md.T @ Rd)

    # their rows taken by relative position down the skirt, so our hem row carries their
    # hem's mass, damping and swing (their lower rows are far freer than their upper):
    # taken by index, a shorter skirt ended at their stiff middle rows
    dmap = [int(round(i * (DR - 1) / max(K - 1, 1))) for i in range(K)]
    at_row = {k: b for b, k in key.items()}
    body_of, nb = {}, 0
    pushed, pushed_row = [], []
    for i in range(K):
        di = dmap[i]
        for jd in range(DC):
            b = at_row[(di, jd)]
            r = D.rigids[b]
            pos, rot = carry_to(r['pos'], r['rot'], i, di, jd)
            jn = col[jd]
            # out of any leg collider it would start inside, along the cloth's normal
            zv = Fn[i, jn][:, 2]
            # their panels are boxes; the engine meets a box with one soft contact and legs
            # went through, so each becomes a capsule as long as the box, down the column
            # their panels, scaled with the grid: boxes 1.4 wide on columns 0.3-0.9 apart,
            # an overlapping wall. As capsules (0.32 wide on columns 0.7-1.3 apart) they
            # were rods with gaps between them that a knee went through
            sc = scale(i, di)
            size = np.array([r['size'][0] * sc[0], r['size'][1] * sc[1], min(r['size'][2] * sc[1], PANEL_DEPTH)])
            reach = size[2]
            p0 = pos
            for _ in range(40):
                worst = min([seg_dist(pos, ca, cb) - cr - reach - 0.02 for ca, cb, cr in caps] + [0.0])
                if worst >= 0:
                    break
                pos = pos + zv * max(-worst, 0.01)
            pushed.append(float(np.linalg.norm(pos - p0)))
            pushed_row.append(i)
            body_of[(i, jn)] = len(m.rigids)
            m.rigids.append(dict(name=f'dress_{i}_{jn}', name_en=f'dress_{i}_{jn}', bone=names[(i, jn)],
                                 group=GROUP, nocollide=1 << LEG_GROUP, shape=1,
                                 size=size.tolist(), pos=pos.tolist(), rot=rot,
                                 mass=r['mass'], lin_damp=r['lin_damp'], ang_damp=r['ang_damp'],
                                 restitution=r['restitution'], friction=r['friction'], mode=1))
            nb += 1
    pushed = np.array(pushed)
    print(f'  panels pushed off the leg colliders: {int((pushed > 0).sum())}, by up to {pushed.max():.3f}, in rows {sorted(set(np.array(pushed_row)[pushed > 0].tolist()))}')
    anchor = len(m.rigids)
    hip = centre(Nodes[0].mean(0))
    m.rigids.append(dict(name='dress_anchor', name_en='dress_anchor', bone=root, group=GROUP, nocollide=0,
                         shape=0, size=[0.3, 0.0, 0.0], pos=hip.tolist(), rot=[0.0, 0.0, 0.0], mass=1.0,
                         lin_damp=0.5, ang_damp=0.5, restitution=0.0, friction=0.0, mode=0))
    nj = 0
    kind = {}
    for jt in D.joints:
        a_, b_ = jt['a'], jt['b']
        if b_ not in key:
            continue
        di, jd = key[b_]
        if a_ not in key:
            kind.setdefault((di, jd, 'root'), jt)
        elif key[a_][0] == di:
            kind.setdefault((di, jd, 'h', key[a_][1]), jt)
        else:
            kind.setdefault((di, jd, 'v'), jt)
    for i in range(K):
        di = dmap[i]
        for jd in range(DC):
            jn = col[jd]
            wanted = []
            if i == 0:
                jt = kind.get((di, jd, 'root')) or kind.get((0, jd, 'root'))
                if jt:
                    wanted.append((jt, anchor))
            else:
                jt = kind.get((di, jd, 'v'))
                if jt:
                    wanted.append((jt, body_of[(i - 1, jn)]))
            for (d2, j2, k2, *rest) in list(kind):
                if k2 == 'h' and d2 == di and j2 == jd:
                    wanted.append((kind[(d2, j2, k2, rest[0])], body_of[(i, col[rest[0]])]))
            for jt, A in wanted:
                pos, rot = carry_to(jt['pos'], jt['rot'], i, di, jd)
                s3 = scale(i, di) * LIN_SLACK
                m.joints.append(dict(name=f'dress_j{nj}', name_en=f'dress_j{nj}', type=jt['type'], a=A, b=body_of[(i, jn)],
                                     pos=pos.tolist(), rot=rot,
                                     lin_min=(np.array(jt['lin_min']) * s3).tolist(),
                                     lin_max=(np.array(jt['lin_max']) * s3).tolist(),
                                     ang_min=(np.array(jt['ang_min']) * ANG_SCALE).tolist(),
                                     ang_max=(np.array(jt['ang_max']) * ANG_SCALE).tolist(),
                                     spring_lin=list(jt['spring_lin']), spring_ang=[SPRING_ANG] * 3))
                nj += 1
    return nb, nj


def donor_at(key, t):
    v = DONOR[key]
    return float(np.interp(t, np.linspace(0, 1, len(v)), v))


def euler(M):
    ry, rx, rz = Rotation.from_matrix(M).as_euler('YXZ')
    return [float(rx), float(ry), float(rz)]


def capsules(m):
    """Her body bodies that cloth meets: (a, b, radius) of every capsule in group 0."""
    out = []
    for r in m.rigids:
        if r['group'] != 0 or r['shape'] != 2:
            continue
        rad, h = r['size'][0], r['size'][1]
        M = Rotation.from_euler('YXZ', [r['rot'][1], r['rot'][0], r['rot'][2]]).as_matrix()
        c = np.array(r['pos'])
        out.append((c - M[:, 1] * h / 2, c + M[:, 1] * h / 2, rad))
    return out


def leg_blend(V, W, body_ids, P, rows, WT, k=48, width=0.45, top=None):
    """Weights for skirt points from the skin around them, not the one nearest point:
    every body vertex within reach counts, falling off with how much farther it is
    than the nearest. Below LEGS_TOP fully, blending into the skin's own over 0.6."""
    src = body_ids[V[body_ids, 1] < max(LEGS_TOP, SKIRT_TOP) + 1.0]
    tree = cKDTree(V[src])
    d, nn = tree.query(P[rows], k=k)
    out = list(WT)
    for r, idx in enumerate(rows):
        g = np.exp(-((d[r] - d[r, 0]) / width) ** 2)
        acc = {}
        for gi, n in zip(g, nn[r]):
            for b_, w_ in W[src[n]].items():
                acc[b_] = acc.get(b_, 0.0) + gi * w_
        tot = sum(acc.values())
        acc = {b_: w_ / tot for b_, w_ in acc.items()}
        u = float(np.clip((P[idx, 1] - (LEGS_TOP if top is None else top)) / 0.6, 0, 1))
        if u > 0:
            mix = {b_: w_ * (1 - u) for b_, w_ in acc.items()}
            for b_, w_ in WT[idx].items():
                mix[b_] = mix.get(b_, 0.0) + w_ * u
            acc = mix
        out[idx] = acc
    return out


def leg_colliders(m, fit=None):
    """Kinematic capsules the skirt hangs round, in a group only it meets: one on each
    thigh and shin, one along each shoe, one across the seat. Far fatter than the legs,
    as 不良夜灰's are (thigh 0.085, shin 0.14 of the leg's length against a real shin of
    0.05): a knee driving forward meets the cloth well before the leg could show. Sized
    to the leg itself, every frame the cloth lagged showed the leg through it."""
    B = {b['name']: i for i, b in enumerate(m.bones)}
    pos = lambda n: np.array(m.bones[B[n]]['pos'])
    L = np.linalg.norm(pos('左足') - pos('左足首'))
    out = []

    def capsule(name, bone, a, b, r):
        r = fit(a, b, r) if fit else r
        u = b - a
        h = max(np.linalg.norm(u) - 0.0, 0.05)
        yv = -u / np.linalg.norm(u)
        zv = np.array([0.0, 0.0, -1.0])
        zv = zv - (zv @ yv) * yv
        if np.linalg.norm(zv) < 1e-6:
            zv = np.array([0.0, 1.0, 0.0]) - (np.array([0.0, 1.0, 0.0]) @ yv) * yv
        zv /= np.linalg.norm(zv)
        xv = np.cross(yv, zv)
        c = (a + b) / 2
        m.rigids.append(dict(name=name, name_en=name, bone=bone, group=LEG_GROUP, nocollide=1 << GROUP,
                             shape=2, size=[float(r), float(h), 0.0], pos=c.tolist(),
                             rot=euler(np.stack([xv, yv, zv], 1)), mass=1.0, lin_damp=0.5, ang_damp=0.5,
                             restitution=0.0, friction=0.0, mode=0))
        out.append((c - yv * h / 2, c + yv * h / 2, float(r)))

    for side in ('左', '右'):
        d = lambda n: side + n + ('D' if side + n + 'D' in B else '')
        capsule(f'dress_leg_{side}thigh', B[d('足')], pos(side + '足'), pos(side + 'ひざ'), THIGH_R * L)
        capsule(f'dress_leg_{side}shin', B[d('ひざ')], pos(side + 'ひざ'), pos(side + '足首'), SHIN_R * L)
        capsule(f'dress_leg_{side}foot', B[d('足首')], pos(side + '足首'), pos(side + 'つま先') if side + 'つま先' in B else pos(side + '足首') + np.array([0, -0.9, -1.0]), FOOT_R * L)
    hl, hr = pos('左足'), pos('右足')
    across = hr - hl
    capsule('dress_seat', B['下半身'], hl - across * 0.3, hr + across * 0.3, SEAT_R * L)
    print(f'  leg colliders: {len(out)}; thigh r {THIGH_R * L:.2f}, shin r {SHIN_R * L:.2f}, seat r {SEAT_R * L:.2f}')
    return out


def fit_inside(a, b, r, grid, ys, R, cz, pad, floor=0.3):
    """The largest radius up to r at which a capsule from a to b stays `pad` inside the
    drafted tube everywhere: the skirt is drafted from the body, as 不良夜灰's is, and
    the colliders are as fat as fit inside it (drafted round the colliders instead, the
    skirt was a barrel). Never thinner than `floor`."""
    u = b - a
    L = np.linalg.norm(u)
    u = u / L
    e1 = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(u, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    axis = np.concatenate([a + u * (L * t) for t in np.linspace(0, 1, 12)]).reshape(-1, 3)

    def clear(rr):
        pts = (axis[:, None, :] + rr * ring[None]).reshape(-1, 3)
        pts = np.concatenate([pts, a - u * rr + 0 * ring[:1], b + u * rr + 0 * ring[:1]])
        pts = pts[(pts[:, 1] > ys[0] + 0.1) & (pts[:, 1] < ys[-1] - 0.1)]
        if not len(pts):
            return True
        c = np.interp(pts[:, 1], ys, cz)
        t = np.arctan2(pts[:, 0], -(pts[:, 2] - c)) % (2 * np.pi)
        tube = np.hypot(*(lookup(grid, ys, R, cz, pts[:, 1], t) - np.stack([np.zeros(len(pts)), pts[:, 1], c], 1))[:, [0, 2]].T)
        mine = np.hypot(pts[:, 0], pts[:, 2] - c)
        return bool(np.all(mine + pad < tube))

    lo, hi = floor, r
    if clear(hi):
        return hi
    for _ in range(14):
        mid = (lo + hi) / 2
        if clear(mid):
            lo = mid
        else:
            hi = mid
    return lo


def collider_points(caps, pad, below, spacing=0.12):
    """Points on the colliders' surfaces (fattened by `pad`, below height `below`), to
    draft the skirt round: it must clear them at rest, by the panels' own thickness."""
    pts = []
    for a, b, r in caps:
        rr = r + pad
        u = b - a
        L = np.linalg.norm(u)
        u = u / L
        e1 = np.cross(u, [0, 0, 1.0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(u, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        n_al = max(int(L / spacing), 2)
        n_ar = max(int(2 * np.pi * rr / spacing), 8)
        th = np.linspace(0, 2 * np.pi, n_ar, endpoint=False)
        ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        for t in np.linspace(0, 1, n_al):
            pts.append(a + u * (L * t) + rr * ring)
        # the end caps
        for c0, sgn in ((a, -1), (b, 1)):
            for ph in np.linspace(0.15, 1.4, 5):
                pts.append(c0 + sgn * u * rr * np.sin(ph) + rr * np.cos(ph) * ring)
    P = np.concatenate(pts)
    return P[P[:, 1] < below]


def seg_dist(p, a, b):
    u = b - a
    t = np.clip((p - a) @ u / (u @ u), 0, 1)
    return np.linalg.norm(p - (a + t * u))


# ---------------------------------------------------------------------------- main

def seam_blend(P, N, F, spans, reach=SEAM_REACH):
    """Normals at the bodice-sleeve crossing blended, and the sleeve's outline faded
    out there (the edge scale each vertex returns). In place on N."""
    t0, shp = spans[0]
    nt = shp[0] * shp[1]
    tor = np.arange(t0, t0 + nt)
    slv = np.arange(t0 + nt, len(P))
    if not len(slv):
        return np.ones(len(P))
    inT = np.isin(F, tor).all(1)
    inS = np.isin(F, slv).all(1)
    edge = np.ones(len(P))
    N0 = N.copy()
    for mine, other in ((slv, F[inT]), (tor, F[inS])):
        mesh = Mesh(P, other)
        near = mine[P[mine, 1] > SKIRT_TOP + 1.0]
        d, tri, bary = mesh.closest(P[near])
        f = other[tri]
        n_o = (N0[f] * bary[:, :, None]).sum(1)
        n_o /= np.linalg.norm(n_o, axis=1, keepdims=True) + 1e-12
        u = np.clip(1 - d / reach, 0, 1)
        u = u * u * (3 - 2 * u)
        # half way at the crossing itself, so both sides meet on one normal
        w = 0.5 * u
        n = (1 - w)[:, None] * N0[near] + w[:, None] * np.where((n_o * N0[near]).sum(1, keepdims=True) < 0, -n_o, n_o)
        N[near] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        if mine is slv:
            edge[near] = 1 - u
    print(f'  seam: {int((edge < 1).sum())} sleeve points near the bodice, outline faded')
    return edge


def top_line(th):
    """Where the cloth tube ends at the top: the neckline, or with PAINT_TOP the waist."""
    return neckline(th) if (DRAFT_TOP or not PAINT_TOP) else np.full(np.shape(th), TUBE_TOP)


def _mix(vs, ts):
    """A vertex between others: position, normal, uv and edge blended, the bone weights
    merged (the four heaviest kept)."""
    pos = sum(t * np.array(v[0]) for v, t in zip(vs, ts))
    nor = sum(t * np.array(v[1]) for v, t in zip(vs, ts))
    nor = nor / (np.linalg.norm(nor) + 1e-12)
    uv = sum(t * np.array(v[2]) for v, t in zip(vs, ts))
    w = {}
    for v, t in zip(vs, ts):
        wt, bs, ws = v[4], v[5], v[6]
        if wt == 0:
            pairs = [(bs[0], 1.0)]
        elif wt in (1, 3):
            pairs = [(bs[0], ws[0]), (bs[1], 1 - ws[0])]
        else:
            pairs = list(zip(bs[:4], ws[:4]))
        for b, x in pairs:
            if x > 0:
                w[b] = w.get(b, 0.0) + t * x
    top = sorted(w.items(), key=lambda kv: -kv[1])[:4]
    tot = sum(x for _, x in top) or 1.0
    edge = sum(t * v[7] for v, t in zip(vs, ts))
    if len(top) == 1:
        return (pos.tolist(), nor.tolist(), uv.tolist(), [], 0, [top[0][0]], [1.0], edge)
    bs = [b for b, _ in top] + [0] * (4 - len(top))
    ws = [x / tot for _, x in top] + [0.0] * (4 - len(top))
    return (pos.tolist(), nor.tolist(), uv.tolist(), [], 2, bs, ws, edge)


def split_along(m, T, f, extra, eps=None):
    """Triangles T cut along f = 0, new vertices on the crossing edges (shared, so no
    cracks). f and every array in `extra` are per vertex and grow with the new ones.
    Returns the triangles on the f < 0 side and on the other.

    With `eps`, a vertex within eps of the line counts as on it: a triangle touching
    the line there goes whole to the side of its other corners, and one with a corner
    on the line and the others either side is cut once, through that corner. Without
    it, such a corner is cut at itself, and a sliver of no width -- a second vertex
    where the first is -- is left along the line."""
    cache = {}
    f = list(f)
    extra = [list(e) for e in extra]

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            t = f[a] / (f[a] - f[b])
            m.vertices.append(_mix([m.vertices[a], m.vertices[b]], [1 - t, t]))
            f.append(0.0)
            for e in extra:
                e.append((1 - t) * e[a] + t * e[b])
            cache[k] = len(m.vertices) - 1
        return cache[k]

    neg, pos = [], []
    for tri in T:
        if eps is not None:
            on = [abs(f[i]) <= eps for i in tri]
            if any(on):
                off = [f[i] < 0 for i, o in zip(tri, on) if not o]
                if all(off) and off:
                    neg.append(tri)
                elif not any(off):
                    pos.append(tri)
                else:
                    k = on.index(True)
                    a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
                    p = cut(b, c)
                    (neg if f[b] < 0 else pos).append((a, b, p))
                    (neg if f[c] < 0 else pos).append((a, p, c))
                continue
        s = [f[i] < 0 for i in tri]
        if all(s):
            neg.append(tri)
            continue
        if not any(s):
            pos.append(tri)
            continue
        lone = next(i for i in range(3) if s[i] != s[(i + 1) % 3] and s[i] != s[(i + 2) % 3])
        a, b, c = tri[lone], tri[(lone + 1) % 3], tri[(lone + 2) % 3]
        p, q = cut(a, b), cut(a, c)
        (neg if s[lone] else pos).append((a, p, q))
        (pos if s[lone] else neg).extend([(p, b, c), (p, c, q)])
    return np.array(neg, int).reshape(-1, 3), np.array(pos, int).reshape(-1, 3), np.array(f), [np.array(e) for e in extra]


def neck_field(m, V):
    """The neckline for the paint: an oval dome over the base of the neck -- NECK_W to
    each side, NECK_L_FRONT ahead and NECK_L_BACK behind, the notch a little deeper at
    the front -- with skin inside it and paint outside. Drawn as a height for each angle
    round the torso, the line ran along sloping shoulders and up the neck's sides in
    steps and corners; an oval meets the body in one smooth arc. Negative is paint."""
    nk = np.array(next(b['pos'] for b in m.bones if b['name'] == '首'))
    dx, dz = V[:, 0] - nk[0], V[:, 2] - nk[2]
    # a dome, not a column: below the neck's base, the drop counts as distance too.
    # Her upper back falls straight under the neck, and a column round it opened the
    # paint in a slot down her spine
    # min(dy, 0) bent the field where it switched on, and the line had a corner down her
    # back: a soft minimum is the same dome with no crease
    dy = -NECK_SOFT * np.logaddexp(0.0, -(V[:, 1] - nk[1]) / NECK_SOFT)
    dist = np.sqrt(dx * dx + dz * dz + dy * dy)
    phi = np.arctan2(dx, -dz)                       # 0 at the front
    L = np.where(np.cos(phi) > 0, NECK_L_FRONT, NECK_L_BACK)
    D = 1 / np.sqrt((np.sin(phi) / NECK_W) ** 2 + (np.cos(phi) / L) ** 2)
    D = D + NECK_NOTCH * np.clip(1 - np.abs(phi) / NECK_NOTCH_ANG, 0, 1)
    f_front = D - dist
    # the back is drawn as seen from behind: a shallow U, BACK_DEPTH of the front's dip,
    # from where the front oval crosses the top of each shoulder. The oval carried round
    # the back met her upright back at a slant and came out flat between two corners
    ys_side, depth = neck_back(m, nk)
    yb = ys_side - BACK_DEPTH * depth * (1 - np.clip(dx / NECK_W, -1, 1) ** 2)
    f_back = V[:, 1] - yb
    u = np.clip((np.cos(phi) + 0.25) / 0.5, 0, 1)
    u = u * u * (3 - 2 * u)
    f = u * f_front + (1 - u) * f_back
    return np.where(V[:, 1] < 17.0, -1.0, f)


_NECK_BACK = {}


def neck_back(m, nk):
    """Where the front oval crosses the shoulders (its height at the sides), and how far
    it dips from there to the front's centre, read off her skin once."""
    if id(m) in _NECK_BACK:
        return _NECK_BACK[id(m)]
    F = np.array(m.faces).reshape(-1, 3)
    at, ids = 0, []
    for x in m.materials:
        n = x['fcount'] // 3
        if x['name'] in ('skin', 'bust_skin', 'skin_arms', '皮肤1', 'skin_back'):
            ids.append(F[at:at + n].ravel())
        at += n
    P = np.array([m.vertices[int(i)][0] for i in np.unique(np.concatenate(ids))])
    P = P[P[:, 1] > 17.0]
    dx, dz = P[:, 0] - nk[0], P[:, 2] - nk[2]
    dy = -NECK_SOFT * np.logaddexp(0.0, -(P[:, 1] - nk[1]) / NECK_SOFT)
    dist = np.sqrt(dx * dx + dz * dz + dy * dy)
    phi = np.arctan2(dx, -dz)
    L = np.where(np.cos(phi) > 0, NECK_L_FRONT, NECK_L_BACK)
    f = 1 / np.sqrt((np.sin(phi) / NECK_W) ** 2 + (np.cos(phi) / L) ** 2) - dist
    on = np.abs(f) < 0.06
    side = on & (np.abs(np.abs(dx) - NECK_W) < 0.15) & (np.abs(dz) < 0.3)
    front = on & (np.abs(dx) < 0.1) & (dz < 0)
    ys = float(P[side, 1].mean()) if side.any() else nk[1] - 0.3
    yf = float(P[front, 1].mean()) if front.any() else ys - 0.5
    _NECK_BACK[id(m)] = (ys, max(ys - yf, 0.05))
    print(f'  neckline: shoulders at {ys:.2f}, front {yf:.2f}; back dips {BACK_DEPTH * (ys - yf):.2f}')
    return _NECK_BACK[id(m)]


def refine(m, T, near, rounds=3):
    """Triangles T split finer wherever `near(points)` holds at a triangle's centre:
    each such triangle's edges halved, and every triangle sharing a halved edge split to
    match, so no crack opens (one, two or three of its edges). The neckline is cut
    along these smaller triangles and comes out a curve, not a polygon."""
    for _ in range(rounds):
        V = np.array([v[0] for v in m.vertices])
        hot = near(V[T].mean(1))
        if not hot.any():
            break
        cut = set()
        for a, b, c in T[hot]:
            for e in ((a, b), (b, c), (c, a)):
                cut.add((min(e), max(e)))
        mid = {}
        for e in cut:
            m.vertices.append(_mix([m.vertices[e[0]], m.vertices[e[1]]], [0.5, 0.5]))
            mid[e] = len(m.vertices) - 1
        out = []
        for a, b, c in T:
            ab, bc, ca = (mid.get((min(a, b), max(a, b))), mid.get((min(b, c), max(b, c))),
                          mid.get((min(c, a), max(c, a))))
            k = (ab is not None) + (bc is not None) + (ca is not None)
            if k == 0:
                out.append((a, b, c))
            elif k == 3:
                out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            else:
                # rotate so the first split edge is (x, y)
                tri, ms = [a, b, c], [ab, bc, ca]
                r = next(i for i in range(3) if ms[i] is not None and (k == 1 or ms[(i + 1) % 3] is not None))
                x, y, z = tri[r], tri[(r + 1) % 3], tri[(r + 2) % 3]
                mxy, myz = ms[r], ms[(r + 1) % 3]
                if k == 1:
                    out += [(x, mxy, z), (mxy, y, z)]
                else:
                    out += [(x, mxy, z), (mxy, y, myz), (mxy, myz, z)]
        T = np.array(out, int)
    return T


def paint_top(m, ys, cz, share, field=None):
    """Her skin from the neckline down and along both arms to the wrists, painted: moved
    into a black material, cut cleanly along the neckline and the cuffs. One surface on
    her own weights -- no seam where a sleeve meets a bodice, nothing to crack at the
    shoulder, and the fit is the body's own."""
    F_all = np.array(m.faces).reshape(-1, 3)
    at, blocks = 0, []
    for x in m.materials:
        n = x['fcount'] // 3
        blocks.append(F_all[at:at + n])
        at += n
    names = [x['name'] for x in m.materials]
    V = np.array([v[0] for v in m.vertices])
    f_neck = neck_field(m, V)
    sh = np.zeros(len(V))
    sh[:len(share)] = share
    painted, kept = [], {}
    for k in ('skin', 'skin_hands', 'bust_skin', 'underwear'):
        if k not in names:
            continue
        T = refine(m, blocks[names.index(k)],
                   lambda C: np.abs(neck_field(m, C)) < NECK_REFINE, rounds=0 if DRAFT_TOP else 4)
        V = np.array([v[0] for v in m.vertices])
        f_neck = neck_field(m, V)
        sh = np.concatenate([sh, np.zeros(len(V) - len(sh))])
        if DRAFT_TOP:
            # only the arms are painted: the cloth covers the torso. The cut runs where
            # the arm meets the shoulder (by arm share), under the tube's edge there
            f_neck = (ARM_PAINT - sh) * 10.0
        neg, pos, f2, (sh2,) = split_along(m, T, f_neck, [sh])
        # the cuffs: along each arm, past the wrist stays skin
        V2 = np.array([v[0] for v in m.vertices])
        f_cuff = np.full(len(V2), -1.0)
        for side, sign in (('左', 1), ('右', -1)):
            axis = arm_axis(m, side)
            total = sum(np.linalg.norm(b - a) for a, b in zip(axis[:-1], axis[1:]))
            on = (V2[:, 0] * sign > 0.3) & (sh2 >= 0.5)
            s_, _ = along(axis, V2[on])
            f_cuff[on] = s_ - (total - 0.06)
        neg2, pos2, _, _ = split_along(m, neg, f_cuff, [])
        painted.append(neg2)
        # the cleavage panel above the neckline is no part of her: it goes
        kept[k] = np.concatenate([pos, pos2]) if k in ('skin', 'skin_hands') else np.zeros((0, 3), int)
        print(f'  paint: {len(neg2)} {k} triangles painted, {len(kept[k])} left as skin')
    paint = np.concatenate(painted)
    mats, out = [], []
    for x, T in zip(m.materials, blocks):
        if x['name'] in kept:
            T = kept[x['name']]
            x['fcount'] = len(T) * 3
        mats.append(x)
        out.append(T)
        if x['name'] == MAT:
            d = dict(x)
            d.update(name='dress_top', name_en='dress_top', fcount=len(paint) * 3)
            mats.append(d)
            out.append(paint)
    m.materials = mats
    m.faces = np.concatenate(out).ravel().tolist()
    if field is not None:
        lay_bust(m, paint, ys, cz, sh, field)
    if BELT and not BUST_LAY:
        # the paint wholly under the band goes: left there it flickered through it, and in
        # motion poked out. Arms and the edges' sink zones keep theirs
        Vp = np.array([v[0] for v in m.vertices])
        lo, hi = BELT
        inside = ((Vp[paint][:, :, 1] > lo + BELT_SINK + 0.05) & (Vp[paint][:, :, 1] < hi - BELT_SINK - 0.05)).all(1)
        armish = np.array([max(sh[int(i)] if int(i) < len(sh) else 0.0 for i in t) for t in paint]) > 0.3
        gone = inside & ~armish
        keep = paint[~gone]
        F_all2 = np.array(m.faces).reshape(-1, 3)
        at, out2 = 0, []
        for x in m.materials:
            n = x['fcount'] // 3
            blk = F_all2[at:at + n]
            at += n
            if x['name'] == 'dress_top':
                blk = keep
                x['fcount'] = len(blk) * 3
            out2.append(blk)
        m.faces = np.concatenate(out2).ravel().tolist()
        print(f'  paint: {int(gone.sum())} triangles under the band removed')
        paint = keep
    if BAND_RELAX:
        relax_band(m, paint, *BAND_RELAX)
    smooth_normals(m, paint)
    if not DRAFT_TOP:
        upright_normals(m, paint, sh)


def upright_normals(m, T, sh, lo=None, hi=None, k=None):
    """The painted torso's normals with most of their vertical part taken out, between
    heights lo and hi (faded in and out), the breasts and the arms left alone. The body
    leans out a little going up from the waist, and reze.design's stylised shader puts
    a black material's shadow side on every surface that leans down -- a lighter band
    round the ribs with a hard edge. Shaded as an upright cylinder, as anime models'
    torsos are, the band is gone. In place on the vertices."""
    lo, hi, k = NORMAL_UP if lo is None else (lo, hi, k)
    ids = np.unique(T)
    V = np.array([m.vertices[int(i)][0] for i in ids])
    N = np.array([m.vertices[int(i)][1] for i in ids])
    shp = np.array([sh[int(i)] if int(i) < len(sh) else 0.0 for i in ids])
    ss = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))
    w = ss((V[:, 1] - lo) / 0.3) * ss((hi - V[:, 1]) / 0.3) * (1 - ss((shp - 0.1) / 0.3))
    breast = (V[:, 2] < -1.25) & (np.abs(V[:, 0]) < 1.45) & (V[:, 1] > 15.85)
    w[breast] = 0
    n = N.copy()
    n[:, 1] *= 1 - k * w
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    for j, i in enumerate(ids):
        if w[j] > 0:
            v = list(m.vertices[int(i)])
            v[1] = n[j].tolist()
            m.vertices[int(i)] = tuple(v)
    print(f'  paint: normals set upright over {int((w > 0).sum())} torso points')


def relax_band(m, T, lo, hi, rounds=8, k=0.5):
    """The paint between heights lo and hi smoothed in place (each point toward the mean
    of its neighbours, welded by position, fading out at the band's edges): the slit her
    swimsuit's band left round the ribs is zipped shut, and under black paint the zip
    showed as a crease all the way round."""
    V = np.array([v[0] for v in m.vertices])
    ids = np.unique(T)
    key = {int(i): tuple(np.round(V[i], 4)) for i in ids}
    groups = {}
    for i in ids:
        groups.setdefault(key[int(i)], []).append(int(i))
    keys = list(groups)
    at = {kk: n for n, kk in enumerate(keys)}
    X = np.array([V[groups[kk][0]] for kk in keys])
    nb = [set() for _ in keys]
    for a, b, c in T:
        A, B, C = at[key[int(a)]], at[key[int(b)]], at[key[int(c)]]
        nb[A] |= {B, C}; nb[B] |= {A, C}; nb[C] |= {A, B}
    nb = [np.array(sorted(x - {n})) for n, x in enumerate(nb)]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    w = np.clip(1 - np.abs(X[:, 1] - mid) / half, 0, 1)
    w = w * w * (3 - 2 * w) * k
    for _ in range(rounds):
        avg = np.array([X[n].mean(0) if len(n) else X[j] for j, n in enumerate(nb)])
        X = X + w[:, None] * (avg - X)
    for kk, n in at.items():
        for i in groups[kk]:
            v = list(m.vertices[i])
            v[0] = X[n].tolist()
            m.vertices[i] = tuple(v)
    print(f'  paint: {int((w > 0).sum())} points smoothed between {lo} and {hi}')


def lay_bust(m, T, ys, cz, sh, field):
    """The paint over the bust laid on the drafted dress's surface: one curve across the
    cups that spans the cleavage and falls from the bust to the ribs, where the body has
    two breasts, the gap between them and the step where they were sewn on. Only ever
    outward, faded in from the ribs, the collarbones and the sides; the arms untouched."""
    grid, R = field
    ids = np.unique(T)
    P = np.array([m.vertices[int(i)][0] for i in ids])
    c = np.interp(P[:, 1], ys, cz)
    th = np.arctan2(P[:, 0], -(P[:, 2] - c)) % (2 * np.pi)
    r = np.hypot(P[:, 0], P[:, 2] - c)
    Q = lookup(grid, ys, R, cz, P[:, 1], th)
    rq = np.hypot(Q[:, 0], Q[:, 2] - c)
    ss = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))
    w = (ss((P[:, 1] - BUST_LO) / 0.4) * ss((BUST_HI - P[:, 1]) / 0.5)
         * ss((np.cos(th) - 0.15) / 0.45))
    shp = np.array([sh[int(i)] if int(i) < len(sh) else 0.0 for i in ids])
    w *= 1 - ss((shp - 0.15) / 0.3)
    # outward only, but round the rim the breasts were sewn to (RIM_BAND) inward too, a
    # little: the body stood past the drafted surface there, a ridge under the bust
    rim = ss(1 - np.abs(P[:, 1] - RIM_BAND[0]) / RIM_BAND[1])
    w *= np.where(rq > r, 1.0, rim)
    if not BUST_LAY:
        w[:] = 0          # the band of cloth over the bust (BELT) is the surface; the paint stays put
    moved = 0
    for k, i in enumerate(ids):
        if w[k] <= 0:
            continue
        v = list(m.vertices[int(i)])
        dq = Q[k] - P[k]
        if rq[k] < r[k]:
            n = np.linalg.norm(dq)
            dq = dq * min(1.0, 0.12 / (n + 1e-12))
        v[0] = (P[k] + w[k] * dq).tolist()
        m.vertices[int(i)] = tuple(v)
        moved += 1
    print(f'  paint: {moved} points over the bust laid on the drafted surface')
    # one set of weights over the bust, blended from every layer around each point: her
    # skin under the cups follows the chest, the transplanted breasts their breast bones,
    # and in motion the two drew apart into flaps under the cups
    zone = (P[:, 1] > BUST_LO - 0.3) & BUST_WBLEND & (P[:, 1] < BUST_HI) & (np.cos(th) > -0.1) & (shp < 0.3)
    zi = ids[zone]
    if not len(zi):
        return
    Z = np.array([m.vertices[int(i)][0] for i in zi])
    W0 = []
    for i in zi:
        v = m.vertices[int(i)]
        wt, bs, ws = v[4], v[5], v[6]
        if wt == 0:
            W0.append({bs[0]: 1.0})
        elif wt in (1, 3):
            W0.append({bs[0]: ws[0], bs[1]: 1 - ws[0]})
        else:
            W0.append({b: x for b, x in zip(bs[:4], ws[:4]) if x > 0})
    tree = cKDTree(Z)
    for k, i in enumerate(zi):
        near = tree.query_ball_point(Z[k], BUST_BLEND * 2.5)
        acc = {}
        for j in near:
            g = np.exp(-np.sum((Z[j] - Z[k]) ** 2) / (2 * BUST_BLEND ** 2))
            for b, x in W0[j].items():
                acc[b] = acc.get(b, 0.0) + g * x
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        v = list(m.vertices[int(i)])
        v[4] = 2
        v[5] = [b for b, _ in top] + [0] * (4 - len(top))
        v[6] = [x / tot for _, x in top] + [0.0] * (4 - len(top))
        m.vertices[int(i)] = tuple(v[:8])
    print(f'  paint: weights blended over {len(zi)} points of the bust')


def skin_toned(m, mat, base):
    """Triangles of `mat` drawn in skin tone on its own sheet: a garment that paints
    bare skin into its cutouts. Read per triangle at the corners' UVs."""
    x = next(x for x in m.materials if x['name'] == mat)
    if x['tex'] < 0:
        return None
    img = np.array(Image.open(os.path.join(base, m.textures[x['tex']].replace(chr(92), '/'))).convert('RGB')).astype(float)
    H, W = img.shape[:2]
    UV = np.array([v[2] for v in m.vertices])

    def is_skin(ids):
        px = (UV[ids, 0] % 1 * W).astype(int).clip(0, W - 1)
        py = (UV[ids, 1] % 1 * H).astype(int).clip(0, H - 1)
        c = img[py, px]
        return (c[..., 0] > 165) & (c[..., 0] > c[..., 2] + 18) & (c[..., 1] > 115)
    return is_skin


def hand_share(m):
    """How much each vertex is the hand's (wrist and finger bones)."""
    names = [b['name'] for b in m.bones]
    hand = np.array([bool(re.search(r'手首|指', n)) for n in names])
    out = np.zeros(len(m.vertices))
    for i, v in enumerate(m.vertices):
        ws = v[6][:len(v[5])] if len(v[5]) > 1 else [1.0]
        if v[4] in (1, 3):
            ws = [v[6][0], 1 - v[6][0]]
        out[i] = sum(w for b, w in zip(v[5], ws) if 0 <= b < len(names) and hand[b])
    return out


def paint_arms(path, skins=('skin_arms', 'skin'), under='qipao_dress', share_cut=ARM_PAINT, cutouts=False):
    """A model's bare arms and hands painted black, in place: every triangle of the
    named skin materials that the arm bones move at least `share_cut` goes into a black
    material (`dress_top`), the cut along the shoulder made clean by splitting the
    straddling triangles (`split_along`). The cut sits under the garment's sleeve, so
    it does not show. For a host whose garment stays its own (the qipao)."""
    m = PMX(path)
    W = weights_of(m)
    share = arm_share(m, W)
    F_all = np.array(m.faces).reshape(-1, 3)
    at, blocks = 0, []
    for x in m.materials:
        n = x['fcount'] // 3
        blocks.append(F_all[at:at + n])
        at += n
    names = [x['name'] for x in m.materials]
    painted, kept = [], {}
    for k in skins:
        if k not in names:
            continue
        T = blocks[names.index(k)]
        sh = np.concatenate([share, np.zeros(len(m.vertices) - len(share))])
        neg, pos, _, _ = split_along(m, T, (share_cut - sh) * 10.0, [])
        # the hands stay skin: cut again where the hand bones take over, at the wrist
        hs = hand_share(m)
        hs = np.concatenate([hs, np.zeros(len(m.vertices) - len(hs))])
        neg, hand, _, _ = split_along(m, neg, (hs - 0.5) * 10.0, [])
        pos = np.concatenate([pos, hand])
        painted.append(neg)
        kept[k] = pos
        print(f'  paint: {len(neg)} {k} triangles painted, {len(pos)} left as skin (hands among them)')
    if cutouts and under in names:
        # the garment's own skin-toned panels (bare skin painted into its cutouts, the
        # collar sash) go black with the arms; the printed cloth stays
        is_skin = skin_toned(m, under, os.path.dirname(path))
        if is_skin is not None:
            T = blocks[names.index(under)]
            sk = is_skin(T).all(1)
            painted.append(T[sk])
            kept[under] = T[~sk]
            print(f'  paint: {int(sk.sum())} skin-toned {under} triangles painted')
    paint = np.concatenate(painted)
    proto = next((x for x in m.materials if x['name'] == under), m.materials[0])
    d = dict(proto)
    d.update(name='dress_top', name_en='dress_top', fcount=len(paint) * 3, diffuse=[1.0, 1.0, 1.0, 1.0],
             ambient=[0.5, 0.5, 0.5], specular=[0.0, 0.0, 0.0], shininess=5.0, edge_color=[0.0, 0.0, 0.0, 1.0],
             edge_size=0.6, flag=proto['flag'] | 0x01, sph=-1, sph_mode=0)
    if TEX not in m.textures:
        m.textures.append(TEX)
    d['tex'] = m.textures.index(TEX)
    mats, out = [], []
    for x, T in zip(m.materials, blocks):
        if x['name'] in kept:
            T = kept[x['name']]
            x['fcount'] = len(T) * 3
        mats.append(x)
        out.append(T)
        if x['name'] == under:
            mats.append(d)
            out.append(paint)
    m.materials = mats
    m.faces = np.concatenate(out).ravel().tolist()
    smooth_normals(m, paint)
    tex_path = os.path.join(os.path.dirname(path), TEX.replace(chr(92), '/'))
    os.makedirs(os.path.dirname(tex_path), exist_ok=True)
    img = np.full((256, 64, 3), 25, np.uint8)
    img[:, :, 2] = 26
    Image.fromarray(img).save(tex_path)
    write_pmx(path, m)
    print(f'{path}: {len(m.vertices)} verts, {len(m.faces) // 3} triangles; arms and hands painted')


def smooth_normals(m, T):
    """Normals over triangles T recomputed as one surface: faces averaged at every
    point, welded by position across the pieces it is made of (her skin, the transplanted
    breasts, the cleavage panel). Each kept its own normals, and black paint showed every
    join as a hard line."""
    V = np.array([v[0] for v in m.vertices])
    ids = np.unique(T)
    key = {}
    for i in ids:
        key[int(i)] = tuple(np.round(V[i], 4))
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    # each face's normal turned to agree with its own vertices' old normals
    old = np.array([np.sum([m.vertices[int(i)][1] for i in t], 0) for t in T])
    fn *= np.where((fn * old).sum(1) < 0, -1.0, 1.0)[:, None]
    acc = {}
    for t, n in zip(T, fn):
        for i in t:
            k = key[int(i)]
            acc[k] = acc.get(k, 0) + n
    for i in ids:
        n = acc[key[int(i)]]
        n = n / (np.linalg.norm(n) + 1e-12)
        v = list(m.vertices[int(i)])
        v[1] = n.tolist()
        m.vertices[int(i)] = tuple(v)
    print(f'  paint: normals smoothed over {len(ids)} points')


def row_weights(fi):
    """How much each bone row moves a point at row position fi. 不良夜灰 weights every
    skirt vertex to ONE row (two neighbouring columns, BDEF2): each panel owns its band
    of cloth and the hang shows as cloth. Blended across rows (linear, then a B-spline)
    the mesh averaged its rows and every swing blurred into a soft bulge."""
    if ROW_BLEND == 'nearest':
        return [(int(min(max(round(fi), 0), ROWS - 1)), 1.0)]
    if ROW_BLEND == 'linear':
        # the two nearest rows only (BDEF2 down the column): one row alone was a
        # staircase of bands that tore open between a pinned row and a free one; three
        # rows blurred every swing
        i0 = int(min(max(np.floor(fi), 0), ROWS - 2))
        a = float(np.clip(fi - i0, 0, 1))
        return [(i0, 1 - a), (i0 + 1, a)]
    return _row_weights_blend(fi)


def _row_weights_blend(fi):
    """How much each bone row moves a point at row position fi. Linear between the two
    nearest rows made the cloth a polyline, kinked at every row when the rows swung
    apart: a horizontal fold at each. A quadratic B-spline over three rows bends it
    in a curve instead. The two ends fold back onto the first and last rows."""
    if not SPLINE:
        i0 = min(int(np.floor(fi)), ROWS - 2)
        a = fi - i0
        return [(i0, 1 - a), (i0 + 1, a)]
    k = int(np.floor(fi + 0.5))
    x = fi - k
    out = {}
    for kk, w in ((k - 1, 0.5 * (0.5 - x) ** 2), (k, 0.75 - x * x), (k + 1, 0.5 * (0.5 + x) ** 2)):
        kk = min(max(kk, 0), ROWS - 1)
        out[kk] = out.get(kk, 0) + w
    return list(out.items())


def main(path, settled=None):
    m = PMX(path)
    sl = holefill.slices(m)
    V = np.array([v[0] for v in m.vertices])
    W = weights_of(m)
    share = arm_share(m, W)
    bone = {b['name']: i for i, b in enumerate(m.bones)}

    body_ids = np.unique(np.concatenate([sl[k].ravel() for k in BODY if k in sl]))
    body_T = np.concatenate([sl[k] for k in BODY if k in sl]).reshape(-1, 3)
    # read off the surface, not the vertices: the stockings' rings are 0.35 apart over
    # the hip, and a slice between two rings sees only the narrower points behind them
    # above the armpit the shoulder's muscle belongs to the sleeve, not the bodice: read
    # into the bodice, it stood out past the sleeve's start like a shoulder pad
    hi = (V[body_T][:, :, 1] > SHOULDER_Y).any(1)
    torso_T = body_T[(share[body_T] < np.where(hi, ARM_SPLIT_HI, 0.5)[:, None]).all(1)]
    # the neck, from the head, so the neckline has something to sit on at the back
    face_T = sl['face01']
    neck_T = face_T[(V[face_T][:, :, 1] < 18.9).all(1)]
    Ptorso = surface_points(V, np.concatenate([torso_T, neck_T]))

    # --- the torso and skirt, as one tube
    ys = np.arange(0.5, 18.9, DY)
    grid, R, cz, raw = torso_field(Ptorso, ys)
    global SLOPE
    keep_slope, SLOPE = SLOPE, BUST_SLOPE
    R_bust, _ = drape(R.copy(), ys, raw)      # the bust's surface: a gentler fall under it
    SLOPE = keep_slope
    R, yhip = drape(R, ys, raw)
    caps = leg_colliders(m, fit=lambda a, b, r: fit_inside(a, b, r, grid, ys, R, cz, PANEL_DEPTH + 0.06)) if LEG_CAPS else []
    if PAINT_TOP:
        # from the hip up to the waist the cloth is smoothed down its length, so it does
        # not trace the belly and the seat; never closer to her than its ease
        band = (ys > yhip - 1.0) & (ys < 15.0)
        Rs = gaussian_filter1d(R, HIP_SMOOTH / DY, axis=0, mode='nearest')
        # never inside the body itself: `raw` is a hull smoothed with the slices, and the
        # seat's crest stood 0.14 past it, out through the back of the skirt
        R[band] = np.maximum(Rs[band], np.maximum(raw[band], FIELD['skin'][band]) + EASE)
        # the skirt's top sinks into the painted body: from WAIST_BLEND below the tube's
        # top it eases from the drape down to just under the skin, so the cloth comes out
        # of the paint with no step at the waist. Standing off by its ease, it drew a
        # ridge all the way round
        # ... onto the body's own radius there (the hull bridges the sternum under the
        # bust and the spine; sunk into the ribs it made an upward shelf, a lighter band)
        if not DRAFT_TOP:
            u = np.clip((ys - (TUBE_TOP - WAIST_BLEND)) / WAIST_BLEND, 0, 1)[:, None]
            u = u * u * (3 - 2 * u)
            R = (1 - u) * R + u * (FIELD['skin'] - 0.04)
    neck_from_field(grid, ys, R)
    print(f'  body read in {len(ys)} slices; widest hip at y {yhip:.2f}')
    th = np.linspace(0, 2 * np.pi, NC, endpoint=False)
    y0, y1 = hemline(th), top_line(th)
    nrow = int(np.ceil((y1 - y0).max() / MDY)) + 1
    s = np.linspace(0, 1, nrow)
    Y = y0[None, :] + s[:, None] * (y1 - y0)[None, :]
    TH = np.broadcast_to(th, Y.shape)
    X = lookup(grid, ys, R, cz, Y, TH)

    def axis_of(Pts):
        zc = np.interp(Pts[:, 1], ys, cz)
        return np.stack([np.zeros(len(Pts)), Pts[:, 1], zc], 1)

    F_t, N_t = grid_tube(X, axis_of)
    Xn = N_t.reshape(X.shape)
    hem = fold(X, Xn, 0, *FOLD)
    top = fold(X, Xn, -1, *FOLD)
    Xt = np.concatenate([hem[None], X] + ([] if PAINT_TOP and not DRAFT_TOP else [top[None]]))
    rows_t = Xt.shape[0]
    F_t, N_t = grid_tube(Xt, axis_of)
    St = np.concatenate([[s[0] - 0.004], s] + ([] if PAINT_TOP and not DRAFT_TOP else [[s[-1] + 0.004]]))
    # u runs 0 at the front to 1 at the back and down again: wrapping 1 -> 0 across one
    # column drew a line down her front, the whole sheet sampled in one strip
    u_t = 1 - np.abs(1 - th / np.pi)
    UV_t = np.stack([np.broadcast_to(u_t, Xt.shape[:2]),
                     np.broadcast_to(1 - St[:, None], Xt.shape[:2])], -1).reshape(-1, 2)
    print(f'  bodice and skirt: {rows_t} rows x {NC} columns')

    # --- sleeves
    sleeves = []
    for side in (() if PAINT_TOP else ('左', '右')):
        sign = 1 if side == '左' else -1
        hi = (V[body_T][:, :, 1] > SHOULDER_Y).any(1)
        arm_T = body_T[(share[body_T] >= np.where(hi, ARM_SPLIT_HI, 0.5)[:, None]).all(1)
                       & (V[body_T][:, :, 0] * sign > 0.3).all(1)]
        Xs, ss = sleeve(m, side, surface_points(V, arm_T))
        axis = arm_axis(m, side)

        def inside(Pts, axis=axis):
            sp, _ = along(axis, Pts)
            return np.array([frame_at(axis, q)[0] for q in sp])

        F_s, N_s = grid_tube(Xs, inside)
        Ns = N_s.reshape(Xs.shape)
        cuff = fold(Xs, Ns, -1, *FOLD)
        Xs = np.concatenate([Xs, cuff[None]])
        sleeves.append((Xs, inside, axis, ss))
        print(f'  {side} sleeve: {Xs.shape[0]} rings, shoulder to wrist {ss[-1]:.2f}')

    # --- assemble
    parts = [(Xt, axis_of, UV_t)]
    if PAINT_TOP and BELT:
        # a band of cloth round the ribs, on the bust's drafted surface: the breasts are
        # sewn to her body only at the front, and round the sides and back the seam opened
        # when she moved. Its edges sink into the paint, so it shows as no edge at all
        lo, hi = BELT
        yb = np.arange(lo, hi + 1e-9, MDY / 2)
        rb = []
        for y in yb:
            i = np.clip((y - ys[0]) / DY, 0, len(ys) - 1.001)
            i0 = int(i)
            a = i - i0
            Rb = (1 - a) * R_bust[i0] + a * R_bust[i0 + 1] + 0.004
            Rr = (1 - a) * raw[i0] + a * raw[i0 + 1] - 0.06
            e = min((y - lo) / BELT_SINK, (hi - y) / BELT_SINK, 1.0)
            e = max(e, 0.0)
            e = e * e * (3 - 2 * e)
            rb.append(e * Rb + (1 - e) * Rr)
        rb = np.array(rb)                                # (rows, NT) on the field's grid
        # the field is read off slices of the body, a little noisy where it turns in under
        # the bust: smoothed once more here, both ways
        rb = gaussian_filter(rb, (BELT_SMOOTH / (MDY / 2), 3.0), mode=('nearest', 'wrap'))
        thb = np.linspace(0, 2 * np.pi, NC, endpoint=False)
        Xb = np.zeros((len(yb), NC, 3))
        for k, y in enumerate(yb):
            r = np.interp(thb, np.concatenate([grid, [2 * np.pi]]), np.concatenate([rb[k], rb[k, :1]]))
            c = np.interp(y, ys, cz)
            d = theta_dir(thb)
            Xb[k] = np.stack([r * d[:, 0], np.full(NC, y), c + r * d[:, 1]], 1)
        u_b = 1 - np.abs(1 - thb / np.pi)
        UV_b = np.stack([np.broadcast_to(u_b, Xb.shape[:2]),
                         np.broadcast_to(np.linspace(0.3, 0.4, len(yb))[:, None], Xb.shape[:2])], -1).reshape(-1, 2)
        parts.append((Xb, axis_of, UV_b))
        print(f'  belt: {len(yb)} rows round the ribs, {lo} to {hi}')
    for Xs, inside, _, _ in sleeves:
        r, c = Xs.shape[:2]
        uv = np.stack([np.broadcast_to(1 - np.abs(1 - 2 * np.arange(c) / c), (r, c)),
                       np.broadcast_to(np.linspace(0, 1, r)[:, None], (r, c))], -1).reshape(-1, 2)
        parts.append((Xs, inside, uv))
    P_all, F_all, N_all, UV_all, at = [], [], [], [], 0
    spans = []
    for Xp, hint, uv in parts:
        F, N = grid_tube(Xp, hint)
        flat = Xp.reshape(-1, 3)
        P_all.append(flat)
        N_all.append(N)
        UV_all.append(uv)
        F_all += [(a + at, b + at, c + at) for a, b, c in F]
        spans.append((at, Xp.shape))
        at += len(flat)
    P = np.concatenate(P_all)
    N = np.concatenate(N_all)
    UV = np.concatenate(UV_all)
    F = np.array(F_all)

    # match the host's winding: its stored normals against its triangles' cross products
    T0 = sl['skin'][:200].reshape(-1, 3) if sl['skin'].ndim == 1 else sl['skin'][:200]
    Nh = np.array([m.vertices[int(t[0])][1] for t in T0])
    cr = np.cross(V[T0[:, 1]] - V[T0[:, 0]], V[T0[:, 2]] - V[T0[:, 0]])
    if (np.sum(cr * Nh, 1) < 0).mean() > 0.5:
        F = F[:, [0, 2, 1]]

    # --- clearance: where the skin still stands at or through the cloth -- the seam
    # between bodice and sleeve at the front of the shoulder -- the cloth near it is
    # lifted off, blurred so nothing creases. Points sunk well in (the sleeve's start,
    # set into the bodice) are left where they are.
    if not PAINT_TOP:
        P = clear_skin(V, body_T, P, F)
    else:
        # the whole tube, against the body mesh itself: the radius field is read off
        # slices and misses a narrow crest (the seat's, at the spine), and the skin stood
        # 0.15 through the back of the skirt in every frame
        P = clear_skin(V, body_T, P, F, offset=EASE, deep=0.6, rounds=6, above=HEM_BACK - 0.5)

    # --- weights: the skin's, for bodice and sleeves
    body_mesh = Mesh(V, body_T)
    WT, dist = transfer_weights(body_mesh, W, P, k=24)
    print(f'  weights from the skin: median {np.median(dist):.3f} off it, max {dist.max():.3f}')
    # hip to knee the skirt is worn like close trousers: a thigh cannot leave it, as it
    # left through the waistband of a skirt that hung from the hips. Cloth between the
    # legs takes both, so it stretches across a stride instead of tearing at the middle.
    nskirt = spans[0][0] + spans[0][1][0] * spans[0][1][1]
    low = np.where((np.arange(len(P)) < nskirt) & (P[:, 1] < LEGS_TOP + 0.6))[0]
    WT = leg_blend(V, W, body_ids, P, low, WT)
    # the skirt's upper part follows the thighs a little, as MMD skirts are weighted:
    # pure physics let a stride's thigh through the front before the panels moved
    upper = np.where((np.arange(len(P)) < nskirt) & (P[:, 1] < SKIRT_TOP + 0.6) & (P[:, 1] > LEG_MIX_END))[0]
    LW = leg_blend(V, W, body_ids, P, upper, [{}] * len(P), top=1e9)

    # --- the skirt grid
    t0, shape_t = spans[0]
    rows_t, cols_t = shape_t[:2]
    th_n = np.linspace(0, 2 * np.pi, COLS, endpoint=False)
    yh, yt = hemline(th_n), top_line(th_n)
    s_top = (SKIRT_TOP - yh) / (yt - yh)
    s_row = np.stack([np.linspace(st, 0.0, ROWS) for st in s_top], 1)      # (ROWS, COLS)
    Yn = yh[None] + s_row * (yt - yh)[None]
    Nodes = lookup(grid, ys, R, cz, Yn, np.broadcast_to(th_n, Yn.shape))
    root = bone['下半身']
    first = len(m.bones)
    names = {}
    for i in range(ROWS):
        for j in range(COLS):
            k = len(m.bones)
            names[(i, j)] = k
            child = Nodes[i + 1, j] if i + 1 < ROWS else Nodes[i, j] + (Nodes[i, j] - Nodes[i - 1, j]) * 0.5
            m.bones.append(dict(name=f'dress_{i}_{j}', name_en=f'dress_{i}_{j}', pos=Nodes[i, j].tolist(),
                                parent=root if i == 0 else names[(i - 1, j)], layer=0, flag=0x001A,
                                tail_offset=(child - Nodes[i, j]).tolist()))
    m.frames.append(dict(name='dress', name_en='dress', special=0,
                         items=[(0, k) for k in range(first, len(m.bones))]))

    # skirt vertices: bilinear in (s, angle) over the grid, blended into the skin's
    # weights over the top row
    Wout = []
    blend = 0.5
    St_all = np.concatenate([[s[0] - 0.004], s] + ([] if PAINT_TOP and not DRAFT_TOP else [[s[-1] + 0.004]]))
    for idx in range(len(P)):
        w = WT[idx]
        if idx < t0 + rows_t * cols_t:
            r_, c_ = divmod(idx - t0, cols_t)
            sv = St_all[r_]
            thv = th[c_]
            fj = thv / (2 * np.pi) * COLS
            j0 = int(np.floor(fj)) % COLS
            j1 = (j0 + 1) % COLS
            b = fj - np.floor(fj)
            col_s = (1 - b) * s_row[:, j0] + b * s_row[:, j1]      # row s-values at this angle
            if sv <= col_s[0] + blend * (col_s[0] - col_s[1]):
                fi = np.interp(sv, col_s[::-1], np.arange(ROWS)[::-1])
                g = {}
                for (ii, aa) in row_weights(fi):
                    for (jj, bb) in ((j0, 1 - b), (j1, b)):
                        if aa * bb > 1e-4:
                            g[names[(ii, jj)]] = g.get(names[(ii, jj)], 0) + aa * bb
                if sv > col_s[0]:
                    u = (sv - col_s[0]) / (blend * (col_s[0] - col_s[1]))
                    g = {k: v * (1 - u) for k, v in g.items()}
                    for k, v in w.items():
                        g[k] = g.get(k, 0) + v * u
                u_ = float(np.clip((P[idx, 1] - LEG_MIX_END) / (SKIRT_TOP - LEG_MIX_END), 0, 1))
                k = LEG_MIX * u_ * u_ * (3 - 2 * u_)      # eased in: a ramp's end creased the cloth
                if k > 0 and LW[idx]:
                    g = {b_: v_ * (1 - k) for b_, v_ in g.items()}
                    for b_, v_ in LW[idx].items():
                        g[b_] = g.get(b_, 0) + v_ * k
                w = g
        Wout.append(w)

    if settled:
        bake(settled, names, Nodes, Wout, P, N, m, ROWS)
        # the settled drape sags in at the seat, under the body's crest: the baked cloth
        # is cleared off the body again, and the skirt's nodes (its rest for the physics)
        # carried out by the same lift, so the rest shape the engine holds covers her
        P0 = P.copy()
        P = clear_skin(V, body_T, P, F, offset=EASE, deep=0.6, rounds=6, above=HEM_BACK - 0.5)
        lift = P - P0
        moved_n = 0
        tree_ = cKDTree(P0[:t0 + rows_t * cols_t])
        for (i, j), k in names.items():
            near_ = tree_.query_ball_point(Nodes[i, j], 0.45)
            if near_:
                dl = lift[near_].mean(0)
                if np.linalg.norm(dl) > 1e-4:
                    Nodes[i, j] = Nodes[i, j] + dl
                    m.bones[k]['pos'] = Nodes[i, j].tolist()
                    moved_n += 1
        for (i, j), k in names.items():
            child = Nodes[i + 1, j] if i + 1 < ROWS else Nodes[i, j] + (Nodes[i, j] - Nodes[i - 1, j]) * 0.5
            m.bones[k]['tail_offset'] = (child - Nodes[i, j]).tolist()
        print(f'  baked drape cleared off the body; {moved_n} skirt nodes carried with it')

    # --- bodies and joints: 不良夜灰's own, carried onto this grid
    centre = lambda p: np.array([0.0, p[1], np.interp(p[1], ys, cz)])
    nb, nj = transplant_rig(m, Nodes, names, root, centre, caps)
    print(f'  skirt rig: from 不良夜灰, {ROWS} of its 17 rows -- {ROWS * COLS} bones, {nb} bodies, {nj} joints')

    # --- the seam between bodice and sleeves, made seamless to the eye. They are two
    # tubes, one sunk into the other; where they cross the normals jumped from one
    # surface's to the other's, and the sleeve's outline drew a dark line from the
    # neck down to the armpit. Near the crossing each side's normal is blended toward
    # the other's, and the sleeve's outline fades out.
    edge = seam_blend(P, N, F, spans)
    if PAINT_TOP and not DRAFT_TOP:
        # where the skirt comes out of the paint it takes the body's normals, so the two
        # shade as one surface, and its outline fades out there
        near = np.where(P[:, 1] > TUBE_TOP - WAIST_BLEND)[0]
        bm = Mesh(V, body_T)
        _, tri, bary = bm.closest(P[near])
        f = body_T[tri]
        nb = (np.array([m.vertices[int(i)][1] for i in f.ravel()]).reshape(-1, 3, 3) * bary[:, :, None]).sum(1)
        nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
        nb = np.where((nb * N[near]).sum(1, keepdims=True) < 0, -nb, nb)
        u = np.clip((P[near, 1] - (TUBE_TOP - WAIST_BLEND)) / WAIST_BLEND, 0, 1)
        u = (u * u * (3 - 2 * u))[:, None]
        n = (1 - u) * N[near] + u * nb
        N[near] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        edge[near] = 1 - u[:, 0]

    # --- vertices
    base = len(m.vertices)
    for idx in range(len(P)):
        w = sorted(Wout[idx].items(), key=lambda kv: -kv[1])[:4]
        tot = sum(v for _, v in w) or 1.0
        bs = [b for b, _ in w] + [0] * (4 - len(w))
        ws = [v / tot for _, v in w] + [0.0] * (4 - len(w))
        if len(w) == 1:
            m.vertices.append((P[idx].tolist(), N[idx].tolist(), UV[idx].tolist(), [], 0, [bs[0]], [1.0], float(edge[idx])))
        else:
            m.vertices.append((P[idx].tolist(), N[idx].tolist(), UV[idx].tolist(), [], 2, bs, ws, float(edge[idx])))
    # --- the bodice wherever a sleeve covers it, cut away: the shoulder is the
    # sleeve's, which moves with the arm. Left in, the bodice's shoulder stood still
    # while the arm came down and showed through the sleeve.
    tor_end = spans[0][0] + spans[0][1][0] * spans[0][1][1]
    cen = P[F].mean(1)
    drop = np.zeros(len(F), bool)
    for Xs, _, axis, ss_ in sleeves:
        nr = len(ss_)
        rad = np.array([np.linalg.norm(Xs[i] - frame_at(axis, ss_[i])[0], axis=1).mean() for i in range(nr)])
        sc, dc = along(axis, cen)
        r_at = np.interp(sc, ss_, rad)
        drop |= (F < tor_end).all(1) & (sc > 0.4) & (sc < ss_[-1] - 0.1) & (dc < r_at - 0.02)
    F = F[~drop]
    print(f'  bodice under the sleeves: {int(drop.sum())} triangles cut away')
    newF = F + base

    # --- skin the dress covers, gone: every skin point inside the dress, measured
    # against the dress itself, except a strip along the neckline and the cuffs. A rule
    # by height and arm length left shoulder skin just under the neckline that came
    # through the cloth when the arm moved.
    dress_mesh = Mesh(P, F)
    tor_rows, tor_cols = spans[0][1][:2]
    edge = [spans[0][0] + r * tor_cols + c for r in (tor_rows - 1, tor_rows - 2) for c in range(tor_cols)]
    for at_, shp in spans[1:]:
        rr, cc = shp[:2]
        edge += [at_ + r * cc + c for r in (rr - 1, rr - 2) for c in range(cc)]
    edge_tree = cKDTree(P[edge])
    covered = np.zeros(len(V), bool)
    ids = np.unique(np.concatenate([sl[k].ravel() for k in ('skin', 'skin_hands', 'bust_skin', 'underwear') if k in sl]))
    d_, t_, b_ = dress_mesh.closest(V[ids])
    q_ = F[t_]
    n_ = (N[q_] * b_[:, :, None]).sum(1)
    foot_ = (P[q_] * b_[:, :, None]).sum(1)
    # inside, or so near outside that it is in a fold the cloth spans (the armpit)
    # -- the allowance only at the armpit: by the neck it took skin that showed above
    # the neckline, and the neck's base came out in ragged holes
    sg_ = np.sum((V[ids] - foot_) * n_, 1)
    inside_ = sg_ < np.where(V[ids, 1] < SHOULDER_Y, 0.10, -0.005)
    far_ = edge_tree.query(V[ids])[0] > 0.3
    # and nothing above the neckline at its own angle: just inside the neck opening the
    # nearest cloth is the turned edge, and skin there read as under it
    Q_ = V[ids]
    th_q = np.arctan2(Q_[:, 0], -(Q_[:, 2] - np.interp(Q_[:, 1], ys, cz))) % (2 * np.pi)
    far_ &= Q_[:, 1] < neckline(th_q) - 0.15
    if PAINT_TOP:
        # the paint is the dress up there: only what the cloth covers goes, and never
        # an arm's (a raised arm would open a hole). Where the tube sinks into the paint
        # the signed distance decides, point by point: kept whole there, the two
        # surfaces overlapped and drew a lighter band under the bust
        far_ &= (Q_[:, 1] < TUBE_TOP) & (share[ids] < (0.3 if not DRAFT_TOP else 0.5))
    covered[ids[inside_ & far_]] = True
    # the stockings' waist and seat, under the bodice and the skirt's top -- seen only
    # from under the skirt, where the lining shows instead -- go too: a bend at the hip
    # or a step back pushed them through the cloth
    if 'stockings' in sl:
        sid = np.unique(sl['stockings'].ravel())
        sid = sid[V[sid, 1] > SEAT_HIDE]
        d2, t2, b2 = dress_mesh.closest(V[sid])
        q2 = F[t2]
        sg2 = np.sum((V[sid] - (P[q2] * b2[:, :, None]).sum(1)) * (N[q2] * b2[:, :, None]).sum(1), 1)
        covered[sid[sg2 < 0.10]] = True
        if PAINT_TOP:
            # the pantyhose's waistband rose above the skirt's cloth onto the paint
            covered[sid[V[sid, 1] > TUBE_TOP - 0.6]] = True
        # the pantyhose round her hips and the tops of her thighs, always under the skirt,
        # came through its top in pale patches whenever she moved
        covered[sid[V[sid, 1] > HOSE_HIDE]] = True
    F_all_old = np.array(m.faces).reshape(-1, 3)
    out_faces, at = [], 0
    after = 'stockings' if any(x['name'] == 'stockings' for x in m.materials) else 'skin'
    mats = []
    for x in m.materials:
        n = x['fcount'] // 3
        T = F_all_old[at:at + n]
        at += n
        if x['name'] in ('skin', 'skin_hands', 'bust_skin', 'underwear', 'stockings'):
            gone = covered[T].all(1)
            if x['name'] == 'stockings':
                # any corner above HOSE_HIDE: a triangle straddling it came through the
                # skirt at the hip as a jagged grey patch
                gone |= (V[T][:, :, 1] > HOSE_HIDE).any(1)
            print(f'  skin: {int(gone.sum())} of {len(T)} triangles under the dress removed')
            T = T[~gone]
        x['fcount'] = len(T) * 3
        out_faces.append(T)
        mats.append(x)
        if x['name'] == after:
            proto = next((y for y in m.materials if y['name'] in ('shoes_cloth', 'shoes')), m.materials[0])
            d = dict(proto)
            d.update(name=MAT, name_en=MAT, flag=proto['flag'] | 0x01, fcount=len(newF) * 3,
                     diffuse=[1.0, 1.0, 1.0, 1.0], ambient=[0.5, 0.5, 0.5], specular=[0.0, 0.0, 0.0],
                     shininess=5.0, edge_color=[0.0, 0.0, 0.0, 1.0], edge_size=0.6,
                     sph=-1, sph_mode=0)       # the shoes' additive sphere map glinted on the cloth as a lighter band
            if TEX not in m.textures:
                m.textures.append(TEX)
            d['tex'] = m.textures.index(TEX)
            mats.append(d)
            out_faces.append(newF)
    m.materials = mats
    m.faces = np.concatenate(out_faces).ravel().tolist()
    if PAINT_TOP:
        paint_top(m, ys, cz, share, (grid, R_bust))

    # --- the sheet: a soft black, a little lighter toward the top so the toon ramp has
    # something to read
    tex_path = os.path.join(os.path.dirname(path), TEX.replace('\\', '/'))
    g = np.linspace(0, 1, 256)[:, None]
    img = np.clip(25 + 0 * g, 0, 255)      # one flat colour: the paint reads it through the skin's UVs
    rgb = np.stack([img, img, img * 1.06], -1).repeat(64, 1).astype(np.uint8)
    Image.fromarray(rgb).save(tex_path)

    write_pmx(path, m)
    print(f'{path}: {len(m.vertices)} verts, {len(m.faces) // 3} triangles, {len(m.bones)} bones, '
          f'{len(m.rigids)} rigid bodies, {len(m.joints)} joints')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
