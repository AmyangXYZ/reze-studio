"""The bow knot and its two hanging strands (thin cords ending in beads) down the
centre of the qipao's back, below the waist: loose shells inside `qipao_dress`,
not joined to the cloth, so they come off whole without opening a hole. The
small caps on the bead ends are drawn by the accessory material (`衣饰`); the CLI
takes those too.

    python tools/zzz2pmx/qipaotrim.py <in.pmx> <out.pmx>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

QIPAO = 'qipao_dress'
CAPS = '衣饰'      # the accessory material drawing the bead caps


def back_strands(V, T, verbose=True):
    """Bool per triangle of T: True where it belongs to the back bow / strands.

    A shell is taken when it is a small loose piece (under a quarter of the
    largest shell, which is the cloth and is never taken), wholly behind the
    back (+z, every vertex z > 0.7), on the centre line (|centre x| < 0.5,
    narrower than 1 unit), and hangs at or below the waist (centre y 9..15)."""
    import roundring
    V = np.asarray(V, float)
    T = np.asarray(T)
    sh = [np.fromiter((int(i) for i in vs), int) for vs in roundring.shells(V, T).values()]
    big = max(len(vs) for vs in sh)
    drop = np.zeros(len(V), bool)
    for vs in sorted(sh, key=len, reverse=True):
        P = V[vs]
        c, lo, hi = P.mean(0), P.min(0), P.max(0)
        take = (len(vs) < 0.25 * big and lo[2] > 0.7 and abs(c[0]) < 0.5
                and hi[0] - lo[0] < 1.0 and 9.0 < c[1] < 15.0)
        if verbose:
            print(f'  {"TAKE" if take else "keep"} {len(vs):5d} v  c=({c[0]:5.2f},{c[1]:5.2f},{c[2]:5.2f})'
                  f'  x[{lo[0]:5.2f},{hi[0]:5.2f}] y[{lo[1]:5.2f},{hi[1]:5.2f}] z[{lo[2]:5.2f},{hi[2]:5.2f}]')
        if take:
            drop[vs] = True
    return drop[T].all(1)


def bead_caps(V, T, strand_verts, verbose=True):
    """Bool per triangle of T (another material, e.g. `衣饰`): the little caps
    sitting on the strands' bead ends, which are drawn by the accessory material,
    not the qipao. A shell is taken when it is small (<100 vertices), every vertex
    lies within 0.4 of a strand vertex, and it sits at the strands' lower end
    (centre y within 1 unit of their lowest point) -- which keeps the jewel at the
    waist above the knot."""
    import roundring
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    T = np.asarray(T)
    S = V[np.asarray(strand_verts, int)]
    if len(T) == 0 or len(S) == 0:
        return np.zeros(len(T), bool)
    kd, bottom = cKDTree(S), S[:, 1].min()
    drop = np.zeros(len(V), bool)
    for vs in roundring.shells(V, T).values():
        vs = np.fromiter((int(i) for i in vs), int)
        P = V[vs]
        if len(vs) < 100 and kd.query(P)[0].max() < 0.4 and P[:, 1].mean() < bottom + 1.0:
            lo, hi = P.min(0), P.max(0)
            if verbose:
                print(f'  TAKE cap {len(vs):3d} v  x[{lo[0]:5.2f},{hi[0]:5.2f}] y[{lo[1]:5.2f},{hi[1]:5.2f}] z[{lo[2]:5.2f},{hi[2]:5.2f}]')
            drop[vs] = True
    return drop[T].all(1)


def main(src, dst):
    import holefill
    from pmx import PMX
    from pmxw import write_pmx
    m = PMX(src)
    V = np.array([v[0] for v in m.vertices])
    sl = holefill.slices(m)
    T = sl[QIPAO]
    gone = {QIPAO: back_strands(V, T)}
    strand_verts = np.unique(T[gone[QIPAO]])
    if CAPS in sl:
        gone[CAPS] = bead_caps(V, sl[CAPS], strand_verts)
    for k, g in gone.items():
        print(f'  {k}: {int(g.sum())} of {len(g)} triangles off')
    F = np.array(m.faces).reshape(-1, 3)
    out, at = [], 0
    for x in m.materials:
        n = x['fcount'] // 3
        blk = F[at:at + n]
        at += n
        if x['name'] in gone and len(blk) == len(gone[x['name']]):
            blk = blk[~gone[x['name']]]
            x['fcount'] = len(blk) * 3
        out.append(blk)
    m.faces = np.concatenate(out).ravel().tolist()
    write_pmx(dst, m)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    main(sys.argv[1], sys.argv[2])
