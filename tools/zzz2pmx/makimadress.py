# -*- coding: utf-8 -*-
"""Makima in her long black dress, on 塞勒涅's bare body.

    python3 tools/zzz2pmx/makimadress.py            # -> public/models/makima-dress/
    python3 tools/zzz2pmx/makimadress.py --swap     # the body and head only
    python3 tools/zzz2pmx/makimadress.py --dress    # the dress again, on that swap

Two stages:

1. **The swap.** The host is the whole, closed, bare 塞勒涅 that `bare.py` builds
   (its `_work` stage, before reze's head goes on, copied to `public/models/selene-bare`):
   her own breasts on her own breast chain, 海滩漫步's forearms, every costume hole
   filled and checked. Makima's head as published (`public/models/makima/makima.pmx`)
   goes on it by `headswap`. Nothing is stitched here; the one small hole bare.py
   leaves at a shoulder is fanned shut.
2. **The dress** (`dressgen.py`): from the neckline to the wrists her skin is painted
   black; from under the bust a drafted cloth tube falls to a mid-calf hem, its skirt on
   不良夜灰's rig. Built twice: once drafted, let hang in the engine reze.design runs
   (`settle.mjs`), and again on the drape it settled into.

Reads the host and the head and never writes them.
"""
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headswap
import holefill
from pmx import PMX
from pmxw import write_pmx

M = 'public/models/'
HOST = M + 'selene-bare/reze-bare.pmx'          # bare.py's _work stage, copied out
HEAD = M + 'makima/makima.pmx'
OUT = M + 'makima-dress'
PREP = M + '_makima_dress_host'
TAKE = ['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情', 'hair_front', 'hair_braid']
# the engine the dress is settled in: reze-engine's own build beside this repo when it
# is there (what reze.design runs), else the studio's installed one
ENGINE = os.path.abspath(os.path.join('..', 'reze-engine', 'engine'))


def close_small_holes(m, mats=('skin', 'skin_hands'), most=8, ylo=3.0):
    """Rims of a few vertices above the ankles fanned shut (the neck's top, under the
    face, excepted): bare.py leaves one at a shoulder, and four at the wrists where the
    source arms wore cuffs -- a gap at the sleeve's end once the arm is painted."""
    sl = holefill.slices(m)
    T = np.concatenate([sl[k] for k in mats if k in sl]).reshape(-1, 3)
    V = np.array([v[0] for v in m.vertices])
    N = np.array([v[1] for v in m.vertices])
    fans = []
    for L in holefill.boundary_loops(V, T):
        P = V[L]
        if len(L) > most or P[:, 1].mean() < ylo or np.abs(P[:, 0]).max() > 8.5 or P[:, 1].min() > 18.5:
            continue
        L = [int(i) for i in L]
        f = [(L[0], L[k], L[k + 1]) for k in range(1, len(L) - 1)]
        if np.cross(V[L[1]] - V[L[0]], V[L[2]] - V[L[0]]) @ N[L].mean(0) < 0:
            f = [(a, c, b) for a, b, c in f]
        fans += f
    if not fans:
        return
    F = np.array(m.faces).reshape(-1, 3)
    out, at = [], 0
    for x in m.materials:
        n = x['fcount'] // 3
        blk = F[at:at + n]
        at += n
        if x['name'] == mats[0]:
            blk = np.concatenate([blk, np.array(fans, int)])
            x['fcount'] = len(blk) * 3
        out.append(blk)
    m.faces = np.concatenate(out).ravel().tolist()
    print(f'  {len(fans)} triangles close the small holes left in her skin')


def prep():
    """The host in a folder of its own beside its textures, its small holes shut."""
    shutil.rmtree(PREP, ignore_errors=True)
    shutil.copytree(os.path.join(os.path.dirname(HOST), 'textures'), os.path.join(PREP, 'textures'))
    m = PMX(HOST)
    close_small_holes(m)
    path = os.path.join(PREP, 'host.pmx')
    write_pmx(path, m)
    return path


def swap():
    host = prep()
    m = PMX(host)
    drop = [x['name'] for x in m.materials if headswap.HEAD.search(x['name']) or x['name'] in ('头发', 'hair')]
    headswap.main(host, OUT, drop=drop, rename={}, head=HEAD, take=TAKE)
    shutil.rmtree(PREP, ignore_errors=True)


def main(do_swap=True):
    """Swap, then the dress twice: once drafted, let hang in the engine (`settle.mjs`),
    and again on the drape it settled into."""
    import dressgen
    if do_swap:
        swap()
    path = os.path.join(OUT, 'makima-dress.pmx')
    bare = path + '.bare'
    shutil.copyfile(path, bare)
    dressgen.main(path)
    settled = path + '.settled.json'
    env = dict(os.environ)
    register = './lib/__tests__/register.mjs'
    if os.path.isdir(os.path.join(ENGINE, 'dist')):
        env['REZE_ENGINE_DIST'] = os.path.join(ENGINE, 'dist')
        register = 'file:///' + os.path.join(ENGINE, 'tests', 'register.mjs').replace(os.sep, '/')
    subprocess.run(['node', '--import', register, 'tools/zzz2pmx/settle.mjs', path, settled], check=True, env=env)
    shutil.copyfile(bare, path)
    dressgen.main(path, settled)
    os.remove(bare)
    os.remove(settled)


if __name__ == '__main__':
    if sys.argv[1:] == ['--swap']:
        swap()
    elif sys.argv[1:] == ['--dress']:
        main(do_swap=False)          # on the swap already in OUT
    else:
        main()
