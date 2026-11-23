# -*- coding: utf-8 -*-
"""Makima in 好柿花生 as it ships: a test of its long skirt on real legs.

    python3 tools/zzz2pmx/makimahaoshi.py           # -> public/models/makima-haoshi/

好柿花生 (衣装模型制作：斜斜) is an outfit with its own hands and legs and no head, built
to 洛天依 V4 / TAD proportions (首 at 17.1). It is brought to the 塞勒涅 body's
ankle, hip and neck heights (`swaps.ratio_scale`), and Makima's head as published is
seated on its neck. Its skirt, its rig and its leg and hand meshes are untouched, so
its physics can be compared with makima-dress's over legs that are actually there.

Its terms allow adapting it to a character; its maker is credited as above.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headswap
import swaps

M = 'public/models/'
HOST = M + 'haoshi/好柿花生（TAD比例）.pmx'
HEAD = M + 'makima/makima.pmx'
OUT = M + 'makima-haoshi'
TO = M + 'selene-bare/reze-bare.pmx'
TAKE = ['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情', 'hair_front', 'hair_braid']
RENAME = {'手': 'skin_hands', '腿': 'skin_legs', '红裙子': '红裙子_cloth', '上衣': '上衣_cloth',
          '衣服': '衣服_cloth', '袖子': '袖子_cloth', '安全裤': '安全裤_cloth', '鞋子': '鞋子_cloth',
          '吊饰': '吊饰_metal', '脚环': '脚环_metal'}


def neck(path):
    """The 塞勒涅 body's neck between the outfit's collar and the head: her skin from
    the collar's height up to the head, inside the neck's own reach, its weights by
    bone name (the frames agree after the scale)."""
    import numpy as np
    import holefill
    from pmx import PMX
    from pmxw import write_pmx
    from surface import Mesh
    m = PMX(path)
    d = PMX(TO)
    sl = holefill.slices(m)
    V = np.array([v[0] for v in m.vertices])
    cloth = np.concatenate([sl[k] for k in sl if k.endswith('_cloth')]).reshape(-1, 3)
    nk = np.array(next(b['pos'] for b in d.bones if b['name'] == '首'))
    top = V[np.unique(cloth)]
    top = top[np.hypot(top[:, 0], top[:, 2] - nk[2]) < 1.2][:, 1].max()
    dsl = holefill.slices(d)
    DV = np.array([v[0] for v in d.vertices])
    S = dsl['skin']
    c = DV[S].mean(1)
    sel = S[(c[:, 1] > top - 0.35) & (np.hypot(c[:, 0], c[:, 2] - nk[2]) < 1.0) & (c[:, 1] < 19.3)]
    took, sewn = holefill.transplant(m, d, Mesh(DV, sel), {'skin': sel}, ['上衣_cloth'], limit=0.0)
    proto = next(x for x in d.materials if x['name'] == 'skin')
    new = dict(proto)
    new['name'] = new['name_en'] = 'skin_neck'
    tex = d.textures[proto['tex']]
    dst = 'neck_' + os.path.basename(tex.replace(chr(92), '/'))
    import shutil
    shutil.copyfile(os.path.join(os.path.dirname(TO), tex.replace(chr(92), '/')), os.path.join(os.path.dirname(path), 'textures', dst))
    rel = 'textures' + chr(92) + dst
    m.textures.append(rel)
    new['tex'] = len(m.textures) - 1
    new['fcount'] = len(took['skin']) * 3
    m.materials.append(new)
    m.faces = list(m.faces) + np.array(took['skin']).ravel().tolist()
    write_pmx(path, m)
    print(f'  neck: {len(took["skin"])} triangles of the 塞勒涅 neck from y {top - 0.35:.2f}')


def main():
    from pmx import PMX
    # no neck of its own to seat the head on: seat it where it sits on the 塞勒涅 body
    # (the 塞勒涅 body is closed at the neck, so its face as makima-dress wears it is the
    # target: the seat puts the head's face at ring + SEAT)
    import numpy as np
    import holefill
    dm = PMX(M + 'makima-dress/makima-dress.pmx')
    face = np.array([v[0] for v in dm.vertices])[np.unique(holefill.tris_of(dm, ['face01']))].mean(0)
    ring = face - headswap.SEAT
    headswap.neck_opening = lambda m: ring
    headswap.main(HOST, OUT, drop=[], rename=RENAME, head=HEAD, take=TAKE,
                  scale=lambda m: swaps.ratio_scale(m, to=TO), seated=True)
    neck(os.path.join(OUT, 'makima-haoshi.pmx'))


if __name__ == '__main__':
    main()
