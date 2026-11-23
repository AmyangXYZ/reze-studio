# -*- coding: utf-8 -*-
"""Every 深空之眼 host reze's head goes on, in one place, so they all rebuild
together when the graft changes.

    python3 tools/zzz2pmx/swaps.py [name ...]

Reze's head goes on at its own size (headgraft --scale 1); only where it sits is read
off the host's face. The host folders for all but 芭丝特 were removed on 2026-09-15,
so those entries stand as the record of how each model was made; `headsize.py` is
what brings an already published model's head to x1.0.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headswap

M = 'public/models/'


def neck_scale(m, neck=18.524, ramp=(1.4, 4.0), centre_z=0.0):
    """A smaller figure brought to 塞勒涅's neck height with its feet kept."""
    import pmxscale
    y0 = next(b['pos'][1] for b in m.bones if b['name'] == '首')
    ya, yb = ramp
    body = (neck - ya - (yb - ya) / 2) / ((yb - ya) / 2 + (y0 - yb))
    pmxscale.profile(m, 1.0, body, ramp, centre_z)
    print(f'  host: feet kept, body above the shin x{body:.4f}, neck {y0:.2f} -> {neck:.2f}, centred from z {centre_z}')


def ratio_scale(m, to=M + 'reze-maid/reze-maid.pmx', centre_z=0.0):
    """A figure of other proportions brought to another's: widths by the shoulder-to-
    neck scale, heights remapped so the ankle keeps that scale and the hip and neck
    land on the target's."""
    from pmx import PMX
    import pmxscale
    hb = {b['name']: b['pos'] for b in m.bones}
    tb = {b['name']: b['pos'] for b in PMX(to).bones}
    k = tb['首'][1] / hb['首'][1]
    ankle = hb['左足首'][1]
    pts = [(0.0, 0.0), (ankle, ankle * k), (hb['左足'][1], tb['左足'][1]), (hb['首'][1], tb['首'][1])]
    Y = pmxscale.knots(m, k, pts, centre_z)
    print(f'  host: widths x{k:.4f}; ankle, hip, neck {", ".join(f"{a:.2f}->{Y(a):.2f}" for a, _ in pts[1:])}')


def makima_head():
    """Makima's head, built fresh by hairmix into a folder of its own for the swap to
    read; her own folder cleared, since the swap does not."""
    import shutil
    import hairmix
    shutil.rmtree(M + 'makima', ignore_errors=True)
    hairmix.main('makima', M + '_makima_head')


def _sample(m, mat, a):
    """The sheet `a` (H x W x 4) under material `mat`'s vertices."""
    import numpy as np
    import holefill
    H, W = a.shape[:2]
    uv = np.array([m.vertices[int(i)][2] for i in np.unique(holefill.slices(m)[mat])])
    return a[np.clip((uv[:, 1] % 1) * H, 0, H - 1).astype(int), np.clip((uv[:, 0] % 1) * W, 0, W - 1).astype(int)]


def _drop_unused_texture(m, out, i):
    """Texture `i` out of the list and off disk when no material names it any more."""
    used = {x['tex'] for x in m.materials} | {x['sph'] for x in m.materials}         | {x['toon'] for x in m.materials if not x['toon_shared']}
    if i in used:
        return
    fp = os.path.join(out, m.textures[i].replace('\\', '/'))
    if os.path.exists(fp):
        os.remove(fp)
    m.textures.pop(i)
    for x in m.materials:
        for k in ('tex', 'sph') + (() if x['toon_shared'] else ('toon',)):
            if x[k] > i:
                x[k] -= 1


def own_sheet(mat, gain=(0.86, 0.85, 0.84), contrast=1.25, like=None, desat=0.0):
    """A material gets a sheet of its own, darker by `gain` per channel and with its
    painted shading pushed `contrast` times further from the material's median:
    荷鲁斯's towel is (219,212,211) on the skin's atlas and reads as flat white under
    reze-design's cloth shader. With `like`, a material of reze's, the gain is instead
    the one that brings this material's median colour to that one's: the host skin
    to reze's skin tone. `desat` takes that share of every pixel's tint off it, toward
    its own grey: the towel's painted pink patches read as dirt. The sheet is named by a hash of the settings, since the
    studio caches textures by file name."""
    def post(out):
        import hashlib
        import numpy as np
        from PIL import Image
        from pmx import PMX
        from pmxw import write_pmx
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        m = PMX(path)
        x = next(x for x in m.materials if x['name'] == mat)
        old = x['tex']
        a = np.asarray(Image.open(os.path.join(out, m.textures[old].replace('\\', '/'))).convert('RGBA')).astype(np.float32)
        med = np.median(_sample(m, mat, a)[:, :3], 0)
        rgb = med * (np.maximum(a[..., :3], 1) / med) ** contrast
        if desat:
            rgb = rgb + desat * (rgb.mean(-1, keepdims=True) - rgb)
        a[..., :3] = rgb
        # the gain is read with the tint off, so `like` lands on that median exactly
        now = np.median(_sample(m, mat, a)[:, :3], 0)
        g = np.array(gain, float)
        if like:
            r = PMX(REZE)
            y = next(y for y in r.materials if y['name'] == like)
            ra = np.asarray(Image.open(os.path.join(os.path.dirname(REZE), r.textures[y['tex']].replace('\\', '/')))
                            .convert('RGBA')).astype(np.float32)
            g = np.median(_sample(r, like, ra)[:, :3], 0) / now
        a[..., :3] = np.clip(rgb * g, 0, 255)
        tag = hashlib.md5(repr((np.round(g, 4).tolist(), contrast, desat)).encode()).hexdigest()[:8]
        name = f'{mat}_{tag}.png'
        # earlier builds' sheets for this material, gone: the folder is not cleared
        for f in os.listdir(os.path.join(out, 'textures')):
            if f.startswith(mat + '_') and f.endswith('.png'):
                os.remove(os.path.join(out, 'textures', f))
        Image.fromarray(a.astype(np.uint8)).save(os.path.join(out, 'textures', name), optimize=True)
        m.textures.append('textures\\' + name)
        x['tex'] = len(m.textures) - 1
        _drop_unused_texture(m, out, old)
        write_pmx(path, m)
        print(f'  {mat}: own sheet {name}, median {np.round(med).tolist()} -> {np.round(now * g).tolist()}, '
              f'shading x{contrast}')
    return post


REZE = M + 'reze/reze.pmx'


def reze_settings(like=None, only=None):
    """Every material reze has by name, and those `like` maps to one of hers (the host
    skin to `skin`, a garment to `shirt`), take her ambient, outline (colour, size, on
    or off) and toon sheet, the sheet copied in by file: the host's own were a dark
    outline twice as thick and the shared toon. `only` limits it to those materials:
    another head's face is called face01 too, and keeps its own."""
    like = like or {}
    def post(out):
        import shutil
        from pmx import PMX
        from pmxw import write_pmx
        r = PMX(REZE)
        rm = {y['name']: y for y in r.materials}
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        m = PMX(path)

        def tex(i):
            fn = os.path.basename(r.textures[i].replace('\\', '/'))
            dst = os.path.join(out, 'textures', fn)
            if not os.path.exists(dst):
                shutil.copyfile(os.path.join(os.path.dirname(REZE), 'textures', fn), dst)
            key = 'textures\\' + fn
            if key not in m.textures:
                m.textures.append(key)
            return m.textures.index(key)
        done = []
        for x in m.materials:
            if only is not None and x['name'] not in only:
                continue
            y = rm.get(like.get(x['name'], x['name']))
            if y is None:
                continue
            x['ambient'] = list(y['ambient'])
            x['edge_color'] = list(y['edge_color'])
            x['edge_size'] = y['edge_size']
            x['flag'] = (x['flag'] & ~0x10) | (y['flag'] & 0x10)
            x['toon_shared'] = y['toon_shared']
            x['toon'] = y['toon'] if y['toon_shared'] or y['toon'] < 0 else tex(y['toon'])
            done.append(x['name'] if x['name'] == y['name'] else f"{x['name']} (as {y['name']})")
        write_pmx(path, m)
        print(f"  reze's ambient, outline and toon on: {', '.join(done)}")
    return post


def rename_mats(names):
    """Materials renamed after the build, for the studio's classifier."""
    def post(out):
        from pmx import PMX
        from pmxw import write_pmx
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        m = PMX(path)
        for x in m.materials:
            if x['name'] in names:
                x['name'] = x['name_en'] = names[x['name']]
        write_pmx(path, m)
    return post


def clear_of(mat, skin='skin', margin=0.01, rounds=4):
    """Every vertex of `mat` inside `skin` pushed out along the skin's normal to
    `margin` above it, the push blended into its neighbours so the piece does not kink:
    reze's choker on 荷鲁斯's fuller nape sat up to 0.13 inside it."""
    def post(out):
        import numpy as np
        from pmx import PMX
        from pmxw import write_pmx
        import holefill
        from surface import Mesh
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        m = PMX(path)
        sl = holefill.slices(m)
        V = np.array([v[0] for v in m.vertices])
        S = Mesh(V, np.array(sl[skin]))
        ids = np.unique(sl[mat])
        d, t, bar = S.closest(V[ids])
        f = S.F[t]
        q = V[f[:, 0]] * bar[:, :1] + V[f[:, 1]] * bar[:, 1:2] + V[f[:, 2]] * bar[:, 2:3]
        n = S.normal[t]
        gap = np.einsum('ij,ij->i', V[ids] - q, n)
        need = np.maximum(margin - gap, 0.0)
        need[gap >= 0] = 0.0
        full = need.copy()
        at = {int(v): k for k, v in enumerate(ids)}
        nbr = [set() for _ in ids]
        for tri in sl[mat]:
            for u in tri:
                for v in tri:
                    if u != v:
                        nbr[at[int(u)]].add(at[int(v)])
        nbr = [np.array(sorted(x), int) for x in nbr]
        for _ in range(rounds):
            need = np.array([0.5 * need[k] + 0.5 * need[ns].mean() if len(ns) else need[k] for k, ns in enumerate(nbr)])
        need = np.maximum(need, full)
        for k, i in enumerate(ids):
            if need[k] > 1e-5:
                v = list(m.vertices[int(i)])
                v[0] = [float(c) for c in V[int(i)] + n[k] * need[k]]
                m.vertices[int(i)] = tuple(v)
        write_pmx(path, m)
        print(f'  {mat}: {int((gap < 0).sum())} vertices inside `{skin}` (deepest {-gap.min():.3f}), '
              f'{int((need > 1e-5).sum())} moved out')
    return post


def fold_static(out):
    """The host's helper bones nothing moves (prune.static), their weights onto the
    bone they ride, then the deform chain again."""
    from pmx import PMX
    import fixrig
    import prune
    path = os.path.join(out, os.path.basename(out) + '.pmx')
    names = prune.static(PMX(path))
    prune.main(path, names)
    fixrig.main([path])


# 荷鲁斯's towel, a little whiter: its painted grey-brown patches read as dirt in a warm
# scene, so nearly all their tint comes off, they sit 40% nearer the median, and the
# whole is 12% brighter (median 219,212,211 -> about 240). A first pass at x1.06 with
# 70% of the tint off still read grey beside the bathroom's walls.
TOWEL_WHITE = own_sheet('浴衣_cloth', gain=(1.12, 1.12, 1.12), contrast=0.6, desat=0.9)


# reze's head materials, as headgraft takes them by default
REZE_TAKE = ['头发', 'face01', '齿', '口腔', '舌', '唇', 'eyebrow', 'eyelash', 'eyelash_crease', '目白', '瞳1', '瞳2']


def gone(path):
    def post(out):
        import shutil
        shutil.rmtree(path, ignore_errors=True)
    return post


def headwear_on_reze(swap, mats):
    """For a host whose head is larger than reze's: what it wears on the head goes on
    her head at her size, scaled by the face-width ratio about the host's hair crown
    and set on hers."""
    def post(out):
        from pmx import PMX
        import headsize
        import headwear
        h = PMX(SWAPS[swap]['host'])
        for x in h.materials:
            if x['name'] == '脸':
                x['name'] = 'face01'
        SWAPS[swap]['scale'](h)
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        m = PMX(path)
        s = headsize.face_width(m) / headsize.face_width(h)
        hc, rc = headwear.crown(h), headwear.crown(m)
        headwear.move(path, mats, rc - hc, s, hc)
    return post


def brahma_drop():
    from pmx import PMX
    m = PMX(M + '【深空之眼】三相·梵天-轻纱梦华/大梵天皮肤/大梵天皮肤.pmx')
    keep = {'hair_acce', 'eye_mask'}
    return [x['name'] for x in m.materials if headswap.HEAD.search(x['name']) and x['name'] not in keep] + ['weapon']


THOTH = {'皮肤': 'skin', '手': '手_skin', '指甲': '指甲_skin', '裤子': '裤子_cloth', '衣饰': '衣饰_metal',
         '裙带': '裙带_cloth', '裙带1': '裙带1_cloth', '胸口布': '胸口布_cloth', '胸口布1': '胸口布1_cloth',
         '头巾白': '头巾白_cloth', '头巾小白': '头巾小白_cloth', '衣花白': '衣花白_cloth', '衣花白1': '衣花白1_cloth',
         '手套': '手套_cloth', '袖子': '袖子_cloth'}

def makima_iris(*mats):
    """Makima's ringed gold iris painted onto reze's iris discs (`iris.py`, the painter
    Makima's own eyes came from), each on a sheet named by its settings: the studio
    caches textures by name."""
    def post(out):
        import hashlib
        import iris
        tag = hashlib.md5(repr((iris.RINGS, iris.GOLD)).encode()).hexdigest()[:6]
        path = os.path.join(out, os.path.basename(out) + '.pmx')
        for f in os.listdir(os.path.join(out, 'textures')):
            if f.startswith('iris_'):
                os.remove(os.path.join(out, 'textures', f))
        from pmx import PMX
        from pmxw import write_pmx
        m = PMX(path)
        old = {next(x for x in m.materials if x['name'] == mat)['tex'] for mat in mats}
        for mat in mats:
            iris.main(path, mat, f'iris_{mat}_{tag}.png')
        m = PMX(path)
        for i in sorted(old, reverse=True):      # reze's EYE.png, worn by nothing now
            _drop_unused_texture(m, out, i)
        write_pmx(path, m)
    return post


SWAPS = {
    'reze-instructor': dict(host=M + '【深空之眼】狂狮·塞赫麦特-危险教官/危险教官.pmx',
                            rename={'handcuff': 'handcuff_metal'}),
    'reze-brahma': dict(host=M + '【深空之眼】三相·梵天-轻纱梦华/大梵天皮肤/大梵天皮肤.pmx',
                        drop=brahma_drop),
    'reze-director': dict(host=M + '深空之眼-太一·庚辰-代班董事/庚辰制服2.0.pmx',
                          drop=lambda: None, extra_drop=['发饰', '发饰带', '头饰']),
    'reze-seawhisper': dict(host=M + '深空之眼—太一·庚辰-海上的私语/太一·庚辰-海上的私语/庚辰6.0.pmx'),
    'reze-lingguang': dict(host=M + '陵光-珠绣联动/陵光-珠绣联动/陵光-珠绣联动3.0.pmx',
                           rename={'旗袍': 'qipao_dress'}),
    'reze-hodur': dict(host=M + '【深空之眼】谧光之刻·霍德尔-幽情祷告/幽情祷告.pmx',
                       hat={'cloth01': 'veil_cloth'}, wear=['veil_cloth']),
    # 芭丝特 is a smaller figure standing 0.86 forward: her feet are already 塞勒涅's
    # size (foot bone 1.917 on both), her neck sits at 17.19 against 18.52, so the body
    # above the shin is scaled to put the neck there and the feet stay
    'reze-bunny': dict(host=M + '深空之眼—芭丝特兔女郎/芭丝特1.0.pmx', scale=lambda m: neck_scale(m, centre_z=0.859),
                       rename={'皮肤': 'skin', '袜子': '袜子_stockings', '衣饰铁': '衣饰铁_metal', '头饰': '头饰_metal',
                               '上衣': '上衣_cloth', '尾巴': '尾巴_cloth', '背带': '背带_cloth', '胖次': '胖次_cloth',
                               '鞋子': '鞋子_cloth', '耳朵': '耳朵_cloth', '衣饰': '衣饰_cloth', '指甲': '指甲_skin'}),
    # the 塞勒涅 family proper; 午夜沉沦's shared metal has a hair ornament above y 19.6
    'reze-selene': dict(host=M + '塞勒涅/塞勒涅.pmx',
                        rename={'皮肤': 'skin', '衣饰': '衣饰_metal', '鞋子': '鞋子_cloth', '裙饰': '裙饰_metal',
                                '裙子': '裙子_cloth', '衣服': '衣服_cloth', '肩饰': '肩饰_metal', '头饰': '头饰_metal',
                                '手套': '手套_cloth', '胸口': '胸口_cloth'}),
    'reze-beach': dict(host=M + '【深空之眼】幽月·塞勒涅-海滩漫步/海滩漫步.pmx',
                       rename={'gem': 'gem_metal', 'glasses': 'glasses_metal'}),
    'reze-barmaid': dict(host=M + '【深空之眼】幽月·塞勒涅-沉醉旖旎/沉醉旖旎.pmx',
                       rename={'gem': 'gem_metal', 'stocking': 'stockings'}),
    'reze-midnight': dict(host=M + '【深空之眼】裁暗之锋·塞尔凯特-午夜沉沦/午夜沉沦.pmx',
                          rename={'earring': 'earring_metal', 'gem01': 'gem01_metal'}, trim=19.6),
    'reze-serket': dict(host=M + '塞尔凯特2.0/塞尔凯特3.0.pmx', extra_drop=['发饰'],
                        rename={'皮肤': 'skin', '袜子': '袜子_stockings', '裙带': '裙带_cloth', '裙布': '裙布_cloth',
                                '鞋子': '鞋子_cloth', '鞋子饰': '鞋子饰_metal', '腿环': '腿环_metal', '裤子': '裤子_cloth',
                                '外套': '外套_cloth', '外套饰': '外套饰_metal', '裙子': '裙子_cloth', '衣服': '衣服_cloth'}),
    'reze-tropic': dict(host=M + '【深空之眼】硝芒·埃克什瓦-热带蓝调/热带蓝调.pmx',
                        rename={'hat': 'hat_cloth', 'gem01': 'gem01_metal', 'gem012': 'gem012_metal',
                                'glasses': 'glasses_metal', 'bikini': 'bikini_cloth', 'panty': 'panty_cloth'}),
    # 托特 is a smaller figure too (首 at 17.07, foot bone already 1.917): once as shipped,
    # once brought to 塞勒涅's neck height with the feet kept
    'reze-thoth': dict(host=M + '深空之眼—苍鹭·托特「扉页之吻」/苍鹭·托特「扉页之吻」白衣1.0.pmx', rename=THOTH),
    'reze-thoth-tall': dict(host=M + '深空之眼—苍鹭·托特「扉页之吻」/苍鹭·托特「扉页之吻」白衣1.0.pmx', rename=THOTH,
                            scale=lambda m: neck_scale(m)),
    # Makima: her head (hairmix.py makima, built first) on 塞尔凯特's body; 塞尔凯特's
    # braid tie rides the braid that comes off
    'makima': dict(host=M + '塞尔凯特2.0/塞尔凯特3.0.pmx', head=M + '_makima_head/makima.pmx',
                   pre=[makima_head], post=[gone(M + '_makima_head')],
                   take=['脸', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情',
                         'hair_front', 'hair_braid'],
                   extra_drop=['发饰'],
                   rename={'皮肤': 'skin', '袜子': '袜子_stockings', '裙带': '裙带_cloth', '裙布': '裙布_cloth',
                           '鞋子': '鞋子_cloth', '鞋子饰': '鞋子饰_metal', '腿环': '腿环_metal', '裤子': '裤子_cloth',
                           '外套': '外套_cloth', '外套饰': '外套饰_metal', '裙子': '裙子_cloth', '衣服': '衣服_cloth'}),
    # reze in Makima's black qipao: the published makima-dress (qipaosimple.py) as the
    # host, Makima's head and hair off by name, its reworked neck and back kept
    'reze-makima-dress': dict(host=M + 'makima-dress/makima-dress.pmx'),
    'reze-ekshva': dict(host=M + '埃克什瓦/埃克什瓦1.0.pmx',
                        rename={'皮肤': 'skin', '衣服': '衣服_cloth', '衣服1': '衣服1_cloth', '裤子': '裤子_cloth',
                                '帽子': '帽子_cloth', '胸口': '胸口_cloth', '腰带': '腰带_cloth',
                                '耳环': '耳环_metal', '帽子饰': '帽子饰_metal', '衣服饰': '衣服饰_metal',
                                '胸饰': '胸饰_metal', '鞋子饰': '鞋子饰_metal'}),
    # 南瓜小鬼头 is a small figure of a child's build (首 at 16.66, legs short for it):
    # brought to reze-maid's ankle, hip and neck heights
    # and her face is 1.3 times reze's, so the head is seated on her neck, not her face
    'reze-pumpkin': dict(host=M + '前鬼坊天狗·南瓜小鬼头/南瓜小鬼头.pmx', scale=ratio_scale, seated=True,
                         extra_drop=['二重', '高光右', '高光左', '嘴'],
                         rename={'身体': 'skin', '右腿': '右腿_stockings', '左腿': '左腿_stockings', '鞋子': '鞋子_cloth',
                                 '裙子': '裙子_cloth', '背后翅膀': '背后翅膀_cloth', '头饰': '头饰_cloth',
                                 '手环': '手环_metal'}, post=[headwear_on_reze('reze-pumpkin', ['头饰_cloth'])]),
    # 海拉 魔女见习夜, another small figure (首 at 14.24) with a head 1.3 times reze's; her
    # witch hat rides its own Bone_hat* bones inside the skin and dress materials. The
    # host is gone; what followed the build was applied in place:
    #   paintsplit.py <m> skin glove_cloth '手首|手捩|ひじ|腕捩|指|elbow' --refine 3
    #   paintsplit.py <m> skin choker_cloth '首|上半身2' --above 17.5 --small 600 --whole
    #   paintsplit.py <m> skin stockings '^左(ひざ|足首)|Bone_L_Knee' --large 1000 --refine 3
    #   paintsplit.py <m> skin panty_cloth '^下半身$|TwistThigh|butt' --above 11.5 --below 14.4 --large 1000 --refine 3
    #   collide.py <m> bow --group 5 --with 2 --admit skirt   (her waist bow jittered on the torso capsule)
    #   feet.py <m>   (soles sank 0.35 into the floor; the toe IK target floated past the shoe)
    # 荷鲁斯 浴袍, a towel over the bare body: a smaller figure (首 at 16.73) brought to
    # current reze's ankle, hip and neck; her face is 1.06 times reze's, close enough to
    # fit by the face. Every 头饰 is a hair ornament riding her hair bones or 頭.
    # The towel keeps 荷鲁斯's own settings, its sheet a little whiter (TOWEL_WHITE); the
    # skin gets a sheet of its own,
    # brought to reze's tone, and reze's outline and toon.
    # Her head keeps 荷鲁斯's own head size (head_scale=None: the face fit's scale), and
    # her choker (`bozi`, on 首) comes with it.
    'reze-towels': dict(host='../reze-design/Models/104402sp-荷鲁斯-浴袍/104402sp-荷鲁斯-浴袍.pmx',
                        scale=lambda m: ratio_scale(m, to=M + 'reze/reze.pmx'),
                        extra_drop=['刘海', '头饰', '头饰2', '头饰3', '头饰4'],
                        rename={'皮肤': 'skin', '浴衣': '浴衣_cloth'},
                        head_scale=None, take=REZE_TAKE + ['bozi'],
                        post=[TOWEL_WHITE, own_sheet('skin', contrast=1.0, like='skin'),
                              reze_settings(), rename_mats({'bozi': 'bozi_cloth'}),
                              clear_of('bozi_cloth'), fold_static]),
    # Makima's head, as published (public/models/makima, on reze's frame: her head's
    # own base, 英招2.0, is gone), on the same towel body; her face keeps its own settings
    'makima-towels': dict(host='../reze-design/Models/104402sp-荷鲁斯-浴袍/104402sp-荷鲁斯-浴袍.pmx',
                          scale=lambda m: ratio_scale(m, to=M + 'reze/reze.pmx'),
                          extra_drop=['刘海', '头饰', '头饰2', '头饰3', '头饰4'],
                          rename={'皮肤': 'skin', '浴衣': '浴衣_cloth'},
                          head=M + 'makima/makima.pmx', head_scale=None,
                          take=['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情',
                                'hair_front', 'hair_braid'],
                          post=[TOWEL_WHITE, own_sheet('skin', contrast=1.0, like='skin'), reze_settings(only=['skin']),
                                fold_static]),
    # Makima with reze's face: her published model as the host, her body, hair and
    # physics as they are; reze's face, mouth, brows and lashes fitted to her head, at
    # her head's size, and reze's eyes wearing Makima's ringed iris
    'reze-makima': dict(host=M + 'makima/makima.pmx',
                        drop=['face01', '口腔', '舌头', '牙齿', '眉毛', '眼白', '眼睛', '眼睛_高光', '表情'],
                        take=[t for t in REZE_TAKE if t != '头发'], head_scale=None,
                        post=[makima_iris('瞳1', '瞳2')]),
    'reze-hela': dict(host=M + '119401-海拉-魔女见习夜/119401-海拉-魔女见习夜.pmx', scale=ratio_scale, seated=True,
                      extra_drop=['刘海'],
                      rename={'身体': 'skin', '衣裙': '衣裙_cloth', '饰品': '饰品_metal', '披风衣': '披风衣_cloth'},
                      hat={'skin': ('hat_cloth', r'hat', r'hair'), '衣裙_cloth': ('hat2_cloth', r'hat', r'hair')},
                      wear=['hat_cloth'],
                      post=[headwear_on_reze('reze-hela', ['hat_cloth', 'hat2_cloth'])]),
}


def main(names=None):
    for name, s in SWAPS.items():
        if names and name not in names:
            continue
        print(f'=== {name}')
        for pre in s.get('pre', []):
            pre()
        drop = s.get('drop')
        drop = drop() if callable(drop) else drop
        if s.get('extra_drop'):
            from pmx import PMX
            m = PMX(s['host'])
            drop = [x['name'] for x in m.materials if headswap.HEAD.search(x['name'])] + s['extra_drop']
        headswap.main(s['host'], M + name, drop=drop, rename=s.get('rename'), head=s.get('head'), take=s.get('take'),
                      hat=s.get('hat'), wear=s.get('wear'), scale=s.get('scale'), trim=s.get('trim'),
                      seated=s.get('seated', False), head_scale=s.get('head_scale', 1.0))
        for post in s.get('post', []):
            post(M + name)


if __name__ == '__main__':
    main(sys.argv[1:] or None)
