"""The speckled kitchen counter of the DROID recordings PennPAL+acda9df3+2023-07-19 with a mint-green mixing bowl and a wooden spatula with a yellow silicone blade; the toy fries in the bowl are toy_fry (pennpal_fries.py).

Sizes: bowl rim, spatula and hob from the wrist camera and both room cameras in one fit, 1 to 3 px (the blade's far corners up to 9 px)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T

M = K.material


def _specks(path):
    """Off-white solid counter with fine dark and light specks. One image: 50 x 50 cm."""
    if path.exists():
        return path
    n, r = 1024, np.random.default_rng(19)
    im = T._mix([.76, .78, .75], [.82, .84, .81], T._noise(n, n, (10, 10), 21))
    for shade, many in (([.42, .43, .41], 900), ([.62, .63, .60], 1800), ([.92, .93, .91], 900)):
        for x, y, s in zip(r.integers(2, n-5, many), r.integers(2, n-5, many), r.integers(1, 4, many)):
            im[y:y+s, x:x+s+(x % 2)] = shade
    return T._save(path, im)


@K.model
def mint_mixing_bowl(r=.0828, height=.0811, wall=.0026):
    """Round mint-green mixing bowl, 166 mm wide and 81 mm high, on a flat foot; outline from its silhouette in both room pictures. Points every 5 mm."""
    mint = M('mint', (.50, .74, .64), .35)
    s = np.r_[.012, .035, .075, np.arange(.13, .97, .065)]
    out = np.c_[.020+(r-.020)*s**.342, height*s]
    d = np.gradient(out, axis=0)
    inner = out-wall*np.c_[d[:, 1], -d[:, 0]]/np.linalg.norm(d, axis=1)[:, None]
    inner = inner[inner[:, 1] > .0062]
    prof = [(0, .0016), (.030, .0016), (.031, 0), (.0350, 0), *out[1:], (r+.0004, height-.0016), (r-.0008, height),
            (r-.0024, height), (r-wall-.0002, height-.0016), *inner[::-1], (.0400, .0050), (.0300, .0036), (.0180, .0032),
            (0, .0032)]
    return [K.revolve('mixing_bowl', [(float(a), float(b)) for a, b in prof], mint, 72)]


@K.model
def silicone_spatula(length=.2215, blade=.0620, t=.0086):
    """Flat wooden handle, 13 mm wide at its end and 17 mm at the blade, with a hole, and a yellow silicone blade that is wider to one side. The middle of the handle's end lies at the origin, its upper face at z = 0, the blade towards +x.
    Points every 5 mm along the handle for the jaws."""
    wood, sil = M('spatula_wood', (.72, .53, .28), .55), M('spatula_blade', (.86, .60, .06), .5)
    x = np.r_[.0008, .0040, np.arange(.0085, length+.012, .0050)]
    loops = []
    for i, a in enumerate(x):
        w, c = (.0130+.0040*min(a/length, 1))/2-(.0016 if i == 0 else .0004 if i == 1 else 0), .0012
        loops.append([(float(a), u, v) for u, v in ((-w, -t+c), (-w+c, -t), (w-c, -t), (w, -t+c), (w, -c), (w-c, 0), (-w+c, 0), (-w, -c))])
    handle = K.loft('handle', loops, wood)
    K.cut(handle, K.move(K.revolve('hole', [(0, -.03), (.0021, -.03), (.0021, .03), (0, .03)], wood, 10), (.0133, 0, 0)))
    st = []
    for f, a, b, up, dn in ((0, -.0200, .0084, .0009, t+.0009), (.05, -.0225, .0093, .0013, t+.0013),
                            (.20, -.0245, .0097, .0013, t+.0011), (.40, -.0262, .0099, .0005, t-.0006),
                            (.60, -.0275, .0099, -.0006, t-.0020), (.80, -.0270, .0098, -.0018, t-.0034),
                            (.93, -.0225, .0094, -.0027, t-.0043), (1., -.0130, .0080, -.0031, t-.0047)):
        ys = np.linspace(a, b, 8)
        st.append([(length+blade*f, float(y), up) for y in ys]+[(length+blade*f, float(y), -dn) for y in ys[::-1]])
    flap = K.loft('blade', st, sil)
    K.cut(flap, K.box('slot', (length-.01, -.0089, -t-.0002), (length+.0125, .0089, .0002), sil))
    return [K.join(handle, flap)]


@K.model
def specked_kitchen(ground=-.87, h=1.75):
    """Counter along a wall: +x across it to the wall, y along it, z = 0 its top. Electric hob with three knobs, a wall cupboard, sockets, wooden cupboards below, and what lies about: a folded cloth, a small clamp, a laptop, a can."""
    top, wall = M('speck_counter', rough=.4, image=_specks(K.TEX/'speck_counter.jpg')), M('speck_wall', (.62, .64, .67), .85)
    wood = M('speck_oak', (.60, .43, .25), .55)
    dark, steel = M('speck_dark', (.030, .030, .034), .5), M('speck_steel', (.62, .62, .61), .3, .8)
    glass, floor = M('speck_hob', (.014, .014, .017), .12), M('speck_floor', (.20, .21, .21), .9)
    x0, x1, y0, y1 = .355, .985, -1.60, 1.75
    slab = K.box('top', (x0, y0, -.038), (x1, y1, 0), top, .003, 2)
    K.box_uv(slab, .5)
    parts = [slab, K.box('splash', (x1-.0190, y0, .0002), (x1-.0002, y1, .100), top, .002, 1),
             K.box('base', (x0+.030, y0+.02, ground+.100), (x1-.002, y1-.02, -.0382), wood),
             K.box('kick', (x0+.075, y0+.03, ground+.0002), (x1-.01, y1-.03, ground+.0998), dark)]
    for i in range(5):
        a = y0+.06+.66*i
        parts += [K.box(f'front_{i}', (x0+.012, a, ground+.130), (x0+.0298, a+.62, -.215), wood, .003, 1),
                  K.box(f'drawer_{i}', (x0+.012, a, -.205), (x0+.0298, a+.62, -.050), wood, .003, 1),
                  K.sweep(f'pull_{i}', [(x0+.0115, a+.24, -.125), (x0-.014, a+.24, -.125), (x0-.018, a+.25, -.125),
                                        (x0-.018, a+.37, -.125), (x0-.014, a+.38, -.125),
                                        (x0+.0115, a+.38, -.125)], K.circle(.004, 8), steel, up=(0, 0, 1))]
    parts += [K.box('wall', (x1, -2.6, ground), (x1+.08, 2.6, h), wall),
              K.box('wall_l', (-2.4, 2.6, ground), (x1+.08, 2.68, h), wall),
              K.box('wall_r', (-2.4, -2.68, ground), (x1+.08, -2.6, h), wall),
              K.box('wall_b', (-2.48, -2.68, ground), (-2.4, 2.68, h), wall),
              K.box('floor', (-2.48, -2.68, ground-.05), (x1+.08, 2.68, ground), floor),
              K.box('ceiling', (-2.48, -2.68, h), (x1+.08, 2.68, h+.05), M('speck_ceiling', (.80, .80, .79), .9)),
              K.box('lamp_a', (-.9, -1.3, h-.03), (.5, -.7, h-.0002), M('speck_lamp', (1., .985, .95), .5, emit=14.)),
              K.box('lamp_b', (-.9, .7, h-.03), (.5, 1.3, h-.0002), M('speck_lamp', (1., .985, .95), .5, emit=14.))]
    parts += [K.box('cupboard', (x1-.320, -.56, .47), (x1-.0002, .36, 1.20), wood, .003, 1)]
    for i, a in enumerate((-.555, -.095)):
        parts.append(K.box(f'door_{i}', (x1-.340, a, .474), (x1-.3202, a+.450, 1.196), wood, .003, 1))
        b = a+(.41 if i == 0 else .04)
        parts.append(K.sweep(f'grip_{i}', [(x1-.3402, b, .53), (x1-.364, b, .535), (x1-.364, b, .625), (x1-.3402, b, .63)],
                             K.circle(.004, 8), steel, up=(0, 1, 0)))
    parts += [K.box('hob_frame', (.410, -1.003, .0002), (.904, -.700, .0040), steel, .001, 1),
              K.box('hob', (.424, -.990, .0042), (.892, -.713, .0056), glass)]
    for i in range(3):
        parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.021, 0), (.020, .006), (0, .007)], steel, 24), (.462, -.752-.062*i, .0058)),
                  K.box(f'wing_{i}', (.446, -.757-.062*i, .0130), (.478, -.747-.062*i, .0260), steel, .002, 1)]
    cloth = M('speck_cloth', (.62, .59, .50), .95)
    parts += [K.extrude('cloth_a', [(.612, -.655), (.700, -.668), (.752, -.600), (.735, -.505), (.668, -.488), (.622, -.560)], .0002, .0065, cloth, .002, 1),
              K.extrude('cloth_b', [(.618, -.650), (.655, -.655), (.668, -.560), (.636, -.550)], .0067, .0160, cloth, .003, 1)]
    ring = [(.790+.026*cos(a), -.555+.014*sin(a), .0030) for a in np.linspace(0, 1.9*pi, 22)]
    parts.append(K.sweep('clip', ring, K.circle(.0018, 8), steel, up=(0, 0, 1)))
    parts += [K.box('clamp', (.532, -.655, .0002), (.560, -.625, .0300), dark, .003, 1),
              K.sweep('clamp_rod', [(.546, -.6248, .015), (.548, -.600, .012), (.545, -.585, .008)], K.circle(.0045, 8), dark, up=(0, 0, 1)),
              K.sweep('clamp_cable', [(float(a), float(b), float(c)) for a, b, c in K.smooth([(.546, -.6552, .012),
                      (.552, -.700, .012), (.580, -.760, .010), (.600, -.850, .010),
                      (.660, -.960, .010)], 4)], K.circle(.0030, 8), dark, up=(0, 0, 1)),
              K.move(K.revolve('can', [(0, -.045), (.026, -.045), (.026, .045), (0, .045)], M('speck_red', (.74, .10, .05), .4), 24),
                     (.880, -.850, .0325), (90, 0, 12)),
              K.box('laptop', (.500, .840, .0002), (.780, 1.080, .0160), M('speck_laptop', (.45, .46, .48), .35, .5), .003, 1),
              K.box('keys', (.560, .850, .0162), (.700, 1.070, .0174), dark)]
    for i, (a, c) in enumerate(((-.150, (.88, .88, .86)), (-.245, (.66, .62, .48)))):
        parts.append(K.box(f'socket_{i}', (x1-.0060, a, .215), (x1-.0002, a+.072, .330), M(f'socket_{i}', c, .4), .002, 1))
    return parts
