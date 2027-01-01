"""Sofa, two cushions and a flat room (they were in cup_tree_and_dripper.py until another builder's version of that file replaced them)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


STRIPE = .046                                            # one white and one black stripe of the knitted throw


def white(x, y):
    """Is the throw white here? x along the sofa from the armrest (0) to the left (negative), y from the seat's front edge towards the back. Bundles of stripes along the sofa with stepped ends on black."""
    k = np.floor(np.asarray(y)/(STRIPE/2)).astype(int)
    row = (k//2) % 11
    end = -.62+.055*np.abs(row-5)+.035*((row*7) % 3)
    return (k % 2 == 0) & (np.asarray(x) > end)


def _throw(path):
    n = 2048                                             # 1.3 m wide, the same high; u from the left end to the armrest, v from the front edge to the back
    x, y = np.meshgrid((np.arange(n)+.5)/n*1.3-1.3, 1.3-(np.arange(n)+.5)/n*1.3)
    wave = .0035*np.abs(((x/.018) % 1)*2-1)              # the chevron edge of the stripes
    w = white(x, y+wave)[..., None]
    knit = .85+.15*T._noise(n, n, (190, 260), 5)[..., None]
    return T._save(path, (w*np.array([.86, .86, .87])+(1-w)*np.array([.050, .052, .062]))*knit)


@K.model
def small_sofa(ground=-.43, long=1.30, deep=.52, arm=.145):
    """The right part of a small orange sofa with a striped knitted cover on it. x = 0: inner face of the right armrest, y = 0: front of the seat, z = 0: top of the covered seat."""
    felt, cloth = K.material('blender_orange', (.70, .28, .035), .9), K.material('blender_throw', rough=.95, image=_throw(K.TEX/'blender_throw.jpg'))
    def slab(name, outline, x0, x1, mat, r):             # outline in y, z
        n = round((x1-x0)/.05)
        ob = K.loft(name, [[(x0+(x1-x0)*k/n, y, z) for y, z in outline] for k in range(n+1)], mat)
        return ob
    bow = [(.04-.04*cos(a), -.04+.04*sin(a)) for a in np.radians(np.arange(0, 91, 11.25))]      # the seat's round front edge
    seat = slab('seat',
                [(deep, -.20), (0, -.20)]+[(0, z) for z in (-.16, -.12, -.08)]+bow+[(y, 0) for y in np.arange(.08, deep+.001, .04)],
                -long, -.0005, cloth, 0)
    back = slab('back', [(deep+.0005, -.16), (deep+.0005, .0), (deep+.030, .10), (deep+.075, .27), (deep+.085, .33),
                         (deep+.115, .36), (deep+.165, .36), (deep+.195, .33),
                         (deep+.200, -.16)][::-1], -long, -.0005, cloth, 0)
    for ob in (seat, back):
        uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
        for f in ob.data.polygons:
            for i in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[i].vertex_index].co
                way = p.y+p.z if ob is back else p.y if p.z > -.04 else p.z+.0
                uv[i].uv = (1+p.x/1.3, (way+.25)/1.3)
    side = K.extrude('armrest', K.rounded_rect((-.03, -.30), (deep+.20, .20), .055, 6), 0, arm, felt, .035, 4, axes='yzx')
    legs = [K.revolve(f'leg_{i}', [(0, ground), (.013, ground), (.020, -.2001), (0, -.2001)],
                      K.material('blender_wood', (.45, .30, .17), .5), 16) for i in range(2)]
    legs = [K.move(o, (-.10, y, 0)) for o, y in zip(legs, (.07, deep-.05))]
    return K.cut_up([seat, back, side, *legs], .25)


@K.model
def star_pillow(r=.155, thick=.05, rgb=(.80, .09, .36)):
    """A flat star of plush with five round points."""
    m, rows = K.material('blender_star_'+'%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .95), []
    def ring(s, z):
        return [(s*q*cos(a), s*q*sin(a), z) for a, q in ((2*pi*k/80, r*(.72+.28*cos(5*2*pi*k/80))) for k in range(80))]
    for s, z in ((.80, 0), (.93, .008), (1., thick/2), (.93, thick-.008), (.80, thick)):
        rows.append(ring(s, z))
    return [K.loft('star', rows, m)]


@K.model
def egg_pillow(r=.14, thick=.045):
    """A fried egg of plush: a wavy white with a round yolk."""
    white_, yolk = K.material('blender_egg', (.88, .87, .85), .95), K.material('blender_yolk', (.86, .42, .05), .9)
    ring = lambda s, z: [(s*q*cos(a), s*q*sin(a), z) for a, q in ((2*pi*k/72, r*(1+.07*cos(6*2*pi*k/72))) for k in range(72))]
    egg = K.loft('egg', [ring(s, z) for s, z in ((.86, 0), (.96, .007), (1., thick/2), (.96, thick-.007), (.86, thick))], white_)
    dome = K.revolve('yolk', [(0, thick-.004), (.058, thick-.004), (.056, thick+.006), (.044, thick+.014), (.022, thick+.018), (0, thick+.019)], yolk, 32)
    K.join(egg, K.move(dome, (.02, .015, 0)))
    egg.name = 'egg'
    return [egg]


def _stone(path):
    n = 1024
    a, b = T._noise(n, n, (5, 5), 6), T._noise(n, n, (12, 12), 6)
    return T._save(path, T._mix([.36, .36, .36], [.62, .62, .61], np.clip(a+.25*np.exp(-(np.abs(b-.5)*40)**1.2), 0, 1)))


@K.model
def flat_room(ground=-.43, y1=.76):
    """Grey stone floor, white walls behind and to the right of the sofa, white ceiling with two lamps."""
    floor = K.material('blender_stone', rough=.35, image=_stone(K.TEX/'blender_stone.jpg'))
    wall, lamp = K.material('blender_white', (.84, .84, .83), .8), K.material('blender_light', (1., .98, .95), .5, emit=11.)
    h = ground+2.6
    parts = [K.box_uv(K.box('floor', (-2.6, -2.6, ground-.05), (1.5, y1, ground), floor), 1.2),
             K.box('back_wall', (-2.6, y1+.0001, ground), (1.5, y1+.1, h), wall),
             K.box('right_wall', (1.5001, -2.6, ground), (1.6, y1, h), wall),
             K.box('left_wall', (-2.7, -2.6, ground), (-2.6001, y1, h), wall),
             K.box('front_wall', (-2.6, -2.7, ground), (1.5, -2.6001, h), wall),
             K.box('ceiling', (-2.6, -2.6, h+.0001), (1.5, y1, h+.1), wall)]
    return K.cut_up(parts+[K.box(f'lamp_{k}', (x-.3, -.9, h-.03), (x+.3, -.3, h), lamp) for k, x in enumerate((-1.3, .4))])
