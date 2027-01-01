"""Slot board."""
from math import cos, radians, sin

import numpy as np

from models import kit as K
from models.file_rack import _axes, _plate


def slots(cols, rows, px, pz, low, w, h, n=5):
    """Outlines of the slots in the board's plane: x from the middle, z from the board's lower edge."""
    out = []
    for i in range(cols):
        for k in range(rows):
            x, z, r = px*(i-(cols-1)/2), low+pz*k, w/2
            out.append([(x+r*cos(radians(a0+180*j/n)), z+s*(h/2-r)+r*sin(radians(a0+180*j/n))) for s, a0 in ((1, 0), (-1, 180)) for j in range(n+1)])
    return out


@K.model
def slot_board(cols=15, rows=11, px=.0185, pz=.0372, low=.0205, w=.0050, h=.0150, t=.003, side=.026, lean=10., out=.095):
    """Black plastic board with rows of upright slots on two flat feet, leaning back by `lean` degrees. Origin on the table under the middle of the lower edge of its front, which looks to -y."""
    black, feet = K.material('workshop_board', (.030, .030, .033), .42), K.material('workshop_feet', (.022, .022, .024), .45)
    W, H = px*(cols-1)/2+side, low*2+pz*(rows-1)
    ob = _plate('board', K.subdivide(K.rounded_rect((-W, 0), (W, H), .010, 4), .037), slots(cols, rows, px, pz, low, w, h), t, black)
    ob = K.move(_axes(ob, [(1, 0, 0), (0, 0, 1), (0, -1, 0)]), (0, t, 0))          # its front at y = 0
    ob = K.move(K.move(ob, rot=(-lean, 0, 0)), (0, 0, .0052))
    parts = [ob]
    for s in (-1, 1):
        x, r = s*.108, .017
        round_ = [(x+r*cos(radians(a)), -out+r+r*sin(radians(a))) for a in range(180, 361, 15)]
        flat = K.extrude(f'foot_{s}', [*round_, (x+r, .060), (x-r, .060)], 0, .005, feet)
        post = K.move(K.move(K.box(f'post_{s}', (x-.008, t+.0004, .001), (x+.008, t+.010, .085), feet), rot=(-lean, 0, 0)), (0, 0, .0052))
        parts.append(K.join(flat, K.join(post, K.box('heel', (x-.008, .006, .003), (x+.008, .018, .012), feet))))
    return parts


@K.model
def hook_box(W=.0396, D=.061, H=.0515, wall=.0014, taper=.0006, neck=.0045, lip=.0070, thick=.0041, board=.003, play=.0008, low=.0318):
    """Small white plastic box, open at the top, with one hook in the middle of its back that goes through a slot and then down behind the board.
    Origin: middle of the outside of its back at the foot; the back looks to +y, the box reaches to -y. Underside of the hook's neck at height `low`; the hook leaves `play` more room than the board is thick."""
    white = K.material('workshop_box', (.88, .88, .87), .35)

    def ring(z, off, r):
        a = W/2-off-taper*(1-z/H)
        return [(x, y, z) for x, y in K.subdivide(K.rounded_rect((-a, -D+off+taper*(1-z/H)), (a, -off), r, 4), .006)]
    zs = [0, .003, *np.linspace(.008, H, 10)]
    n = len(ring(0, 0, .007))
    outer, inner = [ring(0, .0008, .0062), *[ring(z, 0, .007) for z in zs[1:]]], [ring(z, wall, .0056) for z in reversed([wall*1.2, .004, *zs[2:]])]
    if len({len(r) for r in outer+inner}) > 1:
        raise ValueError([len(r) for r in outer+inner])
    ob = K.loft('box', outer+inner, white)
    g = board+play
    side = [(-.0007, low), (g, low), (g, low-lip+.0008), (g+.0008, low-lip), (g+.0022, low-lip), (g+.0030, low-lip+.0012),
            (g+.0030, low+neck-.0012), (g+.0018, low+neck), (-.0007, low+neck)]
    return [K.join(ob, K.extrude('hook', side, -thick/2, thick/2, white, axes='yzx'))]


@K.model
def slot_white_table(r=.45, height=.74):
    """Round white table on one pillar. Its top is at z = 0, the origin in its middle."""
    white, steel = K.material('workshop_table', (.84, .84, .83), .45), K.material('workshop_pillar', (.70, .70, .71), .35, .3)
    top = K.revolve('top', [(0, -.025), (r-.004, -.025), (r, -.021), (r, -.003), (r-.003, 0), *[(r*k/9, 0) for k in range(8, 0, -1)], (0, 0)], white, 72)
    leg = K.revolve('pillar',
                    [(0, -height), (.24, -height), (.24, -height+.012), (.05, -height+.03), (.035, -height+.06), (.035, -.0252), (0, -.0252)],
                    steel, 48)
    return [top, leg]
