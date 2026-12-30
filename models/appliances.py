"""A toaster oven, a large microwave and a small refrigerator that stand open or are opened by hand, and the rooms around them.
Sizes come from points clicked in the wrist videos (camera fitted by camtrack.py) and from the recorded hand paths."""
from math import cos, pi, sin

import bpy
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K, textures as T
from models.doors import hinged
from models.kit import TEX, model
from models.room import ceiling, lamps


def _arc(cx, cy, r, a0, a1, n=8):
    return [(cx+r*cos(a), cy+r*sin(a)) for a in np.linspace(a0, a1, n)]


@model
def bench_oven(half=.155, low=.905, racks=(.075,), leg=.0160, out=.038, limit=1.87):
    """The oven of `wide_oven` with its door as measured: it reaches almost to the oven's foot and turns about a line 22 mm above the table.
    The handle is a flat ribbon, bent into a U: two legs, `leg` wide, slope down from the door's upper edge to a bar `out` in front of the face. The origin is on the table under the middle of the cavity's front."""
    from models.doors import wide_oven
    parts, _ = wide_oven(half=half, low=low, ledges=())
    bpy.data.objects.remove(parts.pop())                 # its door, whose name the new one needs
    cream, wire = K.material('oven_cream', (.90, .895, .85), .32), K.material('oven_wire', (.66, .68, .68), .22, .9)
    side = half+.0055                                    # half the door's width
    body = next(p for p in parts if p.name.startswith('oven_body'))
    K.cut(body, K.box('foot_rebate', (-side-.0015, -.05, .0135+.0022), (side+.0015, .0140, .060), cream))
    for i, z in enumerate(racks):                        # wire racks
        rods = [((-half+.001, y), (half-.001, y)) for y in (.022, .232)]+[((x, .0235), (x, .2305)) for x in np.linspace(-half+.02, half-.02, 13)]
        parts += [K.sweep(f'rack_{i}_{j}', [(xa, ya, z), (xb, yb, z)], K.circle(.0021 if j < 2 else .0013, 8), wire, (0, 0, 1)) for j, ((xa, ya), (xb, yb)) in enumerate(rods)]
    hy, hz, top = .0066, .022, .2770*low
    y0, z0, z1 = -hy, .0175-hz, top-hz
    door = K.box('door', (-side, y0+.0015, z0), (side, y0+.0075, z1-.004), K.material('oven_glass', (.085, .10, .105), .04))
    K.paint(door, K.material('oven_glass_inside', (.50, .57, .56), .06), lambda c, n: n.y > .9)
    K.join(door, K.box('rail', (-side, y0, z1-.026), (side, y0+.0125, z1), cream, .003, 3))
    K.join(door, K.box('sill', (-side, y0+.0004, z0), (side, y0+.0125, z0+.016), cream, .002, 2))
    for s in (-1, 1):
        K.join(door, K.box('corner', (s*(side-.013)-.013, y0+.004, z1-.050), (s*(side-.013)+.013, y0+.0125, z1-.020), cream, .003, 2))
    x, a, b, front, ro, ri = .1135*half/.137, leg/2, .013, y0-out, .024, .008
    line = [(x+a, y0+.0053)]+_arc(x+a-ro, front+ro, ro, 0, -pi/2)
    line += [(-p, q) for p, q in line[::-1]]
    inner = [(-x+a, y0+.0053)]+_arc(-x+a+ri, front+b+ri, ri, pi, 1.5*pi)
    inner += [(-p, q) for p, q in inner[::-1]]
    strap = K.extrude('strap', line[::-1]+inner[::-1], .208-hz, .224-hz, cream, .0012, 2)
    for v in strap.data.vertices:
        v.co.z += .62*(v.co.y-front)
    K.join(door, strap)
    return parts+[door], {'door': hinged(door, (0, hy, hz), (0., limit), 0., (1., 0., 0.))}


def _slats(path):
    """White horizontal blind, one metre square, 40 slats."""
    n = 1600
    y = (np.arange(n)+.5)/n*40 % 1
    f = np.where(y < .16, .52, .80+.12*np.sin(np.pi*(y-.16)/.84))
    return T._save(path, np.broadcast_to(f[:, None, None], (n, 64, 3))*np.array([.95, .99, 1.]))


@model
def blinds_office(x0=-1.7, x1=2.1, y0=-2.4, h=2.6, split=.12):
    """White office with a floor of worn boards (z = 0). The wall at y = 0 is glass in white frames: a blind hangs behind it left and right of a frosted pane."""
    paint, frame = K.material('office_white', (.88, .90, .90), .8), K.material('office_frame', (.80, .82, .84), .4)
    blind, frost = K.material('office_blind', rough=.55, image=_slats(TEX/'office_blind.png')), K.material('office_frost', (.70, .79, .80), .18)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, .3, 0), K.material('planks', rough=.42, image=T.planks(TEX/'planks.jpg'))), 1.45)]
    for name, a, b, mat in (('pane_a', x0, split-.02, blind), ('pane_b', split+.02, split+1.0, frost), ('pane_c', split+1.04, x1, blind)):
        parts.append(K.box_uv(K.box(name, (a, .02, .06), (b, .05, h), mat), 1.))
    for i, x in enumerate((split, split+1.02)):
        parts.append(K.box(f'mullion_{i}', (x-.0199, -.012, .0601), (x+.0199, .06, h-.0002), frame, .002, 2))
    parts += [K.box('foot_rail', (x0, -.012, .0002), (x1, .06, .0599), frame, .002, 2), K.box('beyond', (x0-.2, .30, -.1), (x1+.2, .4, h), paint),
              K.box('wall_left', (x0-.2, y0, 0), (x0, .3, h), paint), K.box('wall_right', (x1, y0, 0), (x1+.2, .3, h), paint), K.box('wall_front', (x0, y0-.2, 0), (x1, y0, h), paint)]
    return parts+[ceiling(x0, x1, y0, 0, h)]+lamps([(-.8, -.9), (.9, -.9), (.1, -1.8)], h-.02)


@model
def black_flask(r=.052, height=.205):
    """Black insulated jug with a domed lid, a short spout and a strap handle towards +x."""
    black, grip = K.material('jug_black', (.035, .036, .04), .38), K.material('jug_grip', (.05, .05, .055), .7)
    h = height
    parts = [K.revolve('jug', [(0, 0), (r-.004, 0), (r, .004), (r, .66*h), (r*.92, .74*h), (r*.70, .80*h), (r*.70, .8145*h), (0, .8145*h)], black, 72),
             K.revolve('jug_lid', [(0, .8150*h), (r*.74, .8150*h), (r*.76, .84*h), (r*.70, .95*h), (r*.40, h), (0, h)], grip, 60)]
    line = K.smooth([(r*.97, 0, .62*h), (r+.022, 0, .60*h), (r+.034, 0, .50*h), (r+.030, 0, .28*h), (r+.012, 0, .17*h), (r*.97, 0, .16*h)], 6)
    K.join(parts[0], K.sweep('jug_handle', [(p.x, p.y, p.z) for p in line], K.rounded_rect((-.012, -.0045), (.012, .0045), .003, 3), grip, (0, 1, 0)))
    return parts


@model
def low_microwave(low=.90, angle=-36.):
    """`compact_microwave` as it measures in microwave_close: `low` times as high, with everything on it; its knobs stay round. The door's pane is pale."""
    from models.cold import compact_microwave
    parts, joints = compact_microwave(angle=angle, cord=False)
    for p in parts:
        if p.name.startswith('knob'):
            p.location.z *= low
            continue
        M = p.matrix_basis.copy()
        N = M.inverted()
        for v in p.data.vertices:
            c = M @ v.co
            c.z *= low
            v.co = N @ c
        for i, m in enumerate(p.data.materials):
            if m.name.startswith('mw_pane'):
                p.data.materials[i] = K.material('mw_pane_pale', (.72, .79, .79), .06)
    return parts, joints
