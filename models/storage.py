"""Desktop storage boxes, the small things kept in them, and the loft they were recorded in. Tabletops are at z = 0, the floor at GROUND."""
from math import atan2, cos, pi, radians, sin

import bmesh
from mathutils import Matrix, Vector
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.room import GROUND, ceiling, lamps


def sized(parts, scale):
    """The same shape, larger or smaller."""
    for p in parts:
        p.data.transform(Matrix.Scale(scale, 4))
    return parts


def ring(name, path, section, mat, up=(0, 0, 1)):
    """Sweep a closed section around a closed 3D path. The section's first axis points out of the loop, its second along `up`."""
    bm = bmesh.new()
    P, U, rings = [Vector(p) for p in path], Vector(up), []
    for i, p in enumerate(P):
        t = (P[(i+1) % len(P)]-P[i-1]).normalized()
        o = t.cross(U).normalized()
        rings.append([bm.verts.new(p+o*a+U*b) for a, b in section])
    for i, A in enumerate(rings):
        B = rings[(i+1) % len(rings)]
        for k in range(len(section)):
            j = (k+1) % len(section)
            bm.faces.new((A[k], A[j], B[j], B[k]))
    return K._object(name, bm, mat)


# ---------------------------------------------------------------- boxes

@K.model
def storage_box(width=.2474, depth=.2565, rim=.0575, cover=.1428, top=.0664, edge=.079, wall=.0026, rgb=(.86, .47, .29),
                rough=.42, inside=None, top_rgb=None):
    """Open tray whose rear half lies under a tray-like lid. Origin on the table under the middle of its front, the rear towards +y.
    The lid is `cover` deep and overhangs the partition below it; two shallow thumb-moon recesses hold cups."""
    mat = K.material('storage_plastic', rgb, rough)
    inner = K.material('storage_inside', inside, rough) if inside else mat
    cap = K.material('storage_top', top_rgb, rough) if top_rgb else mat
    w, part = width/2-.0008, depth-cover+.016            # the partition stands a little behind the lid's edge
    body = K.extrude('tray', K.rounded_rect((-w, 0), (w, depth-.001), .005, 5), 0, rim, mat, .0012, 2)
    for y0, y1 in ((wall, part), (part+wall, depth-.001-wall)):
        hole = K.extrude('hollow', K.rounded_rect((-w+wall, y0), (w-wall, y1), .0035, 4), .0032, rim+.01, inner)
        K.cut(body, hole)
    K.bevel(body, .0007, 2, 50)
    for x in (-1, 1):                                    # feet
        for y in (.018, depth-.019):
            K.join(body, K.move(K.revolve('foot', [(0, -.0008), (.0045, -.0008), (.005, -.0003), (.005, .001), (0, .001)], mat, 20), (x*(w-.018), y, 0)))
    K.move(body, (0, 0, .0008))
    # The lid: a plate with a round front edge and a rim on the other three sides.
    y0, h, t = depth-cover, width/2, .0030
    side = K.smooth([(y0+.0005, top+.0003), (y0+.0012, top+.0050), (y0+.0050, edge-.0025), (y0+.0110, edge), (y0+.030, edge)], 4)
    prof = [(y0-.0004, rim+.0010)]+[(p[0], p[1]) for p in side]+[(depth, edge), (depth, rim+.0010)]
    lid = K.extrude('lid', prof, -h, h, cap, axes='yzx')
    K.cut(lid, K.extrude('well', K.rounded_rect((-h+t, y0-.02), (h-t, depth-t), .004, 5), top, edge+.02, cap))
    lip = K.sweep('lip', [(-h+.0004, y0+.0030, 0), (h-.0004, y0+.0030, 0)],
                  [(z, y) for y, z in K.rounded_rect((-.0034, rim+.0012), (.0034, top+.0002), .0026, 4)][::-1], cap,
                  (0, 0, 1))
    K.join(lid, lip)
    for x in (-1, 1):                                    # recesses, deepest at the back: only a moon of their wall shows
        disc = K.revolve('moon', [(0, 0), (.0378, 0), (.0385, .0006), (.0387, .03), (0, .03)], cap, 72)
        K.cut(lid, K.move(disc, (x*.056, depth-.060, top-.0006), (-3., 0, 0)))
    K.bevel(lid, .0010, 2, 50)
    return [body, K.move(lid, (0, 0, .0002))]


@K.model
def tray_case(width=.188, depth=.252, height=.085, out=.197, rim=.060, tray=.170, wall=.0030, split=.60):
    """White desk box with round upright corners and a deep tray pulled out. Origin on the table under the middle of the sleeve's front,
    the rear towards +y. Its grey top lies in a white rim: a flat front part, then a step down to two shallow round recesses."""
    white, grey = K.material('case_white', (.86, .865, .855), .38), K.material('case_grey', (.52, .515, .53), .48)
    w, r = width/2, .016
    sleeve = K.extrude('sleeve', K.rounded_rect((-w, 0), (w, depth), r, 7), 0, height, white, .0022, 3)
    K.cut(sleeve, K.box('mouth', (-tray/2-.0014, -.02, wall), (tray/2+.0014, depth-wall, rim+wall+.0040), white))
    K.cut(sleeve, K.extrude('inset', K.rounded_rect((-w+.0038, .0038), (w-.0038, depth-.0038), r-.003, 7), height-.0022, height+.01, grey))
    y = .0038+split*(depth-.0076)                        # the step, a wide shallow bow
    bow = [(x, y+.012*(1-(x/w)**2)) for x in np.linspace(-w+.006, w-.006, 21)]
    K.cut(sleeve, K.extrude('low',
                            bow+[(w-.006, depth-.012), (w-.016, depth-.006), (-w+.016, depth-.006), (-w+.006, depth-.012)],
                            height-.0042, height+.01, grey))
    for x in (-1, 1):
        disc = K.revolve('moon', [(0, 0), (.0350, 0), (.0358, .0006), (.0360, .03), (0, .03)], grey, 64)
        K.cut(sleeve, K.move(disc, (x*.042, depth-.052, height-.0056), (-2., 0, 0)))
    a, back = tray/2, depth-wall-.004
    box = K.extrude('tray', K.rounded_rect((-a, -out), (a, back), .0045, 5), wall+.0004, wall+rim, white, .0007, 2)
    K.cut(box, K.extrude('hollow', K.rounded_rect((-a+.0026, -out+.0040), (a-.0026, back-.0026), .004, 5), wall+.0032, wall+rim+.02, white))
    return [sleeve, box]


@K.model
def keyboard(size=(.445, .150), rake=.012):
    """Black full-size keyboard, the long side along x, the space bar towards -y; it stands higher at the back."""
    case, cap = K.material('keyboard_case', (.040, .042, .048), .42), K.material('keyboard_cap', (.060, .063, .072), .55)
    w, d = size[0]/2, size[1]/2
    at = lambda y: .012+rake*(y+d)/(2*d)
    body = K.extrude('case', [(-d, 0), (d, 0), (d, at(d)-.001), (d-.004, at(d)), (-d+.006, at(-d)), (-d, at(-d)-.006)], -w, w, case, .0016, 2, axes='yzx')
    p, rows = .0190, []
    main = [[1.]*13+[2.], [1.5]+[1.]*12+[1.5], [1.75]+[1.]*11+[2.25], [2.25]+[1.]*10+[2.75], [1.25, 1.25, 1.25, 6.25, 1.25, 1.25, 1.25, 1.25]]
    for i, row in enumerate(main):
        x, y = -w+.012, .034-i*p
        for k in row:
            rows.append((x, y, k))
            x += k*p
        x = -w+.012+15.25*p
        rows += [(x+j*p, y, 1.) for j in range(3) if i < 2 or i == 4 or (i == 3 and j == 1)]
        rows += [(x+3.25*p+j*p, y, 1.) for j in range(4)]
    rows += [(-w+.012+(k+(k > 0)+.5*((k > 4)+(k > 8)))*p, .034+1.35*p, 1.) for k in range(13)]
    for x, y, k in rows:
        z = at(y)
        K.join(body, K.move(K.box('key', (x+.0010, -p/2+.0010, -.0010), (x+k*p-.0010, p/2-.0010, .0052), cap, .0014, 1),
                            (0, y, z), (np.degrees(rake/(2*d)), 0, 0)))
    return [body]


@K.model
def board_eraser(width=.0683, length=.136, plate=.009, felt=.021):
    """Whiteboard eraser standing on its short side: a white plate with round ends, its back towards +y, and black felt in front of it.
    Origin in the middle of it."""
    white, black = K.material('eraser_white', (.88, .89, .86), .42), K.material('eraser_felt', (.012, .012, .015), .95)
    w, h, t = width/2, length/2, (plate+felt)/2
    back = K.extrude('plate', K.rounded_rect((-w, -h), (w, h), .009, 6), t-plate, t, white, .0024, 3, axes='xzy')
    pad = K.extrude('felt', K.rounded_rect((-w+.0010, -h+.004), (w-.0010, h-.004), .008, 6), -t, t-plate-.0002, black, .0030, 3, axes='xzy')
    return [K.join(back, pad)]


@K.model
def wheeled_board(x0=-.045, x1=1.15, height=1.02, floor=-.74, bar=.024, rail=.024):
    """Clean whiteboard in a black frame on a wheeled stand, facing -y. The board's face is the plane y = 0, the top of its lower rail z = 0."""
    white, black = K.material('board_clean', (.80, .82, .83), .13), K.material('board_frame', (.030, .031, .035), .38)
    wheel, b = K.material('board_castor', (.09, .09, .10), .5), bar/2
    parts = [K.box('panel', (x0+b, .0002, -.004), (x1-b, .014, height+.004), white)]
    bars = dict(low=((x0+b+.0003, -.004, -rail), (x1-b-.0003, .022, -.0043)), top=((x0+b+.0003, -.004, height+.0043), (x1-b-.0003, .022, height+bar)))
    for i, x in enumerate((x0, x1)):
        bars[f'post_{i}'] = ((x-b, -.004, floor+.09), (x+b, .022, height+bar))
        bars[f'leg_{i}'] = ((x-.016, -.30, floor+.062), (x+.016, .30, floor+.0897))
        for j, y in enumerate((-.27, .27)):
            parts.append(K.move(K.revolve(f'castor_{i}{j}', [(0, -.010), (.025, -.010), (.029, -.007), (.029, .007), (.025, .010), (0, .010)], wheel, 28),
                                (x, y, floor+.0295), (0, 90, 0)))
    bars['cross'] = ((x0+b+.0003, 0, floor+.25), (x1-b-.0003, .020, floor+.272))
    return parts+[K.box(n, lo, hi, black, .002, 2) for n, (lo, hi) in bars.items()]


@K.model
def marker_cup(width=.076, depth=.071, height=.095, plate=.030, wall=.0022):
    """White plastic cup for a whiteboard: flat behind, round in front, with a back plate that rises above its rim.
    Origin at the bottom, in the middle of its flat back; it stands out to -y."""
    white, w, b = K.material('cup_plastic', (.84, .85, .86), .42), width/2, .026

    def outline(e):
        a, c = w-e, depth-b-e
        return [(a, -.0004-e), (a, -b)]+[(a*cos(pi*k/24), -b-c*sin(pi*k/24)) for k in range(1, 24)]+[(-a, -b), (-a, -.0004-e)]
    cup = K.extrude('cup', outline(0)[::-1], 0, height, white, .0010, 2)
    K.cut(cup, K.extrude('hollow', outline(wall)[::-1], .0030, height+.02, white))
    back = [(-w+.0012, .012), (w-.0012, .012),
            (w-.0012, height+plate*.3)]+[((w-.0012)*cos(pi*k/20), height+plate*(.3+.7*sin(pi*k/20))) for k in range(1, 20)]+[(-w+.0012, height+plate*.3)]
    K.join(cup, K.extrude('back', back, -.0032, -.0003, white, .0007, 1, axes='xzy'))
    return [cup]


@K.model
def board_marker(rgb=(.045, .05, .055), r=.01015, length=.140, tag='black'):
    """Capped whiteboard marker standing along z: cap at the bottom, a white barrel with faint print, a coloured plug on top. Origin in its middle."""
    ink, white = K.material('board_marker_'+tag, rgb, .30), K.material('board_marker_barrel', (.86, .87, .87), .32)
    grey = K.material('board_marker_print', (.38, .40, .44), .4)
    a, c, p = length/2, -length/2+.044, length/2-.017      # half length, the cap's lip, the plug's seam
    prof = [(0, -a), (r*.62, -a), (r*.74, -a+.0010), (r*.86, -a+.012), (r*.98, c-.012), (r*.98, c-.0004), (r*.93, c), (r*.93, c+.0006)]
    prof += [(r*.93, c+(p-c)*k/8) for k in range(1, 8)]+[(r*.94, p-.0006), (r*.985, p), (r, p+.0010), (r, a-.0055),
            (r*.95, a-.0024), (r*.82, a-.0004), (r*.40, a), (r*.36, a-.0010), (0, a-.0010)]
    pen = K.revolve('marker', prof, ink, 40)
    K.paint(pen, white, lambda q, n: c < q.z < p)
    K.paint(pen, grey, lambda q, n: c+(p-c)*.13 < q.z < c+(p-c)*.62 and abs(q.x) < r*.42 and q.y < 0 and (q.x*1e4 % 9) > 3)
    return [pen]


# ---------------------------------------------------------------- tools

@K.model
def scissors(scale=1.22):
    """Small household scissors, closed, lying in the xy plane with the tip towards +y; the origin is between the inner bars of the
    finger loops, where jaws that stand in the loops close on them."""
    steel, screw = K.material('scissor_steel', (.80, .81, .82), .24, .85), K.material('scissor_screw', (.62, .63, .65), .30, .9)
    deep, light = K.material('scissor_blue', (.10, .36, .78), .38), K.material('scissor_grip', (.36, .62, .88), .5)
    blade = [(3.2, 16), (8.4, 16), (8.2, 29), (6.4, 37), (4.9, 42), (4.6, 50), (3.3, 61), (1.9, 70), (1.1, 73.2), (.2, 74),
             (-.6, 73.4), (-1.4, 69), (-2.8, 60), (-4.2, 50), (-4.8, 44.5), (-3.6, 41.2), (-1.6, 37.8), (.6, 33), (1.6, 26)]
    halves = []
    for s, z0, z1 in ((1, -.02, 1.35), (-1, -1.35, .02)):
        out = [(s*x/1e3, y/1e3) for x, y in blade]
        halves.append(K.extrude('blade', out if s > 0 else out[::-1], z0/1e3, z1/1e3, steel, .00022, 1))
    body = K.join(*halves)
    K.join(body, K.move(K.revolve('screw', [(0, -.0020), (.0017, -.0020), (.0021, -.0017), (.0021, .0017), (.0017, .0021), (0, .0021)], screw, 24),
                        (0, .040, 0)))
    slot = K.box('slot', (-.003, .0397, .0018), (.003, .0403, .003), screw)
    K.cut(body, slot)
    loop = [(6.4, 21), (6.0, 13), (5.4, 5), (4.6, -5), (3.6, -15), (3.5, -22), (5.4, -29), (10.0, -33.2), (16.0, -33.0),
            (21.6, -28.6), (25.4, -20), (27.0, -9), (25.8, 2), (21.5, 11.5), (15.0, 18.0), (9.8, 22.4)]
    path = K.smooth(loop, 4, closed=True)
    section = [(.0026*abs(cos(a))**.8*(1 if cos(a) > 0 else -1), .0036*abs(sin(a))**.8*(1 if sin(a) > 0 else -1)) for a in [2*pi*k/14 for k in range(14)]]
    for s in (1, -1):
        pts = [(s*p[0]/1e3, p[1]/1e3, 0) for p in path]
        grip = ring('grip', pts if s > 0 else pts[::-1], section, deep)
        neck = K.extrude('neck', [(s*x/1e3, y/1e3) for x, y in [(2.7, 12), (8.8, 12), (14.8, 17.4), (12.2, 22.0),
                                   (10.3, 27), (8.8, 31.2), (6.2, 32.2), (3.8, 27.5),
                                   (2.9, 22)]][::s], -.0036, .0036, deep, .0014, 3)
        K.join(grip, neck)
        stop = K.box('stop', (min(s*.0004, s*.0045), .0150, -.0020), (max(s*.0004, s*.0045), .0186, .0020), deep, .0006, 2)
        K.join(grip, stop)

        def outer(c, n, s=s):                            # the grip's softer, paler outside
            x, y = s*c.x*1e3, c.y*1e3
            inner = np.interp(y, [-33, -22, -5, 12, 22, 32], [9, 4.4, 5.6, 7.0, 7.6, 8.0])
            return x > inner and abs(n.z) > -.5
        K.paint(grip, light, outer)
        K.join(body, grip)
    return sized([body], scale)


# ---------------------------------------------------------------- the loft

def _ribbed(path):
    """Frosted glass with fine horizontal ribs."""
    n = 1024
    y = np.mgrid[0:n, 0:n][0]/n
    t = .5+.5*np.sin(2*pi*64*y)
    return T._save(path, T._mix([.56, .70, .71], [.74, .85, .85], np.clip(.75*t+.3*T._noise(n, n, (3, 2), 4), 0, 1)))


def _wall(kind, i, a, b, h):
    """One wall along x from a to b with its face at y = 0, looking towards -y. Solid behind."""
    paint = K.material('loft_paint', (.87, .885, .89), .85)
    white, dark = K.material('loft_trim', (.90, .91, .91), .45), K.material('loft_frame', (.075, .08, .085), .4)
    if kind == 'glass':                                  # partition: framed frosted panes
        pane = K.material('ribbed_glass', rough=.16, image=_ribbed(K.TEX/'ribbed_glass.jpg'))
        n = max(1, round((b-a)/1.15))
        w, parts = (b-a)/n, [K.box(f'wall_{i}_top', (a-.12, 0, 1.62), (b+.12, .12, h+.06), paint)]
        for k in range(n):
            parts.append(K.box_uv(K.box(f'pane_{i}{k}', (a+k*w+.0202, .02, GROUND+.0802), (a+(k+1)*w-.0202, .045, 1.5698), pane), 1.0))
        for k in range(n+1):
            x = min(max(a+k*w, a+.02), b-.02)
            parts.append(K.box(f'stile_{i}{k}', (x-.02, 0, GROUND+.0002), (x+.02, .06, 1.6198), white, .003, 2))
        for k, (z0, z1) in enumerate(((GROUND+.0002, GROUND+.08), (1.57, 1.6198))):
            for m in range(n):
                parts.append(K.box(f'sill_{i}{k}{m}', (a+m*w+(.0402 if m == 0 else .0202), .004, z0),
                                   (a+(m+1)*w-(.0402 if m == n-1 else .0202), .056, z1), white, .003, 2))
        return parts
    if kind == 'brick':
        from models.office import _old_brick
        return [K.box_uv(K.box(f'wall_{i}', (a-.15, 0, GROUND), (b+.15, .15, h+.06),
                               K.material('loft_brick', rough=.6, image=_old_brick(K.TEX/'loft_brick.jpg'))), 1.04)]
    wall = K.box(f'wall_{i}', (a-.15, 0, GROUND), (b+.15, .15, h+.06), paint)
    parts = []
    if kind == 'windows':
        day = K.material('loft_day', (.86, .93, .92), .3, emit=1.5)
        n = max(1, int((b-a)/1.9))
        for k in range(n):
            c = a+(k+.5)*(b-a)/n
            x0, x1, z0, z1 = c-.72, c+.72, -.10, 1.62
            K.cut(wall, K.box('hole', (x0, -.05, z0), (x1, .10, z1), paint))
            fr = K.box(f'frame_{i}{k}', (x0+.0002, .03, z0+.0002), (x1-.0002, .07, z1-.0002), dark)
            for p, q, u, v in ((x0+.05, c-.025, z0+.05, .55), (c+.025, x1-.05, z0+.05, .55), (x0+.05, c-.025, .60, z1-.05), (c+.025, x1-.05, .60, z1-.05)):
                K.cut(fr, K.box('light', (p, 0, u), (q, .1, v), dark))
            parts += [fr, K.box(f'day_{i}{k}', (x0+.002, .0705, z0+.002), (x1-.002, .080, z1-.002), day)]
    skirt = K.box(f'skirting_{i}', (a+.02, -.012, GROUND+.0002), (b-.02, -.0003, GROUND+.07), K.material('loft_skirting', (.22, .20, .19), .6), .002, 2)
    return [wall, skirt]+parts


def _walnut_boards(path, rows=9):
    """Red-brown laminate boards with strong dark figure. One image covers 1.45 m."""
    n, r = 2048, np.random.default_rng(11)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    fx = (x/n+r.random(rows)[row]) % 1
    grain, streak = T._noise(n, n, (420, 8), 3), T._noise(n, n, (40, 6), 5)
    b = T._mix([.13, .070, .045], [.36, .215, .140], np.clip(.35*r.random(rows)[row]+1.1*(streak-.25), 0, 1))*(.86+.28*grain)[..., None]
    edge = np.minimum(np.minimum(fx, 1-fx)*n, np.minimum(y/n*rows % 1, 1-y/n*rows % 1)*n/rows)
    return T._save(path, T._mix([.10, .055, .035], b, np.clip(edge/2.5, 0, 1)))


@K.model
def storage_hall(x0=-2.4, x1=2.8, y0=-2.6, y1=2.4, h=2.35, floor='planks', back='plain', left='plain', right='plain', front='plain'):
    """Recording hall. Each wall is plain, brick, glass or windows; the floor is planks, walnut boards or concrete."""
    tone = dict(planks=.45, walnut=.32, concrete=.35, marble=.2, epoxy=.22)[floor]
    if floor == 'epoxy':
        image = None
    elif floor == 'planks':
        from models.household import grey_planks
        image = grey_planks(K.TEX/'grey_planks.jpg')
    elif floor == 'walnut':
        image = _walnut_boards(K.TEX/'walnut_boards.jpg')
    else:
        image = getattr(T, floor)(K.TEX/f'{floor}.jpg')
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, GROUND-.1), (x1+.2, y1+.2, GROUND), K.material(f'loft_{floor}', (.38, .47, .45), tone, image=image)),
                      1.45 if floor in ('planks', 'walnut') else 2.4)]
    cx, cy = (x0+x1)/2, (y0+y1)/2
    for i, (kind, at, turn, half) in enumerate(((back, (cx, y1, 0), 0, (x1-x0)/2), (left, (x0, cy, 0), 90, (y1-y0)/2),
            (front, (cx, y0, 0), 180, (x1-x0)/2), (right, (x1, cy, 0), -90, (y1-y0)/2))):
        parts += [K.move(p, at, (0, 0, turn)) for p in _wall(kind, i, -half, half, h)]
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps(((cx-1.2, cy-.2), (cx+.1, cy-.5), (cx+1.4, cy-.2), (cx-.6, cy-1.7), (cx+.8, cy-1.7)), h)


@K.model
def rose_vase(height=.205, r=.036, petals=(.93, .72, .64), accent=(.90, .45, .42)):
    """Tall white vase with twisted flutes and a bunch of artificial roses."""
    china, green = K.material('fluted_china', (.92, .94, .94), .25), K.material('rose_leaf', (.27, .42, .22), .7)
    n, loops = 96, []
    outline = K.smooth([(.62, 0), (.80, .06), (1., .32), (.93, .58), (.62, .86), (.60, 1.)], 5)
    for f, z in outline:
        loops.append([(r*(f+.035*cos(12*a+7*z))*cos(a), r*(f+.035*cos(12*a+7*z))*sin(a), z*height) for a in [2*pi*k/n for k in range(n)]])
    for f, z in ((.54, 1.), (.50, .90), (.46, .72)):
        loops.append([(r*f*cos(a), r*f*sin(a), z*height+(.0005 if z == 1. else 0)) for a in [2*pi*k/n for k in range(n)]])
    parts = [K.loft('vase', loops, china)]
    for i, (a, q, z) in enumerate(((.3, .030, .062), (1.6, .034, .050), (2.9, .031, .066), (4.2, .034, .048), (5.4, .030, .058), (0, 0, .090))):
        tone = K.material('rose_accent', accent, .8) if i == 5 else K.material('rose', petals, .8)
        x, y, z = q*cos(a), q*sin(a), height+z
        stem = K.sweep(f'stem_{i}',
                       K.smooth([(.006*cos(a), .006*sin(a), .74*height), (.008*cos(a), .008*sin(a), height), (x*.8, y*.8, z-.022), (x, y, z-.012)], 4),
                       K.circle(.0012, 8), green, (0, 1, 0))
        parts.append(stem)
        for layer, (R, b) in enumerate(((.0205, .010), (.0145, .0125), (.0085, .0145))):   # cupped, wavy rings of petals, one inside the other
            m, rings = 40, []
            for f, u in ((.30, -.0115+layer*.004), (.80, -.007+layer*.004), (1., .001), (1.02, b-.004), (.90, b-.004),
                         (.84, .002), (.60, -.004+layer*.004), (.24, -.0065+layer*.004)):
                rings.append([(R*f*(1+.07*sin(5*t+layer))*cos(t), R*f*(1+.07*sin(5*t+layer))*sin(t),
                               u+(.0018*sin(5*t+layer) if u > 0 else 0)) for t in [2*pi*k/m for k in range(m)]])
            parts.append(K.move(K.loft(f'petals_{i}{layer}', rings, tone), (x, y, z), (18*sin(-a)*(q > 0), 18*cos(a)*(q > 0), 0)))
    for i in range(8):                                   # leaves
        a = 2*pi*i/8+.4
        line = [(.012*cos(a), .012*sin(a), height+.012), (.030*cos(a), .030*sin(a), height+.026), (.047*cos(a), .047*sin(a), height+.018+.008*(i % 3))]
        loops = []
        for p, w in zip(K.smooth(line, 4), (.0015, .007, .011, .0135, .0135, .012, .0085, .005, .0008)):
            t = (-sin(a), cos(a))
            loops.append([(p[0]-t[0]*w, p[1]-t[1]*w, p[2]+.25*w), (p[0], p[1], p[2]-.0008), (p[0]+t[0]*w, p[1]+t[1]*w, p[2]+.25*w), (p[0], p[1], p[2]+.0008)])
        parts.append(K.loft(f'leaf_{i}', loops, green))
    return parts


def _honey(path):
    """Oiled wood in long pale-orange strips."""
    n = 2048
    y = np.mgrid[0:n, 0:n][0]
    tone = np.random.default_rng(4).random(14)[y*14//n]
    grain = T._noise(n, n, (260, 4), 4)
    return T._save(path, T._mix([.70, .52, .29], [.86, .70, .44], np.clip(.35*tone+.75*(grain-.15)+.25*(T._noise(n, n, (5, 2), 3)-.5), 0, 1)))


@K.model
def oiled_table(r=.45, legs='column'):
    """Round table with an oiled wooden top, on a steel column or on four splayed wooden legs."""
    wood = K.material('honey_wood', rough=.34, image=_honey(K.TEX/'honey_wood.jpg'))
    top = K.box_uv(K.extrude('table_top', K.circle(r, 144), -.022, 0, wood, .004, 3), 1.1)
    if legs == 'column':
        steel = K.material('table_steel', (.82, .83, .83), .35, .3)
        foot = [(0, GROUND), (.23, GROUND), (.23, GROUND+.006), (.20, GROUND+.012), (.036, GROUND+.022),
                (.031, GROUND+.030), (.031, -.050), (.036, -.036), (.15, -.0272), (.15, -.0221), (0, -.0221)]
        return [top, K.revolve('table_foot', foot, steel, 64)]
    parts, stretch = [top], K.extrude('shelf', K.circle(r*.55, 96), GROUND+.255, GROUND+.270, wood, .003, 2)
    for i in range(4):
        a = pi/4+i*pi/2
        c, s_ = cos(a), sin(a)
        path = [(c*(r*.62), s_*(r*.62), -.0222), (c*(r*.88), s_*(r*.88), GROUND+.0002)]
        leg = K.revolve('leg', [(0, 0), (.0110, 0), (.0170, 1), (0, 1)], wood, 24)
        for v in leg.data.vertices:
            f = v.co.z
            v.co.x += path[1][0]*(1-f)+path[0][0]*f
            v.co.y += path[1][1]*(1-f)+path[0][1]*f
            v.co.z = path[1][2]*(1-f)+path[0][2]*f
        if i == 0:
            frame = K.join(stretch, leg)
        else:
            K.join(frame, leg)
    return parts+[frame]


@K.model
def utility_knife(width=.0276, thick=.0150):
    """Snap-off utility knife lying on its back, tip towards +y, blade drawn in. The origin is on the table, 27 mm behind the front of
    its yellow grip, whose rear end has an eyelet on the -x side."""
    yellow, black = K.material('knife_yellow', (.91, .68, .09), .38), K.material('knife_black', (.05, .055, .06), .4)
    steel, hole = K.material('knife_blade', (.70, .71, .74), .28, .8), K.material('knife_eyelet', (.45, .24, .05), .6)
    w, h = width/2, thick
    outline = [(w-.0035, .0275), (6.4e-3, .0275), (-6.4e-3, .0275), (-w+.0035, .0275), (-w+.0012, .0225), (-w, .014), (-w, -.066)]
    outline += [(-w-.0010, -.0675), (-w-.0045, -.0705), (-w-.0060, -.0760), (-w-.0058, -.0840), (-w-.0035, -.0895),
                (-w+.0010, -.0920), (-.0064, -.0920), (-.0064, -.0775), (w-.0012, -.0775), (w, -.0762), (w, .014),
                (w-.0012, .0225)]
    grip = K.extrude('grip', outline, 0, h, yellow, .0022, 4)
    K.cut(grip, K.move(K.revolve('eyelet', [(0, -.01), (.0021, -.01), (.0021, .03), (0, .03)], hole, 24), (-w-.0012, -.0800, 0)))
    for y, turn in ((.0032, 0), (-.0115, 22), (-.034, 22)):         # moulded lines across the grip
        for s in (-1, 1):
            K.cut(grip, K.move(K.box('line', (-.0030, -.0002, -.0006), (.0030, .0002, .004), yellow), (s*(w-.0022), y, h), (0, 0, -s*turn)))
    K.cut(grip, K.box('channel', (-.0063, -.10, .0050), (.0063, .04, .03), black))
    nose = K.extrude('nose',
                     [(-.0092, .0200), (.0092, .0200), (.0092, .0425), (.0080, .0438), (-.0070, .0475), (-.0088, .0468)],
                     .0022, h-.0020, black, .0010, 2)
    K.cut(nose, K.box('channel', (-.0063, 0, .0050), (.0063, .06, .03), black))
    K.join(grip, nose)
    core = K.box('core', (-.0066, -.0905, .0040), (.0066, .0440, .0112), black, .0006, 2)
    K.join(grip, core)
    # The blade and its toothed rail lie in the channel, a little below the grip.
    right = [(.0061, -.0440)]
    for k in range(10):
        y = -.0420+.0047*k
        right += [(.0061, y), (.0046, y), (.0046, y+.0019), (.0061, y+.0019)]
    right += [(.0061, .0062)]
    rail = K.extrude('rail', right+[(-x, y) for x, y in right[::-1]], .0108, .0124, steel)
    blade = K.extrude('blade', [(-.0043, .0050), (.0043, .0050), (.0043, .0412), (-.0043, .0440)], .0106, .0126, steel)
    K.join(rail, blade)
    K.join(grip, rail)
    slide = K.box('slider', (-.0050, -.0530, .0105), (.0050, -.0455, .0142), black, .0012, 2)
    K.join(grip, slide)
    return [grip]


def _butter(path):
    """Pale yellow wood with a soft grain."""
    n = 1024
    return T._save(path, T._mix([.83, .72, .42], [.92, .83, .55], np.clip(.25+.8*(T._noise(n, n, (150, 3), 4)-.2), 0, 1)))


@K.model
def butter_table(size=(.63, .61), r=.045):
    """Small pale yellow table with round corners and white legs. Origin on its top in the middle."""
    x, y = size[0]/2, size[1]/2
    top = K.extrude('butter_top', K.rounded_rect((-x, -y), (x, y), r, 10), -.022, 0,
                    K.material('butter_wood', rough=.35, image=_butter(K.TEX/'butter_wood.jpg')), .003, 3)
    white = K.material('butter_legs', (.88, .89, .89), .4)
    return [K.box_uv(top, .7)]+[K.box(f'leg_{i}', (a*(x-.07)-.018, b*(y-.07)-.018, -.74),
                     (a*(x-.07)+.018, b*(y-.07)+.018, -.0222), white, .003,
                     2) for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]


@K.model
def taped_table(x0=-.50, x1=.42, y0=.13, y1=.78):
    """White plastic table with a border of black tape and two taped squares."""
    m = 2400
    k = m/(x1-x0)
    im = Image.new('RGB', (m, round(k*(y1-y0))), (232, 236, 236))
    d = ImageDraw.Draw(im)

    def line(*pts, w=.0035):
        d.line([(k*(x-x0), k*(y1-y)) for x, y in pts], fill=(24, 25, 27), width=round(w*k), joint='curve')
    a, b, c, e = x0+.068, x1-.045, y0+.047, y1-.040
    line((a, c), (b, c), (b, e), (a, e), (a, c), (b, c), w=.005)
    line((a, e-.035), (b-.03, e-.035), (b-.03, c+.12))
    for x, y, s in ((x0+.14, y0+.105, .10), (x0+.215, y0+.170, .055)):
        line((x, y), (x+s, y), (x+s, y+s*.75), (x, y+s*.75), (x, y), (x+s, y), w=.0028)
    im.save(K.TEX/'taped_table.png')
    white, leg = K.material('taped_white', (.91, .925, .925), .3), K.material('taped_leg', (.88, .88, .87), .4)
    top = K.extrude('table_top', K.rounded_rect((x0, y0), (x1, y1), .045, 10), -.028, 0, white, .003, 3)
    K.paint(top, K.material('taped_top', rough=.3, image=K.TEX/'taped_table.png'), lambda c, n: n.z > .99)
    K.fit_uv(top, (x0, y0), (x1, y1))
    parts = [top]
    for i, (x, y) in enumerate(((x0+.07, y0+.07), (x1-.07, y0+.07), (x0+.07, y1-.07), (x1-.07, y1-.07))):
        parts.append(K.box(f'leg_{i}', (x-.018, y-.018, GROUND), (x+.018, y+.018, -.0282), leg, .004, 2))
    for i, y in enumerate((y0+.07, y1-.07)):
        parts.append(K.box(f'rail_{i}', (x0+.0885, y-.012, -.075), (x1-.0885, y+.012, -.0282), leg, .002, 2))
    return parts


@K.model
def cabinet(size=(.80, .45, 1.55), rgb=(.70, .72, .73)):
    """Grey two-door metal cupboard. Origin on the floor under its middle, doors towards -y."""
    w, d, h = size
    grey, dark = K.material('cabinet_grey', rgb, .45), K.material('cabinet_dark', (.10, .10, .11), .5)
    parts = [K.box('body', (-w/2, -d/2, .03), (w/2, d/2, h), grey, .004, 2), K.box('plinth', (-w/2+.02, -d/2+.02, 0), (w/2-.02, d/2-.02, .0298), dark)]
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'door_{i}', (min(s*.0015, s*(w/2-.004)), -d/2-.018, .04), (max(s*.0015, s*(w/2-.004)), -d/2-.0003, h-.006), grey, .003, 2))
        parts.append(K.box(f'pull_{i}', (s*.035-.008, -d/2-.030, h*.52), (s*.035+.008, -d/2-.0182, h*.62), dark, .003, 2))
    return parts


@K.model
def drawer_box(width=.150, depth=.255, height=.054, fascia=.0255, out=.172, wall=.0024, rgb=(.27, .355, .385), inside=(.045, .048, .052)):
    """Narrow desktop box with its drawer pulled out. Origin on the table under the middle of the sleeve's front, the rear towards +y.
    Two shallow round recesses in a row on its top show as moons."""
    shell, black = K.material('drawer_sleeve', rgb, .45), K.material('drawer_black', inside, .3)
    w = width/2
    sleeve = K.box('sleeve', (-w, 0, 0), (w, depth, height), shell, .0022, 3)
    K.cut(sleeve, K.box('mouth', (-w+wall, -.02, wall), (w-wall, depth-wall, height-fascia), black))
    K.cut(sleeve, K.box('attic', (-w+wall, wall, height-fascia-.002), (w-wall, depth-wall, height-.0045), black))
    for y in (.082, .190):
        disc = K.revolve('moon', [(0, 0), (.0318, 0), (.0325, .0006), (.0327, .03), (0, .03)], shell, 64)
        K.cut(sleeve, K.move(disc, (0, y, height-.0008), (-2.4, 0, 0)))
    a, z0, z1 = w-wall-.0010, wall+.0003, height-fascia-.0012
    drawer = K.extrude('drawer', K.rounded_rect((-a, -out), (a, depth-out-.006), .003, 4), z0, z1, black, .0006, 2)
    K.cut(drawer, K.extrude('hollow', K.rounded_rect((-a+wall, -out+wall), (a-wall, depth-out-.006-wall), .003, 4), z0+.0024, z1+.01, black))
    front = K.box('front', (-w+.001, -out-.0034, .0008), (w-.001, -out+.0006, z1+.0012), shell, .0010, 2)
    K.join(drawer, front)
    return [sleeve, drawer]


@K.model
def stone_table(half=(.33, .43), power=3.6):
    """Low table with a barrel-shaped grey stone top on slim black legs."""
    n = 1024
    f = .5*T._noise(n, n, (5, 5), 6)+.5*T._noise(n, n, (24, 24), 4)
    stone = K.material('table_stone', rough=.3, image=T._save(K.TEX/'table_stone.jpg', T._mix([.60, .60, .59], [.80, .80, .79], np.clip(1.6*(f-.2), 0, 1))))
    top = K.box_uv(K.extrude('table_top', K.oval(0, 0, half[0], half[1], half[1], power, 160), -.016, 0, stone, .004, 3), .9)
    dark, parts = K.material('table_iron', (.06, .06, .065), .45, .2), [top]
    frame = K.box('frame', (-half[0]*.62, -half[1]*.62, -.040), (half[0]*.62, half[1]*.62, -.0162), dark, .002, 2)
    for x in (-1, 1):
        for y in (-1, 1):
            leg = K.revolve('leg', [(0, 0), (.010, 0), (.016, 1), (0, 1)], dark, 20)
            for v in leg.data.vertices:
                f = v.co.z
                v.co.x += x*half[0]*(.76-.18*f)
                v.co.y += y*half[1]*(.76-.18*f)
                v.co.z = GROUND+(-.030-GROUND)*f
            K.join(frame, leg)
    return parts+[frame]


def _iodophor(path):
    """Wrap-around label of a small medicine bottle, base at the bottom: red foot, white panel of fine print, red flags, brown glass above."""
    w, h = 1536, 900                                     # covers the bottle's lowest 60 mm
    im = Image.new('RGB', (w, h), (196, 46, 14))
    d, y = ImageDraw.Draw(im), lambda z: h-z/60*h
    d.rectangle((0, 0, w, y(50)), fill=(46, 12, 10))
    d.rectangle((0, y(50), w, y(48.6)), fill=(150, 16, 34))
    for x0 in (90, 860):
        d.rectangle((x0, y(48.6), x0+590, y(17.5)), fill=(232, 228, 224))
        d.polygon([(x0-70, y(36)), (x0+8, y(28)), (x0-70, y(20))], fill=(186, 18, 28))
        for i in range(7):
            d.line((x0+70, y(39)+i*26, x0+520, y(39)+i*26), fill=(150, 140, 146), width=3)
        for i, k in enumerate((70, 190, 300, 400, 520)):
            d.line((x0+k, y(39), x0+k, y(39)+156), fill=(150, 140, 146), width=3)
        font = ImageFont.load_default(34)
        d.text((x0+150, y(46.8)), 'POVIDONE IODINE 100 ml', fill=(96, 40, 60), font=font)
        for i in range(9):
            yy = y(27)+i*15
            if yy < y(18.5):
                d.line((x0+40, yy, x0+540-37*(i*5 % 4), yy), fill=(128, 116, 124), width=5)
    im.save(path)
    return path


@K.model
def iodophor(r=.0188, cap=.0135, height=.0945, scale=1.276):
    """Small bottle of antiseptic with a red screw cap. Origin under its base."""
    glass, print_ = K.material('iodine_brown', (.20, .035, .03), .18), K.material('iodine_label', rough=.35, image=_iodophor(K.TEX/'iodophor.png'))
    red = K.material('iodine_cap', (.80, .15, .07), .4)
    prof = [(0, .0014), (r-.006, .0014), (r-.0042, 0), (r-.0022, .0004), (r-.0006, .0018), (r, .0045), (r, .0495),
            (r-.0004, .0530), (r-.0022, .0580), (r-.0056, .0632), (r-.0084, .0662), (.0098, .0682), (.0102, .0690),
            (.0132, .0697), (.0137, .0705), (.0137, .0727), (.0132, .0734), (0, .0734)]
    body = K.revolve('bottle', prof, glass, 96)
    uv = body.data.uv_layers['UVMap'].data
    for f in body.data.polygons:
        for li in f.loop_indices:
            uv[li].uv[1] = min(body.data.vertices[body.data.loops[li].vertex_index].co.z/.060, 1)
    K.paint(body, print_, lambda c, n: c.z < .0525)
    n, loops = 120, []
    for z, q in ((.0736, cap-.0004), (.0742, cap), (height-.0014, cap-.0002), (height-.0004, cap-.0008), (height, cap-.0018)):
        k = .00025 if .074 < z < height-.001 else 0
        loops.append([((q-k*(j % 2))*cos(2*pi*j/n), (q-k*(j % 2))*sin(2*pi*j/n), z) for j in range(n)])
    return sized([body, K.loft('cap', loops, red)], scale)


def _meadow(path):
    """Card with drawn grasses and small hearts."""
    rng = np.random.default_rng(3)
    im = Image.new('RGB', (700, 900), (244, 244, 240))
    d = ImageDraw.Draw(im)
    for i in range(24):
        x, h_ = 40+i*27, int(rng.integers(300, 760))
        d.line((x, 900, x+int(rng.integers(-12, 12)), 900-h_), fill=(60, 62, 66), width=5)
        for k in range(int(rng.integers(1, 5))):
            yy = 900-h_+k*46
            d.ellipse((x-9, yy-14, x+9, yy+14), fill=(70, 72, 78) if (i+k) % 3 else (150, 60, 60))
    im.save(path)
    return path


@K.model
def card_stand(width=.085, height=.105):
    """Printed cards standing in a slotted wooden block."""
    oak = K.box_uv(K.box('block', (-width/2, -.016, 0), (width/2, .016, .028),
                         K.material('stand_wood', rough=.5, image=T.wood(K.TEX/'wood.jpg')), .002, 2), .5)
    K.cut(oak, K.box('slot', (-width/2-.01, -.004, .010), (width/2+.01, .004, .04), oak.data.materials[0]))
    card = K.box('card', (-width/2+.002, -.0036, .0102), (width/2-.002, .0036, height), K.material('card_edge', (.95, .95, .93), .8))
    K.paint(card, K.material('card_print', rough=.7, image=_meadow(K.TEX/'meadow_card.png')), lambda c, n: abs(n.y) > .9)
    K.fit_uv(card, (-width/2+.002, .0102), (width/2-.002, height), (0, 2))
    return [oak, card]


def _black_marble(path):
    """Near-black stone with branching white veins."""
    n, rng = 2048, np.random.default_rng(11)
    base = T._save(path, T._mix([.085, .085, .095], [.165, .165, .18], T._noise(n, n, (7, 7), 6)))
    im = Image.open(base)
    d = ImageDraw.Draw(im)

    def vein(x, y, a, w, l):
        while l > 0 and w > .6:
            step = rng.uniform(14, 34)
            u, v = x+step*cos(a), y+step*sin(a)
            c = int(rng.uniform(170, 238))
            d.line((x, y, u, v), fill=(c, c, c-4), width=max(1, round(w*rng.uniform(.6, 1.3))))
            x, y, a, l, w = u, v, a+rng.normal(0, .16), l-step, w*.988
            if rng.random() < .055:
                vein(x, y, a+rng.choice([-1, 1])*rng.uniform(.4, 1.1), w*.6, l*.5)
    for _ in range(30):
        vein(rng.uniform(0, n), rng.uniform(0, n), rng.choice([.75, .9, 2.3])+rng.normal(0, .2)+pi*rng.integers(0, 2),
             rng.uniform(3, 8), rng.uniform(300, 1300))
    im.save(path, quality=92)
    return path


def _cup_print(path):
    """White card with a small line of grey-green print near the foot."""
    im = Image.new('RGB', (2048, 768), (238, 240, 237))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 40)
    d.text((80, 590), 'please  recycle   ~  250 ml  ~', fill=(120, 132, 124), font=font)
    im.save(path)
    return path


def _twig_print(path):
    """White card with a wreath of thin olive twigs round its lower half."""
    im, rng = Image.new('RGB', (2048, 768), (238, 240, 237)), np.random.default_rng(3)
    d = ImageDraw.Draw(im)
    for k in range(26):
        x, y, a = 2048*k/26, 560+rng.uniform(-50, 50), rng.uniform(-.7, .7)
        for i in range(9):
            q = (x+17*cos(a), y+17*sin(a))
            d.line((x, y, *q), fill=(128, 126, 96), width=5)
            b = a+(1.1 if i % 2 else -1.1)
            d.polygon([q, (q[0]+13*cos(b-.35), q[1]+13*sin(b-.35)), (q[0]+34*cos(b), q[1]+34*sin(b)), (q[0]+13*cos(b+.35), q[1]+13*sin(b+.35))],
                      fill=(150, 146, 108) if i % 3 else (104, 104, 82))
            x, y, a = *q, a+rng.uniform(-.3, .3)
    im.save(path)
    return path


@K.model
def paper_cup(r=.0384, foot=.0282, height=.086, wall=.0013, count=1, pitch=.006, twigs=False):
    """White paper drinking cup with a rolled rim and a raised bottom; with `count` a stack of nested ones, each `pitch` higher than the last."""
    white = K.material('cup_paper', (.93, .94, .92), .6)
    print_ = K.material('cup_twigs' if twigs else 'cup_print', rough=.6,
                        image=(_twig_print if twigs else _cup_print)(K.TEX/('cup_twigs.png' if twigs else 'cup_print.png')))
    e = .0008
    prof = [(0, .0055), (foot-wall-.0006, .0055), (foot-wall-.0002, .0050), (foot-wall-.0002, .0003), (foot-wall+.0001, 0),
            (foot-.0003, 0), (foot, .0003), (r-e, height-.0034), (r-.0002, height-.0028), (r, height-.0016),
            (r-.0003, height-.0005), (r-e-wall/2, height),
            (r-e-wall-.0002, height-.0005), (r-e-wall-.0003, height-.0016), (r-e-wall, height-.0034),
            (foot-wall+.0006, .0080), (foot-wall-.0010, .0070), (0, .0070)]
    if count > 1:                                        # one solid: the outside of the lowest cup, the rims above it, the inside of the topmost
        rims = [(r-e+.0001, pitch-.0034), (r-.0002, pitch-.0028), (r, pitch-.0016), (r-.0003, pitch-.0005), (r-e+.0001, pitch-.0001)]
        prof = prof[:11]+[(r-e+.0001, height-.0001)]+[(x,
                           height+k*pitch+z) for k in range(count-1) for x, z in rims][:-1]+[(x,
                           z+(count-1)*pitch) for x, z in prof[11:]]
    cup = K.revolve('cup', prof, white, 96)
    uv = cup.data.uv_layers['UVMap'].data
    for f in cup.data.polygons:
        for li in f.loop_indices:
            uv[li].uv[1] = min(max(cup.data.vertices[cup.data.loops[li].vertex_index].co.z/height, 0), 1)
    K.paint(cup, print_, lambda c, n: n.x*c.x+n.y*c.y > .5*c.xy.length and .001 < c.z < height-.004)
    return [cup]


def _checks(path, size, pitch, at):
    """White cloth with thin dark lines."""
    k = 1600/size[0]
    im = Image.new('RGB', (1600, round(size[1]*k)), (222, 224, 238))
    d, rng = ImageDraw.Draw(im), np.random.default_rng(2)
    for axis in (0, 1):
        for j in range(-20, 20):
            c = (at[axis]+j*pitch)*k
            c = c if axis == 0 else im.size[1]-c
            if 0 < c < im.size[axis]:
                s = np.linspace(0, im.size[1-axis], 60)
                w = c+1.2*np.sin(s/90+j)+rng.normal(0, .25, 60)
                d.line([(a, b) if axis == 0 else (b, a) for a, b in zip(w, s)], fill=(70, 74, 88), width=4)
    im.save(path, quality=94)
    return path


TOY = dict(red=(.62, .085, .045), green=(.40, .80, .25), yellow=(.90, .68, .10), blue=(.03, .20, .50), wood=(.80, .62, .42))


@K.model
def toy_basket(r=.0900, height=.173, foot=.081, cuff=.069):
    """White tub with a red cloth lining turned down over its rim, half full of building blocks, which are fixed. Origin under its middle."""
    white, cloth, n = K.material('tub_white', (.80, .82, .80), .5), K.material('lining_red', (.60, .075, .040), .9), 144
    wave = lambda k, a: a*(.6*sin(11*2*pi*k/n+.4)+.5*sin(17*2*pi*k/n+2.)+.5*sin(5*2*pi*k/n+1.))
    ring = lambda q, z, a=0.: [((q+wave(k, a))*cos(2*pi*k/n), (q+wave(k, a))*sin(2*pi*k/n), z) for k in range(n)]
    low = height-cuff
    rows = [(foot-.002, 0), (foot, .002), (r-.0036, low), (r-.0008, low+.0004, .0003), (r, low+.003, .0005),
            (r, height-.006, .0007), (r-.0014, height-.0012, .0008), (r-.0030, height, .0008),
            (r-.0052, height-.0014, .0009), (r-.0064, height-.006, .0012), (r-.0095, low+.02, .0018),
            (foot-.0085, .040, .0018), (foot-.012, .012, .0005)]
    tub = K.loft('tub', [ring(*q) for q in rows], white)
    K.paint(tub, cloth, lambda c, m: c.z > low+.0002 or (c.z > .005 and c.x*m.x+c.y*m.y < 0) or (m.z > .5 and c.z > .005))
    u, parts, rng = .0320, [tub], np.random.default_rng(4)
    pile = [('yellow', (2, .5, 1), (-.030, .018, .021), (0, 0, 20)), ('blue', (1, 1, 1), (.028, .034, .0285), (0, 0, 40)),
            ('green', (2, 1, .5), (.010, -.036, .0205), (0, 0, -12)), ('wood', (1, 1, 1), (.045, -.012, .0285), (0, 0, 75)),
            ('wood', (1, .5, 1), (-.040, -.022, .0285), (0, 0, 65)), ('green', (1, 1, 1), (-.020, .030, .052), (24, 8, 33)),
            ('yellow', (1, 1, 1), (.012, .044, .056), (0, 30, 12)), ('blue', (1, 1, 1), (.034, .014, .057), (18, 0, 70)),
            ('wood', (1, .5, 1), (-.030, -.018, .058), (62, 0, 28)),
            ('yellow', (1.6, .5, 1), (.036, -.026, .058), (70, 0, 100)),
            ('wood', (1, 1, .5), (.004, -.012, .045), (12, 0, 50))]
    for i, (c, q, at, rot) in enumerate(pile):
        a, b, h = np.array(q)*u/2
        parts.append(K.move(K.box(f'toy_{i}', (-a, -b, -h), (a, b, h), K.material('toy_'+c, TOY[c], .42), .0009, 2), at, rot))
    return parts


@K.model
def yellow_round_table(r=.284, drop=.16):
    """Small round table under a plain yellow cloth that falls in soft folds."""
    cloth, steel, n = K.material('cloth_yellow', (.72, .74, .30), .9), K.material('leg_steel', (.33, .34, .35), .4, .6), 240
    fold = lambda a, d: 1+d*(.07+.035*sin(11*a+.6)+.018*sin(23*a+1.9)*d)
    ring = lambda s, z, d: [(s*r*fold(2*pi*k/n, d)*cos(2*pi*k/n), s*r*fold(2*pi*k/n, d)*sin(2*pi*k/n), z) for k in range(n)]
    rows = [(.30, -drop, .9), (.95, -drop, 1),
            (1, -drop+.002, 1)]+[(1, -drop*q, q**.8) for q in (.85, .7, .55, .4, .27, .16, .08)]+[(.998, -.009, .02),
            (.993, -.0035, 0), (.984, -.0009, 0), (.97, 0, 0)]
    return [K.loft('cloth', [ring(*q) for q in rows], cloth), K.revolve('foot',
                   [(0, GROUND), (.20, GROUND), (.20, GROUND+.012), (.04, GROUND+.028), (.026, GROUND+.05), (.026, -drop-.0001), (0, -drop-.0001)],
                   steel, 48)]


@K.model
def marble_vanity(width=.86, depth=.51, shelf=.536, swing=(104, 98)):
    """Bathroom vanity: a black marble counter with a white basin on a dark wooden cabinet, open at the back, both doors standing open.
    The counter is at z = 0, the white shelf `shelf` below it; the origin is the front left corner of the counter."""
    from models.bathroom import chrome
    stone, wood = K.material('black_marble', rough=.24, image=_black_marble(K.TEX/'black_marble.jpg')), K.material('cabinet_wood', (.115, .080, .058), .45)
    white, glaze = K.material('shelf_white', (.84, .85, .87), .4), K.material('basin_white', (.95, .955, .95), .08)
    black = K.material('tap_black', (.028, .03, .033), .28)
    pale, steel = K.material('door_grey', (.60, .60, .58), .45), chrome()
    sink = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((.205+d, .100+d), (.615-d, .415-d), .070, 9)]
    top = K.extrude('counter', K.rounded_rect((0, 0), (width, depth), .012, 5), -.018, 0, stone, .002, 2)
    K.cut(top, K.loft('hole', [sink(-.0004, -.05), sink(-.0004, .02)], stone))
    parts = [K.box_uv(top, .9)]
    # The bowl hangs in the hole, its rim a little below the stone.
    shell = [sink(-.0002, -.0060), sink(0, -.0010), sink(.006, -.0010), sink(.010, -.008), sink(.016, -.075),
             sink(.034, -.112), sink(.070, -.120), sink(.130, -.122)]
    parts.append(K.loft('bowl', [sink(.105, -.150), sink(.060, -.146), sink(.020, -.118), sink(.0006, -.050)]+shell, glaze))
    parts.append(K.move(K.revolve('drain', [(0, .0002), (.022, .0002), (.023, .0016), (.018, .003), (.006, .0022), (0, .0022)], steel, 32),
                        (.41, .2575, -.122)))
    parts.append(K.move(K.revolve('waste',
                                  [(0, -.260), (.016, -.260), (.018, -.200), (.026, -.196), (.026, -.1504), (0, -.1504)],
                                  K.material('pipe_white', (.80, .81, .81), .4), 32), (.41, .2575, 0)))
    x, y = .455, .460
    parts.append(K.move(K.revolve('tap', [(0, .0002), (.026, .0002), (.026, .005), (.019, .010), (.0175, .135), (0, .135)], black, 40), (x, y, 0)))
    parts.append(K.sweep('spout', K.smooth([(x, y-.0185, .108), (x, y-.060, .100), (x, y-.120, .078)], 5),
                         K.rounded_rect((-.0140, -.009), (.0140, .009), .005, 4), black))
    parts.append(K.sweep('lever', [(x, y+.014, .1445), (x, y-.035, .150), (x, y-.080, .163)],
                         K.rounded_rect((-.0140, -.0050), (.0140, .0050), .004, 4), black))
    a, b, f, r, t = .022, width-.022, .030, depth-.050, .017
    parts += [K.box('side_0', (a, f, -shelf-.045), (a+t, r, -.0182), wood, .001, 1), K.box('side_1', (b-t, f, -shelf-.045), (b, r, -.0182), wood, .001, 1)]
    parts += [K.box('apron', (a+t+.0002, f, -.088), (b-t-.0002, f+t, -.0182), wood, .001, 1),
              K.box('brace', (a+t+.0002, r-t, -.075), (b-t-.0002, r, -.0182), wood, .001, 1)]
    parts += [K.box('shelf', (a+t+.0002, f+.004, -shelf-.016), (b-t-.0002, r-.10, -shelf), white, .0008, 1),
              K.box('sill', (a+t+.0002, f+.004, -shelf-.045), (b-t-.0002, f+.004+t, -shelf-.0162), black, .001, 1)]
    for i, (u, v) in enumerate(((a+.02, f+.02), (b-.02, f+.02), (a+.02, r-.02), (b-.02, r-.02))):
        parts.append(K.move(K.revolve(f'leg_{i}', [(0, GROUND), (.012, GROUND), (.018, -shelf-.0452), (0, -shelf-.0452)], black, 24), (u, v, 0)))
    w = (b-a)/2-.002
    for i, (u, s, angle) in enumerate(((a, 1, swing[0]), (b, -1, swing[1]))):
        door = K.box(f'door_{i}', (0 if s > 0 else -w, -t-.004, -shelf-.045), (w if s > 0 else 0, -.004, -.090), pale, .001, 1)
        K.paint(door, wood, lambda c, n: n.y < -.5)
        hinge = [K.box(f'hinge_{i}{k}', (.012 if s > 0 else -.060, -.0038, z-.020),
                       (.060 if s > 0 else -.012, .006, z+.020), steel, .002, 2) for k, z in enumerate((-.17, -.47))]
        parts += [K.move(p, (u, f-.001, 0), (0, 0, -s*angle)) for p in [door]+hinge]
    return parts


@K.model
def shampoo(rgb=(.012, .030, .36), height=.193, half=(.0158, .0250), cap=.115, label=None):
    """Oval shampoo bottle standing on z = 0, narrow along x, slimmer in the middle; the cap's seam at `cap`."""
    body, n = K.material('shampoo_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .16), 64
    a, b = half
    ring = lambda s, z: [(x, y, z) for x, y in K.oval(0, 0, a*s, b*s, b*s, 2.3, n)]
    keys = [(.90, 0), (.97, .0012), (1.03, .006), (1.045, .020), (1.045, .045), (1.02, .075), (1., .092), (.985, .107),
            (.965, cap-.0008), (.950, cap), (.965, cap+.0008), (.945, .140), (.935, .165), (.945, height-.008),
            (.925, height-.002), (.88, height)]
    parts = [K.loft('bottle', [ring(s, z) for s, z in keys], body)]
    if label:
        K.paint(parts[0], K.material('shampoo_label', label, .3), lambda c, m: .020 < c.z < .085)
    return parts


@K.model
def foundation(width=.0236, length=.069, cap=.044):
    """Stick of foundation: a square black cap with soft corners, a thin gold ring and a slimmer dark glass foot. It lies along y, the cap towards
    +y, the ring at y = 0."""
    black, gold = K.material('stick_black', (.012, .012, .014), .16), K.material('stick_gold', (.85, .62, .22), .25, 1.)
    glass = K.material('stick_foot', (.035, .035, .030), .08)
    a, b = width/2, width/2*.80
    ring = lambda q, y: [(x, y, -z) for x, z in K.rounded_rect((-q, -q), (q, q), q*.42, 6)]
    return [K.loft('cap', [ring(a-.0008, .0006), ring(a, .0014), ring(a, cap-.0022), ring(a-.0006, cap-.0008), ring(a-.0024, cap)], black),
            K.loft('ring', [ring(a-.0010, -.0008), ring(a-.0010, .0005)], gold),
            K.loft('foot', [ring(b-.0022, cap-length), ring(b-.0006, cap-length+.0008), ring(b, cap-length+.0022), ring(b+.0006, -.0009)], glass)]


def _ribs(a, b, y0, y1, pitch=.0125, depth=.0035):
    """Outline of a panel between x = a and b with a flat back at y1 and upright ribs on its front, bowed out to y0 in the middle."""
    n = round((b-a)/pitch)*8
    x = np.linspace(a, b, n+1)
    bow = (y1-y0-.016)*(1-((x-(a+b)/2)/((b-a)/2))**2)
    y = y1-.016-bow+depth*(1-np.abs(np.sin(pi*np.arange(n+1)/8)))
    return [(a, y1)]+list(zip(x.tolist(), y.tolist()))+[(b, y1)]


@K.model
def kidney_desk(width=.300, depth=.327, wall=.012, rim=.087, front=.116, out=.200, floor=-.60):
    """White dressing table: a stone top shaped like a kidney on a ribbed column and a ribbed cupboard, and below the top a wide wooden drawer
    with a bowed, ribbed front, which slides out. The origin is on the drawer's floor, in the inner right front corner when it stands `out`."""
    cream, brass = K.material('ribbed_cream', (.86, .83, .76), .5), K.material('desk_brass', (.72, .57, .30), .28, 1.)
    wood = K.material('drawer_wood', rough=.42, image=_honey(K.TEX/'honey_wood.jpg'))
    stone, under = K.material('sintered_white', (.90, .90, .90), .16), K.material('desk_under', (.80, .79, .77), .5)
    a, b, y1, lo = -width, 0, depth+out, front+.004
    edge = K.smooth([(-.62, .30), (-.52, .19), (-.30, .175), (0, .205), (.22, .20), (.40, .12), (.58, -.06), (.76, -.13),
                     (.92, -.04), (.97, .22), (.86, .52), (.55, .66), (.10, .68), (-.35, .64), (-.58, .50)], 8, True)
    top = K.extrude('stone_top', edge, lo, lo+.020, stone, .006, 3)
    # The cupboard around the drawer: two cheeks, a back and a floor; it hangs below the top, on two legs of its own.
    f = out+.002
    parts = [top, K.box('cheek_0', (a-.045, f, -.045), (a-.0155, y1+.030, lo-.0002), cream, .002, 2),
             K.box('cheek_1', (b+.0155, f, -.045), (b+.045, y1+.030, lo-.0002), cream, .002, 2),
             K.box('cupboard_back', (a-.0153, y1+.016, -.045), (b+.0153, y1+.030, lo-.0002), under),
             K.box('cupboard_floor', (a-.0153, f, -.045), (b+.0153, y1+.0158, -.016), under)]
    for i, (x, y) in enumerate(((a-.030, f+.025), (b+.030, f+.025), (a-.030, y1), (b+.030, y1))):
        parts.append(K.move(K.revolve(f'leg_{i}', [(0, floor), (.010, floor), (.0135, -.0452), (0, -.0452)], brass, 24), (x, y, 0)))
    n, r = 30, .070
    col = [((r-.0035*(1-abs(sin(pi*k/8))))*cos(2*pi*k/(8*n)), (r-.0035*(1-abs(sin(pi*k/8))))*sin(2*pi*k/(8*n))) for k in range(8*n)]
    for i, (x, y) in enumerate(((.33, .33), (.74, .22))):
        parts += [K.move(K.extrude(f'column_{i}', col, floor+.012, lo-.0202, cream), (x, y, 0)),
                  K.move(K.extrude(f'collar_{i}', K.circle(r+.003, 64), lo-.020, lo-.0002, brass, .002, 2), (x, y, 0)),
                  K.move(K.extrude(f'plinth_{i}', K.circle(r+.003, 64), floor, floor+.0118, brass, .002, 2), (x, y, 0))]
    tray = K.extrude('tray', [(a-wall, 0), (b+wall, 0), (b+wall, depth+wall), (a-wall, depth+wall)], -.012, rim, wood, .0015, 2)
    K.cut(tray, K.box('hollow', (a, -.05, 0), (b, depth, .3), wood))
    K.box_uv(tray, 1.6)
    face = K.extrude('drawer_front', _ribs(a-.043, b+.043, -.058, -.0002), -.040, front, cream)
    lining = K.box_uv(K.box('lining', (a+.0002, -.0001, .0002), (b-.0002, .0075, rim-.002), wood), 1.6)
    d = K.join(K.join(tray, face), lining)
    d.name = 'drawer'
    return parts+[K.move(d, (0, out, 0))], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., out+.02], q0=0.)}


@K.model
def makeup_brush(length=.143, tip=.049):
    """Pink make-up brush lying along y, its bristles towards +y, the metal ferrule around y = 0."""
    hair, metal = K.material('brush_hair', (.80, .20, .30), .85), K.material('brush_metal', (.86, .55, .47), .22, 1.)
    lacquer = K.material('brush_pink', (.74, .27, .29), .3)
    ring = lambda y, a, b=None: [(a*cos(t), y, -(b or a)*sin(t)) for t in np.linspace(0, 2*pi, 40, endpoint=False)]
    y0 = tip-length
    return [K.loft('bristles', [ring(.0212, .0046), ring(.0245, .0056), ring(.032, .0076, .0070), ring(.040, .0092, .0080),
                                ring(.045, .0095, .0082), ring(tip-.0012, .0088, .0074), ring(tip, .0070, .0058)], hair),
            K.loft('ferrule', [ring(-.0195, .0048), ring(-.0185, .00515), ring(.019, .00515), ring(.0210, .0050)], metal),
            K.loft('handle', [ring(y0, .0022), ring(y0+.0008, .0034), ring(y0+.003, .0040), ring(y0+.040, .0050),
                              ring(-.0225, .0056), ring(-.0202, .0052), ring(-.0197, .0044)], lacquer)]


def _bandage(path, count):
    """Front of a carton of plasters: a foot on white, a green foot strip and a blue badge."""
    k, w, h = 2, 725, 1040
    im = Image.new('RGB', (w*k, h*k), (240, 243, 242))
    d = ImageDraw.Draw(im)
    s = lambda *q: [k*v for v in q]
    font = lambda name, n: ImageFont.truetype(name, n*k)
    cjk = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    sans = '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf'
    d.rectangle(s(0, 820, w, h), fill=(66, 196, 122))
    d.ellipse(s(-260, 780, 560, 1000), fill=(66, 196, 122))
    skin = [(505, 330), (505, 250), (560, 225), (650, 225), (705, 260), (708, 340), (690, 500), (672, 640), (668, 760),
            (640, 850), (560, 905), (420, 935), (290, 930), (232, 900), (236, 868), (300, 840), (400, 770), (470, 680),
            (505, 560)]
    d.polygon(s(*[v for p in K.smooth(skin, 6) for v in p]), fill=(214, 172, 132))
    d.polygon(s(*[v for p in K.smooth([(640, 300), (700, 320), (694, 480), (670, 660), (650, 640), (662, 470)], 6) for v in p]), fill=(196, 150, 110))
    d.rounded_rectangle(s(500, 560, 690, 640), 14*k, fill=(232, 196, 156))
    for x, y, r, c in ((590, 830, 62, (236, 206, 140)), (560, 770, 30, (206, 150, 84)), (640, 790, 30, (206, 150, 84)),
                       (570, 890, 42, (246, 228, 180)), (640, 890, 36, (222, 170, 96)), (572, 822, 11, (40, 34, 30)),
                       (612, 822, 11, (40, 34, 30)), (592, 846, 9, (60, 40, 30))):
        d.ellipse(s(x-r, y-r, x+r, y+r), fill=c)
    for x, y, r in ((400, 570, 34), (440, 545, 20), (372, 540, 18), (425, 610, 22), (455, 590, 16)):
        d.ellipse(s(x-r, y-r, x+r, y+r), fill=(112, 124, 134))
    d.ellipse(s(44, 60, 206, 178), fill=(28, 70, 158))
    d.ellipse(s(50, 74, 196, 160), fill=(40, 98, 190))
    d.rounded_rectangle(s(72, 104, 176, 134), 8*k, fill=(226, 236, 246))
    d.text(s(52, 262), 'Bandage', font=font(sans, 92), fill=(158, 224, 192))
    d.text(s(56, 392), '创口贴', font=font(cjk, 96), fill=(240, 243, 242), stroke_width=3*k, stroke_fill=(92, 100, 104))
    d.text(s(74, 926), str(count), font=font(sans, 74), fill=(214, 240, 226))
    im.save(path)
    return path


@K.model
def bandage_carton(size=(.0725, .104, .021), tab=.022, count=26):
    """Flat carton of plasters with a hang tab. It lies on its back on z = 0, centred, the print up and the tab towards +y."""
    w, h, t = size
    white, green = K.material('carton_white', (.90, .92, .915), .45), K.material('carton_green', (.055, .55, .195), .45)
    body = K.box('carton', (-w/2, -h/2, 0), (w/2, h/2, t), white, .0009, 3)
    K.paint(body, K.material('carton_print', rough=.4, image=_bandage(K.TEX/f'bandage_{count}.png', count)), lambda c, n: n.z > .9)
    K.paint(body, green, lambda c, n: abs(n.z) < .5 and c.y < -h/2+.0004)
    K.fit_uv(body, (-w/2, -h/2), (w/2, h/2))
    e = .0012
    flap = K.box('tab', (-w/2+.004, h/2-.0009, .0002), (w/2-.004, h/2+tab, .0002+e), green, .0003, 2)
    y = h/2+tab*.56
    slot = [(x+(.0095 if x > 0 else -.0095), y+v) for x, v in [(.0028*cos(a), .0028*sin(a)) for a in [2*pi*(i+.5)/24-pi/2 for i in range(24)]]]
    K.cut(flap, K.extrude('slot', slot, -.01, .01, green, 0, 1))
    K.cut(flap, K.move(K.revolve('slot_top', [(0, -.01), (.0048, -.01), (.0048, .01), (0, .01)], green, 24), (0, y+.0014, 0)))
    return [K.join(body, flap)]


@K.model
def tipped_drawer(width=.1727, depth=.2085, rim=.0655, tilt=36.3, top=.2425, wall=.012):
    """The cupboard of `desk_drawer` with its drawer pulled past the stops: it has tipped forward by `tilt` and hangs jammed between the cupboard's floor and
    its apron. The origin is on the drawer's floor in the inner left front corner, `top` is the height of the desk top above it. Nothing here moves."""
    from models.furniture import _grey_oak
    oak, red = K.material('grey_oak', rough=.5, image=_grey_oak(K.TEX/'grey_oak.jpg')), K.material('shelf_red', (.46, .10, .055), .55)
    pale = K.material('drawer_pale', (.80, .63, .47), .5)
    white, steel = K.material('drawer_white', (.74, .76, .75), .5), K.material('cam_steel', (.72, .70, .66), .35, 1.)
    a, b = -wall, width+wall
    tray = K.box('tray', (a, 0, -.012), (b, depth+wall, rim), oak, .0008, 2)
    K.cut(tray, K.box('hollow', (0, -.05, 0), (width, depth, .3), oak))
    K.paint(tray, red, lambda c, n: 0 < c.z < rim-.001 and -.001 < c.x < width+.001 and c.y < depth+.001)
    K.paint(tray, pale, lambda c, n: abs(c.z) < 1e-4)
    parts = [tray, K.box('drawer_front', (a-.010, -.018, -.022), (b+.010, -.0001, rim+.003), white, .0010, 2)]
    for i, (x, s) in enumerate(((.0002, 1), (width-.0002, -1))):
        cam = K.revolve(f'cam_{i}', [(0, 0), (.0065, 0), (.0065, .0008), (.0055, .0012), (0, .0012)], steel, 24)
        K.cut(cam, K.box('cross_a', (-.0040, -.0006, .0005), (.0040, .0006, .01), steel))
        K.cut(cam, K.box('cross_b', (-.0006, -.0040, .0005), (.0006, .0040, .01), steel))
        parts.append(K.move(cam, (x-.0002*s-.0001*s+.0003*s, .024, rim*.52), (0, 90*s, 0)))
    for p in parts[:2]:
        K.box_uv(p, .7)
    for p in parts:
        K.move(p, rot=(tilt, 0, 0))
    c, s = cos(radians(tilt)), sin(radians(tilt))
    y0 = .195*c-rim*s                                     # the cupboard's front; its apron ends where the rim passes below it
    under = lambda y: (y-.012*s)/c*s-.012*c               # the tray's underside there
    over = lambda y: (y+rim*s)/c*s+rim*c
    z0, z1, d = under(y0+.0004)-.0010, over(y0+.016)+.0010, .34
    cup = [K.box('cheek_0', (a-.0185, y0, z0-.016), (a-.0025, y0+d, top-.0225), oak, .0008, 2),
           K.box('cheek_1', (b+.0025, y0, z0-.016), (b+.0185, y0+d, top-.0225), oak, .0008, 2),
           K.box('apron', (a-.0023, y0, z1), (b+.0023, y0+.016, top-.0225), oak, .0008, 2),
           K.box('cupboard_floor', (a-.0023, y0, z0-.016), (b+.0023, y0+d, z0), oak, .0008, 2)]
    return parts+[K.box_uv(p, .7) for p in cup]


@K.model
def rococo_dresser_wide(out=.194, depth=.278, floor=.602, rim=.700, inner=(-.270, .102)):
    """`rococo_dresser` whose right wide drawer is a real one, wooden inside: it slides out of a hollow case, the small ones stay shut. Its body frame is that of the dresser.
    `inner`: where the drawer's side walls stand, `depth` its inside from front to back, `floor` and `rim` their heights above the ground."""
    from models.furniture import rococo_dresser
    parts, _ = rococo_dresser()
    cream, wood = K.material('cream_lacquer', (.93, .92, .865), .30), K.material('drawer_wood', rough=.42, image=_honey(K.TEX/'honey_wood.jpg'))
    front = [p for p in parts if p.name in ('wide_front_1', 'moulding_1', 'rose_1')]
    parts = [p for p in parts if p not in front]
    case, (a, b), y0, w = next(p for p in parts if p.name == 'case'), inner, -.2150, .012
    y1 = y0+depth
    K.cut(case, K.box('bay', (a-w-.004, -.30, floor-.0140), (b+w+.004, y1+w+.012, rim+.026), cream))
    tray = K.box('tray', (a-w, y0, floor-.012), (b+w, y1+w, rim), wood, .0008, 2)
    K.cut(tray, K.box('hollow', (a, y0-.05, floor), (b, y1, floor+.3), wood))
    board = K.box('board', (a-.020, y0+.0001, floor-.004), (b+.020, y0+.0060, rim+.020), cream, .0010, 2)
    for p in (tray, board):
        K.box_uv(p, .9)
    d = tray
    for p in (board, *front):
        d = K.join(d, p)
    d.name = 'wide_drawer'
    return parts+[d], {'wide_drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., out+.03], q0=0.)}


def _swab_label(path):
    im = Image.new('RGB', (1200, 420), (242, 244, 243))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 330, 1200, 420), fill=(150, 196, 214))
    for x in (90, 690):
        d.text((x, 90), 'COTTON', font=ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf', 76), fill=(96, 120, 140))
        d.text((x, 190), 'SWABS', font=ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf', 76), fill=(96, 120, 140))
        for i in range(3):
            d.line((x+350, 110+46*i, x+470, 150+46*i), fill=(120, 170, 196), width=7)
    im.save(path)
    return path


@K.model
def swab_jar(r=.0312, height=.080):
    """Round tub packed with cotton swabs; their white tips fill its top like pebbles."""
    white, cotton = K.material('tub_white', (.90, .91, .905), .35), K.material('cotton', (.95, .955, .95), .95)
    tub = K.revolve('tub', [(0, 0), (r-.002, 0), (r-.0004, .0012), (r, .003), (r, height-.0020), (r-.0004, height-.0006),
                            (r-.0012, height), (r-.0020, height-.0008), (r-.0020, height-.0062),
                            (0, height-.0062)], white, 96)
    K.paint(tub, K.material('swab_label', rough=.4, image=_swab_label(K.TEX/'swab_label.png')), lambda c,
            n: abs(n.z) < .3 and .008 < c.z < height-.022 and c.x**2+c.y**2 > (r-.001)**2)
    uv = tub.data.uv_layers.active or tub.data.uv_layers.new()
    for f in tub.data.polygons:
        a0 = atan2(f.center.y, f.center.x)
        for k in f.loop_indices:
            v = tub.data.vertices[tub.data.loops[k].vertex_index].co
            a = atan2(v.y, v.x)
            a += 2*pi*(a-a0 < -pi)-2*pi*(a-a0 > pi)
            uv.data[k].uv = (a/(2*pi)+.5, (v.z-.003)/(height-.020))
    spots, g = [(0., 0.)], .0056
    for ring_ in range(1, 6):
        m = round(2*pi*ring_*g/g)
        spots += [(ring_*g*cos(2*pi*(k+.37*ring_)/m), ring_*g*sin(2*pi*(k+.37*ring_)/m)) for k in range(m)]
    rng = np.random.default_rng(5)
    for i, (x, y) in enumerate(spots):
        if (x*x+y*y)**.5 > r-.0050:
            continue
        tip = K.revolve(f'tip_{i}', [(0, -.0040), (.0022, -.0040), (.0027, -.0014), (.0023, .0006), (.0012, .0017), (0, .0020)], cotton, 10)
        K.join(tub, K.move(tip, (x+rng.normal(0, .0003), y+rng.normal(0, .0003), height-.0032+rng.uniform(-.0012, .0008))))
    return [tub]


@K.model
def tulips():
    """Three artificial white tulips with pale green leaves, tied to a bunch and lying on z = 0; the blossoms towards +y."""
    white, stem = K.material('tulip_white', (.93, .94, .91), .6), K.material('tulip_stem', (.50, .68, .38), .6)
    leaf = K.material('tulip_leaf', (.42, .66, .36), .55)
    parts = []
    for i, (x, y, z) in enumerate(((-.034, .112, .0175), (.002, .128, .0180), (.034, .104, .0170))):
        path = K.smooth([(0, -.085+.004*i, .0060), (x*.35, 0, .0085), (x, y-.018, z)], 6)
        parts.append(K.sweep(f'stem_{i}', path, K.circle(.0022, 10), stem, (1, 0, 0)))
        bud = K.loft(f'bud_{i}', [[(w*(1+.10*cos(3*t+i))*cos(t), w*(1+.10*cos(3*t+i))*sin(t),
                                    s) for t in [2*pi*k/30 for k in range(30)]] for w, s in ((.0015, -.020), (.0100,
                                    -.016), (.0150, -.004), (.0155, .010), (.0120, .022), (.0060, .029), (.0010,
                                    .030))], white)
        parts.append(K.move(bud, (x, y, z), (-90, 0, -12*(i-1))))
    for i, (x, a, w) in enumerate(((-.018, 14, .011), (.020, -16, .012), (.004, 2, .010))):
        loops = [[(-w*s, y, h+.004*s), (0, y, h-.0007), (w*s, y, h+.004*s),
                  (0, y, h+.0009)] for y, s, h in ((-.075, .15, .0040+.004*i), (-.045, .6, .0036+.004*i),
                  (0, 1., .0050+.005*i), (.045, .9, .0110+.004*i), (.080, .5, .0170+.003*i), (.100, .05, .0200+.002*i))]
        parts.append(K.move(K.loft(f'leaf_{i}', loops, leaf), (x*.4, 0, 0), (0, 0, a)))
    return parts


@K.model
def teal_comb(size=(.044, .150, .016)):
    """Flat teal hair brush seen from its back: a plate with fine cross ribs."""
    teal = K.material('comb_teal', (.02, .21, .24), .45)
    w, l, t = size
    plate = K.extrude('plate', K.rounded_rect((-w/2, -l/2), (w/2, l/2), .006, 5), 0, t-.0015, teal, .0012, 2)
    for i in range(26):
        y = -l/2+.012+i*(l-.024)/25
        K.join(plate, K.box(f'rib_{i}', (-w/2+.005, y-.0014, t-.0018), (w/2-.005, y+.0014, t), teal, .0004, 1))
    return [plate]


@K.model
def cream_dryer(barrel=.152, r=.0385, handle=.0165, cord=.0035, grip=.150):
    """Cream hair dryer whose grey cord is wound round its handle. The barrel lies along x, centred, with its steel nozzle at -x; the handle points to -y."""
    cream, steel = K.material('dryer_cream', (.86, .83, .72), .3), K.material('dryer_steel', (.55, .55, .55), .35, .9)
    grey = K.material('dryer_cord', (.52, .51, .53), .5)
    h, c = barrel/2, .011
    prof = [(0, -h+.0142), (r*.955, -h+.0142), (r*.985, -h+.018), (r, 0), (r*.99, h-.045), (r*.94, h-.022), (r*.80, h-.008), (r*.55, h-.0015), (0, h)]
    shell = K.revolve('barrel', prof, cream, 48)
    nozzle = K.revolve('nozzle', [(r*.80, -h+.0139), (r*.78, -h+.003), (r*.80, -h), (r*.86, -h), (r*.93, -h+.0139)], steel, 48)
    hub = K.revolve('hub', [(0, -h+.0140), (r*.795, -h+.0140), (r*.795, -h+.0100), (0, -h+.0085)][::-1], K.material('dryer_dark', (.05, .05, .055), .6), 48)
    parts = [K.move(p, rot=(0, 90, 0)) for p in (shell, nozzle, hub)]
    stem = K.revolve('handle', [(0, 0), (handle*.80, 0), (handle*.97, .003), (handle, .010), (handle, grip-.020), (0, grip-.020)], cream, 32)
    collar = K.revolve('collar', [(.0235+.0036*cos(2*pi*k/10), .0036*sin(2*pi*k/10)) for k in range(10)], grey, 28)
    parts += [K.move(stem, (c, -grip, 0), (-90, 0, 0)), K.move(collar, (c, -.0300, 0), (90, 0, 0))]
    n, turns, q = 14, 8.5, handle+cord
    y0, pitch = -.052, .0112
    helix = [(c+q*cos(2*pi*k/n), y0-pitch*k/n, q*sin(2*pi*k/n)) for k in range(int(turns*n)+1)]
    parts.append(K.sweep('cord', helix, K.circle(cord, 7), grey, (0, 1, 0)))
    for i, (x, y, z, R) in enumerate(((-.006, -.158, .0045, .025), (.004, -.164, -.0045, .027))):
        parts.append(ring(f'coil_{i}', [(x+R*cos(2*pi*k/24), y+R*.72*sin(2*pi*k/24), z+.002*cos(4*pi*k/24)) for k in range(24)], K.circle(cord, 7), grey))
    parts.append(K.move(K.extrude('plug', K.rounded_rect((-.011, -.016), (.011, .016), .005, 5), -.0085, .0085, grey, .002, 2), (.030, -.170, 0), (0, 0, 35)))
    text = Image.new('RGB', (900, 300), (222, 214, 186))
    ImageDraw.Draw(text).text((90, 60), 'ZEFIRO', font=ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf', 170), fill=(60, 58, 52))
    text.save(K.TEX/'dryer_name.png')
    name = K.move(K.box('name', (-.018, -.006, -.0002), (.018, .006, .0003), cream), (h-.052, r*sin(.55), r*cos(.55)-.0001), (-31.5, 0, 0))
    K.paint(name, K.material('dryer_name', rough=.35, image=K.TEX/'dryer_name.png'), lambda c_, n_: n_.y*sin(.55)+n_.z*cos(.55) > .9)
    parts.append(K.fit_uv(name, (h-.052-.018, r*sin(.55)-.0052), (h-.052+.018, r*sin(.55)+.0052)))
    body = parts[0]
    for p in parts[1:]:
        body = K.join(body, p)
    return [body]


@K.model
def white_hutch_desk(width=.572, depth=.314, rim=.098, wall=.014, edge=.270, top=.1430, left=.40, right=.30, ground=-.600):
    """White desk with a wide deep drawer and a hutch of open cubbies along its rear. The origin is on the drawer's floor in the inner left front corner when the
    drawer stands open by `edge`; the desk's front edge is that far behind it, its top at z = `top`."""
    white, pale = K.material('hutch_white', (.86, .87, .87), .45), K.material('hutch_back', (.80, .78, .72), .7)
    steel = K.material('cam_steel', (.72, .70, .66), .35, 1.)
    a, b, y1, z = -wall, width+wall, edge+.55, top-.025
    x0, x1 = -left, width+right
    box = lambda name, lo, hi, m=white, e=.0010: K.box(name, lo, hi, m, e, 2)
    parts = [box('desk_top', (x0, edge, z), (x1, y1, top), white, .0015)]
    f = edge+.012
    for i, u in enumerate((x0+.012, a-.0205, b+.0025, x1-.030)):
        parts.append(box(f'panel_{i}', (u, f, ground), (u+.018, y1-.02, z-.0002)))
    parts += [box('bay_floor', (a-.0023, f, -.034), (b+.0023, y1-.03, -.0150)),
              box('bay_back', (a-.0023, f+depth+.03, -.0148), (b+.0023, f+depth+.045, z-.0004)),
              box('door', (a-.0023, f, ground+.05), (b+.0023, f+.018, -.0345))]
    # The drawer, drawn where it stands when shut.
    tray = box('drawer', (a, -.018, -.012), (b, depth+wall, rim), white, .0010)
    K.cut(tray, K.box('hollow', (0, 0, 0), (width, depth, .3), white))
    for i, (x, y, s) in enumerate(((0, .030, 1), (0, .052, 1), (width, .030, -1), (width, .052, -1))):
        cam = K.revolve(f'cam_{i}', [(0, -.0004), (.0048, -.0004), (.0048, .0005), (.0040, .0009), (0, .0009)], steel, 20)
        K.join(tray, K.move(cam, (x, depth-y, rim*.55), (0, 90*s, 0)))
    K.move(tray, (0, edge+.0135, 0))
    # The hutch: a tower of cubbies on the left, a row of them above, and a pale back.
    r0, h1, h2, t = y1-.26, top+.44, top+.80, .016
    xs = [x0+.02, x0+.27, x0+.62, x1-.036]
    for i, u in enumerate(xs):
        parts.append(box(f'upright_{i}', (u, r0, top+.0002 if i in (0, 1, 3) else h1+t+.0002), (u+t, y1-.0002, h2)))
    parts.append(box('back', (xs[0]+t+.0002, y1-.012, top+.0002), (xs[3]-.0002, y1-.0004, h2), pale))
    for i, (u, v) in enumerate(((xs[0], xs[1]), (xs[1], xs[2]), (xs[2], xs[3]))):
        lo, hi = u+t+.0002, v-.0002
        for j, q in enumerate((h2-t, h1+.17, h1) if i == 0 else (h2-t, h1+t+.0002-t)):
            wide = i == 1 and j == 1
            if i == 2 and j == 1:
                continue
            parts.append(box(f'shelf_{i}{j}', (lo, r0+.001, q), (xs[3]-.0002 if wide else hi, y1-.0125, q+t)))
        if i == 0:
            parts.append(box('shelf_low', (lo, r0+.001, top+.215), (hi, y1-.0125, top+.215+t)))
    parts.append(box('ledge', (xs[1]+t+.0002, y1-.035, top+.0002), (xs[3]-.0002, y1-.0125, top+.075)))
    return parts+[tray], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., edge+.05], q0=0.)}


@K.model
def board_tray(size=(.186, .143, .048), wall=.0032, corner=.036, taper=.007):
    """Disposable food tray of brown board with rounded corners, long side along x, standing on z = 0."""
    kraft = K.material('kraft_board', rough=.75, image=_kraft(K.TEX/'kraft_board.jpg'))
    L, W, h = size
    def loop(z, inset):
        q = taper*(1-z/h)+inset
        return [(x, y, z) for x, y in K.rounded_rect((-L/2+q, -W/2+q), (L/2-q, W/2-q), corner-q*.6, 10)]
    loops = [loop(0, .0030), loop(.0006, .0010), loop(.0022, 0), loop(h*.5, 0), loop(h-.0008, 0), loop(h, .0008),
             loop(h, wall-.0008), loop(h-.0008, wall), loop(h*.5, wall), loop(.0062, wall), loop(.0046, wall+.0012),
             loop(.0040, wall+.0040)]
    return [K.box_uv(K.loft('tray', loops, kraft), .35)]


def _kraft(path):
    """Brown board with fine fibres."""
    n = 1024
    return T._save(path, T._mix([.52, .39, .21], [.66, .52, .31], np.clip(.6*T._noise(n, n, (60, 9), 3)+.4*T._noise(n, n, (260, 40), 2), 0, 1)))


@K.model
def octagon_bin(r=.127, foot=.098, height=.295, wall=.0030):
    """Eight-sided teal waste bin, origin on the floor, a corner towards +x; some toys and a roll of tape lie at its bottom."""
    teal, red = K.material('bin_teal', (.012, .20, .26), .42), K.material('toy_red', (.62, .02, .025), .4)
    yellow, black = K.material('tape_yellow', (.80, .66, .06), .4), K.material('tape_core', (.03, .03, .03), .5)
    loop = lambda R, z: [(R*cos(pi/4*k), R*sin(pi/4*k), z) for k in range(8)]
    at = lambda z: foot+(r-foot)*z/height
    parts = [K.loft('bin', [loop(foot-.001, 0), loop(foot, .001), loop(r, height-.0006), loop(r-.0006, height),
                            loop(r-wall+.0006, height), loop(r-wall, height-.0006), loop(at(.004)-wall, .004),
                            loop(.01, .004)], teal)]
    parts.append(K.move(K.revolve('tape', [(.0170, 0), (.0290, 0), (.0290, .0240), (.0170, .0240)], yellow, 48), (.020, .034, .0044), (0, 0, 0)))
    parts.append(K.move(K.revolve('tape_core', [(.0145, 0), (.0168, 0), (.0168, .0240), (.0145, .0240)], black, 48), (.020, .034, .0044)))
    parts.append(K.move(K.revolve('ball', [(.0225*sin(pi*k/20), -.0225*cos(pi*k/20)) for k in range(21)], red, 32), (-.038, .050, .0268)))
    parts.append(K.move(K.revolve('cap', [(0, 0), (.0140, 0), (.0150, .0010), (.0150, .0290), (.0140, .0300), (0, .0300)], red, 32), (.066, .012, .0044)))
    return parts


@K.model
def rolling_board(length=1.20, low=.840, high=1.740, cap=1.165, tube=.0480, depth=.030, knob=1.077):
    """Whiteboard on two T-shaped castor stands, one body. x runs along the board from the front face of the near post, z = 0 is the floor.
    Each post is a black square tube with a cap; the board's thin frame hangs between the posts and rises above them."""
    white, black = K.material('board_clean', (.80, .82, .83), .13), K.material('board_frame', (.030, .031, .035), .38)
    wheel, h, t = K.material('board_castor', (.09, .09, .10), .5), tube/2, .012
    a, b = depth+.0004, length-depth-.0004
    parts = [K.box('panel', (a+.0103, -.007, low+.0103), (b-.0103, .007, high-.0103), white)]
    bars = dict(near=((a, -t, low), (a+.010, t, high)), far=((b-.010, -t, low), (b, t, high)),
                under=((a+.0103, -t, low), (b-.0103, t, low+.010)), top=((a+.0103, -t, high-.010), (b-.0103, t, high)),
                cross=((a, -.010, .230), (b, .010, .252)))
    for i, x in enumerate((0, length-depth)):
        bars[f'post_{i}'] = ((x, -h, .0900), (x+depth, h, cap-.0062))
        bars[f'cap_{i}'] = ((x-.0008, -h+.0004, cap-.0060), (x+depth, h-.0004, cap))
        bars[f'leg_{i}'] = ((x-.001, -.300, .062), (x+.031, .300, .0898))
        for j, y in enumerate((-.27, .27)):
            parts.append(K.move(K.revolve(f'castor_{i}{j}',
                                          [(0, -.010), (.025, -.010), (.0295, -.006), (.0300, 0), (.0295, .006), (.025, .010), (0, .010)],
                                          wheel, 40), (x+.015, y, .0300), (0, 90, 0)))
    parts += [K.box(n, lo, hi, black, .004 if n[:3] in ('pos', 'cap') else .0015, 3) for n, (lo, hi) in bars.items()]
    screw = K.revolve('knob', [(0, 0), (.0170, 0), (.0170, .0060), (.0155, .0080), (0, .0080)], black, 40)
    K.cut(screw, K.box('slot', (-.0030, -.03, .0040), (.0030, .03, .02), black))
    parts.append(K.move(screw, (-.0002, 0, knob), (35, -90, 0)))
    return parts
