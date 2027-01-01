"""More rough models: pulleys and their table, coloured pencils and their tin. Sizes from the films; the sims' docstrings say how."""
from math import cos, pi, sin

import numpy as np

from models import kit as K

# --- two pulleys on a steel breadboard and a rubber belt (belt_on_pulley) ------------------------------------------------
# Frame of the pulleys: the middle of the plate, z = 0 the board's top. The board: a hole at (0, 0), the front pulley at (0, .05). SPOOL: from the lower flange's top to the upper flange's underside.
SPOOL = dict(front=(.022, .048), rear=(.037, .0635))
FLANGE, HUBR = .0297, .0250


@K.model
def black_spool(which='front'):
    """A printed black pulley with two flanges on a square foot, held by two bolts. The rear one stands 15 mm higher, on a neck."""
    black, bolt = K.material('knife_print', (.055, .055, .06), .55), K.material('knife_bolt', (.62, .62, .63), .3, .9)
    lo, hi = SPOOL[which]
    foot = K.box('foot', (-.030, -.030, 0), (.030, .030, .008), black, .001, 2)
    neck = [(.0195, .0081), (.0195, lo-.005)] if which == 'rear' else [(.0285, .0081), (.0285, lo-.005)]
    r = [(.010, .0081), *neck, (FLANGE-.0005, lo-.005), (FLANGE, lo-.0045), (FLANGE, lo-.0006), (FLANGE-.0006, lo), (HUBR, lo), (HUBR, hi), (FLANGE-.0006, hi), (FLANGE, hi+.0006), (FLANGE, hi+.0044), (FLANGE-.0006, hi+.005), (.010, hi+.005)]
    parts = [foot, K.revolve('pulley', r, black, 72)]
    for i, s in enumerate((-1, 1)):
        parts.append(K.move(K.revolve(f'bolt_{i}', [(0, 0), (.0045, 0), (.0045, .0045), (.0040, .0050), (.0022, .0050), (.0022, .0025), (0, .0025)], bolt, 20), (s*.025, -s*.025, .0081)))
    return parts


@K.model
def steel_breadboard():
    """Steel optical table with a green sheet of the screen's light on it: holes for M6 every 25 mm, 5 mm deep here. Its near edge lies 14 cm before the front pulley."""
    steel, green, dark = K.material('knife_table', (.56, .58, .58), .35, .6), K.material('knife_table_green', (.13, .36, .26), .4, .2), K.material('knife_hole', (.10, .11, .11), .5, .5)
    import bmesh
    bm, step, n = bmesh.new(), .025, 12
    x = [-.3375+step*i for i in range(28)]; y = [-.0875+step*i for i in range(33)]
    V = {}
    def v(*p):
        k = tuple(round(1e6*c) for c in p)
        if k not in V:
            V[k] = bm.verts.new(p)
        return V[k]
    for i in range(len(x)-1):
        for j in range(len(y)-1):
            cx, cy = (x[i]+x[i+1])/2, (y[j]+y[j+1])/2
            corner = [v(x[i+1], y[j+1], 0), v(x[i], y[j+1], 0), v(x[i], y[j], 0), v(x[i+1], y[j], 0)]
            ring = [[bm.verts.new((cx+.0033*cos(2*pi*(k+.5)/n), cy+.0033*sin(2*pi*(k+.5)/n), z)) for k in range(n)] for z in (0, -.005)]
            q = [min(range(n), key=lambda k: (cos(2*pi*(k+.5)/n)-a)**2+(sin(2*pi*(k+.5)/n)-b)**2+1e-6*k) for a, b in ((.7, .72), (-.72, .7), (-.7, -.72), (.72, -.7))]
            for c in range(4):
                a, b = q[c], q[(c+1) % 4]
                k = a
                while k != b:
                    bm.faces.new((corner[c], ring[0][(k+1) % n], ring[0][k]))
                    k = (k+1) % n
                bm.faces.new((corner[c], corner[(c+1) % 4], ring[0][b]))
            for k in range(n):
                bm.faces.new((ring[0][k], ring[0][(k+1) % n], ring[1][(k+1) % n], ring[1][k]))
            bm.faces.new(ring[1])
    z = -.058
    for a, b in [((x[i], y[0]), (x[i+1], y[0])) for i in range(len(x)-1)]+[((x[-1], y[j]), (x[-1], y[j+1])) for j in range(len(y)-1)]+[((x[i+1], y[-1]), (x[i], y[-1])) for i in range(len(x)-1)]+[((x[0], y[j+1]), (x[0], y[j])) for j in range(len(y)-1)]:
        bm.faces.new((v(*b, 0), v(*a, 0), v(*a, z), v(*b, z)))
    bm.faces.new([v(*p, z) for p in [(c, y[0]) for c in x[:-1]]+[(x[-1], c) for c in y[:-1]]+[(c, y[-1]) for c in x[:0:-1]]+[(x[0], c) for c in y[:0:-1]]][::-1])
    top = K._object('board', bm, steel)
    K.paint(top, green, lambda c, m: c.z > -1e-4 and -.2375 < c.x < .1875 and -.0625 < c.y < .4625)
    K.paint(top, dark, lambda c, m: -.0051 < c.z < -.0001)
    return [top]


# --- coloured pencils and their tin (pencils_in_tin) --------------------------------------------------------------------
# Frame of the tin: its middle, x across the 24 grooves (0 on the left), y along them, tips up; z = 0 its underside. A groove is a flat 3.6 mm wide with steep walls, the ridges between are 1.2 mm wide.
PITCH, VALLEY, RIDGE, TIN = .0088, .0050, .0090, (.276, .186, .0165)


def groove(i):
    return (i-11.5)*PITCH


@K.model
def drawing_pencil(length=.15, rgb=(.5, .1, .5), r=.0036, hexagonal=False, ring=True):
    """A coloured pencil lying along +y, its middle at 0, the tip at +length/2. Round (r: its radius) or hexagonal with soft edges (r: half its width)."""
    paint = K.material('knife_p'+'%02x%02x%02x' % tuple(round(255*c) for c in rgb), rgb, .35)
    wood, silver = K.material('knife_pwood', (.86, .66, .48), .6), K.material('knife_pring', (.85, .85, .85), .3, .8)
    lead = K.material('knife_l'+'%02x%02x%02x' % tuple(round(255*c) for c in rgb), tuple(.9*c for c in rgb), .5)
    if hexagonal:
        out = []
        for k in range(6):                                 # six flats, corners rounded with a third of the width
            a, q = pi/3*k, r/3*2
            out += [((r-q)/cos(pi/6)*cos(a+pi/6)+q*cos(a+d), (r-q)/cos(pi/6)*sin(a+pi/6)+q*sin(a+d)) for d in (0, pi/9, 2*pi/9, pi/3)]
    else:
        out = [(r*cos(2*pi*k/24), r*sin(2*pi*k/24)) for k in range(24)]
    end, cone, loops = length/2, .019, []
    body = [(-end, .90), (-end+.0006, 1.)]+[(y, 1.) for y in np.linspace(-end+.006, end-cone, max(3, round((length-.025)/.003)))]
    for y, k in body+[(end-cone+.012, .42), (end-.0012, .16), (end, .08)]:
        loops.append([(x*k, y, z*k) for x, z in out])
    ob = K.loft('pencil', loops, paint)
    K.paint(ob, wood, lambda c, n: end-cone+.0003 < c.y < end-cone+.0118)
    K.paint(ob, lead, lambda c, n: c.y > end-cone+.0118)
    if ring:
        K.paint(ob, silver, lambda c, n: abs(c.y+end-.0240) < .0034)
    return [ob]


@K.model
def open_pencil_tin(lower=False):
    """Flat tin box, open, with a black moulded tray: a comb for the tips at the top, 24 grooves, finger hollows left and right. lower: the one underneath, of which only the edge shows, with pencil ends in it."""
    tin, black = K.material('knife_tin', (.55, .54, .52), .35, .8), K.material('knife_tray', (.030, .031, .034), .32)
    blank = K.material('knife_tin_in', (.05, .05, .055), .4)
    w, d, h = TIN
    parts = []
    outer = K.extrude('shell', K.rounded_rect((-w/2, -d/2), (w/2, d/2), .014, 6), 0, h, tin)
    K.cut(outer, K.extrude('in', K.rounded_rect((-w/2+.0008, -d/2+.0008), (w/2-.0008, d/2-.0008), .0132, 6), .0008, h+.01, blank))
    parts.append(outer)
    if lower:
        parts.append(K.extrude('tray', K.rounded_rect((-w/2+.0010, -d/2+.0010), (w/2-.0010, d/2-.0010), .013, 6), .0009, VALLEY, black))
        for i, c in enumerate(((.60, .08, .10), (.88, .40, .06), (.70, .08, .08), (.80, .12, .10), (.80, .16, .10),
                               (.86, .22, .08), (.90, .40, .05), (.93, .66, .10), (.90, .74, .10))):
            p = K.revolve(f'stub_{i}', [(0, 0), (.0033, 0), (.0036, .0006), (.0036, .150), (0, .150)], K.material(f'knife_stub_{i}', c, .4), 20)
            parts.append(K.move(p, (groove(1.5+i*1.02), -.080, VALLEY+.0040), (-90, 0, 0)))
        return parts
    # one section across all grooves, for the ridges and the comb
    line = []
    for i in range(24):
        x = groove(i)
        line += [(x-.0038, RIDGE), (x-.0018, VALLEY), (x+.0018, VALLEY), (x+.0038, RIDGE)]
    x0, x1 = groove(0)-PITCH/2-.0002, groove(23)+PITCH/2+.0002
    outline = [(x0, .0009), (x1, .0009), (x1, RIDGE)]+line[::-1]+[(x0, RIDGE)]
    parts.append(K.extrude('grooves', outline, -.0785, .0405, black, axes='xzy'))
    parts.append(K.extrude('comb', outline, .0545, .0745, black, axes='xzy'))
    for name, y0, y1 in (('low_front', -.0920, -.0786), ('low_middle', .0406, .0544), ('low_back', .0746, .0920)):
        parts.append(K.box(name, (x0, y0, .0009), (x1, y1, VALLEY), black))
    for s in (-1, 1):
        a, b = sorted((s*(x1+.0002), s*(w/2-.0010)))
        side = K.box('side', (a, -.0790, .0009), (b, .0790, RIDGE+.0005), black, .0008, 1)
        side.name = 'side_left' if s < 0 else 'side_right'
        for y in (.004, .029):
            K.cut(side, K.move(K.revolve('hollow', [(0, 0), (.0095, 0), (.0095, .02), (0, .02)], blank, 24), (s*(w/2-.017), y, .0030)))
        parts.append(side)
    return parts


@K.model
def white_tiles(n=5, size=.300, joint=.0045):
    """White glazed floor tiles with dark dirty joints, flush. The corner of four tiles at (0, 0)."""
    white, dark = K.material('knife_tile', (.80, .80, .79), .18), K.material('knife_joint', (.16, .15, .14), .8)
    import bmesh
    bm = bmesh.new()
    c = sorted({round(k*size+s*joint/2, 6) for k in range(-n, n+1) for s in (-1, 1)})
    v = [[bm.verts.new((x, y, 0)) for y in c] for x in c]
    low = [[bm.verts.new((x, y, -.02)) for y in c] for x in c]
    m = len(c)-1
    for i in range(m):
        for j in range(m):
            bm.faces.new((v[i][j], v[i+1][j], v[i+1][j+1], v[i][j+1]))
            bm.faces.new((low[i][j+1], low[i+1][j+1], low[i+1][j], low[i][j]))
    for i in range(m):
        for a, b in (((i, 0), (i+1, 0)), ((m, i), (m, i+1)), ((i+1, m), (i, m)), ((0, i+1), (0, i))):
            bm.faces.new((v[b[0]][b[1]], v[a[0]][a[1]], low[a[0]][a[1]], low[b[0]][b[1]]))
    ob = K._object('tiles', bm, white)
    K.paint(ob, dark, lambda q, k: q.z > -1e-4 and min(abs(q.x/size-round(q.x/size)), abs(q.y/size-round(q.y/size)))*size < joint/2)
    return [ob]


@K.model
def floor_things():
    """What else lies on the floor there: a torn trading card and the blue box."""
    card = K.extrude('card', K.rounded_rect((-.023, -.027), (.023, .027), .003, 4), .0002, .0006, K.material('knife_card', (.62, .12, .12), .4))
    edge = K.extrude('card_edge', K.rounded_rect((-.0255, -.0295), (.0255, .0295), .004, 4), 0, .00015, K.material('knife_card_edge', (.86, .88, .92), .4))
    box = K.extrude('blue_box', K.rounded_rect((-.19, -.12), (.19, .12), .02, 5), 0, .16, K.material('knife_box_blue', (.36, .68, .78), .4), .006, 2)
    return [K.move(card, (-.302, -.071, 0), (0, 0, -10)), K.move(edge, (-.302, -.071, 0), (0, 0, -10)), K.move(box, (-.03, .345, 0), (0, 0, -5))]
