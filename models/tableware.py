"""Plates, cups, bottles. Everything stands on z = 0 with its axis at the origin."""
from math import atan2, cos, pi, sin

import bmesh

from models import kit as K, textures as T


@K.model
def glass_plate(r=.100, rim=.014):
    glass = K.material('pale_glass', (.80, .87, .86), .05)
    top = [(0, .0052), (r*.66, .0052), (r*.76, .0062), (r*.90, rim*.72), (r*.975, rim*.97), (r*.99, rim), (r, rim*.95)]
    low = [(r*.985, rim*.78), (r*.90, rim*.42), (r*.79, .0020), (r*.72, .0004), (r*.70, 0), (r*.68, .0004), (r*.665, .0016), (0, .0016)]
    return [K.revolve('glass_plate', K.smooth(top, 3)[:-1]+K.smooth(low, 3), glass, 96)]


@K.model
def dinner_plate(r=.122, height=.029, t=.0019, rgb=(.93, .70, .66)):
    """Melamine plate with a flat floor, a steep curved wall and a low foot."""
    glaze = K.material('melamine', rgb, .28)
    out = [(0, .0014), (r*.60, .0014), (r*.66, .0014), (r*.67, 0), (r*.71, 0), (r*.72, .0014), (r-.0185, .0014),
           (r-.0135, .0030), (r-.0100, .0068), (r-.0076, .0120), (r-.0040, .0200), (r-.0002, height-.0008),
           (r-.0006, height-.0001)]
    inner = [(r-.0014, height), (r-t*.95, height-.0010), (r-.0040-t*.93, .0205), (r-.0076-t*.93, .0127),
             (r-.0100-t*.9, .0082), (r-.0135-t*.6, .0030+t*.75), (r-.0190, .0014+t), (r*.60, .0014+t), (0, .0014+t)]
    return [K.revolve('dinner_plate', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), glaze, 96)]


@K.model
def tumbler(r=.031, height=.088, fill=.72, drink=(.93, .80, .45)):
    """Straight glass with a drink in it."""
    glass = K.material('pale_glass', (.80, .87, .86), .05)
    wall = [(0, 0), (r*.86, 0), (r*.90, .002), (r, height-.001), (r-.0008, height), (r-.0020, height-.001),
            (r*.93, height*fill+.0002), (0, height*fill+.0002)]
    g = K.revolve('tumbler', wall, glass, 64)
    K.paint(g, K.material('drink', drink, .10), lambda c, n: (c.x**2+c.y**2)**.5 < r*.90 and c.z > .01 or (n.z < .5 and .006 < c.z < height*fill))
    return [g]


@K.model
def bottle(r=.031, height=.205):
    """Half-litre drink bottle with a printed sleeve and a screw cap."""
    tea = K.material('bottle_tea', (.90, .76, .30), .10)
    sleeve = K.material('sleeve', rough=.35, image=T.sleeve(K.TEX/'sleeve.png'))
    cap = K.material('cap', (.93, .92, .86), .4)
    z0, z1 = .030, .128
    low = [(0, .003), (r*.55, .003), (r*.72, 0), (r*.90, .001), (r, .009), (r, .018), (r*.965, .022), (r*.965, z0-.003), (r, z0-.001)]
    up = [(r, z1+.001), (r*.97, z1+.006), (r, .142), (r*.93, .156), (r*.60, .176), (r*.42, .184), (r*.42, .190), (0, .190)]
    body = K.revolve('bottle', low+[(r, z0), (r, z1)]+up, tea, 64)
    K.paint(body, sleeve, lambda c, n: z0-.0012 < c.z < z1+.0012)
    uv = body.data.uv_layers['UVMap'].data                # the print fills the sleeve
    for f in body.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], (body.data.vertices[body.data.loops[li].vertex_index].co.z-z0)/(z1-z0)
    screw = K.extrude('cap', [((.0148+.0004*(k % 2))*cos(2*pi*k/72), (.0148+.0004*(k % 2))*sin(2*pi*k/72)) for k in range(72)], .1885, height, cap, .0008, 2)
    return [K.join(body, screw)]


@K.model
def coaster(r=.034, height=.006, rgb=(.17, .16, .15)):
    return [K.revolve('coaster',
                      [(0, 0), (r-.001, 0), (r, .001), (r, height-.001), (r-.001, height), (r-.004, height), (r-.005, height-.0015), (0, height-.0015)],
                      K.material('coaster', rgb, .6), 64)]


@K.model
def cup(r=.048, height=.066, rgb=(.95, .93, .87)):
    """Wide ceramic cup, its ear towards +x."""
    glaze = K.material('cup_glaze', rgb, .12)
    out = [(0, .0020), (r*.56, .0020), (r*.60, 0), (r*.66, .0004), (r*.76, .006), (r*.91, .020), (r*.985, .040),
           (r, height-.003), (r-.0008, height-.0006), (r-.0018, height)]
    inner = [(r-.0030, height-.0008), (r-.0036, height-.004), (r*.985-.0038, .040), (r*.90-.0040, .022), (r*.74-.003, .0105), (r*.50, .0066), (0, .0062)]
    body = K.revolve('cup', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), glaze, 72)
    ear = K.smooth([(r*.93, height*.80), (r+.010, height*.86), (r+.021, height*.74), (r+.021, height*.52), (r+.011, height*.36), (r*.86, height*.30)], 5)
    return [K.join(body, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-.0048, -.0026), (.0048, .0026), .0022, 3), glaze, (0, 1, 0)))]


@K.model
def spoon(length=.150, rgb=(.88, .66, .25)):
    """Slim coffee spoon along z, its handle end at z = 0 and its bowl at z = -length. It is thinnest along x; the bowl opens to +x."""
    gold = K.material('gold', rgb, .20, 1.)
    #        z/length half width thickness depth of the bowl, shift along x
    keys = [(0, .0006, .0012, 0, 0), (.004, .0020, .0018, 0, 0), (.02, .0026, .0020, 0, 0), (.30, .0021, .0020, 0, 0),
            (.62, .0017, .0021, 0, 0), (.735, .0018, .0021, 0, .0004),
            (.765, .0032, .0018, .0006, .0012), (.80, .0074, .0013, .0028, .0024), (.86, .0112, .0012, .0050, .0036),
            (.92, .0112, .0012, .0050, .0036), (.965, .0082, .0012, .0032, .0030),
            (.99, .0040, .0011, .0010, .0018), (1, .0008, .0009, 0, .0012)]
    m, loops = 10, []
    for s, w, t, d, x in K.smooth(keys, 5):
        w, t = max(w, .0004), max(t, .0006)
        u = [-1+2*k/m for k in range(m+1)]
        low = [(x-d*(1-a*a)-t/2*(1-.75*a**4), w*a) for a in u]
        high = [(x-d*(1-a*a)+t/2*(1-.75*a**4), w*a) for a in u]
        loops.append([(p, q, -s*length) for p, q in low+high[::-1]])
    return [K.loft('spoon', loops, gold)]


@K.model
def vase(height=.15, blossoms=9, rgb=(.92, .92, .88), petals=(.66, .58, .80)):
    """Ceramic vase with a bunch of small flowers."""
    white, green, lilac = K.material('vase', rgb, .25), K.material('leaf', (.30, .45, .26), .7), K.material('blossom', petals, .8)
    k = height/.15 if height < .09 else 1                # a very low one is the whole shape pressed flat
    body = K.revolve('vase', [(p.x, max(p.y, 0)) for p in K.smooth([(0, 0), (.024, 0), (.034, .012*k), (.040, .045*k),
            (.030, .095*k), (.016, .128*k), (.018, height)], 4)[:-1]]
                     + [(.018, height), (.0165, height+.0008), (.0148, height), (.0130, .128*k), (.0135, .110*k), (0, .108*k)], white, 48)
    parts = [body]
    for i in range(blossoms):
        a, lean = 2*pi*i/blossoms*2.4, .35+.65*((i*5) % 7)/7
        top = (.055*lean*cos(a), .055*lean*sin(a), height+.075+.030*((i*3) % 5)/5)
        foot = (.0085*cos(2*pi*i/blossoms), .0085*sin(2*pi*i/blossoms), .1085*k)
        mid = tuple((p+q)/2+(0, 0, .012)[k] for k, (p, q) in enumerate(zip(foot, top)))
        parts.append(K.sweep(f'stem_{i}',
                             K.smooth([foot, (foot[0]*1.1, foot[1]*1.1, height+.004), mid if mid[2] > height+.01 else top, top], 4),
                             K.circle(.0011, 8), green))
        n = 40
        head = K.revolve(f'blossom_{i}', [(0, -.010), (.008, -.009), (.0165, -.001), (.0150, .006), (.008, .010), (0, .0105)], lilac, n)
        for v in head.data.vertices:                     # frilled petals
            q = (v.co.x**2+v.co.y**2)**.5
            f = 1+.22*sin(5*atan2(v.co.y, v.co.x))*min(1, q/.012)
            v.co.x *= f
            v.co.y *= f
        parts.append(K.move(head, top, (25*lean*sin(-a), 25*lean*cos(a), 0)))
    return parts


@K.model
def bread_plate(r=.080, height=.018, well=.62):
    """Small white porcelain plate: a flat well, a wide sloping rim and a foot ring."""
    glaze = K.material('porcelain', (.95, .955, .95), .12)
    w, t = r*well, .0042
    top = [(0, .0050), (w*.90, .0050), (w, .0056), (w+.004, .0078), (w+.010, .0104), (r-.006, height-.0022), (r-.0016, height-.0002), (r-.0004, height-.0006)]
    low = [(r, height-.0014), (r-.0008, height-.0026), (r-.006, height-.0022-t), (w+.010, .0104-t), (w+.003, .0040),
           (w-.001, .0008), (w-.0025, 0), (w-.0045, .0004), (w-.0060, .0018), (0, .0018)]
    return [K.revolve('bread_plate', K.smooth(top, 3)[:-1]+K.smooth(low, 3), glaze, 96)]


@K.model
def cola_bottle(r=.031, height=.200):
    """Clear drink bottle, nearly empty, with a red sleeve and a red cap."""
    clear, red = K.material('bottle_clear', (.80, .84, .86), .08), K.material('cola_red', (.80, .10, .09), .35)
    white, dark = K.material('sleeve_white', (.94, .93, .92), .4), K.material('cola', (.30, .10, .06), .15)
    z0, z1 = .022, .066
    side = [(0, .003), (r*.50, .003), (r*.62, 0), (r*.84, 0), (r*.96, .003), (r, .009), (r*.985, z0-.002), (r, z0), (r, z1),
            (r*.985, z1+.0015), (r*.95, .076), (r*.985, .088), (r*.96, .104), (r*.985, .118),
            (r*.93, .140), (r*.70, .162), (r*.45, .176), (r*.42, .180), (r*.42, .186), (0, .186)]
    body = K.revolve('bottle', side[:5]+K.smooth(side[5:-3], 3)+side[-2:], clear, 64)
    K.paint(body, dark, lambda c, n: c.z < z0-.0025)
    K.paint(body, red, lambda c, n: z0-.0025 < c.z < z1+.001)
    K.paint(body, white, lambda c, n: .034 < c.z < .054 and abs(atan2(c.y, c.x) % (2*pi/3)-pi/3) < .30)
    cap = K.extrude('cap', [((.0148+.0004*(k % 2))*cos(2*pi*k/72), (.0148+.0004*(k % 2))*sin(2*pi*k/72)) for k in range(72)], .1845, height, red, .0008, 2)
    return [K.join(body, cap)]


@K.model
def juice_cup(r=.043, height=.105, fill=.40):
    """Clear plastic cup with a lid, a straw and a layered drink left at the bottom."""
    clear, straw = K.material('cup_clear', (.84, .87, .88), .10), K.material('straw', (.93, .93, .91), .5)
    foot, h = r*.72, height
    at = lambda z: foot+(r-foot)*z/h
    zs = [.004, h*fill*.45, h*fill*.72, h*fill, h*.70, h-.006]
    body = K.revolve('cup', [(0, .0015), (foot-.004, .0015), (foot-.002, 0), (foot, .001)]+[(at(z), z) for z in zs]
                     + [(r+.0035, h-.005), (r+.0040, h-.002), (r+.0030, h+.001), (r-.003, h+.0015), (r-.005, h-.001), (0, h-.001)], clear, 64)
    K.paint(body, K.material('juice_brown', (.52, .27, .08), .2), lambda c, n: .001 < c.z < h*fill*.45 and n.z < .5)
    K.paint(body, K.material('juice_yellow', (.80, .70, .20), .2), lambda c, n: h*fill*.45 < c.z < h*fill*.72 and n.z < .5)
    K.paint(body, K.material('juice_green', (.45, .62, .30), .2), lambda c, n: h*fill*.72 < c.z < h*fill and n.z < .5)
    pipe = K.sweep('straw', [(0, 0, h-.004), (.010, .004, h+.085)], K.circle(.0032, 16), straw)
    return [K.join(body, pipe)]


@K.model
def leafy_plant(r=.052, height=.085, leaves=26):
    """White pot with a bushy green plant."""
    white, soil = K.material('pot_white', (.93, .94, .94), .35), K.material('soil', (.16, .12, .09), .95)
    greens = [K.material(f'leaf_{i}', c, .5) for i, c in enumerate(((.16, .40, .14), (.22, .50, .17), (.12, .32, .12)))]
    f = r*.76
    pot = K.revolve('pot', [(0, 0), (f-.002, 0), (f, .002), (r-.0005, height-.002), (r-.002, height),
                            (r-.0045, height-.001), (r-.0075, height-.012), (0, height-.012)], white, 64)
    K.paint(pot, soil, lambda c, n: n.z > .9 and c.z > height-.015)
    parts = [pot]
    for i in range(leaves):
        a = 2.399963*i
        s = (i+.5)/leaves                                # inner leaves stand up, outer ones hang over the rim
        out, up, size = .018+.075*s, .115-.085*s*s, .040+.012*((i*7) % 5)/5
        d, n = (cos(a), sin(a)), (-sin(a), cos(a))
        foot = (.022*s*d[0], .022*s*d[1], height-.0125)
        tip = (out*d[0], out*d[1], height+up)
        path = K.smooth([foot, (foot[0]*.5+tip[0]*.35, foot[1]*.5+tip[1]*.35, height+up*.62), tip], 5)
        parts.append(K.sweep(f'stalk_{i}', path, K.circle(.0011, 8), greens[2]))
        m, fall = 8, .25+1.05*s
        rib = []                                         # middle of the leaf: how far out and how high
        for k in range(11):
            e = k/10*size*1.7
            rib.append((e*cos(fall*k/10)*(.35+.65*s), e*(.75*(1-s)-.55*k/10*s)))
        loops = []
        for k in range(11):
            u = k/10
            w = size*.62*max(sin(pi*u**.72)**.8 if 0 < u < 1 else 0, .02)
            p, q = rib[max(k-1, 0)], rib[min(k+1, 10)]
            l = ((q[0]-p[0])**2+(q[1]-p[1])**2)**.5
            nx, nz = -(q[1]-p[1])/l, (q[0]-p[0])/l        # the blade is folded and thick along its own normal
            row = [((2*j/m-1)*w, .22*w*abs(2*j/m-1)) for j in range(m+1)]
            loops.append([(tip[0]+d[0]*(rib[k][0]+nx*c)+n[0]*a, tip[1]+d[1]*(rib[k][0]+nx*c)+n[1]*a, tip[2]+rib[k][1]+nz*c)
                          for a, c in [(a, c-.0006) for a, c in row]+[(a, c+.0006) for a, c in row[::-1]]])
        parts.append(K.loft(f'leaf_{i}', loops, greens[i % 3]))
    return parts


def _oak(path):
    """Oiled oak veneer, grain along u."""
    import numpy as np
    n = 2048
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.05*T._noise(n, n, (5, 2), 4)
    rings = .5+.5*np.sin(2*np.pi*13*v+7*T._noise(n, n, (4, 1), 3))
    streak, pores = T._noise(n, n, (140, 3), 4), T._noise(n, n, (600, 16), 2)
    rgb = T._mix([.80, .625, .425], [.685, .490, .300], np.clip(.40*rings+.75*(streak-.18), 0, 1))
    return T._save(path, rgb*(1-.13*np.clip((pores-.60)*5, 0, 1))[..., None])


@K.model
def oak_table(width=1.39, side=.47, bulge=.235, lean=.115, ground=-.74):
    """Oak meeting table with white legs: a straight front edge along +x from the origin, sides leaning in, and a bowed far edge.
    Its top is at z = 0."""
    oak, edge = K.material('oak', rough=.42, image=_oak(K.TEX/'oak.jpg')), K.material('oak_edge', (.70, .50, .31), .5)
    white = K.material('leg_white', (.88, .88, .87), .4)
    corners = [(0, 0), (width, 0), (width-lean, side)]
    arc = [(width-lean-(width-2*lean)*k/24, side+bulge*(1-(2*k/24-1)**2)) for k in range(1, 24)]
    line, r, out = corners+arc+[(lean, side)], .018, []
    for i, (x, y) in enumerate(line):                    # round the four corners
        a, b = line[i-1], line[(i+1) % len(line)]
        if 2 < i < len(line)-1:
            out.append((x, y))
            continue
        u, v = [((q[0]-x), (q[1]-y)) for q in (a, b)]
        u, v = [(q[0]/(q[0]**2+q[1]**2)**.5*r, q[1]/(q[0]**2+q[1]**2)**.5*r) for q in (u, v)]
        out += [(x+u[0]*(1-t)**2+v[0]*t**2, y+u[1]*(1-t)**2+v[1]*t**2) for t in (0, .2, .4, .6, .8, 1)]
    top = K.extrude('table_top', out, -.025, 0, edge, .0015, 2)
    K.paint(top, oak, lambda c, n: n.z > .9)
    parts = [K.box_uv(top, .9)]
    feet = [(.10, .07), (width-.10, .07), (width-lean-.09, side), (lean+.09, side)]
    for i, (x, y) in enumerate(feet):
        parts.append(K.box(f'leg_{i}', (x-.025, y-.025, ground), (x+.025, y+.025, -.0251), white, .003, 2))
    for i, (a, b) in enumerate(((0, 1), (3, 2))):
        parts.append(K.box(f'rail_{i}', (feet[a][0]+.0251, feet[a][1]-.012, -.075), (feet[b][0]-.0251, feet[b][1]+.012, -.0251), white, .002, 2))
    return parts


def _polished(path):
    """Dark green-grey polished concrete."""
    n = 1024
    soft = .6*T._noise(n, n, (5, 5), 5)+.4*T._noise(n, n, (60, 60), 3)
    return T._save(path, T._mix([.17, .215, .20], [.30, .345, .33], soft))


@K.model
def white_hall(floor='planks', x0=-4.2, x1=3.6, y0=-2.8, y1=4.6, h=2.55, pier=1.15, windows=(-2.9, -.9, 1.5)):
    """Large white hall with a high beamed ceiling, tube and pendant lamps, black-framed windows in the far wall, a white pier, a
    coat stand and two far desks. floor: planks, dark (polished green-grey) or grey (planks). Its floor is at z = -0.74."""
    from models.household import grey_planks
    ground = -.74
    paper = dict(planks=(T.planks, 1.45, .45), dark=(_polished, 2.4, .20), grey=(grey_planks, 1.45, .4))[floor]
    wall, dark = K.material('hall_wall', (.87, .88, .885), .85), K.material('window_frame', (.12, .14, .15), .35)
    sky, white = K.material('window_day', (.72, .80, .78), .2, emit=.55), K.material('desk_white', (.90, .91, .92), .38)
    lamp, black = K.material('tube', (1., .985, .95), .5, emit=22.), K.material('lamp_black', (.05, .05, .055), .4)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground),
                            K.material(f'hall_{floor}', rough=paper[2], image=paper[0](K.TEX/f'hall_{floor}.jpg'))), paper[1]),
             K.box('wall_left', (x0-.2, y0, ground), (x0, y1+.2, h), wall), K.box('wall_right', (x1, y0, ground), (x1+.2, y1+.2, h), wall),
             K.box('wall_front', (x0, y0-.2, ground), (x1, y0, h), wall), K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    back = K.box('wall_back', (x0, y1, ground), (x1, y1+.2, h), wall)
    for i, a in enumerate(windows):
        b, za, zb = a+1.5, -.10, 1.65
        K.cut(back, K.box('hole', (a, y1-.1, za), (b, y1+.12, zb), wall))
        fr = K.box(f'frame_{i}', (a, y1+.02, za), (b, y1+.07, zb), dark)
        for k in range(3):
            for c, d in ((za+.05, 1.10), (1.15, zb-.05)):
                K.cut(fr, K.box('pane', (a+.05+k*.4833, y1, c), (a+.05+k*.4833+.4333, y1+.1, d), dark))
        parts += [K.bevel(fr, .004, 2), K.box(f'day_{i}', (a+.03, y1+.050, za+.03), (b-.03, y1+.058, zb-.03), sky)]
    parts.append(back)
    for i in range(4):                                   # ceiling beams, lamps between them
        y = y0+(y1-y0)*(i+.5)/4
        parts.append(K.box(f'beam_{i}', (x0+.0005, y-.09, h-.22), (x1-.0005, y+.09, h-.0005), wall, .01, 2))
    for i, (x, y) in enumerate(((-2.2, -.95), (.4, -.95), (-1.2, .9), (1.3, .9), (-2.2, 2.7), (.3, 2.7))):
        parts += [K.box(f'tube_{i}', (x-.6, y-.045, h-.46), (x+.6, y+.045, h-.41), lamp, .008, 2)]
        parts += [K.box(f'wire_{i}_{s}', (x+s*.5-.002, y-.002, h-.4099), (x+s*.5+.002, y+.002, h-.0002), black) for s in (-1, 1)]
    for i, (x, y) in enumerate(((1.4, 3.3), (2.3, 3.7), (3.0, 3.1))):
        shade = K.revolve(f'pendant_{i}', [(0, .115), (.03, .115), (.05, .10), (.15, .012), (.155, 0), (.148, 0), (.045, .088), (0, .088)], black, 40)
        parts += [K.move(shade, (x, y, h-.95)), K.box(f'cord_{i}', (x-.003, y-.003, h-.8349), (x+.003, y+.003, h-.0002), black)]
    if pier is not None:
        parts.append(K.box('pier', (pier, 2.6, ground), (pier+.28, 3.0, h-.0002), wall, .006, 2))
    for i, (x, y) in enumerate(((-3.2, 2.9), (-1.6, 3.5))):
        parts.append(K.box(f'desk_top_{i}', (x-.65, y-.35, -.03), (x+.65, y+.35, 0), white, .003, 2))
        parts += [K.box(f'desk_leg_{i}_{a}{b}', (x+a*.6-.02, y+b*.3-.02, ground), (x+a*.6+.02, y+b*.3+.02, -.0301), white) for a in (-1, 1) for b in (-1, 1)]
        parts += [K.box(f'screen_{i}', (x-.28, y+.10, .10), (x+.28, y+.13, .44), black, .004, 2),
                  K.box(f'screen_foot_{i}', (x-.03, y+.131, .0002), (x+.03, y+.15, .30), black)]
    wood = K.material('stand_wood', (.33, .14, .10), .45)
    x, y = -.35, 3.4
    stand = K.revolve('coat_stand',
                      [(0, ground), (.17, ground), (.17, ground+.025), (.03, ground+.045), (.018, ground+.06), (.016, .98), (0, .985)],
                      wood, 32)
    parts.append(K.move(stand, (x, y, 0)))
    for i in range(6):
        a, z = 2.1*i, .45+.09*i
        parts.append(K.sweep(f'peg_{i}', [(x+.012*cos(a), y+.012*sin(a), z), (x+.13*cos(a), y+.13*sin(a), z+.07)], K.circle(.007, 10), wood))
    return parts


@K.model
def fish_fillet(width=.0464, length=.047, t=.026):
    """Square piece of fish lying on z = 0: pale meat with dark skin on top and a scrap of fat at one corner."""
    meat, skin = K.material('fish_meat', (.90, .885, .85), .45), K.material('fish_skin', (.10, .125, .16), .32)
    line = K.subdivide(K.rounded_rect((-width/2, -length/2), (width/2, length/2), .009, 8), .005)      # flat flanks
    steps = [(.86, 0), (.955, .0012), (.988, .0036), (1, .0070), (1, t-.0070), (.990, t-.0042), (.965, t-.0018), (.90, t-.0003), (.60, t+.0008), (.25, t+.0012)]
    ob = K.loft('fish', [[(x*f, y*f, 0) for x, y in line] for f in (.2, .55)]+[[(x*f, y*f, z) for x, y in line] for f, z in steps], meat)
    K.paint(ob, skin, lambda c, nz: c.z > t-.0068+.0012*sin(c.x*330)*cos(c.y*270))
    return [ob]


@K.model
def rim_dish(a=.0875, b=.0625, rim=.024, slope=.55, t=.0036, low=.006, rgb=(.945, .95, .945)):
    """White porcelain plate or oval dish with half axes a, b. Its rim is a band of even thickness `t`, `rim` wide, that rises
    outwards by `slope`; `low` is the height of the band's middle at its inner edge, `low + slope*rim` at its outer edge."""
    glaze, n = K.material('porcelain_dish', rgb, .12), 128
    v = t*(1+slope**2)**.5/2                             # half the thickness, measured upright
    ring = lambda d, z: [((a-d)*cos(2*pi*k/n), (b-d)*sin(2*pi*k/n), z) for k in range(n)]
    mid = lambda d: low+slope*(rim-d)
    flat = max(low-v-.0014, .0016)                       # underside of the well
    inner = min(a, b)
    under = [(inner*.96, flat), (inner*.6, flat), (rim+.0150, flat), (rim+.0125, .0005), (rim+.0118, 0), (rim+.0092, 0),
             (rim+.0082, .0006), (rim+.0050, max(flat, low-v-.0024)), (rim+.0015, mid(rim)-v-.0004)]
    band = [(d, mid(d)-v) for d in (rim-.001, rim*.6, rim*.3, .0016)]
    lip = [(.0004, mid(0)-v+.0003), (0, mid(0)-v*.3), (.0001, mid(0)+v*.45), (.0009, mid(.0009)+v-.0001)]
    top = [(d, mid(d)+v) for d in (.0022, rim*.3, rim*.6, rim-.001)]+[(rim+.0022, mid(rim)+v-.0010),
            (rim+.0060, max(flat+t, low+v-.0022)), (rim+.0110, flat+t), (inner*.6, flat+t), (inner*.96, flat+t)]
    return [K.loft('dish', [ring(d, z) for d, z in under+band+lip+top], glaze)]


def _walnut(path):
    """Dark brown wood veneer, grain along v."""
    import numpy as np
    n = 1024
    fine, wide = T._noise(n, n, (3, 170), 4), T._noise(n, n, (2, 14), 3)
    return T._save(path, T._mix([.245, .165, .135], [.135, .085, .072], np.clip(.55*fine+.6*(wide-.2), 0, 1)))


@K.model
def bow_table(width=1.4, depth=.74, bow=(.03, .03), finish='white', hole=None, ground=-.74):
    """Meeting table with bowed sides, centred on the origin, its top at z = 0. finish: white, walnut or oak; hole = (x, y) of a cable grommet."""
    skin = {'white': ((.90, .91, .92), .32), 'walnut': (None, .30), 'oak': (None, .42)}[finish]
    top = K.material(f'bow_{finish}', rgb=skin[0], rough=skin[1]) if skin[0] else K.material(f'bow_{finish}', rough=skin[1],
                     image=(_walnut if finish == 'walnut' else _oak)(K.TEX/f'{finish}.jpg'))
    edge = top if finish == 'white' else K.material(f'edge_{finish}', *(((.13, .085, .07), .45) if finish == 'walnut' else ((.70, .50, .31), .5)))
    leg = K.material('leg_white', (.88, .88, .87), .4) if finish != 'walnut' else K.material('leg_dark', (.10, .10, .105), .4, .5)
    x, y = width/2, depth/2
    line = [(p[0]+p[0]/x*bow[0]*(1-(p[1]/y)**2), p[1]+p[1]/y*bow[1]*(1-(p[0]/x)**2)) for p in K.subdivide(K.rounded_rect((-x, -y), (x, y), .022, 6), .06)]
    slab = K.extrude('table_top', line, -.025, 0, edge, .0015, 2)
    if edge != top:
        K.paint(slab, top, lambda c, n: n.z > .9)
    parts = [slab]
    if hole:
        K.cut(slab, K.move(K.revolve('drill', [(0, -.04), (.030, -.04), (.030, .02), (0, .02)], edge, 48), (*hole, 0)))
        ring = K.revolve('grommet',
                         [(.0298, -.018), (.0298, -.0002), (.034, .0001), (.0335, .0016), (.027, .0018), (.0255, .0004), (.0255, -.018)],
                         K.material('grommet', (.80, .81, .82), .4), 48)
        parts.append(K.move(ring, (*hole, 0)))
    K.box_uv(slab, .9)
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'leg_{i}', (a*(x-.08)-.022, b*(y-.08)-.022, ground), (a*(x-.08)+.022, b*(y-.08)+.022, -.0251), leg, .003, 2))
    for i, b in enumerate((-1, 1)):
        parts.append(K.box(f'rail_{i}', (-x+.1025, b*(y-.08)-.012, -.072), (x-.1025, b*(y-.08)+.012, -.0251), leg, .002, 2))
    return parts


@K.model
def tissue_box(size=(.22, .12, .085)):
    """Black leather tissue box with an oval slot in its lid and pale stitching."""
    hide, thread = K.material('box_leather', (.035, .045, .045), .42), K.material('stitch', (.55, .60, .58), .7)
    x, y, z = size[0]/2, size[1]/2, size[2]
    body = K.box('box', (-x, -y, 0), (x, y, z), hide, .004, 3)
    oval = [(.062*cos(2*pi*k/48), .021*sin(2*pi*k/48)) for k in range(48)]
    K.cut(body, K.extrude('slot', oval, z-.014, z+.01, K.material('box_inside', (.16, .20, .19), .8)))
    parts = [body]
    for i, (a, b) in enumerate((((-x+.007, -y-.0004), (x-.007, -y-.0004)), ((-x+.007, y+.0004), (x-.007, y+.0004)))):
        for j, h in enumerate((.007, z-.007)):
            parts.append(K.sweep(f'stitch_{i}{j}', [(*a, h), (*b, h)], K.circle(.0006, 6), thread, (0, 0, 1)))
    return parts


@K.model
def white_wall(length=3.2, height=2.0, ledge=.55, ground=-.74):
    """White plastered wall along x whose face is at y = 0, with a boxed beam in front of it, its underside at z = `ledge`."""
    paint, skirt = K.material('hall_wall', (.87, .88, .885), .85), K.material('skirting_grey', (.55, .57, .57), .5)
    x = length/2
    return [K.box('wall', (-x, 0, ground), (x, .12, height), paint, .003, 2),
            K.box('skirting', (-x+.001, -.013, ground+.0002), (x-.001, -.0002, ground+.08), skirt, .003, 2)] + \
        ([K.box('beam', (-x+.001, -.11, ledge), (x-.001, -.0002, ledge+.12), paint, .004, 2)] if ledge else [])


def _gingham(path):
    """One check of a pale yellow and white gingham cloth, woven."""
    import numpy as np
    n = 512
    y, x = (np.mgrid[0:n, 0:n]+.5)/n
    weave = .5+.5*np.sin(2*np.pi*64*x)*np.sin(2*np.pi*64*y)
    dye = .5*((x*4 % 1) < .5)+.5*((y*4 % 1) < .5)
    return T._save(path, T._mix([.96, .955, .94], [.93, .73, .46], dye)*(.95+.05*weave)[..., None])


@K.model
def gingham_table(r=.46, drop=.24, ground=-.74):
    """Round table under a gingham cloth that hangs down in folds; its top is at z = 0. Cloth and table top are one solid."""
    cloth, leg, n = K.material('gingham', rough=.85, image=_gingham(K.TEX/'gingham.jpg')), K.material('leg_white', (.88, .88, .87), .4), 288
    fold = lambda a, d: 1+d*(.055+.030*sin(13*a+.6)+.016*sin(29*a+1.9)*d)
    ring = lambda s, z, d: [(s*r*fold(2*pi*k/n, d)*cos(2*pi*k/n), s*r*fold(2*pi*k/n, d)*sin(2*pi*k/n), z) for k in range(n)]
    rows = [(.30, -drop, .9),
            (.95, -drop, 1)]+[(1, -drop+.002, 1)]+[(1, -drop*q, q**.8) for q in (.85, .7, .55, .4, .27, .16, .08)]+[(.998, -.009, .02),
            (.993, -.0035, 0), (.984, -.0009, 0), (.972, 0, 0), (.6, 0, 0), (.25, 0, 0)]
    top = K.box_uv(K.loft('cloth', [ring(*q) for q in rows], cloth), .092)
    foot = K.revolve('foot',
                     [(0, ground), (.26, ground), (.26, ground+.012), (.05, ground+.030), (.035, ground+.05), (.035, -drop-.0001), (0, -drop-.0001)],
                     leg, 48)
    return [top, foot]


@K.model
def ribbed_glass_wall(length=3.4, height=2.0, pitch=.034, ground=-.74):
    """Partition of ribbed, frosted, bluish glass along x whose face is at y = 0, between white posts."""
    glass, frame = K.material('ribbed_glass', (.60, .70, .73), .22), K.material('desk_white', (.90, .91, .92), .38)
    x, parts = length/2, []
    for i in range(3):
        a, b = -x+length*i/3+.0201, -x+length*(i+1)/3-.0201
        m = round((height-ground-.10)/pitch)
        rib = [(-(.008*abs(sin(pi*k/6))), ground+.0501+(height-ground-.1002)*k/(6*m)) for k in range(6*m+1)]
        parts.append(K.extrude(f'pane_{i}', [(.03, height-.0501), (.03, ground+.0501)]+rib, a, b, glass, axes='yzx'))
        parts.append(K.box(f'post_{i}', (-x+length*i/3-.02, -.02, ground), (-x+length*i/3+.02, .05, height), frame, .003, 2))
    parts.append(K.box('post_3', (x-.02, -.02, ground), (x+.02, .05, height), frame, .003, 2))
    return parts+[K.box(f'rail_{i}_{j}', (-x+length*i/3+.0201, -.015, z), (-x+length*(i+1)/3-.0201, .045, z+.05), frame,
                        .002, 2) for i in range(3) for j, z in enumerate((ground, height-.05))]


@K.model
def cutter_knife(length=.145, width=.019):
    """Yellow snap-blade cutter lying along x on z = 0, its blade drawn in, the nose towards +x."""
    shell, rail, slide = K.material('cutter_yellow', (.95, .73, .05), .35), K.material('cutter_steel', (.70, .71, .72), .3, .9), K.material('cutter_grip', (.06, .06, .065), .5)
    x, y = length/2, width/2
    line = [(-x, -y*.8), (-x+.004, -y), (x-.022, -y), (x-.002, -y*.42), (x, -y*.30), (x, y*.52), (x-.004, y*.62), (x-.030, y), (-x+.004, y), (-x, y*.8)]
    body = K.extrude('shell', line, 0, .0105, shell, .0016, 3)
    K.cut(body, K.box('slot', (-x+.014, -.0036, .0070), (x+.01, .0036, .02), shell))
    return [body, K.box('rail', (-x+.016, -.0033, .0071), (x-.003, .0033, .0088), rail, .0003, 1), K.box('slider', (.012, -.0050, .0106), (.040, .0050, .0140), slide, .0012, 2), K.box('slider_foot', (.014, -.0030, .0089), (.038, .0030, .0105), slide)]


@K.model
def oak_round_table(r=.44, finish='oak', ground=-.74):
    """Round table with a wooden top at z = 0 on a white column with a round foot."""
    top = K.material(f'bow_{finish}', rough=.36, image=(_walnut if finish == 'walnut' else _oak)(K.TEX/f'{finish}.jpg'))
    leg = K.material('leg_white', (.88, .88, .87), .4)
    slab = K.revolve('table_top', [(0, -.025), (r-.004, -.025), (r-.001, -.0235), (r, -.020), (r, -.004), (r-.0012, -.0012), (r-.004, 0), (0, 0)], top, 128)
    foot = K.revolve('foot',
                     [(0, ground), (.27, ground), (.27, ground+.010), (.05, ground+.026), (.038, ground+.045), (.038, -.05), (.10, -.0251), (0, -.0251)],
                     leg, 64)
    return [K.box_uv(slab, .9), foot]


def _grid_cloth(path, w, d):
    """The whole unfolded cloth, w x d metres: white with thin black squares, a plain runner down the middle with small printed pictures."""
    from PIL import Image, ImageDraw
    s = 2048/max(w, d)
    im = Image.new('RGB', (round(w*s), round(d*s)), (240, 241, 243))
    p = ImageDraw.Draw(im)
    at = lambda x, y: ((x+w/2)*s, (d/2-y)*s)
    line = (46, 47, 54)
    for k in range(-20, 21):
        p.line([at(k*.0714+.02, -d), at(k*.0714+.02, d)], fill=line, width=3)
        p.line([at(-w, k*.0714), at(w, k*.0714)], fill=line, width=3)
    p.rectangle([*at(-.115, d), *at(.155, -d)], fill=(236, 236, 238), outline=line, width=5)
    for x, y, a, b, c in ((-.02, .22, .055, .035, (176, 112, 66)), (.05, .235, .035, .03, (205, 150, 92)), (.03, .19, .03, .022, (190, 128, 80))):
        p.ellipse([*at(x-a, y+b), *at(x+a, y-b)], fill=c, outline=(120, 74, 44), width=3)
    for x, y, a in ((-.035, .08, .030), (.01, .055, .024)):
        p.ellipse([*at(x-a, y+a), *at(x+a, y-a)], fill=(222, 228, 190), outline=(150, 160, 120), width=3)
        p.ellipse([*at(x-a*.35, y+a*.35), *at(x+a*.35, y-a*.35)], outline=(150, 160, 120), width=2)
    p.rectangle([*at(-.06, -.15), *at(-.005, -.215)], fill=(52, 54, 62))
    p.rectangle([*at(-.045, -.115), *at(-.02, -.148)], outline=(70, 72, 80), width=3)
    im.save(path, quality=92)
    return path


@K.model
def grid_cloth_table(width=1.0, depth=.62, drop=.17, ground=-.74, cloth='grid'):
    """Table under a cloth, its top at z = 0: white with black squares and a runner ('grid'), or peach with a gingham border, a flower and
    lettering ('peach'), or white and dusty pink squares with round corners ('check'). Cloth and table top are one solid, on four white legs."""
    w, d = width+2*drop, depth+2*drop
    cloth, leg = K.material(f'{cloth}_cloth', rough=.85, image={'grid': _grid_cloth, 'peach': _peach_cloth,
            'check': _check_cloth}[cloth](K.TEX/f'{cloth}_cloth.jpg', w, d)), K.material('leg_white', (.88, .88, .87), .4)
    base = K.subdivide(K.rounded_rect((-width/2, -depth/2), (width/2, depth/2), .02, 6), .02)
    m = len(base)

    def ring(f, z, q):
        out = []
        for i, (x, y) in enumerate(base):
            (ax, ay), (bx, by) = base[i-1], base[(i+1) % m]
            nx, ny = by-ay, ax-bx
            k = (nx*nx+ny*ny)**.5
            far = max(0, 1-(((width/2-abs(x))**2+(depth/2-abs(y))**2)**.5)/.16)
            e = q*(.006+.004*sin(31*x+23*y)+.030*far)
            out.append((x*f+nx/k*e, y*f+ny/k*e, z))
        return out
    rows = [(.4, -drop, 1.), (.97, -drop, 1.),
            (1, -drop+.002, 1.)]+[(1, -drop*q, q**.8) for q in (.8, .6, .42, .27, .15, .07)]+[(.9992, -.0045, .02),
            (.997, -.0012, 0), (.994, 0, 0), (.8, 0, 0), (.4, 0, 0)]
    top = K.loft('cloth', [ring(*q) for q in rows], cloth)
    uv = (top.data.uv_layers.get('UVMap') or top.data.uv_layers.new(name='UVMap')).data
    for f in top.data.polygons:
        flat, c = abs(f.normal.z) > .7, f.center
        side = 0 if flat else (1 if abs(f.normal.x) > abs(f.normal.y) else 2)
        for li in f.loop_indices:
            v = top.data.vertices[top.data.loops[li].vertex_index].co
            x, y = v.x, v.y
            if side == 1:
                x = (width/2-v.z)*(1 if c.x > 0 else -1)
            elif side == 2:
                y = (depth/2-v.z)*(1 if c.y > 0 else -1)
            uv[li].uv = min(max(x/w+.5, 0), 1), min(max(y/d+.5, 0), 1)
    a, b = width/2-.05, depth/2-.05
    return [top]+[K.box(f'leg_{i}', (sx*a-.018, sy*b-.018, ground), (sx*a+.018, sy*b+.018, -drop-.0001), leg, .003,
                        2) for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]


def _peach_cloth(path, w, d):
    """The whole unfolded cloth, w x d metres: peach, a white and beige gingham border along both long sides, chains of small rings, a flower, a word."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    s = 2048/max(w, d)
    nx, ny = round(w*s), round(d*s)
    y, x = np.mgrid[0:ny, 0:nx]
    x, y = x/s-w/2, d/2-y/s
    rgb = T._mix([.885, .775, .705], [.915, .815, .750], T._noise(ny, nx, (6, 6), 4))
    check = .5*((x/.052 % 1) < .5)+.5*((y/.052 % 1) < .5)
    rgb = np.where((np.abs(y) > .195)[..., None], T._mix([.95, .945, .95], [.86, .77, .70], check), rgb)
    im = Image.fromarray((np.clip(rgb*(.975+.03*T._noise(ny, nx, (300, 300), 2))[..., None], 0, 1)*255).astype(np.uint8))
    p, white = ImageDraw.Draw(im), (246, 243, 243)
    at = lambda a, b: ((a+w/2)*s, (d/2-b)*s)
    for k in range(-26, 27):
        for b in (-.172, .172):
            r = .011 if k % 3 == 0 else .007
            p.ellipse([*at(.019*k-r, b+r*.7), *at(.019*k+r, b-r*.7)], outline=white, width=4)
    for k in range(5):
        a = 2*pi*k/5+.3
        q = .034
        p.ellipse([*at(.19+.036*cos(a)-q*.72, .03+.036*sin(a)+q*.72), *at(.19+.036*cos(a)+q*.72, .03+.036*sin(a)-q*.72)], fill=white)
    p.ellipse([*at(.178, .042), *at(.202, .018)], fill=(214, 160, 120))
    try:
        font = ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf', round(.11*s))
    except OSError:
        font = ImageFont.load_default(round(.11*s))
    for text, a, b in (('Flower', .02, -.055), ('Jasmine', -.29, .13)):
        p.text(at(a, b), text, fill=white, font=font)
    im.save(path, quality=92)
    return path


def _check_cloth(path, w, d, pitch=.082):
    """The whole unfolded cloth, w x d metres: white and dusty pink squares with rounded corners."""
    import numpy as np
    s = 2048/max(w, d)
    nx, ny = round(w*s), round(d*s)
    y, x = np.mgrid[0:ny, 0:nx]
    x, y = (x/s-w/2)/pitch+40, (d/2-y/s)/pitch+40
    odd = ((np.floor(x)+np.floor(y)) % 2)*2-1
    a, b = np.abs(x % 1-.5), np.abs(y % 1-.5)                   # white squares meet in thin bridges: the pink ones are round
    round_off = np.hypot(np.maximum(a-.28, 0), np.maximum(b-.28, 0))-.205
    pink = np.clip(np.where(odd > 0, -round_off, -1)*pitch*s*.8+.5, 0, 1)
    fold = T._noise(ny, nx, (9, 9), 4)
    rgb = T._mix([.90, .905, .915], [.62, .43, .455], pink)*(.955+.07*fold)[..., None]
    return T._save(path, rgb)


@K.model
def white_fridge(angle=125., shelves=(.45, .74, .945), width=.50, depth=.56, height=1.27, split=.375):
    """Light grey refrigerator, white inside, with glass shelves in white front strips. x right, y into it, z up from the floor, origin in the middle of
    the front. The door above `split` hangs on the right and is turned `angle` degrees, the freezer's below is closed. `shelves`: heights of the upper sides."""
    grey, white = K.material('fridge_grey', (.74, .75, .77), .35), K.material('fridge_liner', (.89, .905, .915), .32)
    glass, seal = K.material('fridge_glass', (.76, .83, .83), .06), K.material('fridge_grey_seal', (.55, .56, .57), .6)
    dark = K.material('fridge_foot', (.10, .10, .11), .6)
    w, z0, z1 = width/2, split+.035, height-.052
    body = K.box('white_fridge_body', (-w, 0, .030), (w, depth, height), grey, .006, 3)
    zm = (z0+z1)/2
    ring = lambda y, a, q: [(x, y, z) for x, z in K.rounded_rect((-a, z0-q), (a, z1+q), .022, 6)]
    K.cut(body, K.loft('white_fridge_hollow',
                       [ring(-.02, .2250, .004), ring(0, .2230, .003), ring(.010, .2200, .001), ring(.150, .2022, 0), ring(depth-.050, .1950, -.006)],
                       white))
    K.paint(body, white, lambda c, n: n.y < -.9 and c.y < .004 and c.z > split+.012)
    parts = [body]
    for i, z in enumerate(shelves):
        parts.append(K.box(f'white_shelf_{i}', (-.1935, .1680, z-.0045), (.1935, depth-.068, z), glass, .0008, 2))
        parts.append(K.box(f'white_strip_{i}', (-.1990, .1560, z-.0085), (.1990, .1678, z+.0004), white, .0022, 3))
        for s in (-1, 1):                                # ledges along both walls
            a, b = s*.2060, s*.1840
            parts.append(K.box(f'white_ledge_{i}_{s}', (min(a, b), .175, z-.0130), (max(a, b), depth-.075, z-.0048), white, .0015, 2))
    for i, (x, y) in enumerate(((-w+.05, .05), (w-.05, .05), (-w+.05, depth-.05), (w-.05, depth-.05))):
        parts.append(K.revolve(f'white_fridge_foot_{i}', [(0, 0), (.018, 0), (.020, .002), (.020, .0298), (0, .0298)], dark, 24))
        K.move(parts[-1], (x, y, 0))
    parts.append(K.box('freezer_door', (-w, -.052, .045), (w, -.0070, split), grey, .008, 4))
    parts.append(K.box('freezer_seal', (-w+.012, -.0068, .055), (w-.012, -.0002, split-.010), seal, .001, 1))
    # The open door in its own frame: hinge at the origin, closed along -x, its inside at +y.
    b, d, lo, hi = width-.002, .045, split+.010, height-.002
    leaf = K.box('white_fridge_door', (-b, -d, lo), (0, 0, hi), grey, .008, 4)
    rim = lambda m, y, r: [(x, y, z) for x, z in K.rounded_rect((-b+m, lo+m), (-m, hi-m), r, 6)]
    door = [leaf, K.loft('white_door_seal', [rim(.008, -.002, .012), rim(.008, .0050, .012), rim(.011, .0080, .012)], seal),
            K.loft('white_door_liner', [rim(.030, .0010, .020), rim(.030, .0120, .020), rim(.036, .0220, .018)], white)]
    for i, (z, h) in enumerate(((lo+.055, .11), (lo+.36, .08), (lo+.60, .06))):
        bin = K.box(f'white_bin_{i}', (-b+.040, .0200, z), (-.040, .105, z+h), white, .010, 3)
        K.cut(bin, K.box('bin_hollow', (-b+.044, .0260, z+.004), (-.044, .101, z+h+.05), white, .007, 3))
        door.append(bin)
    for p in door:
        K.move(p, (w-.001, -.012, 0), (0, 0, angle))
    return parts+door+[K.box('white_fridge_hinge', (w-.055, -.034, height+.0002), (w-.004, .030, height+.0080), seal, .0012, 2)]


@K.model
def half_litre_cola(r=.0353, height=.232):
    """Full half-litre bottle of cola: a waist above the foot, a straight red label (z .085 to .140), clear shoulders above the drink, a red cap."""
    from models.cold import _cola_label
    dark, clear = K.material('cola_dark', (.045, .025, .020), .07), K.material('bottle_clear', (.80, .84, .86), .08)
    red, print_ = K.material('cola_red', (.80, .10, .09), .35), K.material('cola_label', rough=.38, image=_cola_label(K.TEX/'cola_label.png'))
    low = [(r*.98, .008), (r*.985, .020), (r*.90, .036), (r*.86, .050), (r*.90, .066), (r*.985, .080), (r, .0855)]
    top = [(r, .1395), (r*.985, .146), (r*.93, .160), (r*.78, .176), (r*.58, .190), (r*.45, .200), (.0145, .2060)]
    side = [(0, .004), (r*.50, .004), (r*.64, .0004), (r*.84, 0), (r*.94, .002)]+K.smooth(low, 3)+K.smooth(top, 3)+[(0, .2060)]
    body = K.revolve('cola', side, dark, 72)
    K.paint(body, clear, lambda c, n: c.z > .172)
    K.paint(body, print_, lambda c, n: .086 < c.z < .139 and abs(n.z) < .1)
    uv = (body.data.uv_layers.get('UVMap') or body.data.uv_layers.new(name='UVMap')).data
    for f in body.data.polygons:
        if f.material_index:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], min(max((body.data.vertices[body.data.loops[li].vertex_index].co.z-.0855)/.054, 0), 1)
    ring = K.revolve('neck_ring', [(0, .2055), (.0158, .2055), (.0167, .2062), (.0167, .2084), (.0158, .2091), (0, .2091)], clear, 72)
    cap = K.extrude('cola_cap',
                    [((.0147+.0003*(k % 2))*cos(2*pi*k/120), (.0147+.0003*(k % 2))*sin(2*pi*k/120)) for k in range(120)],
                    .2088, height, red, .0009, 2)
    return [K.join(K.join(body, ring), cap)]


@K.model
def wood_lid_jar(r=.0375, lid=.0158, neck=.047, height=.0810):
    """Pink scent diffuser with domed shoulders on z = 0; a wooden stopper of radius `lid` reaches from `neck` to `height`."""
    glaze, wood = K.material('diffuser_pink', (.86, .70, .69), .16), K.material('diffuser_wood', rough=.5, image=_oak(K.TEX/'oak.jpg'))
    dome = [(r, .026), (r*.985, .031), (r*.93, .036), (r*.82, .0405), (r*.66, .0435), (lid*1.08, .0452), (lid*.90, neck-.0008)]
    body = K.revolve('diffuser',
                     [(0, .002), (r*.70, .002), (r*.74, 0), (r*.90, 0), (r*.97, .0015), (r, .006)]+K.smooth(dome, 3)+[(lid*.88, neck+.001), (0, neck+.001)],
                     glaze, 96)
    cap = K.revolve('stopper', [(0, neck), (lid-.0012, neck), (lid, neck+.0012), (lid, height-.0014), (lid-.0014, height), (0, height)], wood, 72)
    return [K.join(body, K.fit_uv(cap, (-lid*4, -lid*4), (lid*4, lid*4), (0, 1)))]


@K.model
def disc_table(r=.300, height=.42):
    """Low round table on the floor: a disc of brownish glass in a white hoop on four bent white rods, a small pale shelf below it. The top is at z = `height`."""
    glass, white = K.material('table_smoke_glass', (.50, .45, .39), .12), K.material('leg_white', (.88, .88, .87), .4)
    pale = K.material('shelf_pale', (.72, .68, .60), .35)
    top = K.revolve('table_top',
                    [(0, height-.008), (r-.0135, height-.008), (r-.0125, height-.0072), (r-.0125, height-.0008), (r-.0135, height), (0, height)],
                    glass, 128)
    hoop = K.revolve('hoop', [(r-.0122, height-.020), (r-.001, height-.020), (r, height-.019), (r, height+.0015),
                              (r-.001, height+.0025), (r-.0112, height+.0025), (r-.0122, height+.0015)], white, 128)
    parts = [top, hoop, K.revolve('shelf', [(0, .130), (.150, .130), (.152, .132), (.152, .139), (.150, .141), (0, .141)], pale, 96)]
    for i in range(4):
        a = pi/4+i*pi/2
        at = lambda q, z: (q*cos(a), q*sin(a), z)
        parts.append(K.sweep(f'rod_{i}',
                             K.smooth([at(r-.0075, height-.0203), at(r-.030, .28), at(.158, .135), at(r-.060, .02), at(r-.050, .0062)], 6),
                             K.circle(.0055, 14), white))
    return parts


@K.model
def travel_mug(r=.040, foot=.031, height=.175):
    """Cream travel mug with a brown lid and a brown sleeve on one side."""
    cream, brown = K.material('mug_cream', (.86, .81, .70), .4), K.material('mug_brown', (.20, .11, .08), .5)
    at = lambda z: foot+(r-foot)*z/height
    body = K.revolve('travel_mug', [(0, 0), (foot-.002, 0), (foot, .002), (at(.008), .008), (at(.140), .140), (0, .140)], cream, 72)
    K.paint(body, brown, lambda c, n: c.z < .0085 or (abs(atan2(c.y, c.x)) < .45 and abs(n.z) < .3))
    cap = K.revolve('mug_lid', [(0, .1402), (r-.001, .1402), (r+.0015, .142), (r+.002, .158), (r-.001, .165), (r-.004, height), (0, height)], brown, 72)
    return [body, cap]


@K.model
def slant_planter(length=.125, depth=.055, height=.062):
    """Dark red box, higher at the back, with a bunch of green leaves in it."""
    red, soil = K.material('planter_red', (.22, .075, .070), .4), K.material('soil', (.16, .12, .09), .95)
    x, y = length/2, depth/2
    box = K.extrude('planter', [(-y+.004, 0), (y, 0), (y, height), (-y, height*.80)], -x, x, red, .002, 2, axes='yzx')
    K.cut(box, K.box('hollow', (-x+.004, -y+.007, height*.62), (x-.004, y-.004, height*2), soil))
    greens = [K.material(f'leaf_{i}', c, .5) for i, c in enumerate(((.16, .40, .14), (.22, .50, .17), (.12, .32, .12)))]
    parts = [box]
    for i in range(12):
        px, a, up = -x+.018+(length-.036)*((i*5) % 12)/11, 2.4*i, .028+.006*((i*7) % 5)
        foot = (px, .001+.006*sin(a), height*.62+.0002)
        tip = (px+.016*cos(a), .004+.018*sin(a), height+up)
        parts.append(K.sweep(f'sprig_{i}', K.smooth([foot, (px, 0, height*.8+up*.5), tip], 4), K.circle(.0011, 8), greens[2]))
        blade = K.loft(f'blade_{i}', [[(q[0], q[1], h) for q in K.oval(0, 0, w, w*.45, w*.45, 2, 12)] for h, w in ((0, .0015),
                (.008, .0065), (.018, .0080), (.028, .0050), (.034, .0008))], greens[i % 3])
        parts.append(K.move(blade, tip, (35*sin(a), 35*cos(a), 57*i)))
    return parts


@K.model
def shoulder_flask(r=.0396, height=.097, shoulder=.072, collar=.0140, throat=.076):
    """Frosted scent bottle: a straight round body, a sloping shoulder and a gold collar, open at the top."""
    glass, gold = K.material('flask_frosted', (.83, .86, .85), .30), K.material('flask_gold', (.80, .66, .38), .25, .9)
    z, n = height, throat                                # the collar starts at the throat
    side = [(r*.95, .0025), (r, .009), (r, shoulder-.004), (r*.985, shoulder), (r*.93, shoulder+.0015), (collar*1.3, n-.0012), (collar*.92, n)]
    body = K.revolve('flask', [(0, .002), (r*.70, .002), (r*.74, 0), (r*.90, 0)]+K.smooth(side, 3)+[(collar*.90, n+.001), (0, n+.001)], glass, 96)
    ring = K.revolve('collar', [(0, n), (collar*.93, n), (collar*.95, n+.001), (collar*.97, z-.006), (collar, z-.0045), (collar, z-.001), (collar-.001, z), (collar-.0042, z), (collar-.005, z-.001), (collar-.005, z-.012), (0, z-.012)], gold, 72)
    return [K.join(body, ring)]


@K.model
def ribbed_vase(height=.120, rim=.0200, belly=.0275, foot=.0230, wall=.0025):
    """Slim white vase with flat flutes, open and empty inside."""
    china, n = K.material('fluted_china', (.92, .94, .94), .25), 96
    ring = lambda q, z, d=0.: [(q*(1+d*cos(12*2*pi*k/n))*cos(2*pi*k/n), q*(1+d*cos(12*2*pi*k/n))*sin(2*pi*k/n), z) for k in range(n)]
    side = [(foot*.96, .0008), (foot, .003), (belly*.97, .25*height), (belly, .45*height), (belly*.97, .62*height), (rim*1.10, .82*height), (rim*.96, .92*height), (rim, height-.0012)]
    side = [(p.x, p.y) for p in K.smooth([(q, z, 0) for q, z in side], 4)]
    rows = [ring(foot*.60, .0012), ring(foot*.66, 0), ring(foot*.90, 0)]+[ring(q, z, .022*sin(pi*z/height)) for q, z in side]+[ring(rim-wall*.5, height), ring(rim-wall, height-.0012)]
    rows += [ring(q-wall-.0006, z) for q, z in side[::-1][3:-3]]+[ring(foot-wall-.003, .0050), ring(foot*.5, .0045)]
    return [K.loft('vase', rows, china)]


@K.model
def yellow_bunch(r=.0044, bare=.150, turn=0., bend=0.):
    """Bunch of artificial flowers. The stems, a stiff bundle of radius `r`, start at the origin and rise along z; leaves begin at `bare`, the
    flowers stand 50 to 110 mm above that. Three yellow and cream heads, a fern to the +x side. `bend`: below 130 mm the stems curve away
    from the straight line, at the lower end by this much towards +x (as seen after `turn`), as wires that lean on a rim do."""
    stem, leaf, fern = K.material('bunch_stem', (.33, .36, .20), .6), K.material('bunch_leaf', (.33, .50, .29), .6), K.material('bunch_fern', (.50, .62, .36), .6)
    n = 40
    ring = lambda q, z: [(q*(1+.10*cos(5*2*pi*k/n))*cos(2*pi*k/n), q*(1+.10*cos(5*2*pi*k/n))*sin(2*pi*k/n), z) for k in range(n)]
    q = r/1.05
    if bend:                                             # rows every 5 mm, also for the jaws
        c, d = bend*cos(turn*pi/180), -bend*sin(turn*pi/180)
        curve = lambda q, z: [(x+c*max(0, 1-z/.130)**2, y+d*max(0, 1-z/.130)**2, z) for x, y, z in ring(q, z)]
        k = round((bare+.010)/.005)
        bundle = K.loft('bundle', [curve(q*.7, 0), curve(q, .0012)]+[curve(q, .002+(bare+.010)*i/k) for i in range(1, k+1)]+[ring(q*.7, bare+.020)], stem)
    else:
        bundle = K.loft('bundle', [ring(q*.7, 0), ring(q, .0012), ring(q, bare*.5), ring(q, bare+.012), ring(q*.7, bare+.020)], stem)
    parts = [bundle]
    for i, (x, y, z, size, tone) in enumerate(((-.020, -.004, .082, .031, (.93, .84, .52)), (.028, .010, .074, .022, (.92, .60, .16)), (.004, .030, .066, .024, (.90, .72, .22)), (-.004, -.030, .060, .020, (.92, .74, .24)))):
        parts.append(K.sweep(f'stalk_{i}', K.smooth([(x*.06, y*.06, bare+.004), (x*.55, y*.55, bare+z*.5), (x, y, bare+z-size*.35)], 5), K.circle(.0014, 8), stem))
        petal, m = K.material(f'bunch_petal_{i}', tone, .8), 48
        rows = []
        for j, (f, h) in enumerate(((.25, -.50), (.70, -.42), (.96, -.12), (.84, -.02), (1., .10), (.80, .26), (.84, .34), (.56, .50), (.55, .56), (.20, .62))):
            rows.append([(size*f*(1+.09*sin(8*t+j*1.3))*cos(t), size*f*(1+.09*sin(8*t+j*1.3))*sin(t), size*(h+.05*sin(8*t+j))) for t in [2*pi*k/m for k in range(m)]])
        parts.append(K.move(K.loft(f'head_{i}', rows, petal), (x, y, bare+z), (-300*y, 300*x, 40*i)))

    def blade(name, a, reach, rise, wide, mat, z=0.):    # a leaf of 1.2 mm along a bent rib
        rib = K.smooth([(.0035*cos(a), .0035*sin(a), bare+z), (reach*.5*cos(a), reach*.5*sin(a), bare+z+rise), (reach*cos(a), reach*sin(a), bare+z+rise*.85)], 5)
        rows, m = [], len(rib)
        for k, p in enumerate(rib):
            w = wide*max(sin(pi*(k+.35)/(m+.1)), .10)
            s, c = sin(a), cos(a)
            rows.append([(p[0]-s*u*w, p[1]+c*u*w, p[2]+v) for u, v in ((-1, 0), (0, .0016), (1, 0), (1, -.0012), (0, .0004), (-1, -.0012))][::-1])
        return K.loft(name, rows, mat)
    for i in range(6):
        parts.append(blade(f'leaf_{i}', 2*pi*i/6+.3, .048+.006*(i % 2), .020+.008*(i % 3), .0125, leaf, .003*(i % 2)))
    for i, a in enumerate((-.25, .05, .35)):
        parts.append(blade(f'fern_{i}', a, .088-.012*i, .050+.008*i, .0075, fern, .009))
    return [K.move(p, rot=(0, 0, turn)) for p in parts]


@K.model
def cream_basket(size=(.360, .236), height=.156, taper=.020, wall=.0024):
    """Cream plastic basket with closed walls, holes near its corners and in its floor, a thick rim and a grip slot in each short side.
    Origin under its middle, the long side along x."""
    cream, r = K.material('basket_cream', (.90, .88, .78), .42), .042
    a, b = size[0]/2-.004, size[1]/2-.004

    def loop(z, off):
        s = taper*(1-z/height)+off
        return [(x, y, z) for x, y in K.rounded_rect((-a+s, -b+s), (a-s, b-s), r-off, 10)]
    lip = height-.010
    body = K.loft('basket', [loop(0, .0015), loop(.0015, 0), loop(lip-.001, 0), loop(lip, -.004), loop(height-.001, -.004), loop(height, -.003)], cream)
    K.cut(body, K.loft('hollow', [loop(.0040, wall), loop(height+.01, wall)], cream))
    hole, bms = K.circle(.0021, 10), [bmesh.new() for _ in range(3)]

    def pin(bm, x, y, lo, hi, order):
        ends = [[bm.verts.new([(x+p, y+q, h)[k] for k in order]) for p, q in hole] for h in (lo, hi)]
        bm.faces.new(ends[0][::-1])
        bm.faces.new(ends[1])
        for k in range(len(hole)):
            bm.faces.new([ends[0][k-1], ends[0][k], ends[1][k], ends[1][k-1]])
    for i in range(-10, 11):                             # floor
        for j in range(-5, 6):
            pin(bms[0], i*.0135, j*.0135, -.01, .012, (0, 1, 2))
    for i in range(6):                                   # walls, thinning out away from the corners and towards the rim
        for j in range(7-max(0, i-2)):
            for s in (-1, 1):
                pin(bms[1], s*(a-taper-r-.002-i*.0125), .022+.0135*j, -.2, .2, (0, 2, 1))
                if i < 3:
                    pin(bms[2], s*(b-taper-r-.002-i*.0125), .022+.0135*j, -.3, .3, (2, 0, 1))
    for bm in bms:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        K.cut(body, K._object('pins', bm, cream))
    for x in (-a, a):
        K.cut(body, K.box('slot', (x-.04, -.037, height-.038), (x+.04, .037, height-.016), cream, .006, 3))
    return [body]


@K.model
def meeting_table(width=.81, depth=1.50, ground=-.74):
    """Dark brown meeting table on white legs; origin at the top under the middle of its front edge, the rear towards +y."""
    top, leg = K.material('meeting_brown', (.095, .070, .062), .30), K.material('meeting_leg', (.88, .88, .87), .4)
    parts = [K.box('table_top', (-width/2, 0, -.025), (width/2, depth, 0), top, .0015, 2)]
    for i, (x, y) in enumerate(((-1, .06), (1, .06), (-1, depth-.10), (1, depth-.10))):
        parts.append(K.box(f'leg_{i}', (x*(width/2-.09)-.022, y, ground), (x*(width/2-.09)+.022, y+.04, -.0251), leg, .003, 2))
    for i, y in enumerate((.068, depth-.092)):
        parts.append(K.box(f'rail_{i}', (-width/2+.1125, y, -.075), (width/2-.1125, y+.024, -.0251), leg, .002, 2))
    return parts
