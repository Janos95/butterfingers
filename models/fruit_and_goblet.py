"""Things of (far starts on tables and counters). Names start with goblet_."""
from math import atan2, cos, pi, sin

import numpy as np

from models import kit as K, textures as T


def _kernels(path, a=(.97, .88, .10), b=(.80, .62, .03), rows=14, along=34):
    """Rows of maize kernels: along the picture's width the cob's length, round it the height."""
    h, w = 512, 1024
    y, x = np.mgrid[0:h, 0:w]
    v = y/h*rows
    u = x/w*along+.5*(np.floor(v) % 2)
    d = np.hypot((u % 1-.5)*1.05, (v % 1-.5)*1.05)
    return T._save(path, T._mix(list(b), list(a), np.clip(1.25-2.1*d, 0, 1)))


@K.model
def fruit_corn(length=.145, r=.0157):
    """Yellow plastic toy corn cob, tapered: its slim round end towards -x, the blunt one towards +x; `r` in the middle. Lies on z = 0, origin under its middle. Rings every 5 mm for the jaws."""
    skin = K.material('fruit_corn', rough=.42, image=_kernels(K.TEX/'fruit_corn.jpg'))
    at, of = [0, .012, .035, .08, .20, .50, .80, .92, .97, 1.], [.15, .42, .60, .74, .87, 1., 1.17, 1.24, 1.19, .90]
    s = np.unique(np.r_[at, np.linspace(.08, .92, 26)].round(4))
    q = np.interp(s, at, of)
    n = 40
    ob = K.loft('corn', [[((k-.5)*length, w*r*cos(2*pi*j/n), w*r*sin(2*pi*j/n)+max(w*r, 0)) for j in range(n)] for k, w in zip(s, q)], skin)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        c = [ob.data.vertices[ob.data.loops[i].vertex_index].co for i in f.loop_indices]
        w = [r*float(np.interp(p.x/length+.5, at, of)) for p in c]
        an = [(atan2(p.z-m, p.y)/(2*pi)) % 1 for p, m in zip(c, w)]
        if max(an)-min(an) > .5:
            an = [x+1 if x < .5 else x for x in an]
        for i, p, x in zip(f.loop_indices, c, an):
            uv[i].uv = min(max(p.x/length+.5, .002), .998), x
    return [ob]


@K.model
def red_strawberry(d=.0430, h=.0460, flat=.0004):
    """Red plastic toy strawberry on its side: green calyx towards -x, tip towards +x, `d` wide. Lies on z = 0 on a small flat spot, points about every 4 mm."""
    red, green = K.material('goblet_berry', (.74, .035, .015), .32), K.material('goblet_calyx', (.035, .30, .085), .45)
    r, n = d/2, 36
    prof = [(.04, .30), (.10, .56), (.18, .78), (.27, .92), (.36, .99), (.44, 1.), (.52, .985), (.60, .94), (.68, .86), (.76, .75), (.84, .60), (.91, .44), (.965, .28), (.995, .10)]
    ob = K.loft('berry', [[((x-.5)*h, w*r*cos(2*pi*k/n), max(w*r*sin(2*pi*k/n)+r, flat)-flat) for k in range(n)] for x, w in prof], red)
    K.paint(ob, green, lambda c, nn: c.x < h*(-.5+.13+.15*abs(cos(4*atan2(c.z-r, c.y)))))
    return [ob]


@K.model
def fruit_red_plate(r=.1350, h=.0310, well=.0850, floor=.0117):
    """Glossy red dinner plate on a foot ring, broad sloping rim. well: how far its floor is flat."""
    m = K.material('checkerboard_red_plate', (.62, .025, .020), .22)
    prof = [(0, .0060), (well-.023, .0060), (well-.021, 0), (well-.015, 0), (well-.011, .0060), (well+.004, .0085), (r-.003, h-.0050), (r, h-.0015), (r-.0012, h), (r-.0035, h), (well+.0045, floor+.0040), (well, floor+.0004), (well-.006, floor), (.045, floor), (.022, floor), (0, floor)]
    return [K.revolve('plate', prof, m, 80)]


@K.model
def short_level(long=.23, wide=.050, t=.021):
    """Short black spirit level lying on its side, longer along x: pale edges, three windows with yellow-green tubes."""
    black, pale, tube = K.material('checkerboard_level_black', (.03, .032, .035), .45), K.material('checkerboard_level_edge', (.62, .66, .46), .5), K.material('checkerboard_level_tube', (.55, .68, .06), .15)
    body = K.box('level', (-long/2, -wide/2+.0052, 0), (long/2, wide/2-.0052, t), black, .001, 1)
    parts = [body]
    for k, x in enumerate((-.36*long, 0, .36*long)):
        K.cut(body, K.box('window', (x-.016, -.011, t-.012), (x+.016, .011, t+.01), black))
        parts.append(K.box(f'tube_{k}', (x-.013, -.005, t-.0118), (x+.013, .005, t-.003), tube, .002, 2))
    return parts+[K.box(f'edge_{s}', (-long/2, s*(wide/2-.0025)-.0025, 0), (long/2, s*(wide/2-.0025)+.0025, t+.0012), pale, .0008, 1) for s in (-1, 1)]


def _maple():
    from models.rail_box import _pale_wood
    return K.material('goblet_maple', rough=.55, image=_pale_wood(K.TEX/'toybox_wood.jpg'))


@K.model
def goblet(r=.0242, rim=.0236, foot=.0214, height=.0584):
    """Turned wooden goblet, unpainted: a round foot, a short stem, a cup wide open above. Points every 4 mm where the jaws hold the cup."""
    out = [(0, 0), (.010, 0), (foot-.0012, 0), (foot, .0010), (foot, .0034), (foot-.0020, .0048), (.0130, .0070), (.0098, .0092), (.0088, .0125), (.0098, .0160), (.0140, .0188), (.0192, .0222), (.0222, .0262), (.0236, .0302), (r, .0342), (r, .0382), (r, .0422), (.0241, .0462), (.0239, .0502), (.0238, .0542), (rim, height-.0008), (rim-.0008, height)]
    inn = [(rim-.0022, height), (rim-.0028, height-.0010), (.0208, .0480), (.0200, .0400), (.0170, .0320), (.0110, .0270), (.0050, .0255), (0, .0252)]
    ob = K.revolve('goblet', out+inn, _maple(), 48)
    return [K.box_uv(ob, .3)]


@K.model
def wooden_cylinder(r=.0157, height=.0605, lean=.0103):
    """Wooden toy block: a slanting cylinder, both ends level, its top shifted by `lean` towards +y. The middle of its foot at 0."""
    n, rows = 40, 12
    lev = [(0, .0008), (.0008, 0)]+[(.0008+(height-.0016)*k/rows, 0) for k in range(1, rows)]+[(height-.0008, 0), (height, .0008)]
    ob = K.loft('cylinder', [[((r-d)*cos(2*pi*k/n), (r-d)*sin(2*pi*k/n)+lean*z/height, z) for k in range(n)] for z, d in lev], _maple())
    return [K.box_uv(ob, .3)]


@K.model
def wooden_wood_block(size=(.0290, .0290, .0133), hole=0.):
    """Unpainted wooden block on z = 0, longer along x, points every 5 mm; `hole`: radius of a hole upright through its middle."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    n, rows = K.subdivide([(a, -b), (a, b), (-a, b), (-a, -b)], .0052), max(2, round((h-.0012)/.0050))
    lev = [(0, .0006), (.0006, 0)]+[(.0006+(h-.0012)*k/rows, 0) for k in range(1, rows)]+[(h-.0006, 0), (h, .0006)]
    ob = K.loft('block', [[(x*(1-d/a), y*(1-d/b), z) for x, y in n] for z, d in lev], _maple())
    if hole:
        K.cut(ob, K.revolve('hole', [(0, -.01), (hole, -.01), (hole, h+.01), (0, h+.01)], _maple(), 24))
    return [K.box_uv(ob, .3)]


@K.model
def clear_pump_bottle(a=.0520, b=.0345, shoulder=.128, neck=.1925):
    """Nearly empty clear bottle of hand soap with a white pump: oval, long side along x, `a` and `b` half its sides, rounded shoulders, a white label in front and behind; the nozzle points towards -x and 30 degrees to +y. Its foot stands on z = 0.
    The jaws hold the round white collar (34 mm), which has points every 4 mm. It has walls and a hollow; the pump's lower end hangs in it."""
    clear, white = K.material('goblet_bottle', (.90, .92, .91), .10, clear=.90), K.material('tripod_pump', (.86, .87, .86), .4)
    label, print_ = K.material('goblet_label', (.84, .85, .85), .55), K.material('goblet_print', (.10, .14, .40), .5)
    n, r = 72, .0135
    ring = lambda x, y, z: [(p[0], p[1], z) for p in ((x*np.sign(cos(t))*abs(cos(t))**.88, y*np.sign(sin(t))*abs(sin(t))**.88) for t in 2*pi*np.arange(n)/n)]
    dome = lambda s, w: [(r-w+(a-r)*(1-(k/s)**2)**.5, r-w+(b-r)*(1-(k/s)**2)**.5, shoulder+(neck-shoulder-w)*k/s) for k in range(1, s+1)]
    out = [(a-.0060, b-.0060, 0), (a-.0025, b-.0025, .0008), (a, b, .0050)]+[(a, b, z) for z in np.linspace(.0050, shoulder, 26)[1:]]+dome(12, 0)
    body = K.loft('bottle', [ring(*q) for q in out], clear)
    w = .0016
    hollow = [(a-.0080, b-.0080, .0030),
              (a-w, b-w, .0080)]+[(a-w, b-w, z) for z in np.linspace(.0080, shoulder, 8)[1:]]+[(x, y, z) for x, y, z in dome(12, w)]
    K.cut(body, K.loft('hollow', [ring(*q) for q in hollow], clear))
    outside = lambda c: (abs(c.x)/a)**2.27+(abs(c.y)/b)**2.27 > .955
    K.paint(body, label, lambda c, m: outside(c) and abs(c.x) < .0360 and .020 < c.z < .113)
    K.paint(body, print_, lambda c, m: outside(c) and c.y > 0 and abs(c.x) < .0360 and .020 < c.z < .030)
    c0, c1, R = neck+.0002, neck+.0287, .0170
    collar = K.revolve('collar', [(0, c0), (R-.0008, c0),
                                  (R, c0+.0008)]+[(R, z) for z in np.linspace(c0+.0008, c1-.0010, 8)[1:]]+[(R-.0010, c1),
                                  (.0125, c1), (.0120, c1+.0045), (.0062, c1+.0060), (.0056, c1+.0120), (.0064, c1+.0200),
                                  (.0085, c1+.0215), (.0085, c1+.0290), (0, c1+.0305)], white, 48)
    head = K.sweep('nozzle', [(.0085, 0, c1+.0262), (-.0100, 0, c1+.0262), (-.0240, 0, c1+.0258), (-.0340, 0, c1+.0225)],
                   K.oval(0, 0, .0034, .0075, .0075, 2.4, 16), white, (0, 0, 1))
    K.join(collar, K.move(head, rot=(0, 0, -30)))
    inside = K.revolve('dip', [(0, .012), (.0032, .012), (.0032, .148), (.0075, .152), (.0080, neck-.0045), (0, neck-.0045)], white, 20)
    return [body, collar, inside]


@K.model
def dana_things():
    """What lies fixed on the maple counter of TRI+52ca9b6a+2023-10-31-17h-03m-54s, in the arm's frame, z = 0 on the counter: a red silicone scraper, a table knife, a fork with a dark handle, a flat bag of snacks, and a fork on the rack's wires."""
    from models.compost_trolley import _spoon_part
    red, steel = K.material('goblet_scraper', (.86, .07, .035), .4), K.material('ts_steel', (.60, .59, .57), .28, .85)
    brown, bag = K.material('goblet_fork_wood', (.16, .055, .03), .5), K.material('goblet_bag', (.30, .55, .50), .35)
    mark = K.material('goblet_bag_print', (.05, .06, .06), .4)
    lie = lambda o, p, q, z: K.move(o, (p[0], p[1], z), (0, 0, np.degrees(atan2(q[1]-p[1], q[0]-p[0]))))
    line = K.smooth([(0, .008), (.110, .0065), (.140, .010), (.152, .024), (.205, .029), (.236, .024), (.238, -.022),
                     (.225, -.028), (.152, -.024), (.140, -.010), (.110, -.0065), (0, -.008)], 3, True)
    parts = [lie(K.extrude('scraper', line, 0, .0085, red, .002, 2), (.8330, .1130), (.7370, .3350), .0002)]
    parts.append(lie(K.extrude('knife',
                               [(0, -.004), (.100, -.0045), (.112, -.010), (.190, -.010), (.212, -.004), (.216, .003), (.110, .0045), (0, .005)],
                               0, .0035, steel, .001, 1), (.7929, -.5076), (.6133, -.3858), .0002))
    fork = _spoon_part('fork_b', steel, .180, fork=True)
    K.paint(fork, brown, lambda c, n: c.x < .085)
    parts.append(lie(fork, (.8750, -.0600), (.7065, -.0660), .0002))
    s = K.loft('bag', [[(x*k, y*k, z) for x, y in K.rounded_rect((-.070, -.048), (.070, .048), .010, 5)] for k, z in ((.93, 0),
            (1., .004), (.97, .013), (.80, .024), (.45, .029))], bag)
    K.paint(s, mark, lambda c, n: abs(c.x) < .045 and c.y > .000 and c.z > .010)
    parts.append(K.move(s, (.9450, -.3350, .0002), (0, 0, -20)))
    parts.append(lie(_spoon_part('fork_c', steel, .170, fork=True), (.5500, .0850), (.6800, .0220), .0705))
    return parts
