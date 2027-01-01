"""Things for washing and cleaning, and the basins and tables they stand on."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K, room as R, textures as T


@K.model
def honey_table(r=.43, floor=-.74):
    """Round meeting table with a honey coloured top at z = 0 on one steel foot."""
    wood, edge = K.material('honey', rough=.34, image=_honey(K.TEX/'honey.jpg')), K.material('honey_edge', (.62, .42, .20), .5)
    steel = K.material('foot_dark', (.16, .165, .17), .45, .3)
    top = K.extrude('table_top', K.circle(r, 128), -.025, 0, edge, .0015, 2)
    K.paint(top, wood, lambda c, n: n.z > .9)
    foot = [(0, floor), (.25, floor), (.25, floor+.006), (.20, floor+.012), (.040, floor+.022), (.036, floor+.030),
            (.036, -.040), (.040, -.032), (.13, -.0302), (.13, -.0251), (0, -.0251)]
    return [K.box_uv(top, .9), K.revolve('table_foot', foot, steel, 64)]


def _honey(path):
    """Light wood veneer under yellowish varnish, grain along u."""
    import numpy as np
    n = 2048
    warp, fine = T._noise(n, n, (5, 2), 4), T._noise(n, n, (420, 10), 3)
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.03*warp
    rings = .5+.5*np.sin(2*np.pi*17*v+4*T._noise(n, n, (4, 1), 3))
    return T._save(path, T._mix([.74, .49, .22], [.63, .39, .15], np.clip(.20+.40*rings+.45*(fine-.4), 0, 1)))


@K.model
def tote(height=.92):
    """Black transport box with rounded corners, a recessed face and an overhanging lid. It stands on z = 0, its face towards -y."""
    dark, lid = K.material('tote_black', (.075, .085, .085), .42), K.material('tote_lid', (.050, .056, .057), .38)
    grey = K.material('tote_label', (.62, .64, .63), .5)
    b = K.extrude('tote', K.rounded_rect((-.29, -.27), (.29, .27), .06, 8), .05, height-.09, dark, .012, 3)
    K.cut(b, K.box('face', (-.23, -.29, .20), (.23, -.262, height-.17), dark, .010, 3))
    K.join(b, K.box('band', (-.20, -.275, .36), (.20, -.255, .47), dark, .012, 3))
    parts = [b,
             K.extrude('tote_lid', K.rounded_rect((-.31, -.29), (.31, .29), .07, 8), height-.0895, height-.03, lid, .016, 4),
             K.extrude('tote_top', K.rounded_rect((-.22, -.20), (.22, .20), .05, 8), height-.0298, height, lid, .012, 4),
             K.box('label', (-.075, -.2935, height-.075), (.075, -.2902, height-.045), grey, .001, 1)]
    for i, (x, y) in enumerate(((-.2, -.18), (.2, -.18), (-.2, .18), (.2, .18))):
        parts.append(K.move(K.revolve(f'wheel_{i}', [(0, -.018), (.022, -.018), (.0245, -.015), (.0245, .015), (.022, .018), (0, .018)], lid, 24),
                            (x, y, .0246), (0, 90, 0)))
    return parts


def ceramic():
    return K.material('sink_white', (.93, .945, .945), .10)


@K.model
def laundry_sink(spout=0., legs=.62, left=-.070, shelf=.120, dip=0., drain=None, back=.120, fall=0.):
    """White laundry sink: washboard on the left, deep basin on the right, deck and tap along the back (+y).
    The rim is at z = 0, 700 x 500 mm, the origin in its middle. The washboard's ribs reach z = -0.022. `spout` turns the tap's neck, in degrees;
    the basin starts at x = `left` and the washboard ends at y = `shelf`; with `dip` it is a smooth hollow that deep instead. `drain` = (x, y) sets the drain flush into the floor there; `back` is the y of
    the basin's back edge. `fall`: how steeply the floor rises away from the drain, over the first 150 mm (needs `drain`, which then lies at the lowest place)."""
    white, tapw = ceramic(), K.material('tap_white', (.90, .915, .915), .22)
    steel, dark = K.material('stand_steel', (.62, .63, .64), .30, .85), K.material('drain_dark', (.10, .10, .11), .5)
    X, Y = .35, .25

    def tray(z, x0, x1, y0, y1, r):
        return [(a, b, z) for a, b in K.rounded_rect((x0, y0), (x1, y1), r, 8)]
    body = K.loft('sink', [tray(z, -X+d, X-d, -Y+d, Y-d, max(.030-d*.6, .012)) for z, d in ((-.205, .040), (-.200, .032),
                                (-.080, .016), (-.040, .004), (-.034, 0), (-.007, 0), (-.0025, .0018), (0, .0070))], white)
    walls = ((-.172, .045), (-.170, .028), (-.160, .016), (-.140, .010), (-.030, .002), (-.012, 0), (-.004, -.003), (.0005, -.010))
    ring = lambda d: K.rounded_rect((left+d, -.205+d), (.315-d, back-d), .040+d*.2, 8)
    if fall:                                             # every ring seen from the drain, so that the floor between them is a flat cone
        def rays(pts, n=72):
            p, out = [(x-drain[0], y-drain[1]) for x, y in pts], []
            for k in range(n):
                u, v = cos(2*pi*k/n), sin(2*pi*k/n)
                for (a, b), (c, d) in zip(p, p[1:]+p[:1]):
                    m = u*(d-b)-v*(c-a)
                    if abs(m) > 1e-12 and (a*(d-b)-b*(c-a))/m > 0 and -1e-9 <= (a*v-b*u)/m <= 1+1e-9:
                        out.append(((a*(d-b)-b*(c-a))/m, u, v))
                        break
            return out
        at = lambda r, u, v, z: (drain[0]+r*u, drain[1]+r*v, z)
        rise = lambda r: -.1765+fall*(min(r, .150)-.0285)
        edge = rays(ring(.028))
        loops = [[at(.0285, u, v, -.1765) for _, u, v in edge]]+[[at(min(q, r-e), u, v, rise(min(q, r-e))) for r, u, v in edge] for q, e in ((.060, .018),
                (.100, .012), (.150, .006))]
        loops += [[at(r, u, v, rise(r)+.002) for r, u, v in edge]]+[[at(r, u, v, z) for r, u, v in rays(ring(d))] for z, d in ((-.130, .012), *walls[4:])]
        basin = K.loft('basin', loops, white)
    else:
        basin = K.loft('basin', [[(a, b, z) for a, b in ring(d)] for z, d in walls], white)
    K.cut(body, basin)
    board = K.loft('board', [tray(z, -.315+d, -.050-d, -.205+d, shelf-d, .035+d*.2) for z, d in (((-dip, .030),
            (-dip+.002, .018), (-dip+.012, .009), (-.012, .001), (-.004, -.003),
            (.0005, -.010)) if dip else ((-.0240, .012), (-.0220, .006), (-.012, .001), (-.004, -.003),
            (.0005, -.010)))], white)
    K.cut(body, board)
    for k in range(0 if dip else int((shelf+.078)/.022)):              # washboard ribs, 2 mm high
        y = -.165+.022*k
        prof = [(y-.0062, -.0300), (y-.0062, -.02385), (y-.0040, -.0226), (y-.0015, -.0220), (y+.0015, -.0220),
                (y+.0040, -.0226), (y+.0062, -.02385), (y+.0062, -.0300)]
        K.join(body, K.extrude('rib', prof, -.285, -.110, white, axes='yzx'))
    parts = [body]
    dx, dy, dz = (*drain, -.1792) if drain else ((left+.315)/2+.0025, -.045, -.17195)
    if drain:
        K.cut(body, K.move(K.revolve('drain_hole', [(0, .0001), (.0267, .0001), (.0267, .02), (0, .02)], white, 40), (dx, dy, dz-.0002)))
    f = .73 if drain else 1
    parts.append(K.move(K.revolve('drain', [(r*f, z) for r, z in ((0, 0), (.030, 0), (.0345, .0008), (.036, .0022),
            (.030, .0030), (.0245, .0012), (.022, .0012), (.021, .0060), (.017, .0075),
            (0, .0078))], steel, 40), (dx, dy, dz)))
    over = K.revolve('overflow', [(0, 0), (.0115, 0), (.0115, .0022), (.0095, .0030), (.0070, .0014), (0, .0014)],
                     K.material('chrome_ring', (.80, .81, .82), .12, 1.), 32)
    parts.append(K.move(over, ((left+.315)/2-.0175, back-.0070, -.055), (94, 0, 0)))
    tx, ty = .150, .185
    base = K.revolve('tap_base', [(0, .0002), (.0250, .0002), (.0250, .004), (.0215, .006), (.0215, .098), (.0195, .1005), (0, .1005)], tapw, 40)
    parts.append(K.move(base, (tx, ty, 0)))
    parts.append(K.move(K.sweep('tap_lever',
                                K.smooth([(0, 0, .0990), (-.004, -.006, .112), (-.018, -.020, .128), (-.036, -.040, .142)], 5),
                                K.rounded_rect((-.0062, -.0042), (.0062, .0042), .0030, 3), tapw, (1, 0, 0)), (tx, ty, 0)))
    a = spout*pi/180
    path = [(0, .010), (0, .16), (.004, .235), (.040, .305), (.100, .325), (.160, .295), (.190, .235), (.200, .185)]
    neck = K.smooth([(tx+.010+u*cos(a), ty+.034+u*sin(a), z) for u, z in path], 6)
    parts.append(K.sweep('tap_neck', neck, K.circle(.0088, 16), tapw, (-sin(a), cos(a), 0)))
    end = K.revolve('tap_mouth', [(0, -.052), (.0135, -.052), (.0165, -.049), (.0160, -.030), (.0110, .004), (.0092, .010), (0, .010)], tapw, 32)
    parts.append(K.move(end, (tx+.010+.2012*cos(a), ty+.034+.2012*sin(a), .182), (0, 0, spout)))
    parts.append(K.move(K.revolve('tap_foot', [(0, .0002), (.0170, .0002), (.0170, .012), (.0130, .016), (0, .016)], tapw, 32), (tx+.010, ty+.034, 0)))
    if legs:
        z0 = -.20-legs
        for i, (x, y) in enumerate(((-X+.05, -Y+.05), (X-.05, -Y+.05), (-X+.05, Y-.05), (X-.05, Y-.05))):
            parts.append(K.box(f'leg_{i}', (x-.0125, y-.0125, z0), (x+.0125, y+.0125, -.2052), steel, .003, 2))
        for i, y in enumerate((-Y+.05, Y-.05)):
            parts.append(K.box(f'rail_{i}', (-X+.063, y-.010, z0+.12), (X-.063, y+.010, z0+.14), steel, .003, 2))
    return parts


@K.model
def soap_bar(width=.0404, length=.098, height=.028, rgb=(.56, .475, .60), lines=True):
    """Soap (lilac) with a waist, lying on z = 0, long along y. `width` is that of the waist."""
    lilac = K.material('soap_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .42)
    side = []
    for k in range(48):
        y = -length/2*cos(pi*(k+.5)/48)
        t = abs(y)/(length/2)
        side.append(((width/2+.0048*min(1, abs(y)/(length/2)/.72)**2)*(1-t**7)**.45, y))
    out = side+[(-a, b) for a, b in side[::-1]]
    ob = K.extrude('soap', out, 0, height, lilac, height*.485, 7)
    for k in range(5 if lines else 0):                   # pressed lines
        groove = K.move(K.revolve('groove', [(0, -.0120), (.0010, -.0115), (.0014, 0), (.0010, .0115), (0, .0120)], lilac, 10),
                        (0, -.024+.012*k, height+.0004), (0, 90, 0))
        K.cut(ob, groove)
    return [ob]


@K.model
def soap_tray(length=.130, width=.088, height=.020, rgb=(.90, .66, .62)):
    """Plastic tray (pink) with a slotted floor 6 mm above its foot, long along y."""
    pink = K.material('tray_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .30)
    hx, hy = width/2, length/2

    def ring(z, d, r):
        return [(a, b, z) for a, b in K.rounded_rect((-hx+d, -hy+d), (hx-d, hy-d), r, 8)]
    ob = K.loft('tray', [ring(0, .0075, .010), ring(.0010, .0055, .011), ring(.0150, .0025, .015),
                         ring(height-.003, .0020, .016), ring(height-.0024, 0, .018), ring(height-.0008, 0, .018),
                         ring(height, .0010, .017)], pink)
    K.cut(ob, K.loft('hollow', [ring(.0060, .0095, .009), ring(.0068, .0075, .011), ring(.0150, .0055, .013), ring(height+.001, .0045, .015)], pink))
    for k in range(-3, 4):
        K.cut(ob, K.extrude('slot', [(a, b+.0125*k) for a, b in K.rounded_rect((-.022, -.0022), (.022, .0022), .0021, 4)], -.001, .010, pink))
    return [ob]


@K.model
def pump_bottle(rgb=(.045, .045, .05), size=(.062, .062, .098), label=(.88, .88, .86), neck=1.):
    """Square soap bottle with a pump and a plain printed label on its front (-y)."""
    x, y, z = size[0]/2, size[1]/2, size[2]
    col, pump = K.material('pump_body', rgb, .22), K.material('pump_head', (.05, .05, .055) if max(rgb) < .3 else (.93, .93, .90), .35)
    b = K.extrude('pump_bottle', K.rounded_rect((-x, -y), (x, y), .010, 6), 0, z, col, .006, 3)
    parts = [b, K.box('pump_label', (-x*.72, -y-.0004, z*.20), (x*.72, -y+.001, z*.74), K.material('pump_label', label, .6))]
    K.join(b, K.revolve('neck', [(0, z-.004), (.0125, z-.004), (.0125, z+.012), (0, z+.012)], col, 32))
    parts += [K.revolve('pump_ring',
                        [(0, z+.0122), (.0145, z+.0122), (.0145, z+.027), (.0125, z+.0285), (.0045, z+.0285), (.0045, z+.046), (0, z+.046)],
                        pump, 32),
              K.move(K.extrude('pump_top', K.rounded_rect((-.0095, -.044), (.0095, .0105), .0060, 5), 0, .0105, pump, .0025, 3), (0, 0, z+.0462))]
    return parts


@K.model
def column(r=.17, height=2.75):
    """Round white column standing on z = 0."""
    return [K.revolve('column', [(0, 0), (r, 0), (r, height), (0, height)], K.material('bath_wall', (.88, .885, .88), .8), 72)]


@K.model
def basin_stand(size=(.42, .40), height=.80):
    """Small white washbasin with a black tap on a black timber frame."""
    x, y = size[0]/2, size[1]/2
    black, white = K.material('frame_black', (.055, .055, .06), .5), ceramic()
    top = K.extrude('stand_basin', K.rounded_rect((-x, -y), (x, y), .02, 6), height-.05, height, white, .006, 3)
    K.cut(top, K.extrude('stand_bowl', K.rounded_rect((-x+.05, -y+.04), (x-.05, y-.11), .04, 6), height-.035, height+.01, white))
    parts = [top]
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'stand_leg_{i}', (a*(x-.03)-.02, b*(y-.03)-.02, 0), (a*(x-.03)+.02, b*(y-.03)+.02, height-.0502), black, .003, 2))
    for i, z in enumerate((.18, height-.14)):
        for j, (a, b, c, d) in enumerate(((-x+.0502, -y+.015, x-.0502, -y+.045), (-x+.0502, y-.045, x-.0502, y-.015),
                (-x+.015, -y+.0502, -x+.045, y-.0502), (x-.045, -y+.0502, x-.015, y-.0502))):
            parts.append(K.box(f'stand_rail_{i}{j}', (a, b, z), (c, d, z+.05), black, .003, 2))
    parts.append(K.join(K.revolve('stand_tap', [(0, height+.0002), (.018, height+.0002), (.018, height+.13), (0, height+.13)], black, 32),
                        K.box('spout', (-.012, -.12, height+.105), (.012, .004, height+.125), black, .003, 2)))
    K.move(parts[-1], (0, y-.05, 0))
    return parts


@K.model
def apron_tub(length=1.65, width=.72, height=.58, tap=.64):
    """White freestanding tub with a straight front, its far right corner cut off by a wide curve; black tap and four black handles stand on the front rim.
    The rim is at z = 0, the origin its front left corner, the front along +x."""
    white, black, steel = ceramic(), K.material('tap_matt', (.022, .022, .025), .38), K.material('drain_chrome', (.75, .76, .77), .15, 1.)

    def loop(z, l, r, f, b, q=0.):
        """Outline inset by l, r, f, b from left, right, front, back; q is added to the radii."""
        x0, x1, y0, y1, out = l, length-r, f, width-b, []
        for cx, cy, a, c, t in ((x0, y0, .030+q, .030+q, 180), (x1, y0, .030+q, .030+q, 270), (x1, y1, .46, .38, 0), (x0, y1, .050+q, .050+q, 90)):
            mx, my = cx+(a if cx == x0 else -a), cy+(c if cy == y0 else -c)
            out += [(mx+a*cos(radians(t+90*i/16)), my+c*sin(radians(t+90*i/16)), z) for i in range(17)]
        return out
    same = lambda z, d, q=0.: loop(z, d, d, d, d, q)
    body = K.loft('tub',
                  [same(-height, .040), same(-height+.004, .036), same(-.060, .004), same(-.030, .0005), same(-.008, 0), same(-.002, .002), same(0, .007)],
                  white)
    ins = lambda z, d, q=0.: loop(z, .052+d*1.4, .055+d*1.2, .076+d*.55, .045+d*.7, .06+q)
    K.cut(body, K.loft('bowl', [ins(-.430, .150, .06), ins(-.427, .125, .05), ins(-.410, .105, .04), ins(-.360, .090, .03),
                                ins(-.080, .012), ins(-.016, 0), ins(-.004, -.004), ins(.001, -.012)], white))
    parts = [body, K.move(K.revolve('tub_drain', [(0, 0), (.030, 0), (.034, .002), (.030, .004), (.012, .003), (0, .003)], steel, 40), (.98, .36, -.4298))]
    y = .036
    for i, (dx, h, r) in enumerate(((-.075, .095, .0135), (.090, .062, .0150), (.160, .062, .0150), (.230, .062, .0150))):
        parts.append(K.move(K.revolve(f'handle_{i}', [(0, .0002), (.0225, .0002), (.0225, .006), (r, .009), (r, h-.002), (r-.002, h), (0, h)], black, 36),
                            (tap+dx, y, 0)))
    a = radians(38)
    path = [(0, .014), (0, .10), (.004, .150), (.030, .196), (.080, .218), (.135, .206), (.172, .168), (.180, .140)]
    parts.append(K.sweep('gooseneck', K.smooth([(tap+u*cos(a), y+u*sin(a), z) for u, z in path], 6), K.circle(.0115, 18), black, (-sin(a), cos(a), 0)))
    parts.append(K.move(K.revolve('tap_flange', [(0, .0002), (.0250, .0002), (.0250, .008), (.0170, .0138), (0, .0138)], black, 36), (tap, y, 0)))
    return parts


def _garden(path):
    """Shrubs in the sun behind a window, out of focus."""
    n, rng = 1024, np.random.default_rng(5)
    base = T._save(path, T._mix([.10, .20, .06], [.62, .70, .40], T._noise(n, n, (26, 18), 6)))
    im = Image.open(base).convert('RGB')
    d = ImageDraw.Draw(im)
    for _ in range(90):                                  # twigs
        x, y, a = rng.uniform(0, n), rng.uniform(n*.3, n), rng.normal(-pi/2, .5)
        d.line((x, y, x+150*cos(a), y+150*sin(a)), fill=(92, 74, 52), width=int(rng.integers(2, 6)))
    for _ in range(1500):                                # leaves
        x, y, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(4, 13)
        g = rng.uniform(.35, 1.)
        d.ellipse((x-r, y-r*.6, x+r, y+r*.6), fill=(int(150*g), int(190*g), int(85*g)))
    im.filter(ImageFilter.GaussianBlur(2.2)).save(path, quality=90)
    return path


@K.model
def fluff_brush(grip=.0196, length=.172, width=.108):
    """White hand brush lying on its pad of soft tufts, z = 0: long along x, the slab of its handle, `grip` thick, stands on the pad and reaches up to z = .073."""
    cream, white = K.material('tufts_cream', (.86, .83, .79), .95), K.material('handle_milky', (.84, .87, .88), .25)
    n, rng = 144, np.random.default_rng(3)
    wave = rng.normal(0, 1, (4, n))
    wave = (wave+np.roll(wave, 1, 1))/2                  # tufts stand out of the outline by a few millimetres

    def ring(k, s, z, rough):
        return [(length/2*s*cos(2*pi*i/n)*(1+rough*wave[k % 4, i]), width/2*s*sin(2*pi*i/n)*(1+rough*wave[(k+1) % 4, i]),
                 z+.0010*wave[(k+2) % 4, i]*(.003 < z < .017)) for i in range(n)]
    pad = K.loft('pad', [ring(0, .82, 0, .012), ring(1, .93, .0025, .022), ring(2, .985, .0075, .030),
                         ring(3, .96, .0120, .030), ring(0, .87, .0158, .022), ring(1, .66, .0176, .014),
                         ring(2, .40, .0180, .010)], cream)
    side = K.rounded_rect((-.040, .0182), (.040, .0730), .013, 8)
    return [pad, K.extrude('handle', side, -grip/2, grip/2, white, .0024, 3, axes='xzy')]


@K.model
def bay_room(sill=.56, x0=-4.2, x1=3.0, y0=-4.2, h=2.75, gap=.17):
    """White room, marble floor at z = 0, two window bays in the wall at y = 0: a deep white sill at height `sill`, a blind let down to `gap` above it and a
    garden behind the glass. The right bay runs from x = 0 to 1.7, a pier of .36 m parts it from the left one."""
    paint, dark = K.material('loft_paint', (.87, .885, .89), .75), K.material('blind_frame', (.05, .055, .06), .4)
    grey = K.material('track_grey', (.52, .54, .55), .5)
    floor = K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, .7, 0),
                           K.material('loft_marble', (.38, .47, .45), .2, image=T.marble(K.TEX/'marble.jpg'))), 2.4)
    wall = K.box('wall_back', (x0-.15, 0, 0), (x1+.15, .60, h+.06), paint)
    bays, top = ((0., 1.7), (-2.3, -.36)), 2.45
    for a, b in bays:
        K.cut(wall, K.box('bay', (a, -.1, sill), (b, .52, top), paint, .004, 2))
    parts = [floor, wall, K.box('wall_left', (x0-.15, y0, 0), (x0, -.0002, h+.06), paint), K.box('wall_right', (x1, y0, 0), (x1+.15, -.0002, h+.06), paint),
             K.box('wall_front', (x0-.15, y0-.15, 0), (x1+.15, y0-.0002, h+.06), paint)]
    cloth = K.material('blind_cloth', (.60, .67, .62), .8, emit=.22)
    green = K.material('garden', (.36, .42, .24), .9, image=_garden(K.TEX/'garden.jpg'), emit=.6)
    for i, (a, b) in enumerate(bays):
        z = sill+.0045
        parts += [K.box(f'track_{i}', (a+.006, .250, z), (b-.006, .345, z+.010), grey, .002, 2),
                  K.box(f'track_edge_{i}', (a+.006, .3452, z), (b-.006, .362, z+.032), dark, .002, 2)]
        frame = K.box(f'window_frame_{i}', (a+.006, .385, z), (b-.006, .430, top-.006), dark, .003, 2)
        for u, v in ((a+.05, (a+b)/2-.025), ((a+b)/2+.025, b-.05)):
            K.cut(frame, K.box('light', (u, .3, z+.045), (v, .5, top-.05), dark))
        view = K.fit_uv(K.box(f'garden_{i}', (a+.006, .4602, z), (b-.006, .475, top-.006), green), (a, sill), (b, sill+1.2), (0, 2))
        parts += [frame, view,
                  K.box(f'blind_{i}', (a+.012, .300, sill+gap+.0202), (b-.012, .303, top-.060), cloth),
                  K.box(f'blind_bar_{i}', (a+.012, .291, sill+gap), (b-.012, .312, sill+gap+.020), paint, .006, 3),
                  K.box(f'blind_case_{i}', (a+.008, .255, top-.0598), (b-.008, .335, top-.0046), paint, .006, 3)]
    return parts+[R.ceiling(x0, x1, y0, 0, h)]+R.lamps(((-1.4, -1.0), (.6, -.9), (-.4, -2.4)), h)


@K.model
def smart_toilet(hinge=.428, turn=98.5, half=.162, front=.514, corner=2.6, plate=.006):
    """Skirted one-piece toilet without a tank. Its lid is a deep hollow shell, `half` wide to each side; it reaches `front` forward (-y) of
    its hinge and stands out over the bowl all around. A smaller `corner` makes its front rounder; `plate` is how thick its top is. The origin is on the floor under the hinge."""
    glaze, plastic = K.material('sanitary_white', (.94, .95, .95), .07), K.material('lid_white', (.93, .94, .94), .13)
    dark, water = K.material('seam_dark', (.10, .10, .11), .5), K.material('water', (.70, .79, .82), .03)

    def ring(z, a, front, back, c=-.200, p=2.5, n=40):
        """Round towards the front, nearly straight sides, a square back with soft corners."""
        nose = [(a*(1 if cos(t) >= 0 else -1)*abs(cos(t))**(2/p), c-(c-front)*abs(sin(t))**(2/p)) for t in [pi*k/n for k in range(n+1)]]
        r = .022
        tail = [(-a+r-r*cos(pi/2*k/6), back-r+r*sin(pi/2*k/6)) for k in range(7)]+[(a-r+r*sin(pi/2*k/6), back-r+r*cos(pi/2*k/6)) for k in range(7)]
        return [(x, y, z) for x, y in nose+tail]
    h = hinge
    body = K.loft('body', [ring(0, .108, -.390, .195), ring(.010, .112, -.396, .200), ring(.20, .118, -.415, .205),
                           ring(h-.12, .126, -.440, .206), ring(h-.060, .130, -.456, .206), ring(h-.038, .130, -.456, .206),
                           ring(h-.034, .126, -.452, .202)], glaze)
    well = lambda z, a, f, b: [(x, y, z) for x, y in K.oval(0, -.262, a, f+.262, b, 2.3, 72)]
    K.cut(body, K.loft('well', [[(x, y, z) for x, y in K.oval(0, -.262, a, f, b, 2.3, 72)] for z, a, f, b in
                                ((h-.26, .050, .070, .06), (h-.24, .066, .090, .08), (h-.17, .086, .125, .110),
                                 (h-.09, .102, .155, .140), (h-.034, .104, .160, .146), (h-.02, .104, .160, .146))], glaze))
    K.paint(body, water, lambda c, n: n.z > .9 and c.z < h-.22)
    parts = [body]
    case = [(x, y) for x, y in K.rounded_rect((-.168, .032), (.168, .208), .030, 8)]
    parts.append(K.extrude('housing', case, h-.0336, h+.0080, glaze, .009, 4))
    seat = K.extrude('seat', [(x, y) for x, y, _ in ring(0, .124, -.449, -.040)], h-.0336, h-.014, plastic, .005, 3)
    K.cut(seat, K.extrude('seat_hole', K.oval(0, -.262, .094, .150, .135, 2.3, 72), h-.06, h+.02, plastic))
    parts.append(seat)
    # The lid in its own frame, closed: hinge axis at the origin.
    side = lambda z, d: ring(z, half-d, -front+d, .005-d*.4, p=corner)
    lid = K.loft('lid', [side(-.0195, .0022), side(-.0183, .0006), side(-.0155, 0), side(-.0005, .0010), side(.0035, .0035),
                         side(.0062, .0090), side(.0082, .0300), side(.0096, .0650), side(.0102, .1050)], plastic)
    K.cut(lid, K.loft('hollow', [side(-.0400, .0062), side(.0010-plate, .0066), side(.0052-plate, .0110),
                                 side(.0080-plate, .0320), side(.0094-plate, .0660), side(.0100-plate, .1050)], plastic))
    for s in (-1, 1):
        K.join(lid, K.move(K.revolve('bumper', [(0, -.0130), (.0080, -.0130), (.0090, -.0120), (.0090, .0040), (0, .0040)], plastic, 24), (s*.112, -.330, 0)))
    lid.location = (0, 0, h)
    return parts+[lid], {'lid': dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(turn)], q0=0.)}


@K.model
def wall_bracket():
    """Black bracket for a paper roll: a plate on the wall (y = 0) and two arms forward."""
    black = K.material('bracket_black', (.05, .05, .055), .45)
    return [K.join(K.join(K.box('plate', (-.062, -.012, -.045), (.062, 0, .045), black, .002, 2),
                          K.box('arm_l', (-.062, -.085, -.045), (-.054, -.004, .030), black, .002, 2)), K.box('arm_r',
                          (.054, -.085, -.045), (.062, -.004, .030), black, .002, 2))]
