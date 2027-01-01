"""Long IRIS kitchen counter of grey-green stone with two stacked mugs, a soup cup, a pan under a towel and a coil stove.
Measured in DROID IRIS+938130c4+2023-07-10-16h-29m-44s with both room cameras."""
from math import pi, radians, sin

import numpy as np

from models import kit as K
from models.room import lamps


def _olive_granite(path):
    """Grey-green stone with ochre clouds, black and pale grains of 2 to 8 mm (62 cm a tile)."""
    from models import textures as T
    n = 1536
    base = np.clip(.5*T._noise(n, n, (70, 80), 51)+.5*T._noise(n, n, (170, 160), 52), 0, 1)
    rgb = T._mix([.19, .18, .135], [.50, .49, .41], np.clip(1.7*base-.32, 0, 1))
    dark, pale, ochre = T._noise(n, n, (130, 120), 53), T._noise(n, n, (100, 110), 54), T._noise(n, n, (60, 60), 55)
    rgb = np.where((ochre > .66)[..., None], [.40, .32, .18], rgb)
    rgb = np.where((dark > .63)[..., None], [.085, .08, .07], rgb)
    rgb = np.where((pale > .70)[..., None], [.60, .60, .55], rgb)
    return T._save(path, rgb)


@K.model
def trail_mug(r=.0474, height=.086, wall=.0050):
    """White mug that widens upwards, a round foot that sinks some mm into a mug below it; square handle to +x, a small round print. The wall has a point every 4 mm for the jaws."""
    white, ink = K.material('trail_white', (.88, .88, .87), .25), K.material('trail_ink', (.05, .05, .055), .5)
    foot = [(.0335, 0), (.0363, .0018), (.0380, .0044), (.0390, .0076), (.0399, .0120)]
    side = [(.0399+(r-.0399)*(z-.012)/(height-.012), z) for z in np.linspace(.016, height-.0016, 18)]
    line = [(0, .0012), (.030, .0012)]+foot+side+[(r-.0010, height), (r-wall+.0010, height)]+[(q-wall, z) for q, z in side[::-1]]+[(.0355, .0100), (.0300, .0060), (0, .0056)]
    cup = K.revolve('mug', line, white, 56)
    # The print sits a quarter turn from the handle, on the outside: a black disc under an arc of letters.
    def print_(c, n):
        a, q = np.arctan2(c.y, c.x)-radians(75), np.hypot(c.x, c.y)
        u, v = a*q, c.z-.030
        return q > .0399+(r-.0399)*(c.z-.012)/(height-.012)-.0012 and .013 < c.z < height-.004 and (np.hypot(u, v) < .0085 or (abs(np.hypot(u, v)-.0205) < .0023 and v > -.004 and int((np.arctan2(v, u)+7)*7) % 2 == 0))
    K.paint(cup, ink, print_)
    bow = K.sweep('bow', K.smooth([(.0440, 0, .074), (.058, 0, .0755), (.078, 0, .0745), (.0810, 0, .070), (.0785, 0, .028), (.0745, 0, .0225), (.056, 0, .0215), (.0400, 0, .023)], 5), K.oval(0, 0, .0075, .0038, .0038, 3.5, 20), white, up=(0, 1, 0))
    return [K.join(cup, bow)]


@K.model
def white_tall_mug(r=.0426, height=.105, wall=.0036):
    """White straight mug with an ear to +x and three small letters."""
    white, ink = K.material('trail_white', (.88, .88, .87), .25), K.material('trail_ink', (.05, .05, .055), .5)
    cup = K.revolve('mug', [(0, .0012), (r-.010, .0012), (r-.008, 0), (r-.0045, .0010), (r-.0012, .0060),
                            (r, .014)]+[(r, z) for z in np.linspace(.020, height-.0016, 14)]+[(r-.0010, height),
                            (r-wall+.0010, height), (r-wall, height-.0016), (r-wall, .014), (r-.010, .0062),
                            (0, .0056)], white, 36)
    K.paint(cup, ink, lambda c,
            n: np.hypot(c.x, c.y) > r-.001 and .040 < c.z < .054 and any(abs(r*(np.arctan2(c.y, c.x)-radians(t))) < .0022 for t in (62, 72, 83)))
    ear = K.sweep('ear',
                  K.smooth([(r-.0012, 0, .074), (.058, 0, .077), (.073, 0, .066), (.0775, 0, .045), (.070, 0, .024), (.055, 0, .015), (r-.0012, 0, .017)], 6),
                  K.oval(0, 0, .0085, .0040, .0040, 2.6, 20), white, up=(0, 1, 0))
    return [K.join(cup, ear)]


@K.model
def holly_cup(r=.0595, height=.088, wall=.0038):
    """Big white soup cup with a green band of red and white dots; ear to +x."""
    white, green = K.material('trail_white', (.88, .88, .87), .25), K.material('holly_green', (.03, .23, .075), .35)
    red = K.material('holly_red', (.62, .05, .05), .4)
    cup = K.revolve('cup', [(0, .0015), (.030, .0015), (.031, 0), (.036, 0), (.0385, .003), (.047, .010), (.0540, .020),
                            (.0572, .030)]+[(.0572+(r-.0572)*(z-.03)/(height-.03), z) for z in np.linspace(.034, height-.0016, 14)]+[(r-.0010, height),
                            (r-wall+.001, height), (r-wall, height-.002), (.0535, .031), (.044, .014), (.030, .0070),
                            (0, .0062)], white, 64)
    out = lambda c: np.hypot(c.x, c.y) > .0560
    spot = lambda c, k, p, w: sin(k*np.arctan2(c.y, c.x)+p)*sin(230*c.z+p) > w
    K.paint(cup, green, lambda c, n: out(c) and .036 < c.z < .079)
    K.paint(cup, red, lambda c, n: out(c) and .042 < c.z < .072 and spot(c, 18, .4, .80))
    K.paint(cup, white, lambda c, n: out(c) and .042 < c.z < .072 and spot(c, 16, 2.2, .84))
    ear = K.sweep('ear',
                  K.smooth([(.0565, 0, .070), (.075, 0, .073), (.092, 0, .062), (.0965, 0, .044), (.088, 0, .025), (.070, 0, .017), (.0520, 0, .0200)], 6),
                  K.oval(0, 0, .0095, .0045, .0045, 2.4, 20), white, up=(0, 1, 0))
    return [K.join(cup, ear)]


PAN, POT = (.828, .110), (.770, .412)


@K.model
def long_counter(ground=-.853, h=1.45):
    """Long kitchen counter of golden stone, stone up the wall behind it, sink on the left, coil stove on the right, pale cupboards below and above; pan with a towel, pot, bottles.
    Origin: height of the stone; x from the counter's front edge (.402) to the wall (1.045), y along the wall to the left. The things on it are simplified and do not move."""
    front, back, y0, y1 = .402, 1.045, -.830, 1.600
    stone = K.material('olive_granite', rough=.28, image=_olive_granite(K.TEX/'olive_granite.jpg'))
    maple, steel = K.material('long_maple', (.74, .58, .38), .5), K.material('corner_steel', (.52, .52, .52), .25, .9)
    dark, pale = K.material('corner_black', (.020, .020, .024), .35), K.material('long_wall', (.70, .68, .63), .85)
    white, floor = K.material('spoon_white', (.78, .77, .72), .5), K.material('long_floor', (.34, .185, .085), .45)
    brushed = K.material('sink_brushed', (.46, .46, .47), .38, .75)
    a, b, c, d = .485, .530, .945, 1.060
    slab = K.extrude('counter', K.rounded_rect((front, y0), (back-.0004, y1-.0004), .004, 2), -.032, 0, stone, .005, 3)
    K.cut(slab, K.extrude('sink_cut', K.rounded_rect((a, b), (c, d), .015, 5), -.1, .1, stone))
    parts = [K.box_uv(slab, .62)]
    tub = K.extrude('sink', K.rounded_rect((a-.012, b-.012), (c+.012, d+.012), .02, 5), -.196, -.0324, brushed)
    K.cut(tub, K.extrude('sink_in', K.rounded_rect((a-.004, b-.004), (c+.004, d+.004), .02, 5), -.190, .1, brushed, .006, 3))
    parts += [tub, K.box_uv(K.box('splash_back', (back, -1.62, .0002), (back+.02, y1+.02, .530), stone), .62),
              K.box_uv(K.box('splash_left', (front+.01, y1, .0002), (back-.0002, y1+.02, .100), stone), .62)]
    # Cupboards: below with bars, above.
    parts += [K.box('base', (front+.030, y0+.002, ground+.10), (back-.002, y1-.002, -.202), maple),
              K.box('base_face', (front+.030, y0+.002, -.2018), (front+.050, y1-.002, -.0324), maple),
              K.box('skirting', (front+.09, y0+.002, ground), (back-.002, y1-.002, ground+.0998), dark)]
    for i, (p, q, low) in enumerate(((-.826, -.300, 1), (-.297, .300, 1), (.303, .800, 0), (.803, 1.300, 0), (1.303, 1.596, 0))):
        if low:
            parts += [K.box(f'drawer_{i}', (front+.012, p, -.190), (front+.0298, q, -.036), maple, .002, 1),
                      K.box(f'door_{i}', (front+.012, p, ground+.105), (front+.0298, q, -.194), maple, .002, 1)]
            m = (p+q)/2
            bars = [('h', [(front-.022, m-.10, -.075), (front-.022, m+.10, -.075)], [(m-.07, -.075), (m+.07, -.075)])]
        else:
            parts.append(K.box(f'door_{i}', (front+.012, p, ground+.105), (front+.0298, q, -.036), maple, .002, 1))
            bars = []
        bars.append(('v', [(front-.022, q-.035, -.360 if low else -.330), (front-.022, q-.035, -.230 if low else -.160)],
                     [(q-.035, z) for z in ((-.340, -.250) if low else (-.305, -.185))]))
        for t, line, feet in bars:
            parts.append(K.sweep(f'bar_{t}{i}', line, K.circle(.006, 14), steel, up=(1, 0, 0)))
            parts += [K.box(f'foot_{t}{i}{j}', (front-.0165, y-.003, z-.003), (front+.0118, y+.003, z+.003), steel) for j, (y, z) in enumerate(feet)]
    parts.append(K.box('upper', (back-.310, -1.60, .530), (back-.0002, y1-.002, h-.002), maple))
    parts += [K.box(f'upper_door_{i}', (back-.332, -1.59+.455*i, .525), (back-.3102, -1.14+.455*i, h-.01), maple, .002, 1) for i in range(7)]
    # Stove with four coils, the walls, the window.
    coil, enamel = K.material('stove_coil', (.13, .13, .135), .6), K.material('stove_enamel', (.020, .020, .022), .16)
    parts += [K.box('stove', (front-.02, -1.592, ground), (back-.002, y0-.004, .008), enamel, .005, 2)]
    for i, (x, y, r) in enumerate(((.56, -1.02, .095), (.56, -1.40, .075), (.86, -1.02, .075), (.86, -1.40, .095))):
        parts += [K.move(K.revolve(f'ring_{i}', [(r+.006, 0), (r+.014, 0), (r+.013, .003), (r+.007, .003)], steel, 48), (x,
                                   y,
                                   .0082)), *[K.move(K.revolve(f'coil_{i}_{j}', [(q-.004, 0), (q+.004, 0), (q+.004, .007), (q-.004, .007)], coil, 48),
                                   (x, y, .0082)) for j, q in enumerate(np.linspace(.024, r-.002, 5))]]
    parts.append(K.box_uv(K.box('splash_right', (front+.01, -1.620, .0100), (back-.0002, -1.600, .110), stone), .62))
    x0, x1, w0, w1 = -2.2, back+.0204, -1.6204, y1+.0204
    parts += [K.box('floor', (x0-.1, w0-.1, ground-.08), (x1+.1, w1+.1, ground), floor),
              K.box('ceiling', (x0-.1, w0-.1, h+.25), (x1+.1, w1+.1, h+.33), pale),
              K.box('wall_back', (x1, w0-.1, ground), (x1+.1, w1+.1, h+.25), pale),
              K.box('wall_front', (x0-.1, w0-.1, ground), (x0, w1+.1, h+.25), pale),
              K.box('wall_left', (x0, w1, ground), (x1, w1+.1, h+.25), pale),
              K.box('wall_right', (x0, w0-.1, ground), (x1, w0, h+.25), pale)]
    sky = K.material('long_window', (.55, .66, .80), .3, emit=1.3)
    parts += [K.box('window', (-.95, w1-.012, .02), (.12, w1-.0002, 1.05), sky), *[K.box(f'window_bar_{i}', lo, hi, dark) for i, (lo, hi) in enumerate((((-.98,
            w1-.030, -.01), (.15, w1-.0125, .0195)), ((-.98, w1-.030, 1.0505), (.15, w1-.0125, 1.08)), ((-.98, w1-.030,
            .02), (-.95, w1-.0125, 1.05)), ((.12, w1-.030, .02), (.15, w1-.0125, 1.05)), ((-.95, w1-.030, .52), (.12,
            w1-.0125, .55))))]]
    # On the wall: outlets. On the stone: frying pan with a towel, tilted cup, pot with its lid, soap, tap, bottles, glasses.
    parts += [K.box(f'plate_{i}', (back-.006, y-.040, z-.060), (back-.0002, y+.040, z+.060), white, .002,
                    1) for i, (y, z) in enumerate(((.262, .225), (-.870, .150), (1.42, .20)))]
    parts += [K.box(f'slot_{i}', (back-.0074, .262+u-.004, .225+v-.007), (back-.0061, .262+u+.004, .225+v+.007),
                    dark) for i, (u, v) in enumerate(((-.011, .024), (.011, .024), (-.011, -.024), (.011, -.024)))]
    z = .0004
    x, y = PAN
    parts.append(K.move(K.revolve('pan',
                                  [(0, 0), (.090, 0), (.108, .030), (.120, .044), (.122, .046), (.118, .047), (.104, .031), (.087, .004), (0, .004)],
                                  steel, 72), (x, y, z)))
    K.paint(parts[-1], dark, lambda q, n: np.hypot(q.x-x, q.y-y) < .112 and n.z > .1)
    parts.append(K.sweep('pan_handle', [(x+.028, y+.1155, z+.041), (x+.045, y+.180, z+.055), (x+.078, y+.315, z+.085)],
                         K.oval(0, 0, .013, .007, .007, 3, 20), K.material('handle_brown', (.085, .040, .025), .5),
                         up=(0, 0, 1)))
    cloth, sky2 = K.material('towel_white', (.72, .74, .78), .95), K.material('towel_blue', (.25, .44, .55), .95)
    n, m = 44, 44
    loops = []
    for i in range(n+1):
        s = i/n
        w = .050+.033*sin(pi*min(1, s*1.15))-.044*max(0, s-.72)/.28
        cx, cy = x+.095-.200*s, y+.035-.115*s
        ring = []
        for j in range(m):
            t = j/(m-1)*2-1
            fold = .010*sin(9*t+7*s)+.007*sin(17*t-11*s)
            u = np.hypot(cx-x, cy+w*t-y)
            over = .050 if u < .124 else max(.0012, .050-.62*(u-.124))
            top = over+max(0, .030*(1-(1.15*(s-.38)/.5)**2)*(1-t*t))+max(0, fold)*(1 if u < .124 else max(0, 1-(u-.124)/.06))
            ring.append((cx, cy+w*t, z+top, z+over-.0008))
        loops.append([(p[0], p[1], p[2]+.0022) for p in ring]+[(p[0], p[1], p[3]) for p in ring[::-1]])
    towel = K.loft('towel', loops, cloth)
    K.paint(towel, sky2, lambda q, k: sin(26*(q.x-x)+14*(q.y-y))*sin(31*(q.y-y)+1.2) > .45)
    parts.append(towel)
    cup = K.revolve('white_cup', [(0, 0), (.032, 0), (.041, .080), (.038, .080), (.029, .004), (0, .004)],
                    K.material('trail_white', (.88, .88, .87), .25), 48)
    parts.append(K.move(cup, (x+.010, y+.168, z+.062), (14, -12, 0)))
    x, y = POT
    navy = K.material('pot_navy', (.075, .085, .14), .3, .5)
    pot = K.revolve('pot', [(0, 0), (.092, 0), (.100, .010), (.102, .108), (.105, .112), (.101, .112), (.097, .010), (0, .004)], steel, 72)
    K.paint(pot, navy, lambda q, n: q.x < -.03 and q.y < .02)
    parts += [K.move(pot, (x, y, z)), K.move(K.revolve('pot_lid', [(.099, 0), (.105, 0), (.105, .003), (.060, .016),
            (.010, .020), (.010, .034), (.018, .040), (.016, .046), (0, .048), (0, .017),
            (.060, .013)], K.material('lid_grey', (.33, .35, .40), .18, .6), 64), (x, y, z+.1124))]
    def bottle(name, at, r, tall, neck, mat, cap):
        line = [(0, 0), (r-.002, 0), (r, .003), (r, .62*tall), (.5*r+.5*neck, .72*tall), (neck, .78*tall), (neck, .88*tall), (0, .88*tall)]
        return [K.move(K.revolve(name, line, mat, 36), (*at, z)),
                K.move(K.revolve(name+'_cap', [(0, .8802*tall), (neck+.002, .8802*tall), (neck+.002, tall), (0, tall)], cap, 28), (*at, z))]
    lime = K.material('bottle_green', (.03, .24, .06), .2)
    parts += bottle('cream', (.56, 1.30), .036, .245, .020, K.material('bottle_cream', (.72, .58, .30), .5),
                    K.material('bottle_cream', (.72, .58, .30), .5))+bottle('green', (.74, 1.28), .032, .230, .013, lime,
                    lime)
    parts += bottle('soap', (.990, .860), .030, .200, .012, K.material('soap_navy', (.06, .10, .30), .3),
                    white)+bottle('salt', (1.000, .420), .022, .115, .012, K.material('salt_pink', (.62, .52, .50), .3),
                    white)+bottle('jar', (.995, .345), .018, .070, .014, white, white)
    tap = K.join(K.revolve('tap', [(0, 0), (.026, 0), (.026, .008), (.020, .012), (.020, .060), (0, .060)], steel,
                           36), K.sweep('spout',
                           K.smooth([(0, 0, .055), (0, 0, .230), (-.040, 0, .300), (-.105, 0, .305), (-.150, 0, .260), (-.156, 0, .200)], 7),
                           K.circle(.0115, 18), steel, up=(0, 1, 0)))
    parts.append(K.move(tap, (.990, .780, z)))
    return parts+lamps([(-.5, -.5), (-.5, .7)], h+.25)
