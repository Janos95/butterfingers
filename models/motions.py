"""Things of the sims made from the wide list of recordings."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import _strips


@K.model
def olive_pump(r=.0374, neck=.135, rgb=(.115, .13, .02)):
    """Pump bottle of dark olive glass with small white print, standing, nozzle towards -x."""
    from PIL import Image, ImageDraw, ImageFont
    glass, black, white = None, K.material('pump_black', (.035, .037, .035), .32), K.material('pump_stem', (.90, .90, .88), .4)
    f = K.TEX/'olive_pump.jpg'
    if not f.exists():
        im = Image.new('RGB', (1024, 512), tuple(int(255*c) for c in rgb))
        d = ImageDraw.Draw(im)
        for i in range(21):                              # lines of print; they cannot be read in the video either
            y = 150+i*14
            x = 350
            while x < 670-(i*37 % 90):
                w = 3+(x*7+i*31) % 9
                d.rectangle([x, y, x+w, y+5], fill=(120, 126, 96))
                x += w+3
        im.save(f, quality=93)
    glass = K.material('olive_glass', rough=.12, image=f)
    body = [(0, .0030), (r-.012, .0030), (r-.008, 0), (r-.002, .0025), (r, .008)]+[(r, .008+(neck-.032)*k/10) for k in range(1, 11)]
    body += [(r*.985, neck-.0195), (r*.93, neck-.0145), (r*.80, neck-.0095), (r*.60, neck-.0058), (.0150, neck-.0035),
             (.0140, neck-.002), (.0140, neck), (0, neck)]
    bottle = K.revolve('bottle', body, glass, 72)
    uv = bottle.data.uv_layers.active.data
    for face in bottle.data.polygons:
        for li in face.loop_indices:                     # around 0..1, height 0..1
            v = bottle.data.vertices[bottle.data.loops[li].vertex_index].co
            uv[li].uv = uv[li].uv[0]-.25, v.z/(neck+.012)
    collar = K.revolve('collar', [(0, neck+.0002), (.0168, neck+.0002), (.0172, neck+.001), (.0172, neck+.024),
                                  (.0160, neck+.0255), (.0120, neck+.0262), (.0120, neck+.0335),
                                  (0, neck+.0335)], black, 48)
    stem = K.revolve('stem', [(0, neck+.0337), (.0050, neck+.0337), (.0050, neck+.0425), (0, neck+.0425)], white, 24)
    head = K.revolve('head', [(0, neck+.0427), (.0068, neck+.0427), (.0062, neck+.060), (0, neck+.060)], black, 28)
    loops = []
    for x, z, w, h in ((.0095, .0655, .0050, .0035), (.0070, .0660, .0085, .0060), (0, .0660, .0092, .0066),
                       (-.014, .0665, .0080, .0056), (-.030, .0665, .0064, .0046), (-.042, .0645, .0052, .0038),
                       (-.047, .0628, .0044, .0032)):
        loops.append([(x, w*cos(2*pi*k/20), neck+z+h*sin(2*pi*k/20)) for k in range(20)])
    nozzle = K.loft('nozzle', loops, black)
    return [bottle, collar, stem, K.join(head, nozzle)]


@K.model
def curved_table(half=(.400, .305), bow=.022, height=.74):
    """Light oak office table with slightly bowed sides and white steel legs, origin in the middle of the top."""
    from models import kitchen, furniture  # noqa: F401  (their textures)
    f = K.TEX/'pale_oak.jpg'
    if not f.exists():
        import numpy as np
        from PIL import Image
        g = np.random.default_rng(4)
        y = np.arange(1024)[:, None]
        x = np.arange(1024)[None]
        lines = np.cumsum(g.normal(0, 1, 1024))
        lines = (lines-np.convolve(lines, np.ones(61)/61, 'same'))/6
        wave = (y+6*np.sin(2*np.pi*x/1024+y/170)).astype(int) % 1024
        t = lines[wave]+.35*g.normal(0, 1, (1024, 1024))
        im = np.array([176, 143, 104])+np.clip(t, -2.5, 2.5)[..., None]*np.array([7, 8, 9])
        Image.fromarray(im.clip(0, 255).astype('uint8')).save(f, quality=92)
    oak, steel = K.material('pale_oak', rough=.38, image=f), K.material('table_steel', (.88, .89, .89), .4)
    a, b = half
    ring = [((a+bow*(1-(y/b)**2))*(x/a), (b+bow*(1-(x/a)**2))*(y/b)) for x, y in K.oval(0, 0, a, b, b, 14, 128)]
    parts = [K.box_uv(K.extrude('top', ring, -.025, 0, oak, .002, 2), .9)]
    for i in (-1, 1):
        for j in (-1, 1):
            parts.append(K.box(f'leg_{i}_{j}', (i*(a-.05)-.02, j*(b-.05)-.02, -height), (i*(a-.05)+.02, j*(b-.05)+.02, -.0252), steel, .003, 2))
    return parts


@K.model
def tree_rack(pegs=((1.385, 42, 32, .095), (1.505, 118, 20, .110)), height=1.70, r=.0190, peg=.0105, legs=(-103, -6, 128), spread=.27):
    """Coat rack of reddish wood: a pole on three legs. pegs: (height at the pole's axis, azimuth, rise in degrees, length from the axis). Origin on the floor under the pole."""
    wood, pale = K.material('rack_wood', (.42, .17, .085), .38), K.material('rack_end', (.62, .36, .20), .5)
    zs = [.115+(height-.125)*k/24 for k in range(25)]
    taper = lambda z: r*(1.10-.22*max(0, z/height-.45))
    pole = K.revolve('pole', [(0, .105), (r*.9, .105)]+[(taper(z), z) for z in zs]+[(r*.80, height-.003), (r*.5, height), (0, height)], wood, 32)
    parts = [pole]
    for i, (z, a, up, length) in enumerate(pegs):
        d = (cos(radians(a))*cos(radians(up)), sin(radians(a))*cos(radians(up)), sin(radians(up)))
        rows = [0, .3, .45, .6, .75, .88, .975]
        path = [(d[0]*length*u, d[1]*length*u, z+d[2]*length*u) for u in rows]
        one = K.sweep(f'peg_{i}', path+[(d[0]*length, d[1]*length, z+d[2]*length)], K.circle(peg, 20), wood, (-sin(radians(a)), cos(radians(a)), 0))
        K.join(pole, one)
    for i, a in enumerate(legs):
        c, s = cos(radians(a)), sin(radians(a))
        path = [(c*x, s*x, z) for x, z in ((0, .16), (.05, .145), (.13, .095), (spread-.03, .032), (spread, .013))]
        K.join(pole, K.sweep(f'leg_{i}', K.smooth(path, 4), K.rounded_rect((-.013, -.011), (.013, .011), .004, 3), wood, (-s, c, 0)))
    K.paint(pole, pale, lambda c, n: False)
    return parts


@K.model
def loose_umbrella(r=.0150, handle=.094, cloth=.205, rgb=(.53, .66, .76)):
    """Short folding umbrella, closed but not wrapped, hanging: straight handle up, loose folds of cloth down. Origin at the handle's lower end. The strap is a cord of the scene."""
    grip, black, fabric = K.material('umbrella_grip', tuple(min(1, 1.12*c) for c in rgb), .45), K.material('umbrella_hub', (.03, .032, .035), .4), K.material(f'umbrella_cloth_{rgb[0]:.2f}', rgb, .8)
    ring = K.material('umbrella_ring', (.75, .80, .82), .25, .6)
    prof = [(0, 0), (r-.002, 0), (r, .002)]+[(r-.0012*k/8, .002+(handle-.006)*k/8) for k in range(1, 9)]+[(r-.0030, handle-.0008), (r-.006, handle), (0, handle)]
    parts = [K.revolve('handle', prof, grip, 48)]
    button = K.move(K.extrude('button', K.circle(.0085, 28), 0, .0022, ring, .0006, 2), rot=(90, 0, 0))
    parts.append(K.move(button, (0, -r+.0010, .024)))
    parts[0] = K.join(parts[0], parts.pop())
    parts.append(K.revolve('hub', [(0, -.022), (.0125, -.022), (.0135, -.015), (.0125, -.008), (.0125, -.0003), (0, -.0003)], black, 28))
    rows = [(-.0225, .0140, .06), (-.030, .0170, .16), (-.050, .0195, .22), (-.085, .0215, .26), (-.125, .0220, .28), (-.160, .0200, .26), (-.190, .0150, .20), (-cloth-.012, .0085, .08)]
    loops = []
    for i in range(29):                                  # eight folds, twisting a little downwards
        t = i/28*(len(rows)-1)
        k = min(int(t), len(rows)-2)
        z, w, f = (rows[k][j]+(rows[k+1][j]-rows[k][j])*(t-k) for j in range(3))
        aside = .008*min(1, max(0, (-.0225-z)/.04))           # what it hangs against pushes the cloth to +y
        loops.append([((w*(1+f*cos(8*a+z*30)+.10*cos(3*a+1+z*12)))*cos(a), aside+(w*(1+f*cos(8*a+z*30)+.10*cos(3*a+1+z*12)))*sin(a), z) for a in (2*pi*n/96 for n in range(96))])
    parts.append(K.loft('cloth', loops[::-1], fabric))
    parts.append(K.move(K.revolve('tip', [(0, -cloth-.030), (.003, -cloth-.029), (.0045, -cloth-.0125), (0, -cloth-.0125)], black, 20), (0, .008, 0)))
    return parts


def _gold_granite(path):
    n = 1536
    base = np.clip(.5*T._noise(n, n, (60, 70), 41)+.5*T._noise(n, n, (150, 140), 42), 0, 1)
    rgb = T._mix([.30, .235, .125], [.74, .66, .44], np.clip(1.7*base-.30, 0, 1))
    dark, pale = T._noise(n, n, (120, 110), 43), T._noise(n, n, (90, 100), 44)
    rgb = np.where((dark > .66)[..., None], [.10, .085, .06], rgb)
    rgb = np.where((pale > .70)[..., None], [.80, .76, .62], rgb)
    return T._save(path, rgb)


@K.model
def granite_vanity(y0=-.445, y1=.745, depth=.530, ground=-.86, h=1.55, high=.35, drawer=False):
    """Bathroom vanity with a stone top, an oval basin, a mirror and a single-lever tap; around it the room. x points from the wall into the room, z = 0 is the stone's
    top, the origin between the tap's two wings. The lever turns up from shut (0) to open. With `drawer` the top drawer is a box of its own that slides out."""
    stone = K.material('gold_granite', rough=.30, image=_gold_granite(K.TEX/'gold_granite.jpg'))
    chrome, glaze = K.material('tap_chrome', (.62, .62, .62), .16, .95), K.material('basin_glaze', (.93, .93, .90), .12)
    wood, rod = K.material('vanity_wood', (.74, .56, .37), .5), K.material('vanity_rod', (.68, .67, .64), .3, .9)
    wall, dark = K.material('bath_wall', (.80, .77, .68), .9), K.material('black_skirting', (.03, .03, .03), .6)
    maple = K.material('mirror_wood', (.86, .66, .42), .45)
    oval = lambda a, b, n=72: [(.286+a*cos(2*pi*k/n), b*sin(2*pi*k/n)) for k in range(n)]
    top = K.extrude('stone', [(-.050, y0), (depth, y0), (depth, y1), (-.050, y1)], -.034, 0, stone, .004, 3)
    K.cut(top, K.extrude('hole', oval(.170, .198), -.1, .1, stone))
    K.box_uv(top, .55)
    out = [(.186, .214, -.0342), (.186, .214, -.042), (.172, .200, -.046), (.160, .186, -.090), (.115, .135, -.145), (.045, .050, -.165)]
    inn = [(.040, .045, -.1585), (.108, .128, -.139), (.153, .179, -.088), (.165, .193, -.046), (.166, .194, -.0342)]
    parts = [top, K.loft('basin', [[(x, y, z) for x, y in oval(a, b)] for a, b, z in out[::-1]+inn[::-1]], glaze)]
    parts.append(K.move(K.revolve('drain', [(0, 0), (.029, 0), (.030, .002), (.024, .004), (.012, .0035), (0, .005)], chrome, 40), (.286, 0, -.1583)))
    for name, lo, hi in (('splash', (-.050, y0+.0203, .0002), (-.030, y1, .083)), ('splash_side', (-.050, y0, .0002), (.518, y0+.020, .083))):
        s = K.box(name, lo, hi, stone, .002, 1)
        K.box_uv(s, .55)
        parts.append(s)
    front = depth-(.041 if drawer else .030)
    parts += [K.box('face', (front-.018, y0+.002, ground+.10), (front, y1-.012, -.0345), wood, .001, 1),
              K.box('end', (-.049, y1-.030, ground+.0002), (front-.0182, y1-.012, -.0345), wood, .001, 1),
              K.box('plinth', (front-.09, y0+.002, ground+.0002), (front-.07, y1-.031, ground+.0998), dark)]
    for i, (a, b) in enumerate(((y0+.02, -.02), (-.015, .395 if drawer else .36))):
        parts.append(K.box(f'door_{i}', (front+.0003, a, ground+.115), (front+.018, b, -.060), wood, .002, 2))
        y = b-.035 if i == 0 else a+.035
        parts.append(K.sweep(f'rod_{i}', [(front+.0183, y, -.330), (front+.045, y, -.330), (front+.046, y, -.329),
                (front+.046, y, -.131), (front+.045, y, -.130), (front+.0183, y, -.130)], K.circle(.006, 14), rod, (0, 1,
                0)))
    slides = []
    if drawer:
        parts[[q.name for q in parts].index('face')] = K.box('face', (front-.018, y0+.002, ground+.10), (front, .404, -.0345), wood, .001, 1)
        for i in range(5):
            a, b, z = .402, .697, -.0355-.128*i
            f = K.box(f'drawer_{i}', (front+.0003, a, z-.125), (front+.018, b, z), wood, .002, 2)
            f = K.join(f, K.sweep(f'pull_{i}', [(front+.0170, .478, z-.035), (front+.046, .478, z-.035)], K.circle(.0045, 12), rod, (0, 0, 1)))
            f = K.join(f, K.sweep(f'pull_{i}', [(front+.0170, .633, z-.035), (front+.046, .633, z-.035)], K.circle(.0045, 12), rod, (0, 0, 1)))
            f = K.join(f, K.sweep(f'pull_{i}', [(front+.046, .455, z-.035), (front+.046, .656, z-.035)], K.circle(.006, 14), rod, (0, 0, 1)))
            if i:
                parts.append(f)
                continue
            white = K.material('drawer_white', (.85, .85, .84), .45)
            u, v, w, lo, hi = front-.400, front+.0005, .012, z-.110, z-.016
            for name, p, q in (('floor', (u, a+.012, lo), (v, b-.012, lo+.006)),
                               ('side', (u, a+.012, lo), (v, a+.012+w, hi)), ('side', (u, b-.012-w, lo), (v, b-.012, hi)),
                               ('rear', (u, a+.012, lo), (u+w, b-.012, hi))):
                f = K.join(f, K.box(name, p, q, white, .001, 1))
            steel = K.material('runner_steel', (.60, .60, .61), .3, .9)
            for y in (a+.0055, b-.0115):
                f = K.join(f, K.box('runner', (u, y, lo+.030), (v, y+.0066, lo+.055), steel, .001, 1))
            for k, (x, y, r, n, turn, rgb) in enumerate(((-.060, .52, .024, .15, 80, (.18, .08, .55)),
                    (-.115, .55, .021, .16, 105, (.30, .05, .42)), (-.060, .64, .020, .11, 30, (.85, .50, .03)),
                    (-.20, .50, .025, .16, 60, (.86, .86, .85)), (-.23, .62, .022, .15, 100, (.88, .88, .87)),
                    (-.31, .55, .022, .17, 85, (.75, .28, .06)))):
                tube = K.revolve('tube',
                                 [(0, -n/2), (r*.75, -n/2), (r, -n/2+.006), (r, n/2-.030), (r*.8, n/2-.012), (r*.8, n/2), (0, n/2)],
                                 K.material(f'tube_{k}', rgb, .35), 28)
                f = K.join(f, K.move(tube, (front+x, y, lo+.0055+r), (90, 0, turn-90)))
            slides.append(f)
    for i in range(0 if drawer else 3):
        z = -.060-.235*i
        parts.append(K.box(f'drawer_{i}', (front+.0003, .365, z-.225), (front+.018, y1-.014, z), wood, .002, 2))
        parts.append(K.sweep(f'pull_{i}', [(front+.0183, .47, z-.11), (front+.045, .47, z-.11), (front+.046, .471, z-.11),
                (front+.046, .629, z-.11), (front+.045, .63, z-.11), (front+.0183, .63, z-.11)], K.circle(.006,
                14), rod, (0, 0, 1)))
    # Mirror in a wooden frame, standing on the stone behind.
    a, b, m = -.440, .440, .056
    for name, lo, hi in (('frame_low', (a, .089), (b, .145)), ('frame_high', (a, .89), (b, .946)),
                         ('frame_l', (a, .1452), (a+.090, .8898)), ('frame_r', (b-.072, .1452), (b, .8898))):
        parts.append(K.box(name, (-.0498, lo[0], lo[1]), (-.021, hi[0], hi[1]), maple, .002, 1))
    parts.append(K.box('mirror', (-.0495, a+.0903, .1453), (-.040, b-.0723, .8897), K.material('mirror', (.88, .90, .90), .02, 1.)))
    # Tap: two wings, a neck, the spout; the lever sits in a round socket of the neck.
    P, R = (.0360, .0780), .0215
    half = [(cos(pi*k/20), sin(pi*k/20)) for k in range(21)]
    wing = K.loft('tap', [[(.0205*w*c, y, .0003+.024*w*s) for c, s in half] for y, w in ((.066*t,
                            max(.10, (1-abs(t)**2.3)**.55)) for t in (-1+k/16 for k in range(33)))], chrome)
    neck = K.loft('neck', [[(x+a*cos(2*pi*k/40), b*sin(2*pi*k/40), z) for k in range(40)] for x, a, b, z in ((.017, .027, .024, .0003),
            (.018, .026, .0235, .012), (.023, .0235, .0225, .030), (.029, .0220, .0220, .048),
            (.0335, .0215, .0215, .064))], chrome)
    ball = K.revolve('socket', [(R*1.05*sin(pi*k/24), -R*1.05*cos(pi*k/24)) for k in range(25)], chrome, 48)
    ball.data.transform(K.Matrix.Translation((P[0], 0, P[1])))
    spine = K.smooth([(.022, 0, .026), (.050, 0, .050), (.080, 0, .067), (.110, 0, .0735), (.138, 0, .0705), (.157, 0, .062), (.166, 0, .055)], 5)
    spout = K.sweep('spout', spine, [(.0185*c, .0100*s) for c, s in K.circle(1., 28)], chrome, (0, 1, 0))
    K.cut(neck, ball)
    parts.append(K.join(K.join(wing, neck), spout))
    # The lever, drawn shut, around its axis.
    cap = K.revolve('lever', [(R*sin(pi*k/24), -R*cos(pi*k/24)) for k in range(25)], chrome, 48)
    # its end 27 mm wide: the recorded grip of tap_open
    rows = [(-.004, .008, .0165, .0125, 80), (.004, .021, .0130, .0095, 62), (.014, .030, .0100, .0072, 38),
            (.030, .0355, .0076, .0056, 12), (.050, .0385, .0076, .0053, 5), (.068, .0400, .0134, .0056, 3),
            (.082, .0405, .0137, .0060, 0), (.093, .0405, .0133, .0058, 0), (.0985, .0405, .0083, .0036, 0)]
    loops = [[(x-t*s*sin(radians(up)), w*c, z+t*s*cos(radians(up))) for c, s in K.circle(1., 28)] for x, z, w, t, up in rows]
    lever = K.join(cap, K.loft('horn', loops, chrome))
    for i, (rgb, y) in enumerate((((.7, .03, .03), .0038), ((.03, .08, .6), -.0038))):
        K.join(lever, K.move(K.revolve('dot', [(0, 0), (.0020, 0), (.0016, .0006), (0, .0008)], K.material(f'dot_{i}', rgb, .3), 14), (.080, y, .0458)))
    lever.location = (P[0], 0, P[1])
    parts.append(lever)
    # The room.
    X, Y0, Y1 = 2.3, y0, 1.95
    floor = K.material('bath_floor', rough=.4, image=_strips(K.TEX/'bath_floor.jpg', [.50, .33, .20], [.33, .20, .115], 14, 2, 11))
    parts += [K.slab('floor', (-.15, -2.2, ground-.08), (X+.1, Y1+.1, ground), floor, 1.2, 0),
              K.box('wall_back', (-.15, y0-.10, ground), (-.0502, Y1+.1, h), wall),
              K.box('wall_side', (-.0502, y0-.10, ground), (.66, y0-.0002, h), wall),
              K.box('wall_far', (-.0502, Y1, ground), (X, Y1+.1, h), wall),
              K.box('wall_front', (X, -2.2, ground), (X+.1, Y1+.1, h), wall),
              K.box('wall_kitchen', (.56, -2.3, ground), (X+.1, -2.2, h), wall),
              K.box('wall_kitchen_side', (.56, -2.2, ground), (.66, y0-.1003, h), wall),
              K.box('ceiling', (-.15, -2.3, h), (X+.1, Y1+.1, h+.08), K.material('bath_ceiling', (.85, .84, .80), .9)),
              K.box('skirting', (-.05, Y1-.012, ground+.0002), (X-.001, Y1-.0002, ground+.10), dark)]
    parts += [K.box('oven', (.90, -2.199, ground+.0002), (1.65, -1.62, .03), K.material('oven_steel', (.50, .50, .50), .35, .7), .004, 2),
              K.box('oven_glass', (.98, -1.6198, ground+.30), (1.57, -1.612, -.20), K.material('oven_glass', (.02, .02, .022), .15), .002, 1),
              K.box('cupboards', (.6603, -2.1995, .55), (X-.001, -1.85, h-.12), wood, .003, 1),
              K.box('hood', (.90, -1.8498, .60), (1.65, -1.72, .72), K.material('oven_steel', (.50, .50, .50), .35, .7), .004, 2)]
    lamp = K.material('bath_lamp', (1., .97, .90), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((.25, -.35, h-.04), (.55, .55, h-.0005)),
            ((1.2, -.2, h-.04), (1.7, .3, h-.0005)), ((1.1, -1.5, h-.04), (1.6, -1.1, h-.0005))))]
    joints = dict(lever=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., .62], q0=0.))
    if drawer:
        slides[0].name = 'drawer'
        joints['drawer'] = dict(joint='slide', axis=[1., 0., 0.], limits=[0., .30], q0=0.)
    return parts+slides, joints


@K.model
def foam_can(r=.0265, height=.195, body=(.62, .60, .56), cap=(.95, .56, .02), top=.040, label=(.07, .05, .06)):
    """A can or stick with a coloured cap and a printed band. Stands on z = 0."""
    tin, lid = K.material(f'can_{body[0]:.2f}', body, .35), K.material(f'can_cap_{cap[1]:.2f}', cap, .4)
    ink = K.material(f'can_ink_{label[0]:.2f}', label, .4)
    h = height-top
    can = K.revolve('can', [(0, .002), (r-.004, .002), (r-.002, 0), (r-.0002, .0014),
                            (r, .003)]+[(r, .003+(h-.010)*k/12) for k in range(1, 13)]+[(r-.003, h-.002), (r-.005, h),
                            (0, h)], tin, 56)
    K.paint(can, ink, lambda c, n: .45*h < c.z < .80*h)
    return [can, K.revolve('cap', [(0, h+.0002), (r-.003, h+.0002), (r-.0028, h+.004), (r-.006, height-.006), (r-.010, height), (0, height)], lid, 56)]


@K.model
def paste_tube(width=.050, height=.162, cap=.0165, rgb=(.86, .87, .88), lid=(.93, .60, .03)):
    """A squeezed tube standing on its cap, flat at the top."""
    white, c = K.material('tube_white', rgb, .45), K.material(f'tube_cap_{lid[1]:.2f}', lid, .4)
    foot = K.revolve('cap', [(0, 0), (cap-.0015, 0), (cap, .0015), (cap, .024), (cap-.001, .025), (0, .025)], c, 48)
    rows = [(.0252, cap-.002, cap-.002), (.030, cap, cap), (.050, .0185, .0155), (.090, .0215, .0110),
            (.130, width/2-.001, .0055), (height-.012, width/2, .0022), (height, width/2, .0020)]
    return [foot, K.loft('tube', [[(a*x, b*y, z) for x, y in K.circle(1., 40)] for z, a, b in rows], white)]


@K.model
def plain_toilet():
    """White toilet with its lid up, all in one, as scenery. The front points to -y, the origin is on the floor under the hinge."""
    from models.bathroom import toilet
    parts, _ = toilet.__wrapped__() if hasattr(toilet, '__wrapped__') else toilet()
    seat = parts[-1]
    seat.data.transform(K.Matrix.Translation(seat.location))
    seat.location = (0, 0, 0)
    return parts


@K.model
def bedside_table(w=.379, d=.565, h=.6425, card=True):
    """Bedside cabinet of light maple with a writing board that pulls out from under its top. x points out of its front, y along the front, z = 0 is the edge around
    the sunk top, the origin the front's corner. The board is drawn pushed in."""
    from models import furniture  # noqa: F401
    maple = K.material('maple_top', rough=.42, image=_strips(K.TEX/'maple_top2.jpg', [.79, .66, .46], [.74, .61, .41], 1, 5, 21))
    edge = K.material('maple_edge', (.80, .66, .45), .45)
    body, dark = K.material('maple_body', (.64, .48, .29), .45), K.material('gap_dark', (.05, .035, .025), .8)
    white, steel = K.material('runner_white', (.88, .88, .87), .4), K.material('screw', (.35, .34, .32), .35, .9)
    t = .018
    parts = [K.box_uv(K.box('top', (-d+.0002, t+.0002, -t), (-t-.0102, w-t-.0002, -.0070), maple), .8)]
    for name, lo, hi in (('left', (-d, 0, -h), (0, t, 0)), ('right', (-d, w-t, -h), (0, w, 0))):
        parts.append(K.box(name, lo, hi, body, .0012, 2))
    parts += [K.box('lip', (-t-.010, t+.0002, -.022), (-.010, w-t-.0002, 0), edge, .0012, 2),
              K.box('back', (-d, t+.0002, -h), (-d+.008, w-t-.0002, -t-.0002), body),
              K.box('shelf', (-d+.0082, t+.0002, -.074), (-.004, w-t-.0002, -.066), dark),
              K.box('plinth', (-.055, t+.0002, -h), (-.045, w-t-.0002, -h+.045), dark)]
    z = -.0745
    for i, tall in enumerate((.095, .150, .275)):        # drawer fronts, each with a rounded ledge to pull at
        parts.append(K.box(f'front_{i}', (-.016, t+.0015, z-tall), (.002, w-t-.0015, z), body, .002, 2))
        parts.append(K.box(f'ledge_{i}', (.0022, t+.0015, z-.024), (.018, w-t-.0015, z-.002), edge, .005, 3))
        z -= tall+.004
    for x in (-.075, -.49):
        parts.append(K.move(K.revolve(f'screw_{x}', [(0, 0), (.0065, 0), (.0055, .0010), (0, .0012)], steel, 20), (x, -.0002, -.040), (90, 0, 0)))
    a = K.box_uv(K.box('board', (-.50, .0215, -.0455), (.0068, w-.0215, -.0335), maple), .8)
    if card:                                             # it lies there and never moves
        paper, green = K.material('card_white', (.88, .88, .87), .5), K.material('card_picture', (.16, .19, .12), .5)
        a = K.join(a, K.box('card', (-.262, .026, -.0334), (-.206, .223, -.0322), paper))
        a = K.join(a, K.box('leaflet', (-.290, .085, -.0334), (-.2622, .223, -.0325), green))
    for y in (.0205, w-.0205):
        a = K.join(a, K.box('runner', (-.50, y-.005, -.0475), (.0066, y+.0009 if y < .1 else y+.005, -.0322), white, .0008, 1))
    a = K.join(a, K.box('batten', (.0070, .0035, -.0480), (.0210, w-.0035, -.0265), edge, .003, 3))
    for y in (-.0245, w-.0030):
        a = K.join(a, K.box('block', (.0005, y, -.0530), (.0240, y+.0275, -.0200), edge, .003, 3))
    return parts+[a], dict(board=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .37], q0=0.))


@K.model
def window_corner(ground=-.6425, h=1.75):
    """Corner of a small room, seen from bedside_table's origin and axes: the wall behind it, a deep window niche with its blind down and light around it, a white panel
    heater below, dark carpet, and a leather armchair beside the table."""
    wall, white = K.material('corner_wall', (.74, .71, .65), .92), K.material('sill_white', (.86, .86, .85), .35)
    blind = K.material('corner_blind', (.46, .44, .40), .9)
    glow, dark = K.material('daylight', (.80, .90, 1.), .5, emit=22.), K.material('corner_skirting', (.035, .032, .03), .7)
    f = K.TEX/'dot_carpet.jpg'
    if not f.exists():
        from PIL import Image
        g = np.random.default_rng(9)
        im = np.full((512, 512), 26.)+g.normal(0, 5, (512, 512))
        for i in range(32):
            for j in range(16):
                y, x = i*16+4, j*32+(i % 2)*16+6
                im[y:y+3, x:x+6] += 34
        Image.fromarray(np.stack([im*.95, im, im*.90], -1).clip(0, 255).astype('uint8')).save(f, quality=93)
    X0, X1, Y0, N0, N1, S = -.572, 2.3, -2.0, .233, 1.62, .028       # walls; the niche from N0 to N1, its sill at S
    y, back, top = .470, .955, 1.45
    parts = [K.slab('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, y+.1, ground), K.material('dot_carpet', rough=.95, image=f), 2., 0)]
    parts += [K.box('wall_back', (X0-.1, Y0-.1, ground), (X0, y, h), wall),
              K.box('wall_pier', (X0-.1, y+.0002, ground), (N0, back+.1, h), wall),
              K.box('wall_below', (N0+.0002, y, ground), (N1-.0002, y+.10, S-.030), wall),
              K.box('wall_above', (N0+.0002, y, top), (N1-.0002, back+.1, h), wall),
              K.box('wall_far', (N1, y, ground), (X1+.1, back+.1, h), wall),
              K.box('wall_front', (X1, Y0-.1, ground), (X1+.1, y-.0002, h), wall),
              K.box('wall_side', (X0+.0002, Y0-.1, ground), (X1-.0002, Y0, h), wall),
              K.box('ceiling', (X0-.1, Y0-.1, h+.0002), (X1+.1, back+.1, h+.08), K.material('corner_ceiling', (.82, .80, .76), .9)),
              K.box('sill', (N0+.0004, y-.012, S-.0298), (N1-.0004, back+.05, S), white, .003, 2),
              K.box('daylight', (N0+.0004, back+.052, S+.0002), (N1-.0004, back+.06, top-.0002), glow),
              K.box('blind', (N0+.030, back, S+.028), (N1-.030, back+.004, top-.0004), blind),
              K.box('skirting', (X0+.0002, y-.012, ground+.0002), (X1-.0002, y-.0002, ground+.075), dark)]
    a, b, lo, hi = .385, .463, ground+.075, -.095       # heater: a closed box with grooves, grille on top
    parts.append(K.box('heater', (.335, a, lo), (1.55, b, hi), white, .006, 3))
    n = 6
    for i in range(n):
        z0 = lo+.012+(hi-lo-.02)*i/n
        parts.append(K.box(f'panel_{i}', (.345, a-.007, z0), (1.54, a-.0002, z0+(hi-lo-.02)/n-.008), white, .003, 2))
    parts.append(K.box('sticker', (.400, .392, hi+.0002), (.600, .455, hi+.0010), K.material('sticker', (.20, .24, .21), .4)))
    parts.append(K.move(K.revolve('knob', [(0, 0), (.022, 0), (.024, .004), (.021, .040), (.018, .043), (0, .043)], white, 28),
                        (.334, .425, -.175), (0, -90, 0)))
    leather, low = K.material('leather_tan', (.37, .225, .080), .42), K.material('leather_low', (.29, .175, .062), .5)
    parts += [K.box('arm_near', (-.60, -.325, ground+.02), (.150, -.090, -.066), leather, .035, 5),
              K.box('arm_off', (-.60, -1.16, ground+.02), (.150, -.93, -.066), leather, .035, 5),
              K.box('cushion', (-.30, -.928, -.38), (.140, -.327, -.255), leather, .030, 5),
              K.box('chair_front', (-.30, -.928, ground+.02), (.125, -.327, -.382), low, .010, 2)]
    parts.append(K.box('chair_back', (-.565, -.928, ground+.02), (-.302, -.327, .17), leather, .045, 5))
    red, blue = K.material('cap_red', (.24, .035, .05), .8), K.material('cap_blue', (.24, .38, .55), .8)
    dome = [(0, .118), (.030, .115), (.058, .102), (.078, .080), (.088, .050), (.090, .020), (.090, 0), (0, 0)][::-1]
    parts.append(K.move(K.revolve('cap', dome, red, 48), (1.36, .70, S+.0123)))
    parts.append(K.move(K.extrude('peak',
                                  [(.105*cos(t), .092*sin(t)) for t in (pi*k/24 for k in range(25))]+[(-.105, -.02), (.105, -.02)],
                                  0, .012, blue, .003, 2), (1.36, .63, S+.0002), (0, 0, 180)))
    brass = K.material('key_brass', (.60, .47, .20), .35, .9)
    for i, turn in enumerate((23, 86)):
        key = K.join(K.revolve('key', [(0, 0), (.011, 0), (.011, .0022), (0, .0022)], brass, 20),
                     K.box('shank', (.0109, -.003, 0), (.040, .003, .0021), brass))
        parts.append(K.move(key, (.628, .555+.026*i, S+.0002), (0, 0, turn)))
    lamp = K.material('corner_lamp', (1., .97, .92), .5, emit=20.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((.55, -.95, h-.03), (1.0, -.5, h)), ((1.5, -1.5, h-.03), (1.9, -1.1, h))))]
    return parts


@K.model
def strap_mug(r=.0469, height=.0933, wall=.0035, reach=.040, strap=.0140, thick=.0075, high=.0797, low=.0185, base=None):
    """White straight mug with a flat strap handle towards +x. base: its radius near the bottom (z = 1 cm) if it gets narrower downwards."""
    white = K.material('mug_white', (.88, .88, .87), .25)
    b = base or r
    mug = K.revolve('strap_mug', [(0, .0012), (b-.012, .0012), (b-.010, 0), (b-.005, 0), (b-.0008, .004), (b, .009),
                                  (r, height-.0012), (r-.0012, height), (r-wall+.0012, height), (r-wall, height-.0012),
                                  (b-wall, .011), (b-wall-.005, .0062), (0, .0058)], white, 80)
    m, e = (high+low)/2, r+reach-thick/2
    line = K.smooth([(r-.0016, 0, high), (r+.012, 0, high+.0005), (e-.007, 0, high-.007), (e, 0, high-.022),
                     (e-.0010, 0, m), (e-.006, 0, low+.016), (e-.017, 0, low+.0045), (b+.010, 0, low),
                     (b-.0016, 0, low-.001)], 4)
    ring = [(strap/2*abs(cos(a))**.6*(1 if cos(a) > 0 else -1), thick/2*abs(sin(a))**.8*(1 if sin(a) > 0 else -1)) for a in (2*pi*k/20 for k in range(20))]
    return [K.join(mug, K.sweep('strap', line, ring, white, up=(0, 1, 0)))]


@K.model
def lemon(width=.060, length=.074):
    """Lemon lying along x on z = 0."""
    a, r = length/2, width/2
    line = [(-a, .0025), (-a+.0025, .0050),
            (-a+.0065, .0085)]+[(x*(a-.010), r*(1-abs(x)**2.3)**.55) for x in (-.93+1.86*k/20 for k in range(21))]+[(a-.0065, .0085),
            (a-.0025, .0050), (a, .0025)]
    return [K.loft('lemon', [[(x, b*cos(2*pi*j/48), r+b*sin(2*pi*j/48)) for j in range(48)] for x, b in line],
                   K.material('lemon_peel', (.92, .76, .05), .42))]


@K.model
def coupe_dish(r=.136, height=.0145, foot=.100):
    """Flat white plate with a low rim turned up."""
    glaze = K.material('dish_white', (.94, .955, .95), .14)
    top = [(0, .0042), (foot+.004, .0044), (foot+.013, .0100), (r-.012, .0122), (r-.004, height-.0008), (r-.0018, height)]
    low = [(r-.0002, height-.0008), (r, height-.0022), (r-.003, height-.0050), (foot+.016, .0072), (foot+.006, .0010),
           (foot, 0), (foot-.006, 0), (foot-.009, .0016), (0, .0016)]
    return [K.revolve('coupe_dish', K.smooth(top, 3)[:-1]+[tuple(p) for p in top[-1:]]+low, glaze, 112)]


@K.model
def earbud_case(size=(.047, .055, .0215)):
    """Small white box with very round edges, lying."""
    a, b, h = size
    return [K.box('case', (-a/2, -b/2, 0), (a/2, b/2, h), K.material('case_white', (.90, .90, .89), .2), .0095, 6)]


@K.model
def hutch_desk(ground=-.6795, h=1.75, mic=(.752, .172, 8., .228, .272)):
    """Light desk along a wall with a two-storey hutch at the back, a black mat, a curved screen on a stand at the left, a microphone (its foot, the turn and reach of its neck, its height), and the room around. Origin on the
    desk's top 31 cm before its front edge; x runs to the wall, y to the left."""
    ply = K.material('desk_ply', rough=.45, image=_strips(K.TEX/'desk_ply2.jpg', [.77, .67, .47], [.72, .61, .41], 2, 5, 31))
    edge = K.material('desk_edge', (.73, .62, .43), .5)
    black, steel = K.material('desk_black', (.030, .031, .034), .5), K.material('mat_black', (.022, .023, .026), .85)
    screen = K.material('screen_dark', (.020, .021, .024), .22)
    wall, door = K.material('desk_wall', (.70, .69, .67), .92), K.material('sliding_door', (.66, .65, .64), .6)
    floor = K.material('dark_carpet', (.055, .057, .062), .95)
    X0, X1, Y0, Y1 = .315, 1.235, -.470, .800
    ob = K.extrude('desk', [(X0, Y0), (X1, Y0), (X1, Y1), (X0+.018, Y1)], -.026, 0, ply, .0012, 2)
    parts = [K.box_uv(ob, .8), K.box('desk_side', (X0+.03, Y0+.002, ground), (X1-.01, Y0+.020, -.0262), edge),
             K.box('desk_side_l', (X0+.03, Y1-.020, ground), (X1-.01, Y1-.002, -.0262), edge),
             K.box('desk_back', (X1-.03, Y0+.0202, -.33), (X1-.012, Y1-.0202, -.0262), edge)]
    t, x0, low, high = .018, .905, .470, .745            # the hutch
    for name, y, x in (('hutch_r', -.466, x0), ('hutch_l', .727, x0)):
        parts.append(K.box_uv(K.box(name, (x, y, .0002), (X1-.002, y+t, high+t), ply, .001, 1), .8))
    parts += [K.box_uv(K.box(n, lo, hi, ply, .001, 1), .8) for n, lo, hi in (
        ('hutch_shelf', (x0, -.4478, low), (X1-.002, .7268, low+t)),
        ('hutch_top', (x0, -.4478, high), (X1-.002, .7268, high+t)),
        ('hutch_foot', (x0+.002, -.4478, .0002), (X1-.012, -.364, t)),
        ('part_low', (.990, .104, .0002), (X1-.012, .122, low-.0002)), ('part_high', (x0+.004, -.060, low+t+.0002), (X1-.012, -.042, high-.0002)),
        ('panel_low', (X1-.0118, -.235, .0002), (X1-.004, .30, low-.0002)),
        ('panel_high', (X1-.0118, -.4476, low+t+.0002), (X1-.004, -.27, high-.0002)),
        ('panel_mid', (X1-.0118, .03, low+t+.0002), (X1-.004, .20, high-.0002)))]
    parts.append(K.extrude('mat', [(.350, .070), (.337, -.326), (1.140, -.362), (1.128, .030)], .0002, .0030, steel, .0008, 1))
    # The curved screen: near lower corner, far lower corner, both seen by the room cameras; it leans back a little.
    a, b = np.array([.272, .430]), np.array([.786, .739])
    u = (b-a)/np.linalg.norm(b-a)
    n, w = np.array([u[1], -u[0]]), np.linalg.norm(b-a)
    line = [a+u*w*k/16+n*.030*(1-(2*k/16-1)**2) for k in range(17)]
    ring = [tuple(p) for p in line]+[tuple(p+n*.016) for p in line[::-1]]
    slab_ = K.extrude('screen', ring, 0, .360, black, .002, 2)
    K.paint(slab_, screen, lambda c, m: m.x*n[0]+m.y*n[1] < -.5)
    slab_.data.transform(K.Matrix.Translation((0, 0, .121)))
    mid = (a+b)/2+n*.0465
    parts += [slab_, K.move(K.revolve('screen_hub', [(0, 0), (.075, 0), (.070, .022), (.030, .040), (0, .040)], black, 32),
                            (*mid, .330), (90, 0, float(np.degrees(np.arctan2(n[0], -n[1]))))),
              K.sweep('screen_arm', [(*(mid+n*.0402), .330), (*(mid+n*.10), .330), (.735, .372, .320)], K.circle(.017, 12), black, (0, 0, 1)),
              K.box('screen_post', (.727, .336, .0132), (.765, .374, .345), black, .004, 2)]
    for i, p in enumerate(((.374, .374), (.727, .755), (.752, .350))):
        parts.append(K.sweep(f'screen_leg_{i}', [(.644, .493, .0066), (p[0], p[1], .0066)],
                             [(c*.013, s*.0062) for c, s in K.circle(1., 12)], black, (0, 0, 1)))
    # Microphone with a gooseneck.
    foot = K.revolve('mic_foot', [(0, 0), (.047, 0), (.049, .003), (.049, .018), (.045, .024), (.012, .025), (.008, .034), (0, .034)], black, 48)
    mx, my, turn, reach, top = mic
    line = [(0, 0, .030), (0, 0, .110), (.09*reach, 0, .66*top+.0), (.36*reach, 0, .92*top), (.68*reach, 0, top), (.93*reach, 0, .955*top)]
    neck = K.sweep('mic_neck', K.smooth(line, 5), K.circle(.0032, 10), black, (0, 1, 0))
    parts.append(K.move(K.join(foot, neck), (mx, my, .0002), (0, 0, turn)))
    head = K.revolve('mic_head', [(0, -.012), (.008, -.012), (.010, -.006), (.010, .008), (.006, .013), (0, .013)], black, 20)
    parts.append(K.move(K.move(head, (.985*reach, 0, .885*top), (0, 140, 0)), (mx, my, .0002), (0, 0, turn)))
    duck = K.material('duck_yellow', (.88, .62, .04), .4)
    body = K.revolve('duck',
                     [(0, 0), (.018, 0), (.026, .010), (.026, .020), (.018, .030), (.013, .034), (.016, .042), (.016, .052), (.010, .060), (0, .062)],
                     duck, 28)
    parts.append(K.move(body, (1.088, .068, .0002)))
    parts.append(K.box('black_case', (.96, -.335, low+t+.0002), (1.13, -.150, low+t+.090), black, .036, 5))
    parts += [K.slab('floor', (-2.3, -.96, ground-.08), (X1+.12, 1.0, ground), floor, 1., 0),
              K.box('wall_back', (X1, -.96, ground), (X1+.12, 1.0, h), wall),
              K.box('wall_left', (-2.3, .862, ground), (X1-.0002, 1.0, h), wall),
              K.box('wall_right', (-2.3, -.96, ground), (X1-.0002, -.86, h), door),
              K.box('wall_front', (-2.4, -.96, ground), (-2.3002, 1.0, h), wall),
              K.box('door_strip', (1.02, -.8598, ground), (1.05, -.852, h-.0002), door, .001, 1),
              K.box('ceiling', (-2.4, -.96, h+.0002), (X1+.12, 1.0, h+.08), K.material('desk_ceiling', (.80, .79, .77), .9)),
              K.box('lamp', (-.9, -.35, h-.03), (-.2, .35, h), K.material('desk_lamp', (1., 1., .97), .5, emit=9.))]
    return parts


@K.model
def compact_keyboard(size=(.357, .138), front=.034, back=.043, esc=False):
    """Mechanical keyboard without a number block, x to the right, y to the back, origin on the table under its middle. With `esc` the key at the back left is a part of its own
    that goes down 4 mm on a spring."""
    case, light = K.material('kb_case', (.10, .105, .115), .45), K.material('kb_light', (.33, .345, .37), .55)
    dark = K.material('kb_dark', (.075, .080, .090), .55)
    w, d = size[0]/2, size[1]/2
    at = lambda y: front+(back-front)*(y+d)/(2*d)-.0095
    body = K.extrude('case', [(-d, 0), (d, 0), (d, at(d)), (-d, at(-d))], -w, w, case, .0020, 2, axes='yzx')
    p, y0, keys = .01905, d-.0165, []
    left = -w+.0045
    main = [[1.]*13+[2.], [1.5]+[1.]*12+[1.5], [1.75]+[1.]*11+[2.25], [2.25]+[1.]*10+[2.75], [1.25, 1.25, 1.25, 6.25, 1.25, 1.25, 1.25, 1.25]]
    for i, row in enumerate(main):
        x, y = left, y0-(1.25+i)*p
        for j, k in enumerate(row):
            keys.append((x, y, k, light if (0 < j < len(row)-1 and i < 4 and not (i == 0 and j == 0)) or (i == 4 and j == 3) else dark))
            x += k*p
        keys += [(left+(15.25+j)*p, y, 1., dark) for j in range(3) if i < 2 or i == 4 or (i == 3 and j == 1)]
    keys += [(left+(j+(j > 0)+.5*((j > 4)+(j > 8)))*p, y0, 1.,
              light if 4 < j < 9 else dark) for j in range(13)]+[(left+(15.25+j)*p, y0, 1., dark) for j in range(3)]
    slope = float(np.degrees(np.arctan((back-front)/(2*d))))
    single = None
    for x, y, k, m in keys:
        z, a, b, r = at(y), k*p/2-.0006, p/2-.0006, .0026
        cap = K.loft('key', [[(sx*(a-q), sy*(b-q), h) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for h, q in ((.0012, 0),
                (.0100, r*.9), (.0104, r*1.2))], m)
        mine = esc and x == left and y == y0
        K.move(cap, (0, 0, 0) if mine else (x+k*p/2, y, z), (slope, 0, 0))
        if mine:
            stem = K.box('stem', (-.002, -.002, -.0065), (.002, .002, .0020), case)
            single = K.join(cap, stem)
            single.location = (x+k*p/2, y, z)
        else:
            K.join(body, K.box('post', (x+k*p/2-.002, y-.002, z-.0030), (x+k*p/2+.002, y+.002, z+.0030), case))
            K.join(body, cap)
    if not esc:
        return [body]
    x, y = left+p/2, y0
    K.cut(body, K.box('well', (x-.0030, y-.0030, at(y)-.0125), (x+.0030, y+.0030, at(y)+.01), case))
    single.name = 'esc'
    return [body, single], dict(esc=dict(joint='slide', axis=[0., 0., 1.], limits=[-.0040, 0.], q0=0., stiffness=80., rest=.004))


def _speck_stone(path):
    n = 1024
    base = T._noise(n, n, (40, 40))
    rgb = T._mix([.71, .71, .69], [.76, .76, .74], base)
    dark, pale = T._noise(n, n, (150, 150), 2), T._noise(n, n, (130, 130), 2)
    rgb = np.where((dark > .80)[..., None], [.50, .50, .48], rgb)
    return T._save(path, np.where((pale > .82)[..., None], [.90, .90, .89], rgb))


@K.model
def lab_sink(sink=((-.3285, -.188), (-.0606, .188)), front=-.480, left=.4365, right=-1.40, splash=.105, deep=.172, ground=-.90, h=1.55, spout_len=.206):
    """Speckled counter with a steel sink and a chrome tap: a long base plate, a swinging spout and one lever on top; the room around it. x points to the wall, z = 0 is the
    counter's top, the origin under the tap. `spout`: 0 points along +y, turns about z. `lever`: 0 is shut (pointing away from the wall, 43 degrees up); it opens in one turn to
    59 degrees up and 50 degrees to the +y side, as measured before and after a push, so that turn's axis leans a little."""
    stone = K.material('speck_stone', rough=.35, image=_speck_stone(K.TEX/'speck_stone.jpg'))
    steel, chrome = K.material('sink_steel', (.60, .59, .56), .34, .9), K.material('tap_chrome', (.62, .62, .62), .16, .95)
    wall, wood = K.material('lab_wall', (.80, .81, .83), .9), K.material('lab_apron', (.30, .16, .10), .6)
    (x0, y0), (x1, y1) = sink
    b = .140                                              # the splash's face
    top = K.extrude('counter', [(front, right), (b+.0135, right), (b+.0135, left), (front, left)], -.013, 0, stone, .003, 2)
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .045, 8), -.1, .1, stone))
    K.box_uv(top, .35)
    ring = lambda d, z, r=.047: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    floor = -deep
    inner = [ring(-.004, -.0135), ring(-.002, -.08), ring(.004, floor+.022, .045), ring(.012, floor+.006, .040), ring(.030, floor, .030)]
    outer = [ring(.028, floor-.0016, .030), ring(.010, floor+.0042, .040), ring(.002, floor+.021, .045), ring(-.0038, -.08),
             ring(-.0058, -.0145), ring(-.020, -.0145), ring(-.020, -.0135)]
    parts = [top, K.loft('sink', outer+inner, steel)]
    parts.append(K.move(K.revolve('strainer', [(0, 0), (.040, 0), (.0425, .0020), (.040, .0030), (.031, .0008),
            (.024, .0008), (.022, .0040), (.010, .0050), (.007, .0120),
            (0, .0125)], steel, 48), (-.2147, -.0093, floor+.0002)))
    s = K.box('edge', (front, right, -.038), (front+.022, left, -.0132), stone, .002, 1)
    K.box_uv(s, .35)
    parts.append(s)
    s = K.box('splash', (b, right, .0002), (b+.0133, left-.0002, splash), stone, .002, 1)
    K.box_uv(s, .35)
    parts.append(s)
    # Tap: base plate, column, spout with its collar, lever.
    R, P = .0232, (0, 0, .065)
    oval = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-.029+d, -.1355+d), (.029-d, .1355-d), .0288-d, 10)]
    plate = K.loft('tap_plate', [oval(0, .0003), oval(0, .0075), oval(.0012, .0092), oval(.006, .0108), oval(.016, .0122), oval(.027, .0126)], chrome)
    parts.append(K.join(plate, K.revolve('foot', [(0, .010), (.0235, .010), (.0232, .0150), (0, .0150)], chrome, 48)))
    collar = K.revolve('spout', [(0, .0153), (.0222, .0153), (.0225, .0160), (.0225, .0585), (0, .0585)], chrome, 48)
    ball = K.revolve('socket', [(R*1.04*sin(pi*k/24), -R*1.04*cos(pi*k/24)) for k in range(25)], chrome, 48)
    ball.data.transform(K.Matrix.Translation(P))
    L = spout_len
    line = K.smooth([(0, .010, .028), (0, .030, .044), (0, .065, .073), (0, .100, .101), (0, .128, .121), (0, .150, .131),
                     (0, .170, .1355), (0, L-.004, .1365)], 5)
    pipe = K.sweep('pipe', line, [(.0098*c, .0080*q) for c, q in K.circle(1., 24)], chrome, (1, 0, 0))
    nose = K.move(K.revolve('nose',
                            [(0, -.0185), (.0085, -.0185), (.0105, -.0175), (.0112, -.0160), (.0116, -.002), (.0116, .005), (.0095, .0090), (0, .0100)],
                            chrome, 32), (0, L-.0105, .1370))
    parts.append(K.cut(K.join(K.join(collar, pipe), nose), ball))
    # The lever, drawn shut around the middle of its ball; +x here points where the lever points.
    cap = K.revolve('lever', [(R*sin(pi*k/24), -R*cos(pi*k/24)) for k in range(25)], chrome, 48)
    rows = [(0, .0010, .0231, .0231, 90), (.0004, .012, .0231, .0231, 90), (.0025, .024, .0226, .0215, 84),
            (.0075, .036, .0215, .0180, 70), (.0190, .0480, .0205, .0120, 48), (.0330, .0580, .0195, .0076, 36),
            (.0500, .0685, .0175, .0052, 31),
            (.0680, .0780, .0145, .0046, 25), (.0800, .0825, .0120, .0046, 16), (.0880, .0842, .0085, .0040, 8), (.0920, .0846, .0040, .0022, 4)]
    loops = [[(x-t*q*sin(radians(up)), w*c, z+t*q*cos(radians(up))) for c, q in K.circle(1., 32)] for x, z, w, t, up in rows]
    # `up` is the lean of the section: 90 lies flat, 0 stands upright
    horn = K.loft('horn', loops, chrome)
    slot = K.extrude('slot', K.rounded_rect((.040, -.0085), (.0735, .0085), .0080, 6), .02, .12, chrome)
    lever = K.join(cap, K.cut(horn, slot))
    K.move(lever, rot=(0, 0, 195.5))
    lever.location = P
    # The room.
    X, Y = -2.3, right-1.0
    base = K.material('lab_floor', (.16, .16, .17), .7)
    parts += [K.box('floor', (X-.1, Y-.1, ground-.08), (b+.1, left+.1, ground), base),
              K.box('wall_back', (b+.0137, Y-.1, ground), (b+.1137, left+.1, h), wall),
              K.box('wall_side', (X, left+.0003, ground), (b+.0135, left+.1, h), wall),
              K.box('wall_front', (X-.1, Y-.1, ground), (X, left+.1, h), wall),
              K.box('wall_far', (X, Y-.1, ground), (b+.0135, Y, h), wall),
              K.box('ceiling', (X-.1, Y-.1, h), (b+.1137, left+.1, h+.08), K.material('lab_ceiling', (.86, .86, .85), .9))]
    parts += [K.box('apron', (front+.0222, right+.02, -.135), (front+.044, left-.004, -.0135), wood, .002, 1),
              K.box('panel_l', (front+.018, left-.030, ground+.0002), (b, left-.004, -.1355), wood, .002, 1),
              K.box('panel_m', (front+.018, y0-.16, ground+.0002), (b, y0-.135, -.1355), wood, .002, 1),
              K.box('panel_r', (front+.018, right+.02, ground+.0002), (b, right+.045, -.1355), wood, .002, 1)]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((-1.05, -.35, h-.04), (-.45, .25, h-.0005)),
            ((-1.05, -1.65, h-.04), (-.45, -1.05, h-.0005)), ((-2.0, -.95, h-.04), (-1.4, -.35, h-.0005))))]
    parts.append(lever)
    return parts, dict(spout=dict(joint='hinge', axis=[0., 0., 1.], limits=[-.3, 3.45], q0=0.),
                       lever=dict(joint='hinge', axis=[.0504, .3054, -.9509], limits=[0., 1.2], q0=0.))


def _gingham(path):
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    a, b = (x//32) % 2, (y//32) % 2
    return T._save(path, np.where(((a+b) == 2)[..., None], [.66, .07, .05], np.where(((a+b) == 1)[..., None], [.86, .42, .36], [.95, .92, .88])))


@K.model
def toy_kitchen_table(depth=.80, y0=-1.45, y1=1.05, ground=-.70, h=1.75):
    """White table (z = 0, near edge along y at x = 0) with things that stay where they are: a black roasting tray, a basket of cloth fruit, a pale blue toy oven, a grey plate, cups; the
    room with a grey curtain behind. The place (.35..60, -.20...20) is free."""
    white, black = K.material('white_table', (.90, .90, .86), .35), K.material('tray_black', (.035, .037, .045), .3)
    grey, leg = K.material('curtain_grey', (.40, .41, .41), .9), K.material('leg_dark', (.10, .10, .11), .5)
    parts = [K.box('table', (0, y0, -.030), (depth, y1, 0), white, .003, 2)]
    parts += [K.box(f'leg_{i}', (x-.02, y-.02, ground+.0002), (x+.02, y+.02, -.0302), leg) for i, (x, y) in enumerate(((.05, y0+.05), (.05, y1-.05), (depth-.05, y0+.05), (depth-.05, y1-.05)))]
    ring = lambda d, z, r=.030: [(x, y, z) for x, y in K.rounded_rect((.062+d, .062+d), (.206-d, .306-d), r-d*.5, 6)]
    parts.append(K.loft('tray', [ring(.014, .0003), ring(.004, .030), ring(-.004, .036), ring(-.004, .040), ring(.006, .040), ring(.010, .030), ring(.018, .0045)], black))
    cloth = K.material('gingham', rough=.85, image=_gingham(K.TEX/'gingham.png'))
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((.012+d, .345+d), (.196-d, .575-d), .012, 4)]
    b = K.loft('basket', [ring(.010, .0003), ring(0, .084), ring(.007, .084), ring(.016, .008)], cloth); K.box_uv(b, .11); parts.append(b)
    for i, (x, y, z, r, rgb) in enumerate(((.066, .410, .060, .040, (.80, .05, .05)), (.140, .400, .056, .038, (.90, .45, .05)), (.105, .470, .088, .042, (.92, .50, .08)), (.062, .520, .062, .035, (.86, .20, .18)), (.142, .505, .052, .033, (.25, .10, .38)))):
        c = K.material(f'fruit_{i}', rgb, .8)
        ball = K.revolve(f'fruit_{i}', [(r*sin(pi*k/20), -r*.93*cos(pi*k/20)) for k in range(21)], c, 32)
        parts.append(K.move(ball, (x, y, z)))
    blue, glass, steel = K.material('oven_blue', (.47, .68, .74), .4), K.material('oven_dark', (.05, .06, .07), .12), K.material('toy_steel', (.62, .63, .65), .3, .8)
    oven = [K.box('toy_oven', (-.085, 0, .008), (.085, .300, .185), blue, .012, 4), K.box('toy_oven_lid', (-.062, .020, .1852), (.062, .215, .194), steel, .004, 2), K.box('toy_oven_door', (-.0872, .022, .032), (-.0852, .205, .150), glass, .0008, 1)]
    oven += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.014, 0), (.013, .012), (0, .013)], glass, 24), (-.0852, .255, .055+.045*i), (0, -90, 0)) for i in range(3)]
    parts += [K.move(o, (.583, .625, 0), (0, 0, 56)) for o in oven]
    parts += [K.box('foot', (.33, .62, .0003), (.40, .69, .0075), glass)]
    slate, green = K.material('slate_plate', (.20, .24, .25), .5), K.material('cup_green', (.05, .42, .16), .35)
    parts.append(K.move(K.revolve('grey_plate', [(0, .0003), (.075, .0003), (.112, .018), (.110, .021), (.074, .005), (0, .005)], slate, 64), (.62, -.46, 0)))
    parts.append(K.move(K.revolve('cups', [(0, .0003), (.030, .0003), (.040, .095), (.037, .095), (.028, .006), (0, .006)], green, 40), (.44, -.36, 0)))
    X, Y0, Y1 = -1.8, y0-.9, y1+.9
    n = 180
    wave = [(depth+.32+.018*sin(2*pi*k/6)+.008*sin(2*pi*k/17), Y0+(Y1-Y0)*k/n) for k in range(n+1)]
    parts.append(K.extrude('curtain', wave[::-1]+[(depth+.40, Y0), (depth+.40, Y1)], ground+.01, h-.001, grey))
    dark = K.material('kitchen_floor', (.20, .20, .20), .7)
    wall = K.material('lab_wall_grey', (.55, .55, .55), .9)
    parts += [K.box('floor', (X-.1, Y0-.1, ground-.08), (depth+.5, Y1+.1, ground), dark), K.box('wall_l', (X, Y1+.0003, ground), (depth+.5, Y1+.1, h), wall), K.box('wall_r', (X, Y0-.1, ground), (depth+.5, Y0-.0003, h), wall),
              K.box('wall_front', (X-.1, Y0-.1, ground), (X-.0003, Y1+.1, h), wall), K.box('wall_rear', (depth+.4003, Y0, ground), (depth+.5, Y1, h), wall), K.box('ceiling', (X-.1, Y0-.1, h), (depth+.5, Y1+.1, h+.08), K.material('lab_ceiling', (.86, .86, .85), .9))]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    return parts+[K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((-.25, -.75, h-.04), (.35, -.15, h-.0005)), ((-.25, .35, h-.04), (.35, .95, h-.0005)), ((-1.3, -.2, h-.04), (-.7, .4, h-.0005))))]


@K.model
def toy_pot(r=.0585, height=.067, wall=.0045, handle=.127):
    """Small black toy saucepan with a flat grey handle towards +x and a little loop opposite."""
    black, grey = K.material('toy_pot_black', (.030, .030, .036), .22), K.material('toy_grey', (.50, .51, .54), .45)
    pot = K.revolve('toy_pot', [(0, 0), (r-.007, 0), (r-.003, .003), (r-.0005, height-.006), (r, height-.0015),
                                (r-.0008, height), (r-wall+.0004, height), (r-wall, height-.0015), (r-wall-.003, .006),
                                (r-wall-.007, .0032), (0, .0032)], black, 72)
    half = [(r-.0012, .0170), (r+.010, .0125), (r+.026, .0105), (r+.045, .0120), (handle-.012, .0140), (handle-.005, .0125),
            (handle-.001, .0080), (handle, .0030)]
    grip = K.extrude('grip', [(x, -w) for x, w in half]+[(x, w) for x, w in half[::-1]], height-.0135, height-.0075, grey, .0012, 2)
    K.cut(grip, K.move(K.extrude('eye', K.circle(.0032, 16), height-.05, height+.05, grey), (r+.059, 0, 0)))
    K.join(pot, grip)
    loop = K.sweep('loop', K.smooth([(-r+.0012, -.018, height-.010), (-r-.008, -.015, height-.010),
            (-r-.013, 0, height-.010), (-r-.008, .015, height-.010),
            (-r+.0012, .018, height-.010)], 5), K.rounded_rect((-.0022, -.0022), (.0022, .0022), .0008, 2), grey, (0, 0, 1))
    return [K.join(pot, loop)]


@K.model
def toy_pan(r=.0590, height=.021, wall=.0022, handle=.150):
    """Small teal toy frying pan with sloping sides and a grey handle towards +x."""
    teal, grey = K.material('toy_teal', (.02, .34, .42), .22), K.material('toy_grey', (.50, .51, .54), .45)
    pan = K.revolve('toy_pan', [(0, 0), (r-.013, 0), (r-.008, .0018), (r-.004, .0070), (r-.0006, height-.003),
                                (r, height-.0008), (r-.0008, height), (r-wall+.0004, height), (r-wall, height-.0008),
                                (r-wall-.0045, .0070), (r-wall-.0085, .0040), (r-wall-.014, .0026), (0, .0026)], teal, 72)
    rows = [(r-.0021, height-.0062, .0080, .0034), (r+.012, height-.0055, .0070, .0042),
            (r+.035, height-.0040, .0085, .0046), (r+.065, height-.0045, .0095, .0046),
            (handle-.012, height-.0060, .0090, .0044), (handle-.003, height-.0070, .0060, .0034),
            (handle, height-.0075, .0025, .0018)]
    grip = K.loft('grip', [[(x, w*c, z+t*s) for c, s in K.circle(1., 24)] for x, z, w, t in rows], grey)
    return [K.join(pan, grip)]


@K.model
def toy_lid(r=.0560, top=.0215):
    """Smoky lid of the toy pots, nearly flat, with a grey strap over it along x as a handle; z = 0 is its rim's underside."""
    smoke, grey = K.material('toy_smoke', (.075, .085, .095), .08), K.material('toy_grey', (.50, .51, .54), .45)
    dot = K.material('toy_pot_black', (.030, .030, .036), .22)
    lid = K.revolve('toy_lid', [(0, .0060), (.025, .0054), (.045, .0026), (r-.0035, 0), (r-.0008, 0), (r, .0010),
                                (r-.0006, .0026), (.045, .0054), (.025, .0082), (0, .0088)], smoke, 72)
    n, half = 14, .0310
    outer = [(half*(1-2*k/n), .0068+(top-.0068)*(1-abs(1-2*k/n)**2.6)) for k in range(n+1)]
    loops = []
    for i, (x, z) in enumerate(outer):
        a, b = outer[max(0, i-1)], outer[min(n, i+1)]
        tx, tz = b[0]-a[0], b[1]-a[1]
        s = (tx*tx+tz*tz)**.5
        nx, nz = tz/s, -tx/s                             # outward: up in the middle
        w, t = .0069+.0024*(x/half)**2, .0030
        z = max(z, .0054)
        loops.append([(x, -w, z), (x, w, z), (x-nx*t, w, z-nz*t), (x-nx*t, -w, z-nz*t)])
    strap = K.bevel(K.loft('strap', loops, grey), .0006, 2)
    K.join(lid, strap)
    return [K.paint(lid, dot, lambda c, m: abs(c.x-.004) < .0022 and abs(c.y) < .0022 and c.z > top-.002)]


# Where the T-shirt lies and its white print, in the robot's frame (metres), read off the camera pictures on the plane of the cloth.
_SHIRT = [(.384, -.174), (.655, -.179), (.650, -.255), (.698, -.306), (.840, -.232), (.905, -.110), (.945, -.040),
          (.957, .060), (.955, .138), (.857, .189), (.786, .227), (.652, .245), (.528, .302), (.455, .318), (.422, .180),
          (.397, .030), (.375, -.100)]
_PRINT = [[(.585, .010), (.572, -.030), (.575, -.050), (.589, -.065), (.614, -.072), (.643, -.068), (.662, -.053),
           (.667, -.036), (.669, -.021), (.658, -.014), (.648, -.039), (.631, -.045), (.605, -.041), (.594, -.035),
           (.584, -.018), (.605, .010)],
          [(.666, -.035), (.692, -.022), (.725, -.010), (.718, -.021), (.688, -.039), (.697, -.054), (.714, -.075),
           (.738, -.067), (.744, -.073), (.708, -.095), (.687, -.064)], [(.724, -.015), (.738, -.009), (.765, -.029),
           (.762, -.038), (.743, -.028)],
          [(.748, .001), (.758, .013), (.770, .006), (.777, .018), (.792, .016), (.779, -.024)],
          [(.778, .030), (.783, .041), (.773, .043), (.777, .076), (.804, .071), (.795, .031)],
          [(.700, .169), (.701, .143), (.643, .131), (.618, .142), (.605, .121), (.598, .125), (.602, .190), (.617, .185),
           (.616, .170), (.657, .156), (.687, .167)],
          [(.614, .106), (.609, .064), (.593, .064), (.588, .097), (.605, .110)], [(.808, .096), (.800, .087), (.734, .130), (.741, .134)]]


def _shirt(path, lo, hi):
    from PIL import Image, ImageDraw
    n = 1536
    y, x = np.mgrid[0:n, 0:n]
    fold = T._noise(n, n, (9, 14), 3)
    im = T._mix([.125, .160, .275], [.195, .240, .375], np.clip(.75*fold+.25*T._noise(n, n, (60, 50), 4), 0, 1))
    mask = Image.new('L', (n, n), 0)
    d = ImageDraw.Draw(mask)
    for p in _PRINT:
        d.polygon([(n*(a-lo[0])/(hi[0]-lo[0]), n*(1-(b-lo[1])/(hi[1]-lo[1]))) for a, b in p], fill=255)
    return T._save(path, np.where((np.array(mask) > 127)[..., None], [.88, .88, .85], im))


@K.model
def tshirt_table(juice=False, ground=-.75, h=1.95):
    """Grey office table (its top is z = 0) with a blue T-shirt spread on it as a flat, stiff sheet of 1.5 mm; a bowl of balls on a plate, a white box, markers and a tray of plastic forks
    around it stay where they are. x, y are the robot's. The cloth's folds are only painted."""
    top, dark = K.material('table_grey', (.56, .56, .55), .4), K.material('office_carpet', (.10, .10, .11), .9)
    leg = K.material('leg_grey', (.35, .35, .36), .4, .6)
    a = radians(-10.)
    at = lambda u, v: (.244+u*cos(a)-v*sin(a), -.816+u*sin(a)+v*cos(a))
    parts = [K.extrude('table', [at(0, 0), at(.80, 0), at(.80, 1.57), at(0, 1.57)], -.028, 0, top, .002, 2)]
    parts += [K.extrude(f'leg_{i}', [at(u-.025, v-.025), at(u+.025, v-.025), at(u+.025, v+.025), at(u-.025, v+.025)],
                        ground+.0002, -.0282,
                        leg) for i, (u, v) in enumerate(((.08, .08), (.72, .08), (.72, 1.49), (.08, 1.49)))]
    lo, hi = (.35, -.33), (1.0, .32)
    cloth = K.extrude('tshirt', _SHIRT, .0001, .0015, K.material('tshirt', rough=.95, image=_shirt(K.TEX/'tshirt.jpg', lo, hi)))
    parts.append(K.fit_uv(cloth, lo, hi))
    white, beige = K.material('bowl_white', (.88, .87, .84), .25), K.material('tray_beige', (.80, .74, .56), .5)
    black = K.material('fork_black', (.02, .02, .022), .35)
    B = (.955, .320)
    parts.append(K.move(K.revolve('plate', [(0, .0002), (.070, .0002), (.118, .016), (.117, .0185), (.070, .005), (0, .005)], white, 64), (*B, 0)))
    parts.append(K.move(K.revolve('bowl',
                                  [(0, .0055), (.042, .0055), (.075, .035), (.094, .078), (.0915, .078), (.071, .036), (.040, .0095), (0, .0095)],
                                  white, 64), (*B, 0)))
    for i, (x, y, z, rgb) in enumerate(((-.020, -.012, .0335, (.02, .62, .42)), (.026, -.006, .036, (.85, .80, .04)), (.002, .027, .036, (.55, .10, .38)))):
        parts.append(K.move(K.revolve(f'ball_{i}', [(.0195*sin(pi*k/20), -.0195*cos(pi*k/20)) for k in range(21)], K.material(f'ball_{i}', rgb, .5), 32),
                            (B[0]+x, B[1]+y, z)))
    parts.append(K.move(K.box('box', (-.055, -.045, .0002), (.055, .045, .060), K.material('box_white', (.82, .82, .82), .6), .001, 1),
                        (.880, .490, 0), (0, 0, 35)))
    for i, (x, y, yaw, rgb) in enumerate(((.783, .400, 38, (.01, .25, .12)), (.634, .388, 88, (.72, .06, .03)), (.690, .505, 70, (.10, .07, .40)))):
        pen, cap = K.material(f'marker_{i}', (.85, .85, .84), .35), K.material(f'marker_cap_{i}', rgb, .35)
        one = K.revolve(f'marker_{i}', [(0, -.068), (.0088, -.068), (.0090, .066), (0, .068)], pen, 24)
        K.paint(one, cap, lambda c, m: c.z > .022 or c.z < -.055)
        parts.append(K.move(one, (x, y, .0094), (0, 90, yaw)))
    ring = lambda d, z, r=.022: [(x, y, z) for x, y in K.rounded_rect((-.078+d, -.120+d), (.078-d, .120-d), r-.4*d, 6)]
    tray = K.loft('fork_tray', [ring(.012, .0002), ring(.002, .036), ring(0, .040), ring(.005, .040), ring(.014, .003)], beige)
    parts.append(K.move(tray, (.555, -.470, 0), (0, 0, 72)))
    for i, (x, y, yaw) in enumerate(((-.030, -.02, 8), (-.012, .01, -4), (.006, -.01, 5))):
        parts.append(K.move(K.move(K.box(f'fork_{i}', (-.006, -.075, 0), (.006, .075, .006), black if i < 2 else white, .002, 2),
                                   (x, y, .008+.0075*i), (0, 0, yaw)), (.555, -.470, 0), (0, 0, 72)))
    if juice:
        parts.append(K.move(K.box('juice', (-.024, -.019, .0002), (.024, .019, .105), K.material('juice_red', (.66, .08, .03), .45), .002, 2),
                            (.525, .365, 0), (0, 0, 20)))
    # The room: pale cupboards beyond the table and to its left, a dark end with things on another table.
    wall, cup = K.material('office_wall', (.42, .42, .42), .9), K.material('cupboard', (.60, .59, .56), .6)
    x0, x1, y0, y1 = -2.0, 2.0, -2.9, 2.6
    parts += [K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), dark),
              K.box('wall_l', (x0, y1, ground), (x1, y1+.1, h), wall),
              K.box('wall_r', (x0, y0-.1, ground), (x1, y0, h), K.material('office_dark', (.09, .09, .10), .8)),
              K.box('wall_front', (x0-.1, y0-.1, ground), (x0-.0003, y1+.1, h), wall),
              K.box('wall_rear', (x1+.0003, y0-.1, ground), (x1+.1, y1+.1, h), wall),
              K.box('ceiling', (x0-.1, y0-.1, h+.0003), (x1+.1, y1+.1, h+.08), K.material('lab_ceiling', (.86, .86, .85), .9))]
    parts += [K.box(f'cupboard_{i}', (1.55, -1.9+.62*i, ground+.0003), (x1-.0003, -1.905+.62*(i+1), 1.35), cup, .003, 1) for i in range(5)]
    blue = K.material('chair_blue', (.10, .20, .42), .85)
    parts += [K.box('chair_a', (1.17, -.62, -.15), (1.22, -.22, .16), blue, .02, 3), K.box('chair_b', (1.25, .35, -.15), (1.30, .75, .16), blue, .02, 3)]
    parts += [K.box('bench', (-.3, -2.2, -.05), (1.3, -1.65, 0), leg, .003, 1),
              K.box('bench_things', (.1, -2.1, .0003), (.7, -1.75, .06), K.material('cardboard_plain', (.42, .31, .20), .8), .003, 1)]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    return parts+[K.box(f'lamp_{i}', p, q, lamp) for i, (p, q) in enumerate((((.1, -.6, h-.04), (.7, 0, h-.0005)),
            ((.1, .7, h-.04), (.7, 1.3, h-.0005)), ((-1.3, -.2, h-.04), (-.7, .4, h-.0005))))]


def _bamboo(path):
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    strip = np.random.default_rng(7).random(24)[(x*24//n)]
    grain = T._noise(n, n, (16, 220), 5)
    return T._save(path, T._mix([.60, .38, .14], [.80, .56, .25], np.clip(.55*strip+.45*grain, 0, 1)))


@K.model
def peg_stand(r=.0810, disc=.008, height=.337, pole=.0125, peg=.0044,
              pairs=((.3086, -25.2, 15.6, .0877, 12.6, .0696), (.2148, -119.7, 21., .0973, 15.3, .0915), (.1280, 152.8, 17., .0939, 15.9, .0872))):
    """Mug tree of bamboo: a round foot, a pole, three pairs of pegs that rise outwards. pairs: (height at the pole's axis, azimuth, rise, length from the axis; rise and length of the peg opposite)."""
    wood = K.material('bamboo', rough=.42, image=_bamboo(K.TEX/'bamboo.jpg'))
    foot = K.box_uv(K.revolve('peg_stand', [(0, 0), (r-.002, 0), (r, .002), (r, disc-.0025), (r-.0025, disc), (0, disc)], wood, 96), .16)
    post = K.box_uv(K.revolve('post',
                              [(0, disc-.003), (pole+.0006, disc-.003), (pole, height*.5), (pole-.0004, height-.002), (pole-.002, height), (0, height)],
                              wood, 12), .16)
    K.join(foot, post)
    for i, (z, az, up1, l1, up2, l2) in enumerate(pairs):
        for j, (a, up, length) in enumerate(((az, up1, l1), (az+180, up2, l2))):
            d = np.array([cos(radians(a))*cos(radians(up)), sin(radians(a))*cos(radians(up)), sin(radians(up))])
            path = [tuple(np.array([0, 0, z])+d*length*u) for u in (.03, .3, .6, .9, 1.)]
            K.join(foot, K.box_uv(K.sweep(f'peg_{i}{j}', path, K.circle(peg, 20), wood, (-sin(radians(a)), cos(radians(a)), 0)), .16))
    return [foot]


@K.model
def towel_clip(thick=.0260):
    """Big blue towel clip, shut: a drop-shaped loop, two handles spread like a V. Lies on its side: x from the loop's tip (0) over the pin (.067) to the handles. Its jaws are one piece here
    (nothing opens it), its wire spring is left out."""
    blue, pin = K.material('clip_blue', (.02, .42, .56), .35), K.material('clip_pin', (.05, .20, .26), .4)
    half = [(0, 0), (.0008, .0035), (.004, .0085), (.010, .0140), (.018, .0182), (.028, .0198), (.038, .0188),
            (.048, .0158), (.056, .0125), (.062, .0108), (.067, .0112)]
    leg = [(.074, .0150), (.095, .0282), (.1205, .0445), (.1238, .0425), (.1246, .0385), (.099, .0208), (.082, .0082), (.077, .0036)]
    up = K.smooth(half, 3)+leg
    ring = up+[(.0755, 0)]+[(x, -y) for x, y in up[:0:-1]]
    clip = K.extrude('towel_clip', ring[::-1], 0, thick, blue, .0006, 2)
    eye = [(.0066, 0), (.0080, .0040), (.0130, .0090), (.0200, .0122), (.0280, .0130), (.0370, .0118), (.0460, .0080), (.0560, 0)]
    eye = K.smooth(eye, 3)
    eye = eye+[(x, -y) for x, y in eye[-2:0:-1]]
    K.cut(clip, K.extrude('eye', eye[::-1], -.01, thick+.01, blue))
    for s in (1, -1):
        for z in (.0085, .0175):
            K.cut(clip, K.move(K.box('slot', (-.011, -.03, -.0018), (.011, .03, .0018), blue, .0012, 2), (.098, s*.0255, z), (0, 0, s*33)))
    return [clip]


def _birch(path):
    n = 1024
    grain, flame = T._noise(n, n, (6, 160), 11), T._noise(n, n, (5, 26), 12)
    return T._save(path, T._mix([.70, .57, .38], [.86, .75, .56], np.clip(.55*flame+.45*grain, 0, 1)))


def _zigzag(path):
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    a = (x*12//n) % 2
    s = np.where(a == 0, (x+y) % 128, (x-y) % 128)
    return T._save(path, np.where((s < 58)[..., None], [.16, .19, .42], [.90, .89, .86]))


def _bookcover(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (820, 1024), (38, 44, 104))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 820, 78], fill=(222, 200, 30))
    d.polygon([(0, 960), (820, 700), (820, 830), (0, 1024)], fill=(214, 74, 32))
    d.rectangle([90, 700, 210, 770], fill=(120, 128, 140))
    for y, w, h in ((170, 470, 34), (240, 560, 34), (330, 320, 12), (400, 260, 12), (470, 200, 9)):       # lines of lettering, not to be read
        x = 70
        while x < 70+w:
            d.rectangle([x, y, x+h*.7, y+h], fill=(228, 228, 232))
            x += h*1.05
    im.save(path)
    return path


_TOY = dict(red=(.74, .055, .015), yellow=(.86, .76, .015), blue=(.012, .10, .42), green=(.0, .23, .10), dark=(.015, .13, .085), black=(.018, .019, .022))


def _toy(rgb):
    return K.material(f'toy_{rgb}', _TOY[rgb], .5)


def _ply():
    return K.material('birch', rough=.55, image=_birch(K.TEX/'birch.jpg'))


def _spray(n, cap=True):
    """Slim bottle of green liquid with a blue collar and a clear pump, a clear cap over it."""
    green, label = K.material('spray_green', (.20, .27, .10), .25), K.material('spray_label', (.55, .60, .58), .5)
    blue, clear = K.material('spray_blue', (.035, .030, .38), .35), K.material('spray_clear', (.80, .81, .82), .2)
    body = K.revolve(n, [(0, .0003), (.0195, .0003), (.0215, .003), (.0215, .108), (.0190, .114), (0, .114)], green, 48)
    K.paint(body, label, lambda c, m: .030 < c.z < .100)
    return [body, K.revolve(n+'c', [(0, .1142), (.0225, .1142), (.0225, .1240), (.0160, .1275), (0, .1275)], blue, 40),
            K.revolve(n+'p', [(0, .1277), (.0125, .1277), (.0120, .1660), (.0105, .1680), (0, .1680)], clear, 32)]


def _items(items):
    """Small things around the place of work, each (kind, x, y, yaw, more...), standing on z = 0. Boxes and shapes that touch nothing the hand moves."""
    from models import office  # noqa: F401
    out = []
    for i, (kind, x, y, yaw, *more) in enumerate(items):
        n = f'{kind}_{i}'
        if kind == 'block':
            size, rgb = more
            p = [K.box(n, (-size[0]/2, -size[1]/2, .0003), (size[0]/2, size[1]/2, size[2]), _toy(rgb), .001, 1)]
        elif kind == 'wedge':
            p = [K.extrude(n, [(0, -.018), (.062, 0), (0, .018)], .0003, .030, _toy('yellow'), .0008, 1)]
        elif kind == 'arch':
            p = [K.extrude(n,
                           [(-.031, 0), (-.031, -.030), (.031, -.030), (.031, 0)]+[(.018*cos(radians(t)), -.018*sin(radians(t))) for t in range(0, 181, 12)],
                           .0003, .030, _toy('yellow'))]
        elif kind == 'octagon':
            p = [K.revolve(n, [(0, .0003), (.018, .0003), (.0186, .001), (.0186, .0555), (.018, .056), (0, .056)], _toy('dark'), 8)]
        elif kind == 'cross':
            p = [K.extrude(n,
                           [((.0125+.0072*cos(4*a))*cos(a), (.0125+.0072*cos(4*a))*sin(a)) for a in (2*pi*k/72 for k in range(72))],
                           .0003, .055, _toy('blue'), .0006, 1)]
        elif kind == 'ball':
            p = [K.revolve(n, [(0, .0003), (.016, .0003), (.024, .012), (.027, .024), (.024, .038), (.015, .050), (0, .052)], _toy('black'), 10)]
        elif kind == 'plate':
            zig, food = K.material('paper_zigzag', rough=.7, image=_zigzag(K.TEX/'zigzag.png')), K.material('toy_steak', (.16, .035, .012), .6)
            rim = K.revolve(n, [(0, .0003), (.044, .0003), (.066, .020), (.0655, .0212), (.0435, .002), (0, .002)], zig, 64)
            uv = rim.data.uv_layers.active.data
            for f in rim.data.polygons:
                for li in f.loop_indices:
                    uv[li].uv = uv[li].uv[0]*4, uv[li].uv[1]
            p = [rim, K.move(K.extrude(n+'s', K.oval(0, 0, .024, .034, .030, 2.4, 40), 0, .012, food, .003, 2), (-.010, .006, .0145), (0, 14, 0)),
                 K.move(K.revolve(n+'g', [(0, -.026), (.0125, -.026), (.0125, .026), (0, .026)], _toy('green'), 32), (.026, -.010, .0300), (90, 0, 12))]
        elif kind == 'kcup':
            p = [K.revolve(n, [(0, .0003), (.0175, .0003), (.0215, .040), (.0245, .0405), (.0245, .0425), (0, .0425)],
                           K.material('cup_plain', (.80, .79, .77), .5), 40)]
            K.paint(p[0], K.material('cup_lid', (.42, .30, .24), .4), lambda c, m: c.z > .0420 and np.hypot(c.x, c.y) < .022)
        elif kind == 'tray':                             # open birch box with toys in it
            a, h, w = .064, .050, .0055
            ring = lambda d, z: [(u, v, z) for u, v in ((-a+d, -a+d), (a-d, -a+d), (a-d, a-d), (-a+d, a-d))]
            p = [K.box_uv(K.loft(n, [ring(0, .0003), ring(0, h), ring(w, h), ring(w, .0058)], _ply()), .2)]
            p += [K.box(n+'a', (-.050, -.050, .0062), (-.012, .010, .036), _toy('red'), .002, 1),
                  K.box(n+'b', (-.052, -.040, .0364), (-.016, .024, .055), _toy('yellow'), .001, 1),
                  K.box(n+'c', (.010, -.052, .0062), (.050, .004, .034), _toy('blue'), .002, 1),
                  K.move(K.revolve(n+'d', [(0, .0), (.026, .001), (.031, .010), (.027, .020), (.014, .026), (0, .027)],
                                   K.material('toy_bun', (.78, .32, .03), .5), 40), (.018, .026, .020)), K.box(n+'e', (.000,
                                   .008, .0062), (.036, .044, .0195), _toy('red'), .002, 1)]
        elif kind == 'tissue':
            p = [K.box(n, (-.056, -.056, .0003), (.056, .056, .125), K.material('tissue_grey', (.36, .355, .34), .55), .0015, 1),
                 K.extrude(n+'o', K.oval(0, 0, .036, .036, .036, 2, 40), .1252, .1262, K.material('tissue_foil', (.62, .62, .62), .2, .8))]
        elif kind == 'carton':
            p = [K.move(K.box(n, (-.075, -.135, .0), (.075, .135, .055), K.material('carton_brown', (.40, .27, .15), .75), .003, 1), (0, 0, .0003))]
            p.append(K.box(n+'l', (-.045, .020, .0555), (.035, .095, .0558), K.material('label_white', (.78, .77, .74), .6)))
        elif kind == 'book':                             # long side along y, spine towards +x or -x as told; top edge (the yellow band) at +y
            size = more[0] if more else (.205, .255, .044)
            a, b, h = size[0]/2, size[1]/2, size[2]
            pages, cover = K.material('book_pages', (.72, .67, .54), .8), K.material('ai_cover', rough=.3, image=_bookcover(K.TEX/'ai_cover.png'))
            top = K.fit_uv(K.box(n+'t', (-a, -b, h-.0012), (a, b, h), cover), (-a, -b), (a, b))
            p = [K.box(n, (-a+.002, -b+.002, .0015), (a-.002, b-.002, h-.0014), pages, .001, 1), top,
                 K.box(n+'u', (-a, -b, .0003), (a, b, .0013), _toy('blue')),
                 K.box(n+'s', (-a-.0016, -b, .0003), (-a-.0002, b, h), K.material('book_spine', (.022, .026, .14), .3))]
        elif kind == 'remote':
            w, l, t = .052, .205, .020
            shell, face = K.material('remote_black', (.03, .03, .032), .4), K.material('remote_silver', (.55, .56, .57), .4)
            keys = K.material('remote_key', (.035, .035, .04), .5)
            p = [K.extrude(n, K.rounded_rect((-w/2, -l/2), (w/2, l/2), .012, 6), .0003, t, shell, .002, 2),
                 K.extrude(n+'f', K.rounded_rect((-w/2+.003, -l/2+.003), (w/2-.003, l/2-.003), .010, 6), t+.0002, t+.0008, face)]
            for r_ in range(11):
                for c in range(4):
                    v = l*.42-r_*l*.076
                    if 5 <= r_ <= 7:
                        continue
                    p.append(K.box(f'{n}k{r_}{c}', ((c-1.5)*.0112-.004, v-.0042, t+.0010), ((c-1.5)*.0112+.004, v+.0042, t+.0022), keys, .0004, 1))
            p.append(K.extrude(n+'r', K.circle(.0155, 32), t+.0010, t+.0026, keys, .0005, 1))
            p[-1].data.transform(K.Matrix.Translation((0, l*(.42-6*.076), 0)))
        elif kind == 'flask':
            p = [K.revolve(n,
                           [(0, .0003), (.034, .0003), (.036, .003), (.036, .165), (.024, .185), (.024, .195), (.027, .197), (.027, .232), (0, .235)],
                           K.material('flask_tan', (.72, .50, .24), .5), 48)]
        elif kind == 'slab':                             # any plain box: size, colour, roughness
            size, rgb, *low = more
            z = low[0] if low else 0
            p = [K.box(n, (-size[0]/2, -size[1]/2, z+.0003), (size[0]/2, size[1]/2, z+size[2]),
                       K.material('slab_%02d%02d%02d' % tuple(int(99*c) for c in rgb), rgb, .5), .002, 1)]
        elif kind == 'openbook':                         # its cover turned over to -x, lying on something 35 mm high
            pages, sheet = K.material('book_pages', (.72, .67, .54), .8), K.material('book_paper', (.84, .83, .79), .7)
            p = [K.box(n, (-.093, -.120, .0003), (.093, .120, .0425), pages, .001, 1),
                 K.box(n+'p', (-.092, -.110, .0427), (.060, .115, .0434), sheet),
                 K.box(n+'l', (-.278, -.119, .0390), (-.095, .119, .0425), pages, .0008, 1)]
        elif kind == 'spray':
            p = _spray(n)
        else:
            raise ValueError(kind)
        out += [K.move(o, (x, y, 0), (0, 0, yaw)) for o in p]
    return out


@K.model
def oval_table_room(things=(), end=1, ground=-.74, h=1.9, edge=None):
    """White office table whose rounded end is on the robot's right (end=1) or left (-1), in a meeting room: brown wooden wall with a screen at the other end, a white wall behind the rounded end,
    windows opposite the robot. x, y are the robot's, z = 0 the table's top. `things` stay where they are (see _items).
    edge: the table's outline as measured, from the long side at the robot round the end to the long side opposite (end=1)."""
    white, dark = K.material('table_white', (.86, .86, .85), .28), K.material('carpet_dark', (.022, .022, .024), .95)
    leg = K.material('leg_dark', (.10, .10, .11), .5)
    s = end
    half = edge or [(.345, 2.3), (.340, 1.2), (.330, .30), (.325, -.20), (.335, -.42), (.400, -.60), (.540, -.72),
                    (.750, -.80), (1.000, -.79), (1.270, -.71), (1.490, -.52), (1.640, -.22), (1.700, .20), (1.715, 1.2),
                    (1.715, 2.3)]
    line = [half[0]]+K.smooth([(x, y, 0) for x, y in half[1:-1]], 5)+[half[-1]]
    ring = [((p[0], s*p[1]) if isinstance(p, tuple) and len(p) == 2 else (p[0], s*p[1])) for p in line]
    parts = [K.extrude('table', ring if s > 0 else ring[::-1], -.030, 0, white, .004, 2)]
    parts += [K.box(f'pillar_{i}', (.85, min(s*a, s*b), ground+.0002), (1.20, max(s*a, s*b), -.0302), leg, .01,
                    2) for i, (a, b) in enumerate(((-.05, .15), (1.5, 1.7)))]
    parts += _items(things)
    wood = K.material('wall_wood', rough=.5, image=_bamboo(K.TEX/'bamboo.jpg'), rgb=(.3, .3, .3))
    wall, glass = K.material('room_white', (.74, .73, .71), .9), K.material('window_sky', (.70, .80, .92), .5, emit=1.6)
    brown = K.material('wall_brown', (.17, .085, .040), .5)
    X0, X1, Y0, Y1 = -1.5, 2.7, -1.75, 3.0
    y = lambda a, b: (min(s*a, s*b), max(s*a, s*b))
    def wallbox(n, x0, x1, a, b, z0, z1, m, *r):
        lo, hi = y(a, b)
        return K.box(n, (x0, lo, z0), (x1, hi, z1), m, *r)
    parts += [wallbox('floor', X0-.1, X1+.1, Y0-.1, Y1+.1, ground-.08, ground, dark),
              wallbox('wall_end', X0, X1, Y0-.1, Y0, ground, h, wall),
              wallbox('wall_wood', X0, X1, Y1, Y1+.1, ground, h, brown),
              wallbox('wall_front', X0-.1, X0-.0003, Y0-.1, Y1+.1, ground, h, wall),
              wallbox('wall_rear', X1+.0003, X1+.1, Y0-.1, Y1+.1, ground, h, wall),
              wallbox('ceiling', X0-.1, X1+.1, Y0-.1, Y1+.1, h+.0003, h+.08, K.material('lab_ceiling', (.86, .86, .85), .9))]
    parts += [wallbox('window_a', X1-.02, X1-.0003, -.45, .95, -.45, 1.55, glass),
              wallbox('window_b', X1-.02, X1-.0003, 1.35, 2.6, -.45, 1.55, glass),
              wallbox('window_c', X1-.02, X1-.0003, -1.55, -1.10, -.45, 1.55, glass),
              wallbox('screen', .7, 2.2, Y1-.05, Y1-.0003, -.05, .80, K.material('screen_black', (.012, .013, .016), .2), .004, 1),
              wallbox('screen_bar', .75, 2.15, Y1-.0525, Y1-.0505, .52, .70, K.material('screen_blue', (.10, .22, .62), .4, emit=.8))]
    grey = K.material('chair_mesh', (.25, .26, .25), .85)
    parts += [wallbox('chair_a', 2.02, 2.07, .10, .55, -.25, .22, grey, .02, 3),
              wallbox('chair_b', 2.02, 2.07, 1.0, 1.45, -.25, .22, grey, .02, 3),
              wallbox('red_case', 2.1, 2.4, -1.65, -1.25, ground+.0003, -.20, K.material('case_red', (.42, .02, .03), .5), .01, 2)]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    return parts+[wallbox(f'lamp_{i}', a, b, c, d, h-.04, h-.0005,
                          lamp) for i, (a, b, c, d) in enumerate(((.6, 1.2, -.7, -.1), (.6, 1.2, .8, 1.4), (-.9, -.3, .1, .7)))]


@K.model
def sorter_box(size=.139, wall=.0065, deep=.008, hole=.0345, at=(-.030, .0215), lid=True, out=0.):
    """Shape-sorting box of birch plywood: a cube, open inside, whose lid slides in from the -y side and lies `deep` below the other three edges. In the lid a square hole (its middle `at`),
    a clover and a triangle; other shapes in the -x and -y sides. Nothing is inside. out: how far the lid is pulled out to -y."""
    ply, a = _ply(), size/2
    c = K.box('sorter', (-a, -a, 0), (a, a, size), ply, .0012, 2)
    K.cut(c, K.box('room', (-a+wall, -a+wall, wall), (a-wall, a-wall, size+.1), ply))
    K.cut(c, K.box('mouth', (-a+wall-.0025, -a-.1, size-deep-.0065), (a-wall+.0025, -a+wall+.02, size+.1), ply))
    top = K.box('lid', (-a+wall-.0022, -a, size-deep-.0060), (a-wall+.0022, a-wall-.0004, size-deep), ply, .0006, 1)
    K.join(c, K.box('ledge', (-a+wall-.002, -a+.0015, size-deep-.0095), (a-wall+.002, -a+.0050, size-deep-.0050), ply))
    q = hole/2
    K.cut(top, K.extrude('square', K.rounded_rect((at[0]-q, at[1]-q), (at[0]+q, at[1]+q), .0022, 4), size-.05, size+.1, ply))
    K.cut(top, K.extrude('clover',
                         [(.027+(.0158+.0036*cos(4*t+pi))*cos(t), .021+(.0158+.0036*cos(4*t+pi))*sin(t)) for t in (2*pi*k/72 for k in range(72))],
                         size-.05, size+.1, ply))
    K.cut(top, K.extrude('triangle', [(-.027, -.013), (-.006, -.049), (.015, -.013)], size-.05, size+.1, ply))
    if out:
        K.move(top, (0, -out, 0))
    side = lambda n, shape, u, v: K.cut(c, K.move(K.extrude(n, shape, -.01, .01, ply), (-a, u, v), (90, 0, -90)))
    side('tri', [(-.018, -.012), (.018, -.012), (0, .018)], .030, .095)
    side('oval', K.oval(0, 0, .024, .013, .013, 2, 32), -.030, .095)
    side('diamond', [(0, -.021), (.017, 0), (0, .021), (-.017, 0)], .004, .045)
    front = lambda n, shape, u, v: K.cut(c, K.move(K.extrude(n, shape, -.01, .01, ply), (u, -a, v), (90, 0, 0)))
    front('five', K.circle(.017, 5), .030, .088)
    front('cross', K.circle(.015, 6), -.032, .078)
    front('tri2', [(-.016, -.014), (.016, -.014), (0, .016)], .004, .038)
    return [K.box_uv(c, .2), K.box_uv(top, .2)] if lid else [K.box_uv(c, .2)]


@K.model
def green_spray(r=.0236, body=.123, collar=.0258, top=.1915):
    """Slim bottle of green liquid, half full, with a pale label, a blue collar and a white pump head (which does not move here). Stands on z = 0."""
    green, label = K.material('spray_green', (.20, .27, .10), .25), K.material('spray_label', (.42, .47, .45), .5)
    blue, clear = K.material('spray_blue', (.035, .030, .38), .35), K.material('spray_pump', (.80, .81, .82), .3)
    b = K.revolve('spray_bottle',
                  [(0, .0015), (r-.007, .0015), (r-.005, 0), (r-.002, .0004), (r, .003), (r, .062), (r, body-.004), (r-.002, body), (0, body)],
                  green, 56)
    K.paint(b, label, lambda c, m: .062 < c.z < body-.003 and m.z < .5)
    K.join(b, K.revolve('collar',
                        [(0, body-.001), (collar-.001, body-.001), (collar, body), (collar, body+.013), (collar-.004, body+.0178), (0, body+.0180)],
                        blue, 48))
    z = body+.0175
    return [K.join(b, K.revolve('pump', [(0, z), (.0108, z), (.0108, z+.0105), (.0088, z+.0125), (.0078, z+.0135),
            (.0078, z+.0270), (.0068, z+.0280), (.0068, top-.002), (.0055, top), (0, top)], clear, 40))]


@K.model
def pump_cap(low=.0130, high=.0099, height=.0565, wall=.0013, see=0.):
    """Clear, slightly conical cap of a pump bottle, closed above, open below. Drawn milky, since the camera sees mostly its edges; or clear, see: how clear a wall is (.9)."""
    clear = K.material('cap_clear', (.95, .96, .97), .2, clear=see) if see else K.material('cap_milky', (.80, .83, .86), .12)
    k = height-.0025
    return [K.revolve('pump_cap', [(0, height-wall), (high-wall-.0010, height-wall), (high-wall, k-.002), (low-wall, 0), (low, 0), (high+.0004, k-.002), (high-.0006, height-.0004), (high-.0022, height), (0, height)], clear, 48)]


@K.model
def toy_bowl(r=.042, height=.028, foot=.020, wall=.0022, rgb=(.86, .82, .60)):
    """Small cream toy bowl."""
    q = [(foot, 0), (r*.72, height*.30), (r*.93, height*.68), (r, height)]
    cream = K.material('toy_cream', rgb, .4)
    return [K.revolve('toy_bowl', [(0, 0)]+q+[(r-wall, height)]+[(x-wall*1.05, z+wall*.5) for x, z in q[2:0:-1]]+[(foot-.002, wall), (0, wall)], cream, 64)]


def _tub(lo, hi, z0, z1, r, mat, n=8):
    """Solid between two rounded rectangles: half sizes lo at z0, hi at z1."""
    rows = [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), q, n)] for (a, b), z, q in ((lo, z0, r*.8), (hi, z1, r))]
    return K.loft('tub', rows, mat)


@K.model
def clear_box(size=(.336, .197), base=(.302, .165), height=.116, wall=.0024, rim=.0068, r=.028):
    """Storage box of clear plastic, open above, wider at the top, with a flat rim; toys lie in it (one piece with it). Its short front side looks to -x. The engine has no clear things: it is drawn milky."""
    clear = K.material('box_clear', (.70, .72, .72), .22)
    (a, b), (c, d) = (size[0]/2, size[1]/2), (base[0]/2, base[1]/2)
    lip = rim-wall
    box = _tub((c, d), (a-lip, b-lip), 0, height-.0002, r, clear)
    K.join(box, K.extrude('rim', K.rounded_rect((-a, -b), (a, b), r+lip, 8), height-.0045, height, clear))
    K.cut(box, _tub((c-wall, d-wall), (a-rim, b-rim), wall, height+.0002, r-wall, clear))
    parts, z = [box], wall-.0006
    toy = lambda n, rgb: K.material('boxtoy_'+n, rgb, .5)
    parts.append(K.move(K.revolve('burger',
                                  [(0, 0), (.032, 0), (.036, .004), (.037, .014), (.033, .026), (.024, .035), (.010, .0405), (0, .041)],
                                  toy('bun', (.72, .33, .055)), 48), (-.108, -.038, z)))
    parts.append(K.move(K.revolve('cup', [(0, 0), (.0135, 0), (.0165, .030), (.0150, .032), (0, .032)], toy('cup', (.78, .79, .78)), 40), (-.066, -.042, z)))
    for i, (n, rgb, x, y, l) in enumerate((('green', (.015, .27, .13), -.118, .022, .052),
            ('green', (.015, .27, .13), -.082, .000, .046), ('blue', (.02, .10, .42), -.095, .047, .046),
            ('teal', (.01, .13, .10), -.030, -.040, .046), ('red', (.55, .02, .02), .030, -.012, .050))):
        parts.append(K.move(K.revolve(f'stick_{i}',
                                      [(0, -l/2), (.0095, -l/2), (.0105, -l/2+.001), (.0105, l/2-.001), (.0095, l/2), (0, l/2)],
                                      toy(n, rgb), 32), (x, y, z+.0104), (0, 90, 0)))
    parts.append(K.move(K.box('brick', (-.019, -.0095, 0), (.019, .0095, .019), toy('yellow', (.70, .55, .02)), .001, 1), (-.064, .022, z)))
    parts.append(K.move(K.extrude('triangle', [(-.02, -.012), (.02, -.012), (0, .016)], 0, .016, toy('yellow', (.70, .55, .02))),
                        (-.030, .034, z), (0, 0, 60)))
    parts.append(K.move(K.box('navy', (-.030, -.022, 0), (.030, .022, .030), toy('navy', (.012, .018, .05)), .001, 1), (.030, .040, z)))
    for p in parts[1:]:
        K.join(box, p)
    return [box]


@K.model
def box_lid(size=(.334, .202), height=.017, edge=.0140, r=.024):
    """White lid of clear_box: a plate with a thick edge all around (in truth a groove and a ridge), a shallow raised field and a latch on its front edge (-x). z = 0 is the lower side of that edge."""
    white = K.material('lid_white', (.76, .78, .80), .4)
    a, b = size[0]/2, size[1]/2
    rr = lambda q, z0, z1, rad: K.extrude('p', K.rounded_rect((-a+q, -b+q), (a-q, b-q), rad, 10), z0, z1, white)
    lid = rr(0, 0, height-.0035, r)
    K.join(lid, rr(.0012, height-.0040, height-.0018, r-.0012))
    K.join(lid, rr(.0032, height-.0020, height-.0006, r-.0032))
    K.join(lid, rr(.0220, height-.0010, height, .010))
    K.cut(lid, rr(edge, -.01, height-.0045, r-edge))
    K.join(lid, K.box('latch', (-a-.0030, -.032, .0035), (-a+.006, .032, height-.0040), white, .0010, 2))
    return [lid]


@K.model
def wood_tray(size=.138, height=.050, wall=.0055):
    """Open birch box, empty."""
    a = size/2
    ring = lambda d, z: [(u, v, z) for u, v in ((-a+d, -a+d), (a-d, -a+d), (a-d, a-d), (-a+d, a-d))]
    t = K.box_uv(K.loft('tray', [ring(0, .0003), ring(0, height), ring(wall, height), ring(wall, .0058)], _ply()), .2)
    return [t]
