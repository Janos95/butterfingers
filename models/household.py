"""Household things: stacking bowls, a white desk in a brick corner, bottles, fire extinguishers. Objects stand on z = 0 with their axis at the origin."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image

from models import kit as K, textures as T
from models.room import GROUND, lamps


def old_brick(path, rows=18, pairs=3):
    """Wall of old bricks, one long and one short by turns. One image covers 1.056 m, 18 courses. Some bricks are burnt dark."""
    n, r = 2048, np.random.default_rng(8)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    fx = (x/n*pairs+np.array([.0, .53, .06, .47, .96, .56])[row % 6]) % pairs
    pair, f = fx.astype(int), fx % 1
    short = f > .667
    c = 2*pair+short
    tone, dark = r.random((rows, 2*pairs)), r.random((rows, 2*pairs))
    fine, soft, spots = T._noise(n, n, (150, 150), 3), T._noise(n, n, (14, 14), 5), T._noise(n, n, (44, 44), 2)
    w = n/pairs                                          # pixels per pair; one course is n/rows
    side = np.where(short, np.minimum(f-.667, 1-f), np.minimum(f, .667-f))*w
    fy = y/n*rows % 1
    edge = np.minimum(side, np.minimum(fy, 1-fy)*n/rows)+(fine-.5)*13+(soft-.5)*9
    t = np.clip(.75*tone[row, c]+.6*(soft-.35), 0, 1)
    b = T._mix([.46, .31, .21], [.72, .53, .36], t)
    b = T._mix(b, [.55, .47, .38], np.clip((tone[(row+5) % rows, c]-.72)*3, 0, .8))
    burnt = np.clip((spots-.64)*9, 0, 1)*(dark[row, c] > .72)
    b = T._mix(b, [.17, .14, .13], .85*burnt)*(.80+.40*fine)[..., None]
    joint = T._mix([.24, .22, .19], [.62, .59, .53], np.clip((edge+7)/14, 0, 1))*(.8+.4*fine)[..., None]
    return T._save(path, T._mix(joint, b, np.clip((edge-7)/6, 0, 1)))


def grey_planks(path, rows=11):
    """Laminate floor of short boards in greyed oak, strips along u. One image covers 1.45 m."""
    n, r = 2048, np.random.default_rng(5)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    fx = (x/n*2+r.random(rows)[row]*2) % 2               # two boards along the image
    c = fx.astype(int)
    tone = r.random((rows, 2))[row, c]
    grain, streak = T._noise(n, n, (420, 10), 3), T._noise(n, n, (70, 5), 4)
    b = T._mix([.42, .37, .33], [.68, .64, .60], np.clip(.55*tone+.9*(streak-.25), 0, 1))*(.84+.30*grain)[..., None]
    edge = np.minimum(np.minimum(fx % 1, 1-fx % 1)*n/2, np.minimum(y/n*rows % 1, 1-y/n*rows % 1)*n/rows)
    return T._save(path, T._mix([.22, .19, .17], b, np.clip(edge/2.5, 0, 1)))


@K.model
def rim_bowl(r=.0583, height=.043, rgb=(.56, .49, .32)):
    """Small melamine bowl with a foot ring and a thick lip. Nested, each stands on its foot in the one below, 6.3 mm higher; walls stay .6 mm apart, lips do not touch."""
    glaze = K.material('khaki_melamine', rgb, .22)
    s, h = r/.0572, height/.042
    slope, wall = .414, .00183*(1+.414**2)**.5
    side = lambda z: .043+(z-.0105)*slope                # outside of the wall
    low = [(0, .0028), (.0298, .0028), (.0306, .0022), (.0310, .0004), (.0316, 0), (.0338, 0), (.0345, .0005),
           (.0352, .0022), (.0372, .0032), (.0396, .0051), (.0416, .0076), (.0430, .0105)]
    lip = [(side(z), z) for z in (.0200, .0290, .0381)]+[(.0551, .0385), (.0566, .0387), (.0571, .0392), (.0572, .0400),
            (.0570, .0411), (.0564, .0418), (.0555, .0420), (.0543, .0418), (side(.0408)-wall, .0408)]
    top = [(side(z)-wall, z) for z in (.0380, .0290, .0200, .0140)]+[(.0403, .0106), (.0391, .0085), (.0376, .0069), (.0358, .0062), (0, .0062)]
    return [K.revolve('rim_bowl', [(a*s, z*h) for a, z in low+lip+top], glaze, 96)]


@K.model
def white_desk(size=(.80, .63), height=-GROUND):
    """Rectangular white desk, its top centred at the origin and at z = 0."""
    white, leg = K.material('desk_white', (.90, .91, .92), .38), K.material('leg_white', (.88, .88, .87), .4)
    x, y = size[0]/2, size[1]/2
    parts = [K.extrude('desk_top', K.rounded_rect((-x, -y), (x, y), .006, 4), -.025, 0, white, .0015, 2)]
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box(f'leg_{i}', (a*(x-.04)-.02, b*(y-.04)-.02, -height), (a*(x-.04)+.02, b*(y-.04)+.02, -.0251), leg, .003, 2))
    for i, b in enumerate((-1, 1)):
        parts.append(K.box(f'rail_{i}', (-x+.0605, b*(y-.04)-.012, -.075), (x-.0605, b*(y-.04)+.012, -.0251), leg, .002, 2))
    return parts


@K.model
def brick_corner(x0=-.41, y1=.437, x1=3.2, y0=-2.6, beam=.71, h=1.75):
    """Room whose old brick wall stands at y1 and whose white wall stands at x0, with a white beam over the bricks. The floor is at z = -0.74."""
    paint = K.material('corner_paint', (.88, .89, .89), .85)
    floor = K.material('grey_planks', rough=.45, image=grey_planks(K.TEX/'grey_planks.jpg'))
    brick = K.material('old_brick', rough=.92, image=old_brick(K.TEX/'old_brick.jpg'))
    skirt = K.material('skirting', (.20, .17, .15), .6)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, GROUND-.1), (x1+.2, y1+.2, GROUND), floor), 1.45),
             K.box_uv(K.box('wall_brick', (x0, y1, GROUND), (x1, y1+.2, h), brick), 1.056),
             K.box('wall_left', (x0-.2, y0, GROUND), (x0, y1+.2, h), paint), K.box('wall_right', (x1, y0, GROUND), (x1+.2, y1+.2, h), paint),
             K.box('wall_front', (x0, y0-.2, GROUND), (x1, y0, h), paint),
             K.box('beam', (x0+.0005, y1-.16, beam), (x1-.0005, y1-.0005, h-.001), paint, .004, 2),
             K.box('skirting', (x0+.86, y1-.013, GROUND+.0002), (x1-.0005, y1-.0005, GROUND+.085), skirt, .003, 2)]
    parts.append(K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), paint))
    return parts+lamps(((.35, -.55), (1.9, -.7)), h)


@K.model
def strap_cup():
    """Drinking cup of cloudy pink plastic with a mint dome lid and a carrying strap; a loop of pink ribbon hangs off it to -x."""
    body, lid = K.material('cloudy_pink', (.86, .78, .78), .15), K.material('mint', (.80, .90, .74), .4)
    strap, ribbon, ink = K.material('strap', (.93, .86, .83), .55), K.material('ribbon', (.93, .78, .80), .8), K.material('buckle', (.10, .10, .11), .4)
    cup = K.revolve('cup_body', K.smooth([(0, .002), (.026, .002), (.029, 0), (.033, .0015), (.0355, .008), (.0365, .050), (.0375, .108), (.0375, .114)],
            3)+[(.0372, .1149), (0, .1149)], body, 72)
    dome = K.revolve('lid', K.smooth([(0, .1152), (.0385, .1152), (.0392, .117), (.0390, .126), (.0370, .134), (.028, .143), (.014, .1475), (.006, .1484)],
            3)+[(0, .1485)], lid, 72)
    spout = K.revolve('spout', [(0, 0), (.0085, 0), (.0085, .010), (.0070, .013), (0, .0135)], lid, 32)
    K.join(dome, K.move(spout, (-.016, 0, .1385), (0, -18, 0)))
    band = K.sweep('strap',
                   K.smooth([(.0375, 0, .124), (.052, 0, .133), (.070, 0, .118), (.074, 0, .086), (.066, 0, .058), (.0362, 0, .044)], 7),
                   K.rounded_rect((-.0085, -.0016), (.0085, .0016), .0012, 3), strap, (0, 1, 0))
    clip = K.box('buckle', (.0395, -.0100, .1235), (.0465, .0100, .1330), ink, .0015, 2)
    loop = K.sweep('ribbon', K.smooth([(-.0368, .012, .060), (-.058, .016, .064), (-.080, .012, .044), (-.088, -.006, .024),
            (-.082, -.034, .0125), (-.064, -.046, .0125), (-.054, -.030, .020), (-.050, -.008, .036),
            (-.0366, .002, .046)], 7),
                   K.rounded_rect((-.0100, -.0012), (.0100, .0012), .0010, 3), ribbon, (0, .55, .83))
    return [cup, dome, band, clip, loop]


@K.model
def folded_strip(length=.130, width=.017, rgb=(.10, .60, .70)):
    """Flat teal plastic strip with raised edges, along x."""
    teal = K.material('teal_strip', rgb, .4)
    w = width/2
    section = [(-w, 0), (w, 0), (w, .0032), (w-.0008, .0040), (w-.0026, .0040), (w-.0034, .0022), (-w+.0034, .0022),
               (-w+.0026, .0040), (-w+.0008, .0040), (-w, .0032)]
    return [K.extrude('strip', section, -length/2, length/2, teal, .0004, 2, axes='yzx')]


@K.model
def puck(r=.021, height=.016):
    """Small white round gadget with a black eye."""
    white, eye = K.material('puck_white', (.90, .90, .89), .35), K.material('puck_eye', (.03, .03, .035), .15)
    p = K.revolve('puck', K.smooth([(0, 0), (r-.002, 0), (r, .002), (r, height-.004), (r-.004, height), (.0100, height)],
                                   3)+[(.0092, height-.0012), (.0040, height+.0012), (0, height+.0016)], white, 64)
    return [K.paint(p, eye, lambda c, n: (c.x**2+c.y**2)**.5 < .0098 and c.z > height*.8)]


@K.model
def extinguisher(height=.46, r=.070):
    """Red dry-powder fire extinguisher with a valve, a hose and a printed band."""
    red, steel = K.material('signal_red', (.72, .06, .07), .28), K.material('valve_steel', (.62, .63, .64), .3, .8)
    black, paper = K.material('hose_black', (.05, .05, .055), .5), K.material('band_paper', (.90, .90, .88), .6)
    s = height-.11
    can = K.revolve('can', [(0, .006), (r*.80, .006), (r*.86, 0), (r*.95, .001), (r, .010), (r, s*.45),
                            (r, s*.72)]+K.smooth([(r, s*.80), (r*.90, s*.91), (r*.62, s*.975), (r*.30, s)],
                            4)+[(r*.27, s+.012), (0, s+.012)], red, 64)
    K.paint(can, paper, lambda c, n: s*.45 < c.z < s*.72 and c.y < r*.3)
    valve = K.revolve('valve', [(0, s+.0122), (.016, s+.0122), (.018, s+.016), (.018, s+.040), (.012, s+.046), (0, s+.046)], steel, 32)
    lever = K.box('lever', (-.075, -.009, s+.0600), (.020, .009, s+.0660), black, .002, 2)
    grip = K.box('grip', (-.070, -.009, s+.0462), (.018, .009, s+.0540), black, .002, 2)
    hose = K.sweep('hose',
                   K.smooth([(.0182, 0, s+.028), (.055, 0, s+.030), (r+.022, 0, s-.02), (r+.018, 0, s*.62), (r+.014, 0, s*.30)], 8),
                   K.circle(.0075, 16), black, (0, 1, 0))
    return [can, valve, grip, lever, hose]


@K.model
def extinguisher_box(size=(.36, .22, .48)):
    """Red steel floor box for fire extinguishers, its lid overhanging."""
    red, dark, print_ = K.material('box_red', (.62, .06, .07), .35), K.material('box_seam', (.20, .02, .03), .5), K.material('box_print', (.90, .86, .84), .6)
    x, y, z = size[0]/2, size[1]/2, size[2]
    body, lid = K.box('box', (-x, -y, 0), (x, y, z-.03), red, .006, 3), K.box('lid', (-x-.006, -y-.006, z-.0298), (x+.006, y+.006, z), red, .008, 3)
    parts = [body, lid, K.box('latch', (-.025, -y-.012, z-.070), (.025, -y-.0002, z-.040), dark, .002, 2)]
    for i in range(4):                                   # raised letters
        parts.append(K.box(f'letter_{i}', (-.105+.055*i, -y-.0016, z*.52), (-.065+.055*i, -y-.0002, z*.52+.045), print_, .0004, 1))
    return parts


@K.model
def side_table(size=(.55, .80), height=.70):
    """Folding table: white top on a frame of pale round wood. It stands on z = 0."""
    white, wood = K.material('desk_white', (.90, .91, .92), .38), K.material('pale_wood', (.80, .74, .66), .6)
    x, y = size[0]/2, size[1]/2
    parts = [K.box('side_top', (-x, -y, height-.018), (x, y, height), white, .003, 2)]
    for b in (-1, 1):
        for a in (-1, 1):                                # the legs of one end cross, one behind the other
            yy = b*(y-.10)+a*.013
            parts.append(K.sweep(f'leg_{b}_{a}', [(a*(x-.04), yy, .0065), (-a*(x-.04), yy, height-.022)], K.circle(.011, 20), wood, (0, 1, 0)))
    for i, (a, z) in enumerate(((-1, .16), (1, .16))):
        k = (x-.04)*(1-2*(z-.004)/(height-.026))         # rungs between both ends
        parts.append(K.sweep(f'rung_{i}', [(a*k, -(y-.10)+(a*.013)+.0112, z), (a*k, (y-.10)+a*.013-.0112, z)], K.circle(.008, 16), wood))
    return parts


@K.model
def kraft_tray(size=(.174, .113, .043), flare=.012, wall=.0030, step=.0136, rgb=(.79, .62, .33)):
    """Pressed paper food tray with flared walls and round corners, long side along x. A low step runs around its floor: stacked,
    the next one stands on it `step` higher, and the walls stay .6 mm apart."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    paper = K.material('kraft_paper', rgb, .55)
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), .030-d*.75, 9)]
    side = lambda z: flare*(1-z/h)                       # inset of the outside
    w = wall*(1+(flare/h)**2)**.5
    loops = [ring(flare+.0014, 0), ring(side(.0011), .0011), ring(side(h*.5), h*.5), ring(side(h-.0008), h-.0008), ring(.0004, h),
             ring(w-.0002, h), ring(side(h-.0008)+w, h-.0008), ring(side(h*.5)+w, h*.5), ring(side(step+.0006)+w, step+.0006), ring(side(step)+w+.0006, step),
             ring(flare+.0037, step), ring(flare+.0045, step-.0005), ring(flare+.0066, .0030), ring(flare+.0078, .0022)]
    return [K.loft('tray', loops, paper)]


@K.model
def coral_vase(height=.165, r=.031, stems=17, spread=.075):
    """Coral vase with fine flutes and a loose bunch of greens with small pale flowers."""
    clay, green = K.material('coral_clay', (.90, .64, .56), .45), K.material('leaf_dark', (.20, .36, .20), .6)
    light, bloom = K.material('leaf_light', (.34, .50, .30), .6), K.material('pale_bloom', (.74, .80, .90), .7)
    n, loops = 120, []
    for f, z in K.smooth([(.74, 0), (.82, .02), (1., .30), (.98, .55), (.72, .84), (.70, .93), (.80, 1.)], 5):
        z = max(z, 0)
        loops.append([(r*f*(1+.018*cos(24*t))*cos(t), r*f*(1+.018*cos(24*t))*sin(t), z*height) for t in [2*pi*k/n for k in range(n)]])
    for f, z in ((.70, 1.), (.60, .93), (.60, .70)):
        loops.append([(r*f*cos(t), r*f*sin(t), z*height) for t in [2*pi*k/n for k in range(n)]])
    parts, rng = [K.loft('vase', loops, clay)], np.random.default_rng(3)
    for i in range(stems):
        t, q = 2*pi*i*.382, spread*(.25+.75*((i+.5)/stems)**.5)
        top = height+.045+.095*(1-q/spread*.75)+.02*rng.random()
        foot = .0105*(i/stems)**.5
        path = K.smooth([(foot*cos(t), foot*sin(t), .72*height), (foot*1.2*cos(t), foot*1.2*sin(t), height),
                         (.55*q*cos(t), .55*q*sin(t), height+.6*(top-height)), (q*cos(t), q*sin(t), top)], 5)
        parts.append(K.sweep(f'stem_{i}', path, K.circle(.0009, 6), green, (-sin(t), cos(t), 0)))
        for j, u in enumerate((.50, .66, .82, .98)):     # leaves, or a flower at the end
            p = path[round(u*(len(path)-1))]
            if j == 3 and i % 4 == 1:
                parts += [K.move(K.loft(f'bloom_{i}', [[(R*(1+.12*cos(6*s))*cos(s), R*(1+.12*cos(6*s))*sin(s),
                        z) for s in [2*pi*k/24 for k in range(24)]] for R, z in ((.003, 0), (.012, .006), (.014,
                        .012), (.009, .017), (.002, .018))], bloom), p)]
                continue
            s, l, w = t+(1 if (i+j) % 2 else -1)*(.7+.8*rng.random()), .022+.016*rng.random(), .0065+.004*rng.random()
            rise, rows = .35*rng.random(), []
            for v, f in ((0, .12), (.2, .62), (.45, 1.), (.75, .72), (1., .08)):
                o = [p[0]+v*l*cos(s), p[1]+v*l*sin(s), p[2]+l*(rise*v-.55*v*v)]
                rows.append([(o[0]-sin(s)*w*f*c, o[1]+cos(s)*w*f*c, o[2]+d) for c, d in ((-1, .0016*f), (0, -.0005), (1, .0016*f), (0, .0005))])
            parts.append(K.loft(f'leaf_{i}_{j}', rows, light if (i+j) % 3 == 0 else green))
    return parts


@K.model
def party_cup(outside=(.74, .07, .06), inside=(.86, .74, .82), r=.0413, height=.079, foot=.0305, step=.0145):
    """Coloured plastic party cup, white rolled lip, six flats around its foot. Stacked, the next one stands on a low step inside,
    `step` higher, and the walls stay .6 mm apart."""
    out, into, white = K.material('cup_%02d%02d%02d' % tuple(round(99*v) for v in outside), outside, .22), K.material('cup_in_%02d%02d%02d' % tuple(round(99*v) for v in inside), inside, .35), K.material('cup_lip', (.93, .92, .94), .3)
    body, t, n = r-.0024, .0011, 96
    side = lambda z: foot+(body-foot)*z/(height-.004)
    section = [(foot-.0012, 0, 1), (side(.0010), .0010, 1), (side(step*.80), step*.80, 1), (side(step), step, 0), (side(height*.55), height*.55, 0), (side(height-.0052), height-.0052, 0),
               (r-.0007, height-.0050, 0), (r-.0001, height-.0040, 0), (r, height-.0027, 0), (r-.0004, height-.0012, 0), (r-.0014, height-.0002, 0), (r-.0026, height, 0), (r-.0037, height-.0008, 0),
               (side(height-.003)-t, height-.003, 0), (side(height*.55)-t, height*.55, 0), (side(step+.001)-t, step+.001, 0), (side(step)-t-.0006, step, 0), (foot-.0032, step, 0), (foot-.0040, step-.0006, 0),
               (foot-.0062, .0030, 0), (foot-.0076, .0020, 0)]
    loops = []
    for q, z, flat in section:
        f = [1-flat*.55*(1-cos(pi/6)/cos((a+pi/6) % (pi/3)-pi/6)) if flat else 1 for a in [2*pi*k/n for k in range(n)]]
        loops.append([(q*g*cos(2*pi*k/n), q*g*sin(2*pi*k/n), z) for k, g in enumerate(f)])
    cup = K.loft('cup', loops, out)
    K.paint(cup, white, lambda c, m: c.z > height-.0052)
    return [K.paint(cup, into, lambda c, m: c.z <= height-.0052 and (m.x*c.x+m.y*c.y < 0 or (m.z > .5 and c.z > .001)))]


def _stag(path):
    """Black stag head with antlers on white."""
    from PIL import ImageDraw
    im = Image.new('RGB', (900, 1240), (238, 240, 241))
    d, ink = ImageDraw.Draw(im), (26, 28, 32)
    d.polygon([(330, 1240), (350, 1010), (395, 880), (360, 800), (420, 790), (470, 760), (530, 790), (600, 800), (560, 880),
               (575, 960), (690, 1090), (760, 1240)], fill=ink)
    d.polygon([(400, 860), (420, 960), (452, 1010), (505, 1010), (535, 950), (552, 860)], fill=ink)
    for s in (-1, 1):
        beam = [(478+s*30, 790), (478+s*90, 700), (478+s*200, 640), (478+s*285, 520), (478+s*300, 380), (478+s*250, 230)]
        d.line(beam, fill=ink, width=30, joint='curve')
        for a, b in (((478+s*110, 690), (478+s*95, 540)), ((478+s*200, 640), (478+s*170, 440)),
                     ((478+s*270, 545), (478+s*370, 420)), ((478+s*298, 400), (478+s*390, 270)),
                     ((478+s*285, 320), (478+s*190, 220))):
            d.line([a, ((a[0]+b[0])/2+s*22, (a[1]+b[1])/2), b], fill=ink, width=20, joint='curve')
    im.save(path)
    return path


@K.model
def stag_frame(size=(.168, .222), depth=.018, bar=.014):
    """Black picture frame lying on its back on z = 0, with a stag's head in it; its upper end towards +y."""
    a, b = size[0]/2, size[1]/2
    black = K.material('frame_black_wood', (.045, .045, .05), .4)
    frame = K.box('frame', (-a, -b, 0), (a, b, depth), black, .0012, 2)
    K.cut(frame, K.box('well', (-a+bar, -b+bar, depth-.006), (a-bar, b-bar, depth+.01), black))
    sheet = K.box('picture', (-a+bar+.0002, -b+bar+.0002, depth-.0058), (a-bar-.0002, b-bar-.0002, depth-.0045),
                  K.material('stag', rough=.12, image=_stag(K.TEX/'stag.png')))
    return [frame, K.fit_uv(sheet, (-a+bar, -b+bar), (a-bar, b-bar))]


def _dove(path):
    """Label of the hand wash: blue shoulders of colour, the name, a bird and small print. u goes around the bottle, v up."""
    from PIL import ImageDraw, ImageFont
    im = Image.new('RGB', (1024, 1024), (236, 240, 243))
    d = ImageDraw.Draw(im)
    blue = np.array([150, 176, 222])
    for y in range(1024):                                # pale blue towards the foot, fading out
        f = max(0, (y-560)/464)**.8
        d.line((0, y, 1024, y), fill=tuple(int(v) for v in (1-f)*np.array([236, 240, 243])+f*blue))
    d.ellipse((60, 430, 960, 1000), fill=(233, 238, 243))
    try:
        big = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf', 210)
        small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 44)
    except OSError:
        big = small = ImageFont.load_default()
    d.text((512, 500), 'Dove', font=big, fill=(28, 40, 82), anchor='mm')
    d.polygon([(640, 660), (720, 640), (800, 690), (870, 660), (830, 740), (730, 760), (660, 730)], fill=(96, 128, 190))
    d.text((430, 690), 'foaming', font=small, fill=(110, 124, 150), anchor='mm')
    d.text((430, 750), 'hand wash', font=small, fill=(110, 124, 150), anchor='mm')
    im.save(path)
    return path


@K.model
def foam_soap(height=.172, half=(.0315, .0230), head=.0212, tip=.0470):
    """White foam pump bottle, oval, label towards +y. Its big drop-shaped pump head points to +x: a round of radius `head` about the axis, its
    nozzle ending `tip` from it."""
    white, pump = K.material('foam_label', rough=.25, image=_dove(K.TEX/'dove.png')), K.material('foam_pump', (.92, .935, .935), .32)
    a, b = half
    ring = lambda s, z, p=2.5: [(x, y, z) for x, y in K.oval(0, 0, a*s, b*s, b*s, p, 72)]
    keys = [(.80, .0025), (.84, .0008), (.90, 0), (.96, .0012), (.995, .005), (1., .012), (1., .030), (.965, .055),
            (.955, .068), (.985, .085), (.99, .094), (.95, .1025), (.85, .1085), (.70, .1122)]
    body = K.loft('soap_body', [ring(s, z) for s, z in keys], white)
    K.fit_uv(body, (a, 0), (-a, .112), (0, 2))
    ob = [body, K.revolve('soap_collar', [(0, .1124), (.0150, .1124), (.0150, .1170), (.0128, .1180), (.0128, .1240),
            (.0148, .1262), (.0158, .1290), (.0163, height-.0245), (.0163, height-.0220), (0, height-.0220)], pump, 56)]

    def drop(r, end, z):                                 # round behind, drawn out to a blunt nozzle in front
        w = min(.0046, r*.4)
        t = [radians(v) for v in np.linspace(58, 302, 41)]
        c = [(r*cos(v), r*sin(v)) for v in t]
        side = lambda s: [(r*.53+(end-w-r*.53)*u, s*(r*.848+(w-r*.848)*(1-(1-u)**1.7))) for u in (.18, .36, .54, .72, .88)]
        nose = [(end-w+w*sin(v), -w*cos(v)) for v in np.linspace(0, pi, 13)]
        return [(x, y, z) for x, y in c+side(-1)+nose+side(1)[::-1]]
    top = height
    rows = [(.0160, .0175, .0218), (.0188, .0290, .0196), (.0203, .0400, .0170), (.0209, .0455, .0145), (head, tip, .0112),
            (.0210, .0463, .0080), (.0200, .0430, .0050), (.0172, .0350, .0024), (.0120, .0230, .0007), (.0060, .0110, 0)]
    ob.append(K.loft('pump_head', [drop(r*head/.0212, e*tip/.0470, top-d) for r, e, d in rows], pump))
    return ob


@K.model
def basin_counter(width=.70, depth=.475, basin=((-.565, .091), (-.172, .385))):
    """Black veined counter on a white cabinet with a flush white basin and a tall square black tap. The counter is at z = 0, the origin its front
    right corner."""
    from models.bathroom import chrome
    from models.storage import _black_marble
    stone, white = K.material('counter_stone', rough=.30, image=_black_marble(K.TEX/'black_marble.jpg')), K.material('counter_white', (.86, .87, .88), .45)
    glaze, black = K.material('basin_white', (.95, .955, .95), .08), K.material('tap_black', (.028, .03, .033), .28)
    (x0, y0), (x1, y1) = basin
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.058-d*.4, .02), 10)]
    top = K.extrude('counter', K.rounded_rect((-width, 0), (0, depth), .003, 3), -.020, 0, stone, .0015, 2)
    K.cut(top, K.loft('hole', [ring(.004, -.05), ring(.004, .02)], stone))
    parts = [K.box_uv(top, 1.3)]
    shell = [ring(.0042, -.040), ring(.0042, .0002), ring(.0002, .0002), ring(.0010, .0014), ring(.0040, .0020),
             ring(.0110, .0012), ring(.018, -.004), ring(.030, -.040), ring(.055, -.078), ring(.100, -.090),
             ring(.136, -.093)]
    parts.append(K.loft('bowl', [ring(.120, -.118), ring(.070, -.112), ring(.022, -.080)]+shell, glaze))
    parts.append(K.move(K.revolve('drain', [(0, .0002), (.022, .0002), (.023, .0016), (.018, .003), (.006, .0022), (0, .0022)], chrome(), 32),
                        ((x0+x1)/2, (y0+y1)/2, -.093)))
    x, y = x0+(x1-x0)*.64, depth-.045
    parts += [K.box('tap_foot', (x-.027, y-.027, .0002), (x+.027, y+.027, .006), black, .002, 2),
              K.box('tap_post', (x-.021, y-.021, .0062), (x+.021, y+.021, .190), black, .003, 2),
              K.box('tap_arm', (x-.021, y-.150, .138), (x+.021, y-.0212, .164), black, .004, 2),
              K.move(K.box('tap_lever', (-.018, -.105, 0), (.018, .020, .010), black, .003, 2), (x, y, .1925), (-6, 0, 0))]
    parts += [K.box('cabinet', (-width+.02, .02, GROUND+.06), (-.02, depth-.02, -.0202), white, .002, 2),
              K.box('plinth', (-width+.05, .05, GROUND), (-.05, depth-.05, GROUND+.0598), black)]
    for s in (-1, 1):
        c = -width/2+s*.0015
        parts.append(K.box(f'cabinet_door_{s}', (min(c, -width/2+s*(width/2-.022)), .003, GROUND+.065),
                           (max(c, -width/2+s*(width/2-.022)), .0198, -.030), white, .002, 2))
    return parts


@K.model
def spatula_pot(r=.043, height=.095):
    """White pot full of wooden spoons and spatulas."""
    white, wood = K.material('pot_white', (.90, .90, .89), .25), K.material('spatula_wood', (.78, .64, .44), .6)
    pot = K.revolve('utensil_pot', [(0, 0), (r*.80, 0), (r*.86, .003), (r, height*.6), (r*.97, height-.002),
                                    (r*.95, height), (r*.92, height-.002), (r*.94, height*.6), (r*.80, .008),
                                    (0, .008)], white, 56)
    parts = [pot]
    for i, (t, lean, l, w) in enumerate(((20, 9, .25, .026), (95, 10, .27, .031), (165, 9, .24, .023), (235, 11, .26, .029), (305, 10, .245, .026))):
        loops = [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), min(a, b)*.8, 4)] for a, b, z in ((.0045, .0035, 0),
                (.0050, .0035, l*.45), (.0055, .0035, l*.62), (w*.9, .0030, l*.74), (w, .0028, l*.90),
                (w*.85, .0024, l*.985), (w*.6, .0020, l))]
        s = K.move(K.loft(f'spatula_{i}', loops, wood), rot=(0, lean, 0))
        parts.append(K.move(s, (.0125*cos(radians(t)), .0125*sin(radians(t)), .0105), (0, 0, t)))
    return parts


@K.model
def blue_towel(size=(.175, .140)):
    """Folded blue-grey towel lying flat on z = 0."""
    mat = K.material('towel_blue', (.27, .29, .44), .95)
    a, b = size[0]/2, size[1]/2
    return [K.box(f'towel_{i}', (-a+.002*i, -b+.003*(i % 2), .0052*i), (a-.003*(i % 2), b-.002*i, .0052*i+.0050), mat, .0022, 3) for i in range(3)]


@K.model
def green_cup(r=.040, height=.090, wall=.0028):
    """Six-sided green plastic cup, a little wider at the top."""
    green = K.material('cup_green', (.25, .66, .43), .35)
    six = lambda q, z: [(x, y, z) for x, y in K.circle(q, 6)]
    return [K.loft('green_cup', [six(r*.84, 0), six(r*.86, .0012), six(r-.0004, height-.001), six(r-.0012, height),
                                 six(r-wall, height-.0006), six(r*.86-wall, .005), six(r*.84-wall-.001, .0040)], green)]


def _limb(name, rows, mat, power=2.4, n=28):
    """A bent limb in the xz plane through rows of (x, z, thickness in the plane, width along y)."""
    P, loops = [K.Vector((x, 0, z)) for x, z, _, _ in rows], []
    for i, (p, (_, _, t, w)) in enumerate(zip(P, rows)):
        d = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        q = K.Vector((d.z, 0, -d.x))
        put = lambda v: abs(v)**(2/power)*(1 if v >= 0 else -1)
        loops.append([p+q*(t/2*put(cos(2*pi*k/n)))+K.Vector((0, w/2*put(sin(2*pi*k/n)), 0)) for k in range(n)])
    return K.loft(name, loops, mat)


@K.model
def wood_kettle(r=.0750, neck=.0500, height=.176):
    """Polished steel kettle with a swan-neck spout towards -x, an ear-shaped wooden handle towards +x and a lid with a wooden ball.
    It stands on the ring under its foot at z = 0; inside the ring is a hollow for the plinth of its base."""
    steel, wood, dark = K.material('kettle_steel', (.80, .80, .80), .10, 1.), K.material('kettle_wood', (.79, .61, .44), .5), K.material('kettle_seam', (.10, .10, .11), .4)
    body = K.revolve('kettle_body', [(0, .0130), (.0110, .0130), (.0120, .0120), (.0570, .0120), (.0580, .0110), (.0585, .0010), (.0595, 0), (.0690, 0), (.0725, .0010), (r-.0006, .0060), (r, .0140), (r-.0004, .030),
                     (r-.0055, .070), (r-.0125, .110), (neck+.0050, .150), (neck+.0012, height-.004), (neck+.0005, height-.001), (neck-.0015, height), (0, height)], steel, 96)
    curve = K.smooth([(.044, .160, .040, .031), (.060, .1625, .031, .031), (.080, .1635, .0245, .030), (.099, .1565, .0215, .028), (.1140, .1405, .0190, .026), (.1210, .118, .0180, .025),
                      (.1190, .094, .0172, .024), (.1108, .072, .0165, .022), (.0985, .0535, .0155, .019), (.0860, .0395, .013, .016), (.0785, .0325, .009, .012)], 4)
    ear = _limb('kettle_ear', curve, wood)
    K.join(ear, K.move(K.revolve('kettle_button', [(0, -.006), (.0085, -.006), (.0085, .0015), (.0070, .0030), (0, .0036)], wood, 32), (.0850, 0, .1732), (0, 7, 0)))
    K.join(body, ear)
    K.join(body, _limb('kettle_spout', K.smooth([(-.066, .040, .030, .024), (-.086, .043, .021, .020), (-.101, .057, .017, .017), (-.1075, .082, .015, .015), (-.1115, .110, .0135, .0135), (-.1205, .134, .0120, .0120), (-.1370, .1475, .0105, .0105), (-.1530, .1500, .0095, .0095)], 4), steel, 2.))
    seam = K.revolve('kettle_seam', [(0, height+.0002), (neck-.0025, height+.0002), (neck-.0025, height+.0014), (0, height+.0014)], dark, 72)
    lid = K.revolve('kettle_lid', [(0, height+.0016), (neck-.0010, height+.0016), (neck, height+.0026), (neck-.0010, height+.0045), (neck*.90, height+.0125), (neck*.72, height+.0210), (neck*.45, height+.0275), (.0100, height+.0300), (0, height+.0300)], steel, 72)
    K.join(lid, K.revolve('kettle_ball', [(0, height+.026), (.0075, height+.026), (.0066, height+.036), (.0086, height+.0405), (.0125, height+.0465), (.0138, height+.0530), (.0120, height+.0600), (.0070, height+.0650), (0, height+.0665)], wood, 40))
    return [body, seam, lid]


@K.model
def kettle_base(r=.0760):
    """Round wooden base of the kettle: the kettle's foot rests on its rim at z = 0.014, around a low plinth with a black plug. Its flex lies on the table."""
    wood, black = K.material('kettle_oak', (.74, .60, .40), .5), K.material('kettle_plug', (.05, .05, .055), .4)
    base = K.revolve('kettle_base', [(0, 0), (r-.004, 0), (r, .003), (r, .0110), (r-.0030, .0140), (.0540, .0140),
            (.0530, .0150), (.0515, .0188), (.0500, .0195), (0, .0195)], wood, 96)
    parts = [base, K.revolve('kettle_plug', [(0, .0197), (.0088, .0197), (.0088, .0235), (.0076, .0247), (0, .0247)], black, 32)]
    line = K.smooth([(.0772, -.016, .0032), (.110, -.014, .0032), (.137, .012, .0032), (.152, .050, .0032),
                     (.128, .078, .0032), (.050, .092, .0032), (-.030, .092, .0032), (-.048, .078, .0032),
                     (-.020, .066, .0032), (.060, .066, .0032), (.096, .062, .0032)], 5)
    parts.append(K.sweep('kettle_flex', line, K.circle(.0029, 10), black, (0, 0, 1)))
    return parts


@K.model
def desk_screen(size=(.735, .210), z=.055):
    """Dark felt panel standing over the back edge of a desk on two white clamps. It faces -y; the desk's top is at z = 0."""
    felt, white = K.material('felt_dark', (.115, .125, .145), .8), K.material('clamp_white', (.88, .88, .88), .4)
    w, h = size
    parts = [K.extrude('screen', K.rounded_rect((-w/2, z), (w/2, z+h), .022, 6), 0, .018, felt, .003, 2, 'xzy')]
    for s in (-1, 1):
        x = s*w*.36
        parts += [K.box(f'clamp_{s}', (x-.019, -.006, .0002), (x+.019, .024, z-.0002), white, .003, 2), K.box(f'clamp_face_{s}', (x-.019, -.006, z), (x+.019, -.0002, z+.018), white, .002, 2)]
    return parts


@K.model
def bow_bench(height=.74):
    """Long white bench with a slightly bowed front and a rounded right end, two cable holes and a phone lying on it. Top at z = 0."""
    white, leg, dark = K.material('desk_white', (.90, .91, .92), .38), K.material('leg_white', (.88, .88, .87), .4), K.material('phone_dark', (.05, .05, .06), .2)
    edge = K.smooth([(-1.77, .10), (-1.1, .035), (-.6, .0), (-.2, -.020), (.2, -.010), (.48, .045), (.62, .115), (.665, .20), (.645, .33), (.56, .60), (.52, .665), (.45, .690)], 6)
    top = K.extrude('bench', [(-1.80, .225)]+[(p[0], p[1]) for p in edge]+[(-.10, .575)], -.025, 0, white, .0015, 2)
    parts = [top]
    for i, (x, y) in enumerate(((.445, .570), (-.52, .400))):
        parts.append(K.revolve(f'cable_hole_{i}', [(0, .0002), (.030, .0002), (.029, .0022), (0, .0022)], leg, 32))
        K.move(parts[-1], (x, y, 0))
        parts.append(K.move(K.revolve(f'cable_dark_{i}', [(0, .0024), (.013, .0024), (.013, .0030), (0, .0030)], dark, 24), (x+.006, y, 0)))
    parts.append(K.move(K.extrude('phone', K.rounded_rect((-.036, -.075), (.036, .075), .010, 5), .0002, .0085, dark, .002, 2), (-.64, .24, 0), (0, 0, 8)))
    for i, (x, y) in enumerate(((-1.35, .24), (.40, .16), (.42, .55), (-.60, .38), (-.55, .08))):
        parts.append(K.box(f'bench_leg_{i}', (x-.022, y-.022, -height), (x+.022, y+.022, -.0252), leg, .003, 2))
    return parts


@K.model
def white_kettle(r=.0610, height=.205, reach=.108):
    """White plastic kettle on z = 0: a straight jug with a flat lid, a square handle towards +x and a small lip towards -x. Under its foot is a
    shallow hollow with a cone-mouthed socket for the plug of its base."""
    white, seam, dark = K.material('kettle_white', (.90, .905, .90), .28), K.material('kettle_gap', (.20, .20, .21), .5), K.material('kettle_socket', (.16, .16, .17), .5)
    body = K.revolve('jug', [(0, .0195), (.0140, .0195), (.0143, .0190), (.0143, .0120), (.0215, .0042), (.0500, .0040), (.0505, .0035), (.0510, .0005), (.0515, 0), (r-.0030, 0), (r-.0008, .0008), (r, .0035),
                             (r, height-.0085), (r-.0004, height-.0080), (0, height-.0080)], white, 112)
    K.paint(body, dark, lambda c, n: (c.x**2+c.y**2)**.5 < .0215 and c.z < .030)
    rows = K.smooth([(.052, .1885, .033, .029), (.078, .1885, .033, .029), (.0930, .1865, .033, .029), (.0985, .1755, .025, .029), (.0980, .1580, .020, .028), (.0980, .1150, .0195, .027), (.0980, .0850, .020, .027),
                     (.0955, .0680, .027, .028), (.0850, .0560, .037, .029), (.052, .0530, .042, .029)], 4)
    K.join(body, _limb('jug_handle', rows, white, 5., 36))
    lip = K.loft('jug_lip', [[(-r+.004+d, y*w, z) for d, y in ((.004, -.016), (-.004, -.012), (-.0085-e, -.003), (-.0085-e, .003), (-.004, .012), (.004, .016))] for w, e, z in ((.45, -.007, height-.040), (.8, -.003, height-.022), (1., .002, height-.0085))], white)
    K.join(body, lip)
    gap = K.revolve('jug_gap', [(0, height-.0078), (r-.0030, height-.0078), (r-.0030, height-.0064), (0, height-.0064)], seam, 96)
    lid = K.revolve('jug_lid', [(0, height-.0062), (r-.0010, height-.0062), (r-.0002, height-.0052), (r-.0004, height-.0022), (r-.0030, height-.0004), (r-.010, height), (0, height)], white, 112)
    return [body, gap, lid]


@K.model
def white_kettle_base(r=.0625, top=.0180):
    """Flat round white base with a dark plug in the middle, its white flex lying in a loop on the table."""
    white, dark, flex = K.material('kettle_white', (.90, .905, .90), .28), K.material('kettle_socket', (.16, .16, .17), .5), K.material('flex_white', (.86, .87, .86), .45)
    base = K.revolve('jug_base', [(0, 0), (r-.003, 0), (r, .003), (r, top-.0045), (r-.0035, top-.0008), (r-.0070, top), (.0190, top), (0, top)], white, 112)
    plug = K.revolve('jug_plug', [(0, top+.0002), (.0136, top+.0002), (.0136, top+.0030), (.0126, top+.0055), (.0095, top+.0075), (.0055, top+.0080), (0, top+.0080)], dark, 48)
    line = K.smooth([(.0640, .0, .0060), (.085, .001, .0045), (.120, .006, .0030), (.170, -.020, .0030), (.198, -.080, .0030), (.170, -.160, .0030), (.105, -.195, .0030), (.030, -.165, .0030), (-.015, -.110, .0030), (-.022, -.085, .0030)], 7)
    return [base, plug, K.box('flex_plug', (.0630, -.0085, .0012), (.0850, .0085, .0150), white, .003, 3), K.sweep('flex', line[7:], K.circle(.0028, 10), flex, (0, 0, 1))]


@K.model
def open_glasses(width=.136, arm=.135):
    """Black wire spectacles standing on the table on their lenses' lower edge, both arms open towards +y."""
    black = K.material('specs_black', (.05, .05, .055), .35)
    w, parts = width/2, []
    for s in (-1, 1):
        ring = [(s*.034+.0265*cos(2*pi*k/28), .0, .0216+.0200*sin(2*pi*k/28)) for k in range(28)]
        outer = K.extrude(f'rim_{s}', [(x, z) for x, _, z in ring][::1], -.0012, .0012, black, axes='xzy')
        K.cut(outer, K.extrude('hole', [(s*.034+.0245*cos(2*pi*k/28), .0216+.0180*sin(2*pi*k/28)) for k in range(28)], -.01, .01, black, axes='xzy'))
        parts.append(outer)
        parts.append(K.sweep(f'arm_{s}', K.smooth([(s*.0590, .0014, .0280), (s*w, .003, .0290), (s*w, .030, .0285), (s*w*.98, arm*.7, .0230), (s*w*.96, arm, .0022)], 5), K.circle(.0013, 8), black, (0, 0, 1)))
    parts.append(K.sweep('bridge', K.smooth([(-.0090, .0, .0265), (0, -.001, .0295), (.0090, .0, .0265)], 5), K.circle(.0012, 8), black, (0, 1, 0)))
    return parts


@K.model
def pale_table(size=(.95, .63), height=.74):
    """Table with a pale blue top on white slanted legs, its top at z = 0, the origin in the middle."""
    blue, leg = K.material('table_pale', (.62, .76, .79), .5), K.material('leg_white', (.88, .88, .87), .4)
    a, b = size[0]/2, size[1]/2
    parts = [K.extrude('pale_top', K.rounded_rect((-a, -b), (a, b), .006, 4), -.024, 0, blue, .002, 2)]
    for s in (-1, 1):
        for t in (-1, 1):
            foot, head = K.Vector((s*(a-.02), t*(b-.02), -height)), K.Vector((s*(a-.10), t*(b-.08), -.0242))
            parts.append(K.loft(f'pale_leg_{s}{t}', [[p+K.Vector((x, y, 0)) for x, y in K.rounded_rect((-q, -q), (q, q), .005, 3)] for p, q in ((foot, .016), (head, .026))], leg))
    return parts


def _smooth4(rows, n=4):
    """K.smooth for rows of four numbers."""
    return [(*p, *q) for p, q in zip(K.smooth([r[:2] for r in rows], n), K.smooth([r[2:] for r in rows], n))]


def _light_wood(path):
    """Pale straight-grained wood."""
    n = 1024
    return T._save(path, T._mix([.70, .55, .37], [.88, .75, .56], np.clip(.2+.9*(T._noise(n, n, (220, 3), 4)-.2), 0, 1)))


@K.model
def square_pan(size=(.205, .178, .0455), flare=.0050, wall=.0028, corner=.018):
    """Mint sheet pan, longer along x, on z = 0. A short open spout in the middle of its +x side carries the wooden handle, which first
    dips and then rises to a little above the rim; it ends .185 m from the pan. The handle has a
    cavity because all parts of a body weigh the same per volume, and wood weighs a fifth of the metal."""
    mint, wood, red, dark = K.material('pan_mint', (.56, .72, .69), .42), K.material('pan_wood', rough=.5, image=_light_wood(K.TEX/'light_wood.jpg')), K.material('pan_red', (.62, .10, .12), .5), K.material('pan_hole', (.13, .10, .07), .7)
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), max(corner-d*.5, .004), 8)]
    side = lambda z: flare*(1-z/h)
    body = K.loft('pan', [ring(flare+.0075, 0), ring(flare+.0035, .0009), ring(flare+.0008, .0036), ring(side(.008), .008), ring(side(h*.5), h*.5), ring(.0002, h-.0010), ring(.0012, h), ring(wall-.0010, h),
                          ring(wall, h-.0010), ring(side(h*.5)+wall, h*.5), ring(side(.010)+wall, .010), ring(flare+wall+.0030, .0045), ring(flare+wall+.0075, .0030)], mint)

    def spout(x, w, top, floor, under, t=.0030):
        return [(x, y, z) for y, z in ((-w+.007, under), (w-.007, under), (w, under+.008), (w, top), (w-t, top), (w-t-.003, floor), (-w+t+.003, floor), (-w+t, top), (-w, top), (-w, under+.008))]
    K.cut(body, K.box('gap', (a-.0065, -.0195, h-.0095), (a+.01, .0195, h+.01), mint))
    K.join(body, K.loft('spout', [spout(a-.0038, .0265, h-.0004, h-.0095, .0100), spout(a+.008, .0225, h-.0008, h-.0090, .0125), spout(a+.022, .0210, h-.0012, h-.0075, .0130)], mint))
    rows = _smooth4([(a+.0225, h-.0195, .0230, .0395), (.140, h-.0150, .0290, .0400), (.155, h-.0100, .0295, .0385), (.172, h-.0030, .0265, .0365), (.195, h+.0025, .0228, .0345), (.225, h+.0070, .0202, .0335), (.255, h+.0092, .0190, .0330), (.277, h+.0102, .0172, .0310),
                     (.2860, h+.0104, .0140, .0260), (.2900, h+.0105, .0085, .0180)], 4)
    handle = _limb('pan_handle', rows, wood, 3.4, 36)
    K.cut(handle, _limb('core', [(x, z, t-.0052, w-.0052) for x, z, t, w in rows if a+.027 < x < .262], dark, 3.4, 36))
    K.cut(handle, K.move(K.revolve('hole', [(0, -.03), (.0042, -.03), (.0042, .03), (0, .03)], dark, 24), (.270, 0, h+.010)))
    K.box_uv(handle, .30)
    tag = K.extrude('pan_tag', [(a+.0235, -.0075), (a+.0350, 0), (a+.0235, .0075)], h-.0120, h-.0035, red)
    return [body, handle, tag]


@K.model
def gas_stove(size=(.330, .280, .093), rest=.1133):
    """Portable gas stove on z = 0, front towards -y: white case, a black tray with burner and four prongs that hold a pan at height `rest`,
    a flat lid over the cartridge on the right and a dark panel with a knob in front of it."""
    white, black, steel = K.material('stove_white', (.89, .90, .90), .30), K.material('stove_black', (.022, .023, .025), .35), K.material('stove_steel', (.62, .62, .63), .25, 1.)
    panel, knob, yellow, red, pale = K.material('stove_panel', (.10, .11, .115), .45), K.material('stove_knob', (.035, .035, .038), .4), K.material('stove_yellow', (.80, .68, .06), .5), K.material('stove_red', (.62, .06, .07), .5), K.material('stove_pale', (.75, .76, .76), .5)
    a, b, h = size[0]/2, size[1]/2, size[2]
    case = K.extrude('stove_case', K.rounded_rect((-a, -b), (a, b), .016, 6), .008, h, white, .005, 3)
    cx, cy, u, v = -.015, .003, .115, .118                 # tray
    K.cut(case, K.extrude('well', K.rounded_rect((cx-u, cy-v), (cx+u, cy+v), .014, 5), h-.022, h+.02, white))
    K.cut(case, K.box('seam', (cx+u+.0060, -b-.01, h-.0018), (cx+u+.0074, b+.01, h+.01), panel))
    parts = [case]
    tray = K.extrude('stove_tray', K.rounded_rect((cx-u+.0006, cy-v+.0006), (cx+u-.0006, cy+v-.0006), .0134, 5), h-.0218, h+.0022, black, .0012, 2)
    K.cut(tray, K.extrude('dish', K.rounded_rect((cx-u+.006, cy-v+.006), (cx+u-.006, cy+v-.006), .010, 5), h-.0180, h+.02, black, .006, 3))
    parts.append(tray)
    parts.append(K.move(K.revolve('burner', [(0, h-.0179), (.052, h-.0179), (.050, h-.0140), (.036, h-.0110), (.036, h+.0020), (.033, h+.0050), (.012, h+.0060), (0, h+.0060)], steel, 48), (cx, cy, 0)))
    parts.append(K.move(K.revolve('burner_cap', [(0, h+.0062), (.021, h+.0062), (.020, h+.0090), (0, h+.0098)], black, 36), (cx, cy, 0)))
    for i in range(4):
        blade = K.extrude(f'prong_{i}', [(.041, h-.0178), (.104, h-.0178), (.104, rest-.006), (.099, rest), (.058, rest), (.050, rest-.004), (.041, h+.004)], -.0016, .0016, black, .0005, 1, axes='xzy')
        parts.append(K.move(blade, (cx, cy, 0), (0, 0, 45+90*i)))
    f = -b-.0085
    face = K.extrude('stove_panel', K.rounded_rect((.0275, .038), (.1600, .0840), .004, 4), -.0082, 0, panel, .0015, 2, axes='xzy')
    parts.append(K.move(face, (0, -b-.0002, 0)))
    dial = K.extrude('knob', K.circle(.0205, 40), 0, .0120, knob, .0015, 2, axes='xzy')
    K.join(dial, K.box('grip', (-.0050, .008, -.0195), (.0050, .0200, .0195), knob, .002, 2))
    parts.append(K.move(dial, (.1230, f-.0002, .0600), (0, 0, 180)))
    for name, lo, hi, m in (('mark_red', (.0850, .0440), (.0990, .0590), red), ('mark_yellow', (.1140, .0818), (.1320, .0834), yellow), ('mark_logo', (.0560, .0560), (.0720, .0720), pale), ('mark_o', (.0400, .0520), (.0500, .0640), red)):
        parts.append(K.box(name, (lo[0], f-.0008, lo[1]), (hi[0], f-.0001, hi[1]), m))
    parts.append(K.box('strip', (.0060, -b+.0060, h+.0001), (.0880, -b+.0165, h+.0005), yellow))
    parts.append(K.move(K.revolve('badge', [(0, h+.0001), (.0100, h+.0001), (.0100, h+.0006), (0, h+.0006)], panel, 40), (.1330, -.099, 0)))
    for i in range(4):
        parts.append(K.box(f'note_{i}', (.1200, .010+.018*i, h+.0001), (.1460, .0125+.018*i, h+.0004), K.material('stove_grey', (.35, .36, .37), .6)))
    for i, (s, t) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.010, 0), (.0115, .0078), (0, .0078)], black, 20), (s*(a-.025), t*(b-.025), 0)))
    return parts


@K.model
def glass_mug(r=.0395, foot=.0350, height=.1530, wall=.0032, reach=.0700, wide=.0280):
    """Tall tapered drinking glass on z = 0 with a broad flat handle towards +x that reaches `reach` from the axis. Clear glass shows what stands
    behind it, so it takes the colour of the white dispenser."""
    glass = K.material('mug_glass', (.70, .75, .75), .05)
    side = lambda z: foot+(r-foot)*(z/height)
    body = K.revolve('glass_mug', [(0, .0020), (foot-.010, .0020), (foot-.008, .0002), (foot-.002, 0), (foot, .0022),
                                   (side(.05), .05), (side(.10), .10), (r, height-.0018), (r-.0010, height-.0002),
                                   (r-wall+.0010, height-.0002), (r-wall, height-.0018),
                                   (side(.10)-wall, .10), (side(.05)-wall, .05), (side(.018)-wall, .018), (side(.0120)-wall-.0045, .0120), (0, .0110)],
                                   glass, 112)
    q = reach-.0045
    rows = _smooth4([(side(.128)-.0016, .1265, .0090, wide*.92), (.050, .1285, .0088, wide*.98),
                     (q-.006, .1240, .0088, wide), (q, .1120, .0090, wide), (q, .0880, .0090, wide),
                     (q-.0020, .0650, .0090, wide), (q-.0070, .0480, .0088, wide), (.0480, .0360, .0086, wide*.96),
                     (side(.033)-.0016, .0330, .0086, wide*.90)])
    K.join(body, _limb('mug_handle', rows, glass, 4.5, 36))
    return [body]


@K.model
def tap_niche(width=.320, floor=.47, top=.437, roof=.335, depth=.340, back=.102):
    """White upright water dispenser with a wide niche and two taps, a jug upside down on top. The origin is on the floor of the niche, in the middle of its
    front edge; the cabinet stands on z = -`floor` and reaches `depth` towards +y. The back wall of the niche is `back` behind its front."""
    white, shade = K.material('outlet_white', (.84, .865, .865), .25), K.material('outlet_shade', (.78, .80, .80), .3)
    dark = K.material('outlet_dark', (.05, .055, .06), .4)
    steel, red = K.material('outlet_grey', (.60, .60, .60), .4), K.material('outlet_red', (.74, .12, .08), .35)
    blue = K.material('outlet_blue', (.22, .50, .58), .35)
    w = width/2
    ring = lambda z, e, f: [(x, y, z) for x, y in K.rounded_rect((-w+e, f), (w-e, depth), .018, 6)]
    body = K.loft('outlet_body',
                  [ring(-floor+.02, .004, .004), ring(-floor+.026, 0, 0), ring(top-.030, 0, 0), ring(top-.008, .003, .006), ring(top, .010, .020)],
                  white)
    a = [(x, z) for x, z in K.smooth([(w-.022, roof-.030), (w-.055, roof-.012), (0, roof), (-w+.055, roof-.012), (-w+.022, roof-.030)], 6)]
    hole = lambda s, z0: [(x*s, z0 if z < .01 else z) for x, z in [(-w+.030, 0), (w-.030, 0)]+a]
    niche = K.loft('outlet_niche', [[(x, y, z) for x, z in hole(s, 0)] for y, s in ((-.02, 1.), (back-.012, 1.), (back, .97))], shade)
    K.cut(body, niche)
    K.cut(body, K.move(K.revolve('socket', [(0, 0), (.040, 0), (.050, .05), (.050, .2), (0, .2)], shade, 40), (0, .185, top-.055)))
    rim = [(.066*cos(t)+.055, .050+.040*sin(t)) for t in np.linspace(0, 2*pi, 48, endpoint=False)]
    for i in range(6):                                   # the slots of the drip grille, right of the middle
        y = .0165+.0115*i
        half = .066*max(.05, 1-((y+.0027-.050)/.040)**2)**.5
        K.cut(body, K.box('slot', (.055-half, y, -.0035), (.055+half, y+.0055, .01), dark))
    parts = [body]
    for i, (x, col) in enumerate(((-.0515, red), (.0515, blue))):
        tap = K.revolve(f'spout_{i}', [(0, .208), (.0095, .208), (.0110, .212), (.0165, .262), (0, .262)], shade, 28)
        K.join(tap, K.revolve('collar', [(0, .2615), (.0185, .2615), (.0185, .2755), (0, .2755)], col, 28))
        K.move(tap, (x, .052, 0))
        K.join(tap, K.move(K.revolve('arm', [(0, 0), (.0135, 0), (.0135, .053), (0, .053)], shade, 24), (x, .052-.004, .243), (-90, 0, 0)))
        parts.append(tap)
        parts.append(K.box(f'press_{i}', (x-.007, .046, .2757), (x+.007, .058, .3050), steel, .002, 2))
    label = K.material('dispenser_sticker', rough=.45, image=K.TEX/'dispenser_sticker.png')
    parts.append(K.fit_uv(K.box('label', (-.068, back-.0012, .122), (-.036, back-.0002, .181), label), (-.068, .122), (-.036, .181), (0, 2)))
    parts.append(K.box('door_gap', (-w+.012, -.0006, -.075), (w-.012, -.0001, -.072), dark))
    parts.append(K.box('kick', (-w+.012, .012, -floor), (w-.012, depth-.01, -floor+.0198), dark))
    jug = K.MODELS['water_jug'](r=.120, height=.350, red=(.70, .10, .12))[0]
    parts.append(K.move(jug, (0, .185, top-.049+.350), (180, 0, 0)))
    return parts


@K.model
def tea_bucket(size=(.172, .246, .225), top=.345, wide=.019, thick=.0032, lean=11.):
    """Black slops bucket with a white rim, a black strainer lid and a flat white strap for a handle that spans the short side (x) and leans by `lean`
    degrees towards -y. The upper side of the strap is `top` above the floor."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    black, lid = K.material('bucket_black', (.030, .031, .034), .35), K.material('bucket_lid', (.012, .012, .014), .5)
    white = K.material('bucket_white', (.80, .81, .77), .4)
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), .058-d*.6, 12)]
    body = K.loft('bucket', [ring(.0165, 0), ring(.0135, .003), ring(.0040, h-.012), ring(.0040, h-.0105),
                             ring(.0004, h-.0100), ring(0, h-.0085), ring(0, h-.0015), ring(.0012, h), ring(.0045, h),
                             ring(.0055, h-.0012), ring(.0058, h-.0060)], black)
    K.paint(body, white, lambda c, n: c.z > h-.0112 and max(abs(c.x)/a, abs(c.y)/b) > .60 and not (n.z > .7 and c.z < h-.004))
    K.paint(body, lid, lambda c, n: n.z > .7 and c.z < h-.004)
    parts = [body]
    z0, w = h-.0220, a+.0024
    rise = (top-z0)/cos(radians(lean))
    arc = lambda r, x, z: [(x+r*cos(t), z+r*sin(t)) for t in np.linspace(0, pi/2, 9)]
    q = .034
    outer = arc(q, w+thick-q, rise-q)
    inner = arc(q-thick, w+thick-q, rise-q)
    path = [(w+thick, -.008)]+outer+[(-x, z) for x, z in outer[::-1]]+[(-w-thick, -.008), (-w, -.008)]+[(-x, z) for x, z in inner]+inner[::-1]+[(w, -.008)]
    strap = K.extrude('strap', path, -wide/2, wide/2, white, .0004, 1, axes='xzy')
    parts.append(K.move(strap, (0, 0, z0), (lean, 0, 0)))
    for s in (-1, 1):
        hub = K.revolve('hub', [(0, 0), (.0125, 0), (.0125, .0058), (.0110, .0068), (0, .0068)], white, 32)
        K.join(body, K.move(hub, (s*(a-.0062), 0, z0), (0, 90*s, 0)))
    return parts


@K.model
def open_carton(size=(.403, .287, .334), wall=.005):
    """Empty brown shipping box with its four top flaps standing open and slightly splayed outward above the fold crease."""
    x, y, z, zb = size[0]/2, size[1]/2, size[2], .200
    hf, gap = z-zb, .004
    kraft, edge, ink = K.material('box_kraft', (.52, .40, .25), .85), K.material('box_edge', (.38, .28, .17), .9), K.material('box_ink', (.17, .15, .14), .8)
    box = K.box('box', (-x, -y, 0), (x, y, zb), kraft, .0020, 2)
    K.cut(box, K.box('inside', (-x+wall, -y+wall, wall), (x-wall, y-wall, zb+.1), kraft))
    K.paint(box, edge, lambda c, n: c.z > zb-.003 and n.z > .5)
    def flap(name, lo, hi, pos, rot, side_axis):
        f = K.box(name, lo, hi, kraft, .0008, 1)
        K.paint(f, edge, lambda c, n: (c.z > hf-.002 and n.z > .5) or c.z < .002 or abs(getattr(n, side_axis)) > .8)
        return K.move(f, pos, rot)
    parts = [
        box,
        flap('flap_near', (-x+gap, -wall/2, -.001), (x-gap, wall/2, hf), (0, -y+wall/2, zb), (5, 0, 0), 'x'),
        flap('flap_far', (-x+gap, -wall/2, -.001), (x-gap, wall/2, hf), (0, y-wall/2, zb), (-7, 0, 0), 'x'),
        flap('flap_left', (-wall/2, -y+gap, -.001), (wall/2, y-gap, hf), (-x+wall/2, 0, zb), (0, -7, 0), 'y'),
        flap('flap_right', (-wall/2, -y+gap, -.001), (wall/2, y-gap, hf), (x-wall/2, 0, zb), (0, 8, 0), 'y'),
    ]
    bars = [((.095, .045), (.133, .055)), ((.095, .068), (.133, .078)), ((.095, .091), (.133, .101)), ((.095, .0785), (.105, .0905)), ((.123, .0555), (.133, .0675)),
            ((.145, .045), (.155, .101)), ((.1555, .091), (.183, .101)), ((.1555, .068), (.177, .078))]
    for i, (p, q) in enumerate(bars):
        parts.append(K.box(f'print_{i}', (p[0], -y-.0004, p[1]), (q[0], -y-.0001, q[1]), ink))
    parts.append(K.box('seam', (x+.0001, -.02, .004), (x+.0004, .02, zb-.005), K.material('box_tape', (.66, .53, .35), .3)))
    return parts


@K.model
def blue_label_bottle(r=.0340, height=.238):
    """Drinking-water bottle filled to just above its label: clear, ribbed below, with a blue label around the middle and a white cap."""
    pet, blue = K.material('water_pet', (.56, .64, .68), .04, .22), K.material('label_blue', (.035, .10, .56), .3)
    white = K.material('cap_white', (.90, .91, .90), .4)
    prof = [(0, .0045), (r*.55, .0040), (r*.74, 0), (r*.90, .0012), (r*.985, .0070), (r, .0140)]
    for k in range(5):
        z = .026+.017*k
        prof += [(r, z), (r*.968, z+.0035), (r, z+.0070)]
    prof += [(r, .118), (r, .178), (r*.985, .1845), (r*.86, .196), (r*.62, .208), (.0145, .2160), (.0135, .2185), (0, .2185)]
    b = K.revolve('blue_label_bottle', prof, pet, 64)
    K.cut(b, K.revolve('air', [(0, .1855), (r*.93, .1855), (r*.82, .1950), (r*.55, .2070), (.0125, .2135), (0, .2135)], pet, 48))   # filled up to here: the weight sits low
    K.paint(b, blue, lambda c, n: .118 < c.z < .178 and abs(n.z) < .1)
    cap = K.revolve('bottle_cap', [(0, .2180), (.0150, .2180), (.0154, .2190), (.0152, height-.0020), (.0135, height), (0, height)], white, 48)
    K.join(b, cap)
    return [b]
