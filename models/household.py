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


def _smooth4(rows, n=4):
    """K.smooth for rows of four numbers."""
    return [(*p, *q) for p, q in zip(K.smooth([r[:2] for r in rows], n), K.smooth([r[2:] for r in rows], n))]


def _light_wood(path):
    """Pale straight-grained wood."""
    n = 1024
    return T._save(path, T._mix([.70, .55, .37], [.88, .75, .56], np.clip(.2+.9*(T._noise(n, n, (220, 3), 4)-.2), 0, 1)))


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
