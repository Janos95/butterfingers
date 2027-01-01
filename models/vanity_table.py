"""a dressing table with make-up, a table with building blocks, a cup on a tray, a pressure cooker, a bin with a spring lid. Built after the glove recordings N21 to N30."""
from math import cos, pi, radians, sin

import numpy as np
from mathutils import Matrix

from models import kit as K

GROUND = -.74


def _ring(line, z, f=1.):
    return [(x*f, y*f, z) for x, y in line]


def _stadium(long, wide, step=.005):
    """Outline of a bar with round ends, its long side along x."""
    r, a = wide/2, (long-wide)/2
    n = max(1, round(2*a/step))
    arc = lambda x, t0: [(x+r*cos(t0+pi*k/14), r*sin(t0+pi*k/14)) for k in range(15)]
    side = [(a-2*a*k/n, r) for k in range(1, n)]
    return arc(a, -pi/2)+side+arc(-a, pi/2)+[(-x, -y) for x, y in side]


@K.model
def kidney_table(ground=GROUND):
    """White dressing table with a kidney shaped top on two white columns and a foot board. Its top is z = 0, the long side along x, the hollow side towards -y; the origin is where the wearer of N21 has it."""
    white, pale = K.material('vanity_table_table_white', (.86, .88, .88), .22), K.material('vanity_table_table_leg', (.80, .81, .80), .4)
    edge = [(-.510, .200), (-.475, .330), (-.385, .425), (-.210, .505), (.000, .535), (.200, .510), (.350, .430), (.445, .300), (.475, .165), (.450, .055), (.355, -.010), (.220, -.005), (.080, .010),
            (-.080, .010), (-.190, -.040), (-.300, -.065), (-.415, -.020), (-.485, .080)]
    line = [(p.x, p.y) for p in K.smooth([(x, y, 0) for x, y in edge], 5, closed=True)][::-1]
    cx, cy = -.01, .24
    parts = [K.extrude('table_top', line, -.022, 0, white, .005, 3), K.extrude('under_top', [(cx+(x-cx)*.86, cy+(y-cy)*.80) for x, y in line], -.060, -.0222, white, .002, 2)]
    for i, x in enumerate((-.26, .24)):
        flute = lambda z, r: [(x+r*(1-.045*abs(sin(9*t)))*cos(t), .24+r*(1-.045*abs(sin(9*t)))*sin(t), z) for t in (2*pi*k/108 for k in range(108))]
        parts.append(K.loft(f'column_{i}', [flute(ground+.0402, .085), flute(-.0602, .100)], pale))
    parts.append(K.extrude('foot_board', [(cx+(x-cx)*.80, cy+(y-cy)*.72) for x, y in line], ground+.0002, ground+.040, white, .003, 2))
    return parts


@K.model
def red_brush(length=.114, r=.0048):
    """Red make-up brush lying along x, its pink hair towards +x: handle, metal ferrule in the middle, a flat fan of hair. The origin is the middle of its axis."""
    red, metal, hair = K.material('vanity_table_brush_red', (.60, .13, .14), .3), K.material('vanity_table_ferrule', (.80, .50, .47), .25, .5), K.material('vanity_table_hair', (.88, .42, .50), .9)
    a, n = length/2, 16
    ring = lambda x, y, z: [(x, y*cos(2*pi*k/n), z*sin(2*pi*k/n)) for k in range(n)]
    body = [ring(-a, .0010, .0010), ring(-a+.0008, .0024, .0024), ring(-a+.004, .0033, .0033), ring(-a+.020, .0042, .0042)]+[ring(x, r, r) for x in np.arange(-a+.036, a-.0285, .005)]
    parts = K.loft('brush', body+[ring(a-.0280, r, r), ring(a-.0278, .0056, .0050), ring(a-.014, .0075, .0056), ring(a-.004, .0086, .0060), ring(a-.0008, .0080, .0054), ring(a, .0050, .0034)], red)
    K.paint(parts, metal, lambda c, m: -a+.052 < c.x < a-.0279)
    K.paint(parts, hair, lambda c, m: c.x > a-.0279)
    return [parts]


@K.model
def black_compact(size=.060, height=.0145):
    """Black powder box, square with round corners and bowed sides, a gold line on its lid. It lies on z = 0."""
    black, gold = K.material('vanity_table_compact_black', (.045, .055, .050), .28), K.material('vanity_table_gold', (.74, .60, .30), .3, .8)
    a = size/2
    line = K.oval(0, 0, a, a, a, 7., 48)
    h = height
    low = K.loft('compact', [_ring(line, 0, .94), _ring(line, .0015, .985), _ring(line, .0050), _ring(line, h-.0040), _ring(line, h-.0018, .975)], black)
    band = K.extrude('gold_line', _in(line, .90), h-.0040, h-.0014, gold)
    lid = K.loft('lid_face', [_ring(line, h-.0040, .865), _ring(line, h-.0010, .865), _ring(line, h, .84)], black)
    return [low, band, lid]


def _in(line, f):
    return [(x*f, y*f) for x, y in line]


@K.model
def eye_tin(r=.0225, height=.0200):
    """Small round black tin with three fields of eye shadow, brown, beige and white. It stands on z = 0."""
    black = K.material('vanity_table_tin_black', (.050, .045, .045), .35)
    body = K.revolve('tin', [(0, 0), (r-.0015, 0), (r, .0012), (r, height-.0010), (r-.0010, height), (r-.0030, height), (r-.0034, height-.0016), (0, height-.0016)], black, 40)
    parts, q = [body], r-.0040
    for i, rgb in enumerate(((.50, .36, .31), (.82, .69, .62), (.90, .85, .82))):
        t0 = 2*pi*i/3+.06
        wedge = [(.0008*cos(t0+1.02), .0008*sin(t0+1.02))]+[(q*cos(t0+1.97*k/14), q*sin(t0+1.97*k/14)) for k in range(15)]
        parts.append(K.extrude(f'shadow_{i}', wedge, height-.0016, height-.0008, K.material(f'vanity_table_shadow_{i}', rgb, .8)))
    return parts


@K.model
def vanity_cube(size=.0311, rgb=(.02, .42, .62)):
    """Painted wooden cube with mesh points every 5 mm. It stands on z = 0."""
    a = size/2
    ob = K.box('cube', (-a, -a, 0), (a, a, size), K.material('vanity_table_blue', rgb, .42), .0009, 1)
    K.bisect(ob, (-a, -a, 0), (a, a, size), .0053)
    return [ob]


@K.model
def wooden_bridge(size=(.068, .0358, .0300), bow=.0105):
    """Bare wooden block, its long side along x, with a half round gate through its foot along y. It stands on z = 0."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    line = [(-x, 0), (-bow, 0)]+[(-bow*cos(t), bow*sin(t)) for t in np.linspace(0, pi, 13)[1:-1]]+[(bow, 0), (x, 0), (x, h), (-x, h)]
    ob = K.extrude('bridge', line, -y, y, K.material('vanity_table_wood', (.84, .68, .49), .55), .0009, 1, axes='xzy')
    K.bisect(ob, (-x, -y, 0), (x, y, h), (.0057, .0060, .0050))
    return [ob]


@K.model
def vanity_hex_cup(foot=.0220, r=.0390, height=.1110, wall=.0024, rgb=(.24, .70, .46)):
    """Green plastic cup with six flat sides, wider at the top. foot and r go to its corners; two flat sides look along x. It stands on z = 0."""
    green = K.material('vanity_table_cup_green', rgb, .4)

    def hexagon(q, z, n=5):
        c = [(q*cos(radians(30+60*k)), q*sin(radians(30+60*k))) for k in range(7)]
        return [(a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n, z) for a, b in zip(c, c[1:]) for k in range(n)]
    side = lambda z: foot+(r-foot)*z/height
    zs = [0, .0010, .012, .024, .036]+list(np.arange(.042, height-.004, .0055))+[height-.0006]
    out = [hexagon(side(z)-(.0010 if z == 0 else 0), z) for z in zs]+[hexagon(r-.0006, height), hexagon(r-wall, height)]
    inner = [hexagon(side(z)-wall*1.1, z) for z in (height-.002, .080, .045, .012)]+[hexagon(side(.004)-wall*1.6, .0040)]
    return [K.loft('cup', out+inner, green)]


@K.model
def vanity_tray(size=(.360, .225), height=.016, rgb=(.40, .55, .52)):
    """Grey-green serving tray with a rim, its long side along x. It lies on z = 0; its floor is 3.5 mm thick."""
    a, b = size[0]/2, size[1]/2
    line = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), .030-d*.6, 6)]
    m = K.material('vanity_tray', rgb, .5)
    return [K.loft('tray', [line(.012, 0), line(.0105, .0012), line(.001, height-.0030), line(0, height-.0018),
                            line(.0008, height), line(.0085, height), line(.0098, height-.0010), line(.0160, .0040),
                            line(.0180, .0035)], m)]


@K.model
def vanity_round_table(r=.262, top=(.88, .89, .89), leg=(.70, .55, .36), ground=-.50, thick=.020, legs=4):
    """Round table with thin slanting legs; its top is z = 0."""
    a, b = K.material('vanity_table_round_top', top, .3), K.material('vanity_table_round_leg', leg, .5)
    parts = [K.revolve('top', [(0, -thick), (r-.004, -thick), (r, -thick+.004), (r, -.004), (r-.004, 0), (0, 0)], a, 96),
             K.revolve('ring', [(0, -thick-.030), (r*.62, -thick-.030), (r*.62, -thick-.0002), (0, -thick-.0002)], b, 48)]
    for k in range(legs):
        t = 2*pi*(k+.5)/legs
        parts.append(K.sweep(f'leg_{k}', [(.50*r*cos(t), .50*r*sin(t), -thick-.0302), (.88*r*cos(t), .88*r*sin(t), ground+.0002)], K.circle(.013, 12), b))
    return parts


@K.model
def vanity_cooker(height=.205, r=.137, bore=.1135):
    """Electric pressure cooker without its lid: steel body, black ring and two ears at the top, a dark pot in it. It stands on z = 0, the ears along x; its rim is at `height`."""
    steel = K.material('vanity_table_steel', (.62, .63, .64), .35, .7)
    black, pot = K.material('vanity_table_cooker_black', (.035, .035, .040), .35), K.material('vanity_table_pot', (.075, .055, .050), .4)
    h = height
    body = K.revolve('body', [(0, .004), (.105, .004), (.118, .012), (.122, .030), (.124, h-.055), (r-.005, h-.045),
                              (r-.001, h-.040), (r, h-.030), (r, h-.004), (r-.004, h), (bore+.002, h), (bore, h-.002),
                              (bore-.002, .060), (bore-.020, .045), (0, .043)], steel, 72)
    K.paint(body, black, lambda c, m: c.z > h-.050 or c.z < .028)
    K.paint(body, pot, lambda c, m: (c.x*m.x+c.y*m.y < 0 and .02 < c.z < h-.001) or (m.z > .3 and .040 < c.z < .065))
    ear = lambda s: K.extrude(f'ear_{s}',
                              [(s*x, y) for x, y in ((r-.006, -.036), (r+.026, -.026), (r+.029, -.018), (r+.029, .018), (r+.026, .026), (r-.006, .036))][::s],
                              h-.040, h-.016, black, .003, 2)
    panel = K.box('panel', (-.045, -.1262, .045), (.045, -.110, .135), black, .003, 2)
    return [body, ear(1), ear(-1), panel, K.box('feet', (-.07, -.07, 0), (.07, .07, .0045), black)]


@K.model
def black_cooker_lid(r=.137, plug=.1000, wide=.0677, long=.112):
    """Lid of the pressure cooker: black rim, chrome dome, a black slab with the steam valve towards -y and the knob, a thick bar with round ends along x. z = 0 is the
    plane that rests on the cooker's rim; the plug under it goes 8 mm into the pot."""
    chrome = K.material('vanity_table_chrome', (.70, .73, .76), .18, .8)
    black, matt = K.material('vanity_table_lid_black', (.030, .030, .034), .3), K.material('vanity_table_knob', (.060, .062, .068), .5)
    grey = K.material('vanity_table_valve', (.25, .25, .26), .4)
    lid = K.revolve('lid', [(0, -.008), (plug-.003, -.008), (plug, -.005), (plug, 0), (r-.004, 0), (r, .004), (r, .013),
                            (r-.005, .020), (r-.014, .0235), (r-.018, .0240), (.095, .0310), (.060, .0350),
                            (0, .0360)], black, 72)
    K.paint(lid, chrome, lambda c, m: m.z > .1 and (c.x*c.x+c.y*c.y)**.5 < r-.017)
    slab = K.extrude('slab',
                     [(-.034, -.146), (-.024, -.153), (.024, -.153), (.034, -.146), (.036, .030), (.020, .046), (-.020, .046), (-.036, .030)],
                     .0060, .0400, black, .004, 2)
    line = _stadium(long, wide)
    shift = lambda q: [(x, y+.010, z) for x, y, z in q]
    knob = K.loft('knob', [shift(_ring(line, z, f)) for z, f in ((.0390, .95), (.0405, .98),
            (.0430, 1.))]+[shift(_ring(line, z)) for z in np.arange(.0480, .0700,
            .0050)]+[shift(_ring(line, z, f)) for z, f in ((.0720, 1.), (.0760, .96), (.0785, .86), (.0798, .60),
            (.0800, .3))], matt)
    valve = K.revolve('valve', [(0, .0390), (.0130, .0390), (.0130, .0440), (.0090, .0460), (.0090, .0530), (.0070, .0550), (0, .0550)], grey, 24)
    return [lid, slab, knob, K.move(valve, (.012, -.115, 0))]


@K.model
def vanity_basket(lift=.036):
    """White tub with a red lining turned down over its rim, half full of building blocks (fixed): toy_basket in the size of N22, its blocks `lift` higher."""
    from models.storage import toy_basket
    foot = .088
    tub, *pile = toy_basket(r=.1000, height=.188, foot=foot, cuff=.078)
    bed = K.revolve('bed',
                    [(0, .0130), (foot-.0135, .0130), (foot-.0125, .0150), (foot-.0125, .008+lift), (foot-.0150, .012+lift), (0, .012+lift)],
                    K.material('lining_red'), 48)
    return [tub, bed]+[K.move(p, (0, 0, lift)) for p in pile]


@K.model
def press_bin(height=.485, stop=98.):
    """Tall cream bin whose lid jumps open when the grey button at its front is pressed. Origin on the floor under the middle of the rim, button and front towards -y, hinge at y = +.120.
    'lid': 0 shut; 'button': a slide, way down in m."""
    cream, grey = K.material('vanity_table_bin', (.82, .80, .66), .42), K.material('vanity_table_button', (.42, .44, .43), .45)
    card = K.material('vanity_table_bin_paper', (.50, .40, .28), .85)
    line = lambda i, z, r=.050: [(x, y, z) for x, y in K.rounded_rect((-.120+i, -.1420+i), (.120-i, .1420-i), max(.012, r-i), 8)]
    tub = K.loft('tub', [line(.024, 0), line(.021, .004), line(.0025, height-.016), line(0, height-.013), line(0, height-.001), line(.001, height)], cream)
    K.cut(tub, K.loft('hollow', [line(.030, .014), line(.0095, height-.014), line(.0085, height+.01)], cream))
    ledge = K.box('ledge', (-.044, -.1880, height-.046), (.044, -.1405, height-.0215), cream, .003, 2)
    K.join(tub, ledge)
    paper = K.box('paper', (-.060, -.075, .0142), (.040, .030, .090), card, .004, 2)
    top = [(x, y) for x, y in K.rounded_rect((-.1195, -.2540), (.1195, -.0030), .048, 8)]       # around the hinge
    shut = lambda i, z: [(x*(1-i/.12), -.132+(y+.132)*(1-i/.13), z) for x, y in top]
    lid = K.loft('lid', [shut(.0015, .0012), shut(0, .0025), shut(0, .0095), shut(.0025, .0120), shut(.020, .0138), shut(.055, .0145)], cream)
    button = K.box('button', (-.036, -.1860, -.0100), (.036, -.1470, .0045), grey, .0018, 2)
    K.bisect(button, (-.036, -.1860, -.0100), (.036, -.1470, .0045), .006)
    button.location = (0, 0, height)
    return [tub, paper, lid, button], {'lid': K.hinged(lid, (0, .1200, height), (0, radians(stop)), 0., (-1., 0., 0.)),
            'button': dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0100], q0=0.)}


@K.model
def cloth_desk(size=(1.20, .60), height=.74, drop=.09):
    """White wooden table under a yellow-green cloth that hangs down a little. Origin on the floor."""
    a, b = size[0]/2, size[1]/2
    cloth, wood = K.material('vanity_table_green_cloth', (.60, .64, .20), .85), K.material('vanity_table_white_wood', (.84, .82, .78), .5)
    top = K.box('cloth', (-a, -b, height-drop), (a, b, height), cloth, .004, 2)
    K.cut(top, K.box('under', (-a+.006, -b+.006, height-drop-.01), (a-.006, b-.006, height-.030), wood))
    return [top]+[K.box(f'leg_{i}', (sx*(a-.045)-.025, sy*(b-.045)-.025, 0),
                        (sx*(a-.045)+.025, sy*(b-.045)+.025, height-.0302), wood, .003,
                        1) for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]


@K.model
def swivel_dustpan(width=.245, depth=.215, wall=.070, pole=.480, r=.0100, stop=97.):
    """Green lobby dustpan whose steel pole swivels on the pan. Origin on the floor under the swivel at the pan's back; the pan reaches to -x, the fallen pole lies along +x.
    'pole': 0 lying, 3 degrees below level with its end on the floor, 93 upright; its grip is a bar across the end."""
    teal, steel = K.material('vanity_table_pan', (.16, .60, .46), .35), K.material('vanity_table_pole', (.72, .74, .76), .28, .85)
    label = K.material('vanity_table_pan_label', (.80, .88, .85), .5)
    hy, t, z0 = width/2, .0035, .040
    line = lambda d: [(-.016-depth+d, -hy+d), (-.016-.022, -hy+d), (-.016-d, -hy+.022), (-.016-d, hy-.022), (-.016-.022, hy-d), (-.016-depth+d, hy-d)]
    pan = K.extrude('pan', line(0), 0, wall, teal)
    K.cut(pan, K.extrude('hollow', line(t), t, wall+.1, teal))
    K.cut(pan, K.extrude('slope', [(-.30, .010), (-.150, .026), (-.050, wall-.002), (-.050, wall+.1), (-.30, wall+.1)], -hy-.02, hy+.02, teal, axes='xzy'))
    for s in (-1, 1):                                    # the two ears that carry the pole
        K.join(pan, K.box('ear', (-.0170, s*.0185-.0035, .010), (.0120, s*.0185+.0035, z0+.014), teal, .002, 2))
    tag = K.box('label', (-.150, -.035, t), (-.090, .035, t+.0006), label)
    ring = lambda x, q: [(x, q*cos(a), q*sin(a)) for a in [2*pi*k/20 for k in range(20)]]
    shaft = K.loft('pole', [ring(x, r) for x in [-.004, .02, .10, .20, *np.arange(.285, .4445, .0053), .455]], steel)
    grip = K.sweep('grip',
                   [(pole+.004, -.060, 0), (pole+.012, -.030, 0), (pole+.014, 0, 0), (pole+.012, .030, 0), (pole+.004, .060, 0)],
                   K.circle(.0115, 14), teal)
    K.join(grip, K.loft('collar', [ring(pole-.045, .0125), ring(pole-.010, .0140), ring(pole+.010, .0110)], teal))
    K.join(shaft, grip)
    shaft.data.transform(Matrix.Rotation(radians(3.05), 4, 'Y'))
    return [pan, tag, shaft], {'pole': K.hinged(shaft, (0, 0, z0), (0, radians(stop)), 0., (0., -1., 0.))}
