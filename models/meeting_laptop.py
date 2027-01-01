"""The grey meeting room of the TRI recordings of August 2023, where the arm stands at the round end of a long white table, and what lay on it: a laptop with a lid that turns, cups, bottles, toys."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.motions import _items, _toy


def _keys(path):
    """Upper side of the laptop's base, 345 x 224 mm, front edge at the bottom: black palm rest, touch pad, keys, two rows of tiny holes."""
    w, h = 1380, 896
    im = Image.new('RGB', (w, h), (26, 27, 29))
    d = ImageDraw.Draw(im)
    d.rectangle([400, 520, 980, 880], fill=(31, 32, 34), outline=(52, 53, 56), width=3)
    y = 105
    for r, (n, high) in enumerate(((14, 40), (14, 62), (14, 62), (13, 62), (12, 62), (8, 62))):
        a, step = 170, 1040/n
        for i in range(n):
            x0, x1 = a+i*step, a+(i+1)*step-9
            if r == 5 and i == 3:
                x1 += 2*step
            if r == 5 and i in (4, 5):
                continue
            d.rounded_rectangle([x0, y, x1, y+high-8], 6, fill=(13, 13, 14), outline=(44, 45, 48), width=2)
            d.rectangle([x0+12, y+12, x0+24, y+20], fill=(120, 122, 126))
        y += high
    for x in (60, 1262):
        for i in range(12):
            for j in range(60):
                d.point((x+i*5, 110+j*6), fill=(8, 8, 8))
    im.save(path)
    return path


def _dell(path):
    """Back of the lid, 345 x 226 mm: brushed silver, the ring with four letters in its middle, darker."""
    w, h = 1380, 904
    g = 176+3*np.random.default_rng(5).normal(size=(h, 1))
    im = Image.fromarray(np.uint8(np.clip(np.repeat(np.repeat(g, w, 1)[..., None], 3, 2)*[.985, 1., 1.015], 0, 255)))
    d = ImageDraw.Draw(im)
    x, y, r, ink = w/2, h/2, 66, (96, 98, 102)
    d.ellipse([x-r, y-r, x+r, y+r], outline=ink, width=9)
    d.text((x, y), 'DELL', fill=ink, font=ImageFont.load_default(44), anchor='mm', stroke_width=2, stroke_fill=ink)
    im.rotate(180).save(path)                          # it reads upright from behind when the lid stands open
    return path


@K.model
def silver_laptop(width=.3447, deep=.2300, base=.0112, lid=.0056, q0=112.4, back=.0060, fixed=False):
    """Laptop 345 x 230 x 18 mm, silver outside, black inside. Origin under the middle of its front edge, the hinge at +y. The lid is the hinged part 'lid': 0 degrees is shut, 112 as in the
    recording. It lies .6 mm above the base, as on its rubber rim. fixed: the lid stands at q0 and does not turn."""
    silver, black = K.material('laptop_silver', (.68, .69, .70), .38, .5), K.material('laptop_black', (.045, .046, .050), .5)
    screen = K.material('laptop_screen', (.012, .013, .015), .12)
    keys = K.material('laptop_keys', rough=.5, image=_keys(K.TEX/'counter_keys.png'))
    back_side = K.material('laptop_back', rough=.42, image=_dell(K.TEX/'counter_dell.png'))
    w, y1 = width/2, deep-back
    ring = K.rounded_rect((-w, 0), (w, y1), .0075, 6)
    body = K.extrude('laptop_base', ring, .0008, base, silver, .0012, 2)
    K.fit_uv(body, (-w, 0), (w, y1))
    K.paint(body, keys, lambda c, n: n.z > .9)
    feet = [K.box(f'foot_{i}', (-w+.03, y, .0002), (w-.03, y+.008, .0010), black, 0) for i, y in enumerate((.020, y1-.030))]
    bar = K.move(K.revolve('laptop_bar', [(0, -w+.045), (.0048, -w+.045), (.0048, w-.045), (0, w-.045)], black, 20), (0, y1+.0065, .0058), (0, 90, 0))
    top = K.extrude('lid', K.rounded_rect((-w, -y1), (w, 0), .0075, 6), .0006, .0006+lid, silver, .0010, 2)
    K.fit_uv(top, (-w, -y1), (w, 0), flip=False)
    K.paint(top, back_side, lambda c, n: n.z > .9)
    K.paint(top, screen, lambda c, n: n.z < -.5)
    if fixed:
        return [body, *feet, bar, K.move(top, (0, y1+.0010, base), (-q0, 0, 0))]
    return [body, *feet, bar, top], {'lid': K.hinged(top, (0, y1+.0010, base), (0, radians(135)), radians(q0), (-1., 0., 0.))}


@K.model
def black_tumbler(foot=.0320, r=.0395, height=.148):
    """Black steel tumbler with a clear lid; one closed piece."""
    black, clear = K.material('tumbler_black', (.022, .023, .026), .42), K.material('tumbler_lid', (.30, .31, .32), .15)
    steel = K.material('tumbler_steel', (.60, .61, .62), .25, .8)
    h = height-.010
    t = K.revolve('tumbler', [(0, .0002), (foot-.002, .0002), (foot, .0022), (r-.0010, h-.012), (r, h-.004), (r-.0008, h),
                              (r-.0012, h+.0004), (r-.0014, h+.008), (r-.003, height), (r-.007, height), (r-.0085, h+.0035),
                              (0, h+.0035)], black, 56)
    K.paint(t, steel, lambda c, n: h-.004 < c.z < h+.0003 and n.z > -.5 and np.hypot(c.x, c.y) > r-.003)
    return [K.paint(t, clear, lambda c, n: c.z > h+.0003)]


@K.model
def yeti(r=.0440, height=.272):
    """Tan steel bottle with a screw cap and a chug cap; the carrying loop is left out."""
    tan, cap = K.material('yeti_tan', (.80, .65, .45), .55), K.material('yeti_cap', (.82, .67, .47), .4)
    b = K.revolve('yeti', [(0, .0002), (r-.003, .0002), (r, .003), (r, .010), (r-.0006, .0106), (r-.0006, .0114), (r, .012),
                           (r, .178), (r-.004, .190), (.034, .198), (.032, .200), (.0355, .202), (.0355, .232),
                           (.0335, .236),
                           (.0215, .238), (.0200, .241), (.0230, .244), (.0230, .266), (.0195, height), (0, height)], tan, 56)
    return [K.paint(b, cap, lambda c, n: c.z > .200)]


@K.model
def small_spray(r=.0232, height=.158, cap=.0140):
    """Small spray bottle: dark blue below, a pale label, violet-blue collar, white pump and cap."""
    dark, label = K.material('spray_ink', (.045, .05, .16), .3), K.material('spray_pale', (.62, .66, .74), .5)
    violet, white = K.material('spray_violet', (.16, .15, .62), .35), K.material('spray_cap', (.84, .85, .86), .35)
    z = height
    s = K.revolve('spray', [(0, .0002), (r-.002, .0002), (r, .0022), (r, .026), (r, .080), (r-.001, .088), (.0165, .0965),
                            (.0165, .1000), (.0172, .1002), (.0172, .1135), (cap, .1140), (cap, z-.0025), (cap-.0025, z),
                            (0, z)], dark, 48)
    K.paint(s, label, lambda c, n: .026 < c.z < .080 and n.z < .5)
    K.paint(s, violet, lambda c, n: .0965 < c.z < .1138)
    return [K.paint(s, white, lambda c, n: c.z > .1138)]


def _yeti_sign(path):
    im = Image.new('RGB', (500, 200), (222, 222, 220))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8, 8, 492, 192], 26, outline=(20, 20, 22), width=12)
    d.text((250, 100), 'YETI', fill=(20, 20, 22), font=ImageFont.load_default(130), anchor='mm', stroke_width=7, stroke_fill=(20, 20, 22))
    im.save(path)
    return path


def _heap(name, a, b, height, mat, seed, n=40):
    """Crumpled paper or plastic: a closed lump with folds, flat below."""
    g = np.random.default_rng(seed)
    f = [(k, *g.uniform(0, 2*pi, 2), g.uniform(.4, 1)) for k in (2, 3, 5, 7, 9)]
    wave = lambda t, u: sum(w/k**.6*sin(k*t+p+3.*u*sin(q)) for k, p, q, w in f)
    loops = []
    for u in np.linspace(0, 1, 9):
        rad, z = cos(u*pi/2*.93)**.75, sin(u*pi/2)
        loops.append([(a*rad*(1+.16*wave(t, u))*cos(t), b*rad*(1+.16*wave(t, u))*sin(t),
                       .0003+height*z*(1+.13*wave(t+1, u)*(u > 0))) for t in (2*pi*k/n for k in range(n))])
    return K.loft(name, loops, mat)


@K.model
def white_grey_room(things=(), heaps=(), sign=None, ground=-.74, h=1.75, wood=False):
    """Meeting room with a long white table, the arm at its round end. x, y are the robot's, z = 0 the table's top. Grey walls, a white board on the right (-y), black screens at the far end, chairs, no window.
    `things`: small things that stay where they are (motions._items). heaps: (x, y, yaw, a, b, height). sign: (x, y, yaw) of the sticker."""
    white, dark = K.material('table_white', (.86, .86, .85), .28), K.material('carpet_dark', (.022, .022, .024), .95)
    grey = K.material('leg_dark', (.10, .10, .11), .5)
    near = [(.700, -.515), (.520, -.508), (.430, -.488), (.360, -.450), (.310, -.385), (.275, -.300), (.250, -.220),
            (.232, -.130), (.222, 0), (.227, .110), (.240, .210), (.262, .310), (.290, .400), (.335, .475), (.400, .530),
            (.500, .565), (.700, .585)]
    line = [(p[0], p[1]) for p in K.smooth([(x, y, 0) for x, y in near], 4)]
    parts = [K.extrude('table', [(3.55, .60), *line[::-1], (3.55, -.52), (3.62, -.40), (3.64, .04), (3.62, .48)], -.030, 0, white, .004, 2)]
    parts += [K.box(f'pillar_{i}', (x, -.16, ground+.0002), (x+.5, .24, -.0302), grey, .01, 2) for i, x in enumerate((.95, 2.6))]
    parts += _items(things)
    paper = K.material('crumpled_white', (.84, .84, .83), .75)
    parts += [K.move(_heap(f'heap_{i}', a, b, z, paper, 3+i), (x, y, 0), (0, 0, yaw)) for i, (x, y, yaw, a, b, z) in enumerate(heaps)]
    if sign:
        s = K.fit_uv(K.box('sign', (-.050, -.020, .0002), (.050, .020, .0006),
                           K.material('yeti_sign', rough=.5, image=_yeti_sign(K.TEX/'counter_yeti_sign.png'))), (-.05,
                           -.02), (.05, .02))
        parts.append(K.move(s, sign[:2]+(0,), (0, 0, sign[2])))
    wall, trim = K.material('wall_slate', (.33, .37, .40), .85), K.material('board_white', (.80, .82, .84), .25)
    X0, X1, Y0, Y1 = -2.0, 4.15, -1.90, 1.90
    box = lambda n, lo, hi, m, *r: K.box(n, lo, hi, m, *r)
    parts += [box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), dark),
              box('wall_right', (X0, Y0-.1, ground), (X1, Y0, h), wall),
              box('wall_left', (X0, Y1, ground), (X1, Y1+.1, h), wall),
              box('wall_near', (X0-.1, Y0-.1, ground), (X0-.0003, Y1+.1, h), wall), box('wall_far', (X1+.0003, Y0-.1, ground), (X1+.1, Y1+.1, h), wall),
              box('ceiling', (X0-.1, Y0-.1, h+.0003), (X1+.1, Y1+.1, h+.08), K.material('lab_ceiling', (.86, .86, .85), .9))]
    black = K.material('screen_black', (.012, .013, .016), .2)
    parts += [box('board', (-.6, Y0+.0003, .10), (3.1, Y0+.018, 1.35), trim, .003, 1),
              box('board_shelf', (2.0, Y0+.0185, .075), (3.0, Y0+.075, .098), K.material('board_alu', (.55, .56, .58), .35, .6)),
              box('screen_a', (X1-.05, .72, .42), (X1-.0003, 1.76, 1.20), black, .004, 1),
              box('screen_b', (X1-.05, -.55, .42), (X1-.0003, .60, 1.20), black, .004, 1),
              box('shelf_arm', (-.25, Y1-.30, .58), (.17, Y1-.0003, .60), black, .003, 1),
              box('shelf_box', (-.12, Y1-.24, .601), (.12, Y1-.06, .655), black, .006, 2)]
    mesh, steel = K.material('chair_mesh', (.27, .28, .27), .85), K.material('chair_dark', (.05, .05, .055), .5)
    for i, (x, y, yaw) in enumerate(((1.75, 1.12, 0), (2.45, 1.12, 0), (3.15, 1.12, 0), (1.9, -1.12, 180), (2.9, -1.12, 180))):
        p = [K.box(f'c{i}back', (-.22, .20, -.20), (.22, .235, .24), mesh, .012, 3),
             K.box(f'c{i}seat', (-.23, -.22, -.30), (.23, .20, -.25), steel, .012, 3),
             K.box(f'c{i}post', (-.03, .19, -.27), (.03, .1995, -.02), steel),
             K.box(f'c{i}leg', (-.025, -.03, ground+.05), (.025, .02, -.3002), steel),
             K.box(f'c{i}foot', (-.26, -.03, ground+.0003), (.26, .02, ground+.0498), steel)]
        parts += [K.move(o, (x, y, 0), (0, 0, yaw)) for o in p]
    orange = K.material('clamp_orange', (.80, .17, .04), .45)
    parts += [box('breadboard', (.105, -.33, .135), (.150, .24, .150), K.material('breadboard', (.03, .03, .034), .5), .002, 1)]
    for i, y in enumerate((-.13, .06)):
        parts += [box(f'clamp_{i}', (.1505, y-.012, .010), (.196, y+.012, .150), steel, .003, 1),
                  box(f'clamp_{i}b', (.1965, y-.010, .0003), (.262, y+.010, .016), steel, .003, 1),
                  box(f'clamp_{i}h', (.155, y-.014, .1503), (.195, y+.014, .162), orange, .003, 1)]
    slate = [K.box('slate', (0, 0, .197), (.215, .34, .209), K.material('slate_white', (.78, .78, .82), .5), .003,
                   1)]+[K.box(f'slate_{i}', (a, b, .2093), (a+.012, b+.065, .221),
                   K.material('slate_bar', (.45, .46, .48), .35, .6), .001,
                   1) for i, (a, b) in enumerate(((.05, .06), (.10, .17), (.18, .05)))]
    parts += [K.move(o, (.140, .100, 0), (0, 0, 76)) for o in slate]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    return parts+[box(f'lamp_{i}', (a, b, h-.04), (a+.6, b+.6, h-.0005), lamp) for i, (a, b) in enumerate(((.5, -.3), (2.2, -.3)))]


@K.model
def far_things():
    """At the far part of the table: a small screen on a foot with its keyboard, a round black conference speaker, a cable box. One piece each, z = 0 the table's top."""
    black, dull = K.material('device_black', (.025, .026, .029), .4), K.material('device_dull', (.06, .062, .068), .6)
    screen = [K.box('screen_foot', (-.10, -.09, .0003), (.10, .09, .014), black, .003, 1),
              K.move(K.box('screen', (-.17, -.009, 0), (.17, .009, .20), black, .004, 2), (0, .02, .0350), (-18, 0, 0)),
              K.box('screen_neck', (-.03, .012, .0143), (.03, .05, .0330), black)]
    keys = [K.box('keys', (-.15, -.05, .0003), (.15, .05, .013), dull, .003, 1)]
    out = [K.move(o, (1.72, .17, 0), (0, 0, 70)) for o in screen]+[K.move(o, (1.60, .36, 0), (0, 0, 40)) for o in keys]
    out.append(K.move(K.extrude('speaker', K.oval(0, 0, .19, .10, .10, 2.5, 48), .0003, .085, black, .008, 2), (2.30, .05, 0), (0, 0, 80)))
    out.append(K.move(K.box('cable_box', (-.07, -.04, .0003), (.07, .04, .045), dull, .004, 1), (1.93, -.03, 0), (0, 0, 20)))
    return out


@K.model
def block_bowl(r=.0760, foot=.050, height=.055, wall=.0025):
    """White plastic bowl with wooden blocks in it, all one body."""
    white = K.material('bowl_white', (.86, .86, .85), .4)
    parts = [K.revolve('bowl', [(0, .0002), (foot, .0002), (r-.004, height-.004), (r, height-.003), (r, height),
                                (r-.004-wall, height), (foot-wall, .0032), (0, .0032)], white, 64)]
    for i, (x, y, yaw, size, z, rgb) in enumerate(((-.022, -.018, 20, (.055, .028, .028), .006, 'blue'),
            (.016, .012, 65, (.055, .028, .028), .006, 'yellow'), (-.012, .024, 10, (.030, .030, .030), .0345, 'red'),
            (-.030, .012, 65, (.040, .028, .028), .006, 'yellow'), (.020, -.020, 30, (.050, .028, .026), .0345, 'red'))):
        parts.append(K.move(K.box(f'toy_{i}', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), _toy(rgb), .001, 1), (x, y, z), (0, 0, yaw)))
    return parts


@K.model
def grey_corner_room(things=(), cloth=None, ground=-.74, h=1.75, turn=62.):
    """The same grey meeting room seen from its long table's other corner: the table runs away from the arm to the left by `turn` degrees. x, y are the robot's, z = 0 the table's top. White boards on the
    right wall, a screen at the far end, a glass door behind the arm on the right. cloth: (x, y, yaw, a, b, height) of a dark crumpled cloth."""
    white, dark = K.material('table_white', (.86, .86, .85), .28), K.material('carpet_dark', (.022, .022, .024), .95)
    grey = K.material('leg_dark', (.10, .10, .11), .5)
    side = [(.278, .260), (.205, .130), (.162, .040), (.156, -.050), (.172, -.145), (.218, -.250), (.300, -.370),
            (.400, -.470), (.520, -.545), (.660, -.590), (.800, -.602), (.950, -.592), (1.100, -.540), (1.220, -.445),
            (1.340, -.320), (1.580, .030), (1.850, .600)]
    line = [(p[0], p[1]) for p in K.smooth([(x, y, 0) for x, y in side], 4)]
    parts = [K.extrude('table', [*line, (2.42, 1.75), (2.86, 2.62), (1.74, 3.22)], -.030, 0, white, .004, 2)]
    parts += _items(things)
    if cloth:
        x, y, yaw, a, b, z = cloth
        parts.append(K.move(_heap('cloth', a, b, z, K.material('cloth_black', (.050, .052, .060), .95), 5), (x, y, 0), (0, 0, yaw)))
    wall, trim = K.material('wall_slate', (.33, .37, .40), .85), K.material('board_white', (.80, .82, .84), .25)
    steel = K.material('chair_dark', (.05, .05, .055), .5)
    black, red = K.material('screen_black', (.012, .013, .016), .2), K.material('bin_red', (.50, .03, .03), .5)
    glass, mesh = K.material('door_glass', (.17, .21, .25), .15), K.material('chair_mesh', (.27, .28, .27), .85)
    X0, X1, Y0, Y1 = -1.80, 4.0, -2.45, 1.32
    room = [K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), dark),
            K.box('wall_right', (X0, Y0-.1, ground), (X1, Y0, h), wall),
            K.box('wall_left', (X0, Y1, ground), (X1, Y1+.1, h), wall),
            K.box('wall_near', (X0-.1, Y0-.1, ground), (X0-.0003, Y1+.1, h), wall), K.box('wall_far', (X1+.0003, Y0-.1, ground), (X1+.1, Y1+.1, h), wall),
            K.box('ceiling', (X0-.1, Y0-.1, h+.0003), (X1+.1, Y1+.1, h+.08), K.material('lab_ceiling', (.86, .86, .85), .9)),
            K.box('board', (-.55, Y0+.0003, .16), (3.4, Y0+.018, 1.45), trim, .003, 1),
            K.box('board_shelf', (-.45, Y0+.0185, .10), (3.3, Y0+.075, .13), K.material('board_alu', (.55, .56, .58), .35, .6)),
            K.box('tv', (X1-.05, -.70, .30), (X1-.0003, .75, 1.10), black, .004, 1),
            K.box('door', (X0+.0003, -2.30, ground+.03), (X0+.03, -1.10, 1.40), glass),
            K.box('bin', (-1.10, -1.95, ground+.0003), (-.70, -1.55, -.08), red, .01, 2)]
    for i, (x, y, yaw) in enumerate(((.95, -1.35, 180), (2.3, -1.35, 180), (2.1, .78, 0), (2.9, .78, 0))):
        p = [K.box(f'c{i}back', (-.22, .20, -.20), (.22, .235, .24), mesh, .012, 3),
             K.box(f'c{i}seat', (-.23, -.22, -.30), (.23, .20, -.25), steel, .012, 3),
             K.box(f'c{i}post', (-.03, .19, -.27), (.03, .1995, -.02), steel),
             K.box(f'c{i}leg', (-.025, -.03, ground+.05), (.025, .02, -.3002), steel),
             K.box(f'c{i}foot', (-.26, -.03, ground+.0003), (.26, .02, ground+.0498), steel)]
        room += [K.move(o, (x, y, 0), (0, 0, yaw)) for o in p]
    room += [K.box(f'pillar_{i}', (x, -.95, ground+.0002), (x+.4, -.55, -.0302), grey, .01, 2) for i, x in enumerate((.8, 2.4))]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    room += [K.box(f'lamp_{i}', (a, b, h-.04), (a+.6, b+.6, h-.0005), lamp) for i, (a, b) in enumerate(((0, -.9), (1.8, -.9)))]
    return parts+[K.move(o, (0, 0, 0), (0, 0, turn)) for o in room]
