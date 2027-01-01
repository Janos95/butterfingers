"""The garage laundry of TRI+52ca9b6a+2023-12-07-17h-26m-20s: a white dryer with a big side-hinged door, water heaters, a plastic sink, shelves, a stool.

Both models have their origin in the hinge at the top front corner of the dryer's door; x runs right along the dryer's front, y into the dryer, z up. The floor is at `ground`."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


def _turned(name, profile, mat, at, n=64):
    return K.move(K.revolve(name, profile, mat, n), at, (90, 0, 0))

GROUND = -.861
SLOPE = .49                                                # the shoulder above the front rises 58 mm over 118


def _grid(lo, hi, n):
    return [lo+(hi-lo)*i/n for i in range(n+1)]


def _sheared(ob):
    for v in ob.data.vertices:
        v.co.z += SLOPE*v.co.y
    return ob


@K.model
def neptune_dryer(q0=119.9, limit=2.2):
    """White front loader dryer, 654 mm wide. Its door is a flat plate of 565 x 425 mm with a sloped shoulder on top (118 mm deep, its rear edge hollowed as a grip) and a round bulge inside.
    Joint `door`: 0 shut, opens to the right; q0 in degrees."""
    white, inner = K.material('nd_white', (.90, .905, .90), .28), K.material('nd_inner', (.80, .80, .785), .4)
    rubber = K.material('nd_ring', (.34, .345, .35), .5)
    drum, steel = K.material('nd_drum', (.20, .205, .21), .35, .4), K.material('nd_steel', (.62, .63, .64), .25, .9)
    print_, dark = K.material('nd_print', (.55, .56, .57), .5), K.material('nd_dark', (.05, .05, .055), .4)
    cloth, paper = K.material('nd_cloth', (.88, .89, .91), .95), K.material('nd_paper', (.86, .86, .84), .6)
    orange = K.material('nd_orange', (.90, .32, .08), .6)
    blue, pink = K.material('nd_blue', (.10, .45, .70), .5), K.material('nd_pink', (.90, .28, .36), .5)
    X0, X1 = -.617, .037
    side = [(0, GROUND+.012), (0, 0), (.118, .118*SLOPE), (.150, .069), (.270, .081), (.700, .083), (.700, GROUND+.012)]
    body = K.bevel(K.loft('dryer_body', [[(x, y, z) for y, z in side] for x in (X0, X1)], white), .010, 3)
    # the hollow the door shuts into, then the round mouth
    top = [(-.5690, -.05), (.0040, -.05), (.0040, .002), (-.0275, .1215), (-.5440, .1215), (-.5690, .002)]
    K.cut(body, K.extrude('hollow', K.rounded_rect((-.5690, -.05), (.0040, .1330), .004, 2), -.4290, -.012, inner))
    K.cut(body, _sheared(K.extrude('shoulder', top, -.045, .06, inner)))
    K.cut(body, _turned('mouth', [(0, .02), (.215, .02), (.215, -.030), (.232, -.032), (.232, -.400), (0, -.400)], drum, (-.2825, .1325, -.2230), 72))
    parts = [body]
    parts.append(_turned('gasket', [(.2150, .001), (.2150, -.025), (.2000, -.025), (.2000, .001)], rubber, (-.2825, .1325, -.2230), 72))
    g = np.random.default_rng(5)
    wash = K.revolve('clothes', [(0, 0), (.150, 0), (.165, .02), (.150, .055), (.115, .085), (.065, .105), (0, .112)], cloth, 40)
    for v in wash.data.vertices:
        if v.co.z > .01:
            a = np.arctan2(v.co.y, v.co.x)
            v.co.z *= 1+.22*sin(3*a+v.co.x*40)+.12*sin(7*a+1)
    parts.append(K.move(wash, (-.265, .325, -.4180)))
    parts.append(K.box('catch', (-.3150, .1300, -.0220), (-.2500, .1420, -.0160), steel, .001, 1))
    parts += [K.box('note', (-.5450, .1322, -.150), (-.4900, .1329, -.045), paper),
              K.box('note_top', (-.5450, .1320, -.0440), (-.4900, .1329, -.028), orange)]
    # console: a rounded hump leaning back
    n = 20
    arch = [(-.575, .080), (-.055, .080)]+[(-.315+.26*cos(pi*k/n), .110+.130*sin(pi*k/n)**.8) for k in range(n+1)]
    con = K.extrude('console', arch, .430, .640, white, .006, 2, 'xzy')
    for v in con.data.vertices:
        if v.co.y < .55:
            v.co.y += .55*(v.co.z-.08)
    parts.append(con)
    lean = lambda z: .430+.55*(z-.08)
    def spot(name, x, z, r, mat, deep=.0012):
        return K.move(K.revolve(name, [(0, 0), (r, 0), (r, deep), (0, deep)], mat, 28), (x, lean(z)-.0002, z), (90-28.8, 0, 0))
    parts += [spot('dial', -.290, .185, .016, dark, .014)]+[spot(f'mark_{i}', -.290+.055*cos(a), .175+.032*sin(a), .0028,
                   print_) for i, a in enumerate(np.linspace(0, 2*pi, 14, endpoint=False))]
    parts += [spot(f'key_{i}', -.440+.024*(i % 3), .150+.022*(i//3), .0060, print_) for i in range(9)]
    parts += [K.box('drop_blue', (-.215, .345, .0826), (-.200, .385, .0840), blue, .0004, 1),
              K.box('drop_pink', (-.155, .345, .0826), (-.140, .385, .0840), pink, .0004, 1)]
    parts += [K.box(f'dryer_foot_{i}', (x-.02, y-.02, GROUND+.0002), (x+.02, y+.02, GROUND+.0118),
                    dark) for i, (x, y) in enumerate(((X0+.05, .06), (X1-.05, .06), (X0+.05, .64), (X1-.05, .64)))]
    # the door; points every 5 cm on the outer face, denser where the hand pushes
    xs, zs = _grid(-.565, 0, 22), _grid(-.425, -.018, 16)
    plate = K.box('door', (-.5650, 0, -.4250), (0, .0500, -.0040), white, .008, 3)
    hollow = [(-.456-.0+.347*k/14, .118-.030*sin(pi*k/14)) for k in range(15)]
    outline = [(-.5650, 0), (0, 0), (-.0290, .110), (-.0360, .118)]+hollow[::-1]+[(-.5300, .118), (-.5370, .110)]
    outline = [(x, max(y, .0)) for x, y in outline]
    K.join(plate, K.bevel(_sheared(K.extrude('strip', outline, -.024, 0, white)), .0045, 2))
    K.join(plate, _turned('bulge',
                          [(0, .02), (.176, .02), (.186, -.030), (.183, -.058), (.170, -.071), (.150, -.071), (.128, -.058), (0, -.056)],
                          white, (-.2825, .0530, -.2280), 72))
    K.paint(plate, inner, lambda c, m: c.y > .012 and m.y > .2)
    for s in (-1, 1):
        K.join(plate, K.box('hook', (-.2825+s*.016-.002, .046, -.040), (-.2825+s*.016+.002, .112, -.036), steel))
    K.join(plate, K.box('hook_end', (-.3005, .108, -.040), (-.2645, .112, -.036), steel))
    badge = K.extrude('badge', [(.034*cos(a), .0115*sin(a)) for a in np.linspace(0, 2*pi, 32, endpoint=False)], -.002, .0012, steel)
    badge = _sheared(K.move(badge, (-.287, .034, 0)))
    K.join(plate, badge)
    return parts+[plate], {'door': K.hinged(plate, (0, 0, 0), (0., limit), q0*pi/180)}


def _concrete_floor(path):
    n = 1024
    a, b, c = T._noise(n, n, (5, 5), 3), T._noise(n, n, (60, 60), 4), T._noise(n, n, (3, 4), 6)
    rgb = T._mix([.20, .195, .185], [.40, .39, .37], np.clip(.65*a+.35*b, 0, 1))
    return T._save(path, rgb*(.82+.25*c)[..., None])


def _heater_label(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (420, 520), (232, 233, 232))
    d = ImageDraw.Draw(im)
    g = np.random.default_rng(2)
    for x0, x1, y0, y1 in ((200, 400, 30, 500), (20, 180, 30, 150)):
        for y in range(y0, y1, 9):
            d.line((x0, y, x0+(x1-x0)*(.6+.4*g.random()), y), fill=(150, 150, 152), width=3)
    for y in (165, 330):
        d.rectangle((18, y, 185, y+145), outline=(30, 30, 30), width=6, fill=(245, 245, 245))
        d.rectangle((18, y, 185, y+22), fill=(225, 110, 40))
        d.ellipse((60, y+45, 130, y+115), fill=(200, 40, 30) if y < 200 else (40, 40, 40))
    im.save(path)
    return path


@K.model
def laundry_corner(ground=GROUND, h=1.75):
    """Everything round the dryer: washer, two grey water heaters, white plastic sink with taps, wire shelves with bottles, a dark stool with a cutlery box, a carton with blue bowls, walls, pipes, lamps."""
    white, wall = K.material('lc_white', (.90, .90, .89), .3), K.material('lc_wall', (.88, .87, .83), .85)
    floor = K.material('lc_floor', rough=.8, image=_concrete_floor(K.TEX/'lc_floor.jpg'))
    grey = K.material('lc_grey', (.235, .24, .25), .38)
    label = K.material('lc_label', rough=.6, image=_heater_label(K.TEX/'lc_label.png'))
    alu, copper = K.material('lc_alu', (.60, .61, .62), .35, .6), K.material('lc_copper', (.32, .20, .15), .45, .3)
    dark, stool = K.material('lc_dark', (.035, .035, .04), .5), K.material('lc_stool', (.060, .050, .048), .4)
    wood, pale = K.material('lc_wood', (.26, .15, .085), .5), K.material('lc_pale', (.62, .47, .28), .6)
    card, blue = K.material('lc_card', (.60, .43, .25), .8), K.material('lc_blue', (.03, .36, .74), .4)
    orange, pink = K.material('lc_orange', (.88, .36, .10), .8), K.material('lc_pink', (.86, .13, .32), .5)
    water, yellow = K.material('lc_water', (.20, .22, .36), .15), K.material('lc_yellow', (.93, .74, .08), .5)
    red, brown = K.material('lc_red', (.62, .06, .05), .4), K.material('lc_brown', (.22, .06, .04), .25)
    box, sinkc = K.material('lc_box', (.035, .40, .82), .4), K.material('lc_sink', (.86, .855, .82), .4)
    foam, lamp = K.material('lc_foam', (.62, .42, .16), .9), K.material('lc_lamp', (1., .985, .95), .5, emit=11.)
    window, lid = K.material('lc_window', (.045, .05, .055), .12), K.material('lc_cap', (.85, .85, .87), .4)
    X0, X1, Y0, Y1 = -2.3, 1.33, -2.5, .98
    parts = [K.box('floor', (X0, Y0, ground-.05), (X1, Y1, ground), floor),
             K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), wall),
             K.box('wall_sink', (X1+.0002, Y0, ground), (X1+.06, Y1, h), wall),
             K.box('wall_shelf', (X0, Y1+.0002, ground), (X1, Y1+.06, h), wall),
             K.box('wall_near', (X0, Y0-.06, ground), (X1, Y0-.0002, h), wall),
             K.box('wall_left', (X0-.06, Y0, ground), (X0-.0002, Y1, h), wall)]
    K.box_uv(parts[0], 1.6)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.9, y+.16, h-.0004), lamp) for i, (x, y) in enumerate(((-.75, -.55), (-.75, -1.7)))]
    # washer to the left
    parts += [K.box('washer', (-1.330, .020, ground+.012), (-.667, .700, .060), white, .02, 3),
              K.box('washer_back', (-1.300, .430, .0602), (-.700, .640, .190), white, .03, 3),
              K.box('washer_plinth', (-1.30, .05, ground+.0002), (-.70, .68, ground+.0118), dark)]
    # heaters on low stands
    for i, (x, y, yaw) in enumerate(((.350, .446, 0), (1.040, .690, 0))):
        o = [K.revolve('tank', [(0, -.400), (.235, -.400), (.242, -.390), (.242, 1.080), (.215, 1.120), (0, 1.140)], grey, 64),
             K.revolve('pan', [(0, -.425), (.285, -.425), (.292, -.370), (.286, -.370), (.279, -.4185), (0, -.4185)], alu, 48),
             K.box('stand', (-.25, -.25, ground+.0002), (.25, .25, -.4252), dark, .004, 1)]
        o += [K.revolve(f'strap_{k}', [(.2424, z), (.2440, z), (.2440, z+.035), (.2424, z+.035)], alu, 48) for k, z in enumerate((.190, .790))]
        for k, (z0, z1, a0, a1, mat) in enumerate(((.110, .480, -2.35, -1.35, label), (.930, 1.010, -2.55, -1.15, alu), (.620, .860, -1.28, -1.05, yellow))):
            m, r0, r1 = 12, .2425, .2455
            a = [a0+(a1-a0)*q/m for q in range(m+1)]
            p = K.extrude(f'sheet_{k}', [(r1*cos(t), r1*sin(t)) for t in a]+[(r0*cos(t), r0*sin(t)) for t in a[::-1]], z0, z1, mat)
            if mat is label:
                uv = p.data.uv_layers.get('UVMap') or p.data.uv_layers.new(name='UVMap')
                for f in p.data.polygons:
                    for q in f.loop_indices:
                        c = p.data.vertices[p.data.loops[q].vertex_index].co
                        uv.data[q].uv = ((np.arctan2(c.y, c.x)-a0)/(a1-a0), (c.z-z0)/(z1-z0))
            o.append(p)
        o += [K.move(K.box('valve', (-.05, -.05, -.05), (.05, .035, .05), lid, .008, 2), (-.135, -.235, -.030), (0, 0, -30)),
              K.box('door_low', (-.17, -.2475, -.32), (-.06, -.18, -.09), dark, .01, 2)]
        for q in o:
            q.name = f'heater{i}_{q.name}'
            parts.append(K.move(q, (x, y, 0), (0, 0, yaw)))
    # sink
    sx0, sx1, sy0, sy1, rim = .729, 1.240, -.690, -.125, .062
    tub = K.box('tub', (sx0+.015, sy0+.015, -.290), (sx1-.015, sy1-.015, rim-.001), sinkc, .02, 3)
    K.join(tub, K.box('rim', (sx0, sy0, rim-.045), (sx1, sy1, rim), sinkc, .006, 2))
    K.cut(tub, K.box('hollow', (sx0+.035, sy0+.035, -.265), (sx1-.085, sy1-.035, rim+.05), sinkc, .03, 3))
    parts.append(tub)
    for i, (x, y) in enumerate(((sx0+.03, sy0+.03), (sx1-.09, sy0+.03), (sx0+.03, sy1-.09), (sx1-.09, sy1-.09))):
        parts.append(K.box(f'sink_leg_{i}', (x, y, ground+.0002), (x+.06, y+.06, -.2902), sinkc, .006, 2))
    ring = lambda r: K.circle(r, 12)
    pipe = lambda name, pts, r, mat, up=(1, .01, .02): K.sweep(name, pts, ring(r), mat, up)
    parts += [K.box('tap_bar', (1.255, -.62, .185), (1.285, .02, .215), copper, .008, 2),
              K.box('tap_block', (1.165, -.50, .115), (1.225, -.32, .150), alu, .012, 2),
              K.box('tap_foot', (1.180, -.43, .0622), (1.205, -.39, .1148), alu, .004, 1),
              pipe('spout', K.smooth([(1.163, -.41, .132), (1.08, -.41, .150), (1.02, -.41, .120), (1.02, -.41, .07)], 6),
                   .012, lid, (0, 1, 0)), pipe('hose',
                   K.smooth([(1.24, -.17, .02), (1.20, -.17, .20), (1.10, -.18, .27), (1.03, -.20, .20), (1.02, -.21, -.04)], 7),
                   .020, grey, (0, 1, 0))]
    # pipes on the wall
    for i, (y, z0, z1, r, mat) in enumerate(((.030, -.40, h-.001, .013, copper), (.075, -.40, .540, .013, copper),
            (.135, -.60, h-.001, .009, dark), (.175, -.55, h-.001, .007, yellow), (.300, ground+.001, h-.001, .016, dark),
            (-.040, -.45, h-.001, .008, dark))):
        parts.append(pipe(f'pipe_{i}', [(1.300, y, z0), (1.300, y, (z0+z1)/2), (1.300, y, z1)], r, mat))
    parts += [K.box('pipe_across', (1.270, -.14, .150), (1.286, .33, .170), dark, .005, 1),
              K.box('pipe_high', (1.262, .02, .535), (1.284, .42, .560), copper, .006, 1)]
    for i, (x, y, z, r) in enumerate(((1.25, .20, -.52, .055), (1.25, .10, -.50, .06), (1.26, .00, -.48, .05), (1.24, .15, -.62, .055))):
        parts.append(K.move(K.revolve(f'foam_{i}', [(0, -r), (.7*r, -.7*r), (r, 0), (.7*r, .7*r), (0, r)], foam, 14), (x, y, z)))
    parts += [K.box('window', (1.305, -.88, .220), (1.3298, -.345, 1.15), window, .004, 1),
              K.box('shut_off', (1.08, .02, -.800), (1.24, .16, -.62), alu, .04, 3)]
    # bucket, jug
    parts += [K.move(K.revolve('bucket',
                               [(0, 0), (.125, 0), (.128, .004), (.150, .285), (.155, .285), (.155, .300), (.146, .300), (.122, .010), (0, .010)],
                               sinkc, 40), (1.010, -.020, ground+.0002)),
              K.move(K.revolve('jug', [(0, 0), (.125, 0), (.135, .012), (.135, .10), (.130, .11), (.135, .12), (.135, .30),
                                       (.120, .36), (.060, .41), (.030, .43), (.030, .475),
                                       (0, .475)], water, 40), (.875, -.350, ground+.0002)),
              K.move(K.revolve('jug_cap', [(0, 0), (.033, 0), (.033, .045), (0, .045)], lid, 24), (.875, -.350, ground+.4754)),
              K.move(K.revolve('jug_ring', [(.0332, 0), (.0345, 0), (.0345, .014), (.0332, .014)], red, 24), (.875, -.350, ground+.4756))]
    # wire shelves
    for i, z in enumerate((.372, .830)):
        parts += [K.box(f'shelf_{i}_front', (-1.60, .655, z-.030), (.05, .662, z-.024), lid),
                  K.box(f'shelf_{i}_front2', (-1.60, .655, z-.004), (.05, .662, z+.002), lid),
                  K.box(f'shelf_{i}_back', (-1.60, .960, z-.004), (.05, .967, z+.002), lid)]
        parts += [K.box(f'shelf_{i}_w{k}', (-1.598+.0412*k, .650, z+.0022), (-1.594+.0412*k, .970, z+.0062), lid) for k in range(41)]
        parts += [K.box(f'shelf_{i}_u{k}', (-1.598+.0824*k, .6500, z-.034), (-1.595+.0824*k, .6548, z+.0022), lid) for k in range(21)]
    parts += [K.box(f'rail_{k}', (x, .966, -.20), (x+.022, .9798, 1.3), lid) for k, x in enumerate((-1.10, -.25))]
    s = .3786
    parts += [K.box('coffee', (-.62, .70, s), (-.37, .84, s+.155), orange, .02, 3), K.box('coffee_top', (-.60, .72,
                               s+.1552), (-.42, .82, s+.170), wood, .003, 1), K.move(K.revolve('tub_white',
                               [(0, 0), (.065, 0), (.068, .005), (.068, .095), (0, .095)], lid, 32), (-.85, .78,
                               s)), K.move(K.revolve('tub_lid', [(0, 0), (.071, 0), (.071, .030), (0, .030)],
                               K.material('lc_navy', (.05, .07, .20), .4), 32), (-.85, .78, s+.0952)),
              K.box('dryer_sheets', (-1.13, .72, s), (-1.02, .84, s+.190), pink, .008, 2)]
    parts += [K.move(K.revolve(f'bottle_{i}',
                               [(0, 0), (r, 0), (r+.004, .01), (r+.003, .62*t), (.4*r, .86*t), (.4*r, t), (0, t)], m,
                               28), (x, .80, .8366)) for i, (x, r, t, m) in enumerate(((-1.02, .055, .32, lid),
                               (-.80, .045, .22, dark), (-.55, .060, .25, pale), (-.30, .055, .28, lid)))]
    # on the machines
    parts += [K.move(o, (-.114, .267, .0842),
                     (0, 0, -10)) for o in (K.box('kirkland', (0, 0, 0), (.152, .105, .210), box, .002, 1),
                     K.box('kirkland_word', (.022, -.0006, .165), (.130, -.0001, .195), lid),
                     K.box('kirkland_word2', (.022, -.0006, .060), (.080, -.0001, .078), K.material('lc_violet', (.20, .10, .45), .5)),
                     K.box('kirkland_dots', (.030, -.0006, .105), (.122, -.0001, .122), lid),
                     K.box('violet_pack', (.010, .02, .2102), (.120, .09, .285), K.material('lc_violet2', (.18, .08, .36), .5), .003, 1))]
    parts += [K.move(K.revolve(f'flask_{i}', p, m, 28), (x, y, .0842+dz)) for i, (x, y, dz, m, p) in enumerate((
        (-.755, .345, -.0238, brown, [(0, 0), (.040, 0), (.042, .004), (.042, .075), (0, .075)]),
        (-.755, .345, .0514, K.material('lc_oil', (.72, .66, .50), .15), [(0, 0), (.042, 0), (.042, .070), (.020, .115), (.016, .130), (0, .130)]),
        (-.755, .345, .1816, yellow, [(0, 0), (.022, 0), (.022, .025), (0, .025)]),
        (-.690, .385, -.0238, brown, [(0, 0), (.036, 0), (.036, .110), (.014, .155), (.014, .185), (0, .185)])))]
    parts += [K.box('basket', (-1.24, .20, .0604), (-.90, .40, .165), K.material('lc_wicker', (.30, .20, .13), .9), .02, 2)]
    # stool with a box for cutlery: tray and front leg clicked in one camera at 0.7 s; its height from what they and the door ask for, which passes in front of it
    at, yaw, z = (.178, -.736), 37.5, -.190
    st = [K.box('seat', (-.165, -.150, z), (.165, .100, z+.0428), stool, .006, 2)]
    for i, (a, b) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        x0, y0, x1, y1 = a*.143, -.025+b*.105, a*.148, -.008+b*.137
        q = .016
        st.append(K.loft(f'leg_{i}',
                         [[(x+u*q, y+v*q, z) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for x, y, z in ((x1, y1, ground+.0002), (x0, y0, z-.0002))],
                         stool))
    st += [K.box('rung_a', (-.140, .104, ground+.170), (.140, .120, ground+.20), stool),
           K.box('rung_b', (-.140, -.142, ground+.170), (.140, -.126, ground+.20), stool)]
    z += .0430
    tray = K.box('tray', (-.135, -.135, z), (.135, .130, z+.0620), wood, .003, 1)
    for k in range(4):
        K.cut(tray, K.box('cell', (-.127+.0650*k, -.080, z+.0070), (-.068+.0650*k, .122, 0), pale))
    K.cut(tray, K.box('cell', (-.127, -.127, z+.0070), (.127, -.088, 0), pale))
    st += [tray]+[K.move(K.revolve(f'jar_{i}', [(0, 0), (.020, 0), (.020, .060), (.018, .062), (.018, .078), (0, .078)], lid, 24),
                         (-.095+.055*i, -.107, z+.0072)) for i in range(2)]
    st += [K.box('spoon_o', (.012, -.04, z+.0072), (.026, .09, z+.0190), orange, .004, 2),
           K.box('spoon_b', (-.105, .00, z+.0072), (-.090, .10, z+.0190), box, .004, 2)]
    parts += [K.move(o, (*at, 0), (0, 0, yaw)) for o in st]
    # carton on a low table, with bowls and a bag; a rug and a cabinet behind
    cb = [K.box('carton', (0, 0, -.460), (.560, .440, -.060), card, .004, 1),
          K.box('flap_a', (.02, -.16, -.066), (.54, -.003, -.0602), card),
          K.box('bag', (.03, .06, -.0598), (.44, .36, .03), lid, .04, 3),
          K.box('bench', (-.05, -.05, -.50), (.62, .50, -.4602), lid, .006, 1)]
    cb += [K.box(f'bench_leg_{i}', (x, y, ground+.0002), (x+.04, y+.04, -.5002),
                 lid) for i, (x, y) in enumerate(((-.04, -.04), (.57, -.04), (-.04, .45), (.57, .45)))]
    dome = [(0, 0), (.070, 0), (.078, .03), (.066, .066), (.040, .086), (0, .094)]
    cb += [K.move(K.revolve(f'bowl_{i}', dome, blue, 32), (.13+.115*i, .22-.03*i, .0302)) for i in range(3)]
    parts += [K.move(o, (.285, -1.193, 0), (0, 0, 196.2)) for o in cb]
    parts += [K.box('orange_cloth', (.40, -1.62, ground+.0002), (.78, -1.25, -.02), orange, .09, 3),
              K.box('orange_top', (.46, -1.55, -.0198), (.70, -1.32, .09), orange, .05, 3),
              K.box('cabinet', (-1.0, -2.45, ground+.0002), (.35, -2.05, .95), K.material('lc_mahog', (.12, .035, .025), .4), .005, 1),
              K.box('panel', (.36, -2.44, ground+.0002), (1.10, -2.36, 1.0), card, .003, 1),
              K.box('rug', (1.02, -1.62, ground+.0002), (1.20, -1.30, .55), K.material('lc_rug', (.27, .17, .14), .95), .05, 3),
              K.box('crate_low', (.80, -1.05, ground+.0002), (1.15, -.78, ground+.22), K.material('lc_crate', (.36, .30, .22), .8), .01, 1),
              K.box('broom', (1.27, -1.02, ground+.0002), (1.295, -.995, .55), blue, .006, 1)]
    parts += [K.box('bin', (.42, -.05, ground+.0002), (.64, .15, ground+.30), sinkc, .04, 3)]
    return K.cut_up(parts)
