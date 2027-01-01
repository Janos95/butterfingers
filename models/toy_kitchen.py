"""The white wooden toy kitchen of the DROID recordings AUTOLab+7cb094d5+2023-12-15, its round table and its corner room.

Sizes from triangulated corners, hinges, handles and knobs in both room cameras (three recordings agree within 5 mm)."""
from math import cos, pi, radians, sin

import bmesh
import numpy as np

from models import kit as K
from models.room import ceiling

W, T0 = .254, .0120                                      # the fridge's width, thickness of the boards
DEPTH = .265


def _b(name, X, D, Z, mat, r=.0012, n=1):
    """A box: X to the right along the front, D into the kitchen from the face of its doors, Z above the table."""
    return K.box(name, (D[0], -X[1], Z[0]), (D[1], -X[0], Z[1]), mat, r, n)


def _grey():
    return K.material('toy_grey', (.47, .50, .53), .45)


def _white():
    return K.material('toy_white', (.80, .82, .84), .42)


def _bow(name, z0, z1, out=.028, w=.016, t=.0075, along='z'):
    """Bent grey handle on the face x = 0, its ends sunk a little into the door. Upright, or lying (along='y')."""
    n = z1-z0
    line = [(.0010, z0), (-.0100, z0+.0010), (-.0190, z0+.10*n), (-out+.0020, z0+.27*n), (-out, z0+.50*n),
            (-out+.0020, z0+.73*n), (-.0190, z1-.10*n), (-.0100, z1-.0010), (.0010, z1)]
    P = [tuple(p) for p in K.smooth([(x, 0, z) for x, z in line], 4)]
    if along == 'y':
        return K.sweep(name, [(x, z, 0) for x, _, z in P], K.rounded_rect((-w/2, -t/2), (w/2, t/2), .003, 3), _grey(), (0, 0, 1))
    return K.sweep(name, P, K.rounded_rect((-w/2, -t/2), (w/2, t/2), .003, 3), _grey(), (0, 1, 0))


def _plate(name, outline, x0, x1, mat, r=.0006):
    """Outline in (X, Z), from x0 to x1 in depth."""
    ring = [(-X, Z) for X, Z in outline]
    a = sum(p[0]*q[1]-q[0]*p[1] for p, q in zip(ring, ring[1:]+ring[:1]))
    return K.extrude(name, ring if a > 0 else ring[::-1], x0, x1, mat, r, 1, axes='yzx')


def _upper():
    """The tall door: arched top, clock plate, water dispenser whose box stands out on the inside. Hinge on its left; drawn in the kitchen's frame."""
    white, grey, dark = _white(), _grey(), K.material('toy_grey_dark', (.30, .32, .34), .5)
    n, top = 20, .9020
    arch = [(-W/2+(W/2-.001)*cos(pi*k/n), .851+(top-.851)*sin(pi*k/n)**.62) for k in range(n+1)]
    door = _plate('upper', [(-W+.001, .3760), (-.001, .3760)]+arch, 0, T0, white, .0015)
    X0, X1, Z0, Z1 = -.170, -.089, .4310, .5270
    K.cut(door, _b('hole', (X0, X1), (-.01, .03), (Z0, Z1), grey, 0))
    niche = _b('niche', (X0-.0032, X1+.0032), (.0004, .0420), (Z0-.0032, Z1+.0032), grey, .002)
    K.cut(niche, _b('room', (X0, X1), (-.02, .0385), (Z0, Z1), dark, .002))
    K.join(door, niche)
    frame = _plate('frame', [(-.183, .4230), (-.073, .4230), (-.064, .5480), (-.196, .5480)], -.0030, .0006, grey)
    K.cut(frame, _b('hole2', (X0, X1), (-.02, .03), (Z0, Z1), dark, 0))
    K.join(door, frame)
    K.join(door, _plate('clock_plate', [(-.189, .7600), (-.088, .7600), (-.071, .8480), (-.207, .8480)], -.0025, .0005, grey))
    K.join(door, K.move(K.revolve('clock', [(0, 0), (.028, 0), (.028, .0032), (.0250, .0040), (.0235, .0030), (0, .0030)],
                                  K.material('toy_grey_pale', (.62, .65, .67), .45), 40), (-.0022, .139, .8060), (0, -90,
                                  0)))
    K.join(door, K.move(_bow('handle', .5560, .6870), (0, .037, 0)))
    return door


def _lower():
    door = _b('lower', (-W+.001, -.001), (0, T0), (.0860, .3735), _white(), .0015)
    wave = [(-.213, .1400), (-.200, .1290), (-.180, .1275), (-.150, .1240), (-.120, .1255), (-.090, .1240), (-.066, .1290),
            (-.055, .1330), (-.075, .1345), (-.090, .1400), (-.110, .1400), (-.140, .1445), (-.165, .1410), (-.190, .1430)]
    K.join(door, _plate('wave', wave, -.0008, .0005, _grey(), 0))
    return K.join(door, K.move(_bow('handle', .2130, .3400), (0, .039, 0)))


def _middle():
    door = _b('middle', (.0060, .2470), (0, T0), (.1920, .3670), _white(), .0015)
    return K.join(door, K.move(_bow('handle', .2120, .3430), (0, -.2070, 0)))


def knob(ridge=.0120):
    """Dial on the face x = 0, axis along x at the origin: a flat round plate with a bar across it to hold. The bar stands upright."""
    dial = K.move(K.revolve('knob', [(0, .0004), (.0290, .0004), (.0310, .0020), (.0305, .0050), (.0250, .0080), (.0235, .0070), (0, .0070)], _grey(), 48),
                  rot=(0, -90, 0))
    bar = K.box('bar', (-.0230, -ridge/2, -.0215), (-.0060, ridge/2, .0215), _grey(), .0030, 2)
    return K.join(dial, bar)


KNOBS = (.2940, .3700, .4460)


def _fine_edge(ob, step=.0045, wide=.012):
    """Mesh points every `step` up the free edge of a door: contacts are looked for at mesh points only, and fingers push on that edge."""
    p = np.array([v.co for v in ob.data.vertices])
    y, lo, hi = p[:, 1].min()+wide, p[:, 2].min(), p[:, 2].max()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=(0, y, 0), plane_no=(0, 1, 0))
    n = round((hi-lo)/step)
    for k in range(1, n):
        f = [f for f in bm.faces if f.calc_center_median().y < y]
        bmesh.ops.bisect_plane(bm, geom=list({v for g in f for v in g.verts})+list({e for g in f for e in g.edges})+f,
                               plane_co=(0, 0, lo+(hi-lo)*k/n), plane_no=(0, 0, 1))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def white_toy_kitchen(moving=('upper', 'lower', 'middle'), angles={}):
    """Toy kitchen of white wood with grey handles: tall fridge on the left (two doors), a counter with sink, tap, two burners, a small door over an open shelf, an oven that stays shut, three knobs.
    The origin is the table under the corner where fridge, counter and the face of the doors meet; x runs into the kitchen, y to its left.
    Joints (all doors hang on their left side, 0 is shut, positive opens): upper, lower, middle; knob1..3: 0 is upright, positive turns clockwise. What is not in `moving` stands fixed at its angle in `angles` (degrees)."""
    white, grey, dark = _white(), _grey(), K.material('toy_oven_dark', (.055, .055, .06), .25)
    parts, f = [], T0+.0006                              # the boards begin behind the doors
    s = .0002
    parts += [_b('side_l', (-W, -W+T0), (f, DEPTH), (.0840, .8490), white), _b('side_r', (-T0, -s), (f, DEPTH), (.0840, .8490), white),
              _b('top', (-W+T0+s, -T0-s), (f, DEPTH), (.8370, .8490), white),
              _b('back', (-W+T0+s, -T0-s), (DEPTH-.008, DEPTH-.0002), (.0842, .8368), white, 0),
              _b('floor_up', (-W+T0+s, -T0-s), (f, DEPTH-.0084), (.3590, .3710), white),
              _b('shelf', (-W+T0+s, -T0-s), (f, DEPTH-.0084), (.6100, .6210), white),
              _b('floor_low', (-W+T0+s, -T0-s), (f, DEPTH-.0084), (.0840, .0960), white)]
    R = .5030
    parts += [_b('base_l', (s, T0), (f, DEPTH), (.0840, .4588), white),
              _b('base_r', (R-T0, R), (f, DEPTH), (.0840, .4588), white),
              _b('divider', (.2490, .2590), (f, DEPTH-.0084), (.0964, .3798), white),
              _b('bay_shelf', (T0+s, .2488), (f, DEPTH-.0084), (.1830, .1950), white),
              _b('base_floor', (T0+s, R-T0-s), (f, DEPTH-.0084), (.0840, .0960), white),
              _b('base_back', (T0+s, R-T0-s), (DEPTH-.008, DEPTH-.0002), (.0842, .4588), white, 0),
              _b('panel', (T0+s, R-T0-s), (.0100, .0220), (.3800, .4588), white)]
    grille = _plate('grille', [(.049, .3940), (.207, .3940), (.226, .4350), (.030, .4350)], .0070, .0100-s, grey)
    for k in range(24):
        K.cut(grille, _b('slot', (.0545+.0063*k, .0572+.0063*k), (0, .0085), (.4000, .4290), grey, 0))
    parts.append(grille)
    # the oven stays shut
    oven = _b('oven', (.2510, R-.002), (0, T0), (.0860, .3730), white, .0015)
    ring = lambda d: [(X, Z) for X, Z in K.rounded_rect((.2960-d, .1290-d), (.4700+d, .3330+d), .022, 5)]
    K.cut(oven, _plate('pane_hole', ring(0), -.01, .03, dark, 0))
    groove = _plate('groove', ring(.0150), -.001, .0012, dark, 0)
    K.cut(groove, _plate('groove_in', ring(.0120), -.01, .01, dark, 0))
    K.cut(oven, groove)
    parts += [oven, _plate('pane', ring(-s), .0040, .0080, dark, 0),
              _b('pane_bar', (.2975, .4685), (.0025, .0038), (.2270, .2310), K.material('toy_grey_dark', (.30, .32, .34), .5), 0)]
    parts.append(K.move(_bow('oven_handle', -.4520, -.3140, .026, .015, .0075, 'y'), (0, 0, .3520)))
    K.join(oven, parts.pop())
    for i, (X, D) in enumerate(((-.222, .052), (-.040, .235), (-.222, .235), (.465, .052), (.465, .235), (.02, .235))):
        parts.append(K.move(K.revolve(f'foot_{i}',
                                      [(0, .0003), (.0095, .0003), (.0105, .002), (.0120, .035), (.0175, .070), (.0180, .0838), (0, .0838)],
                                      grey, 28), (D, -X, 0)))
    # counter with the sink's hole, rounded at its right end
    ring = [(-.0030, -s), (-.0030, -.505), (.010, -.535), (.050, -.553), (.140, -.560), (.230, -.553), (.270, -.535), (.283, -.505), (.283, -s)]
    counter = K.extrude('counter', ring[::-1], .4590, .4710, white, .003, 2)
    K.cut(counter, K.move(K.revolve('sink_hole', [(0, .44), (.0690, .44), (.0690, .49), (0, .49)], grey, 56), (.0980, -.1350, 0)))
    parts.append(counter)
    parts.append(K.move(K.revolve('sink', [(0, .4180), (.0400, .4180), (.0600, .4260), (.0680, .4440), (.0685, .4712),
            (.0780, .4712), (.0780, .4730), (.0665, .4735), (.0655, .4450), (.0580, .4285), (.0400, .4205),
            (0, .4205)], grey, 56), (.0980, -.1350, 0)))
    z = .4712
    neck = K.smooth([(.235, z+.010), (.235, z+.090), (.228, z+.128), (.200, z+.150), (.168, z+.138), (.155, z+.105)], 5)
    parts.append(K.box('tap_foot', (.215, -.200, z), (.252, -.055, z+.0105), grey, .003, 2))
    parts.append(K.sweep('tap', [(x, -.1280, y) for x, y in neck], K.circle(.0085, 16), grey, (0, 1, 0)))
    for i, y in enumerate((-.0760, -.1800)):
        parts.append(K.move(K.revolve(f'tap_{i}', [(0, z+.0108), (.0100, z+.0108), (.0085, z+.030), (.0110, z+.044), (.0060, z+.056), (0, z+.058)], grey, 24),
                            (.234, y, 0)))
    for i, y in enumerate((-.3180, -.4880)):
        plate = K.revolve(f'burner_{i}', [(0, z), (.0560, z), (.0600, z+.003), (.0600, z+.008), (.0560, z+.0100),
                (.0480, z+.0040), (.0260, z+.0040), (.0240, z+.0110), (0, z+.0125)], grey, 48)
        for k in range(4):
            a = 90*k+45
            K.join(plate, K.move(K.box('rib', (.030, -.005, z+.001), (.066, .005, z+.0170), grey, .002, 1), rot=(0, 0, a)))
        parts.append(K.move(plate, (.135, y, 0)))
    # the doors turn about the seam between door and side board
    joints = {}
    for name, make, X, top in (('upper', _upper, -W, 156), ('lower', _lower, -W, 170), ('middle', _middle, .0040, 160)):
        d = K.move(_fine_edge(make()), (-T0-.0003, X, 0))
        d.name = name
        if name in moving:
            joints[name] = K.hinged(d, (T0+.0003, -X, 0), (0., radians(top)), axis=(0., 0., -1.))
        else:
            K.move(d, rot=(0, 0, -angles.get(name, 0)))
            K.move(d, (T0+.0003, -X, 0))
        parts.append(d)
    for i, X in enumerate(KNOBS, 1):
        d = knob()
        d.name = f'knob{i}'
        if d.name in moving:
            joints[d.name] = K.hinged(d, (.0098, -X, .4190), (radians(-170), radians(170)), axis=(1., 0., 0.))
        else:
            K.move(d, rot=(angles.get(d.name, 0), 0, 0))
            K.move(d, (.0098, -X, .4190))
        parts.append(d)
    return (parts, joints) if joints else parts


@K.model
def round_white_table(r=.521, ground=-.66):
    """Round white table on one white column; z = 0 is its top."""
    white = K.material('table_white', (.86, .86, .85), .28)
    top = K.extrude('table_top', K.circle(r, 120), -.022, 0, white, .003, 2)
    foot = K.revolve('table_foot',
                     [(0, ground+.0002), (.27, ground+.0002), (.27, ground+.010), (.045, ground+.030), (.040, ground+.045), (.040, -.0222), (0, -.0222)],
                     white, 48)
    return K.cut_up([top, foot])


def _city(path, seed=2):
    """Behind a dark, half clear blind: towers against a pale sky."""
    from PIL import Image, ImageDraw
    f = K.TEX/path
    if not f.exists():
        r = np.random.default_rng(seed)
        im = Image.new('RGB', (1024, 768), (128, 134, 142))
        d = ImageDraw.Draw(im)
        for layer, (tone, lo, hi) in enumerate(((104, 230, 420), (84, 330, 520), (66, 430, 620))):
            x = -20
            while x < 1024:
                w, y = int(r.integers(50, 130)), int(r.integers(lo, hi))
                c = int(tone+r.integers(-8, 8))
                d.rectangle([x, y, x+w, 768], fill=(c, c+3, c+8))
                for v in range(y+10, 768, 16):
                    d.line([x+5, v, x+w-5, v], fill=(c-9, c-7, c-3), width=4)
                x += w+int(r.integers(-10, 25))
        im.save(f, quality=92)
    return f


def _planks(path):
    from models.kitchen_robot_stand import _strips
    return _strips(path, [.54, .42, .32], [.42, .32, .24], 7, 1, 31, .8)


@K.model
def toy_corner_room(ground=-.75, h=1.75):
    """Corner of the lab in the arm's frame: windows with dark blinds opposite the arm, a concrete pillar in front of them, on the right a wall of brown boards with a green sofa, a deck chair. The arm's base is the origin."""
    X0, X1, Y0, Y1 = -1.9, 2.7, -2.2, 2.6
    carpet, wall = K.material('carpet_grey', (.15, .155, .165), .95), K.material('room_white', (.74, .73, .71), .9)
    wood = K.material('wall_boards', rough=.55, image=_planks(K.TEX/'playroom_boards.jpg'))
    shade = K.material('blind_city', (1, 1, 1), .6, image=_city('playroom_city.jpg'))
    sky, frame = K.material('window_bright', (.93, .96, 1.), .3, emit=2.2), K.material('window_frame', (.10, .105, .11), .5)
    parts = [K.box('floor', (X0-.1, Y0-.1, ground-.1), (X1+.1, Y1+.1, ground), carpet),
             K.slab('wall_right', (X0, Y0-.1, ground), (X1+.1, Y0, h), wood, 1.6, 0),
             K.box('wall_far', (X1, Y0+.0002, ground), (X1+.1, Y1+.1, h), wall),
             K.box('wall_left', (X0, Y1, ground), (X1-.0002, Y1+.1, h), wall),
             K.box('wall_near', (X0-.1, Y0-.1, ground), (X0-.0002, Y1+.1, h), wall),
             ceiling(X0, X1, Y0, Y1, h), K.box('pillar', (2.20, .28, ground+.0002), (X1-.0002, .80, h-.0002), K.material('concrete', (.33, .32, .30), .9))]
    for i, (a, b) in enumerate(((Y0+.03, -.98), (-.92, .26), (.84, 1.70), (1.76, Y1-.03))):
        pane = K.box(f'blind_{i}', (X1-.030, a, ground+.30), (X1-.012, b, 1.02), shade)
        K.fit_uv(pane, (a, ground+.30), (b, 1.02), (1, 2))
        parts += [pane, K.box(f'sky_{i}', (X1-.030, a, 1.022), (X1-.012, b, h-.02), sky),
                  K.box(f'post_{i}', (X1-.06, b+.005, ground+.0002), (X1-.0002, b+.050, h-.0002), frame, .003, 1)]
    street = K.material('street', (1, 1, 1), .6, image=_city('playroom_city.jpg'), emit=.5)
    for i, (a, b) in enumerate(((-1.2, .05), (.12, 1.32), (1.39, X1-.05))):
        pane = K.box(f'street_{i}', (a, Y1-.030, ground+.10), (b, Y1-.012, 1.35), street)
        K.fit_uv(pane, (a, ground+.10), (b, 1.35), (0, 2))
        parts += [pane, K.box(f'street_post_{i}', (b+.005, Y1-.06, ground+.0002), (b+.050, Y1-.0002, h-.0002), frame, .003, 1)]
    green, oak = K.material('sofa_green', (.12, .27, .20), .85), K.material('chair_oak', (.62, .42, .20), .5)
    parts += [K.box('sofa_seat', (.35, Y0+.02, ground+.12), (2.05, Y0+.78, ground+.42), green, .03, 3),
              K.box('sofa_back', (.35, Y0+.02, ground+.4203), (2.05, Y0+.24, ground+.80), green, .03, 3)]
    cloth = K.material('chair_cloth', (.10, .11, .11), .85)
    seat = K.box('chair_seat', (-.26, -.24, .30), (.26, .24, .33), cloth, .01, 2)
    back = K.move(K.box('chair_back', (-.02, -.24, 0), (.02, .24, .62), cloth, .01, 2), rot=(0, 28, 0))
    K.move(back, (.29, 0, .345))
    chair = [seat, back]+[K.box(f'chair_{i}', (x-.018, y-.018, 0), (x+.018, y+.018, .29), oak, .003,
                                1) for i, (x, y) in enumerate(((-.23, -.27), (.23, -.27), (-.23, .27), (.23, .27)))]
    chair += [K.box(f'chair_arm_{i}', (-.28, y-.025, .2905), (.24, y+.0245, .3150), oak, .004, 1) for i, y in enumerate((-.270, .270))]
    for c in chair:
        K.move(c, rot=(0, 0, 55))
        K.move(c, (1.55, 1.20, ground+.0003))
    parts += chair
    parts += [K.box('cabinet', (2.05, 1.35, ground+.0002), (2.45, 1.85, ground+.62), K.material('rack_black', (.05, .05, .055), .5), .01, 2)]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    for i, (x, y) in enumerate(((.1, .9), (.1, -.9), (1.5, .3))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, h-.04), (x+.3, y+.3, h-.0005), lamp))
    return K.cut_up(parts)


@K.model
def toy_tumbler(r=.036, foot=.028, height=.090, rgb=(.80, .20, .05), wall=.0028):
    """Plain plastic cup, a little wider at the top, standing on z = 0."""
    m = K.material(f'tumbler_{rgb}', rgb, .4)
    n = 10
    out = [(foot+(r-foot)*k/n, .002+(height-.003)*k/n) for k in range(n+1)]
    inn = [(a-wall, b) for a, b in out[::-1] if b > .008]
    return [K.revolve('cup', [(0, .0008), (foot-.005, .0008), (foot-.004, 0), (foot-.0015, 0)]+out[:-1]+[(r, height-.0008),
                              (r-wall/2, height), (r-wall, height-.0008)]+inn[1:]+[(foot-.0010-wall/2, .0052),
                              (foot-.005, .0040), (0, .0036)], m, 64)]


@K.model
def toy_black_bowl(r=.0893, height=.0865, foot=.046, wall=.0035, blocks=False):
    """Round, deep black plastic bowl with a flat band along the rim. blocks: nine toy blocks lie in it, fixed to it (four green cubes, a yellow one, four discs)."""
    black = K.material('bowl_black', (.022, .022, .026), .28)
    line = [tuple(p) for p in K.smooth([(foot, .0012), (.0600, .0080), (.0735, .0270), (.0825, .0520), (r-.0015, height-.0150)], 6)]+[(r, height-.0142),
            (r, height-.0010)]
    inner = [tuple(p) for p in K.smooth([(0, .0052), (.0330, .0056), (.0560, .0110), (.0700, .0295), (.0790, .0530), (r-wall, height-.0010)], 6)]
    bowl = K.revolve('bowl',
                     [(0, .0016), (foot-.006, .0016), (foot-.0045, 0), (foot-.001, 0)]+line+[(r-wall/2, height)]+inner[::-1][:-1]+[(0, .0052)],
                     black, 96)
    if blocks:
        green, col = K.material('block_green', (.03, .30, .14), .6), lambda n, c: K.material(f'block_{n}', c, .6)
        for i, (x, y, w, m) in enumerate(((-.030, .018, 20, green), (.004, .036, -12, green), (.034, -.006, 35, green),
                (-.012, -.034, 60, green), (.001, .002, 10, col('yellow', (.72, .55, .03))))):
            K.join(bowl, K.move(K.box(f'cube_{i}', (-.0125, -.0125, 0), (.0125, .0125, .025), m, .0010, 1), (x, y, .0048+.09*abs(x*y)**.5), (0, 0, w)))
        for i, (x, y, n, c) in enumerate(((-.038, -.012, 'blue', (.02, .16, .55)), (.034, .026, 'gold', (.75, .55, .03)),
                (.020, -.034, 'red', (.55, .03, .03)), (-.012, .036, 'orange', (.75, .16, .02)))):
            K.join(bowl, K.move(K.revolve(f'disc_{i}', [(.0030, 0), (.0150, 0), (.0150, .014), (.0030, .014), (.0030, 0)], col(n, c), 28),
                                (x, y, .0125), (12*(y > 0)-6, 0, 0)))
    return [bowl]


@K.model
def toy_cream_pot(r=.082, height=.085):
    """Cream toy pot with a teal rim and two short handles."""
    cream, teal = K.material('pot_cream', (.84, .82, .66), .4), K.material('pot_teal', (.03, .42, .42), .4)
    w = .004
    pot = K.revolve('pot', [(0, .0008), (r-.012, .0008), (r-.010, 0), (r-.006, .002), (r-.003, .010), (r-.002, height-.020),
                            (r, height-.019), (r, height-.0010), (r-w/2, height), (r-w, height-.0010), (r-w-.002, .010),
                            (r-.014, .0052), (0, .0050)], cream, 64)
    K.paint(pot, teal, lambda c, n: c.z > height-.0195)
    for s in (-1, 1):
        K.join(pot, K.box(f'ear_{s}', (-.020, min(s*(r-.0025), s*(r+.020)), height-.016), (.020, max(s*(r-.0025), s*(r+.020)), height-.006), teal, .003, 2))
    return [pot]
