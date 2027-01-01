"""Things of letter tiles, a black square table between orange benches, a worn light table. Sizes measured in the two room cameras of each recording."""
from math import cos, pi, sin

import numpy as np

from models import kit as K

LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ '


def _atlas(path, ground=(.886, .851, .737), size=104):
    """One picture with all letters, 6 x 5 fields, black on `ground`."""
    from PIL import Image, ImageDraw, ImageFont
    n = 160
    im = Image.new('RGB', (6*n, 5*n), tuple(round(255*g) for g in ground))
    d, font = ImageDraw.Draw(im), ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)
    for i, c in enumerate(LETTERS):
        d.text(((i % 6+.5)*n, (i//6+.5)*n), c, fill=(22, 20, 18), font=font, anchor='mm')
    im.save(path)
    return path


def _tile(name, c, size=.0190, thick=.0045):
    """A letter tile lying on z = 0, the letter's upper side towards +y."""
    a = size/2
    ob = K.box(name, (-a, -a, 0), (a, a, thick), K.material('remote_ivory', (.86, .82, .69), .45), .0007, 2)
    K.paint(ob, K.material('remote_letters', rough=.45, image=_atlas(K.TEX/'remote_letters.png')), lambda q, n: n.z > .99)
    i = LETTERS.index(c)
    u0, v0 = i % 6/6, 1-(i//6+1)/5
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            uv[li].uv = u0+(p.x/size+.5)/6, v0+(p.y/size+.5)/5
    return ob


@K.model
def remote_tiles(places=(('A', 0, 0, 0),), size=.0190, thick=.0045):
    """Letter tiles that stay where they lie: (letter, x, y, degrees)."""
    return [K.move(_tile(f'tile_{i}', c, size, thick), (x, y, .0002), (0, 0, w)) for i, (c, x, y, w) in enumerate(places)]


@K.model
def remote(length=.178, wide=.0460, thick=.0195):
    """Dark grey television remote lying on z = 0, long along x, its number keys at the +x end, a glossy black tip at the other. Points every 5 mm along both sides."""
    black, key = K.material('remote', (.115, .118, .128), .5), K.material('remote_remote_key', (.060, .062, .068), .5)
    light = K.material('remote_remote_print', (.55, .56, .58), .5)
    a, L = wide/2, length/2
    loops = []
    for x in [-L, -L+.0015, -L+.005, *np.linspace(-L+.011, L-.011, 32), L-.005, L-.0015, L]:
        e = abs(x)-L
        d = .0045 if e > -.0007 else .0014 if e > -.0030 else 0
        w, lo, hi = a-d, d*.8, thick-d*.8
        right = [(w-.0075, lo), (w-.0040, lo+.0020), (w-.0018, lo+.0060), (w-.0004, lo+(hi-lo)*.45), (w, lo+(hi-lo)*.62),
                 (w, lo+(hi-lo)*.78), (w-.0006, hi-.0014), (w-.0022, hi)]
        loops.append([(x, y, z) for y, z in right+[(-y, z) for y, z in right[::-1]]])
    body, z = K.loft('remote', loops, black), thick+.0001
    K.paint(body, K.material('remote_remote_eye', (.012, .012, .014), .08), lambda q, n: q.x < -L+.0165)
    parts = [body]
    for i in range(4):                                                   # numbers
        for j in range(3):
            x, y = L-.0130-.0100*i, -.0120+.0120*j
            parts += [K.box(f'key_{i}_{j}', (x-.0034, y-.0045, z), (x+.0034, y+.0045, z+.0006), key, .0003, 1),
                      K.box(f'sign_{i}_{j}', (x-.0011, y-.0008, z+.0007), (x+.0011, y+.0008, z+.0009), light)]
    parts.append(K.move(K.revolve('ok', [(0, 0), (.0060, 0), (.0060, .0006), (0, .0006)], key, 24), (L-.0560, 0, z)))
    for i in range(3):                                                   # rows at the far end
        for j in range(3):
            x, y = -L+.0170+.0120*i, -.0135+.0135*j
            parts += [K.box(f'top_{i}_{j}', (x-.0040, y-.0055, z), (x+.0040, y+.0055, z+.0006), key, .0003, 1),
                      K.box(f'mark_{i}_{j}', (x-.0010, y-.0016, z+.0007), (x+.0010, y+.0016, z+.0009), light)]
    return parts


@K.model
def tablespoon(length=.212):
    """Steel tablespoon, bowl up, long along x from the middle, the bowl at +x."""
    from models.kitchen_island import spoon
    return [K.move(p, (-length/2, 0, .0003)) for p in spoon('spoon', L=length, a=.0330, b=.0215)]


@K.model
def remote_red_marker(r=.0088, length=.122):
    """Red whiteboard marker lying on z = 0 along x, its red cap at +x."""
    white, red = K.material('remote_marker_white', (.86, .87, .88), .35), K.material('remote_marker_red', (.74, .035, .03), .35)
    a, b = -length/2, length/2
    raw = [(0, a), (r*.62, a), (r*.80, a+.0015), (r*.88, a+.006),
           (r*.94, a+.014)]+[(r*.96, x) for x in np.arange(a+.0185, b-.036, .0045)]+[(r*.96, b-.0342),
           (r, b-.0340)]+[(r, x) for x in np.arange(b-.030, b-.008, .0045)]+[(r*.94, b-.006), (r*.70, b-.001), (r*.60, b),
           (0, b)]
    ob = K.revolve('marker', raw, white, 28)
    K.paint(ob, red, lambda q, n: q.z > b-.0341 or a+.020 < q.z < b-.045)
    return [K.move(ob, (0, 0, r), (0, 90, 0))]


@K.model
def banana_pouch(length=.200, wide=.105, height=.066):
    """Open yellow pouch in the shape of a banana, filled with letter tiles, on z = 0, long along x. One stiff body."""
    skin, dark = K.material('remote_banana', (.84, .72, .10), .7), K.material('remote_banana_tip', (.20, .13, .04), .7)
    tile = K.material('remote_ivory', (.86, .82, .69), .45)

    def loop(s, z, wall=0.):                                             # s: how wide the pouch is there; its ends stand higher and are bent aside
        return [((length/2*s-wall)*cos(q), (wide/2*s-wall)*sin(q)*(1-.25*cos(q)**2)+.020*cos(q)**2*s,
                 z*(1+.38*cos(q)**4)) for q in np.linspace(0, 2*pi, 48, endpoint=False)]
    up = [(.55, .0001), (.72, .0030), (.90, .016), (.99, .036), (1., height*.8), (.985, height)]
    out = [loop(s, z) for s, z in up]
    inn = [loop(s, z, .003) for s, z in ((.985, height), (.99, height*.75), (.96, .042))]
    pouch = K.loft('pouch', out+inn, skin)
    K.paint(pouch, dark, lambda q, n: q.x > length*.36 and q.y < .012 and .020 < q.z < .052 and n.y < 0)
    parts, r = [pouch], np.random.default_rng(4)
    for i in range(16):
        x, y = r.uniform(-.058, .058), r.uniform(-.018, .026)
        parts.append(K.move(K.box(f'loose_{i}', (-.0095, -.0095, 0), (.0095, .0095, .0045), tile, .0006, 1),
                            (x, y, .0475+.0050*(i % 3)), (r.uniform(-9, 9), r.uniform(-9, 9), r.uniform(0, 90))))
    return parts


@K.model
def lack_room(tiles=(), ground=-.45, h=1.95):
    """Black square table (55 cm) in a corner between orange benches, with the panelled wall, window, chairs and wood floor round it. Origin: middle of the table's top; x to the panelled wall, y along it."""
    from models.kitchen_robot_stand import _oak_floor
    black, orange = K.material('remote_lack', (.030, .027, .027), .38), K.material('remote_orange', (.72, .22, .030), .85)
    wall = K.material('remote_panel', (.80, .77, .64), .7)
    paper, white = K.material('remote_paper', (.86, .85, .82), .8), K.material('remote_white', (.86, .86, .84), .5)
    grey, light = K.material('remote_cushion', (.30, .29, .28), .9), K.material('remote_window', (1., .99, .96), .5, emit=7.)
    brown, floor = K.material('remote_couch', (.17, .13, .10), .9), K.material('remote_floor', rough=.4, image=_oak_floor(K.TEX/'oak_floor.jpg'))
    a = .275
    parts = [K.box('top', (-a, -a, -.050), (a, a, 0), black, .0012, 2)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0502), black, .001,
                    1) for i, (x, y) in enumerate(((-a, -a), (a-.05, -a), (-a, a-.05), (a-.05, a-.05)))]
    parts += [K.move(p) for p in remote_tiles(tiles)]
    # benches: beside the table (-y) and along the wall (+x)
    parts += [K.box('bench_side', (-.195, -.560, ground+.10), (.450, -.310, .000), orange, .030, 4),
              K.box('bench_side_rim', (-.195, -.660, ground+.10), (.450, -.5602, .012), orange, .035, 4),
              K.box('bench_corner', (.300, -.3098, ground+.10), (.500, -.100, -.120), orange, .025, 3),
              K.box('bench_wall', (.305, -.0800, ground+.10), (.500, .960, .010), orange, .035, 4)]
    parts += [K.box(f'bench_leg_{i}', (x, y, ground+.0002), (x+.04, y+.04, ground+.0998), black, .002,
                    1) for i, (x, y) in enumerate(((-.17, -.63), (.38, -.63), (-.17, -.36), (.38, -.36), (.33, .90), (.45, .90), (.33, -.02), (.45, -.02)))]
    # the panelled wall: boards with narrow joints, a rail, the big sheet of paper, the window to the right of it
    parts.append(K.box('wall_back', (.5455, -2.2, ground+.0002), (.62, 2.2, h), wall))
    parts += [K.box(f'board_{i}', (.5300, -.36+.105*i, ground+.0002), (.5453, -.258+.105*i, h), wall, .0015, 1) for i in range(24)]
    parts += [K.box('rail', (.5220, -.3600, .340), (.5298, 2.15, .400), wall, .002, 1), K.box('paper', (.5140, -.270, .245), (.5165, .360, 1.45), paper)]
    parts += [K.box('window', (.5300, -1.300, .060), (.5450, -.4400, 1.60), light),
              K.box('window_post', (.5100, -.4398, -.060), (.5452, -.3610, 1.75), white, .003, 1),
              K.box('window_sill', (.4900, -1.38, .000), (.5452, -.4402, .0590), K.material('remote_sill', (.72, .55, .08), .6), .003, 1)]
    parts += [K.box(f'blind_{i}', (.5180, -1.290, .180+.12*i), (.5215, -.4500, .184+.12*i), white) for i in range(11)]
    # the other walls, floor, ceiling
    parts += [K.slab('floor', (-2.4, -2.2, ground-.05), (.62, 2.2, ground), floor, 1.2, 0),
              K.box('wall_right', (-2.4, -2.3, ground+.0002), (.62, -2.2002, h), wall),
              K.box('wall_left', (-2.4, 2.2002, ground+.0002), (.62, 2.3, h), wall),
              K.box('wall_near', (-2.5, -2.3, ground+.0002), (-2.4002, 2.3, h), wall),
              K.box('ceiling', (-2.5, -2.3, h+.0002), (.62, 2.3, h+.06), white),
              K.box('window_right', (-1.3, -2.1998, .15), (-.2, -2.1800, 1.60), light)]
    lamp = K.material('remote_lamp', (1., .97, .90), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.035), (x+.45, y+.45, h-.0002), lamp) for i, (x, y) in enumerate(((-.35, .55), (-1.6, -.2)))]
    # two white chairs with grey cushions, the brown couch
    for k, (x, y) in enumerate(((.02, -1.32), (-.50, -1.52))):
        chair = [K.box(f'chair_seat_{k}', (-.20, -.20, .410), (.20, .20, .440), white, .004, 1),
                 K.box(f'chair_pad_{k}', (-.185, -.185, .4402), (.185, .185, .470), grey, .010, 2)]
        chair += [K.box(f'chair_leg_{k}_{i}', (u, v, .0002), (u+.035, v+.035, t), white, .002,
                        1) for i, (u, v, t) in enumerate(((-.20, -.20, .4098), (.165, -.20, .4098), (-.20, .2002, .90), (.165, .2002, .90)))]
        chair += [K.box(f'chair_bar_{k}_{i}', (-.1648, .2040, z), (.1648, .2300, z+.05), white, .002, 1) for i, z in enumerate((.55, .845))]
        parts += [K.move(p, (x, y, ground), (0, 0, 200)) for p in chair]
    parts += [K.box('couch_seat', (-.55, 1.30, ground+.0002), (.40, 1.80, -.030), brown, .03, 3),
              K.box('couch_back', (-.55, 1.8002, ground+.0002), (.40, 2.05, .32), brown, .04, 3)]
    return parts


@K.model
def remote_box_lid(size=(.334, .2036), height=.017, edge=.0140, r=.024, tub=.197, deep=.006):
    """lids_box_lid with what holds the real one straight on the box: along both long sides its edge reaches `deep` below the box's rim (tub: the rim's width). At the ends it is left out,
    where the lid would ride up on the rim. z = 0 is the lower side of the plate."""
    from models.lids_and_bottles import lids_box_lid
    lid = lids_box_lid(size, height, edge, r)[0]
    a, b, inner = size[0]/2, size[1]/2, tub/2+.0012
    for s in (-1, 1):
        K.join(lid, K.box('rail', (-a+r, min(s*inner, s*(b-.0002)), -deep), (a-r, max(s*inner, s*(b-.0002)), .0030), lid.data.materials[0], .0006, 1))
    return [lid]


@K.model
def letter_block(c='A', size=.050, height=.046):
    """Wooden block with the same large black letter on its top and on its four sides, standing on z = 0. No recording has it: made so that only the text tells which one is meant, and large enough to be read at 256 x 256.
    Points every 5 mm on the sides."""
    wood, letters, a = K.material('remote_block_wood', (.84, .70, .47), .55), K.material('remote_letters_big', rough=.5, image=_atlas(K.TEX/'remote_letters_big.png', (.86, .72, .49), 142)), size/2
    zs = [.0008, *np.linspace(.005, height-.005, 9), height-.0008]
    line = [(-a+.0008, -a), *[(x, -a) for x in np.linspace(-a+.005, a-.005, 9)], (a-.0008, -a)]
    ring = [(x*cos(q)-y*sin(q), x*sin(q)+y*cos(q)) for q in (0, pi/2, pi, 3*pi/2) for x, y in line]
    ins = lambda k, z: [(x*k, y*k, z) for x, y in ring]
    ob = K.loft('letter_block', [ins(1-.0008/a, 0), *[ins(1, z) for z in zs], ins(1-.0008/a, height)], wood)
    K.paint(ob, letters, lambda q, n: n.z > -.5)
    i = LETTERS.index(c)
    u0, v0, uv = i % 6/6, 1-(i//6+1)/5, ob.data.uv_layers.active or ob.data.uv_layers.new()
    for f in ob.data.polygons:
        n = f.normal
        for li in f.loop_indices:
            q = ob.data.vertices[ob.data.loops[li].vertex_index].co
            if abs(n.z) > .5:
                u, v = q.x/size+.5, q.y/size+.5
            elif abs(n.x) > abs(n.y):
                u, v = np.sign(n.x)*q.y/size+.5, q.z/height
            else:
                u, v = -np.sign(n.y)*q.x/size+.5, q.z/height
            uv.data[li].uv = u0+min(max(u, .004), .996)/6, v0+min(max(v, .004), .996)/5
    return [ob]


@K.model
def remote_water_bottle(height=.202, r=.0318, cap=.0142):
    """Empty half-litre water bottle of thin clear plastic, drawn milky, with grooves and a white screw cap that the jaws hold; z = 0 bottom."""
    milky, white = K.material('remote_bottle', (.66, .73, .76), .18), K.material('remote_bottle_cap', (.86, .87, .87), .4)
    side = [(0, .003), (r-.010, .003), (r-.007, 0), (r-.003, .0006), (r, .005)]
    for k in range(7):
        z = .018+.015*k
        side += [(r, z-.005), (r-.0014, z-.0015), (r-.0014, z+.0015), (r, z+.005)]
    neck = height-.0165
    side += [(r, .128), (r-.003, .143), (r-.011, .163), (.0135, neck-.006), (.0125, neck-.0035), (.0125, neck-.0002), (0, neck-.0002)]
    body = K.revolve('bottle', side, milky, 48)
    c = K.revolve('cap', [(0, neck), (cap-.0010, neck), (cap, neck+.0010),
                          *[(cap, z) for z in np.linspace(neck+.0045, height-.0045, 3)], (cap, height-.0012),
                          (cap-.0014, height), (0, height)], white, 48)
    return [K.join(body, c)]
