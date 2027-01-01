"""The meeting table of the DROID recording AUTOLab+7cb094d5+2023-12-13-22h-51m: toy blocks in a black bowl, a paper plate, a white tub and a cloth bag, a room with glass walls at night.

Sizes from one fit of all three cameras: the bowl's rim on the table and in the hand, the plate, the table's edges, the tub and two blocks on the plate (1 to 2 pixels)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.birch_table_objects import _oak_ply

CORNER, YAW, LONG, WIDE = (1.1286, .7482), -136.9, 2.05, .918            # the table: its far left corner seen from the arm, the way its near edge runs


@K.model
def pour_block(size=(.0399, .0332, .0263), rgb=(.015, .36, .27), veneer=True):
    """Painted wooden toy block with small bevels, lying on z = 0. veneer: a paler sheet on the top and one side; coloured faces, no plates of their own, which would touch everything twice."""
    a, b, c = (s/2 for s in size)
    ob = K.box('block', (-a, -b, 0), (a, b, 2*c), K.material('pour_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .5), .0012, 1)
    if veneer:
        ob.data.materials.append(K.material('pour_veneer', (.24, .45, .39), .6))
        for f in ob.data.polygons:
            f.material_index = int(f.normal.z > .9 or f.normal.y < -.9)
    return [ob]


@K.model
def pour_bowl(r=.0852, height=.067, flat=.045, wall=.0032):
    """The matt black bowl of `black_bowl`, same shape, with half as many rows of points up its side (every 4 mm, as the jaws need them): the blocks inside touch it in fewer places."""
    k, h = r/.0856, height/.068
    q = np.array(K.smooth([(flat*.55, wall), (flat, wall), (.0555*k, wall+.0042*h), (.0665*k, wall+.0155*h),
                           (.0750*k, .0345*h), (.0805*k, .052*h), (r-wall*.8, height-.0009)], 5), float)
    n = np.gradient(q, axis=0)
    n = np.column_stack([n[:, 1], -n[:, 0]])/np.hypot(*n.T)[:, None]
    keep = [0]
    for i in range(1, len(q)):
        turn = np.degrees(np.arccos(np.clip(n[i] @ n[keep[-1]], -1, 1)))
        if i == len(q)-1 or turn > 9 or (np.linalg.norm(q[i]-q[keep[-1]]) > .0042 and q[i][0] > flat):
            keep.append(i)
    q, n = q[keep], n[keep]
    out = [(a, max(b, 0)) for a, b in map(tuple, q+wall*n) if a > flat*.6][:-1]
    return [K.revolve('bowl', [(0, 0)]+out+[(r-.0002, height-.0014), (r-.0007, height-.0002), (r-wall*.5, height),
            (r-wall*.8, height-.0009)]+[tuple(p) for p in q[::-1][1:]]+[(0, wall)], K.material('black_bowl',
            (.028, .029, .031), .5), 112)]


@K.model
def pour_ring(r=.0203, hole=.0045, t=.0097):
    """Orange wooden ring, 40 mm wide, lying; 14 sides (.5 mm from round), so that it does not take a quarter of all contacts by itself."""
    return [K.revolve('ring', [(hole, 0), (r-.002, 0), (r, .002), (r, t-.002), (r-.002, t), (hole, t)], K.material('pour_orange', (.86, .33, .0), .45), 14)]


def _pale(path):
    """The oak ply of the other AUTOLab table, paler and yellower, as the ceiling lamp makes it."""
    from PIL import Image
    return T._save(path, np.clip(np.asarray(Image.open(_oak_ply(K.TEX/'oak_ply.jpg')).convert('RGB'))/255.*[1.10, 1.16, .66], 0, .97))


@K.model
def pour_table(ground=-.735):
    """Long pale wooden table on white steel legs, 92 cm wide; its top is z = 0, x and y are the arm's."""
    wood, steel = K.material('pour_oak', rough=.38, image=_pale(K.TEX/'pour_oak.png')), K.material('pour_leg', (.62, .63, .64), .4)
    parts = [K.slab('top', (0, 0, -.030), (LONG, WIDE, 0), wood, .9, .002, 1)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.06, y+.06, -.0302), steel, .004,
                    1) for i, (x, y) in enumerate(((.02, .02), (LONG-.08, .02), (.02, WIDE-.08), (LONG-.08, WIDE-.08)))]
    K.cut_up(parts)
    return [K.move(p, (*CORNER, 0), (0, 0, YAW)) for p in parts]


def _lump(name, r, mat, seed, folds=.16, n=40, m=22):
    """Crumpled cloth: an egg with a flat foot and folds. r: half sizes."""
    g = np.random.default_rng(seed)
    w = [(g.integers(2, 7), g.integers(1, 5), *g.uniform(0, 2*pi, 2), g.uniform(.4, 1.)) for _ in range(7)]
    loops = []
    for i in range(m):
        t = pi*(.012+.976*i/(m-1))
        ring = []
        for k in range(n):
            a = 2*pi*k/n
            d = 1+folds*sin(t)*sum(s*abs(sin(p*a/2+u+q*t)) for p, q, u, _, s in w)/3-folds*.5
            ring.append((r[0]*sin(t)*cos(a)*d, r[1]*sin(t)*sin(a)*d, max(-r[2]*cos(t)*d, -.62*r[2]+.0004*i)+.62*r[2]))
        loops.append(ring)
    return K.loft(name, loops, mat)


def _spiral(path):
    """White cotton printed with an orange spiral of dashes."""
    n = 512
    y, x = np.mgrid[-1:1:n*1j, -1:1:n*1j]
    r, a = np.hypot(x, y), np.arctan2(y, x)
    on = ((r*3.4-a/(2*pi)) % 1 < .42) & (r < .92) & ((a*(2+3*r)*1.3+r*9) % 1.3 > .16)
    return T._save(path, np.where(on[..., None], [.86, .27, .09], [.86, .84, .80]))


@K.model
def pour_tub(size=(.350, .285, .166), wall=.0030):
    """White plastic storage tub with rounded edges and a hole for the hand in each short side, a little wider at the top; standing on z = 0."""
    white = K.material('tub_white', (.80, .79, .77), .45)
    a, b, h = size[0]/2, size[1]/2, size[2]
    sec = lambda g, z: [(*p, z) for p in K.rounded_rect((-a+g, -b+g), (a-g, b-g), .022, 5)]
    out = [sec(.014+.004, 0), sec(.014, .004), sec(.004, h-.012), sec(0, h-.0115), sec(0, h)]
    tub = K.loft('tub', out+[sec(wall+.002, h), sec(wall+.0145, wall), ], white)
    for s in (-1, 1):
        K.cut(tub, K.move(K.extrude(f'hole_{s}', K.rounded_rect((-.034, -.011), (.034, .011), .010, 4), -.03, .03, white, axes='yzx'),
                          (s*(a-.006), 0, h-.040)))
    return [tub]


@K.model
def pour_bag():
    """A white cloth bag with an orange spiral, crumpled, and a pinkish cloth before it."""
    print_, pink = K.material('bag_spiral', rough=.95, image=_spiral(K.TEX/'pour_spiral.png')), K.material('bag_pink', (.86, .72, .61), .95)
    bag = _lump('bag', (.115, .085, .095), print_, 3, .34)
    K.fit_uv(bag, (-.115, -.02), (.115, .17), (0, 2))
    return [K.move(bag, (.115, .065, 0), (0, 0, 20)), K.move(_lump('cloth', (.066, .062, .066), pink, 8, .42), (0, -.025, 0))]


@K.model
def pour_band():
    """A rubber band on the table."""
    return [K.sweep('band', [(.013*cos(a), .008*sin(a), .0009) for a in np.linspace(0, 2*pi*.985, 40)], K.circle(.0008, 6),
                    K.material('band_tan', (.62, .47, .25), .7), up=(0, 0, 1))]


def _chair(name, g):
    """Meeting chair of grey net on a pale frame; it looks along +x, its seat's middle is x = y = 0. g: the floor."""
    net, soft = K.material('pour_net', (.115, .115, .135), .8), K.material('pour_seat', (.13, .13, .155), .95)
    pale, dark = K.material('pour_frame', (.50, .51, .52), .4), K.material('pour_star', (.09, .09, .10), .5)
    s = g+.45
    back = K.extrude(name+'_back', K.rounded_rect((-.235, 0), (.235, .40), .07, 6), -.012, .012, net, .006, 2, axes='yzx')
    parts = [K.box(name+'_seat', (-.24, -.24, s-.03), (.24, .24, s+.025), soft, .025, 3), K.move(back, (-.262, 0, s+.10), (0, -12, 0))]
    for i, y in enumerate((-.262, .262)):
        parts.append(K.sweep(name+f'_arm_{i}', [(.10, y, s-.02), (-.16, y, s+.03), (-.262, y, s+.12), (-.325, y, s+.38)],
                             K.circle(.011, 8), pale, up=(0, 1, 0)))
    parts += [K.box(name+'_post', (-.025, -.025, g+.0902), (.025, .025, s-.0302), dark, .004, 1),
              K.revolve(name+'_hub', [(0, g+.05), (.05, g+.05), (.05, g+.09), (0, g+.09)], dark, 20)]
    for i in range(5):
        a = 2*pi*i/5+.3
        parts.append(K.sweep(name+f'_star_{i}', [(.052*cos(a), .052*sin(a), g+.066), (.30*cos(a), .30*sin(a), g+.055)],
                             K.circle(.014, 8), dark, up=(0, 0, 1)))
        parts.append(K.move(K.revolve(name+f'_wheel_{i}', [(0, -.012), (.026, -.012), (.026, .012), (0, .012)], dark, 16),
                            (.30*cos(a), .30*sin(a), g+.0263), (90, 0, 360*i/5)))
    return parts


@K.model
def pour_room(ground=-.735, h=1.72, light=9., glow=.8):
    """Meeting room at night, its walls along the table: at the table's far left end a wall of dark glass (behind it a dim office with a stack of white boxes) and a dark wooden door with a notice, opposite another
    door and dark glass with a small blue screen, white above. Chairs round the table. In the table's axes: u along its near edge from CORNER, w across it; z = 0 is its top."""
    M = K.material
    carpet, white = M('pour_carpet', (.105, .105, .112), .95), M('pour_white', (.80, .81, .81), .7)
    wood, steel = M('pour_door', (.115, .108, .102), .6), M('pour_post', (.74, .75, .76), .4)
    black = M('pour_black', (.018, .018, .021), .4)
    glass, dim = M('pour_glass', (.035, .040, .048), .12), M('pour_dim', (.060, .063, .070), .9)
    paper, boxes = M('pour_paper', (.72, .73, .74), .8), M('pour_box', (.46, .47, .48), .8)
    U0, U1, W0, W1, G = -.78, 3.6, -2.2, 2.75, ground
    B = K.box
    parts = [B('floor', (-3.4, W0-.1, G-.1), (U1+.1, W1+.1, G), carpet),
             B('ceiling', (-3.4, W0-.1, h), (U1+.1, W1+.1, h+.1), K.material('pour_ceiling', (.80, .81, .81), .7, emit=.22)),
             B('wall_near', (-3.3, W0-.1, G+.0003), (U1, W0, h-.0003), dim),
             B('wall_right', (U1, W0-.1, G+.0003), (U1+.1, W1+.1, h-.0003), white),
             B('office_end', (-3.4, W0-.1, G+.0003), (-3.3, W1+.1, h-.0003), dim),
             # The glass wall at the table's left end: rails and posts only, the office lies open behind it.
             B('rail_low', (U0-.03, W0+.0003, G+.0003), (U0+.03, 1.3897, G+.09), black, .003, 1),
             B('rail_top', (U0-.03, W0+.0003, h-.16), (U0+.03, 1.3897, h-.0003), black, .003, 1),
             B('post_white', (U0-.05, 1.39, G+.0003), (U0+.05, 1.52, h-.0003), steel, .003, 1),
             B('seam_a', (U0-.006, -.30, G+.0903), (U0+.006, -.288, h-.1603), steel),
             B('seam_b', (U0-.006, .55, G+.0903), (U0+.006, .562, h-.1603), steel),
             B('door_a', (U0-.05, 1.5203, G+.0003), (U0, 2.33, 1.40), wood, .003, 1),
             B('door_a_side', (U0-.05, 2.3303, G+.0003), (U0, W1-.0003, 1.40), black, .003, 1),
             B('over_a', (U0-.05, 1.5203, 1.4003), (U0, W1-.0003, h-.0003), white),
             B('note_a', (U0+.0003, 1.76, .62), (U0+.0018, 1.94, .87), paper), B('hinge', (U0+.0003, 2.30, .05), (U0+.02, 2.33, .15), black),
             # The long wall opposite: a door, then dark glass between white posts.
             B('door_b', (U0+.0003, W1, G+.0003), (.05, W1+.05, 1.40), wood, .003, 1),
             B('note_b', (-.48, W1-.0018, .55), (-.33, W1-.0003, .77), paper),
             B('over_b', (U0+.0003, W1, 1.4003), (U1-.0003, W1+.05, h-.0003), white),
             B('post_b', (.0503, W1-.02, G+.0003), (.085, W1+.05, 1.40), steel, .002, 1),
             B('pane_b', (.0853, W1, G+.0903), (1.55, W1+.03, 1.40), glass),
             B('rail_b', (.0853, W1-.01, G+.0003), (1.55, W1+.05, G+.09), black, .002, 1),
             B('post_c', (1.5503, W1-.03, G+.0003), (1.66, W1+.05, 1.40), steel, .003, 1), B('pane_c', (1.6603, W1, G+.0003), (U1-.0003, W1+.03, 1.40), dim),
             B('screen', (.28, W1-.014, .27), (.47, W1-.0003, .38), M('pour_screen', (.12, .16, .75), .4, emit=1.6), .003, 1),
             B('screen_low', (.29, W1-.0155, .275), (.46, W1-.0143, .30), M('pour_screen_b', (.10, .55, .85), .4, emit=1.6))]
    # Behind the glass: a stack of white paper boxes, some on the floor, a blue bin, a table and a chair.
    for i in range(5):
        parts.append(B(f'stack_{i}', (-1.93+.008*(i % 2), .65+.01*(i % 3), G+.0003+.184*i),
                       (-1.69+.008*(i % 2), .95+.01*(i % 3), G+.182+.184*i), boxes, .003, 1))
        parts.append(B(f'stack_mark_{i}', (-1.6817, .72, G+.03+.184*i), (-1.6805, .88, G+.13+.184*i), M('pour_mark', (.25, .26, .27), .8)))
    for i, (u, w, z, a) in enumerate(((-1.10, .82, 0, -30), (-1.11, .83, .2604, -24), (-1.45, .20, 0, 12))):
        parts.append(K.move(B(f'carton_{i}', (-.15, -.19, 0), (.15, .19, .26), boxes, .003, 1), (u, w, G+.0003+z), (0, 0, a)))
    parts += [B('bin', (-1.30, -.35, G+.0003), (-.95, .10, G+.32), M('pour_bin', (.035, .045, .13), .5), .01, 2),
              B('desk', (-2.9, -1.6, G+.70), (-1.6, -.55, G+.73), M('pour_desk', (.27, .22, .11), .5), .003, 1),
              B('desk_leg', (-2.3, -1.1, G+.0003), (-2.2, -1.0, G+.6997), black)]
    # A ring of light and a panel on the ceiling; pale strips in the office.
    lamp = M('pour_lamp', (1., .985, .95), .5, emit=light)
    parts += [K.move(K.revolve('ring', [(.52, -.05), (.59, -.05), (.59, 0), (.52, 0)], lamp, 48), (.75, .62, h-.0203)),
              B('strip_a', (-2.6, -1.2, h-.03), (-2.55, .3, h-.0003), M('pour_strip', (1., .98, .95), .5, emit=glow)),
              B('panel', (1.7, -.9, h-.03), (2.3, -.3, h-.0003), lamp)]
    parts = K.cut_up(parts)
    for n, x, y, a in (('chair_a', .52, .66, 223), ('chair_b', 1.60, -.62, 137), ('chair_c', 1.13, -1.09, 125)):
        parts += [K.move(p, (x, y, 0), (0, 0, a)) for p in _chair(n, G)]
    turn = {p.name for p in parts if p.name.startswith('chair_')}
    return [p if p.name in turn else K.move(p, (*CORNER, 0), (0, 0, YAW)) for p in parts]
