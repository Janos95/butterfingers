"""DROID's IRIS lab, the bright white kitchen (July 2023) with its stove, pots, toaster and rice cooker."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import _cork, lab_stand


def _quartz(path):
    """White stone with thin grey broken veins."""
    n = 2048
    a, b, c = T._noise(n, n, (7, 7), 41), T._noise(n, n, (11, 12), 42), T._noise(n, n, (60, 60), 43)
    vein = np.exp(-(np.abs(a-.5)*120)**1.1)*np.clip((b-.5)*4, 0, 1)+.6*np.exp(-(np.abs(b-.47)*150)**1.1)*np.clip((c-.45)*5, 0, 1)
    rgb = T._mix([.80, .81, .80], [.87, .88, .87], np.clip(.6*a+.6*c-.1, 0, 1))
    return T._save(path, T._mix(rgb, np.broadcast_to([.50, .49, .46], rgb.shape), np.clip(vein, 0, .55)))


def _boards(path):
    n = 1024
    rng = np.random.default_rng(9)
    y, x = np.mgrid[0:n, 0:n]
    row = y*6//n
    shift = rng.integers(0, n, 6)[row]
    tone = rng.uniform(.88, 1.08, 60)[row*5+((x+shift) % n)*2//n]
    rgb = T._mix([.50, .39, .28], [.68, .56, .42], T._noise(n, n, (5, 170), 44))*tone[..., None]
    return T._save(path, np.where(((y*6 % n) < 8)[..., None], np.array([.33, .26, .19]), rgb))


def _brushed(path):
    n = 512
    return T._save(path, T._mix([.47, .47, .46], [.60, .60, .585], T._noise(n, n, (260, 2), 45)))


def _mats():
    return dict(stone=K.material('casserole_quartz', rough=.16, image=_quartz(K.TEX/'casserole_quartz.jpg')),
                white=K.material('casserole_cabinet', (.84, .845, .84), .38),
                wall=K.material('casserole_wall', (.80, .81, .795), .55),
                steel=K.material('casserole_steel', rough=.30, metal=.55, image=_brushed(K.TEX/'casserole_steel.jpg')),
                nickel=K.material('casserole_nickel', (.62, .61, .58), .28, .85),
                black=K.material('casserole_black', (.022, .022, .024), .25),
                iron=K.material('casserole_iron', (.028, .028, .030), .62), seam=K.material('casserole_seam', (.40, .40, .40), .7))


def _pull(name, a, b, mat, out=.032):
    """Flat bar handle in front (-x) of a cabinet from point a to b (y, z)."""
    a, b = np.array(a), np.array(b)
    w = np.array([abs(b[1]-a[1]) > abs(b[0]-a[0]), abs(b[1]-a[1]) <= abs(b[0]-a[0])])*.006
    lo, hi = np.minimum(a, b)-w, np.maximum(a, b)+w
    bar = K.box(name, (-out-.008, *lo), (-out, *hi), mat, .002, 1)
    for p in (a, b):
        q = np.where(w > 0, w, .006)
        c = np.clip(p, lo+q, hi-q)
        bar = K.join(bar, K.box('post', (-out-.004, *(c-q*.8)), (-.0002, *(c+q*.8)), mat))
    return bar


def _front(name, y0, y1, z0, z1, m, pull=None, flat=False):
    """A shaker door or drawer front, 20 mm thick, its outer face at x = 0 looking to -x. pull: 'mid' across, 'left'/'right' upright at that side, 'up' at the top end, 'low' at the lower."""
    y0, y1, z0, z1 = y0+.0015, y1-.0015, z0+.0015, z1-.0015
    f = .055
    out = [K.box(name, (.006, y0, z0), (.020, y1, z1), m['white'])]
    if flat:
        out[0] = K.box(name, (0, y0, z0), (.020, y1, z1), m['white'], .0015, 1)
    else:
        out += [K.box(f'{name}_{i}', (0, a, c), (.0058, b,
                                      d), m['white']) for i, (a, b, c, d) in enumerate(((y0, y0+f, z0, z1),
                                      (y1-f, y1, z0, z1), (y0+f+.0002, y1-f-.0002, z0, z0+f),
                                      (y0+f+.0002, y1-f-.0002, z1-f, z1)))]
    if pull == 'mid':
        c, z = (y0+y1)/2, (z0+z1)/2
        out.append(_pull(name+'_pull', (c-.065, z), (c+.065, z), m['nickel']))
    elif pull:
        side, end = pull.split()
        y, z = y0+.028 if side == 'low' else y1-.028, (z1-.20 if end == 'up' else z0+.05)
        out.append(_pull(name+'_pull', (y, z), (y, z+.14), m['nickel']))
    return out


@K.model
def white_kitchen(ground=-.915, lights=7., day=2.5, island=True):
    """The white kitchen. z = 0 is the counters' top. Origin: the middle of the stove's front edge; x to the wall behind the stove, y along that wall to the corner on the left.
    The stove itself (steel_stove) and all that stands on the counters are models of their own."""
    m = _mats()
    floor = K.material('casserole_floor', rough=.45, image=_boards(K.TEX/'casserole_boards.jpg'))
    lamp, sky = K.material('casserole_lamp', (1., .98, .94), .5, emit=lights), K.material('casserole_day', (.86, .93, 1.), .5, emit=day)
    F, WALL, IN, LEFT, END, T0 = -.063, .600, 1.340, 2.003, -1.54, -.040        # front edge, wall behind the stove, inner corner, left wall, right end, slab
    x0, y0, h = -4.2, -3.9, 1.62
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (WALL+.1, LEFT+.1, ground), floor, .9, 1),
             K.box('wall_stove', (WALL, y0-.1, ground), (WALL+.1, LEFT+.1, h), m['wall']),
             K.box('wall_left', (x0-.1, LEFT, ground), (WALL, LEFT+.1, h), m['wall']),
             K.box('wall_far', (x0-.1, y0-.1, ground), (WALL, y0, h), m['wall']),
             K.box('wall_back', (x0-.1, y0, ground), (x0, LEFT, h), m['wall']), K.box('ceiling', (x0-.1, y0-.1, h), (WALL+.1, LEFT+.1, h+.08), m['wall'])]
    parts += [K.slab('top_stove', (F, END, T0), (WALL-.0002, LEFT-.0002, 0), m['stone'], .8, .002, 1),
              K.slab('top_left', (-1.75, IN, T0), (F-.0002, LEFT-.0002, 0), m['stone'], .8, .002, 0)]
    # Base cabinets: bodies, a dark toe kick, fronts
    zb, zd = ground+.10, -.215
    parts += [K.box('body_stove', (-.0128, END+.02, zb), (WALL-.0002, LEFT-.0002, T0-.0002), m['seam']),
              K.box('body_left', (-1.73, IN+.0502, zb), (-.0130, LEFT-.0002, T0-.0002), m['seam']),
              K.box('kick_stove', (.05, END+.03, ground+.0002), (WALL-.01, LEFT-.01, zb-.0002), m['black']),
              K.box('kick_left', (-1.72, IN+.11, ground+.0002), (.0498, LEFT-.01, zb-.0002), m['black']),
              K.box('side_right', (-.0330, END+.0002, ground+.0002), (WALL-.0002, END+.0198, T0-.0002), m['white'])]
    run, left = [], []
    for i, (a, b) in enumerate(((.385, .845), (.845, 1.335))):
        run += _front(f'drawer_a{i}', a, b, zd, T0-.012, m, 'mid')+_front(f'door_a{i}', a, b, zb, zd, m, ('high up', 'low up')[i])
    for i, (a, b) in enumerate(((-.835, -.385), (-1.52, -.835))):
        run += _front(f'drawer_b{i}', a, b, zd, T0-.012, m, 'mid')
        run += _front(f'drawer_c{i}', a, b, zd-.19, zd, m, 'mid')+_front(f'drawer_d{i}', a, b, zb, zd-.19, m,
                      'mid') if i == 0 else _front(f'door_b{i}', a, b, zb, zd, m, 'high up')
    parts += [K.move(p, (-.0330, 0, 0)) for p in run]
    for i, (a, b) in enumerate(((.055, .62), (.62, 1.20), (1.20, 1.72))):
        left += _front(f'drawer_l{i}', a, b, zd, T0-.012, m, 'mid')+_front(f'door_l{i}', a, b, zb, zd, m, ('low up', 'high up', 'low up')[i])
    parts += [K.move(p, (0, IN+.030, 0), (0, 0, 90)) for p in left]
    # Oven under the stove
    parts += [K.box('oven', (-.045, -.380, zb), (-.0130, .380, T0-.012), m['black'], .003, 1),
              K.box('oven_panel', (-.0470, -.375, -.165), (-.0452, .375, T0-.016), K.material('casserole_glass', (.012, .012, .014), .08)),
              K.box('oven_frame', (-.0470, -.375, zb+.01), (-.0452, .375, zb+.06), m['steel']),
              _bar('oven_bar', (-.078, -.34, -.205), (-.078, .34, -.205), .009, m['steel'])]
    parts += [K.box(f'oven_post_{i}', (-.078, y-.008, -.212), (-.0452, y+.008, -.198), m['steel']) for i, y in enumerate((-.30, .30))]
    # Upper cabinets, hood, microwave
    up = .335
    parts += [K.box('hood', (.025, -.380, .640), (WALL-.0002, .380, .750), m['steel'], .004, 1),
              K.box('hood_low', (.12, -.35, .636), (WALL-.03, .35, .6398), m['nickel']),
              K.box('over_hood', (WALL-up, -.383, .7502), (WALL-.0002, .383, h-.0002), m['white'])]
    parts += [K.box('upper_right', (WALL-up, -1.50, .480), (WALL-.0002, -.3834, h-.0002), m['white'])]
    for i, (a, b) in enumerate(((-.76, -.385), (-1.13, -.76), (-1.50, -1.13))):
        parts += [K.move(p, (WALL-up-.0202, 0, 0)) for p in _front(f'upper_{i}', a, b, .500, 1.48, m, ('low low', 'high low', 'high low')[i])]
    parts += [K.box('micro_box', (.030, .3834, .467), (WALL-.0002, 1.171, h-.0002), m['white'], .003, 1),
              K.box('micro', (.010, .418, .507), (.0298, 1.154, .960), m['steel'], .003, 1),
              K.box('micro_glass', (.0068, .60, .555), (.0098, 1.110, .915), K.material('casserole_glass', (.012, .012, .014), .08)),
              K.box('micro_keys', (.0068, .445, .555), (.0098, .592, .915), m['black'])]
    parts += [K.box('upper_corner', (WALL-up, 1.1712, .480), (WALL-.0002, LEFT-.0002, h-.0002), m['white']),
              K.box('upper_left', (-1.75, LEFT-up, .480), (WALL-up-.0002, LEFT-.0002, h-.0002), m['white'])]
    parts += [K.move(p, (WALL-up-.0202, 0, 0)) for p in _front('upper_c', 1.175, 1.64, .500, 1.48, m, 'low low')]
    for i, (a, b) in enumerate(((-.24, .26), (.26, .76), (.76, 1.26), (1.26, 1.74))):
        parts += [K.move(p, (0, LEFT-up-.0202, 0), (0, 0, 90)) for p in _front(f'upper_l{i}', a, b, .500, 1.48, m, ('high low', 'low low')[i % 2])]
    # The rest of the room: island, steel fridge between cabinets, bright windows
    if island:
        parts += [K.slab('island_top', (-2.55, -2.5, T0), (-1.42, -.35, 0), m['stone'], .8, .002, 1),
                  K.box('island', (-2.5, -2.46, zb), (-1.4732, -.39, T0-.0002), m['seam'])]
        for i in range(4):
            a = -2.44+.51*i
            parts += [K.move(p, (-1.4530, 0, 0), (0, 0, 180)) for p in _front(f'drawer_i{i}', -a-.51, -a, zd, T0-.012, m,
                             'mid')+_front(f'door_i{i}', -a-.51, -a, zb, zd, m, 'low up')]
    parts += [K.box(f'fridge_{i}', (a, y0+.0002, ground+.03), (a+.446, y0+.72, .88), m['steel'], .008, 2) for i, a in enumerate((-1.10, -.65))]
    parts += [_bar(f'fridge_bar_{i}', (a, y0+.765, -.45), (a, y0+.765, .70), .011, m['nickel']) for i, a in enumerate((-.70, -.60))]
    parts += [K.box('tall_right', (-.18, y0+.0002, ground+.0002), (WALL-.0002, y0+.62, 0), m['white']),
              K.box('tall_top', (-.18, y0+.0002, .48), (WALL-.0002, y0+.35, h-.0002), m['white']),
              K.box('over_fridge', (-1.12, y0+.0002, .92), (-.1802, y0+.60, h-.0002), m['white'])]
    parts += [K.box(f'window_{i}', (x0+.0002, y, -.45), (x0+.012, y+1.15, 1.25), sky) for i, y in enumerate((-3.2, -1.8, -.4))]
    parts += [K.box(f'lamp_{i}', (x-.28, y-.28, h-.02), (x+.28, y+.28, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((-.75, .1), (-.75, 1.0), (-.75, -1.3), (-2.4, -.4), (-2.4, -2.2)))]
    parts += [K.box('outlet', (WALL-.006, 1.70, .27), (WALL-.0002, 1.82, .35), K.material('casserole_outlet', (.86, .86, .85), .4), .002, 1),
              K.box('outlet_r', (WALL-.006, -.86, .15), (WALL-.0002, -.74, .23), K.material('casserole_outlet', (.86, .86, .85), .4), .002, 1)]
    return K.cut_up(parts)


def _bar(name, a, b, r, mat, n=12):
    return K.sweep(name, [tuple(a), tuple(b)], K.circle(r, n), mat, (0, 0, 1) if abs(a[2]-b[2]) < 1e-6 else (1, 0, 0))


def _knob(name, m, r=.0195, face=.0225, top=.0390, wide=.0180, narrow=.0136, half=.0190):
    """Stove knob on z = 0: a round body and across it a bar with leaning sides; its mark points to -x. The jaws hold the bar and rest on the round face."""
    body = K.revolve(name, [(0, .0002), (r+.0015, .0002), (r+.0015, .0040), (r, .0050), (r, face-.0012), (r-.0012, face), (0, face)], m['nickel'], 48)
    rows = []
    for z in np.linspace(face-.004, top-.0012, 7).tolist()+[top]:
        w = np.interp(z, (face, top), (wide, narrow))-(.0016 if z == top else 0)
        d = half-(.0008 if z == top else 0)
        rows.append([(x, y, z) for x, y in K.subdivide(K.rounded_rect((-d, -w/2), (d, w/2), .0016, 2), .003)])
    n = min(len(q) for q in rows)
    if any(len(q) != n for q in rows):                   # same number of points in every ring
        ring = K.subdivide(K.rounded_rect((-half, -wide/2), (half, wide/2), .0016, 2), .003)
        rows = [[(x*(half-(.0008 if z == top else 0))/half,
                  y*(np.interp(z, (face, top), (wide, narrow))-(.0016 if z == top else 0))/wide,
                  z) for x, y in ring] for z in np.linspace(face-.004, top-.0012, 7).tolist()+[top]]
    bar = K.loft('bar', rows, m['nickel'])
    mark = K.box('mark', (-half+.0012, -.0013, top-.0006), (-half+.0125, .0013, top+.0004), m['black'])
    return K.join(K.join(body, bar), mark)


KNOBS = dict(a=(.0560, .1130), b=(.1100, .0660), c=(.1100, 0.), d=(.1100, -.0660), e=(.0560, -.1130))


@K.model
def steel_stove():
    """The steel gas stove let into the counter, five knobs in front, cast iron grates 47 mm over the counter. Origin and axes of white_kitchen. Its left outer knob turns: joint `knob`, 0 = off, plus = to the left."""
    m = _mats()
    z = .0070
    dial, brass = K.material('casserole_print', (.05, .05, .05), .6), K.material('casserole_burner', (.10, .10, .105), .45, .4)
    parts = [K.extrude('tray', K.rounded_rect((0, -.381), (.535, .381), .014), .0002, z, m['steel'], .0022, 2)]
    K.box_uv(parts[0], 2.)
    for n, (x, y) in KNOBS.items():
        k = K.move(_knob(f'knob_{n}' if n != 'a' else 'knob', m), (0, 0, 0))
        if n != 'a':
            parts.append(K.move(k, (x, y, z)))
        else:
            k.location = (x, y, z)
            knob = k
        # printed scale: OFF in front, a dot for LITE, arcs
        parts += [K.box(f'off_{n}', (x-.0290, y-.0055, z+.0001), (x-.0255, y+.0055, z+.0004), dial)]
        c, s = cos(radians(180-56)), sin(radians(180-56))
        parts += [K.move(K.revolve(f'dot_{n}', [(0, 0), (.0012, 0), (.0012, .0003), (0, .0003)], dial, 8), (x+.026*c, y+.026*s-2*.026*s, z+.0001))]
        arc = [(x-.0265*cos(t), y-.0265*sin(t), z+.0003) for t in np.radians(np.linspace(80, 150, 9))]
        parts.append(K.sweep(f'arc_{n}', arc, [(-.0005, -.0002), (.0005, -.0002), (.0005, .0001), (-.0005, .0001)], dial, (0, 0, 1)))
    pit = [(.040, .366), (.040, .174), (.150, .082), (.150, -.082), (.040, -.174), (.040, -.366), (.522, -.366), (.522, .366)]
    parts.append(K.extrude('pit', pit[::-1], z+.0002, z+.0010, K.material('casserole_enamel', (.05, .05, .052), .3)))
    for i, (x, y) in enumerate(((.180, .255), (.410, .255), (.300, .0), (.180, -.255), (.410, -.255))):
        parts.append(K.move(K.revolve(f'burner_{i}', [(0, 0), (.050, 0), (.050, .010), (.036, .012), (.036, .020), (.030, .023), (0, .023)], brass, 32),
                            (x, y, z+.0012)))
    # Grates: bars 11 mm wide, tops 47 mm over the counter; the outer two are cut off slantwise beside the knobs.
    lo, hi = .0330, .0470

    def rail(name, p, q):
        p, q = np.array(p, float), np.array(q, float)
        d = (q-p)/np.linalg.norm(q-p)
        s = np.array([-d[1], d[0]])*.0055
        return K.extrude(name, [tuple(p-s), tuple(q-s), tuple(q+s), tuple(p+s)], lo, hi, m['iron'], .0015, 1)

    def rails(name, path):
        ob = None
        for k, (p, q) in enumerate(zip(path, path[1:])):
            r = rail(f'{name}_{k}', p, q)
            ob = r if ob is None else K.join(ob, r)
        ob.name = name
        return ob
    for s, t in ((1, 'l'), (-1, 'r')):
        edge = [(.080, .355*s), (.080, .205*s), (.150, .140*s), (.505, .140*s), (.505, .355*s), (.080, .355*s)]
        parts.append(rails(f'grate_{t}', edge))
        for i, y in enumerate((.180, .220, .260, .300)):
            a = .080 if y > .205 else .107
            parts.append(rails(f'bar_{t}{i}', [(a+.0058, y*s), (.4992, y*s)]))
        parts += [K.box(f'foot_{t}{i}', (x-.005, y*s-.005, z+.0012), (x+.005, y*s+.005, lo-.0002),
                        m['iron']) for i, (x, y) in enumerate(((.105, .345), (.105, .215), (.495, .345), (.495, .150)))]
    parts.append(rails('grate_m', [(.170, .130), (.170, -.130), (.505, -.130), (.505, .130), (.170, .130)]))
    parts += [rails(f'bar_m{i}', [(.1758, y), (.4992, y)]) for i, y in enumerate((-.078, -.026, .026, .078))]
    parts += [K.box(f'foot_m{i}', (x-.005, y-.005, z+.0012), (x+.005, y+.005, lo-.0002),
                    m['iron']) for i, (x, y) in enumerate(((.176, .122), (.176, -.122), (.495, .122), (.495, -.122)))]
    return parts+[knob], dict(knob=dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-3), radians(240)], q0=0.))


def _strap(name, half, high, mat, width=.021, thick=.0030):
    """Arched flat steel handle of a lid along x, its feet on z = 0."""
    line = [(-half, 0, .0016), (-half+.010, 0, .0018), (-half+.024, 0, .010), (-.62*half, 0, .60*high),
            (-.33*half, 0, .94*high), (0, 0, high), (.33*half, 0, .94*high), (.62*half, 0, .60*high), (half-.024, 0, .010),
            (half-.010, 0, .0018), (half, 0, .0016)]
    return K.sweep(name, K.smooth(line, 5), K.rounded_rect((-width/2, -thick/2), (width/2, thick/2), .0012, 2), mat, (0, 1, 0))


@K.model
def casserole_pan(r=.1025, height=.107, lid=True, handle=.185, turn=0., rgb=(.80, .78, .70)):
    """White ceramic saucepan on z = 0 with a flat steel handle towards +x; lid: closed by its white lid with an arched steel handle (turn: its direction)."""
    white, grey = K.material('casserole_pan_white', rgb, .22), K.material('casserole_pan_inside', (.16, .16, .165), .3)
    steel = K.material('casserole_pan_steel', (.60, .60, .59), .25, .9)
    w = .0035
    out = [(0, 0), (r-.018, 0), (r-.007, .003), (r-.0015, .012), (r, .024), (r, height*.6), (r, height-.002), (r-.001, height)]
    inn = [(r-w, height-.001), (r-w, height*.6), (r-w, .026), (r-w-.004, .010), (r-.022, .0052), (0, .0052)]
    pan = K.revolve('pan', out+inn, white, 72)
    K.paint(pan, grey, lambda c, n: n.x*c.x+n.y*c.y < -.2*c.xy.length or (n.z > .5 and c.z < .02))
    grip = K.sweep('grip',
                   K.smooth([(r+.0002, 0, height-.036), (r+.018, 0, height-.034), (r+.045, 0, height-.018), (r+handle, 0, height+.022)], 6),
                   K.rounded_rect((-.0105, -.0032), (.0105, .0032), .002, 2), steel, (0, 1, 0))
    parts = [pan, grip, K.move(K.box('rivets', (0, -.026, -.010), (.0045, .026, .010), steel, .004, 2), (r-.0012, 0, height-.036))]
    if lid:
        parts += [K.move(p, (0, 0, height+.0004), (0, 0, turn)) for p in _lid(r+.001, white, steel)]
    return parts


def _lid(r, white, steel):
    top = K.revolve('lid', [(0, -.0010), (r-.012, -.0010), (r-.001, 0), (r, .0020), (r-.0012, .0040), (r*.7, .0085), (r*.35, .0110), (0, .0118)], white, 72)
    return [top, K.move(_strap('lid_grip', .070, .030, steel), (0, 0, .0106))]


@K.model
def casserole(r=.128, height=.118):
    """Pale blue enamelled casserole on z = 0, closed, with two loop handles along y and a steel knob on its lid."""
    blue, steel = K.material('casserole_blue', (.72, .80, .83), .2), K.material('casserole_pan_steel', (.60, .60, .59), .25, .9)
    pot = K.revolve('casserole', [(0, 0), (r-.034, 0), (r-.016, .006), (r-.006, .024), (r-.003, height*.6),
                                  (r-.001, height-.004), (r+.0015, height), (r+.0015, height+.008), (r-.004, height+.011),
                                  (r*.7, height+.024), (r*.3, height+.032), (0, height+.033)], blue, 72)
    parts = [pot, K.move(K.revolve('lid_knob', [(0, 0), (.009, 0), (.008, .010), (.018, .016), (.019, .022), (.012, .028), (0, .029)], steel, 32),
                         (0, 0, height+.0328))]
    for i, s in enumerate((1, -1)):
        line = K.smooth([(-.050, s*(r-.018), height-.018), (-.044, s*(r+.012), height-.016),
                         (-.026, s*(r+.022), height-.015), (.026, s*(r+.022), height-.015), (.044, s*(r+.012), height-.016),
                         (.050, s*(r-.018), height-.018)], 5)
        parts.append(K.sweep(f'ear_{i}', line, K.rounded_rect((-.0085, -.0065), (.0085, .0065), .004, 3), blue, (0, 0, 1)))
    return parts


@K.model
def cork_trivet(r=.090, h=.009):
    """Round cork mat."""
    cork = K.material('cork_trivet', rough=.9, image=_cork(K.TEX/'cork.jpg'))
    return [K.box_uv(K.revolve('cork', [(0, 0), (r-.002, 0), (r, .002), (r, h-.002), (r-.002, h), (0, h)], cork, 56), 3.)]


@K.model
def casserole_kettle(r=.074, height=.215):
    """Steel water kettle with a black handle towards +x."""
    steel, black = K.material('casserole_pan_steel', (.60, .60, .59), .25, .9), K.material('casserole_black', (.022, .022, .024), .25)
    body = K.revolve('kettle',
                     [(0, 0), (r+.004, 0), (r+.004, .016), (r, .020), (r-.008, height*.6), (r-.016, height-.012), (r-.024, height), (0, height+.004)],
                     steel, 48)
    K.paint(body, black, lambda c, n: c.z < .018 or c.z > height-.006)
    return [body, K.sweep('kettle_grip',
                          K.smooth([(r-.020, 0, height-.010), (r+.030, 0, height-.004), (r+.050, 0, height-.050), (r+.040, 0, .085), (r-.004, 0, .060)], 5),
                          K.rounded_rect((-.011, -.007), (.011, .007), .003, 2), black, (0, 1, 0))]


@K.model
def casserole_stand(ground=-.75):
    """lab_stand on legs down to this floor."""
    black = K.material('stand_black', (.030, .032, .036), .38)
    return [p for p in lab_stand() if not p.name.startswith('stand_leg')]+[K.box(f'stand_leg_{i}', (x, y, ground+.0002),
            (x+.05, y+.05, -.0452), black, .003,
            1) for i, (x, y) in enumerate(((-.60, -.44), (.11, -.42), (-.60, .24), (.11, .23)))]


@K.model
def casserole_basket(r=.150):
    """Wicker basket on z = 0 with a high hoop handle and dark things in it."""
    cane, dark = K.material('casserole_cane', (.42, .25, .11), .8), K.material('casserole_dark', (.09, .08, .075), .7)
    rows = [(0, 0), (r*.62, 0)]+[(r*(.62+.38*t)+(.0016 if i % 2 else 0), .100*t) for i, t in enumerate(np.linspace(.06, 1, 13))]
    inn = [(a-.007, max(b, .007)) for a, b in rows[:1:-1]]
    parts = [K.revolve('basket', rows+inn+[(0, .007)], cane, 48),
             K.sweep('hoop', [(r*.97*cos(t), 0, .092+.215*sin(t)) for t in np.linspace(0, pi, 25)], K.circle(.0045, 8), cane, (0, 1, 0))]
    return parts+[K.move(K.revolve('fill', [(0, 0), (r*.70, 0), (r*.78, .030), (r*.5, .062), (0, .072)], dark, 24), (0, 0, .0085))]


@K.model
def casserole_spatula():
    """Flat wooden spatula lying on z = 0 along x."""
    wood = K.material('casserole_spoon_wood', (.66, .50, .28), .6)
    line = [(-.150, -.009), (.030, -.010), (.060, -.026), (.120, -.030), (.140, -.024), (.150, 0), (.140, .024),
            (.120, .030), (.060, .026), (.030, .010), (-.150, .009), (-.157, 0)]
    return [K.extrude('spatula', line, 0, .007, wood, .002, 2)]


@K.model
def casserole_toaster(travel=.0675):
    """Two-slot toaster on z = 0: glossy white sides with black dots, steel front and top. Front looks to -x; the lever's head stands out of it. Origin: middle of the front's lower edge.
    Joint `lever` slides down (-z), 0 = up; its limit is the stop."""
    white, dot, m = K.material('casserole_toaster_white', (.86, .86, .84), .14), K.material('casserole_dot', (.03, .03, .03), .3), _mats()
    steel, black, dark = K.material('casserole_toaster_steel', (.63, .63, .62), .22, .85), m['black'], K.material('casserole_slot', (.01, .01, .01), .9)
    W, L, H, z0 = .138, .285, .190, .014
    parts = []
    # Body as a tube of rounded cross-section along x with the two slots cut into its top
    ring = K.subdivide(K.rounded_rect((-W/2, z0), (W/2, H), .030, 8), .02)
    n = len(ring)
    rows = [[(x, y*(1-e/W*2), z0+(z-z0)*(1-e/H)+e/2) for y, z in ring] for x, e in ((.0002, .004), (.004, .0), (.10, 0.), (.19, 0.), (L-.010, 0.), (L, .010))]
    body = K.loft('toaster', rows, white)
    cuts = [K.box(f'cut_{i}', (.048, y-.014, .075), (.245, y+.014, .30), dark) for i, y in enumerate((-.027, .027))]
    for c in cuts:
        body = K.cut(body, c)
    K.paint(body, steel, lambda c, nn: (nn.z > .75 and c.z > H-.02) or nn.x < -.6)
    K.paint(body, dark, lambda c, nn: .047 < c.x < .246 and abs(abs(c.y)-.027) < .0145 and c.z < H-.0015 and c.z > .07)
    parts.append(body)
    for s in (1, -1):
        for i in range(4):
            for j in range(3):
                x, z = .040+.076*i+(.038 if j % 2 else 0), .050+.045*j
                if x < .262:
                    parts.append(K.move(K.revolve(f'dot_{s}{i}{j}', [(0, 0), (.0125, 0), (.0125, .0004), (0, .0004)], dot, 20),
                                        (x, s*(W/2+.0001), z), (-90*s, 0, 0)))
    # Front: slot plate, groove as two dark strips on either side of the lever's neck, three buttons, dial
    parts += [K.box('plate', (-.0022, -.058, .024), (0, .058, .170), steel, .001, 1), K.box('groove', (-.0026, -.0055, .058), (-.0023, .0015, .164), dark)]
    for i, y in enumerate((-.002, .019, .040)):
        parts.append(K.move(K.revolve(f'button_{i}', [(0, 0), (.0062, 0), (.0062, .003), (.0050, .0042), (0, .0042)],
                                      K.material('casserole_button', (.75, .75, .74), .3), 24), (-.0024, y, .039), (0, -90,
                                      0)))
    parts.append(K.move(K.revolve('dial', [(0, 0), (.0115, 0), (.0115, .006), (.0125, .010), (.0120, .017), (.0085, .0205), (0, .0215)], black, 32),
                        (-.0024, -.031, .037), (0, -90, 0)))
    parts += [K.move(K.revolve(f'foot_{i}', [(0, 0), (.010, 0), (.011, z0-.0002), (0, z0-.0002)], black, 16),
                     (x, y, 0)) for i, (x, y) in enumerate(((.035, .055), (.035, -.055), (L-.04, .055), (L-.04, -.055)))]
    # The lever: neck and a round flat head, its top 7 mm over the joint's origin
    cy, cz = -.002, .139
    neck = K.box('neck', (-.012, -.0030, -.0045), (-.0030, .0030, .0045), black)
    head = K.move(K.revolve('lever',
                            [(0, -.0070), (.0140, -.0070), (.0160, -.0050), (.0160, .0050), (.0140, .0070), (.010, .0073), (.005, .0074), (0, .0074)],
                            black, 40), (-.0225, 0, 0))
    lever = K.join(head, neck)
    lever.name = 'lever'
    lever.location = (0, cy, cz)
    return parts+[lever], dict(lever=dict(joint='slide', axis=[0., 0., 1.], limits=[-travel, 0.], q0=0.))


@K.model
def purifier():
    """White round air purifier with a grey grille on z = 0."""
    white, grey = K.material('casserole_toaster_white', (.86, .86, .84), .14), K.material('casserole_grille', (.38, .39, .40), .6)
    return [K.revolve('purifier',
                      [(0, 0), (.098, 0), (.104, .008), (.104, .165), (.103, .167), (.103, .170), (.104, .172), (.104, .318), (.094, .332), (0, .334)],
                      white, 48)]+[K.revolve(f'rib_{i}',
                      [(.1042, .020+.017*i), (.1050, .020+.017*i), (.1050, .026+.017*i), (.1042, .026+.017*i)], grey, 48,
                      ) for i in range(8)]


@K.model
def pan_rack():
    """Steel rack on z = 0 with two white pans on edge, one behind the other along y; their handles lean down to -x."""
    white, steel = K.material('casserole_pan_white', (.80, .78, .70), .22), K.material('casserole_pan_steel', (.60, .60, .59), .25, .9)
    inside = K.material('casserole_pan_inside', (.16, .16, .165), .3)
    parts = [_bar(f'rail_{i}', (x, -.17, .006), (x, .17, .006), .0045,
                  steel) for i, x in enumerate((-.07, .07))]+[K.box('wall', (-.09, -.1735, 0), (.09, -.1702, .135), steel,
                  .001, 1)]
    for i, (y, r, h) in enumerate(((-.100, .135, .060), (.010, .135, .060))):
        pan = K.revolve(f'pan_{i}', [(0, 0), (r-.02, 0), (r-.004, .012), (r, h), (r-.004, h), (r-.008, .015), (r-.024, .004), (0, .004)], white, 56)
        K.paint(pan, inside, lambda c, n, r=r, h=h: n.x*c.x+n.y*c.y < -.2*c.xy.length or (n.z > .5 and c.z < h-.005))
        grip = K.sweep('grip', K.smooth([(r+.0002, 0, h-.014), (r+.04, 0, h-.006), (r+.17, 0, h+.012)], 5),
                       K.rounded_rect((-.010, -.003), (.010, .003), .002, 2), steel, (0, 1, 0))
        ob = K.join(pan, grip)
        ob.name = f'pan_{i}'
        parts.append(K.move(K.move(ob, (0, 0, 0), (0, 0, 203)), (0, y, r+.0108), (90, 0, 0)))
    return parts
