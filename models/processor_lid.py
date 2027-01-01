"""Food processor in pieces: motor block with the loose cap that covers its second drive, bowl, lid and biscuits. mm in the comments and numbers, metres in the meshes."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, processor_kitchen as kitchen
from models.processor_and_chess import _arc, rows

DECK, STEP, FLANGE = 104., 14., 4.5                    # top of the block, height of the round step on it, thickness of the step's rim
CY, TURN = 16., 22.                                    # the step's middle towards the back, turn from dropping in to the stop
LUGS = ((95., 34.), (-46., 26.), (8., 15.))            # middle and length in degrees, cap locked and looking to the front
PLAY = 2.5                                             # degrees beside each lug


def mm(p):
    return [(a/1e3, b/1e3) for a, b in p]


def ring(name, r0, r1, z0, z1, mat, n=96):
    return K.revolve(name, mm([(r0, z0), (r1, z0), (r1, z1), (r0, z1), (r0, z0)][:-1]), mat, n)


def refine(ob, n, rings, start=0, cx=0., fraction=1.):
    """Split only the specified outer rings of a turned shell or elliptic loft.

    The chord midpoint of each original segment is cos(pi/n) times the
    ellipse radius there. Keep all endpoints. Ease only partway out on the
    thinner mouldings to limit the extra volume and change in grip width.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    edges = []
    for j in rings:
        row = [bm.verts[start+j*n+k] for k in range(n)]
        edges.extend(bm.edges.get((row[k-1], row[k])) for k in range(n))
    result = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    scale = fraction*(1/cos(pi/n)-1)
    for v in result['geom_split']:
        if isinstance(v, bmesh.types.BMVert):
            v.co.x += (v.co.x-cx)*scale
            v.co.y += v.co.y*scale
    bm.to_mesh(ob.data)
    bm.free()


def _block():
    white, grey = K.material('workshop_mb_white', (.905, .91, .909), .25), K.material('workshop_mb_grey', (.57, .62, .675), .32)
    dark, pale = K.material('workshop_mb_dark', (.10, .11, .12), .5), K.material('workshop_mb_step', (.69, .73, .77), .3)
    d = DECK
    deck = K.revolve('deck', mm([(0, d-3), (90.4, d-3), (90.4, d), *[(r, d) for r in rows(80, 10, 10)], (0, d)]), grey, 96)
    parts = [deck, *kitchen.housing(white)]
    step = [K.revolve('core',
                      mm([(0, d-1), (50, d-1), *[(50, d+z) for z in rows(0, STEP, 3.5)], *[(r, d+STEP) for r in rows(44, 8, 6)], (0, d+STEP)]),
                      kitchen.coupling(), 96)]
    K.fit_uv(step[0], (-.051, -.051), (.051, .051))
    gaps = sorted(((m+TURN-w/2-PLAY) % 360, (m+TURN+w/2+PLAY) % 360) for m, w in LUGS)
    for k, (_, a) in enumerate(gaps):                    # the rim between two notches
        b = gaps[(k+1) % 3][0]
        step.append(_arc(f'rim_{k}', 49., 57., d+STEP-FLANGE, d+STEP, a, b if b > a else b+360, pale, 3., .3))
    for k, (m, w) in enumerate(LUGS[:2]):                # what stops the lugs: at the end of the groove and behind the notch
        for j, a in enumerate((m-w/2-5.5, m+TURN+w/2+PLAY)):
            step.append(_arc(f'stop_{k}{j}', 49., 56.8, d-.5, d+STEP-FLANGE+.3, a, a+5, pale, 2.5))
    drive = [ring('drive_ring', 13, 16, d+STEP-1, d+STEP+1.2, dark, 40),
             K.revolve('drive_hub', mm([(0, d+STEP-1), (6.5, d+STEP-1), (6.5, d+STEP+1), (0, d+STEP+1)]), pale, 32)]
    drive += [K.move(K.box(f'drive_{k}', (.0064, -.001, (d+STEP-1)/1e3), (.0135, .001, (d+STEP+1)/1e3), grey), rot=(0, 0, 60*k)) for k in range(6)]
    parts += [K.move(q, (0, CY/1e3, 0)) for q in step+drive]
    return parts+kitchen.keypad()


@K.model
def drive_cap():
    """The cap: 127 mm across its foot, 62 high, 77 across the part that is taken hold of. Origin in the middle of its lower edge, drawn as it is when locked: the maker's name looks to -y."""
    grey, pale = K.material('workshop_cap', (.647, .698, .769), .32), K.material('workshop_cap_tab', (.89, .89, .88), .4)
    out = [(59.8, 0), (62.6, 0), (63.4, .8), (63.4, 7), (62.2, 14), (58, 20), (50, 26.5), (43, 32), (39.6, 37),
           (38.6, 42), (38.5, 47), (38.4, 52), (38.2, 57), (36.6, 60.6), (33, 62), (22, 62), (11, 62), (0, 62)]
    inn = [(0, 59.4), (32, 59.4), (35.4, 57), (35.8, 42), (37, 36), (41, 30), (48.5, 24), (56, 18), (59.2, 13), (59.8, 7)]
    shell = K.revolve('cap', mm(out+inn), kitchen.cap_print(), 96)
    # Foot, lower edge and cylindrical gripping belt retain the old chords.
    refine(shell, 96, [3, 4, 5, 6, 7, 8, 13, 14], fraction=.72)
    parts = [K.fit_uv(shell, (-.066, -.066), (.066, .066))]
    for k, (m, w) in enumerate(LUGS):
        parts.append(_arc(f'lug_{k}', 51.6, 61., 3.6, 7.9, m-w/2, m+w/2, pale if k == 2 else grey, 2.5, .4))
    for k, x in enumerate((-15, -9.6, -4.2, 1.2, 6.6, 12)):                       # the name, six raised letters as bars
        parts.append(K.box(f'name_{k}', (x/1e3, -.027, .0616), ((x+3.4)/1e3, -.021, .0626), grey, .0003, 1))
    return parts


BOWL, FLOOR, RIM = (194., 6.), 20., 122.             # mm: middle of the bowl from that of the block, its floor and its upper edge over the worktop
LID, LID_TURN, HANDLE = ((78., 30.), (200., 22.), (-40., 38.)), 25., -12.             # its lugs, lid locked with the tube over the handle; direction of the handle


@K.model
def food_processor():
    """The whole machine: motor block with the round step, beside it on a low arm the clear bowl (inside 156 mm across) with its shaft and handle. Origin on the worktop under the block's middle."""
    white, clear = K.material('workshop_mb_white', (.905, .91, .909), .25), K.material('workshop_dome', (.938, .924, .97), .125, clear=.925)
    parts = _block()
    x, y = BOWL
    h = RIM-FLOOR
    bowl = [K.revolve('bowl', mm([(0, FLOOR-2), (74, FLOOR-2), (77, FLOOR),
                                  *[(78+4*z/h, FLOOR+z) for z in rows(4, h-.5, 8)], (81.6, RIM), (79.8, RIM),
                                  *[(75.6+4*z/h, FLOOR+z) for z in rows(h-1, 5, 8)], (73, FLOOR+1.5), (60, FLOOR+1),
                                  (45, FLOOR+1), (30, FLOOR+1), (15, FLOOR+1), (0, FLOOR+1)]), clear, 96),
            K.revolve('shaft', mm([(0, FLOOR-1), (17, FLOOR-1), (17, FLOOR+1), (15, FLOOR+6),
                                   *[(15-4*z/60, FLOOR+z) for z in rows(12, 62, 10)], (7, FLOOR+76), (5, FLOOR+80),
                                   (0, FLOOR+80)]), white, 40)]
    # Start after the pole and two bottom rings. End well below the latch.
    refine(bowl[0], 96, range(2, 13), start=1)
    gaps = sorted(((m+LID_TURN-w/2-PLAY) % 360, (m+LID_TURN+w/2+PLAY) % 360) for m, w in LID)
    for k, (_, a) in enumerate(gaps):
        b = gaps[(k+1) % 3][0]
        bowl.append(_arc(f'rim_{k}', 80.6, 88., RIM-4.5, RIM, a, b if b > a else b+360, clear, 3., .3))
    for k, (m, w) in enumerate(LID[:2]):
        for j, a in enumerate((m-w/2-4.5, m+LID_TURN+w/2+PLAY)):
            bowl.append(_arc(f'stop_{k}{j}', 80.8, 87.6, RIM-11., RIM-4.2, a, a+4, clear, 2.))
    grip = K.smooth([(.079, 0, .098), (.100, 0, .098), (.120, 0, .093), (.130, 0, .080), (.130, 0, .064),
                     (.122, 0, .044), (.104, 0, .037), (.077, 0, .037)], 4)
    bowl.append(K.move(K.sweep('handle', grip, K.rounded_rect((-.011, -.006), (.011, .006), .004, 3), white, up=(0, 1, 0)), rot=(0, 0, HANDLE)))
    return parts+[K.move(q, (x/1e3, y/1e3, 0)) for q in bowl]


@K.model
def bowl_lid():
    """Clear domed lid of the bowl with the white oval filling tube. z = 0 is the plane that rests on the bowl's edge; its skirt with the three unequal lugs hangs 13 mm below. Drawn as it is when locked."""
    clear, white = K.material('workshop_dome', (.938, .924, .97), .125, clear=.925), K.material('workshop_mb_white', (.905, .91, .909), .25)
    shell = K.revolve('dome', mm([(94, 1.5), (93, 3), (88, 5), (80, 14), (66, 25), (46, 34), (22, 38), (0, 39),
                                  (0, 36.6), (22, 35.6), (45, 31.6), (64, 23), (77, 12), (79, 2), (79.5, 0),
                                  *[(r, 0) for r in (82, 85, 88, 90.4)], (90.6, -1), (90.6, -6), (90.6, -12),
                                  (91, -13), (93.4, -13), (94, -12), (94, -6)]), clear, 96)
    refine(shell, 96, range(1, 7))
    parts = [shell]
    for k, (m, w) in enumerate(LID):
        parts.append(_arc(f'lug_{k}', 83.4, 91.6, -10.2, -5.8, m-w/2, m+w/2, clear, 2.5, .4))
    a = radians(HANDLE)
    tube = K.loft('tube', [[((44+p*cos(t))/1e3, q*sin(t)/1e3, z/1e3) for t in np.linspace(0, 2*pi, 41)[:-1]] for p, q, z in ((21, 31, 24),
            (21.5, 31.5, 50), (22, 32, 70), (22.4, 32.6, 88), (22.4, 32.6, 90), (19.4, 29.6, 90), (19, 29, 70),
            (18.4, 28.4, 40), (18.2, 28.2, 30))], white)
    refine(tube, 40, range(1, 5), cx=.044, fraction=.40)
    parts.append(K.move(tube, rot=(0, 0, HANDLE)))
    return parts


@K.model
def biscuit():
    """Round biscuit, 58 mm across, 7 thick, with a pressed ring and small holes. Origin underneath."""
    dough, dark = kitchen.digestives(), K.material('workshop_biscuit_hole', (.48, .30, .14), .9)
    ob = K.revolve('biscuit',
                   mm([(0, 0), (14, 0), (27, 0), (28.6, 1.2), (29, 3.4), (28.4, 5.8), (26.8, 7), (24, 7), (23.2, 6.5), (22.4, 7), (11, 6.9), (0, 6.9)]),
                   dough, 48)
    holes = [K.move(K.revolve(f'hole_{k}', mm([(0, 6.7), (1.1, 6.7), (1.1, 7.05), (0, 7.05)]), dark, 10), (r*cos(a)/1e3, r*sin(a)/1e3, 0)) for k,
             (r, a) in enumerate([(0, 0)]+[(10, pi*j/3) for j in range(6)])]
    return [K.fit_uv(ob, (-.03, -.03), (.03, .03)), *holes]


def _stone(path, n=1024):
    """Speckled brown and grey laminate, 40 cm x 40 cm."""
    from PIL import Image, ImageFilter
    if not path.exists():
        r = np.random.default_rng(8)
        a = np.asarray(Image.fromarray(r.integers(0, 256, (n, n), np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), float)
        b = np.asarray(Image.fromarray(r.integers(0, 256, (n, n), np.uint8)).filter(ImageFilter.GaussianBlur(3.)), float)
        a, b = (a-a.mean())/a.std(), (b-b.mean())/b.std()
        c = np.full((n, n, 3), (150., 138., 128.))
        for m, q in ((a > .8, (188, 178, 166)), (a < -.8, (104, 92, 86)), (b > 1.3, (206, 198, 188)), (b < -1.4, (72, 64, 62))):
            c[m] = q
        Image.fromarray(np.uint8(c)).filter(ImageFilter.GaussianBlur(.8)).save(path, quality=88)
    return path


@K.model
def speckled_counter(x0=-.7, x1=.7, y0=-.32, y1=.42):
    """Speckled worktop, z = 0, on a white cupboard, with a low white window sill behind it."""
    stone, white = K.material('workshop_stone', rough=.45, image=_stone(K.TEX/'workshop_stone.jpg')), K.material('workshop_sill', (.85, .85, .84), .4)
    return [K.box_uv(K.box('top', (x0, y0, -.038), (x1, y1, 0), stone, .003, 2), .4), K.box('cupboard', (x0+.01, y0+.03, -.88), (x1-.01, y1-.005, -.0382), white),
            K.box('sill', (x0, y1+.0005, -.03), (x1, y1+.05, .06), white, .004, 2)]
