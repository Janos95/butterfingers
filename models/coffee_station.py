"""Coffee station."""
from math import cos, pi, radians, sin

import bmesh
import numpy as np

from models import kit as K


def _points(ob, x=(), y=(), z=()):
    """Cuts the faces of a part at these planes, so that contacts are found on them."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for axis, places in enumerate((x, y, z)):
        n = [0, 0, 0]
        n[axis] = 1
        for p in places:
            c = [0, 0, 0]
            c[axis] = p
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=c, plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


BODY, CAVE, DEEP, CEIL = .0555, .0515, .105, .096        # capsule coffee machine: half its width, half the width between its side walls, how deep the drip tray goes in, the ceiling over it
TRAY, BACK, NOSE, HIGH = .050, .102, .092, .030          # drip tray: half width, length behind and before the grid's rear edge, height of the grid
BIN = (.0465, .096, .070, .088)                          # capsule box: half width, length, height of its front and of its back


@K.model
def narrow_machine():
    """Narrow black capsule machine (111 x 326 x 235 mm with its tray). Origin on the table under the middle of its front edge, the back towards +y."""
    black, dark = K.material('plotter_black', (.035, .036, .040), .38), K.material('plotter_dark', (.02, .02, .023), .25)
    chrome = K.material('plotter_chrome', (.80, .81, .82), .16, .9)
    shell = K.extrude('shell', K.rounded_rect((-BODY, 0), (BODY, .240), .004, 3), .0002, .205, black)
    K.cut(shell, K.box('cave', (-CAVE, -.05, -.01), (CAVE, DEEP, CEIL), black))
    K.cut(shell, K.extrude('mouth',
                           [(-CAVE-.0025, -.001), (CAVE+.0025, -.001), (CAVE, .006), (CAVE, .0065), (-CAVE, .0065), (-CAVE, .006)],
                           -.01, CEIL, black))
    _points(shell, y=np.arange(.010, .105, .010), z=(.010, .020, .040, .060, .080))
    top = [(-.050, .236)]+[(.050*cos(radians(a)), -.012+.050*sin(radians(a))) for a in range(180, 361, 10)]+[(.050, .236)]
    head = K.extrude('head', top, .2052, .235, black, .008, 3)
    front = K.extrude('front',
                      [(.049*cos(radians(a)), -.012+.049*sin(radians(a))) for a in range(180, 361, 10)]+[(.049, -.0003), (-.049, -.0003)],
                      .152, .2050, black, .003, 2)
    ring = lambda r, y, z: [(r*cos(2*pi*k/36), y+r*sin(2*pi*k/36), z) for k in range(36)]
    spout = K.loft('spout',
                   [ring(.0095, -.040, .108), ring(.0105, -.040, .110), ring(.018, -.038, .120), ring(.028, -.034, .134), ring(.030, -.033, .1518)],
                   dark)  # the outlet: a cup that narrows downwards; the notch in the box's back passes round it
    arc = [(-.058, .075, .188), (-.058, .040, .187),
           (-.058, 0, .186)]+[(.058*cos(radians(a)), -.018+.058*sin(radians(a)), .185) for a in range(180, 361, 12)]+[(.058, 0, .186),
           (.058, .040, .187), (.058, .075, .188)]
    loop = K.sweep('loop', arc, K.circle(.0032, 10), chrome, (0, 0, 1))
    return [shell, head, front, spout, loop]


@K.model
def black_tray():
    """Its drip tray: a black base with a low rim behind, where the capsule box stands, and a raised half round front with a steel grid. Origin on the table under the grid's rear edge, the back towards +y."""
    black, steel = K.material('black_tray', (.04, .041, .045), .42), K.material('plotter_steel', (.66, .67, .68), .30, .85)
    dark = K.material('plotter_slots', (.012, .012, .014), .5)
    a = [(TRAY*cos(radians(t)), -.042+TRAY*sin(radians(t))) for t in np.linspace(180, 360, 25)]
    base = K.extrude('base', [(-TRAY, 0)]+a+[(TRAY, 0)], .0002, HIGH-.0012, black, .0015, 2)
    rear = K.extrude('rear', K.rounded_rect((-TRAY, -.012), (TRAY, BACK), .003, 3), .0002, .018, black)
    K.cut(rear, K.box('recess', (-TRAY+.0023, .0010, .003), (TRAY-.0023, BACK-.0023, .05), black))
    K.join(base, rear)
    _points(base, x=(-.030, -.010, .010, .030), y=np.arange(.010, .100, .010), z=(.008, .015))
    g = [((TRAY-.004)*cos(radians(t)), -.042+(TRAY-.004)*sin(radians(t))) for t in np.linspace(180, 360, 25)]
    grid = K.extrude('grid', [(-TRAY+.004, -.0025)]+g+[(TRAY-.004, -.0025)], HIGH-.0020, HIGH, steel, .0004, 1)
    K.join(base, grid)
    K.cut(base, K.extrude('slot', K.rounded_rect((-.0045, -.078), (.0045, -.010), .0044, 5), HIGH-.005, HIGH+.01, dark))
    for i in range(9):
        y = -.0095-.0085*i
        w = (TRAY-.004)**2-max(0, -.042-y)**2
        w = w**.5-.006
        if w > .014:
            for s in (-1, 1):
                K.cut(base, K.extrude('slot',
                                      K.rounded_rect((min(s*.0085, s*w), y-.0019), (max(s*.0085, s*w), y+.0019), .0018, 3),
                                      HIGH-.004, HIGH+.01, dark))
    return [base]


@K.model
def clear_bin():
    """The box for used capsules: clear plastic, 2 mm, its front low and ribbed, its back with a wide notch. Origin under the middle of its front, the back towards +y."""
    clear = K.material('plotter_clear', (.93, .93, .95), .10, clear=.90)
    w, d, lo, hi = BIN
    t, y0 = .0020, .0010                                 # the ribs stand 1 mm out of the front wall
    side = [(y0, 0), (d, 0), (d, hi), (y0, lo)]
    box = K.extrude('bin', side, -w, w, clear, axes='yzx')
    K.cut(box, K.box('inside', (-w+t, y0+t, t), (w-t, d-t, .2), clear))
    K.cut(box, K.extrude('notch', K.rounded_rect((-.019, .046), (.019, .2), .006, 4), d-.01, d+.01, clear, axes='xzy'))
    for i in range(8):
        z = .010+i*.0076
        K.join(box, K.box('rib', (-w+.0005, 0, z), (w-.0005, y0+.0005, z+.0030), clear))
    return [_points(box, x=(-.030, -.010, .010, .030), y=(.008, .013, .018, .023, .028, .034, .040, .046, .052, .065, .080),
                    z=(.006, .012, .018, .030, .042, .050, .055, .060, .065))]


@K.model
def steel_worktop(x0=-.62, x1=.42, y0=-.255, y1=.42, sink=(-.56, -.19, -.13, .20)):
    """Steel worktop with a sink let into it, on black cupboards. Its top is z = 0."""
    steel, black = K.material('steel_worktop', (.60, .61, .61), .34, .8), K.material('plotter_cupboard', (.045, .045, .05), .5)
    bar, hole = K.material('plotter_bar', (.75, .76, .77), .3, .8), K.material('plotter_drain', (.30, .30, .31), .3, .8)
    a, b, c, d = sink
    top = K.box('top', (x0, y0, -.030), (x1, y1, 0), steel, .002, 2)
    K.cut(top, K.extrude('bowl', K.rounded_rect((a, c), (b, d), .045, 6), -.05, .01, steel))
    tub = K.extrude('tub', K.rounded_rect((a-.004, c-.004), (b+.004, d+.004), .049, 6), -.170, -.0305, steel)
    K.cut(tub, K.extrude('tub_in', K.rounded_rect((a, c), (b, d), .045, 6), -.166, .01, steel))
    parts = [top, tub, K.move(K.revolve('drain', [(0, 0), (.040, 0), (.043, .002), (.040, .003), (.030, .001), (0, .001)], hole, 32),
                              ((a+b)/2, (c+d)/2, -.1659))]
    parts.append(K.box('front', (x0, y0+.022, -.86), (x1, y0+.040, -.032), black, .002, 1))
    for i, (p, q) in enumerate(((x0+.05, -.12), (-.06, x1-.04))):
        parts.append(K.box(f'bar_{i}', (p, y0-.012, -.100), (q, y0-.002, -.090), bar, .002, 2))
        for j, x in enumerate((p+.03, q-.04)):
            parts.append(K.box(f'post_{i}{j}', (x, y0-.0021, -.099), (x+.01, y0+.0221, -.091), bar))
    return parts


@K.model
def coffee_room(x0=-2.0, x1=2.0, y0=-2.4, y1=.43, floor=-.86, h=1.75):
    """A plain white room with lamps, a grey floor. The worktop stands at its back wall."""
    from models.room import lamps
    wall, ground = K.material('plotter_wall', (.80, .80, .79), .8), K.material('plotter_ground', (.30, .31, .31), .6)
    parts = [K.box('floor', (x0-.2, y0-.2, floor-.1), (x1+.2, y1+.2, floor), ground),
             K.box('back', (x0, y1, floor), (x1, y1+.2, h), wall), K.box('near', (x0, y0-.2, floor), (x1, y0, h), wall),
             K.box('left', (x0-.2, y0-.2, floor), (x0, y1+.2, h), wall),
             K.box('right', (x1, y0-.2, floor), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return parts+lamps([(-.7, -.9), (.8, -.9)], h)


@K.model
def white_cup(coffee=True):
    """White cup with a handle, half full of coffee (one solid: it is not poured). Origin under its middle, the handle towards -x."""
    white, brown = K.material('plotter_china', (.93, .92, .90), .2), K.material('plotter_coffee', (.62, .38, .17), .3)
    body = K.revolve('cup', [(0, .002), (.024, .002), (.026, 0), (.029, 0), (.030, .004), (.036, .018), (.0395, .040),
                             (.041, .062), (.0395, .063), (.0378, .061), (.0370, .046), (0, .046)], white, 48)
    path = [(-.036, 0, .050), (-.048, 0, .053), (-.060, 0, .046), (-.063, 0, .034), (-.056, 0, .022), (-.044, 0, .018), (-.034, 0, .018)]
    K.join(body, K.sweep('ear', K.smooth(path, 4), [(.0045*cos(2*pi*k/10), .003*sin(2*pi*k/10)) for k in range(10)], white, (0, 1, 0)))
    K.paint(body, brown, lambda c, n: abs(c[2]-.046) < .001 and n[2] > .9 and c[0]**2+c[1]**2 < .0366**2)
    return [body]


@K.model
def detergent():
    """Red washing-up bottle with a white cap."""
    red, white = K.material('plotter_red', (.80, .10, .05), .35), K.material('plotter_cap', (.92, .92, .92), .4)
    s = lambda a, b, z: [(p[0], p[1], z) for p in K.oval(0, 0, a, b, b, 2.4, 40)]
    return [K.loft('bottle',
                   [s(.036, .024, .0002), s(.040, .028, .006), s(.040, .028, .120), s(.033, .025, .165), s(.030, .023, .185), s(.017, .016, .205)],
                   red),
            K.revolve('cap', [(0, .2052), (.014, .2052), (.014, .225), (.006, .232), (.005, .245), (0, .245)], white, 24)]
