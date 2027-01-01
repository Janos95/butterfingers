"""Shelf grid of a small refrigerator and what stands around it (hifi4_put_in_the_refrigerator_tray__0104_1114). Measured by one fit of head camera, wrist camera and hand path;
the lying half litre bottle came out 234 mm long, which it is."""
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K


def _turned(name, profile, mat, at, n=64):
    return K.move(K.revolve(name, profile, mat, n), at, (90, 0, 0))

SILL, WIDE, HIGH, DEEP = .041, .373, .411, .200          # the liner's opening: height above the table, width, height; depth to the back
WALL, SLOT = .170, .1795                                 # half the width between the side walls, and between the backs of their slots
LEDGE, PITCH, TALL = .2085, .036, .0105                  # the slot the grid lies in: its floor above the liner's floor; distance to the next slot; its height


@K.model
def black_fridge(open_=148., levels=(-1, 0, 1, 2)):
    """Black table refrigerator with a white liner, its door swung wide open on the right. Origin on the table below the middle of the liner's front edge, the back towards +y.
    The shelf lies in slots of the side walls, 10.5 mm high, whose floors are the ledges."""
    black, white = K.material('shelves_black', (.022, .023, .026), .16), K.material('shelves_liner', (.90, .915, .91), .35)
    seal = K.material('shelves_seal', (.05, .05, .055), .6)
    w, z0 = WIDE/2, SILL
    shell = K.extrude('shell', K.rounded_rect((-w-.045, 0), (w+.045, z0+HIGH+.045), .018, 6), .004, DEEP+.14, black, .006, 3, 'xzy')
    K.cut(shell, K.box('hole', (-w-.0041, -.05, z0-.0041), (w+.0041, DEEP+.0041, z0+HIGH+.0041), black))
    liner = K.box('liner', (-w-.004, 0, z0-.004), (w+.004, DEEP+.004, z0+HIGH+.004), white, .002, 2)
    K.cut(liner, K.box('cave', (-WALL, -.05, z0), (WALL, DEEP, z0+HIGH), white))
    K.cut(liner, K.extrude('flare', [(-w-.0010, -.001), (w+.0010, -.001), (WALL, .018), (WALL, .019), (-WALL, .019), (-WALL, .018)], z0, z0+HIGH, white))
    for k in levels:                                     # the slots' mouths are a little wider, as moulded plastic is
        a = z0+LEDGE+k*PITCH
        b, c = a+TALL, .0012
        for s in (-1, 1):
            o = [(SLOT, a), (SLOT, b), (WALL+c, b), (WALL-.0005, b+c+.0005), (WALL-.004, b+c+.0005), (WALL-.004, a-c-.0005),
                 (WALL-.0005, a-c-.0005), (WALL+c, a)]
            K.cut(liner, K.extrude('slot', [(s*x, z) for x, z in (o if s > 0 else o[::-1])], -.002, DEEP-.004, white, axes='xzy'))
    parts = [shell, liner]
    ink, y = K.material('shelves_ink', (.10, .11, .11), .5), DEEP-.0002
    for z in (.285, .178):
        for k in range(9):
            parts.append(K.box(f'vent_{z}_{k}', (-.030, y-.0008, z0+z-.016+k*.004), (.030, y, z0+z-.0144+k*.004), ink))
    for i, r in enumerate((.005, .011, .017, .023, .029)):
        parts.append(_turned(f'grille_{i}', [(r-.0014, 0), (r, 0), (r, .0008), (r-.0014, .0008)], ink, (0, y, z0+.233), 40))
    parts.append(_turned('dial', [(.0135, 0), (.0150, 0), (.0150, .0008), (.0135, .0008)], ink, (.105, y, z0+.325), 40))
    parts.append(K.box('foot', (-.008, -.036, .010), (.013, .006, .022), black, .002, 2))
    parts.append(K.box('label', (-w-.030, .012, z0+HIGH+.0448), (-w+.110, .062, z0+HIGH+.0455), K.material('shelves_label', (.93, .84, .10), .6)))
    hinge = (w+.045, -.002)
    door = K.extrude('fridge_door', K.rounded_rect((-WIDE-.09, 0), (-.002, z0+HIGH+.045), .018, 6), -.048, -.004, black, .006, 3, 'xzy')
    K.join(door, K.extrude('door_seal', K.rounded_rect((-WIDE-.070, .025), (-.022, z0+HIGH+.022), .012, 5), -.0042, .003, seal, .002, 2, 'xzy'))
    K.join(door, K.extrude('door_panel', K.rounded_rect((-WIDE-.055, .042), (-.037, z0+HIGH+.005), .012, 5), .0028, .022, white, .006, 3, 'xzy'))
    return parts+[K.move(door, (*hinge, 0), (0, 0, open_))]


@K.model
def white_grid(size=(.352, .144), thick=.0058, bar=.0065, lip=.0068, cells=(10, 5)):
    """White plastic shelf of the refrigerator: a flat grid of 10 x 5 square holes, its front edge a little higher. Origin: middle of the front edge, on the underside; it reaches back to +y."""
    white, (w, d), (nx, ny) = K.material('white_grid', (.90, .92, .92), .35), size, cells
    edge = K.subdivide([(x, y) for x, y in K.rounded_rect((-w/2, 0), (w/2, d), .004, 4)], .012)
    grid = K.extrude('grid', edge, 0, thick, white, .0008, 2)
    px, py = (w-bar)/nx, (d-bar)/ny
    for i in range(nx):
        for j in range(ny):
            x, y = -w/2+bar/2+i*px, bar/2+j*py
            K.cut(grid, K.extrude('hole', K.rounded_rect((x+bar/2, y+bar/2), (x+px-bar/2, y+py-bar/2), .0015, 2), -.01, .02, white))
    return [K.join(grid, K.box('lip', (-w/2+.012, .0003, .001), (w/2-.012, .0062, lip), white, .001, 2))]


def _patches(path, w, d):
    """White top with grey and ochre triangles, thrown about."""
    s = 1000
    im = Image.new('RGB', (int(w*s), int(d*s)), (226, 230, 229))
    p, rng = ImageDraw.Draw(im), np.random.default_rng(7)
    tints = [(118, 124, 130), (222, 196, 140), (232, 214, 178), (150, 156, 160)]
    for i in range(12):
        for j in range(6):
            x, y = (j+.5+rng.uniform(-.35, .35))*w*s/6, (i+.5+rng.uniform(-.35, .35))*d*s/12
            r, a = rng.uniform(18, 42), rng.uniform(0, 2*np.pi)
            p.polygon([(x+r*np.cos(a+t), y+r*np.sin(a+t)) for t in (0, rng.uniform(1.6, 2.4), rng.uniform(3.4, 4.6))], fill=tints[rng.integers(4)])
    im.save(path)
    return path


@K.model
def white_table(size=(.595, 1.20), height=.74):
    """White table with a pattern of triangles and square legs, seen from its short side. Origin on its top at the front left corner."""
    w, d = size
    top = K.box('patch_top', (0, 0, -.028), (w, d, 0), K.material('shelves_patches', rough=.35, image=_patches(K.TEX/'shelves_patches.png', w, d)), .0015, 2)
    white = K.material('shelves_leg', (.88, .89, .89), .4)
    return [K.fit_uv(top, (0, 0), (w, d))]+[K.box(f'leg_{i}', (x-.025, y-.025, -height), (x+.025, y+.025, -.0282), white,
                     .003, 2) for i, (x, y) in enumerate(((.028, .028), (w-.028, .028), (.028, d-.028), (w-.028, d-.028)))]


@K.model
def cola(length=.234, r=.0325):
    """Half litre bottle of cola, full. Origin in the middle of its foot, upright along +z."""
    dark, red = K.material('cola', (.055, .022, .018), .12), K.material('shelves_cola_label', (.72, .05, .06), .4)
    cap = K.material('shelves_cola_cap', (.75, .05, .06), .4)
    q = r-.0012
    body = K.revolve('bottle', [(0, .003), (.020, .001), (.026, 0), (.030, .004), (r, .012), (r, .030), (r-.002, .042),
                                (r-.002, .055), (r, .066), (r, .078), (r, .092), (q, .0925), (q, .1055), (q, .1185),
                                (q, .1320), (r, .1325),
                                (r, .142), (r-.002, .154), (r-.007, .170), (r-.0135, .186), (.0150, .200), (.0135, .208),
                                (.0150, .211), (.0150, .213), (.0118, .2135), (.0118, .218), (0, .218)], dark, 40)
    return [body, K.revolve('cola_label',
                            [(q+.0001, .0930), (r+.0003, .0932), (r+.0003, .106), (r+.0003, .119), (r+.0003, .1318), (q+.0001, .1320)],
                            red, 40),
            K.revolve('cola_cap',
                      [(.0119, .2136), (.0145, .2136), (.0145, .224), (.0145, length-.001), (.0135, length), (0, length), (0, .2182), (.0119, .2182)],
                      cap, 32)]


FLOOR, OVER, HUB = .030, .044, .133                       # compact_microwave (models/cold.py), the same appliance: its floor and its sill above the table, and the middle of its hub behind the opening
WHEEL = .007


@K.model
def glass_microwave(angle=-93.):
    """compact_microwave without its glass and its roller ring, which are things of their own here, and with the brown hub of this recording: three arms, 19 mm long and 11 mm wide,
    whose top lies half a millimetre under the glass."""
    from models.cold import compact_microwave
    parts, joints = compact_microwave('white', angle, False)
    out = [p for p in parts if not p.name.startswith(('glass', 'hub', 'hoop', 'wheel'))]
    for p in parts:
        if p not in out:
            K.bpy.data.objects.remove(p)
    brown, z = K.material('shelves_hub', (.36, .22, .12), .45), FLOOR+2*WHEEL-.0005
    hub = K.revolve('hub', [(0, FLOOR-.002), (.0085, FLOOR-.002), (.0085, z-.0012), (.0075, z), (0, z)], brown, 24)
    for k in range(3):
        arm = K.extrude(f'arm_{k}', [(x, y) for x, y in K.rounded_rect((0, -.0055), (.019, .0055), .0050, 5)], FLOOR-.002, z, brown, .0010, 2)
        K.join(hub, K.move(arm, rot=(0, 0, 120*k)))
    return out+[K.move(hub, (0, HUB, 0))], joints


@K.model
def brown_roller(r=.0895):
    """Roller ring: a brown hoop with three wheels, 14 mm high, that turn about their axles. Origin on the floor below its middle."""
    brown, pale = K.material('shelves_ring', (.30, .20, .12), .5), K.material('shelves_wheel', (.80, .80, .76), .45)
    hoop = K.revolve('hoop', [(r-.003, WHEEL-.002), (r+.003, WHEEL-.002), (r+.003, WHEEL+.002), (r-.003, WHEEL+.002)], brown, 72)
    parts, joints = [hoop], {}
    for k in range(3):
        a = 2*K.pi*k/3
        K.join(hoop, K.move(K.move(K.revolve(f'axle_{k}', [(0, r), (.0016, r), (.0016, r+.0125), (0, r+.0125)], brown, 12), rot=(0, 90, 0)),
                            (0, 0, WHEEL), (0, 0, 120*k)))
        wheel = K.revolve(f'wheel_{k}', [(.0021, r+.0040), (WHEEL-.0006, r+.0040), (WHEEL, r+.0046), (WHEEL, r+.0070),
                (WHEEL, r+.0094), (WHEEL-.0006, r+.0100), (.0021, r+.0100)], pale, 32)
        K.move(wheel, rot=(0, 90, 0))
        K.move(wheel, rot=(0, 0, 120*k))
        wheel.location = (0, 0, WHEEL)
        joints[wheel.name] = dict(joint='hinge', origin=[0, 0, WHEEL], axis=[K.cos(a), K.sin(a), 0.], limits=[-1e4, 1e4],
                                  q0=0., density=1100., friction=.0002, damping=.00001)
        parts.append(wheel)
    return parts, joints


@K.model
def clear_glass_plate(r=.1275, thick=.0045, knob=.018):
    """Clear glass turntable, 255 mm wide: flat, with a raised rim, and three knobs under its middle that go between the arms of the hub. Origin in the middle of its flat underside."""
    glass = K.material('shelves_glass', (.93, .97, .955), .05, clear=.985)
    low = [(0, 0), (.030, 0), (.055, 0), (.075, 0), (.086, 0), (.0935, 0), (.0965, 0), (.0995, 0), (.1035, .0003),
           (.1100, .0022), (.1170, .0060), (.1225, .0092), (.1258, .0108)]
    top = [(r, .0125), (r-.0006, .0142), (r-.0026, .0150), (.1212, .0142), (.1150, .0106), (.1085, .0068), (.1030, .0049),
           (.0990, thick), (.080, thick), (.050, thick), (0, thick)]
    plate = K.revolve('glass', low+top, glass, 96)
    for k in range(3):
        K.join(plate, K.move(K.revolve(f'knob_{k}', [(0, -.0045), (.0035, -.0045), (.0045, -.0040), (.0058, .0010), (0, .0010)], glass, 20),
                             (knob*K.cos(2*K.pi*k/3), knob*K.sin(2*K.pi*k/3), 0)))
    return [plate]


@K.model
def fridge_desk(size=(.60, .80), height=.73, hole=(.091, .095, .031)):
    """White desk with tapered legs and a round hole for cables, open to the floor. Origin on its top at the corner the hole is next to; `hole`: its middle and its radius."""
    (w, d), (x, y, r) = size, hole
    white, leg = K.material('fridge_desk', (.90, .905, .89), .30), K.material('shelves_desk_leg', (.90, .905, .90), .4)
    top = K.box('desk_top', (0, 0, -.022), (w, d, 0), white, .002, 2)
    K.cut(top, K.move(K.revolve('hole', [(0, -.05), (r, -.05), (r, .05), (0, .05)], white, 48), (x, y, 0)))
    ring = K.move(K.revolve('grommet',
                            [(r-.0025, -.021), (r-.0002, -.021), (r-.0002, .0001), (r+.004, .0001), (r+.004, .0014), (r-.0025, .0014)],
                            K.material('shelves_grommet', (.80, .81, .80), .4), 48), (x, y, 0))
    legs = []
    for i, (a, b, s, t) in enumerate(((.004, .004, 1, 1), (w-.004, .004, -1, 1), (.004, d-.004, 1, -1), (w-.004, d-.004, -1, -1))):
        sq = lambda k, z: [(a+s*q*k, b+t*p*k, z) for q, p in (((0, 0), (1, 0), (1, 1), (0, 1)) if s*t > 0 else ((0, 0), (0, 1), (1, 1), (1, 0)))]
        legs.append(K.loft(f'desk_leg_{i}', [sq(.038, -height), sq(.060, -.0222)], leg))
    return [top, ring]+legs
