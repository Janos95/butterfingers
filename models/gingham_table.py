"""Things of DROID's REAL kitchen 4f8ca688 (July to September 2023): the round table under a blue checked cloth, the toaster, the black pot with its glass lid, the white cup, the oil bottle."""
from math import ceil, cos, pi, sin

import numpy as np

from models import kit as K
from models import textures as T


def _checks(path):
    """One period of a navy and white gingham: the white check fills x < .5, y < .5 of the uv square."""
    n = 512
    y, x = (np.mgrid[0:n, 0:n]+.5)/n
    y = 1-y
    weave = .5+.5*np.sin(2*np.pi*64*x)*np.sin(2*np.pi*64*y)
    dye = .5*(x > .5)+.5*(y > .5)
    white, mid, navy = (np.array(c) for c in ([.90, .91, .93], [.45, .46, .64], [.16, .13, .40]))
    rgb = np.where(dye[..., None] < .25, white, np.where(dye[..., None] < .75, mid, navy))
    return T._save(path, rgb*(.95+.05*weave)[..., None])


def _fine(line, step=.004):
    """The same (r, z) profile with points at most `step` apart: the engine feels the jaws only where the mesh has points."""
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        n = max(1, ceil(((b[0]-a[0])**2+(b[1]-a[1])**2)**.5/step-1e-6))
        out += [(a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n) for k in range(1, n+1)]
    return out


def _grid(ob, step=.0045, axes='xyz'):
    """The same shape with its flat faces cut into a grid, for the same reason."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in ('xyz'.index(c) for c in axes):
        lo, hi = (f(v.co[i] for v in bm.verts) for f in (min, max))
        n = ceil((hi-lo)/step)
        for k in range(1, n):
            at, normal = [0, 0, 0], [0, 0, 0]
            at[i], normal[i] = lo+(hi-lo)*k/n, 1
            bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-5, plane_co=at, plane_no=normal)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def round_gingham_table(r=.45, drop=.30, ground=-.70, white=(.02, .02), check=.04):
    """Round table under a navy and white gingham cloth that hangs down in folds, its top at z = 0. `white`: the middle of one white check."""
    cloth, leg, n, p = K.material('gingham_gingham', rough=.85, image=_checks(K.TEX/'gingham_gingham.jpg')), K.material('gingham_leg', (.10, .10, .10), .5), 288, 2*check
    fold = lambda a, d: 1+d*(.050+.034*sin(11*a+.6)+.018*sin(25*a+1.9)*d)
    ring = lambda s, z, d: [(s*r*fold(2*pi*k/n, d)*cos(2*pi*k/n), s*r*fold(2*pi*k/n, d)*sin(2*pi*k/n), z) for k in range(n)]
    rows = [(.30, -drop, .9), (.95, -drop, 1)]+[(1, -drop+.002, 1)]+[(1, -drop*q, q**.8) for q in (.85, .7, .55, .4, .27, .16, .08)]+[(.998, -.009, .02), (.993, -.0035, 0), (.984, -.0009, 0), (.972, 0, 0), (.6, 0, 0), (.25, 0, 0)]
    dx, dy = p/4-white[0], p/4-white[1]
    top = K.move(K.box_uv(K.move(K.loft('cloth', [ring(*q) for q in rows], cloth), (dx, dy, 0)), p), (-dx, -dy, 0))
    foot = K.revolve('foot', [(0, ground), (.26, ground), (.26, ground+.012), (.05, ground+.030), (.035, ground+.05), (.035, -drop-.0001), (0, -drop-.0001)], leg, 48)
    return [top, foot]


@K.model
def gingham_black_pot(r=.1214, height=.104):
    """Low black pot, 24 cm, with a white line on its rim and two black ring handles on chrome stubs at +x and -x."""
    black, line = K.material('gingham_enamel', (.025, .025, .028), .18), K.material('gingham_rim', (.80, .80, .78), .25)
    chrome = K.material('gingham_stub', (.75, .75, .74), .2, .9)
    q = r-.0030
    pot = K.revolve('pot', [(0, 0), (.060, 0), (r-.024, 0), (r-.012, .004), (r-.004, .014),
                            (r-.0015, .026)]+[(r-.0015, z) for z in np.linspace(.036, height-.004, 7)]+[(r, height-.0022),
                            (r, height-.0006), (r-.0008, height), (q, height), (q-.0006, height-.0012)]
                    + [(q-.0006, z) for z in np.linspace(height-.010, .026, 7)]+[(q-.004, .014), (q-.012, .0060), (.090, .0042), (.050, .0042), (0, .0042)],
                    black, 112)
    K.paint(pot, line, lambda c, n: c.z > height-.0021)
    for i, s in enumerate((0, 180)):                     # chrome stubs just under the rim, black rings on them
        stub = K.move(K.box('stub', (r-.006, -.011, height-.026), (r+.017, .011, height-.014), chrome, .003, 2), rot=(0, 0, s))
        ring = K.extrude('ring', K.smooth([(.010, -.016), (.022, -.029), (.042, -.031), (.057, -.020), (.062, 0),
                (.057, .020), (.042, .031), (.022, .029), (.010, .016)], 5, True), -.0065, .0065, black, .003, 2)
        K.cut(ring, K.extrude('hole', K.smooth([(.027, -.013), (.040, -.015), (.048, 0), (.040, .015), (.027, .013), (.023, 0)], 5, True), -.02, .02, black))
        pot = K.join(K.join(pot, stub), K.move(K.move(ring, rot=(0, -14, 0)), (r, 0, height-.021), (0, 0, s)))
    pot.name = 'pot'
    return [pot]


@K.model
def glass_pot_lid(r=.1244, knob=.0230, top=.0570):
    """The pot's glass lid: shallow dome in a steel ring, black knob with a flange. z = 0 under the ring; a lip below it (4 mm) goes into the pot. Drawn as a pale, shiny, solid dome."""
    glass, steel = K.material('gingham_glass', (.42, .43, .50), .06), K.material('gingham_ring', (.66, .66, .65), .2, .95)
    black = K.material('gingham_knob', (.030, .030, .035), .35)
    a, t = .1165, .0040

    def h(q):
        return .0065+.0215*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, .102, 9)), (.1060, -.0040), (.1130, -.0040),
            (.1140, -.0004), (.1150, 0), (.1190, 0), (r-.0016, .0002), (r, .0018), (r, .0058), (r-.0016, .0075),
            (a+.0008, .0078), (a, h(a)+.0003)]
    line += [*((q, h(q)) for q in np.linspace(.110, .012, 11)), (0, h(0))]
    lid = K.revolve('lid', line, glass, 112)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > .1150)
    z = h(0)
    grip = K.revolve('knob', _fine([(0, z-.002), (.0290, z-.002), (.0305, z+.0005), (.0290, z+.0030), (.0185, z+.0060),
                                    (.0165, z+.0085), (.0175, top-.0165), (knob-.0015, top-.0145), (knob, top-.0120),
                                    (knob, top-.0050), (knob-.0020, top-.0020), (knob-.0070, top),
                                    (0, top)], .0025), black, 64)
    lid = K.join(lid, grip)
    lid.name = 'lid'
    return [lid]


@K.model
def small_oil_bottle(height=.125):
    """Small light green oil bottle with a square body and a dark label towards -x."""
    green, label = K.material('gingham_oil_green', (.62, .82, .13), .35), K.material('gingham_oil_label', (.24, .26, .13), .5)
    rows = [(0, .019, .015, .004), (.002, .021, .017, .005), (.074, .021, .017, .005), (.084, .018, .015, .007),
            (.092, .011, .010, .0095), (.108, .010, .010, .0095), (.1085, .012, .012, .0115),
            (height-.001, .012, .012, .0115), (height, .011, .011, .0105)]
    body = K.loft('bottle', [[(x, y, z) for x, y in K.rounded_rect((-b, -a), (b, a), c, 5)] for z, a, b, c in rows], green)
    return [K.join(body, K.box('label', (-.0174, -.0165, .008), (-.010, .0165, .070), label))]


@K.model
def gingham_toaster(length=.216, width=.136, height=.195, pressed=False, slit=-.003):
    """Two-slot toaster of brushed steel on a black foot. The origin lies under the middle of its front face, which looks to -x; the slots run along x. Its lever slides down 62 mm in a slit of the front.
    pressed: the lever is down and fixed, its lamp lit."""
    steel, black = K.material('gingham_brushed', (.62, .61, .59), .32, .85), K.material('gingham_foot', (.03, .03, .032), .5)
    dark = K.material('gingham_slot', (.05, .045, .04), .6)
    chrome, lamp = K.material('gingham_chrome', (.80, .80, .79), .15, .95), K.material('gingham_lamp', (.45, .35, 1.), .3, emit=4.)
    w = width/2
    b = .036                                             # the top is rounded off
    rows = [(.0150, 0), (.06, 0), (.12, 0), *((height-b*(1-sin(a)), .8*b*(1-cos(a))) for a in np.radians(np.linspace(0, 80, 9)))]
    body = K.loft('body', [[(x, y, z) for x, y in K.rounded_rect((d, -w+d), (length-d, w-d), .024-.2*d, 8)] for z, d in rows], steel)
    for i, y in enumerate((-.0275, .0275)):
        K.cut(body, K.box(f'slot_{i}', (.040, y-.0125, .070), (.170, y+.0125, height+.02), dark))
    parts = [body, K.extrude('foot', K.rounded_rect((.003, -w+.003), (length-.003, w-.003), .028, 8), 0, .0149, black, .002, 2)]
    parts.append(K.box('slit', (-.0004, slit-.0022, .067), (-.0001, slit+.0022, .156), black))
    parts.append(K.move(K.revolve('dial', [(0, .0001), (.0125, .0001), (.0125, .010), (.0110, .0125), (0, .0125)], chrome, 32), (0, slit, .042), (0, -90, 0)))
    parts.append(K.move(K.revolve('dial_face', [(0, .0126), (.0100, .0126), (.0095, .0134), (0, .0134)], black, 32), (0, slit, .042), (0, -90, 0)))
    for i, z in enumerate((.062, .051, .040)):
        parts.append(K.move(K.revolve(f'button_{i}', [(0, .0001), (.0040, .0001), (.0036, .0020), (0, .0022)], lamp if pressed and i == 2 else black, 20),
                            (0, slit-.030, z), (0, -90, 0)))
    for s in (1, -1):
        for i in range(3):
            parts.append(K.box(f'vent_{i}_{s}', (.045, min(s*(w+.0001), s*(w+.0005)), .141+.006*i),
                               (.165, max(s*(w+.0001), s*(w+.0005)), .1435+.006*i), black))
    low = .0615 if pressed else 0
    tab = [(-.0008, -.004), (-.008, -.006), (-.0215, -.0125), (-.0245, -.0095), (-.0250, 0), (-.0245, .0095), (-.0215, .0125), (-.008, .006), (-.0008, .004)]
    lever = K.move(_grid(K.extrude('lever', tab[::-1], .1365-low, .1440-low, chrome, .0012, 2), .004), (0, slit, 0))
    if pressed:
        return parts+[lever]
    return parts+[lever], {'lever': dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0615], q0=0.)}


@K.model
def white_corner(x1=1.42, y1=2.15, y0=-1.75, x0=-1.7, h=2.05, ground=-.78, boxes=(1.05, -.83, -32), desk=(1.0, 1.02), door=None):
    """The white room round the table: bare walls, concrete floor, two big cartons at the right, a white desk with a red front and a carton on it at the left. `door`: y of a white door in the back wall."""
    from models.room import ceiling, lamps
    paint, card = K.material('gingham_wall', (.86, .87, .87), .8), K.material('gingham_carton', (.60, .42, .27), .8)
    tape, white = K.material('gingham_print', (.07, .08, .14), .6), K.material('gingham_desk', (.90, .91, .91), .4)
    red = K.material('gingham_red', (.30, .07, .09), .5)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground),
                            K.material('gingham_floor', (.38, .47, .45), .35, image=T.concrete(K.TEX/'concrete.jpg'))), 2.4),
             K.box('wall_back', (x1, y0-.2, ground), (x1+.2, y1+.2, h), paint), K.box('wall_front', (x0-.2, y0-.2, ground), (x0, y1+.2, h), paint),
             K.box('wall_left', (x0, y1, ground), (x1, y1+.2, h), paint), K.box('wall_right', (x0, y0-.2, ground), (x1, y0, h), paint)]
    if boxes is not None:
        x, y, a = boxes
        parts += [K.move(ob, (x, y, 0),
                         (0, 0, a)) for ob in (K.box('carton_low', (-.28, -.30, ground+.0002), (.28, .30, .1), card, .004, 2),
                         K.box('print', (-.283, -.303, -.10), (-.2802, .303, .06), tape),
                                                              K.box('carton_high', (-.25, -.29, .1002), (.27, .27, .62), card, .004, 2))]
    if door is not None:
        steel = K.material('gingham_frame', (.55, .56, .57), .4, .6)
        parts += [K.box('door', (x1-.03, door-.45, ground+.0002), (x1-.0002, door+.45, 1.15), white, .004, 2),
                  K.box('door_handle', (x1-.09, door-.41, .08), (x1-.0302, door-.27, .105), steel, .005, 2)]
    if desk is None:
        return parts+[ceiling(x0, x1, y0, y1, h)]+lamps([(-.9, .1), (.3, .1), (-.9, -1.1), (.3, 1.0)], h)
    x, y = desk
    parts += [K.box('desk_top', (x-.35, y, -.02), (x1-.0002, y1-.0002, .012), white, .003, 2),
              K.box('desk_front', (x-.32, y+.03, ground+.0002), (x1-.0002, y1-.0002, -.0202), red),
              K.move(K.box('carton_desk', (-.20, -.13, .0122), (.20, .13, .085), card, .003, 2), (x-.08, y+.30, 0), (0, 0, 12))]
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps([(-.9, .1), (.3, .1), (-.9, -1.1), (.3, 1.2)], h)


@K.model
def gingham_stand(x1=.218, half=.30, ground=-.78):
    """The arm's black perforated board on a black cart, with two orange clamps at its front edge. The arm stands on a plinth on it, at z = 0."""
    black, hole = K.material('gingham_board', (.045, .045, .05), .55), K.material('gingham_hole', (.012, .012, .012), .8)
    alu, orange = K.material('gingham_profile', (.62, .63, .64), .35, .7), K.material('gingham_orange', (.95, .30, .08), .45)
    parts = [K.box('board', (-.70, -half, -.080), (x1, half, -.0612), black, .002, 2),
             K.box('cart', (-.66, -half+.03, ground), (x1-.06, half-.03, -.0802), black, .004, 2),
             K.box('plinth', (-.60, -.14, -.0610), (.09, .14, -.0012), black, .002, 2),
             K.box('rail', (.100, -half+.02, -.0610), (.135, half-.02, -.036), alu, .002, 2)]
    for i in range(16):
        for j in range(2):
            parts.append(K.move(K.revolve(f'hole_{i}_{j}', [(0, 0), (.0035, 0), (.0035, .0003), (0, .0003)], hole, 12), (.175+.03*j, -.27+.036*i, -.0611)))
    for i, y in enumerate((-.13, .10)):
        parts += [K.box(f'clamp_{i}', (x1-.075, y-.014, -.0610), (x1+.012, y+.014, -.046), black, .003, 2),
                  K.box(f'grip_{i}', (x1-.115, y-.016, -.0610), (x1-.0752, y+.016, -.047), orange, .003, 2)]
    return parts


@K.model
def whiteboard_room(ground=-.90, h=1.75, turn=15.8, wall=1.658, x0=-1.9, y0=-2.6, y1=2.3):
    """The other end of the lab, in the arm's frame: a wall with a whiteboard, `turn` degrees off across the x axis and `wall` m from the arm, a door with a glass pane beside it, concrete floor, a white desk at the right."""
    from models.room import ceiling, lamps
    paint, board = K.material('gingham_wall', (.86, .87, .87), .8), K.material('gingham_whiteboard', (.80, .82, .83), .12)
    frame, pane = K.material('gingham_frame', (.55, .56, .57), .4, .6), K.material('gingham_pane', (.42, .45, .46), .08)
    white, dark = K.material('gingham_desk', (.90, .91, .91), .4), K.material('gingham_case', (.05, .05, .055), .6)
    skirt = K.material('gingham_skirting', (.42, .41, .39), .6)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.9, ground-.1), (3.4, y1+.9, ground),
                            K.material('gingham_floor', (.38, .47, .45), .35, image=T.concrete(K.TEX/'concrete.jpg'))), 2.4),
             K.box('wall_behind', (x0-.2, y0-.9, ground), (x0, y1+.9, h), paint),
             K.box('wall_left', (x0, y1, ground), (1.25, y1+.2, h), paint),
             K.box('wall_right', (x0, y0-.2, ground), (1.5, y0, h), paint)]
    long = [K.box('wall_board', (wall+.2, -2.4, ground), (wall+.4, 2.6, h), paint),
            K.box('board', (wall+.18, -1.75, -.36), (wall+.1999, .36, 1.20), board, .002, 2),
            K.box('tray', (wall+.13, -1.73, -.385), (wall+.1998, .34, -.3605), frame, .003, 2),
            K.box('skirting', (wall+.186, -2.3, ground+.0002), (wall+.1997, .77, ground+.09), skirt, .002, 2),
            K.box('door', (wall+.17, .78, ground+.0002), (wall+.1996, 1.90, 1.25), white, .003, 2),
            K.box('pane', (wall+.165, 1.02, -.62), (wall+.1699, 1.68, 1.05), pane),
            K.box('handle', (wall+.12, .84, .10), (wall+.1698, .96, .125), frame, .004, 2)]
    parts += [K.move(ob, rot=(0, 0, turn)) for ob in long]
    parts += [K.box('desk_top', (-.55, -2.0, -.18), (.55, -1.18, -.15), white, .003, 2),
              K.box('desk_side_0', (-.54, -1.98, ground+.0002), (-.51, -1.27, -.1802), white),
              K.box('desk_side_1', (.51, -1.98, ground+.0002), (.54, -1.27, -.1802), white),
              K.move(K.box('case', (-.20, -.17, ground+.0002), (.20, .17, -.12), dark, .02, 3), (1.72, -.29, 0), (0, 0, turn))]
    return parts+[ceiling(x0, 3.2, y0, y1, h)]+lamps([(-.9, .4), (.4, .7), (-.7, -1.3), (.6, -1.2)], h)


@K.model
def gingham_white_table(r=.45, ground=-.74):
    """Round white table with a thin top at z = 0 on a white column with a round foot."""
    top, leg = K.material('gingham_table_top', (.90, .90, .905), .35), K.material('gingham_table_leg', (.86, .86, .86), .4)
    slab = K.revolve('table_top', [(0, -.026), (r-.006, -.026), (r-.001, -.022), (r, -.018), (r, -.005), (r-.0015, -.0012), (r-.005, 0), (0, 0)], top, 128)
    return [slab, K.revolve('foot', [(0, ground), (.27, ground), (.27, ground+.010), (.06, ground+.030), (.045, ground+.05),
            (.045, -.06), (.12, -.0261), (0, -.0261)], leg, 64)]


@K.model
def white_cupboard(width=.462, depth=.305, pitch=.264):
    """White plastic cupboard of three stacked crates, each with two doors of dark ribbed plastic with brown strap handles. The front looks to -x, its face at x = 0; z = 0 is the table, y = 0 the middle.
    The door at -y of the middle crate turns on its outer edge and opens towards -x; the other five are shut and fixed. White towels lie in the middle crate."""
    white, groove, dark, brown, knob, inner, towel = (K.material('gingham_crate', (.86, .86, .83), .45),
            K.material('gingham_groove', (.55, .55, .53), .6), K.material('gingham_ribbed', (.17, .17, .155), .18),
            K.material('gingham_strap', (.25, .09, .08), .5),
                                                      K.material('gingham_knob', (.80, .66, .66), .25, .4),
                                                      K.material('gingham_inside', (.33, .27, .25), .7),
                                                      K.material('gingham_towel', (.88, .88, .87), .95))
    w, half, low, high, t = width/2, .1955, .0465, .2520, .0075

    def door(i, s):
        """A shut door from the middle to y = s*half, its outside at x = 0, its handle near the middle."""
        a, b = (.0010, half-.0010) if s > 0 else (-half+.0010, -.0010)
        n = 15
        rib = [(-.0002-.0009*(.5-.5*cos(2*pi*k/8)), b-.010-(b-a-.020)*k/(8*n)) for k in range(8*n+1)]
        ob = K.extrude(f'pane_{i}', [(t, a), (t, b), (0, b), *rib, (0, a)][::-1], low+.0010, high-.0030, dark, axes='xyz')
        if (i, s) == ('1_r', -1):                        # the one that is pushed
            _grid(ob, .005, 'yz')
        y = s*.0132
        for z in (.112, .188):
            ob = K.join(ob, K.move(K.revolve('knob', [(0, -.0033), (.0051, -.0033), (.0051, .0045), (.0038, .0060), (0, .0064)], knob, 24),
                                   (0, y, z), (0, -90, 0)))
        ob = K.join(ob, K.sweep('strap', K.smooth([(-.0030, y, .1043), (-.0034, y, .114), (-.0100, y, .128),
                (-.0145, y, .150), (-.0100, y, .172), (-.0034, y, .186), (-.0030, y, .1957)], 5), [(.0065*c,
                .0014*d) for c, d in K.circle(1., 16)], brown, (0, 1, 0)))
        ob.name = f'pane_{i}'
        return ob
    parts, moving = [], None
    for i in range(3):
        z = i*pitch
        crate = K.extrude(f'crate_{i}', K.rounded_rect((0, -w), (depth, w), .022, 6), .0002 if i else 0, pitch, white, .003, 2)
        K.cut(crate, K.box('hole', (-.02, -half, low), ((depth-.016) if i == 1 else .0105, half, high), inner if i == 1 else dark))
        parts.append(K.move(crate, (0, 0, z)))
        for s in (1, -1):
            K_door = K.move(door(f'{i}_{"l" if s > 0 else "r"}', s), (0, 0, z))
            if i == 1 and s < 0:
                moving = K_door
            else:
                parts.append(K_door)
            parts.append(K.box(f'clip_{i}_{s}', (.125, min(s*(w+.0002), s*(w+.0065)), z+.236), (.165, max(s*(w+.0002), s*(w+.0065)), z+.250), brown, .002, 2))
    z = pitch+low
    lump = lambda n, x, y, a, b, h: K.loft(n, [[(x+a*f*cos(u)*(1+.10*sin(3*u+h*90)), y+b*f*sin(u)*(1+.08*cos(5*u)),
            z+.0002+h*g) for u in [2*pi*k/40 for k in range(40)]] for g, f in ((0, .92), (.12, 1.), (.55, .93), (.85,
            .66), (1., .30))], towel)
    parts += [lump('towel_0', .10, .10, .055, .075, .060), lump('towel_1', .11, -.10, .055, .070, .042)]
    pivot = (0., -half+.0010, pitch)
    moving = K.move(moving, tuple(-c for c in pivot))
    moving.name, moving.location = 'door', pivot
    return parts+[moving], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.92], q0=0.)}


@K.model
def folded_towel(a=.165, b=.140, h=.030):
    """White towel folded to a thick square, with two blue stripes along y."""
    white, blue = K.material('gingham_towel', (.88, .88, .87), .95), K.material('gingham_stripe', (.20, .36, .58), .95)
    rows = [(0, .006, .018), (.004, 0, .020), (.012, .001, .020), (.015, .004, .020), (.018, .001, .020),
            (h-.004, .003, .020), (h-.001, .008, .018), (h, .016, .014)]
    parts = [K.loft('towel', [[(x, y, z) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), r, 6)] for z, d, r in rows], white)]
    return parts+[K.box(f'stripe_{i}', (x-.0045, -b/2+.018, h+.0001), (x+.0045, b/2-.018, h+.0006), blue) for i, x in enumerate((-.012, .004))]
