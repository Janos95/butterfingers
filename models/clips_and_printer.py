"""Clips and printer."""
import numpy as np
from PIL import Image

from models import kit as K
from models.kit import TEX, model

def _specks(path, rgb, spread=16, n=512, seed=1, grain=1):
    rng = np.random.default_rng(seed)
    a = np.repeat(np.repeat(rng.normal(size=(n//grain, n//grain, 1)), grain, 0), grain, 1)[:n, :n]
    Image.fromarray(np.clip(np.array(rgb)+spread*a, 0, 255).astype(np.uint8)).save(path)
    return path


def _on_pin(ob, pivot):
    """What turns about `pivot`: drawn in the model's frame, given back with its own origin there, which is what the compiler takes for the hinge."""
    ob = K.move(ob, tuple(-v for v in pivot)) or ob
    ob.location = pivot
    return ob


# --- cable clips on an optical table (Berkeley Cable Routing, trajectory 87, CC BY 4.0). z = 0 is the table's top; its holes are 25.4 mm apart, one of them at the origin.
PITCH = .0254
WALL, GAP, SLOT, TOP = .0093, .0106, .0043, .029           # clip: thickness of the two walls, the slot between them, the slot's middle from the clip's middle, height of the walls


def _holes(path, k=8, n=1024):
    """k x k threaded holes in brushed black metal, a hole at every corner of the tiles."""
    rng = np.random.default_rng(4)
    y, x = np.mgrid[:n, :n]/n*k
    r = np.hypot((x+.5) % 1-.5, (y+.5) % 1-.5)*PITCH
    a = np.full((n, n), 34.)+rng.normal(size=(n, 1))*1.6+rng.normal(size=(n, n))*1.2
    a = np.where(r < .0046, 74, a)
    a = np.where(r < .0036, 6, a)
    Image.fromarray(np.clip(np.stack([a*.98, a, a*1.05], 2), 0, 255).astype(np.uint8)).save(path)
    return path


@model
def cable_table(lo=(-.58, -.36), hi=(.40, .21), thick=.012, height=.75):
    """Black breadboard with painted holes, on a frame of aluminium profiles."""
    top, alu = K.material('printer_board', rough=.42, metal=.25, image=_holes(TEX/'printer_board.png')), K.material('printer_profile', (.72, .73, .74), .4, .6)
    parts = [K.box_uv(K.box('table', (lo[0], lo[1], -thick), (hi[0], hi[1], 0), top), 8*PITCH)]
    b = .045
    for n, p, q in (('front', (lo[0], lo[1]), (hi[0], lo[1]+b)), ('back', (lo[0], hi[1]-b), (hi[0], hi[1])), ('left', (lo[0], lo[1]+b+.0001), (lo[0]+b, hi[1]-b-.0001)), ('right', (hi[0]-b, lo[1]+b+.0001), (hi[0], hi[1]-b-.0001))):
        parts.append(K.box('rail_'+n, (*p, -thick-b-.0001), (*q, -thick-.0001), alu, .003, 2))
    for i, (x, y) in enumerate(((lo[0], lo[1]), (hi[0]-b, lo[1]), (lo[0], hi[1]-b), (hi[0]-b, hi[1]-b))):
        parts.append(K.box(f'leg_{i}', (x, y, -height), (x+b, y+b, -thick-b-.0002), alu, .003, 2))
    return parts


@model
def cable_frame(x0=-.62, x1=.52, y=.72, z0=-.75, z1=.16):
    """The cage behind the robot: two posts and two beams of aluminium profile."""
    alu, b = K.material('printer_profile', (.72, .73, .74), .4, .6), .045
    return [K.box('post_l', (x0, y, z0), (x0+b, y+b, .9), alu, .003, 2), K.box('post_r', (x1-b, y, z0), (x1, y+b, .9), alu, .003, 2),
            K.box('beam', (x0+b+.0001, y, z1), (x1-b-.0001, y+b, z1+b), alu, .003, 2), K.box('beam_low', (x0+b+.0001, y, z1-.30), (x1-b-.0001, y+b, z1-.30+b), alu, .003, 2)]


@model
def cable_clip(long=.089, wide=.028, thick=.003):
    """Metal clip, screwed to the table: a flat plate along x with two upright walls across it, open at the top; the cable goes between them, along y."""
    grey, steel, dark = K.material('cable_clip', (.50, .51, .52), .5, .35), K.material('printer_screw', (.78, .78, .77), .3, .8), K.material('printer_hole', (.02, .02, .02), .8)
    lip = .0012
    a, b = SLOT-GAP/2, SLOT+GAP/2
    o = [(-long/2, 0), (long/2, 0), (long/2, thick), (b+WALL, thick), (b+WALL, TOP), (b+lip, TOP), (b, TOP-lip), (b, thick), (a, thick), (a, TOP-lip), (a-lip, TOP), (a-WALL, TOP), (a-WALL, thick), (-long/2, thick)]
    clip = K.move(K.extrude('clip', o, -wide/2, wide/2, grey), rot=(90, 0, 0))
    h = K.move(K.revolve('hole', [(0, thick), (.0036, thick), (.0036, thick+.0002), (0, thick+.0002)], dark, 24), (.0359, 0, 0))
    s = K.move(K.revolve('screw', [(0, thick), (.0048, thick), (.0048, thick+.0025), (.0042, thick+.0034), (.0022, thick+.0034), (.0020, thick+.0015), (0, thick+.0015)], steel, 24), (-.0359, 0, 0))
    return [clip, h, s]


# --- all-in-one printer with a document feeder (HoloAssist R087-27July-SmallPrinter, 28 to 54 s, CDLA-Permissive-2.0). x to the right along the feeder, y to the back, z = 0 the table. x = 0 is the edge of the feeder's cover, y = 0 the front edge of its opening.
DECK, FLOOR = .231, .217                                 # height of the top, and of the feeder's floor
OPEN = .115, .235                                        # the opening between cover and flap: along x, along y
MOUTH, IN = .005, .078                                   # height of the gap under the cover, and how far a sheet goes in
SIDES = .0085, .2260                                     # inner faces of the two paper guides
FLAP = .100, 23.                                         # length and slope of the flap


@model
def paper_printer():
    dark, blue, black = K.material('printer_pr_body', (.075, .072, .070), .45), K.material('printer_pr_flap', (.10, .13, .17), .32), K.material('printer_pr_black', (.018, .018, .020), .25)
    pale, glow, red, brown = K.material('printer_pr_sign', (.80, .80, .78), .5), K.material('printer_pr_screen', (.34, .37, .44), .3, emit=.25), K.material('printer_pr_red', (.70, .06, .05), .4), K.material('printer_pr_lever', (.20, .18, .16), .5)
    lo, hi, (w, d) = (-.165, -.115), (.326, .281), OPEN
    body = K.extrude('printer', K.rounded_rect(lo, hi, .045, 8), .004, DECK, dark)
    slope = (-.020, DECK), (-.115, .185)                  # the panel in front leans
    K.cut(body, K.extrude('panel_cut', [(-.02, DECK), (-.13, DECK-.1158*(DECK-.185)/.1), (-.13, DECK+.05), (-.02, DECK+.05)], -.3, .5, black, axes='yzx'))
    K.cut(body, K.box('open', (0, 0, FLOOR), (w+.004, d, DECK+.02), dark))
    K.cut(body, K.box('mouth', (-IN, .003, FLOOR), (.001, d-.003, FLOOR+MOUTH), black))
    K.cut(body, K.box('under_flap', (w+.0039, 0, .195), (.272, d, DECK+.02), black))
    parts = [body, K.box('rim', (w-.003, .0005, FLOOR+.0001), (w+.003, d-.0005, FLOOR+.004), dark, .001, 2)]
    l, a = FLAP
    parts.append(K.move(K.box('flap', (0, .0010, -.0028), (l, d-.0010, 0), blue, .0008, 2), (w+.009, 0, FLOOR+.006), (0, -a, 0)))
    for i, y in enumerate((.035, .075, .115, .155, .200)):
        parts.append(K.move(K.extrude(f'dent_{i}', [(.010, y), (.020, y-.004), (.032, y+.002), (.022, y+.006)], .0001, .0003, black), (w+.009, 0, FLOOR+.006), (0, -a, 0)))
    for n, y, s in (('front', SIDES[0], -1), ('back', SIDES[1], 1)):       # an upright wall with a lip that reaches over the sheet
        wall = K.box(f'guide_{n}', (.010, min(y, y+s*.0025), FLOOR+.0001), (.070, max(y, y+s*.0025), FLOOR+.0125), dark)
        parts.append(K.join(wall, K.box('lip', (.010, min(y-s*.0055, y+s*.0025), FLOOR+.0110), (.070, max(y-s*.0055, y+s*.0025), FLOOR+.0126), dark)))
    parts.append(K.box('lever', (-.018, .080, DECK+.0001), (-.0005, .150, DECK+.0030), brown, .001, 2))
    t = float(np.degrees(np.arctan2(DECK-.185, .095)))
    lay = lambda ob: K.move(ob, (0, -.020, DECK+.0001), (t, 0, 0))
    parts.append(lay(K.box('panel', (-.085, -.100, 0), (.235, -.006, .0005), black)))
    parts.append(lay(K.box('screen', (.040, -.085, .0006), (.115, -.030, .0010), glow)))
    for i, (x, y, m) in enumerate(((-.040, -.040, pale), (-.040, -.075, pale), (-.010, -.040, pale), (.150, -.040, pale), (.150, -.075, pale), (.190, -.040, red), (.190, -.075, pale))):
        parts.append(lay(K.extrude(f'key_{i}', [(x+p, y+q) for p, q in K.circle(.0055, 20)], .0006, .0012, m)))
    for i, (x, y) in enumerate(((-.12, -.07), (.28, -.07), (-.12, .23), (.28, .23))):
        parts.append(K.box(f'foot_{i}', (x-.01, y-.01, 0), (x+.01, y+.01, .0039), black))
    return parts


@model
def printer_pad(long=.297, wide=.210, thick=.006):
    """Yellow writing pad with a few white sheets on it. Origin under its middle, long side along y."""
    yellow, white = K.material('printer_pad', (.88, .80, .22), .7), K.material('printer_sheets', (.90, .90, .88), .6)
    return [K.box('pad', (-wide/2, -long/2, 0), (wide/2, long/2, thick), yellow, .0006, 2), K.box('sheets', (-wide/2-.016, -long/2+.022, thick+.0001), (wide/2-.016, long/2-.004, thick+.0011), white)]


# --- paper roller of a laser printer in its holder (youtube yUvwojNCfz8, 28 to 48 s, CC BY). Section in y (to the back) and z (up), the shaft along x through the origin.
R_OUT, R_CORE, R_SHAFT = .0160, .0135, .0030             # rubber, blue core, shaft
CORE, RUBBER, PIN_END = .0130, .0120, .0154              # half lengths along x
PIN = (.00925, .0084), .0013                             # the four pins: how far in front and behind, how high; radius
PLATE = .0135, .0159, .0145                              # side plates: inner and outer face, radius
VIEW = np.radians(40.)                                   # the film looks down into the bay at about this angle, and the front pins go in along this line


def _arc(r, a, b, n):
    return [(r*np.cos(t), r*np.sin(t)) for t in np.radians(np.linspace(a, b, n))]


@model
def grey_roller():
    """Half a roller: grey rubber round a blue core, flat side down, with two pins at either end."""
    blue, rubber = K.material('printer_roll_blue', (.60, .70, .88), .4), K.material('printer_roll_rubber', rough=.9, image=_specks(TEX/'printer_rubber.png', (118, 122, 124), 9, 256, 3, 2))
    low = lambda r: np.degrees(np.arcsin(.001/r))
    ring = lambda n, r, q, x, m, k: K.extrude(n, _arc(r, low(r), 180-low(r), k)+_arc(q, 180-low(q), low(q), k), -x, x, m, axes='yzx')
    core = ring('core', R_CORE, .0046, CORE, blue, 21)
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        (y, z), r = PIN
        x0, x1 = sorted((sx*(CORE-.001), sx*PIN_END))
        core = K.join(core, K.extrude(f'pin_{i}', [(sy*y+r*np.cos(t), z+r*np.sin(t)) for t in np.arange(16)*np.pi/8+.01], x0, x1, blue, axes='yzx'))
    return [core, K.box_uv(ring('rubber', R_OUT, R_CORE+.00005, RUBBER, rubber, 29), .03)]


@model
def white_holder():
    """White holder on the shaft: two side plates with a slanting groove for the front pins and a seat for the back ones, two rings beside them. The springy hooks behind the back seats are `roller_hook`."""
    white, steel = K.material('printer_white', (.90, .89, .85), .45), K.material('printer_shaft', (.35, .35, .36), .35, .7)
    (py, pz), r = PIN
    a, b, R = PLATE
    d = np.array([np.cos(VIEW), -np.sin(VIEW)])          # into the groove
    n = np.array([-d[1], d[0]])
    f = np.array([-py, pz])
    parts = []
    for i, s in enumerate((-1, 1)):
        x0, x1 = sorted((s*a, s*b))
        p = K.extrude(f'plate_{i}', _arc(R, 0, 352.5, 48), x0, x1, white, axes='yzx')
        big = lambda m, o: K.extrude(m, [tuple(map(float, q)) for q in o], x0-.001, x1+.001, white, axes='yzx')
        g = .0018                                        # half the width of the groove
        K.cut(p, big('groove', [f+d*(r+.0002)-n*g, f+d*(r+.0002)+n*g, f-d*.0012+n*g, f-d*.02+n*(g+.008), f-d*.02-n*(g+.008), f-d*.0012-n*g]))
        K.cut(p, big('top', [(.0, .0130), (.0050, .0095), (.0077, .0095), (.0077, pz-r), (.0102, pz-r), (.0102, .0022), (.02, .0022), (.02, .02), (.0, .02)]))
        parts.append(p)
        x0, x1 = sorted((s*.0165, s*.0255))
        parts.append(K.extrude(f'ring_{i}', K.circle(.0150, 40), x0, x1, white, .0012, 1, axes='yzx'))
        x0, x1 = sorted((s*.0160, s*.0164))
        parts.append(K.extrude(f'disc_{i}', K.circle(.0060, 16), x0, x1, white, axes='yzx'))
        x0, x1 = sorted((s*.0256, s*.070))
        parts.append(K.extrude(f'shaft_{i}', K.circle(R_SHAFT, 12), x0, x1, steel, axes='yzx'))
    x = a-.0001
    parts.append(K.extrude('axle', K.circle(R_SHAFT, 12), -x, x, white, axes='yzx'))
    parts.append(K.extrude('bar', [(-.0064+.0013*np.cos(t), -.0077+.0013*np.sin(t)) for t in np.arange(8)*np.pi/4], -x, x, white, axes='yzx'))
    parts.append(K.box('web', (-x, -.0045, -.0100), (x, .0060, -.0040), white))
    return parts


@model
def roller_hook():
    """Springy hook beside a back seat, as a stiff piece on a sprung hinge near its root: its nose reaches over the pin. Origin on the hinge."""
    z0 = .0015
    side = [(-.0006, .0005), (.0006, .0005), (.0006, .0100), (-.0007, .0100), (-.0014, .0084), (-.0015, .0075), (-.0006, .0070)]
    return [K.extrude('hook', [(y, z-z0) for y, z in side], -.0011, .0011, K.material('printer_white', (.90, .89, .85), .45), axes='yzx')], {'hook': dict(joint='hinge', axis=[-1, 0, 0], limits=[0, .25], q0=0.)}


@model
def laser_printer(axis=.095):
    """The front of a laser printer, open: the roller's bay, a sheet of metal behind it, the grey tray in front. Origin at the middle of the roller's shaft."""
    shell, black, metal, tray = K.material('printer_lp_shell', (.16, .165, .17), .5), K.material('printer_lp_black', (.03, .03, .032), .6), K.material('printer_lp_metal', (.68, .71, .72), .38, .5), K.material('printer_lp_tray', (.42, .43, .40), .55)
    parts = [K.box('left', (-.190, -.125, -axis), (-.0705, .250, .030), shell, .005, 3), K.box('right', (.0705, -.125, -axis), (.190, .250, .030), shell, .005, 3),
             K.box('floor', (-.0704, -.016, -axis), (.0704, .2499, -.024), black), K.box('back', (-.0704, .050, -.0239), (.0704, .2499, .028), black),
             K.box('upper', (-.190, .130, .0302), (.190, .250, .130), shell, .008, 3)]
    m = K.box('metal', (-.0700, .0455, -.010), (.0700, .0470, .026), metal)
    parts.append(m)
    for i, x in enumerate((-.043, -.030, .020)):
        parts.append(K.extrude(f'stud_{i}', [(x+p, .010+q) for p, q in K.circle(.0026, 16)], .0436, .0454, black, axes='xzy'))
    t = K.box('tray', (-.0703, -.124, -axis), (.0703, -.0165, -.0145), tray, .0015, 2)
    K.cut(t, K.extrude('arch', K.rounded_rect((-.034, -.150), (.034, -.050), .024, 8), -.04, .02, black))
    parts.append(t)
    return parts


# --- four in a row (DROID TRI 2023-10-30-15h-55m-51s, CC BY 4.0). x to the left along the board from the end column's middle (columns at 0, -PITCH4, ..), y from the face towards the back, z up from the table.
PITCH4, ROW, BOTTOM = .0349, .0318, .088                 # columns, rows (= a chip), height of the lowest row's middle
CHIP = .0159, .0068                                      # radius, thickness
WALL4, GAP4 = .0022, .0084                               # the two walls, and the slot between them
EDGE, UPTO = .0200, .180                                 # the frame round the end columns' middles; its top above the lowest row's middle


def _chip(name, rgb):
    """Chip with 20 teeth, rounded edges and a raised rim, lying flat round the origin."""
    r, t = CHIP
    m = K.material('printer_chip_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .4)
    ring = lambda q, z: [((q if k % 2 else q-.0005)*np.cos(a), (q if k % 2 else q-.0005)*np.sin(a), z) for k, a in enumerate(np.arange(40)*np.pi/20)]
    c = K.loft(name, [[tuple(map(float, p)) for p in ring(q, z)] for q, z in ((r-.0010, -t/2), (r, -t/2+.0010), (r, t/2-.0010), (r-.0010, t/2))], m)
    for s in (-1, 1):
        a, b = sorted((s*(t/2-.0008), s*(t/2+.001)))
        K.cut(c, K.extrude('dish', K.circle(r-.0035, 24), a, b, m))
    return c


@model
def game_token(rgb=(.86, .80, .05)):
    """Chip, lying flat, origin in its middle."""
    return [_chip('chip', rgb)]


@model
def four_in_a_row_board(chips=()):
    """The blue board on its two feet: two walls with 7 x 6 holes, ribs between the columns, open at the top. chips: (column, row, colour) of those that are in it already; they cannot come out, so they are one with it."""
    blue = K.material('printer_blue', (.075, .065, .36), .35)
    x0, x1, z0, z1, d = -6*PITCH4-EDGE, EDGE, BOTTOM-EDGE, BOTTOM+UPTO, 2*WALL4+GAP4
    parts = []
    board = K.box('board', (x0, 0, z0), (x1, d, z1), blue)
    for c in range(7):                                   # one shaft for each column, open at the top
        x, w = -c*PITCH4, .0330/2
        K.cut(board, K.box('shaft', (x-w, WALL4, BOTTOM-CHIP[0]-.0001), (x+w, WALL4+GAP4, z1+.01), blue))
    for c in range(7):
        for r in range(6):
            K.cut(board, K.move(K.extrude('hole', K.circle(.0135, 24), -.01, .03, blue), (-c*PITCH4, .020, BOTTOM+r*ROW), (90, 0, 0)))
            # the holes' inner edges are rounded, so that no chip rests on them
            wide = K.loft('round', [[(float(x), float(y), z) for x, y in K.circle(q, 24)] for q, z in ((.0135, -GAP4/2-.0012), (.0147, -GAP4/2+.0001), (.0147, GAP4/2-.0001), (.0135, GAP4/2+.0012))], blue)
            K.cut(board, K.move(wide, (-c*PITCH4, WALL4+GAP4/2, BOTTOM+r*ROW), (90, 0, 0)))
    parts.append(board)
    for i, (a, b) in enumerate(((x1, x1+.0065), (x0-.0065, x0))):
        y = d/2
        leg = K.extrude(f'leg_{i}', [(y-.052, 0), (y-.030, 0), (y-.018, .010), (y+.018, .010), (y+.030, 0), (y+.052, 0), (y+.052, .008), (y+.012, .034), (y+.0085, .115), (y-.0085, .115), (y-.012, .034), (y-.052, .008)], a+(0 if i else .00005), b-(.00005 if i else 0), blue, axes='yzx')
        parts.append(leg)
    for i, (c, r, rgb) in enumerate(chips):
        parts.append(K.move(_chip(f'in_{i}', rgb), (-c*PITCH4, WALL4+GAP4/2, BOTTOM+r*ROW+.0001*(r+1)), (90, 0, 0)))
    return parts


@model
def light_table(lo=(-.75, -.36), hi=(.32, .55), high=.74):
    """Birch table; beside it nothing."""
    wood, leg = K.material('printer_birch', rough=.45, image=_grain(TEX/'printer_birch.png')), K.material('printer_leg', (.10, .10, .11), .4, .5)
    parts = [K.box_uv(K.box('top', (lo[0], lo[1], -.026), (hi[0], hi[1], 0), wood, .002, 2), .6)]
    for i, (x, y) in enumerate(((lo[0]+.05, lo[1]+.05), (hi[0]-.05, lo[1]+.05), (lo[0]+.05, hi[1]-.05), (hi[0]-.05, hi[1]-.05))):
        parts.append(K.box(f'leg_{i}', (x-.022, y-.022, -high), (x+.022, y+.022, -.0262), leg))
    return parts


def _grain(path, n=1024):
    rng = np.random.default_rng(9)
    a = np.repeat(np.cumsum(rng.normal(size=(n, 1)), 0), n, 1)
    a = (a-a.mean())/a.std()*5+rng.normal(size=(n, 1))*2.5+rng.normal(size=(n, n))*2
    x = np.arange(n)
    for k in range(1, 5):                                # planks
        a[:, x == k*n//5] -= 14
    Image.fromarray(np.clip(np.array([206, 170, 122.])+a[..., None]*[1, 1.05, 1.1], 0, 255).astype(np.uint8)).save(path)
    return path


@model
def white_strip(long=.48, wide=.085):
    """Strip of white paper lying on the table."""
    return [K.box('strip', (-long/2, -wide/2, 0), (long/2, wide/2, .0004), K.material('printer_paper', (.88, .89, .92), .6))]


@model
def white_carton():
    """White carton."""
    return [K.box('carton', (-.045, -.075, 0), (.045, .075, .045), K.material('white_carton', (.82, .81, .78), .6), .001, 2)]


# --- ratchet on an engine's bolt (HoloAssist R192-24Oct-ATV, 121 to 135 s). The bolt's axis is z, its head looks to +z; x is where the handle points when it stands up. In the sim z looks at the robot.
AF, PLAY, HEX = .0099, .00015, .0080                     # bolt head across flats, play on each side, depth of the socket's hexagon
SOCKET, HANDLE = .0245, .0320                            # length of the socket, height of the handle's middle


def _hex(af, turn=0.):
    r = af/2/np.cos(np.pi/6)
    return [(r*np.cos(t), r*np.sin(t)) for t in np.arange(6)*np.pi/3+np.radians(turn)]


@model
def small_ratchet():
    """1/4 inch ratchet with a 10 mm socket. Origin in the middle of the socket's mouth, the handle along x. The socket is stiff on a hinge (the pawl is the sim's)."""
    chrome, dark = K.material('printer_chrome', (.66, .66, .67), .22, .9), K.material('printer_dark_steel', (.12, .12, .13), .35, .8)
    s = K.revolve('socket', [(0, 0), (.0070, 0), (.0070, .0150), (.0062, .0162), (.0062, SOCKET), (0, SOCKET)], chrome, 32)
    af = AF+2*PLAY
    K.cut(s, K.extrude('hex', _hex(af, 20.), -.001, HEX, dark))
    K.cut(s, K.revolve('mouth', [(0, -.001), (af/2/np.cos(np.pi/6)+.0009, -.001), (af/2-.0001, .0010), (0, .0010)], dark, 24))
    K.cut(s, K.revolve('bore', [(0, .001), (.0046, .001), (.0046, .0140), (0, .0140)], dark, 20))
    z0, z1 = SOCKET+.0004, .0390
    oval = [(-.0125*np.cos(t), .0125*np.sin(t)) for t in np.linspace(-np.pi/2, np.pi/2, 17)]+[(.010, .0125), (.021, .0070), (.021, -.0070), (.010, -.0125)]
    head = K.extrude('head', oval, z0, z1, chrome, .0012, 2)
    shank = K.extrude('shank', K.rounded_rect((.020, -.0045), (.078, .0045), .001, 2), HANDLE-.0040, HANDLE+.0040, chrome, .0012, 2)
    grip = K.move(K.revolve('grip', [(0, 0), (.0045, 0), (.0070, .004), (.0070, .058), (.0055, .062), (.0055, .066), (0, .066)], chrome, 24), (.076, 0, HANDLE), (0, 90, 0))
    cover = K.revolve('cover', [(0, z1+.0001), (.0085, z1+.0001), (.0085, z1+.0007), (0, z1+.0007)], dark, 28)
    lever = K.box('lever', (.010, -.0030, z1+.0001), (.018, .0030, z1+.0030), chrome, .0008, 2)
    return [s, head, shank, grip, cover, lever], dict(socket=dict(joint='hinge', axis=[0., 0., 1.], limits=[-200., 200.], q0=0.))


@model
def engine_block():
    """The corner of the engine with the bolt, its flange, fins, tie rod and frame tubes. Origin on the flange, where the bolt's washer lies."""
    cast, steel, black, rubber = K.material('printer_cast', (.52, .51, .48), .5, .55), K.material('printer_bolt_steel', (.68, .67, .62), .3, .85), K.material('printer_frame_black', (.020, .020, .021), .3), K.material('printer_rubber_black', (.03, .03, .03), .7)
    ring = lambda n, r, z0, z1, m, k=32: K.revolve(n, [(0, z0), (r, z0), (r, z1), (0, z1)], m, k)
    def rod(n, a, b, r, m, k=20):
        a, b = np.array(a, float), np.array(b, float); d = b-a; L = np.linalg.norm(d); d /= L
        return K.move(K.revolve(n, [(0, 0), (r, 0), (r, L), (0, L)], m, k), tuple(a), (0, float(np.degrees(np.arccos(d[2]))), float(np.degrees(np.arctan2(d[1], d[0])))))
    bolt = K.join(K.revolve('bolt', [(0, 0), (.0062, 0), (.0062, .0012), (0, .0012)], steel, 28), K.extrude('hexagon', _hex(AF, 7.), .0010, .0050, steel))
    top = K.revolve('top', [(.0047, .0052), (.0080, .0033), (.0080, .0052)], steel, 24)                    # the head's rounded corners
    K.cut(bolt, top)
    parts = [bolt, K.box('block', (-.115, .012, -.190), (.125, .240, -.058), cast, .010, 3), K.box('bracket', (-.012, -.062, -.110), (.052, .030, -.0575), cast, .006, 3)]
    parts.append(K.extrude('flange', [(-.014, -.014), (-.004, -.050), (.030, -.062), (.050, -.046), (.030, -.012), (.013, .040), (-.013, .040)], -.0120, -.0003, cast, .0015, 2))
    parts.append(ring('boss', .0085, -.0578, -.0122, cast, 28))
    parts.append(K.move(ring('boss_2', .0095, -.0578, -.0122, cast, 24), (.036, -.044, 0)))
    parts.append(K.move(ring('screw_2', .0055, -.0002, .0040, steel, 6), (.036, -.044, 0)))
    for i in range(7):
        parts.append(K.box(f'fin_{i}', (-.112, .050+.014*i, -.0578), (-.040, .054+.014*i, -.030), cast, .0008, 1))
    parts.append(K.move(ring('filter', .036, -.0578, .012, rubber, 40), (.085, .185, 0)))
    parts.append(rod('drain', (-.100, .015, -.0560), (-.075, .015, .004), .013, cast, 24))
    parts.append(rod('tie_rod', (.066, .008, -.032), (.066, .330, -.018), .0065, steel))
    parts.append(K.move(ring('joint', .0125, -.050, -.018, rubber, 28), (.066, -.006, 0)))
    parts.append(rod('tube_high', (.200, .330, -.060), (.075, -.395, -.080), .016, black, 24))
    parts.append(rod('tube_low', (.090, -.160, -.150), (-.250, -.215, -.060), .013, black, 24))
    parts.append(rod('tube_right', (-.060, -.200, -.085), (-.075, -.395, -.085), .011, black, 24))
    parts.append(rod('post', (-.4198, -.400, -.082), (.260, -.400, -.082), .016, black, 24))
    return parts, dict(bolt=dict(joint='hinge', axis=[0., 0., 1.], limits=[-3.5, .02], q0=0.))


@model
def atv_stand():
    """What the engine stands on: a ribbed black block and the blue mat. Origin under the bolt, on the mat; x away from the robot."""
    blue, black, grey = K.material('printer_mat', (.03, .30, .72), .5), K.material('printer_rib', (.05, .05, .05), .5), K.material('printer_alu', (.55, .55, .55), .4, .6)
    return [K.box('mat', (-.35, -.75, -.0100), (.85, .75, 0), blue, .002, 1), K.box('block', (.060, -.050, .0001), (.250, .240, .3045), black, .004, 2),
            K.box('beam', (.030, -.080, .0001), (.058, .260, .040), grey, .003, 2)]


# --- charging plug into the back of a hand-held vacuum cleaner (HD-EPIC P03-20240218-094452, 20.5 to 24.5 s, CC BY-NC). The socket's axis is x, into the case.
JACK, BORE = .068, .0030                                 # height of the socket, radius of its bore


@model
def charger_barrel():
    """5.5/2.1 mm plug in a grip of black rubber. Origin at its tip, z towards the cable."""
    pvc, nickel, grey = K.material('printer_boot', (.12, .115, .13), .6), K.material('printer_nickel', (.71, .72, .71), .2, .84), K.material('printer_tip', (.05, .05, .05), .5)
    return [K.revolve('barrel', [(.00105, .0001), (.0013, 0), (.0025, 0), (.00275, .0003), (.00275, .0100), (.00105, .0100)], nickel, 32),
            K.revolve('grip', [(0, .0100), (.0048, .0100), (.0055, .0110), (.0055, .0300), (.0030, .0340), (.0025, .0420), (0, .0420)], pvc, 28)]


# the spring in the socket: a stiff leaf on a sprung hinge at its deep end; its hump stands .3 mm in the way of the plug
LEAF = [(.0103, -.0036), (.0062, -.0028), (.0050, -.00260), (.0044, -.00245), (.0040, -.00250), (.0026, -.0034), (.0026, -.0037), (.0041, -.0029), (.0050, -.0029), (.0062, -.0031), (.0103, -.0039)]


@model
def vacuum():
    """Hand-held vacuum cleaner lying on its floor head. Origin on the floor under the back of its battery; it points to +x, the tube to the floor head comes back under it."""
    m, dark, white, nickel = K.material('printer_graphite', (.10, .095, .11), .42), K.material('printer_dark_hole', (.02, .02, .022), .6), K.material('printer_filter', (.80, .79, .77), .5), K.material('printer_nickel', (.71, .72, .71), .2, .84)
    turn = lambda n, r, x0, x1, z, mat, k=40, y=0.: K.move(K.revolve(n, [(0, 0), (r, 0), (r, x1-x0), (0, x1-x0)], mat, k), (x0, y, z), (0, 90, 0))
    case = K.extrude('battery', [(-.040, .012), (.040, .012), (.046, .030), (.046, .078), (.034, .102), (-.034, .102), (-.046, .078), (-.046, .030)], 0, .090, m, .005, 2, axes='yzx')
    K.cut(case, turn('socket', BORE, -.001, .0110, JACK, dark, 32))
    K.cut(case, K.move(K.revolve('lead_in', [(0, 0), (BORE+.0014, 0), (BORE-.0001, .0015), (0, .0015)], dark, 32), (-.001, 0, JACK), (0, 90, 0)))
    K.cut(case, K.box('slot', (.0018, -.0014, JACK-.0042), (.0110, .0014, JACK), dark))
    post = K.move(K.revolve('contact', [(0, 0), (.0005, 0), (.00095, .0006), (.00095, .0089), (0, .0089)], nickel, 20), (.0022, 0, JACK), (0, 90, 0))
    leaf = K.extrude('leaf', [(x, JACK+z) for x, z in LEAF], -.0010, .0010, K.material('printer_bronze', (.72, .52, .26), .3, .8), axes='xzy')
    ribs = [K.box(f'rib_{i}', (.018, s*.017-.0015, .1021), (.074, s*.017+.0015, .1040), dark, .0006, 1) for i, s in enumerate((-1, 1))]
    vents = [K.move(K.revolve(f'vent_{i}_{j}', [(0, 0), (.0022, 0), (.0022, .0004), (0, .0004)], dark, 8), (.106+.0085*j, *(.0612*np.array([-np.sin(a), np.cos(a)])+[0, .0615]).tolist()), (90+np.degrees(a)-90, 0, 0)) for i, a in enumerate(np.radians([48, 56, 64, 72])) for j in range(3)]
    parts = [case, post, *ribs, turn('band', .061, .0902, .143, .0615, white, 56), *vents, turn('motor', .061, .1432, .262, .0615, m, 56), turn('nozzle', .024, .2622, .330, .040, m, 32),
            K.box('neck', (-.149, -.018, .004), (-.0002, .018, .035), m, .005, 2), K.box('under', (.0002, -.018, .0001), (.080, .018, .0118), m, .003, 2),
            K.box('head', (-.225, -.115, 0), (-.1492, .115, .050), m, .012, 3)]
    return parts+[_on_pin(leaf, (.0103, 0., JACK-.0037))], dict(leaf=dict(joint='hinge', axis=[0., 1., 0.], limits=[-.065, 0.], q0=0.))


@model
def oak_hall():
    """Oak floor in planks, white skirting and wall, the charger in its corner. Origin on the floor."""
    white, black = K.material('printer_plaster', (.90, .88, .86), .8), K.material('printer_charger', (.07, .07, .075), .4)
    tones = [K.material(f'printer_oak_{i}', c, .45) for i, c in enumerate([(.50, .31, .19), (.46, .28, .17), (.54, .34, .21)])]
    planks = [K.box(f'plank_{i}', (-.95+.1405*i, -1.05, -.0200), (-.95+.1405*i+.1397, .3045, 0), tones[(i*2) % 3], .0008, 1) for i in range(14)]
    return [*planks, K.box('below', (-.95, -1.05, -.0300), (1.02, .3045, -.0201), K.material('printer_below', (.2, .15, .1))), K.box('skirting', (-.95, .305, -.0300), (1.02, .322, .120), white, .003, 2), K.box('wall', (-.95, .3221, -.0300), (1.02, .350, 1.30), white),
            K.box('charger', (-.225, .266, .143), (-.179, .3219, .207), black, .004, 2)]


@model
def vacuum_lamps():
    from models.room import lamps
    return lamps([(-.55, -.65), (.55, -.65)], 1.55)


# --- pressure cooker with an oval lid that shuts from the inside (HD-EPIC P06, CC BY-NC 4.0, NON-COMMERCIAL). The pot's handle and the lid's strap point to +x.
UNDER = .1145                                             # height of the lip's underside over the pot's foot
MOUTH, LID = (.0760, .0710), (.0790, .0735)               # half axes of the mouth and of the lid, along the handle and across
STRAP, PAD = .0190, .0177                                 # underside of the lid's strap over the lid's rim; top of the pot's handle where the strap lies on it, over the lip's underside
TONGUE = (.0240, .0270)                                   # tongue at the end of the lid's handle, over the lid's rim
NOSE = .0252                                              # underside of the catch's nose, over the lip's underside
ENDS = .2970                                              # end of the tongue


def _ring(a, b, z, n=80):
    return [(a*np.cos(t), b*np.sin(t), z) for t in np.linspace(0, 2*np.pi, n, endpoint=False)]


@model
def dark_cooker():
    """Dark round pressure cooker with food in it. Origin in the middle of its foot. The wire loop at the end of the handle that holds the lid down is a stiff catch on a sprung hinge."""
    black, plastic, steel = K.material('printer_anodised', (.115, .098, .088), .30, .55), K.material('printer_grip', (.018, .018, .02), .32), K.material('printer_chrome', (.66, .66, .67), .22, .9)
    u, (a, b) = UNDER, MOUTH
    pot = K.loft('pot', [_ring(x, y, z) for x, y, z in [
        (.040, .040, 0), (.080, .080, 0), (.090, .090, .004), (.0995, .0995, .025), (.1035, .1035, .055), (.1035, .1035, .078), (.1005, .1005, .095), (.0955, .095, .106), (.0885, .086, .1138), (.0850, .081, .1175), (.0835, .079, .118),
        (a+.001, b+.001, .118), (a, b, .1172), (a, b, .1153), (a+.0008, b+.0008, u), (.0840, .081, u), (.0915, .091, .106), (.0970, .097, .095), (.1000, .100, .078), (.1000, .100, .055), (.0962, .0962, .026), (.087, .087, .0065), (.078, .078, .0035), (.040, .040, .0035)]], black)
    food = K.revolve('food', [(0, .0036), (.076, .0036), (.085, .0070), (.0945, .026), (.0980, .044), (0, .045)], K.material('printer_beans', (.42, .30, .17), .5), 48)
    seat = K.extrude('seat', [(.0985, u-.022), (.128, u-.022), (.128, u+.010), (.118, u+PAD), (.103, u+PAD), (.0985, u+.013)], -.0120, .0120, plastic, .0010, 1, axes='xzy')
    grip = K.box('grip', (.1120, -.0140, u-.018), (.2960, .0140, u+.006), plastic, .005, 3)
    plates = [K.move(K.box(f'plate_{i}', (-.003, -.013, -.013), (.0015, .013, .013), K.material('printer_aluminium', (.50, .46, .40), .45, .7), .0008, 1), (.1015, s*.030, u-.034), (0, 0, s*17)) for i, s in enumerate((-1, 1))]
    ears = [K.box(f'ear_{i}', (.2940, s*.0135-.0010, u-.016), (.3050, s*.0135+.0010, u-.008), steel) for i, s in enumerate((-1, 1))]
    x, z = ENDS, u+NOSE
    loop = K.group('loop', [K.box('arm_0', (.3000, .0100, u-.014), (.3040, .0120, z+.0005), steel), K.box('arm_1', (.3000, -.0120, u-.014), (.3040, -.0100, z+.0005), steel),
                            K.extrude('nose', [(x-.0055, z), (x+.0070, z), (x+.0070, z+.0058), (x+.0015, z+.0058)], -.0120, .0120, steel, axes='xzy')])
    return [pot, food, seat, grip, *plates, *ears, _on_pin(loop, (.3020, 0., u-.012))], dict(loop=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., .35], q0=0.))


@model
def oval_cooker_lid():
    """Its oval lid with strap, handle and weight. Origin in the middle of the lid, level with its rim; the handle points to +x."""
    steel, plastic = K.material('printer_chrome', (.66, .66, .67), .22, .9), K.material('printer_grip', (.018, .018, .02), .32)
    a, b = LID
    plate = K.loft('plate', [_ring(x, y, z) for x, y, z in [(.030, .030, -.006), (a-.019, b-.018, -.0055), (a-.0025, b-.0025, -.0045), (a, b, -.0032), (a, b, -.0012), (a-.0015, b-.0015, 0), (a-.006, b-.006, 0), (a-.009, b-.009, -.0012), (.045, .042, .0010), (.012, .012, .0025)]], steel)
    post = K.box('post', (-.0100, -.0090, .0005), (.0100, .0090, STRAP+.0005), steel, .001, 1)
    strap = K.box('strap', (-.0120, -.0110, STRAP), (.1600, .0110, STRAP+.0035), steel, .001, 1)
    grip = K.box('grip', (.1500, -.0160, .0160), (.2900, .0160, .0360), plastic, .003, 2)
    K.cut(grip, K.box('hollow', (.1620, -.0120, .0150), (.2840, .0120, .0320), plastic))      # open from below, as light as it should be
    tongue = K.box('tongue', (.2850, -.0080, TONGUE[0]), (ENDS, .0080, TONGUE[1]), steel, .0004, 1)
    weight = K.revolve('weight', [(0, STRAP+.0030), (.0110, STRAP+.0030), (.0110, .032), (.0140, .034), (.0140, .049), (.0120, .051), (0, .051)], steel, 32)
    return [plate, post, strap, grip, tongue, weight]


@model
def oval_cooker_kitchen():
    """Black worktop with the hob beside it, a pan, notebook, paper roll and tools behind. z = 0 is the worktop, its front edge at y = -.25."""
    top = K.material('printer_worktop', (.075, .075, .08), .45)
    white, paper, steel = K.material('printer_front', (.86, .87, .90), .3), K.material('printer_paper', (.88, .88, .86), .8), K.material('printer_steel', (.6, .6, .6), .35, .85)
    wood = K.material('printer_spoon', (.45, .25, .12), .6)
    pan = K.move(K.revolve('pan', [(0, 0), (.110, 0), (.118, .004), (.140, .046), (.1375, .046), (.116, .0065), (.108, .003), (0, .003)], K.material('printer_teflon', (.05, .05, .052), .3), 56), (.52, .14, .016))
    return [K.box('worktop', (-.62, -.25, -.040), (.78, .50, 0), top, .002, 2), K.box('front', (-.62, -.225, -.72), (.78, -.205, -.0401), white), K.box('wall', (-.62, .5001, -.04), (.78, .52, .60), K.material('printer_glass', (.07, .07, .075), .3)),
            K.box('hob', (.33, -.17, .0001), (.74, .44, .0060), K.material('printer_hob', (.04, .04, .042), .2), .002, 2), K.revolve('grid', [(0, .0061), (.09, .0061), (.09, .0159), (0, .0159)], K.material('printer_iron', (.04, .04, .04), .7), 8) if 0 else K.box('grid', (.44, .06, .0061), (.60, .22, .0159), K.material('printer_iron', (.04, .04, .04), .7)),
            pan, K.move(K.box('pan_grip', (.137, -.013, .040), (.29, .013, .054), wood, .005, 2), (.52, .14, .016), (0, 0, -25)),
            K.move(K.box('notebook', (-.105, -.148, 0), (.105, .148, .009), paper, .001, 1), (-.36, -.05, .0001), (0, 0, 6)),
            K.move(K.revolve('roll', [(.020, 0), (.060, 0), (.060, .230), (.020, .230)], paper, 40), (-.010, .425, .0001)),
            K.move(K.revolve('tub', [(0, 0), (.050, 0), (.050, .130), (.0485, .130), (.0485, .002), (0, .002)], steel, 32), (-.210, .400, .0001)),
            *[K.move(K.box(f'spoon_{i}', (-.006, -.003, .004), (.006, .003, .24), wood if i % 2 else steel, .002, 1), (-.21+.02*np.cos(1.9*i), .40+.02*np.sin(1.9*i), 0), (7*np.sin(1.9*i), -7*np.cos(1.9*i), 40*i)) for i in range(5)]]


# --- planetary gearbox of white printed plastic, put together from below upwards (HA4M, CC BY 4.0). Sizes: its CAD "MindBot Planetary Gearbox", Zenodo 5675810 (CC BY-NC-SA 4.0, NON-COMMERCIAL); drawn anew here, in mm.
# The CAD is nominal: bore = pin. FIT is added to every bore (1 mm of play in all: closer walls make the engine ten times slower). Gears: module 2.5, 20 degrees, 18, 18 and 54 teeth; every flank stands back by .26, together 1 mm between two teeth (the CAD has .2 on sun and ring).
FIT = .51


def _involute(z, lo, hi, back=0., k=5, m=2.5):
    """Outline (mm) of a gear with z teeth from radius lo to hi, a tooth at angle 0; back < 0 makes it wider: that is the space inside a ring gear."""
    r, inv = m*z/2, lambda a: np.tan(a)-a
    rb, a0 = r*np.cos(np.radians(20)), inv(np.radians(20)); out = []
    R = np.linspace(lo, hi, k); half = np.pi/2/z-back/r/np.cos(np.radians(20))+a0-np.array([inv(np.arccos(min(1., rb/q))) for q in R])
    for i in range(z):
        c = 2*np.pi*i/z
        out += [(q*np.cos(c-h), q*np.sin(c-h)) for q, h in zip(R, half)]+[(q*np.cos(c+h), q*np.sin(c+h)) for q, h in zip(R[::-1], half[::-1])]
    return [(.001*x, .001*y) for x, y in out]


def _white(): return K.material('printer_print', (.80, .80, .78), .55)


def _tube(name, a, b, lo, hi, n=48, c=.4):
    """Ring with inner radius a, outer b, from lo to hi, edges broken by c (mm)"""
    p = [(a+c, lo), (b-c, lo), (b, lo+c), (b, hi-c), (b-c, hi), (a+c, hi), (a, hi-c), (a, lo+c)]
    return K.revolve(name, [(.001*x, .001*y) for x, y in p], _white(), n)


def _rod(name, r, lo, hi, n=48, c=1., mat=None):
    return K.revolve(name, [(.001*x, .001*y) for x, y in [(0, lo), (r, lo), (r, hi-c), (r-c, hi), (0, hi)]], mat or _white(), n)


def _mm(name, lo, hi, mat=None): return K.box(name, tuple(.001*v for v in lo), tuple(.001*v for v in hi), mat or _white())


@model
def planet_gear():
    return [K.cut(K.extrude('gear', _involute(18, 19.37, 25., .26), 0, .0125, _white()), K.revolve('bore', [(0, -.001), (.001*(12.5+FIT+.4), -.001), (.001*(12.5+FIT+.4), 0), (.001*(12.5+FIT), .0004), (.001*(12.5+FIT), .0121), (.001*(12.5+FIT+.4), .0125), (.001*(12.5+FIT+.4), .0135), (0, .0135)], _white(), 48))]


@model
def sun_bearing(): return [_tube('bearing', 10+FIT, 15, 0, 8)]


@model
def sun_gear():
    """A tooth towards +y; the two hollows for the keys lie along y."""
    g = K.move(K.extrude('gear', _involute(18, 19.17, 24.9, .26), 0, .0125, _white()), rot=(0, 0, 90))
    g = K.cut(g, _rod('bore', 10+FIT, -1, 14, c=0.1))
    return [K.cut(g, _mm('keyway', (-5-FIT, -13.66-FIT, -1), (5+FIT, 13.66+FIT, 14)))]


@model
def sun_shaft():
    """Stands on its head. The keys lie along y, the flat of the end looks to -x."""
    head = K.cut(K.revolve('head', [(0, 0), (.01455, 0), (.01455, .003), (0, .003)], _white(), 72), _mm('off', (10, -20, -1), (20, 20, 4)))
    s = K.join(head, _rod('body', 10, 2, 45.5))
    keys = K.extrude('keys', [(.001*x, .001*z) for x, z in [(-13.66, 2), (13.66, 2), (13.66, 9.8), (10.66, 15), (-10.66, 15), (-13.66, 9.8)]], -.005, .005, _white(), axes='yzx')
    return [K.cut(K.join(s, keys), _mm('flat', (-11, -11, 25.5), (-4, 11, 47)))]


@model
def planet_carrier():
    """Three arms at 0, 120 and 240 degrees, each with a pin and the bearing on it, and the shaft in the middle: pressed on, one body. z = 0 is the foot of the arms, the shaft hangs below."""
    c = _rod('mid', 21, 0, 7.5, c=.3)
    for a in (0, 120, 240):
        c = K.join(c, K.move(_mm('arm', (0, -15+.02*a/120, 0), (45, 15-.02*a/120, 7.5-.003*a/120)), rot=(0, 0, a)))
        c = K.join(c, K.move(_rod('disc', 15, 0, 13.5, c=.3), (.045*np.cos(np.radians(a)), .045*np.sin(np.radians(a)), 0)))
        c = K.join(c, K.move(_rod('pin', 10, 5, 25.5), (.045*np.cos(np.radians(a)), .045*np.sin(np.radians(a)), 0)))
        c = K.cut(c, K.move(_rod('round', 15, -1, 9, c=.1), (.03464*np.cos(np.radians(a+60)), .03464*np.sin(np.radians(a+60)), 0)))
    c = K.cut(c, _rod('hole', 10+FIT, -1, 9, c=.1))
    for a in (0, 120, 240):
        c = K.cut(c, K.move(_mm('hollow', (0, -5-FIT, -1), (13.66+FIT, 5+FIT, 9)), rot=(0, 0, a)))
    sit = [K.move(_tube(f'bearing_{a}', 10+.03, 12.5, 13.53, 26, 48), (.045*np.cos(np.radians(a)), .045*np.sin(np.radians(a)), 0)) for a in (0, 120, 240)]
    return [c, *sit, K.move(_carrier_shaft(), (0, 0, .00752))]


def _carrier_shaft():
    """Head up; z = 0 is the underside of the head, the key looks to +x."""
    head = K.cut(K.revolve('head', [(0, 0), (.01455, 0), (.01455, .003), (0, .003)], _white(), 72), _mm('off', (-20, -20, -1), (-10, 20, 4)))
    s = K.join(head, K.move(_rod('body', 10, 0, 41), (0, 0, .001), (180, 0, 0)))
    s = K.join(s, _mm('key', (5, -5, -7), (13.66, 5, 1)))
    return K.cut(s, _mm('flat', (4, -11, -41), (11, 11, -20)))


@model
def ring_gear():
    """The way it is used: open below, plate above; z = 0 is the foot of its two lugs, which lie along x. An inward tooth points to +x."""
    w = _white(); mm = lambda pts: [(.001*x, .001*y) for x, y in pts]
    body = K.revolve('wall', mm([(0, 15), (72.5, 15), (72.5, 37.0), (72, 37.5), (0, 37.5)]), w, 120)
    for s in (-1, 1):
        body = K.join(body, _mm('lug', (min(s*88, s*70), -20, 0), (max(s*88, s*70), 20, 37.4)))
        body = K.cut(body, K.move(_rod('screw', 2.75, -1, 39, 24, c=.1), (s*.0805, 0, 0)))
    teeth = K.move(K.extrude('teeth', _involute(54, 65., 70.2, -.26, 4), .010, .0275, w), rot=(0, 0, 180/54))
    body = K.cut(body, teeth)
    body = K.cut(body, K.revolve('lead', mm([(0, 14), (71.5, 14), (70, 15), (65, 17), (0, 17)]), w, 120))
    hollow = _rod('hollow', 62, 26, 35.5, 120, c=.1)
    keep = _rod('hub', 20, 24, 37, 60, c=.1)
    for i, (lo, hi) in enumerate([((-43, -33, 27.5), (-40, 33, 36.2)), ((-20, -61, 27.5), (-17, 61, 36.3)), ((-60, 30, 27.5), (45, 33, 36.4)), ((-60, -33, 27.5), (45, -30, 36.5)), ((7, -61, 27.5), (10, 61, 36.6))]):
        keep = K.join(keep, _mm(f'rib_{i}', lo, hi))
    body = K.cut(body, K.cut(hollow, keep))
    body = K.cut(body, _rod('seat', 15+FIT, 20, 35.5, 60, c=.1)); body = K.cut(body, _rod('through', 10.6, 30, 40, 56, c=.1))
    body = K.cut(body, _mm('window', (-40, -30, 20), (-20, 30, 40)))
    c = K.cut(_rod('c', 42, 20, 40, 72, c=.1), _rod('c_in', 20, 19, 41, 60, c=.1)); c = K.cut(c, _mm('c_a', (-50, -50, 18), (10, 50, 42))); c = K.cut(c, _mm('c_b', (0, 30, 17), (50, 50, 43))); c = K.cut(c, _mm('c_c', (0, -50, 17), (50, -30, 43)))
    return [K.cut(body, c)]


@model
def gear_stand():
    """Star-shaped block with three pegs between the arms; the carrier's foot lies on it, its shaft hangs in the hole."""
    s = _rod('mid', 24, 0, 40, 48, c=.3)
    for a in (0, 120, 240):
        s = K.join(s, K.move(K.extrude('arm', [(0, -.0155), (.050, -.0155), (.061, 0), (.050, .0155), (0, .0155)], 0, .040-.00001*a/120, _white()), rot=(0, 0, a)))
    s = K.cut(s, _rod('hole', 11.5, 3, 42, c=.1))
    for a in (60, 180, 300):
        s = K.join(s, K.move(K.revolve('peg', [(0, .030), (.0048, .030), (.0048, .048), (.002, .0520), (0, .0520)], _white(), 24), (.0257*np.cos(np.radians(a)), .0257*np.sin(np.radians(a)), 0)))
    return [s]


@model
def shaft_stand():
    """Low three-cornered block; the head of the sun's shaft lies in its hollow and cannot turn there."""
    s = K.extrude('block', [(.001*x, .001*y) for x, y in [(-20, -40), (0, -40), (39, -8), (39, 8), (0, 40), (-20, 40)]], 0, .018, _white(), .0008, 2)
    return [K.cut(s, K.cut(_rod('hollow', 15.07, 15, 20, c=.1), _mm('off', (10.55, -20, 14), (20, 20, 21))))]


@model
def gearbox_table(lo=(-.75, -.34), hi=(.62, .42), high=.75):
    """Table with a black cloth over it."""
    cloth = K.material('printer_cloth', (.030, .031, .036), .9)
    return [K.box('cloth', (*lo, -.012), (*hi, 0), cloth, .004, 2), K.box('hang', (lo[0]+.004, lo[1]+.001, -.10), (hi[0]-.004, lo[1]+.004, -.0121), cloth),
            *[K.box(f'leg_{i}', (x-.025, y-.025, -high), (x+.025, y+.025, -.0121), K.material('printer_leg', (.05, .05, .055), .5)) for i, (x, y) in enumerate([(lo[0]+.05, lo[1]+.05), (hi[0]-.05, lo[1]+.05), (lo[0]+.05, hi[1]-.05), (hi[0]-.05, hi[1]-.05)])]]


# Printed construction set (STEMFIE): the car of IndustReal, drawn from the sizes of its part files, grid 12.5 mm. Holes and slots are .3 mm wider all round than in the files (1 mm of play instead of .4 to .5): closer walls make the engine ten times slower as long as a hand holds the pin.
def _set(which): return K.material('printer_'+which, *dict(white=((.84, .84, .83), .45), pink=((.80, .035, .20), .42), grey=((.20, .205, .22), .5), black=((.012, .012, .013), .7))[which])


def _pts(p): return [(.001*x, .001*y) for x, y in p]


def _slot(a, r, n=9):
    """Circle of radius r cut off at y = +-a"""
    t = np.arcsin(a/r); u = np.linspace(-t, t, n); return [(r*np.cos(x), r*np.sin(x)) for x in u]+[(-r*np.cos(x), -r*np.sin(x)) for x in u]


def _pill(p, q, r=6.25, n=12):
    p, q = np.array(p, float), np.array(q, float); a = np.arctan2(*(q-p)[::-1]); u = np.linspace(-np.pi/2, np.pi/2, n)
    return [tuple(q+r*np.array([np.cos(a+t), np.sin(a+t)])) for t in u]+[tuple(p-r*np.array([np.cos(a+t), np.sin(a+t)])) for t in u]


def _hole(axis, at, half=9., r=3.5, n=24, m=None):
    m = m or _set('white'); h = _rod('hole', r, -half, half, n, c=.01, mat=m); return K.move(h, tuple(.001*v for v in at), dict(x=(0, 90, 0), y=(90, 0, 0), z=(0, 0, 0))[axis])


def _pin(long, grey):
    """T-headed pin along z, z = 0 is the shoulder under its head, flat towards y; the end has a neck for the nut"""
    e = .001*(long-4.66); head = [(-6.1, 0), (6.1, 0), (6.1, -.9), (5.6, -2.2), (4.4, -3.3), (2.5, -4.3), (1, -4.66), (-1, -4.66), (-2.5, -4.3), (-4.4, -3.3), (-5.6, -2.2), (-6.1, -.9)]
    p = K.join(K.extrude('head', _pts(head), -.00199, .00199, grey, axes='xzy'), K.extrude('rod', _pts(_slot(2, 3.3)), -.001, e-.0063, grey))
    p = K.join(p, K.extrude('neck', _pts(_slot(1.99, 2.42)), e-.0070, e-.0020, grey))
    end = _pts([(3.3, 0), (3.2, .8), (2.62, 2), (-1.35, 2), (-2.6, .95), (-3.3, 0), (-3.2, -.8), (-2.62, -2), (1.35, -2), (2.6, -.95)])
    return K.join(p, K.loft('end', [[(x*f, y*g, z) for x, y in end] for f, g, z in [(1, 1, e-.0023), (1, 1, e-.0006), (.88, .80, e)]], grey))


def _cross(r=6.2, k=5):
    """Outline of the notched washer and of the nut: a disc with four hollows"""
    o = []
    for a in (0, 90, 180, 270):
        for t in np.linspace(-20, 20, k): o.append((r*np.cos(np.radians(a+t)), r*np.sin(np.radians(a+t))))
        for t in np.linspace(-1, 1, 7)[1:-1]: c = np.radians(a+45+25*t); q = 4.95+.87*t*t; o.append((q*np.cos(c), q*np.sin(c)))
    return o


@model
def rear_axle(): return [_pin(63.12, _set('grey'))]


def _washer(m, lo=0., n=48): return K.revolve('washer', _pts([(3.83, lo+.4), (4.2, lo), (5.85, lo), (6.25, lo+.4), (6.25, lo+2.72), (5.85, lo+3.12), (4.2, lo+3.12), (3.83, lo+2.72)]), m, n)


@model
def axle_washer(): return [_washer(_set('pink'))]


@model
def notched_washer():
    """Its slot lies along x."""
    m = _set('pink'); return [K.cut(K.extrude('washer', _pts(_cross()), 0, .00312, m, .0003, 1), K.extrude('slot', _pts(_slot(2.53, 3.84)), -.001, .005, m))]


@model
def axle_nut():
    """Goes over the pin's end when the pin's flats lie along x, and is locked a quarter turn on; the narrow half is below."""
    m = _set('pink'); b = K.extrude('nut', _pts(_cross()), 0, .005, m, .0004, 1)
    way = [(3.83, 0), (3.72, .95), (3.0, 2.52), (-1.3, 2.52), (-3.05, 1.15), (-3.83, 0), (-3.72, -.95), (-3.0, -2.52), (1.3, -2.52), (3.05, -1.15)]
    b = K.cut(b, K.extrude('way', _pts(way), -.001, .003, m)); b = K.cut(b, _rod('neck', 3.02, -1, 3, 32, c=.01, mat=m))
    # from "through" (long side along x) the pin's end may turn against the clock to "along y"; the two keys stop it there
    q = [(3.83, 0)]+[(3.83*np.cos(t), 3.83*np.sin(t)) for t in np.radians(np.linspace(8, 128, 16))]+[(-2.45, 2.2), (-3.1, 1.4)]
    return [K.cut(b, K.extrude('room', _pts(q+[(-x, -y) for x, y in q]), .0025, .006, m))]


@model
def flat_spool():
    """Its slot lies along x, one flat of its waist looks to +y."""
    m = _set('pink'); b = K.revolve('spool', _pts([(0, 0), (6.9, 0), (7.8, .8), (7.8, 1.9), (6.25, 2.9), (6.25, 9.2), (7.8, 10.2), (7.8, 11.3), (6.9, 12.1), (0, 12.1)]), m, 48)
    b = K.cut(b, _mm('flat', (-9, 3.35, 2.7), (9, 9, 9.4), m)); b = K.cut(b, K.extrude('slot', _pts(_slot(2.52, 3.83)), -.001, .014, m))
    for z in (-.0003, .0115): b = K.cut(b, K.extrude('lead', _pts(_slot(2.95, 4.2)), z, z+.0009, m))
    return [b]


@model
def car_wheel():
    """The hub's hollow is below, the slot lies along x."""
    m = _set('black'); o = []
    for i in range(22): c = 2*np.pi*i/22; o += [(q*np.cos(c+d), q*np.sin(c+d)) for q, d in [(18.68, -.095), (18.68, .095), (17.7, .115), (17.7, .17)]]
    w = K.extrude('wheel', _pts(o), 0, .0125, m, .0008, 1); w = K.cut(w, _rod('hollow', 7.8, -1, 1.35, 48, c=.01, mat=m)); w = K.cut(w, K.extrude('slot', _pts(_slot(2.52, 3.83)), -.001, .014, m))
    for i in range(8):
        a = np.pi*i/4; w = K.cut(w, K.move(_rod('hole', 3.5 if i % 2 == 0 else 2.8, -1, 14, 20, c=.01, mat=m), (.0125*np.cos(a), .0125*np.sin(a), 0)))
    return [w]


@model
def rear_axle_chassis():
    """The car without its axles. The place of the rear axle is x = y = 0 along z, z = 0 the middle between the two long bars; the front looks to +x, the top to +y."""
    w, p, g = _set('white'), _set('pink'), _set('grey'); G = 12.5; out = []; mv = lambda ob, at, rot=(0, 0, 0): K.move(ob, tuple(.001*v for v in at), rot)
    beam = _mm('beam', (31.25, -6.24, -6.24), (81.25, 6.24, 6.24), w)
    for x in (37.5, 50, 62.5, 75): beam = K.cut(K.cut(beam, _hole('z', (x, 0, 0))), _hole('y', (x+.003, 0, .003), r=3.49))
    out.append(beam)
    for i, s in enumerate((-1, 1)):                                                    # the two long bars, a loop upwards at their front end
        b = K.join(K.extrude('bar', _pts(_pill((-12.5, 0), (50, 0))), -.00156, .00156, w, .0003, 1), K.extrude('loop', _pts(_pill((50, 0), (50, 12.5))), -.001555, .001555, w, .0003, 1))
        for x, y in [(k*G, 0) for k in range(-1, 5)]+[(50, 12.5)]: b = K.cut(K.cut(b, _hole('z', (x, y, 0), 4, 3.83)), K.move(K.revolve('lead', _pts([(0, -2), (4.93, -2), (3.8, -.9), (3.8, .9), (4.93, 2), (0, 2)]), w, 24), (.001*x, .001*y, 0)))
        b.name = f'bar_{i}'; out.append(mv(b, (0, 0, s*8.14)))
        b = K.extrude(f'short_{i}', _pts(_pill((62.5, 0), (100, 0))), -.00156, .00156, w, .0003, 1)
        for k in range(5, 9): b = K.cut(b, _hole('z', (k*G, 0, 0), 4))
        out.append(mv(b, (0, s*7.82, 0), (90, 0, 0)))
    f = K.extrude('front', _pts([(93.8, -18.75), (118.75, -18.75), (118.75, -6.25), (106.25, -6.25), (106.25, 6.25), (118.75, 6.25), (118.75, 18.75), (93.8, 18.75)]), -.00622, .00622, w, .0004, 1, axes='xzy')
    for z in (-12.5, 0, 12.5): f = K.cut(f, _hole('y', (100, 0, z)))
    for z in (-12.5, 12.5): f = K.cut(f, _hole('y', (112.5, 0, z)))
    f = K.cut(f, _hole('z', (112.5, 0, 0), 30, 3.49)); f = K.cut(f, _hole('z', (100.003, 0, 0), 30, 3.49)); out.append(f)
    for i, (at, rot, nut) in enumerate([((37.5, 0, 9.74), (180, 0, 0), 1), ((50, 0, -9.74), (0, 0, 0), 1), ((75, -9.41, 0), (-90, 0, 0), 1), ((100, -9.41, 0), (-90, 0, 0), 0)]):
        q = _pin(31.88, g); q.name = f'pin_{i}'; ring = _washer(p, 18.85, 32); ring.name = f'ring_{i}'; pack = [q, ring]
        if nut: n = K.cut(K.extrude(f'nut_{i}', _pts(_cross()), .0220, .0270, p, .0004, 1), _rod('in', 3.55, 20, 29, 24, c=.01, mat=p)); pack.append(n)
        else: pack.append(K.revolve('dome', _pts([(3.6, 22), (6.2, 22), (6.2, 27.5), (5, 28.5), (5, 38), (4.3, 41), (2.6, 43.2), (0, 43.9), (0, 42), (2, 41.4), (3.6, 38)]), p, 32))
        out += [K.move(o, tuple(.001*v for v in at), rot) for o in pack]
    return out


@model
def axle_table(lo=(-.37, -.37), hi=(.37, .32), high=.75):
    top = K.material('printer_table_top', (.50, .50, .50), .45); leg = K.material('printer_leg', (.05, .05, .055), .5)
    return [K.box('top', (*lo, -.025), (*hi, 0), top, .003, 2), *[K.box(f'leg_{i}', (x-.02, y-.02, -high), (x+.02, y+.02, -.0251), leg) for i, (x, y) in enumerate([(lo[0]+.04, lo[1]+.04), (hi[0]-.04, lo[1]+.04), (lo[0]+.04, hi[1]-.04), (hi[0]-.04, hi[1]-.04)])]]
