"""Refill bottle, cap, plug-in heater against mosquitoes and a hanging power strip.

Sizes from the wrist films of episode 0 (Unitree G1_Dex1_Replace_Mosquito_Liquid, Apache-2.0; only watched). Scale: plug blades 12.7 mm apart, 6.3 x 1.5 mm (standard). Bottle 43, neck with thread 24.4, wick 7, heater 54 x 51 x 40."""
from math import cos, pi, sin, sqrt

from models import kit as K, refill_labels as art
from models.threads import ridge

SHOULDER, PITCH, TURNS, FIRST = .0485, .003, 1.0, .0040     # height of the bottle's shoulder, on which cap and heater come to lie; the thread; its first ridge over the shoulder
MALE, FEMALE, DEEP, WIDE = .0110, .01265, .0012, .0016       # wall of the neck, wall of the hole, height and foot of the ridges
SIGMA = 152*pi/180                                           # where the heater's own thread begins
BLADE, FRONT = .0127/2, .040                                 # half their distance; the face from which they stand out
ROWS, COLUMN, DEPTH = (.050, .088, .126, .164), .0115, .030  # outlets of the strip



def _plastic():
    return K.material('plotter_heater_white', (.936, .931, .924), .28)


def _bottle(level):
    s = SHOULDER*1000
    green = K.material('plotter_green_wall', (.62, .955, .62), .065, clear=.967)
    juice = K.material('plotter_green_juice', (.74, .966, .39), .04, clear=.966)
    ring = K.material('plotter_stopper', (.93, .95, .94), .41)
    wick = K.material('plotter_wick', rough=.87, image=art.felt())
    label = K.material('plotter_label', rough=.32, image=art.refill())
    glass = K.revolve('glass', K.mm([(0, .6), (17, .6), (18.5, 0), (20.3, 1.2), (21.4, 4), (21.5, 6), (21.5, 35), (21, 38.5),
                                    (19, 43), (16, 46.8), (14.4, s), (11, s), (11, s+11.6), (10.6, s+12), (9.8, s+12),
                                    (9.8, s-1.2), (14.6, 45), (17.8, 41.6), (19.6, 37.6), (20.1, 34.6), (20.1, 5.4),
                                    (18.6, 2.4), (0, 2.4)]), green, 72)
    paper = K.revolve('label', K.mm([(21.45, 9), (21.65, 9), (21.65, 25), (21.45, 25)]), label, 72)
    fill = K.revolve('juice',
                     K.mm([(3.6, 2.6), (18.4, 2.6), (19.9, 5.6), (19.9, min(34, level)), (19.9 if level < 36 else 14.6, level), (3.6, level)]),
                     juice, 48)
    stop = K.revolve('stopper',
                     K.mm([(3.52, s+8), (9.75, s+8), (9.75, s+12.1), (11, s+12.1), (11, s+14), (10.4, s+14.6), (6.4, s+14.6), (5.4, s+13), (3.52, s+13)]),
                     ring, 48)
    rod = K.revolve('wick', K.mm([(0, 6), (3.5, 6), (3.5, s+38), (3.2, s+38.4), (0, s+38.4)]), wick, 32)
    # Place the title over the front of each bottle. Use height on the film,
    # not the arc length down the back and up the front of the label stock.
    for loop, tex in zip(paper.data.loops, paper.data.uv_layers.active.data):
        h = paper.data.vertices[loop.vertex_index].co.z
        tex.uv = tex.uv.x+.045, (h-.009)/.016
    K.box_uv(rod, .015)
    return [glass, paper, fill, stop, rod, ridge('thread', MALE, DEEP, WIDE, PITCH, TURNS, 0., SHOULDER+FIRST, green, face=SHOULDER)]


@K.model
def mosquito_refill():
    """The full bottle. Stands on z = 0, its shoulder at z = 48.5 mm; the wick reaches 38.4 mm above it."""
    return _bottle(44)


@K.model
def spent_refill():
    return _bottle(9)


@K.model
def mosquito_refill_cap():
    """Cap with a ribbed skirt. z = 0 its lower edge, which lies on the shoulder of the bottle; inside the thread and a deep hole for the wick."""
    white = K.material('plotter_cap_white', (.953, .949, .946), .33)
    wall = FEMALE*1000
    n = 96
    ring = lambda r, z, d: [((r-d*max(0, cos(4*2*pi*k/n)-.35)/.65)/1000*cos(2*pi*k/n),
                             (r-d*max(0, cos(4*2*pi*k/n)-.35)/.65)/1000*sin(2*pi*k/n), z/1000) for k in range(n)]
    cone = K.loft('cap', [ring(14.6, 0., 0), ring(14.8, 12.8, 0), ring(14.3, 14, 0), ring(12.6, 14.6, .9),
                          ring(12.2, 17, 1.1), ring(10.9, 26, 1.1), ring(9.6, 38, 1.0), ring(9.2, 44, .8),
                          ring(8.6, 46.4, .5), ring(6.6, 48, 0)], white)
    K.cut(cone, K.revolve('hole', K.mm([(0, -1), (wall, -1), (wall, 15.2), (9.4, 16.2), (6.6, 30), (5.4, 43), (0, 43)]), white, 96))
    ribs = K.loft('ribs',
                  [[((14.9+.25*(k % 2))/1000*cos(2*pi*k/144), (14.9+.25*(k % 2))/1000*sin(2*pi*k/144), z/1000) for k in range(144)] for z in (.0, 12)],
                  white)
    K.cut(ribs, K.revolve('hole2', K.mm([(0, -1), (14.2, -1), (14.2, 14), (0, 14)]), white, 96))
    return [cone, ribs, ridge('thread', FEMALE, -DEEP, WIDE, PITCH, TURNS, 0., FIRST, white)]


@K.model
def mosquito_heater():
    """The plug-in heater. z = 0 is its open underside, the bottle's hole along z; the plug's blades point to +y, their tips at y = 56 mm, z = 20 +- 6.35 mm.
    Inside: the thread, over it an open room and the heating ring (8.2 wide for a wick of 7), then the hole in the top, through which one sees the wick."""
    white, steel, dark = _plastic(), K.material('plotter_blades', (.79, .76, .66), .22, .92), K.material('plotter_heat_ring', (.57, .56, .52), .44)
    wall = FEMALE*1000
    body = K.extrude('body', K.rounded_rect((-.027, -.027), (.027, .0245), .013, 7), 0, .040, white, .0040, 3)
    K.join(body, K.box('block1', (-.0165, .020, .0030), (.0165, .0330, .0365), white, .003, 2))
    K.join(body, K.box('block2', (-.0130, .028, .0045), (.0130, FRONT, .0355), white, .0015, 2))
    K.cut(body, K.revolve('hole',
                          K.mm([(0, -2), (wall+.7, -2), (wall+.7, 0), (wall, .7), (wall, 15.6), (wall, 21), (9, 21), (9, 35), (4.2, 35), (4.2, 42), (0, 42)]),
                          white, 96))
    for k in range(4):
        a = pi/4+k*pi/2
        K.cut(body, K.move(K.revolve('foot', K.mm([(0, -1), (2.2, -1), (2.2, 1.2), (0, 1.2)]), white, 16), (.0225*cos(a), .0215*sin(a)-.001, 0)))
    K.cut(body, K.group('rays', [K.move(K.box('ray', (.0085, -.00035, .0394), (.0130, .00035, .0410), white), rot=(0, 0, 10*k)) for k in range(36)]))
    ring = K.revolve('heat', K.mm([(4.1, 22), (8.95, 22), (8.95, 34.9), (4.1, 34.9)]), dark, 48)
    end = lambda y, w, t, z: [(-w, y, z-t), (w, y, z-t), (w, y, z+t), (-w, y, z+t)]
    blades = [K.loft(f'blade{s}', [end(FRONT-.004, .00315, .00075, .020+s*BLADE),
                                   end(FRONT+.0140, .00315, .00075, .020+s*BLADE),
                                   end(FRONT+.0155, .0026, .00045, .020+s*BLADE),
                                   end(FRONT+.016, .0021, .00030, .020+s*BLADE)], steel) for s in (-1, 1)]
    # Slotted air outlets on top. The side faces are gripped, so there
    # only the finish changes. The extra raised flutes stop on the corners.
    K.paint(body, K.material('plotter_vent', (.69, .68, .65), .58),
            lambda p, n: .0393 < p.z < .03999 and .008 < p.xy.length < .014)
    K.paint(body, K.material('plotter_chimney', (.59, .56, .54), .46),
            lambda p, n: p.z > .0349 and p.xy.length < .0043 and abs(n.z) < .1)
    K.paint(body, K.material('plotter_side', rough=.34, image=art.side()),
            lambda p, n: abs(n.x) > .89 and abs(p.x) > .022 and p.y < .021 and abs(n.z) < .12)
    K.fit_uv(body, (-.028, 0), (.026, .04), axes=(1, 2))
    thread = ridge('thread', FEMALE, -DEEP, WIDE, PITCH, TURNS, SIGMA, FIRST, white)
    _round_lid(body)
    return [body, ring, *blades, thread] + _flutes() + _screws()


def _round_lid(body):
    """Refine only the exposed 4 mm roll at the top of the heater.

    Split the chords of the three 30 degree steps, including the diagonals
    of each band. Keep the original corners. The true arc rises 0.136 mm
    at mid-chord, so stop short of it. Leave the plug junction, vents,
    flats and underside entirely alone.
    """
    import bmesh
    from mathutils import Vector

    K.finish(body)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    levels = (.036, .038, .036+.002*sqrt(3), .040)

    def level(p):
        if p.y < .0242 and (p.y < -.022 or abs(p.x) > .016):
            return next((k for k, z in enumerate(levels) if abs(p.z-z) < 1e-7), None)

    moves = {}
    for e in bm.edges:
        a, b = (v.co for v in e.verts)
        i, j = level(a), level(b)
        if i is None or j is None or abs(i-j) != 1:
            continue
        mid = (a+b)*.5
        # Horizontal normal of the rounded rectangle, measured from
        # its nearest corner centre or the straight line between them.
        x = max(-.014, min(.014, mid.x))
        y = max(-.014, min(.0115, mid.y))
        normal = Vector((mid.x-x, mid.y-y, 0)).normalized()
        angle = (min(i, j)+.5)*pi/6
        direction = normal*cos(angle) + Vector((0, 0, sin(angle)))
        moves[e] = mid + .000095*direction

    # Split on the original triangulation so no old edge changes sides.
    vertices = {}
    for e, point in moves.items():
        _, v = bmesh.utils.edge_split(e, e.verts[0], .5)
        vertices[v] = point
    for face in list(bm.faces):
        new = [v for v in face.verts if v in vertices]
        if len(new) == 2:
            bmesh.utils.face_split(face, *new)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    for v, point in vertices.items():
        v.co = point
    bm.to_mesh(body.data)
    bm.free()


def _flutes():
    """Moulded ribs and the arched joint of the front and lower covers.

    Their ends wrap around the front radii only as far as y = -19 mm.
    The pads hold the flats at x = +/-27 mm, across y = +/-11 mm.
    """
    def surface(t):
        # Arc length in mm from the centre along the 13 mm corner.
        a = max(0, abs(t)-14)/13 * (-1 if t < 0 else 1)
        return max(-14, min(14, t))+13*sin(a), -14-13*cos(a), a

    white = _plastic()
    ribs = []
    for i in range(32):
        t = (i-15.5)*1.8
        x, y, a = surface(t)
        bottom = 18.65 + sqrt(max(0, 7**2-t*t))
        rib = K.box('rib', (-.00045, -.00064, bottom/1000), (.00045, .00014, .03565), white, .00036, 2)
        ribs.append(K.move(rib, (x/1000, y/1000, 0), (0, 0, a*180/pi)))
    arch = []
    for i in range(-58, 59):
        t = i*.5
        x, y, a = surface(t)
        arch.append(((x+.19*sin(a))/1000, (y-.19*cos(a))/1000, (18+sqrt(max(0, 7**2-t*t)))/1000))
    trim = K.sweep('trim', arch, K.circle(.0004, 8), white, (0, 1, 0))
    rim = K.revolve('rim', K.mm([(5.63, 0), (6.8, 0), (6.8, .67), (6.62, .94), (6.25, 1.1), (5.63, 1.1)]), white, 48)
    knob = K.revolve('knob', K.mm([(0, 0), (5.38, 0), (5.38, 1.6), (5.25, 1.93), (4.95, 2.07), (0, 2.16)]),
                     K.material('plotter_button', (.917, .916, .919), .39), 48)
    for ob in (knob, rim):
        K.move(ob, (0, -.0269, .018), (90, 0, 0))
    return [K.group('band', ribs), trim, rim, knob]


def _screws():
    steel = K.material('plotter_zinc', (.56, .55, .51), .36, .78)
    screw = K.revolve('head', K.mm([(0, 0), (1.8, 0), (1.8, .56), (1.55, .78), (0, .86)]), steel, 16)
    for a in (0, 90):
        K.cut(screw, K.move(K.box('drive', (-.0011, -.00023, .00039), (.0011, .00023, .001), steel), rot=(0, 0, a)))
    heads = []
    for k in range(4):
        a = pi/4+k*pi/2
        ob = screw.copy()
        ob.data = screw.data.copy()
        heads.append(K.move(ob, (.0225*cos(a), .0215*sin(a)-.001, .00121), (180, 0, 11+23*k)))
    return [K.group('screws', heads)]


@K.model
def mosquito_strip():
    """Power strip that hangs. x to the right, z up, y = 0 its back, the front at y = -30 mm; a tab with a hole over its upper end. Eight outlets in two columns, each with two flat slots 12.7 mm apart (earth between them) and two slanted ones.
    Behind the front plate, 3 mm thick, lies an open room for the contacts (springs in the scene, in the two lowest outlets)."""
    white, red, grey = _plastic(), K.material('plotter_led', (.95, .10, .10), .4, emit=1.), K.material('plotter_strip_grey', (.74, .74, .74), .5)
    bronze = K.material('plotter_bronze', (.63, .43, .24), .4, .8)
    shell = K.extrude('shell', K.rounded_rect((-.034, 0), (.034, .200), .008, 6), -DEPTH, 0, white, .0025, 2, axes='xzy')
    holes, feet = [], []
    for zi, z in enumerate(ROWS):
        for s in (-1, 1):
            c = s*COLUMN
            for k in (-1, 0, 1):
                holes.append(K.box('slot', (c-.00345, -DEPTH-.002, z+k*BLADE-.00105), (c+.00345, -DEPTH+.0035, z+k*BLADE+.00105), white))
            holes.append(K.box('room', (c-.0042, -DEPTH+.003, z-.0112), (c+.0042, -DEPTH+.0250, z+.0112), white))
            for k in (-1, 1):
                holes.append(K.move(K.box('slant', (-.0034, -DEPTH-.002, -.00105), (.0034, -DEPTH+.012, .00105), white),
                                    (s*.0235, 0, z+k*.0055), (0, -s*k*32, 0)))
                if zi == 0:
                    feet.append(K.box('foot', (c-.0036, -.0075, z+k*BLADE-.0030), (c+.0036, -.0049, z+k*BLADE+.0030), bronze))
    for h in holes:
        K.cut(shell, h)
    K.paint(shell, K.material('plotter_recess', (.32, .30, .28), .7),
            lambda p, n: abs(p.x) < .0275 and .037 < p.z < .177 and -.02999 < p.y < -.003)
    K.paint(shell, K.material('plotter_socket_face', rough=.32, image=art.strip()), lambda p, n: n.y < -.9999 and p.y < -.02999)
    K.fit_uv(shell, (-.034, 0), (.034, .2), axes=(0, 2))
    button = K.extrude('switch', K.rounded_rect((-.0082, .0147), (.0082, .0263), .0035, 5),
                       -.0318, -.0297, white, .00065, 3, axes='xzy')
    rim = K.extrude('switch_frame', K.rounded_rect((-.0104, .0125), (.0104, .0285), .0055, 6),
                    -.0308, -.0296, white, .00055, 2, axes='xzy')
    gap = K.material('plotter_switch_gap', (.35, .32, .32), .5)
    K.cut(rim, K.extrude('window', K.rounded_rect((-.00865, .01425), (.00865, .02675), .004, 5),
                         -.033, -.029, gap, axes='xzy'))
    spot = K.material('plotter_ruby', (.47, .023, .052), .16)
    lens = K.revolve('pilot', K.mm([(0, 0), (1.62, 0), (1.62, .35), (1.39, .59), (1, .69), (0, .74)]), spot, 28)
    K.move(lens, (-.0185, -.02991, .0205), (90, 0, 0))
    led = K.box('led', (-.002, -DEPTH-.0005, .184), (.002, -DEPTH+.001, .186), red, .00039, 3)
    tab = K.extrude('tab', K.rounded_rect((-.012, .194), (.012, .222), .009, 6), -.0050, -.0012, grey, axes='xzy')
    K.cut(tab, K.move(K.revolve('eye', K.mm([(0, -9), (4.5, -9), (4.5, 9), (0, 9)]), grey, 24), (0, 0, .211), (90, 0, 0)))
    sleeve = [(0, -8), (3.6, -8)]
    for k in range(4):
        r = 3.88+.39*k
        z = -8+2*k
        sleeve.extend([(r, z+.23), (r, z+1.43), (r-.36, z+1.53), (r-.36, z+1.99)])
    sleeve += [(5.6, .1), (0, .1)]
    boot = K.move(K.revolve('strain_relief', K.mm(sleeve), grey, 24), (0, -.012, 0))
    # Light pipe through the top of the faceplate, and the silver switch bezel.
    border = K.material('plotter_trim', (.77, .75, .72), .24, .55)
    K.paint(rim, border, lambda p, n: n.y < -.6)
    pilot = K.box('light_pipe', (-.004, -.03031, .1829), (.004, -.0298, .1871),
                  K.material('plotter_frost', (.79, .776, .776), .28, clear=.72), .00022, 2)
    return [shell, button, led, tab, K.group('feet', feet), rim, lens, boot, pilot]


@K.model
def hook_wall(z=.27, size=(1.3, 1.25), low=-.05):
    """White wall with a peg for the strip. y = 0 its face, the peg at x = 0 and the height z, its end bent up."""
    paint, steel = K.material('plotter_wall', rough=.89, image=art.plaster()), K.material('plotter_peg', (.70, .70, .72), .3, .8)
    peg = K.sweep('peg', [(0, .004, z), (0, -.010, z), (0, -.0135, z+.0012), (0, -.0150, z+.0045), (0, -.0150, z+.0090)],
                  K.circle(.0022, 12), steel, up=(1, 0, 0))
    plate = K.move(K.revolve('plate', K.mm([(0, -1), (13, -1), (13, .9), (0, .9)]), K.material('plotter_plate', (.10, .50, .66), .4), 32),
                   (0, 0, z), (90, 0, 0))
    wall = K.box('wall', (-size[0]/2, .0, low), (size[0]/2, .06, low+size[1]), paint)
    K.fit_uv(wall, (-size[0]/2, low), (size[0]/2, low+size[1]), axes=(0, 2))
    pad = K.extrude('adhesive', K.rounded_rect((-.034, z-.01), (.034, z+.0665), .012),
                    -.00055, .0001, K.material('plotter_fish', rough=.29, image=art.hook()), .00025, 2, axes='xzy')
    K.fit_uv(pad, (-.034, z-.01), (.034, z+.0665), axes=(0, 2))
    return [wall, plate, peg, pad]


@K.model
def heater_desk(size=(1.25, .52), top=.025, height=.74):
    """Pale laminated bench on square tubing. z = 0 its top, y = 0 its far edge."""
    wood = K.material('heater_desk', rough=.43, image=art.wood())
    steel = K.material('plotter_square_tube', (.20, .225, .24), .51, .16)
    feet = K.material('plotter_caps', (.09, .1, .11), .55)
    x, y = size[0]/2, size[1]
    board = K.slab('top', (-x, -y, -top), (x, 0, 0), wood, 1.)
    for d in board.data.uv_layers.active.data:
        d.uv = d.uv[0]/size[0]+.5, d.uv[1]/y+1
    parts = [board]
    for i, (a, b) in enumerate(((-x+.03, -y+.03), (x-.08, -y+.03), (-x+.03, -.09), (x-.08, -.09))):
        parts += [K.box(f'leg_{i}', (a, b, -height+.012), (a+.05, b+.05, -top), steel, .003, 2),
                  K.box(f'foot_{i}', (a-.001, b-.001, -height), (a+.051, b+.051, -height+.013), feet, .003, 2)]
    for i, b in enumerate((-.07, -y+.043)):
        parts.append(K.box(f'apron_{i}', (-x+.08, b, -.081), (x-.08, b+.024, -top), steel, .002, 2))
    return parts


@K.model
def plug_room():
    """Unitree bench room. Floor at local z=0, work surface 74 cm above."""
    paint = K.material('plotter_lab', (.83, .853, .879), .82)
    vinyl = K.material('plotter_floor', (.32, .36, .39), .31)
    parts = [K.box('floor', (-3, -3, -.1), (3, 3, 0), vinyl),
             K.box('ceiling', (-3, -3, 2.68), (3, 3, 2.79), paint),
             K.box('rear', (-3, 2.9, 0), (3, 3, 2.68), paint),
             K.box('front', (-3, -3, 0), (3, -2.9, 2.68), paint),
             K.box('left', (-3, -2.9, 0), (-2.9, 2.9, 2.68), paint),
             K.box('right', (2.9, -2.9, 0), (3, 2.9, 2.68), paint),
             K.box('partition_base', (-.6, .22, 0), (.7, .28, .69), paint)]
    frame = K.material('plotter_light_frame', (.81, .82, .84), .33, .16)
    for i, (x, y, w, h, rgb, power) in enumerate([
            (-.65, -.88, .51, .17, (.903, .966, 1.), 17.),
            (.94, -.42, .165, .5, (.982, .986, 1.), 12.5),
            (-1.65, .51, .18, .51, (.89, .945, 1.), 14.)]):
        lens = K.material(f'plotter_led_panel_{i}', rgb, .45, emit=power)
        parts.append(K.box(f'light_{i}', (x-w, y-h, 2.38), (x+w, y+h, 2.401), lens, .004, 2))
        parts.append(K.box(f'tray_{i}', (x-w-.02, y-h-.02, 2.40), (x+w+.02, y+h+.02, 2.46), frame, .008, 2))
        for k in (-1, 1):
            parts.append(K.box(f'drop_{i}_{k}', (x+w*k*.7, y+h*k*.7, 2.45), (x+w*k*.7+.009, y+h*k*.7+.009, 2.68), frame))
    return parts + _workstation()


def _workstation():
    """The auxiliary table and notebook seen from the right wrist at 48 s."""
    white = K.material('plotter_laminate', (.86, .86, .85), .38)
    frame = K.material('plotter_frame', (.23, .245, .255), .32, .45)
    metal = K.material('plotter_notebook', (.34, .365, .416), .32, .63)
    black = K.material('plotter_bezel', (.08, .085, .09), .46)
    glass = K.material('plotter_panel', (.17, .187, .225), .13, .15)
    parts = [K.box('side_bench', (-1.55, -.283, .691), (-.99, .148, .718), white, .009, 3)]
    for x in (-1.52, -1.05):
        for y in (-.25, .095):
            parts.append(K.box('post', (x, y, 0), (x+.034, y+.034, .691), frame, .003, 2))
    keys = K.box('keys', (-1.465, -.049, .7299), (-1.175, .057, .731),
                 K.material('plotter_keys', rough=.58, image=art.keyboard()))
    K.fit_uv(keys, (-1.465, -.049), (-1.175, .057))
    parts += [keys, K.box('case', (-1.485, -.146, .718), (-1.155, .072, .73), metal, .005, 2),
              K.box('pad', (-1.373, -.138, .7298), (-1.267, -.066, .731), frame, .0005, 2)]
    for name, inset, y, mat in [('bezel', 0, 0, black), ('screen', .009, -.001, glass)]:
        screen = K.box(name, (-.165+inset, y, inset), (.165-inset, y+.007, .212-inset), mat, .002, 2)
        parts.append(K.move(screen, (-1.32, .062, .727), (-13, 0, 0)))
    parts.append(K.box('mouse', (-1.112, -.146, .718), (-1.049, -.034, .755), black, .018, 4))
    cord = K.smooth([(-1.08, -.034, .731), (-1.067, .042, .722), (-1.086, .060, .721),
                     (-1.113, .030, .721), (-1.122, -.017, .722), (-1.156, -.012, .725)], 5)
    parts.append(K.sweep('usb', cord, K.circle(.0015, 8), black, (0, 0, 1)))
    return parts
