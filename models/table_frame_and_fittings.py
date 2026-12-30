"""Things (rough versions)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import model

# side table (IKEA Gladom): the frame's middle is the origin, on the ground. Two bars cross at the top, two at the bottom, four legs at their ends stick out above them.
TUBE, LEG, BAR, TOP, HOLE, STUD = .008, .2145, .487, .517, .1915, .173        # radius of all tubes; legs' axis from the middle; height of the upper bars' axis; top of the legs; screw holes; studs
ROD, WIDE, FLAT = .0036, .0060, .0024                    # the ring's rod (radius); half width and half thickness of its two flat places


@model
def side_table_frame():
    """White steel frame of a round side table: the bar along x has a screw hole near both ends, both bars have a clear stud there on which the tray will rest."""
    white, dark, clear = K.material('fittings_white', (.90, .90, .89), .38), K.material('fittings_hole', (.03, .03, .03), .8), K.material('fittings_stud', (.78, .80, .80), .3)
    whole = None
    ends = np.r_[np.linspace(-LEG, -.150, 14), np.linspace(-.135, .135, 13), np.linspace(.150, LEG, 14)]
    for k in (0, 1):
        turn = (0, 0, 90*k)
        for z in (BAR, .012):
            b = K.move(K.sweep('bar', [(x, 0, z) for x in (ends if z > .1 else np.linspace(-LEG, LEG, 12))], K.circle(TUBE, 20), white, (0, 0, 1)), rot=turn)
            whole = b if whole is None else K.join(whole, b)
    for k in range(4):
        a = pi/2*k
        zs = [0, .0015, *np.linspace(.06, .42, 7), *np.linspace(.465, TOP-.0015, 10), TOP]
        prof = [(0, 0)]+[(TUBE-(.0015 if z in (0, TOP) else 0), z) for z in zs]+[(0, TOP)]
        K.join(whole, K.move(K.revolve('leg', prof, white, 20), (LEG*cos(a), LEG*sin(a), 0)))
    for x in (-HOLE, 0, HOLE):
        K.cut(whole, K.move(K.revolve('h', [(0, 0), (.0026, 0), (.0026, .02), (0, .02)], dark, 16), (x, 0, BAR+.001)))
    parts = [whole]
    for k in range(4):
        a = pi/2*k
        s = K.revolve(f'stud_{k}', [(0, -.002), (.004, -.002), (.004, .0015), (.0031, .0027), (.0015, .0032), (0, .0033)], clear, 16)
        parts.append(K.move(s, (STUD*cos(a), STUD*sin(a), BAR+TUBE)))
    K.join(parts[0], K.group('studs', parts[1:]))
    return [parts[0]]


@model
def white_ring():
    """White steel ring of round rod, 38 cm, with two flat places opposite each other (+x, -x), each with a screw hole. Origin in its middle, flat in the xy plane."""
    white, dark = K.material('fittings_white', (.90, .90, .89), .38), K.material('fittings_hole', (.03, .03, .03), .8)
    n, loops = 240, []
    for i in range(n+1):
        a = 2*pi*i/n
        far = HOLE*min(abs((a+pi/2) % pi-pi/2), 9)
        u = 1-min(1, max(0, (far-.0055)/.009))
        u = u*u*(3-2*u)
        w, h = ROD+(WIDE-ROD)*u, ROD+(FLAT-ROD)*u
        p = 2+3*u                                        # rounder rod, flatter plate
        loops.append([((HOLE+w*np.sign(cos(q))*abs(cos(q))**(2/p))*cos(a), (HOLE+w*np.sign(cos(q))*abs(cos(q))**(2/p))*sin(a), h*np.sign(sin(q))*abs(sin(q))**(2/p)) for q in (2*pi*(k+.5)/12 for k in range(12))])
    import bmesh
    bm = bmesh.new()
    rings = [[bm.verts.new(p) for p in l] for l in loops[:-1]]
    for i in range(n):
        A, B = rings[i], rings[(i+1) % n]
        for k in range(12):
            j = (k+1) % 12
            bm.faces.new((A[k], A[j], B[j], B[k]))
    ring = K._object('ring', bm, white)
    for x in (-HOLE, HOLE):
        K.cut(ring, K.move(K.revolve('h', [(0, -.01), (.0031, -.01), (.0031, .01), (0, .01)], dark, 16), (x, 0, 0)))
    return [ring]


@model
def table_tray(radius=.2225, high=.021):
    """White round tray of thin steel with a low rolled rim, lying upright. Origin under its middle."""
    white = K.material('table_tray', (.86, .87, .86), .42)
    return [K.revolve('tray', [(0, 0), (radius-.012, 0), (radius-.004, .003), (radius, high-.002), (radius-.0005, high), (radius-.0025, high), (radius-.0065, .0055), (radius-.014, .0022), (0, .0022)], white, 96)]


@model
def table_round(radius=.55, high=.74):
    """Round pale grey table on one foot. Origin in the middle of its top."""
    top, leg = K.material('fittings_top', (.70, .71, .70), .45), K.material('fittings_foot', (.25, .25, .26), .5)
    parts = [K.revolve('top', [(0, -.025), (radius-.004, -.025), (radius, -.021), (radius, -.004), (radius-.004, 0), (.4, 0), (.3, 0), (.2, 0), (.1, 0), (0, 0)], top, 96)]
    parts.append(K.revolve('post', [(0, -high+.01), (.24, -high+.01), (.24, -high+.022), (.05, -high+.05), (.04, -.026), (0, -.026)], leg, 40))
    return parts


@model
def round_table_room(high=.74, half=2.2, wall=((.42, .39, .37), (.80, .79, .76)), floor=(.34, .35, .37)):
    """Plain floor and four plain walls, one of them darker. Origin where the table's top is, over the middle of the floor."""
    f = K.material('fittings_floor', floor, .7)
    a, b = K.material('fittings_wall_a', wall[0], .8), K.material('fittings_wall_b', wall[1], .8)
    t, z0, z1 = .05, -high, 2.5-high
    from models.lab_tableware import cut_up
    from models.room import lamps
    parts = [K.box('floor', (-half, -half, z0-.05), (half, half, z0), f), K.box('wall_y1', (-half, half, z0), (half, half+t, z1), a), K.box('wall_y0', (-half, -half-t, z0), (half, -half, z1), b),
             K.box('wall_x1', (half, -half, z0), (half+t, half, z1), b), K.box('wall_x0', (-half-t, -half, z0), (-half, half, z1), b), K.box('ceiling', (-half-t, -half-t, z1), (half+t, half+t, z1+t), b)]
    return cut_up(parts)+lamps([(.9, -1.0), (.9, 1.0), (-.9, 1.), (-.9, -1.)], z1)


# rail with S hooks under a wall shelf (HD-EPIC P01): the rail's axis is y = 0, z = 0 of all these models; +y is the wall, the lower loops of the hooks open to the front (-y)
RAIL, WIRE, LOOP, LOW, TIP = .0085, .0014, .0088, .0400, .0020     # radius of rail and of the hooks' wire, of the lower loop (wire's middle), depth of that loop's middle below the rail, end of the wire above it


def _s_hook(name, mat, sides=10):
    up = RAIL+WIRE+.0003
    pts = [(up*cos(radians(a)), up*sin(radians(a))) for a in range(-20, 181, 10)]                       # from behind over the rail to the front
    pts += [(-up, -.004), (-up*.92, -.010), (-.0040, -.0185), (.0040, -.0240), (LOOP*.94, -LOW+.0085), (LOOP, -LOW+.003)]
    pts += [(LOOP*cos(radians(a)), -LOW+LOOP*sin(radians(a))) for a in range(0, -181, -12)]+[(-LOOP, -LOW+TIP)]
    fine, last = [], None
    for q in K.smooth([(0, y, z) for y, z in pts], 4):
        if last is None or (q-last).length > .0021:
            fine.append(q); last = q
    fine[-1] = K.Vector((0, -LOOP, -LOW+TIP))
    return K.sweep(name, fine, K.circle(WIRE, sides), mat, (1, 0, 0))


@model
def s_hook():
    """Black S hook of 2.8 mm wire, 6 cm, as it hangs on the rail."""
    return [_s_hook('hook', K.material('fittings_black', (.035, .035, .038), .35))]


@model
def oven_gloves():
    """A pair of red oven gloves on their S hook, in one piece and stiff. Origin where the hook meets the rail."""
    red, white, black = K.material('fittings_red', (.72, .03, .10), .85), K.material('fittings_lining', (.85, .82, .80), .9), K.material('fittings_black', (.035, .035, .038), .35)
    parts = [_s_hook('hook', black, 8)]
    parts.append(K.sweep('strap', [(0, 0, z) for z in (-LOW-LOOP-.004, -LOW-.020, -LOW-.030, -LOW-.044)], K.rounded_rect((-.004, -.0035), (.004, .0035), .0015, 2), red, (1, 0, 0)))
    parts.append(K.move(K.revolve('eye', [(LOOP*0+.0036, -.004), (.0066, -.004), (.0066, .004), (.0036, .004)], red, 20), (0, 0, -LOW-LOOP+.0016), (0, 0, 0)) if False else K.box('eye', (-.004, -.0035, -LOW-LOOP-.012), (.004, .0035, -LOW-LOOP+.0002), red))
    for i, (x, y) in enumerate(((-.014, .008), (.006, -.010))):
        loops = []
        for z, w, t in ((-.078, .026, .007), (-.082, .029, .010), (-.12, .029, .012), (-.18, .030, .012), (-.24, .031, .012), (-.30, .030, .012), (-.345, .027, .010), (-.362, .018, .005)):
            loops.append([(x+p, y+q, z) for p, q in K.rounded_rect((-w, -t), (w, t), min(w, t)*.95, 4)])
        parts.append(K.loft(f'glove_{i}', loops[::-1], red))
    whole = parts[0]
    for p in parts[1:]:
        K.join(whole, p)
    K.paint(whole, white, lambda c, n: n.z > .8 and c.z < -.07 and c.y < 0)
    return [whole]


@model
def grater():
    """Hand grater with a soft grey handle and a clear-grey guard over its blade. Origin in the middle of the hole at the handle's end, z along it to that end, the blade's side is -y."""
    grey, black, guard, label, yellow, steel = (K.material('fittings_grip', (.21, .23, .23), .7), K.material('fittings_black_shine', (.03, .03, .035), .2), K.material('fittings_guard', (.40, .41, .42), .25), K.material('fittings_label', (.86, .85, .80), .5),
                                                K.material('fittings_label_y', (.84, .66, .30), .5), K.material('fittings_steel', (.68, .68, .69), .25, .9))
    rows = [(.0130, .0060, .0030), (.0122, .0105, .0046), (.0095, .0138, .0056), (.0050, .0158, .0060), (0, .0166, .0061), (-.006, .0170, .0062), (-.012, .0170, .0066), (-.018, .0170, .0074)]
    rows += [(-.018-.005*k, .0170-.0012*sin(pi*k/19), .0074+.0016*sin(pi*k/19)) for k in range(1, 20)]
    rows += [(-.118, .0165, .0070), (-.124, .0150, .0065), (-.140, .0150, .0060), (-.150, .0200, .0050), (-.156, .0260, .0045)]
    loops = [[((w*abs(cos(a))**.8*np.sign(cos(a))), (t*abs(sin(a))**.8*np.sign(sin(a))), z) for a in (2*pi*(k+.5)/24 for k in range(24))] for z, w, t in rows]
    handle = K.loft('handle', loops[::-1], black)
    K.paint(handle, grey, lambda c, n: -.112 < c.z < -.016)
    slot = [(.005*cos(radians(a)), .0035+.005*sin(radians(a))) for a in range(0, 181, 18)]+[(.005*cos(radians(a)), -.0035+.005*sin(radians(a))) for a in range(180, 361, 18)]
    K.cut(handle, K.extrude('slot', slot, -.02, .02, black, axes='xzy'))
    plate = K.box('plate', (-.0390, -.0070, -.3150), (.0390, .0070, -.1520), guard, .003, 2)
    rim = K.box('rim', (-.0370, -.0080, -.1720), (.0370, .0080, -.1560), steel, .002, 2)
    body = K.join(K.join(handle, plate), rim)
    K.paint(body, label, lambda c, n: n.y < -.9 and -.265 < c.z < -.175)
    return [body, K.box('label', (-.034, -.0076, -.262), (.034, -.0069, -.176), label), K.box('name', (-.026, -.0079, -.200), (.026, -.0070, -.184), black, .0004, 1), K.box('cheese', (-.034, -.0078, -.244), (.034, -.0070, -.212), yellow)]


@model
def shelf_rail(x0=-.355, x1=.115, wall=.150, low=-.50):
    """What stays: wooden shelf on black brackets with the rail below, tiled wall, wooden counter, white boiler to the right. Origin on the rail's axis."""
    from models.lab_tableware import cut_up
    black, wood, tile, grout, plaster, white = (K.material('fittings_iron', (.04, .04, .042), .5), K.material('fittings_board', (.66, .38, .20), .5), K.material('fittings_tile', (.80, .76, .73), .25), K.material('fittings_grout', (.30, .28, .27), .8),
                                                K.material('fittings_plaster', (.66, .60, .57), .85), K.material('fittings_boiler', (.80, .82, .81), .35))
    n = round((x1-x0)/.005)
    parts = [K.sweep('rail', [(x0+(x1-x0)*k/n, 0, 0) for k in range(n+1)], K.circle(RAIL, 24), black, (0, 0, 1))]
    for i, x in enumerate((x0, x1-.014)):
        parts.append(K.move(K.revolve(f'cap_{i}', [(0, 0), (.0115, 0), (.0115, .014), (0, .014)], black, 20), (x-.0001 if i == 0 else x+.0001, 0, 0), (0, 90, 0)))
    for i, x in enumerate((x0+.030, x1-.055)):
        parts += [K.box(f'drop_{i}', (x, -.004, RAIL*.8), (x+.025, .004, .072), black), K.box(f'arm_{i}', (x, -.004, .0721), (x+.025, wall-.0005, .0781), black)]
    parts.append(K.box('board', (x0-.03, -.022, .0785), (x1+.02, wall-.0005, .1005), wood, .002, 1))
    for i, (x, r, h, m) in enumerate(((-.30, .040, .27, (.72, .56, .12)), (-.20, .032, .25, (.07, .05, .03)), (-.13, .026, .17, (.78, .62, .10)), (-.05, .034, .27, (.20, .13, .05)), (.05, .032, .24, (.07, .05, .04)))):
        parts.append(K.move(K.revolve(f'bottle_{i}', [(0, 0), (r, 0), (r, h*.62), (r*.45, h*.78), (r*.42, h), (0, h)], K.material(f'fittings_oil_{i}', m, .15), 24), (x, .045, .1008)))
    parts.append(K.box('wall', (-1.4, wall+.006, low-.90), (1.0, wall+.10, 1.0), plaster))
    parts.append(K.box('grout', (-.75, wall+.001, low+.001), (.80, wall+.0055, -.045), grout))
    w, h, g = .200, .098, .003
    z, row = low+.004, 0
    while z+h < -.040:
        x = -.75-(row % 2)*w/2
        while x < .80:
            a, b = max(x, -.75), min(x+w-g, .80)
            if b-a > .01:
                parts.append(K.box(f't_{row}_{x:.2f}', (a, wall-.001, z), (b, wall+.0008, z+h-g), tile))
            x += w
        z, row = z+h, row+1
    parts.append(K.box('counter', (-1.0, wall-.62, low-.040), (.80, wall-.0015, low), wood, .003, 1))
    parts.append(K.box('cabinet', (-1.0, wall-.58, low-.90), (.80, wall-.0015, low-.0405), black))
    parts.append(K.box('boiler', (.190, wall-.300, -.330), (.600, wall-.0015, .40), white, .012, 3))
    return cut_up(parts)


# desk calendar with twin-loop wire: the origin of all its parts is on the table under its ridge, x along the wire, the front is -y
PAGE, PITCH, LOOPS, PUNCH, EDGE = (.210, .148), .0254/3, 23, .004, .003      # a page; wire 3:1; pairs of wires; square holes; paper between hole and the page's upper edge
LEAN, PANEL, WALL, RING, THIN, TWIN = 13.5, .167, .002, .0068, .00045, .0012  # degrees of each board from upright, its length, its thickness; loop's radius to the wire's middle, wire's radius, half the way between the two wires of a pair
HIGH = PANEL*cos(radians(LEAN))
RINGS = (0., HIGH+.0017)                                 # middle of the loops, y and z
PILE = .0010                                             # the pages behind the free ones, five of .2 mm


@model
def calendar_stand():
    """The calendar without its three free pages: red card stand, wire, the block of the pages below in front, the pages already turned behind."""
    red, wire, paper = K.material('fittings_card', (.62, .02, .05), .55), K.material('fittings_wire', (.80, .80, .82), .3, .8), K.material('fittings_page', (.84, .85, .83), .6)
    s, k, x = sin(radians(LEAN)), cos(radians(LEAN)), .1065
    def slab(name, off, thick, u0, u1, wide, mat, side):        # off: its inner side, from the outer side of the board
        q = [(-WALL/k-o*k-u*s, HIGH+o*s-u*k) for o, u in ((off, u0), (off, u1), (off+thick, u1), (off+thick, u0))]
        return K.extrude(name, [(y*side, z) for y, z in q][::-side], -wide, wide, mat, axes='yzx')
    parts = [slab('front', -WALL, WALL, 0, PANEL-.0032, x, red, 1), slab('back', -WALL, WALL, 0, PANEL-.0032, x, red, -1)]
    half = WALL/k+PANEL*s
    parts.append(K.box('foot', (-x, -half, 0), (x, half, WALL), red))
    low = EDGE+PAGE[1]
    parts += [slab('pile', .0001, PILE-.0002, .0015, low-.0005, PAGE[0]/2, paper, 1), slab('turned', .0001, .0012, .0015, low-.0005, PAGE[0]/2, paper, -1)]
    for i in range(LOOPS):
        for j in (-1, 1):
            c = (i-(LOOPS-1)/2)*PITCH+j*TWIN
            prof = [(RING+THIN*cos(2*pi*(m+.5)/6), THIN*sin(2*pi*(m+.5)/6)) for m in range(6)]
            t = K.revolve(f'loop_{i}_{j}', prof, wire, 28)
            parts.append(K.move(t, (c, *RINGS), (0, 90, 0)))
    return parts


@model
def small_carton(size=(.10, .07, .03), rgb=(.1, .2, .5), top=(.8, .5, .4)):
    """A small closed carton, a second colour on its upper side. Origin in the middle of its bottom."""
    x, y, z = size
    b = K.box('carton', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('fittings_carton_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .5), .0008, 1)
    K.paint(b, K.material('fittings_carton_top_'+'_'.join(f'{100*c:.0f}' for c in top), top, .5), lambda c, n: n.z > .9)
    return [b]


@model
def pink_cloth_table(x=.75, y=.40, high=.74):
    """Table with a pink cloth lying on it. Origin in the middle of its top."""
    pink = K.material('fittings_pink', (.72, .52, .53), .95)
    from models.lab_tableware import cut_up
    return cut_up([K.box('top', (-x, -y, -.03), (x, y, 0), pink, .004, 2), K.box('front', (-x, -y, -.32), (x, -y+.004, -.0305), pink), K.box('legs', (-x+.05, -y+.05, -high+.001), (x-.05, y-.05, -.0305), K.material('fittings_under', (.10, .10, .11), .7))])


@model
def yellow_ball(r=.0335):
    """Tennis ball. Origin at its lowest point."""
    return [K.revolve('ball', [(0, 0), *[(r*sin(pi*i/24), r-r*cos(pi*i/24)) for i in range(1, 24)], (0, 2*r)], K.material('fittings_ball', (.62, .80, .06), .95), 40)]


# bicycle hub with nine splines (Shimano HG) and its small sprocket. Built with the axle along z, out of the wheel; z = 0 is the front of the spacer on which the sprocket comes to lie. The wide groove points along +x.
RIDGE, ROOT, SLIM, BROAD, BODY, PLAY = .0173, .0155, 8., 13., .0110, .00015     # radii of ridges and grooves; half widths of the eight equal grooves and of the wide one (degrees); how far the body sticks out; room on every side
SPROCKET, TEETH13 = .0018, .0282                         # thickness; radius over the teeth


def _splines(out=0., tip=0., side=0.):
    """Outline (counter-clockwise) of the splined body, larger by `out` on ridges, `tip` in the grooves; its ridges narrower by `side` metres on each flank."""
    p = []
    for k in range(9):
        half, nxt = (BROAD if k == 0 else SLIM), (BROAD if k == 8 else SLIM)
        d = np.degrees(side/.0164)
        a = 40*k
        p += [((ROOT+tip), a-half-d+(2*half+2*d)*j/4) for j in range(5)]
        lo, hi = a+half+d, a+40-nxt-d
        p += [((RIDGE+out), lo+(hi-lo)*j/4) for j in range(5)]
    return [(r*cos(radians(a)), r*sin(radians(a))) for r, a in p]


def _toothed(n, tip):
    """Outline of a sprocket with n teeth."""
    p = []
    for k in range(n):
        for f, d in ((-.42, .0046), (-.30, .0052), (-.20, .0040), (-.09, .0002), (0, 0), (.09, .0002), (.20, .0040), (.30, .0052)):
            p.append((tip-d, 360*(k+f)/n))
    return [(r*cos(radians(a)), r*sin(radians(a))) for r, a in p]


@model
def sprocket():
    """Small steel sprocket, 13 teeth, with nine splines in its bore, one of them wide (towards +x). Origin in the middle of its back."""
    steel = K.material('sprocket', (.66, .66, .64), .28, .9)
    d = K.extrude('sprocket', _toothed(13, TEETH13), 0, SPROCKET, steel)
    K.cut(d, K.extrude('bore', _splines(PLAY, PLAY, -PLAY), -.01, .01, steel))
    return [d]


@model
def bike_wheel(turn=0.):
    """What stays: rear wheel with brake disc, the large sprockets and a spacer on the hub; axle along -y, towards the viewer. `turn`: where the wide groove is, degrees counter-clockwise from +x."""
    steel, dark, black, alu, tire, spoke = (K.material('fittings_cassette', (.56, .56, .54), .32, .9), K.material('fittings_disc', (.20, .19, .18), .4, .7), K.material('fittings_freehub', (.035, .035, .04), .4), K.material('fittings_rim', (.62, .62, .62), .35, .8),
                                            K.material('fittings_tire', (.05, .05, .05), .9), K.material('fittings_spoke', (.50, .50, .50), .3, .9))
    parts = []
    loops = [[(x, y, z) for x, y in _splines()] for z in (-.034, -.026, -.017, -.0085, 0, .0055, BODY-.0007)]
    loops.append([(x, y, BODY) for x, y in _splines(-.0006, -.0004, .0004)])
    parts.append(K.loft('freehub', loops, black))
    parts.append(K.revolve('locknut', [(0, BODY-.001), (.0082, BODY-.001), (.0082, BODY+.0035), (.0050, BODY+.0040), (.0050, BODY+.0085), (.0027, BODY+.0085), (.0027, BODY+.003), (0, BODY+.003)], alu, 32))
    parts.append(K.revolve('spacer', [(RIDGE+.0002, -.0026), (.0220, -.0026), (.0220, 0), (RIDGE+.0002, 0)], steel, 45))
    z = -.0026
    for i, n in enumerate((15, 17, 20, 23, 26, 30, 34)):
        s = K.extrude(f'cog_{n}', _toothed(n, .0127/2/sin(pi/n)+.0021), z-SPROCKET-.0002*(i > 0), z-.0002*(i > 0), steel)
        K.cut(s, K.revolve('b', [(0, -.06), (RIDGE+.0002, -.06), (RIDGE+.0002, .02), (0, .02)], steel, 45))
        for h in range(6 if n > 20 else 0):              # the openings of the large ones
            r = .0127/2/sin(pi/n)
            K.cut(s, K.move(K.revolve('b', [(0, -.06), (.0055, -.06), (.0055, .02), (0, .02)], steel, 12), ((r-.013)*cos(1.047*h+i*.3), (r-.013)*sin(1.047*h+i*.3), 0)))
        parts.append(s)
        z -= .00435
    parts.append(K.revolve('shell', [(0, -.085), (.022, -.085), (.030, -.078), (.030, -.072), (.020, -.066), (.020, -.050), (.030, -.044), (.030, -.0385), (.0150, -.0365), (0, -.0365)], black, 40))
    disc = K.revolve('disc', [(.050, -.0815), (.090, -.0815), (.090, -.0797), (.050, -.0797)], dark, 72)
    for h in range(24):
        K.cut(disc, K.move(K.revolve('b', [(0, -.1), (.0024, -.1), (.0024, 0), (0, 0)], dark, 8), ((.083-.007*(h % 3))*cos(2*pi*h/24), (.083-.007*(h % 3))*sin(2*pi*h/24), 0)))
    parts.append(disc)
    for h in range(5):
        a = 2*pi*h/5+.2
        parts.append(K.sweep(f'arm_{h}', [(.024*cos(a), .024*sin(a), -.0806), (.053*cos(a), .053*sin(a), -.0806)], [(-.004, -.0007), (.004, -.0007), (.004, .0007), (-.004, .0007)], dark, (-sin(a), cos(a), 0)))
    for h in range(32):
        a, s = 2*pi*h/32, 1 if h % 2 else -1
        b = a+(-1)**(h//2)*.42
        zs = -.0415 if s > 0 else -.075
        parts.append(K.sweep(f'spoke_{h}', [(.027*cos(b), .027*sin(b), zs+(.0010 if h % 4 < 2 else -.0010)), (.1*cos(b)+.0*a, .1*sin(b), zs+(-.058-zs)*.27), (.298*cos(a), .298*sin(a), -.058)] if False else
                             [(.027*cos(b), .027*sin(b), zs+(.0010 if h % 4 < 2 else -.0010)), (.298*cos(a), .298*sin(a), -.058)], K.circle(.0010, 6), spoke, (0, 0, 1)))
    parts.append(K.revolve('rim', [(.297, -.070), (.312, -.072), (.312, -.044), (.297, -.046)], alu, 96))
    parts.append(K.revolve('tire', [(.3122+.026*(1-cos(t))/2*1.0, -.058+.021*sin(t)) for t in (2*pi*(k+.5)/14 for k in range(14))], tire, 96))
    return [K.move(p, rot=(90, 0, 0)) for p in (K.move(p, rot=(0, 0, turn)) for p in parts)]


# smart watch and its band: the groove runs along x through the origin of both models, the band leaves to -y, the watch's face looks up
GROOVE, MOUTH, LUG, NECK, LONG = .00187, .00134, .00167, .0011, .0145        # radius of groove; half its mouth; radius of the band's end bar; half thickness of the band; half length of the bar
PIECES = [(.0058, .0098), (.0100, .0138), (.0140, .0360), (.0362, .0498), (.0500, .0638), (.0640, .0778), (.0780, .0930)]        # the soft band as pieces: from, to behind the bar


@model
def watch(stand=.17):
    """Watch of 36 x 44 mm in a cradle that leaves the near groove free; the cradle's foot is `stand` below the groove."""
    alloy, black, grey = K.material('fittings_alloy', (.72, .71, .73), .3, .7), K.material('fittings_glass', (.03, .03, .04), .12), K.material('fittings_cradle', (.16, .17, .18), .6)
    case = K.extrude('case', K.rounded_rect((-.018, -.0026), (.018, .0414), .0075, 8), -.0050, .0040, alloy, .0012, 3)
    a0 = np.arcsin(MOUTH/GROOVE)
    hole = [(-GROOVE*cos(a), GROOVE*sin(a)) for a in np.linspace(-a0, -2*pi+a0, 40)]       # y, z; starts and ends at the mouth
    hole = [(y, z) for y, z in hole]+[(-.006, MOUTH), (-.006, -MOUTH)]
    area = sum(p[0]*q[1]-q[0]*p[1] for p, q in zip(hole, hole[1:]+hole[:1]))
    case = K.cut(case, K.extrude('groove', hole if area > 0 else hole[::-1], -.025, .025, alloy, axes='yzx'))
    case.name = 'case'
    glass = K.extrude('glass', K.rounded_rect((-.0168, -.0010), (.0168, .0402), .0068, 8), .0041, .0056, black, .0007, 3)
    crown = K.move(K.extrude('crown', [(.0032*cos(2*pi*i/24), .0032*sin(2*pi*i/24)) for i in range(24)], 0, .0022, alloy, .0004, 2), (.0181, .027, -.0005), (0, 90, 0))
    seat = K.box('seat', (-.0130, .0080, -.022), (.0130, .0380, -.0052), grey, .001, 2)
    post = K.box('post', (-.0110, .0110, -stand+.0081), (.0110, .0350, -.0221), grey, .001, 2)
    foot = K.box('foot', (-.045, -.012, -stand+.0001), (.045, .078, -stand+.008), grey, .002, 2)
    return [case, glass, crown, seat, post, foot]


@model
def round_band():
    """Watch band. Its hard end (a round bar with the first 5.6 mm) is the thing itself; the silicone behind it is seven pieces of its true size on joints: `twist` about the band's length, `bend` and `held`, `tail_1` ... about its width."""
    pink = K.material('fittings_rose', (.90, .60, .56), .6)
    bar = K.move(K.extrude('bar', [(LUG*cos(2*pi*i/32), LUG*sin(2*pi*i/32)) for i in range(32)], -LONG, LONG, pink, .0003, 2), rot=(0, 90, 0))
    b = K.join(bar, K.extrude('neck', [(-.0105, -.0056), (.0105, -.0056), (.0138, -.0010), (-.0138, -.0010)], -NECK, NECK, pink))
    b = bar
    b.name = 'bar'
    parts, joints, names = [b], {}, ['twist', 'bend', 'held', 'tail_1', 'tail_2', 'tail_3', 'tail_4']
    for i, (y0, y1) in enumerate(PIECES):
        x, n = .0105, max(2, round((y1-y0)/.0045)+1)
        loops = [[(q, y, NECK) for q in np.linspace(x, -x, 6)]+[(q, y, -NECK) for q in np.linspace(-x, x, 6)] for y in np.linspace(0, y0-y1, n)]
        p = K.loft(names[i], loops, pink)
        p.location = 0, -y0+.0001, 0
        parts.append(p)
        joints[names[i]] = dict(joint='hinge', axis=[0., 1., 0.] if i == 0 else [1., 0., 0.], limits=[-1.2, 1.2], q0=0., **({'on': names[i-1]} if i else {}))
    return parts, joints


@model
def watch_desk(x=.70, y=.45, high=.74):
    """White laboratory table. Origin in the middle of its top."""
    from models.lab_tableware import cut_up
    return cut_up([K.box('top', (-x, -y, -.028), (x, y, 0), K.material('fittings_white_top', (.74, .74, .73), .45), .003, 2), K.box('legs', (-x+.06, -y+.06, -high+.001), (x-.06, y-.06, -.0285), K.material('fittings_legs', (.22, .22, .23), .6))])


# video head with side lock (Manfrotto MVH502A) and its plate 504PLONG, 140 x 50 mm: x is the way of the plate, +x the front (lens side); z = 0 is the floor of the channel, y = 0 its middle
LOW, UP, SILL, BROW, THICK, GAP = .0250, .0210, .0045, .0085, .0120, .00035     # half width below and above, where the bevel begins and ends, thickness, room (normal to the walls)
# clutch of a chain saw that lies on its side: the crankshaft is the z axis, z = 0 is the floor of the well around the clutch. The drum's own origin is the same point when it is seated.
SEAT, WIRE_TOP, RIM_IN, RIM_OUT, WELL, FACE, NEEDLE, BORE, SLOT, DEEP = .0015, .0050, .0363, .0380, .0410, .0215, .0065, .00665, .0030, .0045
# lower edge of the seated drum; upper side of the pump's wire; the drum's rim inside and outside; radius of the well; under the drum's face; needle bearing; the drum's bore; half width and depth of the notch in the rim


HUB_TOP, WASHER, CLIP = FACE+.0160, .0020, .0010         # end of the drum's hub; how thick washer and clip are
GROOVE, IN_GROOVE, SHAFT_TOP = (HUB_TOP+WASHER-.0001, HUB_TOP+WASHER+.0012), .0038, HUB_TOP+WASHER+.0042


def splines(more=0.):
    """Outline of the hub's seven splines, `more` larger all round."""
    out = []
    for k in range(7):
        c = 2*pi*k/7
        for a, r, w in ((-.5, .0093, 0), (-.27, .0095, -1), (-.18, .0115, -1), (0, .0116, 0), (.18, .0115, 1), (.27, .0095, 1)):
            b, r = c+a*2*pi/7, r+more
            out.append((r*cos(b)-w*more*sin(b), r*sin(b)+w*more*cos(b)))
    return out


@model
def needle_cage():
    """Needle bearing of a chain saw's clutch, 13 x 10 mm. Origin in the middle of its lower end."""
    cage, steel = K.material('fittings_needle', (.62, .58, .48), .3, .9), K.material('fittings_saw_steel', (.55, .55, .55), .3, .9)
    r = .00515
    parts = [K.revolve('cage', [(r, 0), (NEEDLE-.0003, 0), (NEEDLE, .0003), (NEEDLE, .0021), (NEEDLE-.0004, .0022), (NEEDLE-.0004, .0076), (NEEDLE, .0077), (NEEDLE, .0095), (NEEDLE-.0003, .0098), (r, .0098)], cage, 48)]
    for k in range(10):
        a = 2*pi*k/10
        K.join(parts[0], K.move(K.revolve(f'needle_{k}', [(0, .0024), (.0006, .0024), (.0006, .0074), (0, .0074)], steel, 10), ((NEEDLE-.00065)*cos(a), (NEEDLE-.00065)*sin(a), 0)))
    return parts


@model
def rim_sprocket():
    """Rim sprocket: two round plates with the seven-toothed ring that drives the chain between them; seven splines inside. Origin in the middle of its lower face, a spline towards +x."""
    steel = K.material('fittings_sprocket_steel', (.30, .30, .31), .4, .9)
    n = 7
    teeth = [(q*cos(2*pi*(k+a)/n), q*sin(2*pi*(k+a)/n)) for k in range(n) for a, q in ((-.36, .0142), (-.14, .0142), (-.10, .0158), (.10, .0158))]
    ring = K.revolve('ring', [(.0126, 0), (.0168, 0), (.0172, .0004), (.0172, .0016), (.0150, .0017), (.0150, .0058), (.0172, .0059), (.0172, .0071), (.0168, .0075), (.0126, .0075)], steel, 96)
    core = K.cut(K.extrude('core', teeth, .0012, .0063, steel), K.revolve('m', [(0, 0), (.0126, 0), (.0126, .01), (0, .01)], steel, 48))
    inside = K.cut(K.revolve('inside', [(0, .0001), (.0128, .0001), (.0128, .0074), (0, .0074)], steel, 96), K.extrude('hole', splines(.00025), -.01, .02, steel))
    K.join(ring, core)
    K.join(ring, inside)
    return [ring]


@model
def clutch_washer():
    """Cover washer over the end of the hub, 26 mm. Origin in the middle of its lower face."""
    steel = K.material('fittings_washer_steel', (.66, .66, .65), .28, .9)
    return [K.revolve('washer', [(.0053, 0), (.0126, 0), (.0130, .0004), (.0130, WASHER-.0004), (.0126, WASHER), (.0053, WASHER)], steel, 72)]


@model
def clutch_spring_clip():
    """Spring clip (E clip) for a groove of 7.6 mm, 16 mm across. Origin in the middle of its underside, where the shaft's axis is; its mouth points to +x. Both arms bend about hinges in its back."""
    steel = K.material('fittings_clip_steel', (.60, .60, .62), .22, .9)
    def ring(a0, a1, r0, r1, n=14):
        a = [radians(q) for q in np.linspace(a0, a1, n)]
        return [(r1*cos(q), r1*sin(q)) for q in a]+[(r0*cos(q), r0*sin(q)) for q in a[::-1]]
    back = K.extrude('back', ring(136, 224, .0040, .0079), .00003, CLIP-.00003, steel, .0002, 1)
    arms, joints = [], {}
    for name, s in (('left', 1), ('right', -1)):
        line = ring(s*150, s*50, .0052, .0080, 22)
        tip = [radians(s*q) for q in np.linspace(50, 78, 7)]                  # the end of the arm reaches in to the shaft
        lobe = [(.0056*cos(tip[0]), .0056*sin(tip[0]))]+[(.0039*cos(q), .0039*sin(q)) for q in tip]+[(.0056*cos(tip[-1]), .0056*sin(tip[-1]))]
        px, py = .0066*cos(radians(148)), s*.0066*sin(radians(148))              # the hinge
        arm = K.extrude(name, [(x-px, y-py) for x, y in line], 0, CLIP, steel, .0002, 1)
        K.join(arm, K.extrude('lobe', [(x-px, y-py) for x, y in lobe], .00002, CLIP-.00002, steel))
        arm.location = (px, py, 0)
        arms.append(arm)
        joints[name] = dict(joint='hinge', axis=[0., 0., float(s)], limits=[-.02, .30])
    return [back]+arms, joints


@model
def small_block(size=(.012, .022, .006)):
    """Small dark magnet on which a mechanic lays small steel parts. Origin in the middle of its underside."""
    x, y, z = size
    return [K.box('block', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('fittings_magnet', (.05, .05, .055), .5), .0005)]


@model
def clutch_drum():
    """Steel clutch drum with a hub of seven splines. One notch in its lower edge, at angle 0 (+x)."""
    steel = K.material('fittings_drum_steel', (.42, .42, .42), .38, .9)
    cup = K.revolve('drum', [(BORE, FACE), (RIM_IN, FACE), (RIM_IN, SEAT), (RIM_OUT, SEAT), (RIM_OUT, FACE+.0010), (RIM_OUT-.0010, FACE+.0020), (.0270, FACE+.0020), (.0255, FACE+.0013), (.0225, FACE+.0013), (.0210, FACE+.0020), (BORE, FACE+.0020)], steel, 96)
    teeth = []
    for k in range(7):
        c = 2*pi*k/7
        for a, r in ((-.5, .0093), (-.27, .0095), (-.18, .0115), (0, .0116), (.18, .0115), (.27, .0095)):
            teeth.append((r*cos(c+a*2*pi/7), r*sin(c+a*2*pi/7)))
    hub = K.cut(K.extrude('hub', teeth, FACE+.0010, FACE+.0160, steel, .0003, 1), K.revolve('h', [(0, 0), (BORE, 0), (BORE, .06), (0, .06)], steel, 48))
    K.join(cup, hub)
    cup = K.cut(cup, K.box('notch', (.030, -SLOT, -.01), (.045, SLOT, SEAT+DEEP), steel))
    cup.name = 'drum'
    return [cup]


@model
def chain_saw(bare=False):
    """bare: without the needle bearing, with a longer shaft that has a groove for a spring clip near its end. Right side of a chain saw that lies on its left side, clutch cover off: well with clutch, shaft with needle bearing, bar studs. Joint `pump`: the wire arm that drives the oil pump, at angle 0 it points to +x."""
    cream, dark, black, steel, cage, orange, tan = (K.material('fittings_saw_cream', (.66, .62, .50), .6), K.material('fittings_saw_dark', (.07, .07, .075), .6), K.material('fittings_clutch_black', (.035, .035, .037), .5, .4), K.material('fittings_saw_steel', (.55, .55, .55), .3, .9),
                                                     K.material('fittings_needle', (.62, .58, .48), .3, .9), K.material('fittings_saw_orange', (.72, .17, .04), .5), K.material('fittings_tank', (.60, .56, .44), .5))
    top = FACE+.0015
    line = [(-.150, -.085), (.060, -.085), (.095, -.070), (.150, -.050), (.150, .045), (.080, .060), (.030, .075), (-.150, .075)]
    well = lambda name, z0, z1: K.revolve(name, [(0, z0), (WELL, z0), (WELL, z1), (0, z1)], cream, 72)
    from models.lab_tableware import cut_up
    parts = [K.cut(K.extrude('side', line, -.004, top, cream), well('w', 0, .1))]
    parts.append(K.extrude('body', [(x*.985, y*.97) for x, y in line], -.075, -.0042, dark))
    parts.append(K.box('engine', (-.150, .0755, -.075), (.050, .150, top-.004), orange, .008, 3))
    parts.append(K.box('handle', (-.300, -.030, -.070), (-.1505, .040, -.020), dark, .010, 3))


    parts.append(K.move(K.revolve('cap', [(0, 0), (.0150, 0), (.0150, .0035), (.0135, .0045), (0, .0045)], tan, 36), (-.075, -.060, top+.0001)))
    for x, y in ((.085, .012), (.120, .012)):            # studs that hold the guide bar
        parts.append(K.move(K.revolve(f'stud_{x}', [(0, 0), (.0065, 0), (.0065, .002), (.0040, .0025), (.0040, .0235), (.0034, .0245), (0, .0245)], steel, 24), (x, y, top+.0001)))
    parts.append(K.box('pad', (.066, -.030, top+.0001), (.145, -.004, top+.0016), steel))
    # crankshaft with the clutch's middle, washer and needle bearing
    foot = [(0, .0001), (.0070, .0001), (.0070, .0066), (.0120, .0066), (.0120, .0190), (.0095, .0190), (.0095, FACE), (.0050, FACE)]
    if bare:
        parts.append(K.revolve('shaft', foot+[(.0050, GROOVE[0]), (IN_GROOVE, GROOVE[0]), (IN_GROOVE, GROOVE[1]), (.0050, GROOVE[1]), (.0050, SHAFT_TOP-.0010), (.0042, SHAFT_TOP), (0, SHAFT_TOP)], steel, 48))
    else:
        parts.append(K.revolve('shaft', foot+[(.0050, .0390), (.0042, .0400), (0, .0400)], steel, 48))
        parts.append(K.revolve('needle', [(.0051, FACE+.0001), (NEEDLE, FACE+.0001), (NEEDLE, FACE+.0098), (NEEDLE-.0003, FACE+.0101), (.0051, FACE+.0101)], cage, 48))
    for k in range(3):
        a = [radians(120*k+q) for q in np.linspace(-54, 54, 19)]
        parts.append(K.extrude(f'shoe_{k}', [(.0350*cos(q), .0350*sin(q)) for q in a]+[(.0215*cos(q), .0215*sin(q)) for q in a[::-1]], .0070, .0190, black, .0004, 1))
        b = radians(120*k+60)
        parts.append(K.sweep(f'spring_{k}', [(.0262*cos(b)-s*.0040*sin(b), .0262*sin(b)+s*.0040*cos(b), .0140) for s in (-1, 1)], K.circle(.0024, 12), steel, (0, 0, 1)))
        parts.append(K.move(K.box(f'arm_{k}', (.0121, -.0050, .0072), (.0212, .0050, .0170), black), (0, 0, 0), (0, 0, 120*k)))
    r = .0013
    pump = K.revolve('pump', [(.0190, WIRE_TOP-2*r), (.0230, WIRE_TOP-2*r), (.0230, WIRE_TOP-.0001), (.0190, WIRE_TOP-.0001)], black, 48)
    K.join(pump, K.sweep('wire', [(.0210, 0, WIRE_TOP-r), (.0395, 0, WIRE_TOP-r)], K.circle(r, 14), steel, (0, 0, 1)))
    pump.name = 'pump'
    return cut_up(parts)+[pump], dict(pump=dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-400), radians(400)]))


@model
def wooden_work_bench(x=.60, y=.40, high=.85):
    """Old wooden bench. Origin in the middle of its top."""
    wood = K.material('fittings_bench_wood', (.36, .25, .15), .75)
    from models.lab_tableware import cut_up
    return cut_up([K.box('top', (-x, -y, -.045), (x, y, 0), wood, .003, 2), K.box('front', (-x, -y+.02, -.16), (x, -y+.05, -.0455), wood)]+[K.box(f'leg_{a}{b}', (a*(x-.06)-.04, b*(y-.09)-.04, -high+.001), (a*(x-.06)+.04, b*(y-.09)+.04, -.1605), wood) for a in (-1, 1) for b in (-1, 1)])


@model
def tower_block(high=.015, shade=0):
    """One wooden block of a tumbling tower, 75 x 25 mm. Origin in the middle of its underside, long side along x."""
    rgb = ((.80, .63, .42), (.76, .57, .36), (.84, .69, .49))[shade]
    return [K.box('block', (-.0375, -.0125, 0), (.0375, .0125, high), K.material(f'fittings_block_{shade}', rgb, .6), .0008, 2)]


@model
def dark_round_table(radius=.52, high=.50):
    """Dark red-brown round table on one leg. Origin in the middle of its top."""
    wood = K.material('fittings_dark_table', (.15, .055, .030), .3)
    from models.lab_tableware import cut_up
    parts = cut_up([K.revolve('top', [(0, -.028), (radius-.012, -.028), (radius, -.016), (radius, -.006), (radius-.006, 0), (0, 0)], wood, 96)])
    return parts+[K.revolve('leg', [(0, -high+.001), (.24, -high+.001), (.22, -high+.030), (.05, -high+.06), (.045, -.0285), (0, -.0285)], wood, 48)]


# Banana plug on a lead (archive.org banana_crocodile), all of it 1.5 times as large as in reality. Axes along +x, towards the plug's tip.
PLUG = dict(barrel=.0045, long=.020, bore=.0016, deep=.0165, screw=.0095, pin=.0030, end=.056)      # rear part of the pin: radius, length; hole for the wire: radius, depth; place of the clamp screw; front part: radius, end
SLEEVE = dict(out=.0066, long=.054, wide=.0047, ledge=.029, narrow=.0024)                       # outer radius, length, wide bore, where it ends, narrow bore
NUT_TOP, NUT = .00395, .0024                              # the thread in the wall: its upper end above the axis, its length


def lying(ob):
    """From along z to along x."""
    return K.move(ob, rot=(0, 90, 0))


@model
def banana_pin():
    """Metal pin of a banana plug, held at its front in a small vice on the table. Origin: middle of the rear end, on the axis; the table is .016 below."""
    steel, vice, dark = K.material('fittings_nickel', (.74, .73, .70), .28, .85), K.material('fittings_vice', (.20, .33, .52), .5), K.material('fittings_vice_jaw', (.42, .43, .45), .45, .6)
    p = PLUG
    pin = lying(K.revolve('pin', [(0, p['deep']), (p['bore'], p['deep']), (p['bore'], .0008), (p['bore']+.0007, 0), (p['barrel']-.0004, 0), (p['barrel'], .0004), (p['barrel'], p['long']-.0004), (p['barrel']-.0004, p['long']),
                                  (p['pin'], p['long']), (p['pin'], p['end']-.002), (p['pin']-.0012, p['end']), (0, p['end'])], steel, 48))
    K.cut(pin, K.move(K.revolve('hole', [(0, 0), (.0030, 0), (.0030, .006), (0, .006)], steel, 36), (p['screw'], 0, .0009)))
    H = .016
    parts = [pin]
    for s in (-1, 1):
        parts.append(K.box(f'jaw{s}', (.0305, min(s*.0030, s*.009), -.007), (.0535, max(s*.0030, s*.009), .0075), dark, .0004, 1))
    parts += [K.box('foot', (.026, -.024, -H), (.066, .024, -.0072), vice, .0012), K.box('left', (.029, .0091, -.0073), (.055, .0185, .0080), vice, .001), K.box('right', (.029, -.0185, -.0073), (.055, -.0091, .0080), vice, .001),
              K.move(K.revolve('spindle', [(0, 0), (.003, 0), (.003, .014), (.0065, .014), (.0065, .021), (0, .021)], dark, 24), (.042, .0184, 0), (-90, 0, 0))]
    return parts


@model
def pin_thread():
    """The threaded wall above the wire's hole, a part of the pin's barrel. Origin on the thread's axis at its upper end, +z down into the hole."""
    from models.metric_thread import metric_nut
    steel = K.material('fittings_nickel', (.74, .73, .70), .28, .85)
    hull, teeth = metric_nut(d=.004, pitch=.0007, height=NUT, flats=.0052, play=.00012, sectors=24)
    keep = lying(K.revolve('round', [(0, -.01), (PLUG['barrel'], -.01), (PLUG['barrel'], .01), (0, .01)], steel, 96))      # what stands out of the round barrel is cut away
    return [K.boolean(hull, K.move(keep, (0, 0, NUT_TOP)), 'INTERSECT'), teeth]


@model
def grub_screw():
    """Small headless screw with a slot, M4 x .7, 2.2 mm body (slotted collar 0..1.0 mm, active M4x0.7 thread 1.0..1.85 mm); origin in the middle of the slotted end, +z towards the tip. The tip is a thin disc that gives way a little: it stands for the wire's strands, which are squeezed flat."""
    from models.metric_thread import metric_stud
    steel, dark = K.material('fittings_screw', (.62, .56, .42), .32, .8), K.material('fittings_screw_tip', (.45, .42, .34), .4, .7)
    # Place the M4x0.7 thread at z in [0.65, 2.20] mm so its active ridge [1.00, 1.85] mm sits cleanly
    # below the 1.00 mm screwdriver slot without slicing through the thread; slotted collar r=1.68 mm
    # stays inside the M4 internal minor radius (1.718 mm) so the screw threads flush below the barrel.
    stud = [K.move(o, (0, 0, .00065)) for o in metric_stud(d=.004, pitch=.0007, length=.00155)]
    for o in stud:
        o.data.materials.clear(); o.data.materials.append(steel)
    collar = K.revolve('collar', [(0, 0), (.00168, 0), (.00168, .00105), (0, .00105)], steel, 30)
    collar = K.cut(collar, K.move(K.box('slot', (-.003, -.00042, -.001), (.003, .00042, .0010), steel), rot=(0, 0, 140)))
    return [collar, *stud, K.revolve('tip', [(0, .0017), (.0009, .0017), (.0009, .0024), (.0013, .0024), (.0013, .0030), (.0011, .0032), (0, .0032)], dark, 24)], dict(tip=dict(joint='slide', axis=[0, 0, -1], limits=[0., .0007]))


@model
def wire_end():
    """Stripped end of a white lead: 26 mm in its insulation, then 14 mm of bare copper. Origin where the bending lead begins."""
    white, copper = K.material('fittings_lead', (.88, .88, .86), .5), K.material('fittings_copper', (.80, .47, .28), .35, .8)
    return [lying(K.revolve('coat', [(0, 0), (.0016, 0), (.0016, .0259), (.0015, .026), (0, .026)], white, 24)),
            lying(K.revolve('bare', [(0, .0255), (.0012, .0255), (.0013, .0265), (.0013, .0390), (.0008, .040), (0, .040)], copper, 20))]


@model
def black_sleeve():
    """Black sleeve of the banana plug; origin in the middle of the narrow end, the wide opening at +x."""
    black = K.material('black_sleeve', (.045, .045, .05), .55)
    s = SLEEVE
    L, o = s['long'], s['out']
    return [lying(K.revolve('sleeve', [(s['narrow']+.0010, 0), (.0040, 0), (.0044, .0006), (.0060, .022), (.0060, .034), (o, .0345), (o, L-.0008), (o-.0006, L), (s['wide']+.0008, L), (s['wide'], L-.0012),
                                       (s['wide'], s['ledge']+.0004), (s['wide']-.0004, s['ledge']), (s['narrow'], s['ledge']-.0020), (s['narrow'], .0025)], black, 48))]


@model
def lead_boot():
    """White boot of the clip at the other end of the lead, with the clip's nose; origin where the lead goes in, +x away from it."""
    white, steel = K.material('fittings_boot', (.90, .90, .88), .45), K.material('fittings_nickel', (.74, .73, .70), .28, .85)
    b = K.loft('boot', [[(x, a*cos(q), b*sin(q)) for q in (2*pi*(k+.5)/20 for k in range(20))] for x, a, b in ((0, .003, .003), (.012, .0045, .0045), (.028, .0085, .0068), (.046, .0085, .0068), (.050, .0070, .0055))], white)
    return [b, K.box('nose', (.049, -.0032, -.0028), (.066, .0032, .0028), steel, .0008)]


@model
def lead_guide():
    """Small grey stand with an open slot for the lead, on the table; the slot runs along x, its floor is .0118 above the table."""
    grey = K.material('fittings_guide', (.52, .54, .56), .6)
    u = [(-.012, 0), (.012, 0), (.012, .004), (.0055, .004), (.0055, .024), (.0042, .024), (.0019, .0185), (.0019, .0118), (-.0019, .0118), (-.0019, .0185), (-.0042, .024), (-.0055, .024), (-.0055, .004), (-.012, .004)]
    return [K.extrude('guide', u, -.015, .015, grey, axes='yzx')]


@model
def test_driver():
    """Small slotted screwdriver with a clear bluish handle (a voltage tester). Origin in the middle of the blade's edge, +z towards the handle, blade wide along x."""
    steel, clear, dark = K.material('fittings_blade', (.60, .61, .63), .3, .85), K.material('fittings_tester', (.62, .66, .86), .2), K.material('fittings_tester_cap', (.35, .38, .62), .35)
    blade = K.loft('blade', [[(-w, -d, z), (w, -d, z), (w, d, z), (-w, d, z)] for w, d, z in ((.00155, .00030, 0), (.00160, .00034, .0004), (.00160, .00038, .0040), (.0014, .0014, .0085))], steel)
    shaft = K.revolve('shaft', [(0, .0070), (.0016, .0070), (.0018, .0085), (.0018, .056), (0, .056)], steel, 20)
    a = [(.0074*(1-.05*(k % 2))*cos(2*pi*k/16), .0074*(1-.05*(k % 2))*sin(2*pi*k/16)) for k in range(16)]
    return [blade, shaft, K.revolve('neck', [(0, .050), (.0045, .050), (.0062, .053), (.0062, .058), (.0050, .061), (0, .061)], dark, 24), K.extrude('handle', a, .0605, .1080, clear, .0006, 1),
            K.revolve('cap', [(0, .1075), (.0060, .1075), (.0060, .1135), (.0050, .1150), (0, .1150)], dark, 24)]


@model
def wooden_driver_stand():
    """Wooden block with a hole in which the screwdriver stands; origin on the table under the hole."""
    wood = K.material('fittings_block', (.62, .45, .28), .65)
    return [K.cut(K.box('block', (-.016, -.016, 0), (.016, .016, .044), wood, .001), K.revolve('hole', [(0, .004), (.0024, .004), (.0024, .0425), (.0036, .046), (0, .046)], wood, 24))]
