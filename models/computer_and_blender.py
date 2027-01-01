"""Computer and blender."""
from math import cos, pi, radians, sin

import bmesh
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K

M = K.material


def slices(ob, x=(), y=(), z=()):
    """Mesh points on flat faces where something touches them: cuts the faces along these planes, the shape stays."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i, at in enumerate((x, y, z)):
        for v in at:
            n = [0, 0, 0]
            n[i] = 1
            p = [0, 0, 0]
            p[i] = v
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], dist=1e-6, plane_co=p, plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def _grid(outline, step):
    return K.subdivide(outline, step)


# ---- processor in its carrier frame, rail frame and socket. Millimetres here; n is the height over the underside of the package.
WIDE, LONG, TAB = 67.5, 80., 14.5                        # the orange frame: width, length of its body, and of the tab beyond it
FLANGE, NECK, LIP = 1.6, 3.2, 4.6                        # its edge, from behind: flange that runs in the rail up to n = 1.6, slot for the rail's lip up to 3.2, front up to 4.6
PLAY_X, PLAY_N = .5, .6                                  # room in the rail: to either side, and in thickness (both together)
PIVOT, SEAT = 5.0, 2.2                                   # the hinge over the board, and the underside of the package over the hinge when folded down
FOOT = 6.                                                # the frame's lower edge from the hinge


def _print(path):
    """What is printed on the lid of a processor: a matrix code and lines of grey letters (nothing to be read)."""
    im = Image.new('RGB', (520, 690), (196, 192, 186))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(4)
    for i in range(16):
        for j in range(16):
            if r.random() < .5:
                d.rectangle((110+i*5, 540-j*5, 114+i*5, 544-j*5), fill=(70, 68, 66))
    for x, w, a, b, n in ((205, 26, 60, 560, 11), (262, 52, 90, 560, 5), (350, 30, 330, 560, 3)):
        s = (b-a)/n
        for k in range(n):
            y = a+k*s
            q = int(r.integers(3))
            d.rectangle((x, y, x+w, y+s*.18), fill=(72, 70, 68))
            if q != 1:
                d.rectangle((x+(0 if q else w-w*.25), y, x+(w*.25 if q else w), y+s*.75), fill=(72, 70, 68))
            if q != 2:
                d.rectangle((x, y+s*.57, x+w, y+s*.75), fill=(72, 70, 68))
    im.save(path)
    return path


@K.model
def cpu():
    """Processor in its orange carrier frame, lying on its back: x across, y from the lower edge (0) to the grip tab (94.5 mm), z = 0 the contacts, the metal lid up."""
    f = K.TEX/'processor_lid.png'
    if not f.exists():
        _print(f)
    orange, steel = M('processor_orange', (.93, .30, .05), .45), M('processor_lid', (.74, .72, .69), .32, .35)
    green, gold = M('processor_green', (.05, .32, .26), .5), M('processor_pads', (.62, .55, .36), .35, .4)
    lid = M('processor_lid_top', rough=.34, metal=.2, image=f)
    w, L = WIDE/2e3, LONG/1e3
    a = w-.0002                                          # the flange
    hole = lambda z0, z1: K.box('hole', (-.0285, .0025, z0), (.0285, .0755, z1), orange)
    def ring(name, half, z0, z1, r, r2=.004):
        o = [(-half+r, 0), (half-r, 0), (half, r), (half, L-r2), (half-r2, L), (-half+r2, L), (-half, L-r2), (-half, r)]
        return K.cut(K.extrude(name, _grid(o, .010), z0, z1, orange), hole(z0-.01, z1+.01))
    parts = [ring('flange', a, 0, FLANGE/1e3, .0022), ring('neck', a-.0020, FLANGE/1e3-.0002, NECK/1e3+.0002, .0022),
             ring('front', w-.0003, NECK/1e3, LIP/1e3, .0022)]
    # the tab: 39 mm wide at its foot, 25 at its end, 2.6 mm thick, an oval hole, a lip along its end
    o = [(-.0195, L-.002), (.0195, L-.002), (.0195, L+.0008), (.0112, L+.0065), (.0108, L+.0095), (.0125, L+.0115),
         (.0125, L+.0145), (-.0125, L+.0145), (-.0125, L+.0115), (-.0108, L+.0095), (-.0112, L+.0065), (-.0195, L+.0008)]
    tab = K.extrude('tab', o, .0006, .0036, orange)
    K.cut(tab, K.extrude('oval',
                         [(.0035*cos(2*pi*k/24), L+.0058+(.0010 if sin(2*pi*k/24) > 0 else -.0010)+.0033*sin(2*pi*k/24)) for k in range(24)],
                         -.01, .01, orange))
    K.join(tab, K.box('grip_lip', (-.01245, L+.0112, .0030), (.01245, L+.01445, .0041), orange))
    parts.append(slices(tab, x=[k*.004 for k in range(-3, 4)], y=[L+k*.0035 for k in range(5)]))        # points where the jaws hold it
    parts += [K.box('substrate', (-.0284, .0026, 0), (.0284, .0754, .0016), green),
              K.box('lid', (-.026, .0035, .0014), (.026, .0725, .0063), steel, .0012, 3)]
    K.paint(parts[-1], lid, lambda c, n: n.z > .9)
    K.fit_uv(parts[-1], (-.026, .0035), (.026, .0725))
    K.paint(parts[-2], gold, lambda c, n: n.z < -.9)
    return parts


def rails():
    """The hinged rail frame, folded down (joint at 0), in the frame of its hinge."""
    black, blue, steel = M('processor_rail', (.020, .021, .023), .45), M('processor_blue', (.03, .10, .72), .4), M('processor_steel', (.66, .64, .61), .3, .9)
    w, z, y0 = WIDE/2e3, SEAT/1e3, FOOT/1e3
    inner = w-.0002+PLAY_X/1e3
    back, lip = z-PLAY_N/2e3, z+FLANGE/1e3+PLAY_N/2e3
    end = y0+LONG/1e3
    foot = K.box('foot', (-inner-.0012, y0-.0032, back-.0011), (inner+.0012, y0-.0004, z+.0030), black)
    for s in (-1, 1):                                    # each rail: back, wall and front lip, each about 1 mm; the mouth is widened over the last 2.5 mm
        def piece(x0, x1, z0, z1, slope):
            lo, hi = sorted((s*x0, s*x1))
            ys = (y0-.0020, end-.0025, end)
            loops = []
            for y, k in zip(ys, (0, 0, 1)):
                a0, a1, b0, b1 = lo, hi, z0, z1
                if k:
                    if slope == 'wall':
                        a0, a1 = (lo+.0005, hi) if s > 0 else (lo, hi-.0005)
                    if slope == 'back':
                        b1 -= .0004
                    if slope == 'lip':
                        b0 += .0004
                loops.append([(a0, y, b0), (a1, y, b0), (a1, y, b1), (a0, y, b1)])
            return K.loft('piece', loops, black)
        K.join(foot, piece(w-.0045, inner+.0011, back-.0011, back, 'back'))
        K.join(foot, piece(inner, inner+.0011, back-.0005, lip+.0010, 'wall'))
        K.join(foot, piece(w-.0018+.0002, inner+.0011, lip, lip+.0010, 'lip'))
        # the stem beyond the rail, the blue tab in front of the frame, the bar behind it
        K.join(foot, K.box('stem', *zip(*[sorted((s*(inner-.0022), s*(inner+.0008))), (end-.004, end+.0155), (back-.0012, back-.0002)]), steel))
        K.join(foot, K.box('post', *zip(*[sorted((s*(inner+.0003), s*(inner+.0014))), (end+.0045, end+.0105), (back-.0011, z+LIP/1e3+.0018)]), steel))
        K.join(foot, K.box('tab', *zip(*[sorted((s*(w-.0063), s*(inner+.0012))), (end+.0042, end+.0108), (z+LIP/1e3+.0008, z+LIP/1e3+.0019)]), blue))
        K.join(foot, K.box('ear', *zip(*[sorted((s*(inner-.004), s*(inner+.0012))), (-.002, y0-.0015), (-.0016, back)]), steel))
    K.join(foot, K.box('bar', (-inner-.001, end+.0125, back-.0013), (inner+.001, end+.0155, back-.0003), steel))
    K.join(foot, K.box('bar_middle', (-.014, end+.0085, back-.0013), (.014, end+.0128, back-.0003), steel))
    foot.name = 'rails'
    return foot


@K.model
def round_board(up=75., cover=120.):
    """Mainboard round the socket: x to the right, y away from the hinge of the socket, z = 0 the board's upper face. Two joints on the same hinge line: `rails` (the frame that takes the processor) and `cover`
    (the steel frame that is screwed down afterwards); both drawn folded down."""
    pcb, black = M('processor_pcb', (.030, .032, .036), .5), M('processor_black', (.035, .036, .040), .45)
    dark, steel = M('processor_slot', (.10, .105, .115), .5), M('processor_steel', (.66, .64, .61), .3, .9)
    white, sink = M('processor_print', (.62, .63, .63), .6), M('processor_sink', (.085, .088, .095), .4, .3)
    wood, can = M('processor_wood', (.72, .55, .35), .5), M('processor_can', (.55, .56, .58), .3, .8)
    gold = M('processor_pins', (.58, .50, .34), .5, .3)
    parts = [K.box('pcb', (-.150, -.150, -.0016), (.135, .145, 0), pcb)]
    parts += [K.box('holder', (-.038, -.010, 0), (.038, .102, .0016), steel),
              K.box('housing', (-.030, FOOT/1e3+.0015, .0015), (.030, FOOT/1e3+.0765, (PIVOT+SEAT)/1e3-.0008), dark),
              K.box('pins', (-.026, FOOT/1e3+.0045, .003), (.026, FOOT/1e3+.0735, (PIVOT+SEAT)/1e3-.0003), gold)]
    for s in (-1, 1):
        parts.append(K.box(f'hinge_{s}', *zip(*[sorted((s*.0345, s*.0395)), (-.007, .003), (.0015, .0085)]), steel, .001, 2))
        parts.append(K.move(K.revolve(f'nut_{s}', [(0, 0), (.0035, 0), (.0035, .006), (.0022, .0065), (0, .0065)], steel, 20), (s*.030, .1075, 0)))
    for s, xs in ((-1, (.050, .0595, .069, .0785)), (1, (.050, .0595, .069, .0785))):         # memory slots
        for i, x in enumerate(xs):
            b = K.box(f'dimm_{s}{i}', (s*x-.0033, -.026, 0), (s*x+.0033, .112, .0085), dark if i % 2 else black, .0005, 1)
            K.cut(b, K.box('gap', (s*x-.0008, -.022, .003), (s*x+.0008, .107, .02), black))
            parts += [b,
                      K.box(f'latch_{s}{i}', (s*x-.0033, .1122, 0), (s*x+.0033, .1235, .021), dark if i % 2 else black, .001, 2),
                      K.box(f'stop_{s}{i}', (s*x-.0033, -.0345, 0), (s*x+.0033, -.0262, .013), dark if i % 2 else black, .001, 2)]
    for i, (x, y) in enumerate(((-.0435, .020), (-.0435, .062), (.0435, .030), (.0435, .070), (.0435, .012), (-.0435, .092), (.062, -.045), (.075, -.045))):
        parts.append(K.move(K.revolve(f'can_{i}', [(0, 0), (.0027, 0), (.0027, .0065), (.0022, .0070), (0, .0070)], can, 20), (x, y, 0)))
    parts.append(K.extrude('sink', [(.118, 0), (.143, 0), (.143, .026), (.136, .033), (.124, .033), (.118, .027)], -.045, .045, sink, .001, 2, 'yzx'))
    shroud = [(-.148, 0), (-.094, 0), (-.094, .026), (-.108, .044), (-.148, .044)]
    parts.append(K.extrude('shroud', shroud, -.040, .143, sink, .0015, 2, 'xzy'))
    parts += [K.box('pcie_1', (-.105, -.0560, 0), (.040, -.0485, .011), dark, .0005, 1),
              K.box('pcie_2', (-.105, -.0970, 0), (.040, -.0895, .011), dark, .0005, 1),
              K.box('chip_sink', (-.030, -.140, 0), (.080, -.104, .012), sink, .002, 2)]
    r = np.random.default_rng(7)
    for i in range(26):                                  # small parts of the board
        x, y = r.uniform(-.09, .125), r.choice([r.uniform(-.086, -.060), r.uniform(-.047, -.038), r.uniform(.127, .142)])
        a, b = r.uniform(.001, .003), r.uniform(.001, .003)
        if y > .1 and x < .1:
            continue
        parts.append(K.box(f'chip_{i}', (x-a, y-b, 0), (x+a, y+b, .0015), [white, black, can][i % 3]))
    parts.append(K.box('table', (-.75, -.55, -.034), (.65, .55, -.0080), wood, .003, 2))
    for i, (x, y) in enumerate(((-.14, -.14), (.125, -.14), (-.14, .135), (.125, .135))):
        parts.append(K.box(f'stand_{i}', (x-.004, y-.004, -.0081), (x+.004, y+.004, -.0015), can))
    parts.append(K.box('backing', (-.045, -.02, -.0081), (.045, .11, -.0015), black))
    frame = rails()
    # the steel cover frame: 80 x 98 mm outside, a window of 58 x 72, bent rims, a tongue with a screw at its far end
    c, h = .040, .0125
    plate = K.box('cover', (-c, -.002, h-.0012), (c, .094, h), steel)
    K.cut(plate, K.extrude('window', K.rounded_rect((-.0285, .0135), (.0285, .0820), .005, 4), 0, .03, steel))
    for s in (-1, 1):
        K.join(plate, K.box('rim', *zip(*[sorted((s*(c-.0012), s*c)), (.002, .094), (h-.0060, h-.0002)]), steel))
        K.join(plate, K.box('arm', *zip(*[sorted((s*(c-.0014), s*c)), (-.003, .006), (-.002, h-.0002)]), steel))
    K.join(plate, K.extrude('tongue', [(-.024, .0935), (.024, .0935), (.016, .1040), (-.016, .1040)], h-.0012, h, steel))
    K.join(plate, K.revolve('screw',
                            [(0, h-.007), (.0022, h-.007), (.0022, h-.0005), (.0045, h-.0005), (.0045, h+.0030), (.0036, h+.0036), (0, h+.0036)],
                            steel, 20) if False else
           K.move(K.revolve('screw',
                            [(0, h-.007), (.0022, h-.007), (.0022, h-.0005), (.0045, h-.0005), (.0045, h+.0030), (.0036, h+.0036), (0, h+.0036)],
                            steel, 20), (0, .0975, 0)))
    for p in (frame, plate):
        p.location = 0, 0, PIVOT/1e3
    turn = lambda top, q: dict(joint='hinge', axis=[1., 0., 0.], limits=[0., radians(top)], q0=radians(q))
    return parts+[frame, plate], dict(rails=turn(up, up), cover=turn(cover, cover))


# ---- box of a hand blender with its motor, cable, plug and white cup
BOX, WALL = (.160, .105, .195), .0016                    # width, depth, height outside; corrugated board (E flute)


@K.model
def blender_box(lid=112., side=(128., 150.), tongue=40.):
    """Printed cardboard box, open: x across, front towards -y, z = 0 the counter. Hinges: `lid` at the back with `tongue` on its front edge, `flap_l`, `flap_r` at the sides. All are drawn shut at 0;
    the flaps lie under the lid, the tongue stands down inside the front wall."""
    (w, d, h), t = BOX, WALL
    black, kraft = M('processor_box_print', (.030, .031, .036), .35), M('processor_kraft', (.62, .45, .30), .8)
    shell = K.box('shell', (-w/2, -d/2, 0), (w/2, d/2, h-2*t-.0006), black)
    K.cut(shell, K.box('room', (-w/2+t, -d/2+t, t), (w/2-t, d/2-t, h+.01), kraft))
    slices(shell, x=[k*.02 for k in range(-3, 4)], y=[k*.02 for k in range(-2, 3)], z=[h-.0125, h-.025])
    def panel(name, lo, hi, up):
        b = K.box(name, lo, hi, black); K.paint(b, kraft, lambda c, n: (n.z < -.9) if up else (n.y > .9)); return b
    lid_ = slices(panel('lid', (-w/2+.0003, -d+.0016, 0), (w/2-.0003, 0, t), True), x=[-.05, -.025, 0, .025, .05], y=[-.025, -.05, -.075]); lid_.location = 0, d/2, h-t
    a = [(-.066, 0), (.066, 0), (.066, -.004), (.058, -.020), (.050, -.024), (-.050, -.024), (-.058, -.020), (-.066, -.004)]
    tong = K.extrude('tongue', a, 0, t, kraft, axes='xzy'); tong.location = 0, -d+t+.0024, -.0002
    out = [shell, lid_, tong]
    for s, n in ((-1, 'flap_l'), (1, 'flap_r')):
        x = sorted((0, -s*(w/2-.004)))
        f = slices(panel(n, (x[0], -d/2+.004, 0), (x[1], d/2-.004, t), True), x=[-s*.02, -s*.04, -s*.06], y=[-.03, 0, .03]); f.location = s*w/2, 0, h-2*t-.0003
        out.append(f)
    J = lambda axis, top, q, **kw: dict(joint='hinge', axis=axis, limits=[0., radians(top)], q0=radians(q), **kw)
    return out, dict(lid=J([-1., 0., 0.], 200, lid), tongue=J([-1., 0., 0.], 120, tongue, on='lid'), flap_l=J([0., -1., 0.], 260, side[0]), flap_r=J([0., 1., 0.], 260, side[1]))


@K.model
def blender_motor():
    """Motor of a hand blender standing on its lower end: white, 61 mm at its widest, 180 mm tall, a light blue cap from whose edge the cable leaves."""
    white, blue = M('processor_white', (.86, .85, .82), .35), M('processor_cap', (.42, .74, .78), .5)
    r = [(0, 0), (.020, 0), (.0215, .0015), (.0225, .020), (.0265, .045), (.0295, .080), (.0305, .110), (.0305, .140), (.0295, .1585), (.0285, .1600), (0, .1600)]
    body = K.revolve('body', r, white, 40)
    cap = K.revolve('cap', [(0, .1590), (.0287, .1590), (.0290, .1660), (.0270, .1740), (.0200, .1790), (.0100, .1800), (0, .1800)], blue, 40)
    stem = K.revolve('stem', [(0, 0), (.0045, 0), (.0040, .016), (0, .016)], white, 16)
    return [body, cap, K.move(stem, (.012, 0, .1765))]


@K.model
def blender_cup():
    """Gear cup of a hand blender (the piece between motor and tool), its open side up: 52 mm wide at the mouth, 74 mm tall, a toothed coupling on its floor."""
    white, grey = M('processor_white', (.86, .85, .82), .35), M('processor_gear', (.30, .30, .31), .5)
    out = [(0, 0), (.0150, 0), (.0165, .0012), (.0180, .016), (.0225, .032), (.0250, .048), (.0260, .0735), (.0255, .0740), (.0245, .0740), (.0240, .0735), (.0230, .049), (.0205, .034), (.0195, .030), (0, .030)]
    return [K.revolve('cup', out, white, 40), K.revolve('coupling', [(0, .0295), (.0085, .0295), (.0085, .040), (.0050, .040), (.0050, .034), (0, .034)], grey, 12)]


@K.model
def blender_plug():
    """British plug, its pins towards -z, the cable leaves at y = 0.030."""
    white, brass = M('processor_white', (.86, .85, .82), .35), M('processor_brass', (.75, .60, .30), .3, .9)
    b = K.extrude('body', K.rounded_rect((-.0245, -.022), (.0245, .024), .010, 4), 0, .020, white, .003, 2)
    pins = [K.box('earth', (-.004, .0085, -.0225), (.004, .0125, .001), brass),
            K.box('line', (-.0142, -.0135, -.0175), (-.0079, -.0095, .001), brass),
            K.box('neutral', (.0079, -.0135, -.0175), (.0142, -.0095, .001), brass)]
    return [b, *pins, K.move(K.revolve('sleeve', [(0, 0), (.0050, 0), (.0040, .014), (0, .014)], white, 12), (0, .022, .010), (-90, 0, 0))]


@K.model
def player_counter():
    """Wooden worktop before a wall of white tiles, a glass kettle on the right, a blue water jug on the left, a round bread bin behind. Origin on the worktop."""
    wood, tile = M('processor_oak', (.70, .47, .27), .45), M('processor_tile', (.80, .84, .87), .15)
    grout, steel = M('processor_grout', (.35, .37, .40), .7), M('processor_steel', (.66, .64, .61), .3, .9)
    glass, blue = M('processor_dark', (.02, .02, .025), .1), M('processor_jug', (.03, .06, .22), .3)
    parts = [K.box('top', (-1.1, -.36, -.040), (.9, .30, 0), wood, .004, 2),
             K.box('front', (-1.1, -.33, -.76), (.9, -.30, -.041), M('processor_navy', (.02, .03, .07), .4)),
             K.box('wall', (-1.1, .3005, -.75), (.9, .33, .62), grout)]
    for j in range(8):
        for i in range(10):
            x = -1.09+i*.202+(.101 if j % 2 else 0)
            if x < .75:
                parts.append(K.box(f'tile_{i}_{j}', (x, .2955, .004+j*.076), (x+.198, .3008, .076+j*.076), tile, .001, 1))
    parts += [K.move(K.revolve('kettle_foot', [(0, 0), (.078, 0), (.078, .022), (0, .022)], steel, 32), (.235, .120, 0)),
              K.move(K.revolve('kettle', [(0, .0222), (.074, .0222), (.074, .060), (.066, .190), (.060, .200), (0, .200)], glass, 32), (.235, .120, 0)),
              K.move(K.revolve('kettle_lid', [(0, .2002), (.061, .2002), (.058, .222), (.015, .228), (0, .228)], steel, 32), (.235, .120, 0)),
              K.box('kettle_handle', (.305, .108, .050), (.340, .132, .210), glass, .008, 2),
              K.move(K.revolve('jug', [(0, 0), (.055, 0), (.060, .010), (.070, .220), (.072, .250), (0, .250)], blue, 32), (-.265, -.020, 0)),
              K.box('jug_handle', (-.281, -.135, .070), (-.249, -.088, .235), blue, .008, 2)]
    bin_ = K.extrude('bin', [(.12*cos(pi*k/16), .012+.17*sin(pi*k/16)) for k in range(17)]+[(-.12, 0), (.12, 0)], -.62, -.13, steel, .004, 2, 'yzx')
    return parts+[K.move(bin_, (0, .165, 0))]


# ---- crocheted star, hypodermic needles as pins, soft board under film
def star_net(tip=.0480, valley=.0300, loop=.0016):
    """The crocheted star as a net: points (m, flat, x and y) and cords between them (point, point), six times the same sector. `tip` 48 mm stretched, 41 as it lies at first. Also the numbers of the six loops' points."""
    P, E, loops = [], [], []
    def ring(n, r, off=0.):
        k = len(P)
        P.extend([(r*cos(2*pi*(i+off)/n+pi/2), r*sin(2*pi*(i+off)/n+pi/2)) for i in range(n)])
        return list(range(k, k+n))
    def closed(a):
        E.extend((a[i], a[(i+1) % len(a)]) for i in range(len(a)))
    a, b, c = ring(12, .0040), ring(12, .0110), ring(24, .0140, .5)
    closed(a)
    closed(b)
    closed(c)
    E.extend(zip(a, b))
    for i in range(12):
        E.extend([(b[i], c[2*i]), (b[i], c[2*i-1])])
    f = tip/.048
    d, e = ring(24, .0195*f), ring(24, .0245*f, .5)
    for i in range(24):
        E.extend([(c[i], d[i]), (c[i], d[(i+1) % 24]), (d[i], e[i]), (d[i], e[i-1])])
    for s in range(6):                                   # a sector: the point of the star, its picots, the open arc to the next point
        q = pi/2+s*pi/3
        u, v = (cos(q), sin(q)), (-sin(q), cos(q))
        at = lambda r, w: (u[0]*r+v[0]*w, u[1]*r+v[1]*w)
        k = len(P)
        r0 = tip-loop
        P.extend(at(x*f, y) for x, y in ((.0315, -.0062), (.0315, .0062), (.0375, -.0040), (.0375, .0040), (.0432, -.0018), (.0432, .0018)))
        L = len(P)
        P.extend(at(r0+loop*cos(2*pi*j/8), loop*sin(2*pi*j/8)) for j in range(8))
        loops.append(list(range(L, L+8)))
        closed(loops[-1])
        n = lambda j: e[(4*s+j) % 24]
        E.extend([(n(-1), k), (n(0), k+1), (k, k+1), (k, k+2), (k+1, k+3), (k+2, k+3), (k+2, k+4), (k+3, k+5), (k+4, L+4),
                  (k+5, L+4), (n(-2), k), (n(1), k+1)])
        for side, foot in ((-1, k+2), (1, k+3)):         # three picots a side
            for j in range(2):
                m = len(P)
                P.append(at((.0350+.0052*j)*f, side*(.0078-.0022*j)))
                E.extend([(foot-2+2*j if j == 0 else foot, m), (foot, m)])
        m = len(P)
        qv = q+pi/6
        P.extend((valley*cos(qv+x)*(1-.03*abs(x)/.12), valley*sin(qv+x)*(1-.03*abs(x)/.12)) for x in (-.12, 0, .12))
        E.extend([(k+1, m), (m, m+1), (m+1, m+2), (n(1), m), (n(2), m+2)])
        E.append((m+2, ('next', s)))
    base = 12+12+24+24+24
    size = 6+8+4+3
    E = [(a, base+((b[1]+1) % 6)*size) if isinstance(b, tuple) else (a, b) for a, b in E]
    return np.array(P), sorted({(min(x), max(x)) for x in E}), loops


@K.model
def crocheted_star(tip=.0412, cord=.0006):
    """The star as it lies before it is stretched. FOR THE PICTURE OF THE START ONLY: the real one is a soft net of cotton cord, 1.2 mm thick (see star_net)."""
    white = M('processor_cotton', (.93, .93, .94), .8); P, E, _ = star_net(tip, valley=.0275)
    P = np.c_[P, .0008+.0004*np.sin(900*P[:, 0]+500*P[:, 1])]; parts = []
    for i, (a, b) in enumerate(E):
        parts.append(K.sweep(f'cord_{i}', [tuple(P[a]), tuple((P[a]+P[b])/2+[0, 0, .0002]), tuple(P[b])], [(cord*(.94+.02*(i % 7))*cos(k*pi/3+.618*i), cord*(.94+.02*(i % 7))*sin(k*pi/3+.618*i)) for k in range(6)], white, (0, 0, 1)))   # each a little different, so that ends in one point do not weld
    return [K.group('star', parts)]


@K.model
def pin_needle(shaft=.028, thick=.00065):
    """Hypodermic needle with a light turquoise hub: its tip at the origin, the shaft along +x, 0.65 mm thick; hub 17.5 mm long, 3.6 to 7.2 mm wide, open behind."""
    hub, steel = M('processor_hub', (.40, .83, .78), .4), M('pin_needle', (.45, .45, .46), .25, .9)
    n = [(0, 0), (.0001, .0006), (thick/2, .0020)]+[(thick/2, .002+k*.005) for k in range(1, 6)]+[(thick/2, shaft+.002), (0, shaft+.002)]
    s = shaft; h = [(0, s), (.0014, s), (.0018, s+.0008), (.0021, s+.0050), (.0031, s+.0155), (.0036, s+.0158), (.0036, s+.0175), (.0021, s+.0175), (.0019, s+.0070), (0, s+.0070)]
    return [K.move(K.revolve('shaft', n, steel, 8), rot=(0, 90, 0)), K.move(K.revolve('hub', h, hub, 20), rot=(0, 90, 0))]


@K.model
def soft_board(size=(.42, .30, .020)):
    """Soft board (foam) wrapped in clear crinkled film, its upper face z = 0. A needle can be stuck into it anywhere."""
    f = K.TEX/'processor_film.png'
    if not f.exists():
        from models import textures as T
        n = 1024; g = T._noise(n, n, (14, 14), 5)*.5+T._noise(n, n, (90, 90), 6)*.5; im = Image.fromarray(np.uint8(np.clip(np.array([176, 180, 166])*(.86+.22*g[..., None]), 0, 255))); d = ImageDraw.Draw(im); r = np.random.default_rng(3)
        for _ in range(170):
            x, y, a, l = r.uniform(0, n), r.uniform(0, n), r.normal(1.25, .25), r.uniform(20, 170)
            d.line((x, y, x+l*cos(a), y-l*sin(a)), fill=(222, 224, 214), width=int(r.integers(1, 3)))
        im.save(f)
    w, l, t = size; b = K.box('board', (-w/2, -l/2, -t), (w/2, l/2, 0), M('processor_film', rough=.25, image=f), .002, 2)
    return [K.box_uv(b, .30), K.box('table', (-.60, -.42, -t-.034), (.60, .42, -t-.0003), M('processor_wood', (.72, .55, .35), .5), .003, 2)]


# ---- V-mount battery and its plate in the foot of a mobile scanner. Metres; the plate's front is at y = -PLATE, the sheet it hangs on at y = 0, z = 0 the sheet's upper edge.
V_BATT = (.091, .055, .120)                              # width, depth, height
V_LOW, V_LONG, V_TOP, V_BOT, V_LIP = .048, .052, .0230, .0165, .0025     # the wedge on its back: from this height, so long, half as wide at its top and bottom, neck so much narrower at each side
PLATE, PLATE_TOP, LIPS_TOP, V_SEAT = .0125, -.012, -.024, -.125          # the plate: thickness, its upper edge, that of its two lips; height of the battery's underside when seated
V_PLAY, V_GAP = .00035, .0002                            # room of the wedge to each side; before and behind the lips
V_LATCH = (.008, -.0245, -.0135, .0030)                  # the catch under the release button, above the seated wedge: half width, from, to, how far it stands out of the pocket's floor
V_FLOOR = -PLATE+V_LIP+V_GAP+.0030+.0004                 # the pocket's floor, .4 mm behind the seated wedge
PLATE_NECK = V_LIP+2*V_GAP                               # the neck: the lip and the room before and behind it


def _v(name, z0, z1, y0, y1, half, mat, chamfer=0.):
    """Wedge piece between two heights: half(z) is half its width there. chamfer: its lower end is thinner and narrower by so much."""
    zs = [z0]+([z0+chamfer] if chamfer else [])+list(np.linspace(z0+chamfer, z1, 9)[1:])
    loops = []
    for i, z in enumerate(zs):
        c = chamfer if chamfer and i == 0 else 0.
        w = half(z)-c
        loops.append([(-w, y0, z), (w, y0, z), (w, y1-c, z), (-w, y1-c, z)])
    return K.loft(name, loops, mat)


@K.model
def v_mount_battery():
    """V-mount battery, 98 Wh: x across, back at y = 0 (its wedge stands out to +y), front at y = -55 mm, z from its underside."""
    from models.navvis import battery_print
    black = M('processor_black', (.08, .085, .096), .44)
    gold = M('processor_contact', (.80, .62, .25), .3, .9)
    w, t, h = V_BATT[0]/2, V_BATT[1], V_BATT[2]
    body = K.box('body', (-w, -t, 0), (w, 0, h), black, .0015, 2)
    for s in (-1, 1):                                    # grooves along the sides, above
        for k in range(5):
            K.cut(body, K.box('groove', *zip(*[sorted((s*(w-.0008), s*(w+.01))), (-t+.006, -.006), (h-.012-k*.005, h-.0098-k*.005)]), black))
    slices(body, x=[-.012, -.006, 0, .006, .012], z=[h-.018, h-.013, h-.008, h-.004])
    slices(body,
           z=[.002, .010, .020, .030, .048, .062, .076, .090], x=[-.030, .030])
    head = lambda z: V_BOT+(V_TOP-V_BOT)*(z-V_LOW)/V_LONG
    neck = _v('neck', V_LOW, V_LOW+V_LONG, -.0003, PLATE_NECK+.0002, lambda z: head(z)-V_LIP, black)
    top = _v('wedge', V_LOW, V_LOW+V_LONG, PLATE_NECK, PLATE_NECK+.0030, head, black, .0010)
    pads = [K.box(f'pad_{i}', (x-.0025, -.0004, .004), (x+.0025, .00005, .014), gold) for i, x in enumerate((-.012, .012))]
    label = K.box('label', (-.016, -.0004, .104), (.016, .00005, .114), black)
    battery_print(body, label)
    return [body, neck, top, *pads, label]


def _vplate(y, mat):
    """The plate on a sheet whose front is at `y`."""
    head = lambda z: V_BOT+(V_TOP-V_BOT)*(z-V_SEAT-V_LOW)/V_LONG+V_PLAY
    low = V_SEAT+V_LOW
    floor = V_FLOOR
    back = K.box('back', (-.036, floor, -.108), (.036, .0002, PLATE_TOP), mat)
    front = K.box('lips',
                 (-.036, -PLATE, -.108), (.036, floor+.0002, LIPS_TOP), mat)
    K.cut(front, _v('pocket', low, .01, -PLATE+V_LIP, .01, head, mat))
    K.cut(front, _v('slit', low, .01, -.03, .01, lambda z: head(z)-V_LIP, mat))
    c = .0020
    hs = head(LIPS_TOP)                        # the mouth, wider over its last 2 mm
    K.cut(front, K.loft('mouth', [[(-a, -.03, z), (a, -.03, z), (a, .01, z),
                                   (-a, .01, z)] for z, a in ((LIPS_TOP-c, hs-V_LIP-.0002), (LIPS_TOP+.0001, hs-V_LIP+c),
                                   (.01, hs-V_LIP+c))], mat))
    K.cut(front, K.loft('mouth2', [[(-a, b, z), (a, b, z), (a, .01, z),
                                    (-a, .01, z)] for z, a, b in ((LIPS_TOP-c, hs-.0002, -PLATE+V_LIP+.0001),
                                    (LIPS_TOP+.0001, hs+c, -PLATE+V_LIP-.0010), (.01, hs+c, -PLATE+V_LIP-.0010))], mat))
    lw, l0, l1, _ = V_LATCH
    hole = lambda: K.box('hole', (-lw-.0004, -.03, l0-.0004), (lw+.0004, .03, l1+.0004), mat)
    K.cut(back, hole())
    slices(front, z=[-.030, -.037, -.044, -.051, -.058, -.065, -.072, -.080, -.100], x=[-.028, .028])
    slices(back,
           z=[-.018, -.024, -.034, -.044, -.054, -.064], x=[-.018, -.009, 0, .009, .018])
    tab = K.box('tab', (-.013, -.0065, PLATE_TOP-.001), (.013, .0045, .004), mat, .001, 2)      # the release button above
    for p in (back, front, tab):
        p.location = 0, y, 0
    return [back, front, tab]


@K.model
def mobile_scanner():
    """The foot of the scanner with two battery bays one behind the other (the free one before, y < 0), the mast on the left, the arm rest on the right. z = 0: upper edge of the sheets."""
    from models.navvis import cart, refine_cover
    white = M('processor_paint', (.94, .935, .914), .34)
    sheet = M('processor_sheet', (.875, .87, .85), .41, .13)
    black = M('processor_plate', (.066, .067, .078), .38)
    x, pitch, low = .052, .108, -.165
    parts = []
    for i, y in enumerate((-pitch, 0, pitch)):           # sheets across, each with a notch for the release button of the plate on it
        s = K.box(f'sheet_{i}', (-x-.001, y, low), (x+.001, y+.003, 0), sheet)
        K.cut(s,
                  K.box('notch', (-.0145, y-.01, -.010), (.0145, y+.01, .01), sheet))
        parts.append(s)
    for i, y in enumerate((0, pitch)):
        for p in _vplate(y, black):
            p.name = f'{p.name}_{i}'
            parts.append(p)
    parts.append(K.box('tab_2', (-.013, -pitch-.0020, -.0125), (.013, -pitch+.0045, .004), black, .001, 2))
    lw, l0, l1, out = V_LATCH                            # the catches: a slope above, flat below
    latch = K.extrude('latch', [(V_FLOOR-out, l0), (-.0036, l0), (-.0036, l1), (V_FLOOR+.0002, l1), (V_FLOOR-out, l1-.0045)], -lw, lw, black, axes='yzx')
    slices(latch, x=[-.004, 0, .004])
    parts += [K.box('floor', (-x-.001, -pitch, low-.003), (x+.001, pitch+.003, low), sheet),
              K.box('wall_left', (-x-.003, -pitch-.012, low), (-x, pitch+.05, -.004), sheet)]
    parts.append(K.extrude('frame',
                           [(x, -.112), (x+.004, -.135), (x+.018, -.135), (x+.016, .118), (x-.030, .235), (x-.040, .230), (x, .110)],
                           -.185, .002, white, .001, 2))
    parts.append(K.extrude('foot_front',
                           [(-.20, -.40), (-.18, -.40), (-.045, -.150), (x+.018, -.135), (x+.004, -.121), (-.058, -.1115), (-.075, -.135)],
                           -.185, -.012, white, .001, 2))
    arm = K.box('arm', (x+.0165, .0, -.030), (.330, .165, .012), white, .012, 4)
    K.cut(arm,
                K.box('grip', (x+.030, .025, -.1), (x+.055, .135, .1), white))
    parts.append(arm)
    rim = K.box('rim', (x+.026, .021, .0105), (x+.059, .139, .0135), black, .001, 2)
    K.cut(rim,
                K.box('in', (x+.0305, .0255, -.1), (x+.0545, .1345, .1), black))
    parts.append(rim)
    refine_cover(arm)
    cart(parts, white, black)
    return parts+[latch], dict(latch=dict(joint='slide', axis=[0., 1., 0.], limits=[0., .0035], q0=0.))


# ---- castor with a threaded stem and an upside-down trolley. The thread fits engine.threads.castor(): M8 x 1.25, trapezoid ridge.
CART = (.164, .108)                                      # its corners' bores, from the middle


def _castor_thread(mat, female=False):
    from models.threads import ridge
    return ridge('thread', .0041 if female else .0033, -.0007 if female else .0007, .00070, .00125, 8, 0, -.011, mat, per_turn=32, foot=.0001, down=True)


def _plating():
    return M('castor_zinc', (.82, .84, .86), .22, .82)


def _castor():
    """Hexagon, base disc and stem in one (z = 0 the hexagon's face, which comes to lie on the tube), the fork that swivels on it, its wheel."""
    zinc, tyre, hub = _plating(), M('processor_tyre', (.042, .039, .038), .14), M('processor_hub', (.078, .075, .072), .24)
    a = .0065/cos(pi/6)
    base = K.extrude('base', [(a*cos(k*pi/3), a*sin(k*pi/3)) for k in range(6)], 0, .0032, zinc)
    disc = K.revolve('disc', [(0, .003), (.0112, .003), (.0120, .0036), (.0120, .0050), (.0120, .0064), (.0112, .0070), (0, .0070)], zinc, 48)
    dome = K.revolve('dome', [(0, .0076), (.0104, .0076), (.0104, .0105), (.0080, .0140), (0, .0140)], zinc, 40)
    side = [(-.0085, .0085), (.0080, .0085), (.0150, .0160), (.0215, .0300), (.0215, .0410), (.0165, .0440), (.0100, .0410), (.0040, .0250), (-.0060, .0150)]        # an arm from the side: y, z
    fork = K.group('fork', [dome]+[K.extrude('arm', side, x-.0008, x+.0008, zinc, axes='yzx') for x in (-.0095,
            .0095)]+[K.move(K.revolve('axle', [(0, -.0118), (.0030, -.0118), (.0030, .0118), (0, .0118)], zinc, 20),
            (0, .0150, .0385), (0, 90, 0))])
    wheel = K.revolve('wheel', [(.0034, -.0075), (.0130, -.0075), (.0215, -.0072), (.0238, -.0040), (.0245, 0),
                                (.0238, .0040), (.0215, .0072), (.0130, .0075), (.0034, .0075)], tyre, 48)
    K.paint(wheel, hub, lambda c, n: (c.x**2+c.y**2)**.5 < .0125)
    K.paint(wheel, M('tread', (.062, .059, .057), .24), lambda c, n: abs(c.z) < .004 and abs(n.z) < .7)
    K.paint(fork, M('axle_end', (.68, .69, .71), .32, .76), lambda c, n: abs(c.x) > .0117)
    K.paint(disc, M('swivel_edge', (.62, .64, .66), .31, .8), lambda c, n: .005 < c.z < .0064)
    return base, disc, fork, wheel


@K.model
def castor(turn=0.):
    """turn: how the fork stands to the stem at first, degrees."""
    zinc = _plating()
    base, disc, fork, wheel = _castor()
    wheel = K.move(wheel, rot=(0, 90, 0))
    wheel.location = 0, .0150, .0385
    stem = K.revolve('stem', [(0, -.0120), (.0026, -.0120), (.0033, -.0113), (.0033, .0002), (0, .0002)], zinc, 32)
    free = dict(joint='hinge', limits=[-628., 628.])
    return [base, disc, stem, _castor_thread(zinc), fork,
            wheel], dict(fork=dict(axis=[0., 0., 1.], q0=radians(turn), **free),
            wheel=dict(axis=[1., 0., 0.], on='fork', q0=0., **free))


@K.model
def upturned_trolley(low=.57):
    """The trolley with its feet up: z = 0 the flat faces round its four bores, the free one at +x, -y; a castor sits in +x, +y. It stands `low` below on its upper basket."""
    from models.rashult import basket, collars
    cap = M('end_plug', (.048, .047, .046), .46)
    paint, zinc = M('processor_enamel', (.076, .074, .072), .33, .12), _plating()
    X, Y = CART
    parts = []
    for i, (x, y) in enumerate(((-X, -Y), (X, -Y), (-X, Y), (X, Y))):
        n = [(.0041, -.0165), (.0041, 0), (.0085, 0), (.0100, -.0030), (.0100, -low), (0, -low), (0, -.0165)]
        parts += [K.move(K.revolve(f'post_{i}', n, paint, 40), (x, y, 0)), K.move(_castor_thread(zinc, True), (x, y, 0))]
        K.paint(parts[-2], cap, lambda c, normal: -.003 < c.z <= 0 and normal.z > .1)
        parts[-1].name = f'thread_{i}'
    tube = lambda name, p: K.sweep(name, p, K.circle(.0098, 20), paint, up=(0, 0, 1))
    parts += [tube('foot_0', [(-X, -Y, -.0118), (-X, Y, -.0118)]), tube('foot_1', [(X, -Y, -.0118), (X, Y, -.0118)])]
    for k, z in enumerate((-low, -low+.215, -low+.43)):  # three baskets, open below now (their floors on top)
        w, d = X-.0095, Y+.012
        parts += basket(k, z, paint)
        for j, y in enumerate((-d, d)):
            parts.append(K.box(f'rim_{k}{j}', (-w, y-.004, z), (w, y+.004, z+.008), paint, .001, 2))
    parts += collars(X, Y)
    base, disc, fork, wheel = _castor()
    wheel = K.move(wheel, (0, .0150, .0385), (0, 90, 0))
    stem = K.revolve('fitted_stem', [(0, -.0120), (.0033, -.0120), (.0033, .0002), (0, .0002)], zinc, 32)
    for p in (base, disc, fork, wheel, stem):
        p.name = f'fitted_{p.name}'
        parts.append(K.move(p, (X, Y, 0), (0, 0, 35)))
    return parts


@K.model
def punch_table():
    return [K.move(K.revolve('top', [(0, -.028), (.445, -.028), (.450, -.024), (.450, -.003), (.447, 0), (0, 0)],
                             M('processor_table', (.88, .88, .87), .35), 96)), K.revolve('leg', [(0, -.70), (.22, -.70),
                             (.22, -.685), (.03, -.67), (.03, -.0275), (0, -.0275)], M('processor_leg', (.6, .6, .6),
                             .4), 48)]


# ---- small clip-top jar with its lid open. z = 0 the counter; the lid hangs on a wire hinge at the back of the neck, 0 degrees = fully open, its collar up.
JAR_AXIS, JAR_LID = (0, -.0345, .0882), .0690            # the hinge's axis along x, and how far the open lid's middle lies from the jar's


@K.model
def clip_jar():
    glass, curd = M('processor_jar_glass', (.86, .90, .88), .06, clear=.985), M('processor_curd', (.95, .66, .02), .35)
    china, wire = M('processor_ceramic', (.90, .88, .83), .16), M('processor_wire', (.72, .73, .75), .25, .85)
    wall = [(0, 0), (.0290, 0), (.0322, .0020), (.0330, .0060), (.0330, .0660), (.0315, .0720), (.0262, .0785),
            (.0252, .0810), (.0252, .0845), (.0268, .0855), (.0268, .0875), (.0262, .0882), (.0232, .0882), (.0226, .0875),
            (.0226, .0800), (.0285, .0710), (.0300, .0650), (.0300, .0070), (.0270, .0040), (0, .0040)]
    fill = [(0, .0043), (.0267, .0043), (.0296, .0073), (.0296, .0648), (.0281, .0706), (.0222, .0798), (0, .0805)]
    _, hy, hz = JAR_AXIS
    q = K.circle(.0008, 10)
    band = K.revolve('neck_wire', [(.0254, .0820), (.0266, .0820), (.0266, .0834), (.0254, .0834)], wire, 64)
    t = lambda name, p: K.sweep(name, p, q, wire, up=(0, 0, 1))
    fixed = [K.revolve('jar', wall, glass, 72), K.revolve('curd', fill, curd, 64), band]
    fixed += [t(f'back_{k}', [(s*.0125, -.0226, .0827), (s*.0125, hy, hz)]) for k, s in enumerate((-1, 1))]
    fixed += [t(f'bail_{k}',
                [(s*.0130, .0225, .0827), (s*.0130, .0350, .0820), (s*.0125, .0420, .0620)]) for k, s in enumerate((-1, 1))]+[t('bail_bar',
                [(-.0133, .0420, .0620), (.0133, .0420, .0620)])]
    # the lid, open: its face up at z = -.002 from the hinge, its middle .0325 beyond it
    y, z = -(JAR_LID+hy), -.0020
    face = [(0, -.0100), (.0180, -.0094), (.0262, -.0040), (.0262, -.0008), (.0255, 0), (.0200, 0), (.0200, .0027),
            (.0212, .0034), (.0212, .0046), (.0203, .0063), (.0188, .0075), (.0148, .0075), (.0132, .0020), (0, .0018)]
    lid = K.group('lid', [K.move(K.revolve('china', face, china, 36), (0, y, z)), K.sweep('pin',
                                 [(-.0140, 0, 0), (.0140, 0, 0)], q, wire, up=(0, 0, 1))]+[t(f'arm_{k}',
                                 [(s*.0140, 0, 0), (s*.0140, -.0105, -.0040)]) for k, s in enumerate((-1, 1))])
    K.paint(lid, china, lambda c, n: c.y < -.0062 and not (abs(abs(c.x)-.0140) < .0010 and c.y > -.0110))
    lid.location = JAR_AXIS
    return fixed+[lid], dict(lid=dict(axis=[-1., 0., 0.], joint='hinge', limits=[0., 1.75], q0=0.))


def _dark_granite(path):
    r = np.random.default_rng(7)
    n = 1024
    a = np.full((n, n, 3), 58.)
    a += r.normal(0, 9, (n, n, 1))
    for v, k in ((150, 5200), (20, 5200), (205, 900)):
        x, y = r.integers(0, n-3, (2, k))
        for i in range(2):
            for j in range(2):
                a[x+i, y+j] = v+r.normal(0, 12, (k, 1))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path, quality=90)
    return path


@K.model
def player_counter():
    f = K.TEX/'processor_granite.jpg'
    if not f.exists():
        _dark_granite(f)
    top = K.box('top', (-.40, -.35, -.04), (.40, .30, 0), M('processor_granite', rough=.3, image=f), .003, 2)
    return [top, K.box('front', (-.39, -.33, -.90), (.39, .29, -.0402), M('processor_front', (.62, .60, .57), .5))]


# ---- portable cassette player with its drive belt off. Origin: middle of the right flywheel, on the table; x along the player, y to its hinge side
BELT_Z = .024                                            # middle of all four grooves over the table
WHEELS = dict(left=(-.0982, -.0054, .0216), right=(0., 0., .0207), idler=(.031, .024, .0100), motor=(.0359, -.0322, .0038))          # middle and radius at the bottom of the groove


def belt_way(gap=.0007, order=(('left', 1), ('idler', 1), ('motor', 1), ('right', -1))):
    """The closed line of the belt round the wheels (1: the wheel lies inside the loop, -1: outside), one point a millimetre."""
    c = {k: np.array(v[:2]) for k, v in WHEELS.items()}
    r = {k: v[2]+gap for k, v in WHEELS.items()}
    n = len(order)
    lines = []
    for (a, s), (b, t) in zip(order, order[1:]+order[:1]):
        d = c[b]-c[a]
        L = np.hypot(*d)
        u = d/L
        q = (t*r[b]-s*r[a])/L
        m = np.sqrt(1-q*q)*np.array([-u[1], u[0]])-q*u
        lines.append((c[a]+s*r[a]*m, c[b]+t*r[b]*m))
    out = []
    for i, (k, s) in enumerate(order):
        a, b = lines[i-1][1]-c[k], lines[i][0]-c[k]
        w = (np.arctan2(b[1], b[0])-np.arctan2(a[1], a[0])) % (2*pi)
        w = w-2*pi if s > 0 else w
        out += [c[k]+[r[k]*cos(np.arctan2(a[1], a[0])+w*u), r[k]*sin(np.arctan2(a[1], a[0])+w*u)] for u in np.linspace(0, 1, max(3, int(abs(w)*r[k]*1e3)))]
        out += [lines[i][0]*(1-u)+lines[i][1]*u for u in np.linspace(0, 1, max(3, int(np.hypot(*(lines[i][1]-lines[i][0]))*1e3)))[1:-1]]
    return np.array(out)


@K.model
def tape_player():
    black, dark = M('processor_case', (.045, .046, .050), .42), M('processor_inside', (.085, .087, .092), .55)
    steel, zinc = M('processor_motor', (.66, .67, .68), .28, .85), M('processor_zinc', (.55, .56, .57), .4, .6)
    brass, gear = M('processor_brass', (.78, .60, .24), .24, .9), M('processor_gear', (.86, .87, .85), .45)
    rubber, green = M('processor_idler', (.075, .075, .08), .5), M('processor_green_board', (.05, .34, .20), .4)
    red = M('processor_red', (.75, .10, .06), .4)
    blue, foil, can = M('processor_resistor', (.22, .36, .70), .4), M('processor_foil', (.70, .58, .30), .35, .7), M('processor_cap', (.10, .10, .12), .4)
    X0, X1, Y0, Y1 = -.156, .086, -.108, .082
    parts = [K.box('case', (X0, Y0, 0), (X1, Y1, .012), black, .003, 2)]
    for n, lo, hi in (('front', (X0, Y0, .0115), (X1, Y0+.004, .018)),
                      ('left_side', (X0, Y0+.004, .0115), (X0+.004, Y1, .018)),
                      ('right_side', (X1-.004, Y0+.004, .0115), (X1, Y1, .018)),
                      ('back', (X0+.004, Y1-.004, .0115), (X1-.004, Y1, .016))):
        parts.append(K.box(n, lo, hi, black))
    parts += [K.box('plate', (-.128, -.040, .0119), (.020, .070, .0132), zinc),
              K.box('deck', (-.145, -.100, .0119), (-.060, -.045, .0128), dark),
              K.box('strip', (-.030, -.095, .0119), (.074, -.089, .0135), zinc)]
    for i, (x, y) in enumerate(((X0+.006, Y0+.008), (X1-.006, Y0+.008))):
        parts.append(K.move(K.revolve(f'post_{i}', [(0, .0115), (.0035, .0115), (.0035, .0389), (0, .0389)], black, 20), (x, y, 0)))
    for i, x in enumerate((X0+.012, X1-.012)):
        parts.append(K.box(f'ear_{i}', (x-.004, Y1-.007, .0115), (x+.004, Y1, .0369), black))
    for i, (x, y, r) in enumerate(((-.046, -.052, .018), (-.012, -.055, .018), (-.078, -.072, .017), (.030, -.066, .012))):          # gears, lower than the belt
        t = [(rr*cos(2*pi*(k+f)/36), rr*sin(2*pi*(k+f)/36)) for k in range(36) for f, rr in ((0, r-.0012), (.25, r), (.5, r), (.75, r-.0012))]
        parts += [K.move(K.extrude(f'gear_{i}', t, .0125, .0158, gear if i < 3 else rubber), (x, y, 0)),
                  K.move(K.revolve(f'pin_{i}', [(0, .0120), (.0018, .0120), (.0018, .0172), (0, .0172)], steel, 16), (x, y, 0))]
    mx, my, _ = WHEELS['motor']
    parts.append(K.move(K.revolve('can', [(0, .0115), (.0235, .0115), (.0240, .0120), (.0240, .0160), (.0228, .0170), (0, .0170)], steel, 56), (mx, my, 0)))
    joints = {}
    for k, (x, y, r) in WHEELS.items():
        small = k == 'motor'
        out = r+(.0022 if small else .0030)
        mat = rubber if k == 'idler' else brass
        e = .0002
        top = dict(right=.0107,
                motor=.0033).get(k, .0036)  # the right flywheel is the thick one
        side = [(out, -.0036), (out, -.0029), (r, -.0018), (r, .0018), (out, .0029), (out, top-e), (out-e, top)]
        w = K.revolve(k, [(0, -.0036)]+side+[(.0022, top), (.0020, top+.0008), (0, top+.0008)], mat, 28 if small else 72 if k != 'idler' else 40)
        low = .0165 if small else .0125                  # the boss that carries the wheel: no room for the belt under the wheel
        parts.append(K.move(K.revolve(f'boss_{k}', [(0, low), (out+.0027, low), (out+.0002, BELT_Z-.0040), (0, BELT_Z-.0040)], dark, 28 if small else 56),
                            (x, y, 0)))
        w.location = x, y, BELT_Z
        parts.append(w)
        joints[k] = dict(axis=[0., 0., 1.], joint='hinge', limits=[-1e3, 1e3], q0=0.)
    # the board: drawn shut, its hinge line at the back edge; components on the face that looks down when it is shut
    c, h = (X0+X1)/2, .0395
    o = [(-.112, .002), (-.112, -.184), (-.020, -.184), (-.020, -.150), (.112, -.150), (.112, .002)]
    board = [K.extrude('board', o, 0, .0016, green)]
    b = lambda n, x, y, a, d, z, m: board.append(K.box(n, (x-a, y-d, -z), (x+a, y+d, .0001), m))
    b('switch', -.085, -.138, .010, .008, .009, foil)
    b('coil', -.060, -.140, .006, .006, .008, red)
    b('chip', -.050,
      -.168, .014, .010, .003, can)
    b('chip_2', .050, -.138, .012, .006, .003, can)
    for i, (x, y) in enumerate(((-.090, -.156), (-.090, -.164), (.010, -.133), (.010, -.141), (.076, -.135), (.076, -.143))):
        b(f'res_{i}', x, y, .006, .0022, .004, blue)
    for i, (x, y) in enumerate(((-.030, -.138), (-.018, -.140), (.030, -.136), (.092, -.140))):
        board.append(K.move(K.revolve(f'cap_{i}', [(0, -.010), (.0035, -.010), (.0035, .0001), (0, .0001)], can, 20), (x, y, 0)))
    board.append(K.sweep('rod', [(-.106, 0, 0), (.106, 0, 0)], K.circle(.0012, 10), steel, up=(0, 0, 1)))
    lid = board[0]
    for q in board[1:]:
        lid = K.join(lid, q)
    lid.name = 'board'
    lid.location = c, Y1-.0025, h
    parts.append(lid)
    joints['board'] = dict(axis=[-1., 0., 0.], joint='hinge', limits=[0., radians(150)], q0=radians(150))
    return parts, joints


PAPER = (-.240, -.285, .150, .135)                       # the white sheet all this stands on: x0, y0, x1, y1


def _belt_drawing(path):
    """A sheet of squared paper; at its front left corner the way of the belt, drawn by hand with a black pen."""
    x0, y0, x1, y1 = PAPER
    u = 5000
    w, h = int((x1-x0)*u), int((y1-y0)*u)
    im = Image.new('RGB', (w, h), (226, 227, 230))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(3)
    for k in range(0, max(w, h), 25):
        d.line((k, 0, k, h), fill=(205, 210, 219))
        d.line((0, k, w, k), fill=(205, 210, 219))
    f = lambda p: ((-.128+p[0]*.85-x0)*u, (y1+.205-p[1]*.85)*u)
    def pen(p, w):
        q = np.cumsum(r.normal(0, .3, (len(p), 2)), 0)
        q -= np.linspace(0, 1, len(p))[:, None]*q[-1]
        z = [tuple(np.add(f(a), b)) for a, b in zip(p, q)]
        d.line(z, fill=(28, 28, 34), width=w, joint='curve')
    for x, y, a in WHEELS.values():
        t = np.linspace(0, 2*pi, 90)
        pen(np.c_[x+(a-.0014)*np.cos(t), y+(a-.0014)*np.sin(t)], 4)
    p = belt_way(.0016)
    pen(np.vstack([p, p[:3]]), 8)
    im.save(path)
    return path


@K.model
def belt_drawing():
    """White squared paper on the table, with the way of the belt drawn on its front left corner."""
    x0, y0, x1, y1 = PAPER
    s = K.box('sheet', (x0, y0, 0), (x1, y1, .0004),
              M('processor_drawing', rough=.8, image=_belt_drawing(K.TEX/'belt_drawing.png')))
    K.fit_uv(s, (x0, y0),
              (x1, y1))
    return [s]


# ---- small machined paper punch, put together upside down in its press block. z = 0 the body's face that takes the base plate, x along it, the punch's axis at PUNCH, the screw's at SCREW.
PUNCH, SCREW, BLOCK = -.014, .019, .072                  # and how high that face lies over the table


def _oval(cx, long, r, n=16):
    """Outline of a slot with round ends, anticlockwise."""
    d = long/2-r
    return [(cx+s*d+r*cos(a), r*sin(a)) for s, a0 in ((1, -pi/2), (-1, pi/2)) for a in (a0+pi*k/n for k in range(n+1))]


@K.model
def punch_body():
    alu, steel = M('processor_alu', (.80, .81, .82), .34, .85), M('processor_block', (.60, .62, .64), .45, .8)
    side = [(-.0345, -.002), (-.0345, -.020), (-.025, -.032), (.001, -.032), (.0345, -.015), (.0345, 0), (-.004, 0), (-.004, -.002)]
    body = K.extrude('body', side, -.017, .017, alu, axes='xzy')
    for r, z in ((.00915, -.0045), (.0070, -.026), (.00325, -.04)):
        body = K.cut(body, K.move(K.revolve('c', [(0, z), (r, z), (r, .01), (0, .01)], alu, 64), (PUNCH, 0, 0)))
    body = K.cut(body, K.extrude('c', _oval(SCREW, .0220, .0065), -.003, .01, alu))
    body = K.cut(body, K.move(K.revolve('c', [(0, -.0114), (.0056, -.0114), (.0056, .01), (0, .01)], alu, 48), (SCREW, 0, 0)))
    block = K.box('block', (-.040, -.032, -BLOCK), (.040, .032, -.0245), steel, .0012, 2)       # the press block: the body sits in a seat of its shape
    block = K.cut(block, K.extrude('c',
                                   [(-.0352, .01), (-.0352, -.0201), (-.0251, -.0321), (.0011, -.0321), (.0352, -.0151), (.0352, .01)][::-1],
                                   -.0171, .0171, steel, axes='xzy'))
    block = K.cut(block, K.move(K.revolve('c', [(0, -.056), (.005, -.056), (.005, 0), (0, 0)], steel, 40), (PUNCH, 0, 0)))
    return [body, block]


@K.model
def punch_pin():
    """z = 0 the lower face of its collar, the cutting end up, the long thin end down."""
    steel = M('processor_pin', (.52, .53, .55), .24, .9)
    thread = [(0, -.022), (.0026, -.022),
              (.0030, -.0215)]+[(r, -.0205+.0023*k+d) for k in range(6) for r, d in ((.0030, 0), (.0030, .0004), (.0027, .0006), (.0027, .0008))]
    return [K.revolve('pin', thread+[(.0030, -.007), (.0030, 0), (.0062, 0), (.0065, .0003), (.0065, .0027), (.0062, .003),
            (.0040, .003), (.0040, .0230), (0, .0230)], steel, 36)]


@K.model
def punch_spring(tall=.0140, turns=6.):
    """Stands on z = 0, its end coils flat."""
    r, w, n = .0055, .00055, 16
    rise = .00001*turns*n                                 # so that the flat coils do not lie in each other
    h = lambda t: w+(tall-2*w-rise)*(0 if t < 1 else 1 if t > turns-1 else (t-1)/(turns-2))
    path = [(r*cos(2*pi*k/n), r*sin(2*pi*k/n), h(k/n)+.00001*k) for k in range(int(turns*n)+1)]
    return [K.sweep('coil', path, K.circle(w, 6), M('processor_spring', (.62, .63, .65), .28, .9), up=(0, 0, 1))]


@K.model
def punch_bush():
    """z = 0 the lower face of its flange, the neck hangs under it."""
    return [K.revolve('bush', [(.0044, -.0040), (.0066, -.0040), (.0068, -.0037), (.0068, 0), (.0087, 0), (.0090, .0003),
                               (.0090, .0022), (.0087, .0025), (.0046, .0025), (.0044, .0023)], M('processor_brass',
                               (.78, .60, .25), .28, .9), 56)]


@K.model
def punch_base():
    """As it comes to lie: z = 0 on the body, the oval boss under it, the underside with the seat of the screw's head up."""
    brass = M('processor_brass_dull', (.62, .48, .22), .42, .8)
    plate = K.extrude('plate',
                      [(-.035, -.0125), (-.0305, -.017), (.0305, -.017), (.035, -.0125), (.035, .0125), (.0305, .017), (-.0305, .017), (-.035, .0125)],
                      0, .011, brass)
    plate = K.join(plate, K.extrude('boss', _oval(SCREW, .0216, .0063), -.0026, .0005, brass))
    for x, r, a, b in ((PUNCH, .0044, -.01, .02), (SCREW, .0034, -.01, .02), (SCREW, .0062, .0085, .02)):
        plate = K.cut(plate, K.move(K.revolve('c', [(0, a), (r, a), (r, b), (0, b)], brass, 48), (x, 0, 0)))
    return [plate]


@K.model
def punch_screw():
    """M6 x 19 with a knurled head, the last 9 mm threaded, towards +z. z = 0 under the head."""
    from models.metric_thread import metric_stud
    brass = M('processor_brass', (.78, .60, .25), .28, .9)
    n = 40
    ring = [((.0056 if k % 2 else .0053)*cos(2*pi*k/n), (.0056 if k % 2 else .0053)*sin(2*pi*k/n)) for k in range(n)]
    parts = [K.move(o, (0, 0, .010)) for o in metric_stud(d=.006, pitch=.001, length=.009, sectors=24)]
    for o in parts:
        o.data.materials.clear()
        o.data.materials.append(brass)
    return [*parts,
            K.revolve('plain', [(0, -.0001), (.00285, -.0001), (.00285, .0100), (.0026, .0103), (0, .0103)], brass, 24),
            K.extrude('head', ring, -.0080, 0, brass, .0002, 1)]
